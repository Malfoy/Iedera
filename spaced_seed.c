#include "spaced_seed_c.h"

#include <stdbool.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SEED_X86 1
#define AVX2 __attribute__((target("avx2")))
#define AVX2_BMI2 __attribute__((target("avx2,bmi2")))
#define AVX512 __attribute__((target("avx512f,avx512bw")))
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
#include <arm_neon.h>
#define SEED_NEON 1
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define SEED_WASM 1
#endif

#if defined(SEED_X86) || defined(SEED_NEON) || defined(SEED_WASM)
#define SEED_SIMD 1
#define SEED_INLINE inline __attribute__((always_inline))
#endif

static unsigned base_code(unsigned char base) {
    return ((base >> 1) ^ ((base >> 2) & 1u)) & 3u;
}

static bool valid_scalar(const char *dna, size_t length) {
    for (size_t i = 0; i < length; ++i) {
        switch ((unsigned char)dna[i] & 0xdfu) {
            case 'A': case 'C': case 'G': case 'T': break;
            default: return false;
        }
    }
    return true;
}

static uint64_t encode_word(const spaced_seed_plan *plan, const char *dna) {
    uint64_t key = 0;
    for (size_t i = 0; i < plan->weight; ++i) {
        key = (key << 2) | base_code((unsigned char)dna[plan->offsets[i]]);
    }
    return key;
}

static void encode_scalar(const spaced_seed_plan *plan, const char *dna,
                          uint64_t *output, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        output[i] = encode_word(plan, dna + i);
    }
}

#if SEED_SIMD
enum { STEPS = 8 };
static const uint8_t code_by_nibble[16] = {
    0, 0, 0, 1, 3, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0
};
static const uint8_t upper_by_nibble[16] = {
    255, 'A', 255, 'C', 'T', 255, 255, 'G',
    255, 255, 255, 255, 255, 255, 255, 255
};

static SEED_INLINE void finish_scalar(const char *dna, uint64_t *output,
                                      size_t begin, size_t end, size_t last,
                                      const uint64_t *masks, size_t distance) {
    /* The previous distance keys are already in output. */
    for (size_t i = begin; i < end; ++i) {
        uint64_t key = base_code((unsigned char)dna[i + last]);
        key |= (output[i - 1] << 2) & masks[0];
        if (distance >= 2) key |= (output[i - 2] << 2) & masks[1];
        if (distance >= 3) key |= (output[i - 3] << 2) & masks[2];
        if (distance >= 4) key |= (output[i - 4] << 2) & masks[3];
        output[i] = key;
    }
}

static SEED_INLINE size_t prepare_stripes(const spaced_seed_plan *plan, const char *dna,
                                         uint64_t *output, size_t initial, size_t count,
                                         size_t distance, size_t lanes, size_t align_keys) {
    const size_t last = plan->offsets[plan->weight - 1];
    const size_t prefix_alignment = align_keys > lanes ? align_keys : lanes;
    if (count < distance + prefix_alignment - 1 + lanes * STEPS) {
        finish_scalar(dna, output, initial, count, last, plan->masks, distance);
        return 0;
    }
    /* Align the first vector store and keep each stripe equally aligned. */
    const size_t align_mask = align_keys - 1;
    const size_t misalignment = ((uintptr_t)(output + distance) / sizeof(*output)) & align_mask;
    const size_t prefix = distance + ((align_keys - misalignment) & align_mask);
    finish_scalar(dna, output, distance, prefix, last, plan->masks, distance);
    return prefix;
}
#endif

/* Four initial keys fit in two packed words when the span is at most 61. */
enum { BOOTSTRAP_MAX_SPAN = 61 };

#if SEED_X86
static uint64_t load_eight(const char *input) {
    uint64_t bytes;
    memcpy(&bytes, input, sizeof(bytes));
    return bytes;
}

static AVX2 bool valid_avx2(const char *dna, size_t length) {
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i_u *)upper_by_nibble));
    const __m256i mask = _mm256_set1_epi8((char)0xdf);
    while (length >= 32) {
        const __m256i bytes = _mm256_loadu_si256((const __m256i_u *)dna);
        const __m256i uppercase = _mm256_and_si256(bytes, mask);
        const __m256i expected = _mm256_shuffle_epi8(table, bytes);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(uppercase, expected)) != -1) return false;
        dna += 32;
        length -= 32;
    }
    return valid_scalar(dna, length);
}

static AVX2 inline __m256i decode_avx2(const char *base, size_t stride) {
    const __m256i bytes = _mm256_setr_epi64x(load_eight(base), load_eight(base + stride),
                                            load_eight(base + 2 * stride),
                                            load_eight(base + 3 * stride));
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i_u *)code_by_nibble));
    return _mm256_shuffle_epi8(table, bytes);
}

static AVX2 inline __m256i decode_avx2_tail(const char *base, size_t stride, size_t steps) {
    const char *last = base + 3 * stride;
    uint64_t partial;
    if (steps == 2) {
        uint16_t pair;
        memcpy(&pair, last, sizeof(pair));
        partial = pair;
    } else {
        uint32_t quartet;
        memcpy(&quartet, last, sizeof(quartet));
        partial = quartet;
        if (steps == 6) {
            uint16_t pair;
            memcpy(&pair, last + 4, sizeof(pair));
            partial |= (uint64_t)pair << 32;
        }
    }
    /* The first three stripes can safely load eight bytes from following windows. */
    const __m256i bytes = _mm256_setr_epi64x(load_eight(base), load_eight(base + stride),
                                            load_eight(base + 2 * stride), partial);
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i_u *)code_by_nibble));
    return _mm256_shuffle_epi8(table, bytes);
}

/* Pack 32 bases in input order, with the first base in the top two bits. */
static AVX2_BMI2 inline uint64_t pack_bootstrap_word(const char *dna, size_t available) {
    __m256i bytes;
    if (available < 32) {
        char padded[32] = {0};
        memcpy(padded, dna, available);
        bytes = _mm256_loadu_si256((const __m256i_u *)padded);
    } else {
        bytes = _mm256_loadu_si256((const __m256i_u *)dna);
    }
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i_u *)code_by_nibble));
    const __m256i digits = _mm256_shuffle_epi8(table, bytes);
    const __m256i pairs = _mm256_maddubs_epi16(digits, _mm256_set1_epi16(0x0104));
    const __m256i quads = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x00010010));
    const __m256i reverse = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
    const __m256i packed = _mm256_shuffle_epi8(quads, reverse);
    const uint32_t high = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(packed));
    const uint32_t low = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(packed, 1));
    return ((uint64_t)high << 32) | low;
}

static AVX2_BMI2 void encode_bootstrap(const spaced_seed_plan *plan, const char *dna,
                                      size_t available, size_t count, uint64_t *keys) {
    uint64_t high = pack_bootstrap_word(dna, available);
    uint64_t low = 0;
    const uint64_t high_mask = plan->bootstrap_masks[0];
    const uint64_t low_mask = plan->bootstrap_masks[1];
    const size_t last = plan->offsets[plan->weight - 1];
    if (last + count - 1 >= 32) {
        low = pack_bootstrap_word(dna + 32, available - 32);
    }
    for (size_t i = 0; i < count; ++i) {
        /* The shift is less than 64 whenever the high mask has any bits. */
        const uint64_t upper = high_mask ? _pext_u64(high, high_mask) << plan->bootstrap_tail_shift : 0;
        keys[i] = upper | _pext_u64(low, low_mask);
        high = (high << 2) | (low >> 62);
        low <<= 2;
    }
}

static inline bool use_avx2_bootstrap(const spaced_seed_plan *plan, size_t initial) {
    return initial && plan->span <= BOOTSTRAP_MAX_SPAN && __builtin_cpu_supports("bmi2");
}

/* Store a pair of iterations in window order. VEXTRACTI128 stores the upper
 * halves directly, without a separate cross-lane permutation. */
static AVX2 inline void store_avx2_pair(uint64_t *output, size_t stride,
                                       __m256i a, __m256i b) {
    const __m256i ab_lo = _mm256_unpacklo_epi64(a, b);
    const __m256i ab_hi = _mm256_unpackhi_epi64(a, b);
    _mm_store_si128((__m128i *)output, _mm256_castsi256_si128(ab_lo));
    _mm_store_si128((__m128i *)(output + stride), _mm256_castsi256_si128(ab_hi));
    _mm_store_si128((__m128i *)(output + 2 * stride), _mm256_extracti128_si256(ab_lo, 1));
    _mm_store_si128((__m128i *)(output + 3 * stride), _mm256_extracti128_si256(ab_hi, 1));
}

#define SIMD_NAME encode_avx2
#define SIMD_TARGET AVX2
#define SIMD_VECTOR __m256i
#define SIMD_LANES 4
#define SIMD_SPLAT _mm256_set1_epi64x
#define SIMD_LOAD(words) _mm256_loadu_si256((const __m256i_u *)(words))
#define SIMD_AND _mm256_and_si256
#define SIMD_MERGE(h, m, key) _mm256_or_si256(_mm256_and_si256(h, m), key)
#define SIMD_SHL _mm256_slli_epi64
#define SIMD_SHR _mm256_srli_epi64
#define SIMD_DECODE decode_avx2
#define SIMD_DECODE_TAIL decode_avx2_tail
#define SIMD_STORE_PAIR store_avx2_pair
#define SIMD_BOOTSTRAP encode_bootstrap
#define SIMD_USE_BOOTSTRAP(plan, count, initial, distance) use_avx2_bootstrap(plan, initial)
#include "seed_simd_kernel.inc"

/* Use two independent four-stripe groups to overlap their rolling updates. */
typedef struct avx2_dual {
    __m256i first;
    __m256i second;
} avx2_dual;

static AVX2 SEED_INLINE avx2_dual splat_avx2_dual(uint64_t word) {
    const __m256i value = _mm256_set1_epi64x(word);
    return (avx2_dual){value, value};
}

static AVX2 SEED_INLINE avx2_dual load_avx2_dual(const uint64_t *words) {
    return (avx2_dual){_mm256_loadu_si256((const __m256i_u *)words),
                       _mm256_loadu_si256((const __m256i_u *)(words + 4))};
}

static AVX2 SEED_INLINE avx2_dual and_avx2_dual(avx2_dual a, avx2_dual b) {
    return (avx2_dual){_mm256_and_si256(a.first, b.first),
                       _mm256_and_si256(a.second, b.second)};
}

static AVX2 SEED_INLINE avx2_dual merge_avx2_dual(avx2_dual history, avx2_dual mask,
                                               avx2_dual newest) {
    return (avx2_dual){
        _mm256_or_si256(_mm256_and_si256(history.first, mask.first), newest.first),
        _mm256_or_si256(_mm256_and_si256(history.second, mask.second), newest.second)
    };
}

static AVX2 SEED_INLINE avx2_dual decode_avx2_dual(const char *base, size_t stride) {
    return (avx2_dual){decode_avx2(base, stride), decode_avx2(base + 4 * stride, stride)};
}

static AVX2 SEED_INLINE void store_avx2_dual_pair(uint64_t *output, size_t stride,
                                                 avx2_dual a, avx2_dual b) {
    store_avx2_pair(output, stride, a.first, b.first);
    store_avx2_pair(output + 4 * stride, stride, a.second, b.second);
}

#define SIMD_NAME encode_avx2_dual
#define SIMD_TARGET AVX2
#define SIMD_VECTOR avx2_dual
#define SIMD_LANES 8
#define SIMD_FIXED_DISTANCE 3
#define SIMD_SPLAT splat_avx2_dual
#define SIMD_LOAD load_avx2_dual
#define SIMD_AND and_avx2_dual
#define SIMD_MERGE merge_avx2_dual
#define SIMD_SHL(v, n) \
    ((avx2_dual){_mm256_slli_epi64((v).first, n), _mm256_slli_epi64((v).second, n)})
#define SIMD_SHR(v, n) \
    ((avx2_dual){_mm256_srli_epi64((v).first, n), _mm256_srli_epi64((v).second, n)})
#define SIMD_DECODE decode_avx2_dual
#define SIMD_STORE_PAIR store_avx2_dual_pair
#define SIMD_BOOTSTRAP encode_bootstrap
#define SIMD_USE_BOOTSTRAP(plan, count, initial, distance) use_avx2_bootstrap(plan, initial)
#include "seed_simd_kernel.inc"

/* Whole cache-line output stripes allow the write-combining buffers to
 * combine two adjacent 32-byte non-temporal stores. */
static AVX2 inline void store_avx2_stream(uint64_t *output, size_t stride,
                                        __m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i ab_lo = _mm256_unpacklo_epi64(a, b), ab_hi = _mm256_unpackhi_epi64(a, b);
    const __m256i cd_lo = _mm256_unpacklo_epi64(c, d), cd_hi = _mm256_unpackhi_epi64(c, d);
    _mm256_stream_si256((__m256i *)output, _mm256_permute2x128_si256(ab_lo, cd_lo, 0x20));
    _mm256_stream_si256((__m256i *)(output + stride), _mm256_permute2x128_si256(ab_hi, cd_hi, 0x20));
    _mm256_stream_si256((__m256i *)(output + 2 * stride), _mm256_permute2x128_si256(ab_lo, cd_lo, 0x31));
    _mm256_stream_si256((__m256i *)(output + 3 * stride), _mm256_permute2x128_si256(ab_hi, cd_hi, 0x31));
}

#define SIMD_NAME encode_avx2_stream
#define SIMD_TARGET AVX2
#define SIMD_VECTOR __m256i
#define SIMD_LANES 4
#define SIMD_SPLAT _mm256_set1_epi64x
#define SIMD_LOAD(words) _mm256_loadu_si256((const __m256i_u *)(words))
#define SIMD_AND _mm256_and_si256
#define SIMD_MERGE(h, m, key) _mm256_or_si256(_mm256_and_si256(h, m), key)
#define SIMD_SHL _mm256_slli_epi64
#define SIMD_SHR _mm256_srli_epi64
#define SIMD_DECODE decode_avx2
#define SIMD_STORE store_avx2_stream
#define SIMD_BOOTSTRAP encode_bootstrap
#define SIMD_USE_BOOTSTRAP(plan, count, initial, distance) use_avx2_bootstrap(plan, initial)
#define SIMD_STREAMING 1
#include "seed_simd_kernel.inc"

#ifndef AVX2_STREAM_MIN_KEYS
#define AVX2_STREAM_MIN_KEYS (8u * 1024u * 1024u)
#endif

enum { AVX2_DUAL_MIN_KEYS = 8192, AVX2_DUAL_MAX_KEYS = 262144 };

static void encode_avx2_dispatch(const spaced_seed_plan *plan, const char *dna,
                                 uint64_t *output, size_t count, size_t distance) {
    if (count >= AVX2_STREAM_MIN_KEYS) {
        encode_avx2_stream(plan, dna, output, count, distance);
    } else if (distance == 3 && count >= AVX2_DUAL_MIN_KEYS && count <= AVX2_DUAL_MAX_KEYS) {
        encode_avx2_dual(plan, dna, output, count);
    } else {
        encode_avx2(plan, dna, output, count, distance);
    }
}

static AVX512 bool valid_avx512(const char *dna, size_t length) {
    const __m512i table = _mm512_broadcast_i32x4(
        _mm_loadu_si128((const __m128i_u *)upper_by_nibble));
    const __m512i mask = _mm512_set1_epi8((char)0xdf);
    while (length >= 64) {
        const __m512i bytes = _mm512_loadu_si512(dna);
        const __m512i uppercase = _mm512_and_si512(bytes, mask);
        const __m512i expected = _mm512_shuffle_epi8(table, bytes);
        if (_mm512_cmpeq_epi8_mask(uppercase, expected) != UINT64_MAX) return false;
        dna += 64;
        length -= 64;
    }
    return valid_scalar(dna, length);
}

static AVX512 inline __m512i decode_avx512(const char *base, size_t stride) {
    const __m512i bytes = _mm512_setr_epi64(
        load_eight(base), load_eight(base + stride), load_eight(base + 2 * stride),
        load_eight(base + 3 * stride), load_eight(base + 4 * stride),
        load_eight(base + 5 * stride), load_eight(base + 6 * stride),
        load_eight(base + 7 * stride));
    const __m512i table = _mm512_broadcast_i32x4(
        _mm_loadu_si128((const __m128i_u *)code_by_nibble));
    return _mm512_shuffle_epi8(table, bytes);
}

/* Each pair holds two consecutive keys per stripe. Form four-key halves for
 * two stripes, then join the corresponding halves into contiguous stores. */
static AVX512 inline void store_avx512_pair(uint64_t *output, size_t stride,
                                           __m512i ab, __m512i cd, __m512i ef,
                                           __m512i gh, __m512i select) {
    const __m512i first = _mm512_permutex2var_epi64(ab, select, cd);
    const __m512i second = _mm512_permutex2var_epi64(ef, select, gh);
    const __m512i first_stripe = _mm512_setr_epi64(0, 1, 2, 3, 8, 9, 10, 11);
    const __m512i second_stripe = _mm512_setr_epi64(4, 5, 6, 7, 12, 13, 14, 15);
    _mm512_store_si512(output, _mm512_permutex2var_epi64(first, first_stripe, second));
    _mm512_store_si512(output + 2 * stride, _mm512_permutex2var_epi64(first, second_stripe, second));
}

static AVX512 inline void store_avx512(uint64_t *output, size_t stride,
                                      __m512i a, __m512i b, __m512i c, __m512i d,
                                      __m512i e, __m512i f, __m512i g, __m512i h) {
    const __m512i ab_lo = _mm512_unpacklo_epi64(a, b), ab_hi = _mm512_unpackhi_epi64(a, b);
    const __m512i cd_lo = _mm512_unpacklo_epi64(c, d), cd_hi = _mm512_unpackhi_epi64(c, d);
    const __m512i ef_lo = _mm512_unpacklo_epi64(e, f), ef_hi = _mm512_unpackhi_epi64(e, f);
    const __m512i gh_lo = _mm512_unpacklo_epi64(g, h), gh_hi = _mm512_unpackhi_epi64(g, h);
    const __m512i lower_stripes = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i upper_stripes = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    store_avx512_pair(output, stride, ab_lo, cd_lo, ef_lo, gh_lo, lower_stripes);
    store_avx512_pair(output + stride, stride, ab_hi, cd_hi, ef_hi, gh_hi, lower_stripes);
    store_avx512_pair(output + 4 * stride, stride, ab_lo, cd_lo, ef_lo, gh_lo, upper_stripes);
    store_avx512_pair(output + 5 * stride, stride, ab_hi, cd_hi, ef_hi, gh_hi, upper_stripes);
}

#define SIMD_NAME encode_avx512
#define SIMD_TARGET AVX512
#define SIMD_VECTOR __m512i
#define SIMD_LANES 8
#define SIMD_SPLAT _mm512_set1_epi64
#define SIMD_LOAD _mm512_loadu_si512
#define SIMD_AND _mm512_and_si512
/* VPTERNLOGQ with 0xea computes (h & m) | key. */
#define SIMD_MERGE(h, m, key) _mm512_ternarylogic_epi64(h, m, key, 0xea)
#define SIMD_SHL _mm512_slli_epi64
#define SIMD_SHR _mm512_srli_epi64
#define SIMD_DECODE decode_avx512
#define SIMD_STORE store_avx512
#include "seed_simd_kernel.inc"
#endif

#if SEED_NEON || SEED_WASM
#if SEED_NEON
typedef uint64x2_t vec128;
#define SIMD_SPLAT vdupq_n_u64
#define SIMD_LOAD vld1q_u64
#define SIMD_AND vandq_u64
#define SIMD_MERGE(h, m, key) vorrq_u64(vandq_u64(h, m), key)
#define SIMD_SHL vshlq_n_u64
#define SIMD_SHR vshrq_n_u64

static bool valid_simd128(const char *dna, size_t length) {
    const uint8x16_t table = vld1q_u8(upper_by_nibble);
    while (length >= 16) {
        const uint8x16_t bytes = vld1q_u8((const uint8_t *)dna);
        const uint8x16_t uppercase = vandq_u8(bytes, vdupq_n_u8(0xdf));
        const uint8x16_t expected = vqtbl1q_u8(table, vandq_u8(bytes, vdupq_n_u8(15)));
        if (vminvq_u8(vceqq_u8(uppercase, expected)) != 255) return false;
        dna += 16;
        length -= 16;
    }
    return valid_scalar(dna, length);
}

static inline vec128 decode_simd128(const char *base, size_t stride) {
    const uint8x16_t bytes = vcombine_u8(vld1_u8((const uint8_t *)base),
                                         vld1_u8((const uint8_t *)(base + stride)));
    return vreinterpretq_u64_u8(vqtbl1q_u8(vld1q_u8(code_by_nibble),
                                          vandq_u8(bytes, vdupq_n_u8(15))));
}

static inline void store_pair128(uint64_t *output, size_t stride, vec128 a, vec128 b) {
    vst1q_u64(output, vzip1q_u64(a, b));
    vst1q_u64(output + stride, vzip2q_u64(a, b));
}
#else
typedef v128_t vec128;
#define SIMD_SPLAT wasm_i64x2_splat
#define SIMD_LOAD wasm_v128_load
#define SIMD_AND wasm_v128_and
#define SIMD_MERGE(h, m, key) wasm_v128_or(wasm_v128_and(h, m), key)
#define SIMD_SHL wasm_i64x2_shl
#define SIMD_SHR wasm_u64x2_shr

static inline v128_t valid_wasm_bytes(const char *dna, v128_t table) {
    const v128_t bytes = wasm_v128_load(dna);
    const v128_t uppercase = wasm_v128_and(bytes, wasm_u8x16_splat(0xdf));
    const v128_t expected = wasm_i8x16_swizzle(table, wasm_v128_and(bytes, wasm_u8x16_splat(15)));
    return wasm_i8x16_eq(uppercase, expected);
}

static bool valid_simd128(const char *dna, size_t length) {
    const v128_t table = wasm_v128_load(upper_by_nibble);
    while (length >= 64) {
        const v128_t a = valid_wasm_bytes(dna, table);
        const v128_t b = valid_wasm_bytes(dna + 16, table);
        const v128_t c = valid_wasm_bytes(dna + 32, table);
        const v128_t d = valid_wasm_bytes(dna + 48, table);
        const v128_t all = wasm_v128_and(wasm_v128_and(a, b), wasm_v128_and(c, d));
        if (!wasm_i8x16_all_true(all)) return false;
        dna += 64;
        length -= 64;
    }
    while (length >= 16) {
        if (!wasm_i8x16_all_true(valid_wasm_bytes(dna, table))) return false;
        dna += 16;
        length -= 16;
    }
    return valid_scalar(dna, length);
}

static inline vec128 decode_simd128(const char *base, size_t stride) {
    const v128_t bytes = wasm_v128_load64_lane(base + stride, wasm_v128_load64_zero(base), 1);
    return wasm_i8x16_swizzle(wasm_v128_load(code_by_nibble),
                             wasm_v128_and(bytes, wasm_u8x16_splat(15)));
}

/* Gather four adjacent startup windows in four 32-bit lanes. */
static inline v128_t append_start(v128_t keys, const char *dna, v128_t table) {
    const v128_t bytes = wasm_v128_load32_zero(dna);
    const v128_t digits = wasm_i8x16_swizzle(table, wasm_v128_and(bytes, wasm_u8x16_splat(15)));
    const v128_t expanded = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(digits));
    return wasm_v128_or(wasm_i32x4_shl(keys, 2), expanded);
}

static v128_t bootstrap_wasm_half(const char *dna, const size_t *offsets,
                                 size_t selected, v128_t table) {
    v128_t keys = wasm_i32x4_splat(0);
    while (selected >= 4) {
        v128_t bytes = wasm_v128_load32_zero(dna + offsets[0]);
        bytes = wasm_v128_load32_lane(dna + offsets[1], bytes, 1);
        bytes = wasm_v128_load32_lane(dna + offsets[2], bytes, 2);
        bytes = wasm_v128_load32_lane(dna + offsets[3], bytes, 3);
        const v128_t digits = wasm_i8x16_swizzle(table, wasm_v128_and(bytes, wasm_u8x16_splat(15)));
        const v128_t words = wasm_i8x16_shuffle(digits, digits,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        /* Each top byte receives its four codes with weights 64, 16, 4, 1.
         * Lower bytes have sums of at most 63 and cannot carry into it. */
        const v128_t next = wasm_u32x4_shr(wasm_i32x4_mul(words, wasm_i32x4_splat(0x40100401)), 24);
        keys = wasm_v128_or(wasm_i32x4_shl(keys, 8), next);
        offsets += 4;
        selected -= 4;
    }
    for (size_t i = 0; i < selected; ++i) {
        keys = append_start(keys, dna + offsets[i], table);
    }
    return keys;
}

static void bootstrap_wasm(const spaced_seed_plan *plan, const char *dna,
                            size_t available, size_t count, uint64_t *keys) {
    (void)available;
    const v128_t table = wasm_v128_load(code_by_nibble);
    const size_t high = plan->weight > 16 ? plan->weight - 16 : 0;
    const v128_t first = bootstrap_wasm_half(dna, plan->offsets, high, table);
    const v128_t second = bootstrap_wasm_half(dna, plan->offsets + high, plan->weight - high, table);
    uint32_t upper[4], lower[4];
    wasm_v128_store(upper, first);
    wasm_v128_store(lower, second);
    for (size_t i = 0; i < count; ++i) {
        keys[i] = ((uint64_t)upper[i] << 32) | lower[i];
    }
}

static inline void store_pair128(uint64_t *output, size_t stride, vec128 a, vec128 b) {
    wasm_v128_store(output, wasm_i64x2_shuffle(a, b, 0, 2));
    wasm_v128_store(output + stride, wasm_i64x2_shuffle(a, b, 1, 3));
}
#endif

static inline void store_simd128(uint64_t *output, size_t stride,
                                 vec128 a, vec128 b, vec128 c, vec128 d) {
    store_pair128(output, stride, a, b);
    store_pair128(output + 2, stride, c, d);
}

#define SIMD_NAME encode_simd128
#define SIMD_TARGET
#define SIMD_VECTOR vec128
#define SIMD_LANES 2
#define SIMD_DECODE decode_simd128
#define SIMD_STORE store_simd128
#if SEED_WASM
#define SIMD_BOOTSTRAP bootstrap_wasm
#define SIMD_USE_BOOTSTRAP(plan, count, initial, distance) \
    ((count) >= 4 && (distance) >= 3 && (plan)->weight >= 8)
#endif
#include "seed_simd_kernel.inc"
#endif

#if SEED_WASM
typedef struct vec128_pair {
    v128_t first;
    v128_t second;
} vec128_pair;

static inline vec128_pair splat_pair(uint64_t value) {
    const v128_t v = wasm_i64x2_splat(value);
    return (vec128_pair){v, v};
}

static inline vec128_pair load_pair(const uint64_t *words) {
    return (vec128_pair){wasm_v128_load(words), wasm_v128_load(words + 2)};
}

static inline vec128_pair and_pair(vec128_pair a, vec128_pair b) {
    return (vec128_pair){wasm_v128_and(a.first, b.first), wasm_v128_and(a.second, b.second)};
}

static inline vec128_pair merge_pair(vec128_pair h, vec128_pair m, vec128_pair key) {
    return (vec128_pair){wasm_v128_or(wasm_v128_and(h.first, m.first), key.first),
                         wasm_v128_or(wasm_v128_and(h.second, m.second), key.second)};
}

static inline vec128_pair shift_left_pair(vec128_pair a, int n) {
    return (vec128_pair){wasm_i64x2_shl(a.first, n), wasm_i64x2_shl(a.second, n)};
}

static inline vec128_pair shift_right_pair(vec128_pair a, int n) {
    return (vec128_pair){wasm_u64x2_shr(a.first, n), wasm_u64x2_shr(a.second, n)};
}

static inline vec128_pair decode_pair(const char *base, size_t stride) {
    return (vec128_pair){decode_simd128(base, stride), decode_simd128(base + 2 * stride, stride)};
}

static inline void store_wasm_pair(uint64_t *output, size_t stride, vec128_pair a, vec128_pair b) {
    store_pair128(output, stride, a.first, b.first);
    store_pair128(output + 2 * stride, stride, a.second, b.second);
}

#define SIMD_NAME encode_wasm_four
#define SIMD_TARGET
#define SIMD_VECTOR vec128_pair
#define SIMD_LANES 4
#define SIMD_SPLAT splat_pair
#define SIMD_LOAD load_pair
#define SIMD_AND and_pair
#define SIMD_MERGE merge_pair
#define SIMD_SHL shift_left_pair
#define SIMD_SHR shift_right_pair
#define SIMD_DECODE decode_pair
#define SIMD_STORE_PAIR store_wasm_pair
#define SIMD_BOOTSTRAP bootstrap_wasm
#define SIMD_USE_BOOTSTRAP(plan, count, initial, distance) \
    ((count) >= 4 && (distance) >= 3 && (plan)->weight >= 8)
#include "seed_simd_kernel.inc"

static void encode_wasm_dispatch(const spaced_seed_plan *plan, const char *dna, uint64_t *output,
                                 size_t count, size_t distance) {
    if (count >= 8192) {
        encode_wasm_four(plan, dna, output, count, distance);
    } else {
        encode_simd128(plan, dna, output, count, distance);
    }
}
#endif

typedef struct simd_backend {
    const char *name;
    bool (*valid)(const char *, size_t);
    void (*encode)(const spaced_seed_plan *, const char *, uint64_t *, size_t, size_t);
} simd_backend;

static const simd_backend *choose_simd(const spaced_seed_plan *plan) {
    if (plan == NULL || plan->max_distance > 4) return NULL;
#if SEED_X86
    static const simd_backend avx512 = {"AVX-512", valid_avx512, encode_avx512};
    static const simd_backend avx2 = {"AVX2", valid_avx2, encode_avx2_dispatch};
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return &avx512;
    if (__builtin_cpu_supports("avx2")) return &avx2;
#elif SEED_NEON || SEED_WASM
#if SEED_NEON
    static const simd_backend simd128 = {"NEON", valid_simd128, encode_simd128};
#else
    static const simd_backend simd128 = {"Wasm SIMD128", valid_simd128, encode_wasm_dispatch};
#endif
    return &simd128;
#endif
    return NULL;
}

spaced_seed_status spaced_seed_init(spaced_seed_plan *plan, const char *pattern, size_t length) {
    if (plan == NULL || (pattern == NULL && length != 0)) return SPACED_SEED_INVALID_ARGUMENT;
    spaced_seed_plan result = {0};
    result.span = length;
    for (size_t i = 0; i < length; ++i) {
        if (pattern[i] == '-') continue;
        if (pattern[i] != '#' || result.weight == 32) return SPACED_SEED_INVALID_PATTERN;
        result.offsets[result.weight++] = i;
        if (length <= BOOTSTRAP_MAX_SPAN) {
            result.bootstrap_masks[i / 32] |= UINT64_C(3) << (2 * (31 - i % 32));
            if (i >= 32) result.bootstrap_tail_shift += 2;
        }
    }
    if (result.weight == 0) return SPACED_SEED_INVALID_PATTERN;
    for (size_t j = 1; j < result.weight; ++j) {
        const size_t distance = result.offsets[j] - result.offsets[j - 1];
        if (result.max_distance < distance) result.max_distance = distance;
        if (distance <= 4) {
            result.masks[distance - 1] |= UINT64_C(3) << (2 * (result.weight - j));
        }
    }
    *plan = result;
    return SPACED_SEED_OK;
}

size_t spaced_seed_output_size(const spaced_seed_plan *plan, size_t input_size) {
    return plan && plan->weight && input_size >= plan->span ? input_size - plan->span + 1 : 0;
}

spaced_seed_status spaced_seed_encode(const spaced_seed_plan *plan, const char *dna,
                                      size_t length, uint64_t *output, size_t capacity,
                                      spaced_seed_backend backend) {
    if (!plan || !plan->weight || (!dna && length) ||
        (backend != SPACED_SEED_AUTOMATIC && backend != SPACED_SEED_SCALAR)) {
        return SPACED_SEED_INVALID_ARGUMENT;
    }
    const size_t count = spaced_seed_output_size(plan, length);
    if (capacity < count) return SPACED_SEED_OUTPUT_TOO_SMALL;
    if (!output && count) return SPACED_SEED_INVALID_ARGUMENT;

    const simd_backend *simd = backend == SPACED_SEED_AUTOMATIC ? choose_simd(plan) : NULL;
    const bool valid = simd ? simd->valid(dna, length) : valid_scalar(dna, length);
    if (!valid) return SPACED_SEED_INVALID_DNA;
    if (simd) {
        const size_t distance = plan->max_distance ? plan->max_distance : 1;
        simd->encode(plan, dna, output, count, distance);
    } else {
        encode_scalar(plan, dna, output, count);
    }
    return SPACED_SEED_OK;
}

const char *spaced_seed_backend_name(const spaced_seed_plan *plan) {
    const simd_backend *simd = choose_simd(plan);
    return simd ? simd->name : "Scalar";
}
