use super::{CODE_BY_NIBBLE, UPPERCASE_BY_NIBBLE};
use crate::{Seed, valid_scalar};
use core::arch::x86_64::*;

#[target_feature(enable = "avx512f,avx512bw")]
fn valid(dna: &[u8]) -> bool {
    let mut chunks = dna.chunks_exact(64);
    // Each table lookup receives its own 16-byte lane, and each load reads a full chunk.
    unsafe {
        let table = _mm512_broadcast_i32x4(_mm_loadu_si128(UPPERCASE_BY_NIBBLE.as_ptr().cast()));
        let uppercase_mask = _mm512_set1_epi8(0xdfu8 as i8);
        for chunk in &mut chunks {
            let raw = _mm512_loadu_si512(chunk.as_ptr().cast());
            let expected = _mm512_shuffle_epi8(table, raw);
            let uppercase = _mm512_and_si512(raw, uppercase_mask);
            if _mm512_cmpeq_epi8_mask(uppercase, expected) != u64::MAX {
                return false;
            }
        }
    }
    valid_scalar(chunks.remainder())
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn splat(value: u64) -> __m512i {
    _mm512_set1_epi64(value as i64)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn load(address: *const u64) -> __m512i {
    unsafe { _mm512_loadu_si512(address.cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn and(a: __m512i, b: __m512i) -> __m512i {
    _mm512_and_si512(a, b)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn merge(history: __m512i, mask: __m512i, newest: __m512i) -> __m512i {
    // The truth table for (history & mask) | newest.
    _mm512_ternarylogic_epi64::<0xea>(history, mask, newest)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn shift_left<const BITS: u32>(bits: __m512i) -> __m512i {
    _mm512_slli_epi64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn shift_right<const BITS: u32>(bits: __m512i) -> __m512i {
    _mm512_srli_epi64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn decode(dna: *const u8, stride: usize) -> __m512i {
    // Each lane receives eight consecutive bytes from its own stripe.
    unsafe {
        let bytes = _mm512_setr_epi64(
            dna.cast::<i64>().read_unaligned(),
            dna.add(stride).cast::<i64>().read_unaligned(),
            dna.add(2 * stride).cast::<i64>().read_unaligned(),
            dna.add(3 * stride).cast::<i64>().read_unaligned(),
            dna.add(4 * stride).cast::<i64>().read_unaligned(),
            dna.add(5 * stride).cast::<i64>().read_unaligned(),
            dna.add(6 * stride).cast::<i64>().read_unaligned(),
            dna.add(7 * stride).cast::<i64>().read_unaligned(),
        );
        let table = _mm512_broadcast_i32x4(_mm_loadu_si128(CODE_BY_NIBBLE.as_ptr().cast()));
        _mm512_shuffle_epi8(table, bytes)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn store_two_stripes(
    output: *mut u64,
    stride: usize,
    pairs: [__m512i; 4],
    quad_indices: __m512i,
) {
    let lo = _mm512_permutex2var_epi64(pairs[0], quad_indices, pairs[1]);
    let hi = _mm512_permutex2var_epi64(pairs[2], quad_indices, pairs[3]);
    let first = _mm512_shuffle_i64x2::<0x44>(lo, hi);
    let second = _mm512_shuffle_i64x2::<0xee>(lo, hi);
    unsafe {
        _mm512_store_si512(output.cast(), first);
        _mm512_store_si512(output.add(2 * stride).cast(), second);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)] // One input vector per row of the transpose.
unsafe fn store_eight(
    output: *mut u64,
    stride: usize,
    a: __m512i,
    b: __m512i,
    c: __m512i,
    d: __m512i,
    e: __m512i,
    f: __m512i,
    g: __m512i,
    h: __m512i,
) {
    let even = [
        _mm512_unpacklo_epi64(a, b),
        _mm512_unpacklo_epi64(c, d),
        _mm512_unpacklo_epi64(e, f),
        _mm512_unpacklo_epi64(g, h),
    ];
    let odd = [
        _mm512_unpackhi_epi64(a, b),
        _mm512_unpackhi_epi64(c, d),
        _mm512_unpackhi_epi64(e, f),
        _mm512_unpackhi_epi64(g, h),
    ];
    let low_lanes = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let high_lanes = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    unsafe {
        store_two_stripes(output, stride, even, low_lanes);
        store_two_stripes(output.add(stride), stride, odd, low_lanes);
        store_two_stripes(output.add(4 * stride), stride, even, high_lanes);
        store_two_stripes(output.add(5 * stride), stride, odd, high_lanes);
    }
}

rolling_kernel!("avx512f,avx512bw", __m512i, 8, eight, false);
