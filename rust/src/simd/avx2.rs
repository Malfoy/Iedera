use super::{CODE_BY_NIBBLE, UPPERCASE_BY_NIBBLE};
use crate::{Seed, valid_scalar};
use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
fn valid(dna: &[u8]) -> bool {
    let mut chunks = dna.chunks_exact(32);
    // The lookup table has 16 bytes, and each full input chunk has 32 bytes.
    unsafe {
        let table =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(UPPERCASE_BY_NIBBLE.as_ptr().cast()));
        let uppercase_mask = _mm256_set1_epi8(0xdfu8 as i8);
        for chunk in &mut chunks {
            let raw = _mm256_loadu_si256(chunk.as_ptr().cast());
            let expected = _mm256_shuffle_epi8(table, raw);
            let uppercase = _mm256_and_si256(raw, uppercase_mask);
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(uppercase, expected)) != -1 {
                return false;
            }
        }
    }
    valid_scalar(chunks.remainder())
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(value: u64) -> __m256i {
    _mm256_set1_epi64x(value as i64)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(address: *const u64) -> __m256i {
    unsafe { _mm256_loadu_si256(address.cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn and(a: __m256i, b: __m256i) -> __m256i {
    _mm256_and_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn merge(history: __m256i, mask: __m256i, newest: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_and_si256(history, mask), newest)
}

#[inline]
#[target_feature(enable = "avx2")]
fn shift_left<const BITS: i32>(bits: __m256i) -> __m256i {
    _mm256_slli_epi64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "avx2")]
fn shift_right<const BITS: i32>(bits: __m256i) -> __m256i {
    _mm256_srli_epi64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode(dna: *const u8, stride: usize) -> __m256i {
    // Each lane receives eight consecutive bytes from its own stripe.
    unsafe {
        let bytes = _mm256_setr_epi64x(
            dna.cast::<i64>().read_unaligned(),
            dna.add(stride).cast::<i64>().read_unaligned(),
            dna.add(2 * stride).cast::<i64>().read_unaligned(),
            dna.add(3 * stride).cast::<i64>().read_unaligned(),
        );
        let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(CODE_BY_NIBBLE.as_ptr().cast()));
        _mm256_shuffle_epi8(table, bytes)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_pair(dna: *const u8, stride: usize) -> __m256i {
    // Read exactly two bytes per stripe at the end of the vector run.
    unsafe {
        let bytes = _mm256_setr_epi64x(
            i64::from(dna.cast::<u16>().read_unaligned()),
            i64::from(dna.add(stride).cast::<u16>().read_unaligned()),
            i64::from(dna.add(2 * stride).cast::<u16>().read_unaligned()),
            i64::from(dna.add(3 * stride).cast::<u16>().read_unaligned()),
        );
        let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(CODE_BY_NIBBLE.as_ptr().cast()));
        _mm256_shuffle_epi8(table, bytes)
    }
}

#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn pack_bootstrap_word(dna: &[u8]) -> u64 {
    let mut padded = [0u8; 32];
    let data = if dna.len() < padded.len() {
        padded[..dna.len()].copy_from_slice(dna);
        padded.as_ptr()
    } else {
        dna.as_ptr()
    };
    // The pointer addresses either a complete input chunk or its padded copy.
    let (bytes, table) = unsafe {
        (
            _mm256_loadu_si256(data.cast()),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(CODE_BY_NIBBLE.as_ptr().cast())),
        )
    };
    let digits = _mm256_shuffle_epi8(table, bytes);
    let pairs = _mm256_maddubs_epi16(digits, _mm256_set1_epi16(0x0104));
    let quads = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x00010010));
    let reverse = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 8, 4, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ));
    let packed = _mm256_shuffle_epi8(quads, reverse);
    let upper = _mm_cvtsi128_si32(_mm256_castsi256_si128(packed)) as u32;
    let lower = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(packed)) as u32;
    (u64::from(upper) << 32) | u64::from(lower)
}

/// Compute up to four starting keys from two overlapping packed words.
///
/// The caller must check AVX2, BMI2, a seed span of at most 61 and a complete
/// input window for each output key. `keys` must be nonempty.
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn encode_bootstrap(seed: &Seed, dna: &[u8], keys: &mut [u64]) {
    let mut high = pack_bootstrap_word(dna);
    let mut low = if seed.offsets[seed.weight - 1] + keys.len() > 32 {
        pack_bootstrap_word(&dna[32..])
    } else {
        0
    };
    let [high_mask, low_mask] = seed.bootstrap_masks;
    for key in keys {
        // The shift can be 64 only when all selected positions are in `low`.
        let upper = if high_mask == 0 {
            0
        } else {
            _pext_u64(high, high_mask) << seed.bootstrap_tail_shift
        };
        *key = upper | _pext_u64(low, low_mask);
        high = (high << 2) | (low >> 62);
        low <<= 2;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_pair(output: *mut u64, stride: usize, a: __m256i, b: __m256i) {
    let ab_lo = _mm256_unpacklo_epi64(a, b);
    let ab_hi = _mm256_unpackhi_epi64(a, b);
    // The upper halves can go directly to memory with VEXTRACTI128.
    unsafe {
        _mm_store_si128(output.cast(), _mm256_castsi256_si128(ab_lo));
        _mm_store_si128(output.add(stride).cast(), _mm256_castsi256_si128(ab_hi));
        _mm_store_si128(
            output.add(2 * stride).cast(),
            _mm256_extracti128_si256::<1>(ab_lo),
        );
        _mm_store_si128(
            output.add(3 * stride).cast(),
            _mm256_extracti128_si256::<1>(ab_hi),
        );
    }
}

rolling_kernel!("avx2", __m256i, 4, pair, true);

// Narrower stripes reduce scalar tail work on short inputs. Full-width cached
// stripes perform better as the output grows, until streaming stores take over.
const PARTIAL_BLOCK_LIMIT_KEYS: usize = 8192;
const DUAL_MAX_KEYS: usize = 262_144;
const STREAM_MIN_KEYS: usize = 8 * 1024 * 1024;

#[inline]
fn use_dual_stripes(distance: usize, count: usize) -> bool {
    // Two AVX2 register chains lift the distance-three throughput for cached outputs.
    distance == 3 && (PARTIAL_BLOCK_LIMIT_KEYS..=DUAL_MAX_KEYS).contains(&count)
}

mod streaming {
    use super::{and, decode, load, merge, shift_left, shift_right, splat, valid};
    use crate::Seed;
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_four(
        output: *mut u64,
        stride: usize,
        a: __m256i,
        b: __m256i,
        c: __m256i,
        d: __m256i,
    ) {
        let ab_lo = _mm256_unpacklo_epi64(a, b);
        let ab_hi = _mm256_unpackhi_epi64(a, b);
        let cd_lo = _mm256_unpacklo_epi64(c, d);
        let cd_hi = _mm256_unpackhi_epi64(c, d);
        // Each stripe starts on a cache line. Consecutive calls write its two halves.
        unsafe {
            _mm256_stream_si256(
                output.cast(),
                _mm256_permute2x128_si256::<0x20>(ab_lo, cd_lo),
            );
            _mm256_stream_si256(
                output.add(stride).cast(),
                _mm256_permute2x128_si256::<0x20>(ab_hi, cd_hi),
            );
            _mm256_stream_si256(
                output.add(2 * stride).cast(),
                _mm256_permute2x128_si256::<0x31>(ab_lo, cd_lo),
            );
            _mm256_stream_si256(
                output.add(3 * stride).cast(),
                _mm256_permute2x128_si256::<0x31>(ab_hi, cd_hi),
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn fence() {
        // _mm_sfence requires unsafe on the minimum supported Rust 1.89.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence()
        };
    }

    rolling_kernel!("avx2", __m256i, 4, stream, true);
}

mod dual {
    use super::valid;
    use crate::Seed;
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    struct Pair(__m256i, __m256i);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn splat(value: u64) -> Pair {
        let word = super::splat(value);
        Pair(word, word)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load(address: *const u64) -> Pair {
        unsafe { Pair(super::load(address), super::load(address.add(4))) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn and(a: Pair, b: Pair) -> Pair {
        Pair(super::and(a.0, b.0), super::and(a.1, b.1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn merge(history: Pair, mask: Pair, newest: Pair) -> Pair {
        Pair(
            super::merge(history.0, mask.0, newest.0),
            super::merge(history.1, mask.1, newest.1),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn shift_left<const BITS: i32>(bits: Pair) -> Pair {
        Pair(
            super::shift_left::<BITS>(bits.0),
            super::shift_left::<BITS>(bits.1),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn shift_right<const BITS: i32>(bits: Pair) -> Pair {
        Pair(
            super::shift_right::<BITS>(bits.0),
            super::shift_right::<BITS>(bits.1),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn decode(dna: *const u8, stride: usize) -> Pair {
        unsafe {
            Pair(
                super::decode(dna, stride),
                super::decode(dna.add(4 * stride), stride),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_pair(output: *mut u64, stride: usize, a: Pair, b: Pair) {
        unsafe {
            super::store_pair(output, stride, a.0, b.0);
            super::store_pair(output.add(4 * stride), stride, a.1, b.1);
        }
    }

    rolling_encoder!("avx2", Pair, 8, dual, true);

    /// Requires AVX2, three historical keys, and a full output slice.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run(
        seed: &Seed,
        dna: &[u8],
        output: &mut [u64],
    ) -> Result<(), crate::Error> {
        if !valid(dna) {
            return Err(crate::Error::InvalidDna);
        }
        encode::<3, false>(seed, dna, output);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, IEDERA_ALTERNATE_PATTERN, IEDERA_PATTERN, Kernel};

    fn random_dna(length: usize) -> Vec<u8> {
        let mut state = 2026u64;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGTacgt"[(state & 7) as usize]
            })
            .collect()
    }

    #[test]
    fn cached_dispatch_boundaries_match_scalar() {
        let counts = [
            PARTIAL_BLOCK_LIMIT_KEYS - 1,
            PARTIAL_BLOCK_LIMIT_KEYS,
            PARTIAL_BLOCK_LIMIT_KEYS + 1,
            DUAL_MAX_KEYS - 1,
            DUAL_MAX_KEYS,
            DUAL_MAX_KEYS + 1,
        ];
        for distance in 1..=4 {
            assert_eq!(
                counts.map(|count| use_dual_stripes(distance, count)),
                [
                    false,
                    distance == 3,
                    distance == 3,
                    distance == 3,
                    distance == 3,
                    false
                ],
            );
        }
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut dna = random_dna(DUAL_MAX_KEYS + IEDERA_ALTERNATE_PATTERN.len());
        for pattern in [IEDERA_PATTERN, IEDERA_ALTERNATE_PATTERN] {
            let seed = Seed::new(pattern).unwrap();
            for count in counts {
                let input = &dna[..count + pattern.len() - 1];
                let mut expected = vec![0; count];
                let mut output = vec![17; count + 2];
                seed.encode(input, &mut expected, Backend::Scalar).unwrap();
                unsafe { run(&seed, input, &mut output[1..=count]) }.unwrap();
                assert_eq!(&output[1..=count], expected);
                assert_eq!([output[0], output[count + 1]], [17, 17]);
            }
        }

        let count = PARTIAL_BLOCK_LIMIT_KEYS;
        let input = &mut dna[..count + IEDERA_PATTERN.len() - 1];
        input[102] = b'N';
        let mut output = vec![17; count];
        let seed = Seed::new(IEDERA_PATTERN).unwrap();
        assert_eq!(
            unsafe { run(&seed, input, &mut output) },
            Err(crate::Error::InvalidDna)
        );
        assert!(output.iter().all(|&key| key == 17));
    }

    #[test]
    fn forced_streaming_for_all_output_alignments() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let dna = random_dna(320);
        for pattern in [IEDERA_PATTERN, IEDERA_ALTERNATE_PATTERN, "--#-##", "#"] {
            let seed = Seed::new(pattern).unwrap();
            for length in 0..dna.len() {
                let input = &dna[..length];
                let count = seed.output_size(length);
                let mut expected = vec![0; count];
                seed.encode(input, &mut expected, Backend::Scalar).unwrap();
                for offset in 0..8 {
                    let mut output = vec![17; offset + count + 2];
                    unsafe { streaming::run(&seed, input, &mut output[offset..offset + count]) }
                        .unwrap();
                    assert!(output[..offset].iter().all(|&key| key == 17));
                    assert_eq!(&output[offset..offset + count], expected);
                    assert_eq!(&output[offset + count..], [17, 17]);
                }
            }
        }
    }

    #[test]
    #[ignore = "allocates 128 MiB across two output buffers"]
    fn streaming_threshold_matches_scalar() {
        let seed = Seed::new(IEDERA_PATTERN).unwrap();
        if seed.backend() != Kernel::Avx2 {
            return;
        }
        let length = STREAM_MIN_KEYS + IEDERA_PATTERN.len() + 62;
        let dna = random_dna(length);
        let mut expected = vec![0; seed.output_size(length)];
        let mut output = vec![0; expected.len()];
        seed.encode(&dna, &mut expected, Backend::Scalar).unwrap();
        seed.encode(&dna, &mut output, Backend::Automatic).unwrap();
        assert_eq!(output, expected);
    }
}
