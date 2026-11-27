use super::{CODE_BY_NIBBLE, UPPERCASE_BY_NIBBLE};
use crate::{Seed, valid_scalar};
use core::arch::wasm32::*;

#[inline]
#[target_feature(enable = "simd128")]
fn valid_mask(raw: v128, table: v128, uppercase_mask: v128, nibble_mask: v128) -> v128 {
    let expected = i8x16_swizzle(table, v128_and(raw, nibble_mask));
    i8x16_eq(v128_and(raw, uppercase_mask), expected)
}

#[target_feature(enable = "simd128")]
fn valid(dna: &[u8]) -> bool {
    let mut blocks = dna.chunks_exact(64);
    let mut tail = blocks.remainder().chunks_exact(16);
    // The table and each vector load contain 16 bytes. Every block has four vectors.
    unsafe {
        let table = v128_load(UPPERCASE_BY_NIBBLE.as_ptr().cast());
        let uppercase_mask = u8x16_splat(0xdf);
        let nibble_mask = u8x16_splat(0x0f);
        for block in &mut blocks {
            let p = block.as_ptr();
            let a = valid_mask(v128_load(p.cast()), table, uppercase_mask, nibble_mask);
            let b = valid_mask(
                v128_load(p.add(16).cast()),
                table,
                uppercase_mask,
                nibble_mask,
            );
            let c = valid_mask(
                v128_load(p.add(32).cast()),
                table,
                uppercase_mask,
                nibble_mask,
            );
            let d = valid_mask(
                v128_load(p.add(48).cast()),
                table,
                uppercase_mask,
                nibble_mask,
            );
            if !i8x16_all_true(v128_and(v128_and(a, b), v128_and(c, d))) {
                return false;
            }
        }
        for chunk in &mut tail {
            let raw = v128_load(chunk.as_ptr().cast());
            if !i8x16_all_true(valid_mask(raw, table, uppercase_mask, nibble_mask)) {
                return false;
            }
        }
    }
    valid_scalar(tail.remainder())
}

#[inline]
#[target_feature(enable = "simd128")]
fn splat(value: u64) -> v128 {
    u64x2_splat(value)
}

#[inline]
#[target_feature(enable = "simd128")]
unsafe fn load(address: *const u64) -> v128 {
    unsafe { v128_load(address.cast()) }
}

#[inline]
#[target_feature(enable = "simd128")]
fn and(a: v128, b: v128) -> v128 {
    v128_and(a, b)
}

#[inline]
#[target_feature(enable = "simd128")]
fn merge(history: v128, mask: v128, newest: v128) -> v128 {
    v128_or(v128_and(history, mask), newest)
}

#[inline]
#[target_feature(enable = "simd128")]
fn shift_left<const BITS: u32>(bits: v128) -> v128 {
    i64x2_shl(bits, BITS)
}

#[inline]
#[target_feature(enable = "simd128")]
fn shift_right<const BITS: u32>(bits: v128) -> v128 {
    u64x2_shr(bits, BITS)
}

#[inline]
#[target_feature(enable = "simd128")]
unsafe fn decode(dna: *const u8, stride: usize) -> v128 {
    // Each lane receives eight consecutive bytes from its own stripe.
    unsafe {
        let first = v128_load64_zero(dna.cast());
        let bytes = v128_load64_lane::<1>(first, dna.add(stride).cast());
        let table = v128_load(CODE_BY_NIBBLE.as_ptr().cast());
        i8x16_swizzle(table, v128_and(bytes, u8x16_splat(0x0f)))
    }
}

#[inline]
#[target_feature(enable = "simd128")]
unsafe fn store_four(output: *mut u64, stride: usize, a: v128, b: v128, c: v128, d: v128) {
    unsafe {
        v128_store(output.cast(), i64x2_shuffle::<0, 2>(a, b));
        v128_store(output.add(2).cast(), i64x2_shuffle::<0, 2>(c, d));
        v128_store(output.add(stride).cast(), i64x2_shuffle::<1, 3>(a, b));
        v128_store(output.add(stride + 2).cast(), i64x2_shuffle::<1, 3>(c, d));
    }
}

#[inline]
#[target_feature(enable = "simd128")]
unsafe fn append_start(keys: v128, dna: *const u8, table: v128) -> v128 {
    let bytes = unsafe { v128_load32_zero(dna.cast()) };
    let digits = i8x16_swizzle(table, v128_and(bytes, u8x16_splat(0x0f)));
    let expanded = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(digits));
    v128_or(i32x4_shl(keys, 2), expanded)
}

#[inline]
#[target_feature(enable = "simd128")]
unsafe fn bootstrap_half(dna: *const u8, offsets: &[usize], table: v128) -> v128 {
    let (groups, tail) = offsets.as_chunks::<4>();
    let mut keys = u32x4_splat(0);
    for &[a, b, c, d] in groups {
        // Load one selected position across the four adjacent windows into each word.
        let bytes = unsafe {
            let bytes = v128_load32_zero(dna.add(a).cast());
            let bytes = v128_load32_lane::<1>(bytes, dna.add(b).cast());
            let bytes = v128_load32_lane::<2>(bytes, dna.add(c).cast());
            v128_load32_lane::<3>(bytes, dna.add(d).cast())
        };
        let digits = i8x16_swizzle(table, v128_and(bytes, u8x16_splat(0x0f)));
        // The transpose groups four consecutive base codes for each startup window.
        let words =
            i8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(digits, digits);
        // Each code is at most 3. This product adds the four codes with weights
        // 64, 16, 4, and 1 in the top byte; no lower byte can carry into it.
        let group = u32x4_shr(i32x4_mul(words, u32x4_splat(0x4010_0401)), 24);
        keys = v128_or(i32x4_shl(keys, 8), group);
    }
    for &offset in tail {
        keys = unsafe { append_start(keys, dna.add(offset), table) };
    }
    keys
}

/// Seed four adjacent initial windows in parallel.
/// The caller supplies four complete windows for every selected seed position.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn encode_bootstrap(seed: &Seed, dna: &[u8], keys: &mut [u64]) {
    let offsets = &seed.offsets[..seed.weight];
    let (high, low) = offsets.split_at(seed.weight.saturating_sub(16));
    let mut upper = [0u32; 4];
    let mut lower = [0u32; 4];
    // Each selected position starts four input bytes, one in each initial window.
    // The two output arrays each reserve 16 bytes for their respective vector.
    unsafe {
        let table = v128_load(CODE_BY_NIBBLE.as_ptr().cast());
        let first = bootstrap_half(dna.as_ptr(), high, table);
        let second = bootstrap_half(dna.as_ptr(), low, table);
        v128_store(upper.as_mut_ptr().cast(), first);
        v128_store(lower.as_mut_ptr().cast(), second);
    }
    for ((key, hi), lo) in keys.iter_mut().zip(upper).zip(lower) {
        *key = (u64::from(hi) << 32) | u64::from(lo);
    }
}

rolling_kernel!("simd128", v128, 2, wasm_two, true);

const FOUR_STRIPE_MIN_KEYS: usize = 8192;

mod four_stripe {
    use super::valid;
    use crate::Seed;
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    struct Pair(v128, v128);

    #[inline]
    #[target_feature(enable = "simd128")]
    fn splat(value: u64) -> Pair {
        let word = u64x2_splat(value);
        Pair(word, word)
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn load(address: *const u64) -> Pair {
        unsafe { Pair(v128_load(address.cast()), v128_load(address.add(2).cast())) }
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn and(a: Pair, b: Pair) -> Pair {
        Pair(v128_and(a.0, b.0), v128_and(a.1, b.1))
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn merge(history: Pair, mask: Pair, newest: Pair) -> Pair {
        Pair(
            v128_or(v128_and(history.0, mask.0), newest.0),
            v128_or(v128_and(history.1, mask.1), newest.1),
        )
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn shift_left<const BITS: u32>(bits: Pair) -> Pair {
        Pair(i64x2_shl(bits.0, BITS), i64x2_shl(bits.1, BITS))
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn shift_right<const BITS: u32>(bits: Pair) -> Pair {
        Pair(u64x2_shr(bits.0, BITS), u64x2_shr(bits.1, BITS))
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn decode(dna: *const u8, stride: usize) -> Pair {
        unsafe {
            Pair(
                super::decode(dna, stride),
                super::decode(dna.add(2 * stride), stride),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn store_pair(output: *mut u64, stride: usize, a: Pair, b: Pair) {
        // Each vector contributes two adjacent keys to two independent stripes.
        unsafe {
            v128_store(output.cast(), i64x2_shuffle::<0, 2>(a.0, b.0));
            v128_store(output.add(stride).cast(), i64x2_shuffle::<1, 3>(a.0, b.0));
            v128_store(
                output.add(2 * stride).cast(),
                i64x2_shuffle::<0, 2>(a.1, b.1),
            );
            v128_store(
                output.add(3 * stride).cast(),
                i64x2_shuffle::<1, 3>(a.1, b.1),
            );
        }
    }

    rolling_kernel!("simd128", Pair, 4, wasm_four, true);
}
