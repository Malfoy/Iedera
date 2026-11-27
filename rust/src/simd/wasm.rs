use super::{CODE_BY_NIBBLE, UPPERCASE_BY_NIBBLE};
use crate::{Seed, valid_scalar};
use core::arch::wasm32::*;

#[target_feature(enable = "simd128")]
fn valid(dna: &[u8]) -> bool {
    let mut chunks = dna.chunks_exact(16);
    // The table and each full input chunk contain 16 bytes.
    unsafe {
        let table = v128_load(UPPERCASE_BY_NIBBLE.as_ptr().cast());
        let uppercase_mask = u8x16_splat(0xdf);
        let nibble_mask = u8x16_splat(0x0f);
        for chunk in &mut chunks {
            let raw = v128_load(chunk.as_ptr().cast());
            let expected = i8x16_swizzle(table, v128_and(raw, nibble_mask));
            let uppercase = v128_and(raw, uppercase_mask);
            if !i8x16_all_true(i8x16_eq(uppercase, expected)) {
                return false;
            }
        }
    }
    valid_scalar(chunks.remainder())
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

rolling_kernel!("simd128", v128, 2, four, false);
