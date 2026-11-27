use super::{CODE_BY_NIBBLE, UPPERCASE_BY_NIBBLE};
use crate::{Seed, valid_scalar};
use core::arch::aarch64::*;

#[target_feature(enable = "neon")]
fn valid(dna: &[u8]) -> bool {
    let mut chunks = dna.chunks_exact(16);
    // The table and each full input chunk contain 16 bytes.
    unsafe {
        let table = vld1q_u8(UPPERCASE_BY_NIBBLE.as_ptr());
        let uppercase_mask = vdupq_n_u8(0xdf);
        let nibble_mask = vdupq_n_u8(0x0f);
        for chunk in &mut chunks {
            let raw = vld1q_u8(chunk.as_ptr());
            let expected = vqtbl1q_u8(table, vandq_u8(raw, nibble_mask));
            let uppercase = vandq_u8(raw, uppercase_mask);
            if vminvq_u8(vceqq_u8(uppercase, expected)) != u8::MAX {
                return false;
            }
        }
    }
    valid_scalar(chunks.remainder())
}

#[inline]
#[target_feature(enable = "neon")]
fn splat(value: u64) -> uint64x2_t {
    vdupq_n_u64(value)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load(address: *const u64) -> uint64x2_t {
    unsafe { vld1q_u64(address) }
}

#[inline]
#[target_feature(enable = "neon")]
fn and(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    vandq_u64(a, b)
}

#[inline]
#[target_feature(enable = "neon")]
fn merge(history: uint64x2_t, mask: uint64x2_t, newest: uint64x2_t) -> uint64x2_t {
    vorrq_u64(vandq_u64(history, mask), newest)
}

#[inline]
#[target_feature(enable = "neon")]
fn shift_left<const BITS: i32>(bits: uint64x2_t) -> uint64x2_t {
    vshlq_n_u64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "neon")]
fn shift_right<const BITS: i32>(bits: uint64x2_t) -> uint64x2_t {
    vshrq_n_u64::<BITS>(bits)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn decode(dna: *const u8, stride: usize) -> uint64x2_t {
    // Each lane receives eight consecutive bytes from its own stripe.
    unsafe {
        let bytes = vcombine_u8(vld1_u8(dna), vld1_u8(dna.add(stride)));
        let table = vld1q_u8(CODE_BY_NIBBLE.as_ptr());
        vreinterpretq_u64_u8(vqtbl1q_u8(table, vandq_u8(bytes, vdupq_n_u8(0x0f))))
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_four(
    output: *mut u64,
    stride: usize,
    a: uint64x2_t,
    b: uint64x2_t,
    c: uint64x2_t,
    d: uint64x2_t,
) {
    unsafe {
        vst1q_u64(output, vzip1q_u64(a, b));
        vst1q_u64(output.add(2), vzip1q_u64(c, d));
        vst1q_u64(output.add(stride), vzip2q_u64(a, b));
        vst1q_u64(output.add(stride + 2), vzip2q_u64(c, d));
    }
}

rolling_kernel!("neon", uint64x2_t, 2, four, false);
