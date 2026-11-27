use crate::{Seed, base_code};

const STEPS: usize = 8;
const CODE_BY_NIBBLE: [u8; 16] = [0, 0, 0, 1, 3, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0];
const UPPERCASE_BY_NIBBLE: [u8; 16] = [
    255, b'A', 255, b'C', b'T', 255, 255, b'G', 255, 255, 255, 255, 255, 255, 255, 255,
];

fn prepare<const LANES: usize, const DISTANCE: usize>(
    seed: &Seed,
    dna: &[u8],
    output: &mut [u64],
    accelerated: bool,
    align_keys: usize,
    step: usize,
) -> Option<(usize, usize)> {
    let initial = DISTANCE.min(output.len());
    initialize_keys(seed, dna, &mut output[..initial], accelerated);

    let alignment = (output.as_ptr() as usize / size_of::<u64>() + DISTANCE) % align_keys;
    let prefix = DISTANCE + (align_keys - alignment) % align_keys;
    let usable = output.len().saturating_sub(prefix);
    let stride = usable / (LANES * step) * step;
    if usable < LANES * STEPS {
        finish_scalar::<DISTANCE>(seed, dna, output, initial, output.len());
        return None;
    }
    finish_scalar::<DISTANCE>(seed, dna, output, initial, prefix);
    Some((prefix, stride))
}

fn finish_scalar<const DISTANCE: usize>(
    seed: &Seed,
    dna: &[u8],
    output: &mut [u64],
    begin: usize,
    end: usize,
) {
    let last = seed.offsets[seed.weight - 1];
    for i in begin..end {
        let mut key = base_code(dna[i + last]);
        for distance in 1..=DISTANCE {
            key |= (output[i - distance] << 2) & seed.masks[distance - 1];
        }
        output[i] = key;
    }
}

#[inline]
fn accelerated_bootstrap_available<const DISTANCE: usize>(seed: &Seed, count: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // The span plus three additional windows must fit in two packed words.
        count != 0 && seed.span <= 61 && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        count >= 4 && DISTANCE >= 3 && seed.weight >= 8
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )))]
    {
        let _ = (seed, count);
        false
    }
}

#[inline]
fn initialize_keys(seed: &Seed, dna: &[u8], keys: &mut [u64], accelerated: bool) {
    #[cfg(target_arch = "x86_64")]
    if accelerated {
        // The AVX2 caller has checked BMI2 and the supported seed span.
        unsafe { avx2::encode_bootstrap(seed, dna, keys) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if accelerated {
        // The seed has at least four complete windows from this start.
        unsafe { wasm::encode_bootstrap(seed, dna, keys) };
        return;
    }
    let _ = accelerated;
    for (i, key) in keys.iter_mut().enumerate() {
        *key = seed.encode_word(&dna[i..]);
    }
}

#[inline]
fn initialize_history<const LANES: usize, const DISTANCE: usize>(
    seed: &Seed,
    dna: &[u8],
    output: &[u64],
    prefix: usize,
    stride: usize,
    accelerated: bool,
) -> [[u64; LANES]; DISTANCE] {
    let mut words = [[0; LANES]; DISTANCE];
    for (lag, row) in words.iter_mut().enumerate() {
        row[0] = output[prefix - 1 - lag] << 2;
    }
    for lane in 1..LANES {
        let start = prefix + lane * stride - DISTANCE;
        let mut keys = [0; DISTANCE];
        initialize_keys(seed, &dna[start..], &mut keys, accelerated);
        for (row, key) in words.iter_mut().zip(keys.into_iter().rev()) {
            row[lane] = key << 2;
        }
    }
    words
}

macro_rules! store_pair_if {
    (pair, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_pair($output, $stride, $($vectors),+);
    };
    (wasm_four, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_pair_if!(pair, $output, $stride, $($vectors),+);
    };
    (dual, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_pair_if!(pair, $output, $stride, $($vectors),+);
    };
    ($stores:ident, $output:expr, $stride:expr, $($vectors:expr),+) => {};
}

macro_rules! encode_partial_pairs {
    (pair, $distance:ident, $out:expr, $newest:expr, $stride:expr, $low:expr, $masks:expr,
     $h1:ident, $h2:ident, $h3:ident, $h4:ident, $complete:ident) => {{
        for i in ($complete..$stride).step_by(2) {
            let bases = decode_pair($newest.add(i), $stride);
            let a = roll::<$distance>(and(bases, $low), $h1, $h2, $h3, $h4, $masks);
            let sa = shift_left::<2>(a);
            let b = roll::<$distance>(
                and(shift_right::<8>(bases), $low),
                sa,
                $h1,
                $h2,
                $h3,
                $masks,
            );
            store_pair($out.add(i), $stride, a, b);
            [$h1, $h2, $h3, $h4] = [shift_left::<2>(b), sa, $h1, $h2];
        }
    }};
    ($stores:ident, $($arg:tt)*) => {};
}

macro_rules! store_four_if {
    (four, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_four($output, $stride, $($vectors),+);
    };
    (stream, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_four($output, $stride, $($vectors),+);
    };
    (wasm_two, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_four_if!(four, $output, $stride, $($vectors),+);
    };
    ($stores:ident, $output:expr, $stride:expr, $($vectors:expr),+) => {};
}

macro_rules! store_eight_if {
    (eight, $output:expr, $stride:expr, $($vectors:expr),+) => {
        store_eight($output, $stride, $($vectors),+);
    };
    ($stores:ident, $output:expr, $stride:expr, $($vectors:expr),+) => {};
}

macro_rules! stripe_alignment {
    (stream, $lanes:tt, $partial:ident) => {
        8
    };
    ($stores:ident, $lanes:tt, $partial:ident) => {
        if $partial { 2 } else { $lanes }
    };
}

macro_rules! use_partial_blocks {
    (pair, $count:expr) => {
        $count < PARTIAL_BLOCK_LIMIT_KEYS
    };
    ($stores:ident, $count:expr) => {
        false
    };
}

macro_rules! dispatch_alternate_if {
    (pair, $seed:expr, $dna:expr, $output:expr) => {
        if $output.len() >= STREAM_MIN_KEYS {
            return unsafe { streaming::run($seed, $dna, $output) };
        }
        if use_dual_stripes($seed.max_distance, $output.len()) {
            return unsafe { dual::run($seed, $dna, $output) };
        }
    };
    (wasm_two, $seed:expr, $dna:expr, $output:expr) => {
        if $output.len() >= FOUR_STRIPE_MIN_KEYS {
            return unsafe { four_stripe::run($seed, $dna, $output) };
        }
    };
    ($stores:ident, $seed:expr, $dna:expr, $output:expr) => {};
}

macro_rules! finish_kernel {
    (stream, $distance:ident, $seed:expr, $dna:expr, $output:expr, $begin:expr) => {
        // The scalar tail starts on the next cache line and never reads streamed keys.
        // The fence orders all non-temporal writes before returning to the caller.
        fence();
        for (i, key) in $output[$begin..].iter_mut().enumerate() {
            *key = $seed.encode_word(&$dna[$begin + i..]);
        }
    };
    ($stores:ident, $distance:ident, $seed:expr, $dna:expr, $output:expr, $begin:expr) => {
        crate::simd::finish_scalar::<$distance>($seed, $dna, $output, $begin, $output.len());
    };
}

// Each instantiation supplies the vector operations and transposes for one ISA.
macro_rules! rolling_encoder {
    ($feature:literal, $vector:ty, $lanes:tt, $stores:ident, $accelerate_bootstrap:literal) => {
        #[inline]
        #[target_feature(enable = $feature)]
        fn roll<const DISTANCE: usize>(
            mut newest: $vector,
            h1: $vector,
            h2: $vector,
            h3: $vector,
            h4: $vector,
            masks: [$vector; 4],
        ) -> $vector {
            if DISTANCE >= 4 {
                newest = merge(h4, masks[3], newest);
            }
            if DISTANCE >= 3 {
                newest = merge(h3, masks[2], newest);
            }
            if DISTANCE >= 2 {
                newest = merge(h2, masks[1], newest);
            }
            merge(h1, masks[0], newest)
        }

        #[target_feature(enable = $feature)]
        fn encode<const DISTANCE: usize, const PARTIAL: bool>(
            seed: &Seed,
            dna: &[u8],
            output: &mut [u64],
        ) {
            let accelerated = $accelerate_bootstrap
                && crate::simd::accelerated_bootstrap_available::<DISTANCE>(seed, output.len());
            let alignment = stripe_alignment!($stores, $lanes, PARTIAL);
            let step = if PARTIAL { 2 } else { crate::simd::STEPS };
            let Some((prefix, stride)) = crate::simd::prepare::<$lanes, DISTANCE>(
                seed,
                dna,
                output,
                accelerated,
                alignment,
                step,
            ) else {
                return;
            };
            let masks = seed.masks.map(|mask| splat(mask));
            let low_bits = splat(3);
            let mut history = [splat(0); 4];
            for (lag, keys) in crate::simd::initialize_history::<$lanes, DISTANCE>(
                seed,
                dna,
                output,
                prefix,
                stride,
                accelerated,
            )
            .iter()
            .enumerate()
            {
                // The temporary array holds exactly one vector of initialized lanes.
                history[lag] = unsafe { load(keys.as_ptr()) };
            }
            let [mut h1, mut h2, mut h3, mut h4] = history;
            let last = seed.offsets[seed.weight - 1];

            // Each lane has stride complete seed windows. A block reads eight
            // newly selected bytes per lane, so all loads are within the input.
            // The initialized output covers the prefix, every stripe, and the
            // scalar tail. The prefix aligns vector stores in each stripe.
            unsafe {
                let newest = dna.as_ptr().add(prefix + last);
                let out = output.as_mut_ptr().add(prefix);
                let full = if PARTIAL {
                    stride / crate::simd::STEPS * crate::simd::STEPS
                } else {
                    stride
                };
                for i in (0..full).step_by(crate::simd::STEPS) {
                    let bases = decode(newest.add(i), stride);
                    let a = roll::<DISTANCE>(and(bases, low_bits), h1, h2, h3, h4, masks);
                    let sa = shift_left::<2>(a);
                    let b = roll::<DISTANCE>(
                        and(shift_right::<8>(bases), low_bits),
                        sa,
                        h1,
                        h2,
                        h3,
                        masks,
                    );
                    store_pair_if!($stores, out.add(i), stride, a, b);
                    let sb = shift_left::<2>(b);
                    let c = roll::<DISTANCE>(
                        and(shift_right::<16>(bases), low_bits),
                        sb,
                        sa,
                        h1,
                        h2,
                        masks,
                    );
                    let sc = shift_left::<2>(c);
                    let d = roll::<DISTANCE>(
                        and(shift_right::<24>(bases), low_bits),
                        sc,
                        sb,
                        sa,
                        h1,
                        masks,
                    );
                    let sd = shift_left::<2>(d);
                    store_pair_if!($stores, out.add(i + 2), stride, c, d);
                    store_four_if!($stores, out.add(i), stride, a, b, c, d);
                    let e = roll::<DISTANCE>(
                        and(shift_right::<32>(bases), low_bits),
                        sd,
                        sc,
                        sb,
                        sa,
                        masks,
                    );
                    let se = shift_left::<2>(e);
                    let f = roll::<DISTANCE>(
                        and(shift_right::<40>(bases), low_bits),
                        se,
                        sd,
                        sc,
                        sb,
                        masks,
                    );
                    store_pair_if!($stores, out.add(i + 4), stride, e, f);
                    let sf = shift_left::<2>(f);
                    let g = roll::<DISTANCE>(
                        and(shift_right::<48>(bases), low_bits),
                        sf,
                        se,
                        sd,
                        sc,
                        masks,
                    );
                    let sg = shift_left::<2>(g);
                    let h = roll::<DISTANCE>(
                        and(shift_right::<56>(bases), low_bits),
                        sg,
                        sf,
                        se,
                        sd,
                        masks,
                    );
                    store_pair_if!($stores, out.add(i + 6), stride, g, h);
                    store_four_if!($stores, out.add(i + 4), stride, e, f, g, h);
                    store_eight_if!($stores, out.add(i), stride, a, b, c, d, e, f, g, h);
                    [h1, h2, h3, h4] = [shift_left::<2>(h), sg, sf, se];
                }
                if PARTIAL {
                    encode_partial_pairs!(
                        $stores, DISTANCE, out, newest, stride, low_bits, masks, h1, h2, h3, h4,
                        full
                    );
                }
            }

            let tail = prefix + $lanes * stride;
            finish_kernel!($stores, DISTANCE, seed, dna, output, tail);
        }
    };
}

macro_rules! rolling_kernel {
    ($feature:literal, $vector:ty, $lanes:tt, $stores:ident, $accelerate_bootstrap:literal) => {
        rolling_encoder!($feature, $vector, $lanes, $stores, $accelerate_bootstrap);

        #[inline]
        #[target_feature(enable = $feature)]
        fn encode_by_distance<const PARTIAL: bool>(seed: &Seed, dna: &[u8], output: &mut [u64]) {
            match seed.max_distance {
                1 => encode::<1, PARTIAL>(seed, dna, output),
                2 => encode::<2, PARTIAL>(seed, dna, output),
                3 => encode::<3, PARTIAL>(seed, dna, output),
                4 => encode::<4, PARTIAL>(seed, dna, output),
                _ => unreachable!("SIMD is selected for a lookback distance of at most four"),
            }
        }

        #[target_feature(enable = $feature)]
        pub(crate) unsafe fn run(
            seed: &Seed,
            dna: &[u8],
            output: &mut [u64],
        ) -> Result<(), crate::Error> {
            dispatch_alternate_if!($stores, seed, dna, output);
            if !valid(dna) {
                return Err(crate::Error::InvalidDna);
            }
            if use_partial_blocks!($stores, output.len()) {
                encode_by_distance::<true>(seed, dna, output);
            } else {
                encode_by_distance::<false>(seed, dna, output);
            }
            Ok(())
        }
    };
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
#[cfg(target_arch = "x86_64")]
pub(super) mod avx512;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) mod wasm;
