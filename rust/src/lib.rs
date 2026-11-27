//! Ordered 64-bit codewords for Iedera spaced seeds.

use core::fmt;

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128"),
))]
mod simd;

/// The 50-base, weight-32 pattern from the Iedera worked example.
pub const IEDERA_PATTERN: &str = "#######--###--#-###-#--##-#-#--#-#-###-#--###-####";
/// The 52-base, weight-32 pattern from the Iedera page source.
pub const IEDERA_ALTERNATE_PATTERN: &str = "######-#-#-##--#--##-##-#--###---###--#-#-##--######";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Backend {
    #[default]
    Automatic,
    Scalar,
}

/// The kernel chosen for this seed in automatic mode on the current target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kernel {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    WasmSimd128,
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "AVX2",
            Self::Avx512 => "AVX-512",
            Self::Neon => "NEON",
            Self::WasmSimd128 => "Wasm SIMD128",
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidPattern,
    InvalidDna,
    OutputTooSmall,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidPattern => "seed must use # and - with 1 to 32 selected bases",
            Self::InvalidDna => "DNA must contain only A, C, G and T",
            Self::OutputTooSmall => "output buffer is too small",
        })
    }
}

impl std::error::Error for Error {}

/// An immutable plan for encoding one spaced-seed pattern.
#[derive(Clone, Debug)]
pub struct Seed {
    span: usize,
    weight: usize,
    offsets: [usize; 32],
    masks: [u64; 4],
    max_distance: usize,
    #[cfg(target_arch = "x86_64")]
    bootstrap_masks: [u64; 2],
    #[cfg(target_arch = "x86_64")]
    bootstrap_tail_shift: u32,
}

impl Seed {
    /// Compile a pattern with `#` for a selected base and `-` for a gap.
    pub fn new(pattern: &str) -> Result<Self, Error> {
        let mut seed = Self {
            span: pattern.len(),
            weight: 0,
            offsets: [0; 32],
            masks: [0; 4],
            max_distance: 1,
            #[cfg(target_arch = "x86_64")]
            bootstrap_masks: [0; 2],
            #[cfg(target_arch = "x86_64")]
            bootstrap_tail_shift: 0,
        };
        for (i, letter) in pattern.bytes().enumerate() {
            match letter {
                b'-' => (),
                b'#' if seed.weight < seed.offsets.len() => {
                    seed.offsets[seed.weight] = i;
                    seed.weight += 1;
                    #[cfg(target_arch = "x86_64")]
                    if i < 64 {
                        seed.bootstrap_masks[i / 32] |= 3 << (2 * (31 - i % 32));
                        seed.bootstrap_tail_shift += if i >= 32 { 2 } else { 0 };
                    }
                }
                _ => return Err(Error::InvalidPattern),
            }
        }
        if seed.weight == 0 {
            return Err(Error::InvalidPattern);
        }
        for rank in 1..seed.weight {
            let distance = seed.offsets[rank] - seed.offsets[rank - 1];
            seed.max_distance = seed.max_distance.max(distance);
            if distance <= seed.masks.len() {
                // At this lookback, the next selected base supplies this field.
                seed.masks[distance - 1] |= 3 << (2 * (seed.weight - rank));
            }
        }
        Ok(seed)
    }

    /// Number of complete windows in a sequence of the given length.
    pub fn output_size(&self, length: usize) -> usize {
        length.saturating_sub(self.span - 1)
    }

    /// Select the preferred available kernel for this pattern.
    ///
    /// Short inputs can use scalar rolling even when a SIMD kernel is available.
    pub fn backend(&self) -> Kernel {
        if self.max_distance > self.masks.len() {
            return Kernel::Scalar;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                return Kernel::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return Kernel::Avx2;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Kernel::Neon;
        }
        if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
            return Kernel::WasmSimd128;
        }
        Kernel::Scalar
    }

    /// Write a forward codeword for each complete input window, in window order.
    ///
    /// The first selected base occupies the most significant used bits. ASCII
    /// `A/a`, `C/c`, `G/g`, and `T/t` encode as 0, 1, 2, and 3. Other bytes
    /// result in an error before any key is written. Extra output space is left
    /// untouched.
    pub fn encode(&self, dna: &[u8], output: &mut [u64], backend: Backend) -> Result<(), Error> {
        let count = self.output_size(dna.len());
        let output = output.get_mut(..count).ok_or(Error::OutputTooSmall)?;
        let kernel = match backend {
            Backend::Automatic => self.backend(),
            Backend::Scalar => Kernel::Scalar,
        };
        // Runtime detection guarantees the features required by each kernel.
        match kernel {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => return unsafe { simd::avx2::run(self, dna, output) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => return unsafe { simd::avx512::run(self, dna, output) },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Kernel::Neon => return unsafe { simd::neon::run(self, dna, output) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Kernel::WasmSimd128 => return unsafe { simd::wasm::run(self, dna, output) },
            _ => (),
        }
        if !valid_scalar(dna) {
            return Err(Error::InvalidDna);
        }
        for (i, key) in output.iter_mut().enumerate() {
            *key = self.encode_word(&dna[i..]);
        }
        Ok(())
    }

    fn encode_word(&self, window: &[u8]) -> u64 {
        self.offsets[..self.weight]
            .iter()
            .fold(0, |key, &index| (key << 2) | base_code(window[index]))
    }
}

fn base_code(base: u8) -> u64 {
    u64::from(((base >> 1) ^ ((base >> 2) & 1)) & 3)
}

fn valid_scalar(dna: &[u8]) -> bool {
    dna.iter()
        .all(|base| matches!(base & 0xdf, b'A' | b'C' | b'G' | b'T'))
}
