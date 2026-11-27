# Iedera spaced-seed encoder

Encode every complete DNA window as a 64-bit word in input order. The library
exposes a C11 API, a C++20 wrapper around the C kernels, and a standalone Rust
crate with native intrinsics and no dependencies.

## Patterns and encoding

| Constant | Span | Selected bases | Pattern |
| --- | ---: | ---: | --- |
| `IEDERA_PATTERN` | 50 | 32 | `#######--###--#-###-#--##-#-#--#-#-###-#--###-####` |
| `IEDERA_ALTERNATE_PATTERN` | 52 | 32 | `######-#-#-##--#--##-##-#--###---###--#-#-##--######` |

The 50-base seed is the worked example. The other seed appears in the page's
HTML source. The library also accepts custom patterns with 1–32 `#` symbols
and any number of `-` symbols. A `#` selects a base and a `-` skips it.
[Iedera encoding example](https://bioinfo.univ-lille.fr/yass/iedera_encode_spaced_seeds.html)

Each selected base contributes two bits. `A`, `C`, `G` and `T` encode as
`0`, `1`, `2` and `3`. The leftmost selected base occupies the most
significant used bits. For example, pattern `#-##` applied to `ACGT`
selects `AGT` and produces `11`. Uppercase and lowercase can be mixed.
Other bytes, including `N`, produce an error before output is written.
Call the encoder once per sequence record. The APIs take raw sequence bytes.

The caller allocates the output buffer. The number of keys is
`max(0, input length - pattern span + 1)`. Output index `i` corresponds
to the window starting at input index `i`.

## SIMD backends

| Target | Kernel | Selection |
| --- | --- | --- |
| x86-64 | AVX-512F + AVX-512BW, eight streams | Runtime CPU and OS feature detection |
| x86-64 | AVX2, four or eight streams | Runtime fallback on GCC, Clang, and Rust |
| AArch64 | Arm NEON, two streams | Little-endian builds with NEON enabled |
| WebAssembly | SIMD128, two or four streams | Build with SIMD128 enabled |
| Any | Scalar | Available explicitly and as a fallback |

SIMD kernels handle up to three skipped bases between adjacent selections.
For each new window, a lane shifts earlier codewords by two bits, takes the
fields assigned to each lookback distance, and inserts the incoming base.
The buffers are written in window order. Short sequences can use scalar
rolling for part or all of the output. Patterns with larger gaps use direct
scalar extraction. On x86-64 with AVX2 and BMI2, the kernel can initialize
several rolling windows from two packed words using `PEXT`. AVX2 stores
extract the upper halves directly after pairing consecutive windows.

On short AVX2 inputs, the encoder can finish each stripe with a two-, four-,
or six-step SIMD block. It uses full eight-step blocks for larger cached
outputs. Patterns with a maximum lookback of three bases use eight streams
from 8,192 through 262,144 keys. At 64 MiB of keys, AVX2 uses non-temporal
stores with 64-byte-aligned stripes. WebAssembly SIMD128 combines four
validation vectors before checking the result, processing 64 input bytes per
check. With a maximum lookback of three or four bases, it can initialize four
adjacent windows in parallel, packing four selected bases per vector multiply.
It uses four rolling streams at 8,192 output keys and two on shorter inputs.

## C and C++ builds

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Set `-DSPACED_SEED_BUILD_CPP=OFF` for a C-only build. The C library target
is `spaced_seed_c`. The C++ library target is `spaced_seed` and links the
C library. A standalone C program can also build with
`cc -O3 -std=c11 -I. example.c spaced_seed.c -o example`.

### C example

```c
#include "spaced_seed_c.h"

spaced_seed_status encode_dna(const char *dna, size_t length,
                              uint64_t *keys, size_t capacity) {
    static const char pattern[] = SPACED_SEED_IEDERA_PATTERN;
    spaced_seed_plan seed;
    spaced_seed_status status = spaced_seed_init(&seed, pattern, sizeof(pattern) - 1);
    if (status != SPACED_SEED_OK) return status;

    /* The caller can use spaced_seed_output_size(&seed, length) to size keys. */
    return spaced_seed_encode(&seed, dna, length, keys, capacity, SPACED_SEED_AUTOMATIC);
}
```

Reuse an initialized `spaced_seed_plan` across calls for the same pattern.
Use `SPACED_SEED_SCALAR` to force direct scalar extraction and
`spaced_seed_backend_name` to inspect automatic selection.

### C++ example

```cpp
#include "spaced_seed.h"
#include <vector>

std::vector<std::uint64_t> encode_dna(std::string_view dna) {
    const spaced_seed::Seed seed(spaced_seed::iedera_pattern);
    std::vector<std::uint64_t> keys(seed.output_size(dna.size()));
    seed.encode(dna, keys);
    return keys;
}
```

`Seed` reports invalid patterns, input, or insufficient output space with
`std::invalid_argument`. Pass `spaced_seed::Backend::scalar` to force
scalar extraction.

## Rust

The Rust crate requires Rust 1.89 or later. Run it directly from the repository
with Cargo.

```sh
cargo test --release --manifest-path rust/Cargo.toml
```

```rust
use spaced_seed::{Backend, Error, Seed, IEDERA_PATTERN};

fn encode_dna(dna: &[u8]) -> Result<Vec<u64>, Error> {
    let seed = Seed::new(IEDERA_PATTERN)?;
    let mut keys = vec![0; seed.output_size(dna.len())];
    seed.encode(dna, &mut keys, Backend::Automatic)?;
    Ok(keys)
}
```

## WebAssembly

For C, set `-msimd128` at compile and link time. The CMake option
`SPACED_SEED_WASM_SIMD` supplies the flag on Emscripten and WASI targets.
The C++ API additionally needs C++ exception support in the toolchain.

```sh
# WASI SDK using the C API
"$WASI_SDK_PATH/bin/clang" -O3 -msimd128 spaced_seed.c seed_c_test.c -o seed_c_test.wasm

# Rust builds a SIMD-enabled library for use in a WebAssembly application
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --lib \
  --manifest-path rust/Cargo.toml --target wasm32-unknown-unknown
```

Run the WebAssembly module in a SIMD128-capable runtime. Use
`-DSPACED_SEED_WASM_SIMD=OFF` for a scalar CMake build, or omit the Rust
`target-feature` flag for a scalar Rust build.
[WebAssembly SIMD with Emscripten](https://emscripten.org/docs/porting/simd.html)

The full CMake build with C++ was verified with WASI SDK 34. Use the flags
below to enable the exception runtime in that SDK.

```sh
eh_flags='-fwasm-exceptions -mllvm -wasm-use-legacy-eh=false'
cmake -S . -B build-wasi -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$WASI_SDK_PATH/share/cmake/wasi-sdk-p1.cmake" \
  -DCMAKE_C_FLAGS="$eh_flags" -DCMAKE_CXX_FLAGS="$eh_flags" \
  -DCMAKE_CXX_STANDARD_LIBRARIES=-lunwind
cmake --build build-wasi -j
```

## Benchmark

```sh
./build/seed_bench 65536
./build/seed_bench 65536 '######-#-#-##--#--##-##-#--###---###--#-#-##--######'
cargo run --release --manifest-path rust/Cargo.toml --bin seed-bench -- 65536
```

The C++ benchmark times the shared C kernels on one thread. It validates input,
writes every key, and verifies the automatic output against the scalar
reference. The reported statistic is median elapsed time per key. On x86-64 it
also reports TSC ticks on the processor's fixed reference clock. Measuring
actual core cycles requires a hardware performance counter.

Example results for the 50-base pattern on one pinned Core i9-13950HX
performance core, with Clang 21 and Rust 1.97 release builds. Times include
validation and ordered output stores.

| Input bases | C/C++ AVX2, ns/key | Rust AVX2, ns/key |
| ---: | ---: | ---: |
| 150 | 0.604 | 0.781 |
| 240 | 0.422 | 0.518 |
| 65,536 | 0.212 | 0.213 |
| 1,048,576 | 0.267 | 0.269 |
| 16,777,216 | 0.291 | 0.294 |

Under Node 24 on the same machine, the Wasm SIMD128 build took 1.060 ns/key
in C/C++ and 1.079 ns/key in Rust on a 150-base input. Both took 0.473 ns/key
at 65,536 bases. The AVX-512 and Arm NEON tests below validate keys under
emulation.

The tests compare both Iedera patterns and custom patterns against scalar
extraction. They check byte validation, short inputs, output boundaries, and
different alignments. The suites were run on native x86-64, in an emulated
AVX-512 guest and AArch64 NEON guest, and in Node's WASI runtime.
