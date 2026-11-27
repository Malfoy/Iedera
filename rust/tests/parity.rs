use spaced_seed::{Backend, Error, IEDERA_ALTERNATE_PATTERN, IEDERA_PATTERN, Kernel, Seed};

fn reference(dna: &[u8], pattern: &str) -> Vec<u64> {
    dna.windows(pattern.len())
        .map(|window| {
            window
                .iter()
                .zip(pattern.bytes())
                .filter(|(_, symbol)| *symbol == b'#')
                .fold(0, |key, (&base, _)| {
                    (key << 2)
                        | match base.to_ascii_uppercase() {
                            b'A' => 0,
                            b'C' => 1,
                            b'G' => 2,
                            b'T' => 3,
                            _ => unreachable!(),
                        }
                })
        })
        .collect()
}

fn random(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state as usize
}

fn compared(seed: &Seed, dna: &[u8], expected: &[u64], start: usize, backend: Backend) {
    let sentinel = 0x1234_5678_9abc_def0;
    let mut output = vec![sentinel; start + expected.len() + 1];
    assert_eq!(seed.output_size(dna.len()), expected.len());
    assert_eq!(seed.encode(dna, &mut output[start..], backend), Ok(()));
    assert_eq!(&output[start..start + expected.len()], expected);
    assert!(output[..start].iter().all(|&key| key == sentinel));
    assert_eq!(output[start + expected.len()], sentinel);
}

#[test]
fn ordered_full_width_and_random_patterns() {
    let mut state = 2026;
    let dna: Vec<_> = (0..9000)
        .map(|_| b"ACGTacgt"[random(&mut state) & 7])
        .collect();
    for pattern in [
        IEDERA_PATTERN,
        IEDERA_ALTERNATE_PATTERN,
        "-#--",
        "##",
        "#-##",
        "-#---##-",
        "#-----#",
    ] {
        let seed = Seed::new(pattern).unwrap();
        assert_eq!(seed.output_size(usize::MAX), usize::MAX - pattern.len() + 1);
        for length in (0..150).chain([8190, 8191, 8192].map(|offset| pattern.len() + offset)) {
            let input = &dna[1..1 + length];
            let expected = reference(input, pattern);
            for start in 0..8 {
                compared(&seed, input, &expected, start, Backend::Automatic);
            }
            compared(&seed, input, &expected, 1, Backend::Scalar);
        }
    }

    for _ in 0..160 {
        let weight = 1 + random(&mut state) % 32;
        let mut pattern = "-".repeat(random(&mut state) % 4);
        pattern.push('#');
        for _ in 1..weight {
            pattern.push_str(&"-".repeat(random(&mut state) % 4));
            pattern.push('#');
        }
        pattern.push_str(&"-".repeat(random(&mut state) % 4));
        let length = 100 + random(&mut state) % 300;
        let expected = reference(&dna[..length], &pattern);
        let seed = Seed::new(&pattern).unwrap();
        compared(&seed, &dna[..length], &expected, 1, Backend::Automatic);
    }

    let all_t = [b't'; 300];
    let seed = Seed::new(IEDERA_PATTERN).unwrap();
    let expected = vec![u64::MAX; seed.output_size(all_t.len())];
    compared(&seed, &all_t, &expected, 1, Backend::Automatic);
}

#[test]
fn packed_bootstrap_boundaries() {
    let mut state = 2026;
    let dna: Vec<_> = (0..260)
        .map(|_| b"ACGTacgt"[random(&mut state) & 7])
        .collect();
    for pattern in [
        "#".repeat(32),
        "-".repeat(28) + "#---#-#",
        "-".repeat(32) + "##--#",
        "-".repeat(30) + &"#".repeat(31),
        "-".repeat(30) + &"#".repeat(32),
        "-".repeat(65) + "#-##",
    ] {
        let seed = Seed::new(&pattern).unwrap();
        for length in pattern.len()..pattern.len() + 100 {
            let input = &dna[..length];
            compared(
                &seed,
                input,
                &reference(input, &pattern),
                3,
                Backend::Automatic,
            );
        }
    }
}

#[test]
fn errors_do_not_write_output() {
    for invalid in ["", "---", "#@#", "#######é#", &"#".repeat(33)] {
        assert_eq!(Seed::new(invalid).unwrap_err(), Error::InvalidPattern);
    }
    let seed = Seed::new(IEDERA_PATTERN).unwrap();
    let mut output = [123u64; 251];
    for backend in [Backend::Automatic, Backend::Scalar] {
        for byte in 0..=255 {
            if b"ACGTacgt".contains(&byte) {
                continue;
            }
            for position in [
                0, 15, 16, 31, 32, 47, 48, 63, 64, 255, 256, 271, 272, 287, 288, 299,
            ] {
                let mut dna = [b't'; 300];
                dna[position] = byte;
                assert_eq!(
                    seed.encode(&dna, &mut output, backend),
                    Err(Error::InvalidDna)
                );
                assert!(output.iter().all(|&key| key == 123));
            }
        }
        assert_eq!(
            seed.encode(&[b'A'; 300], &mut output[..250], backend),
            Err(Error::OutputTooSmall)
        );
        assert_eq!(seed.encode(b"N", &mut [], backend), Err(Error::InvalidDna));
        assert_eq!(seed.encode(b"", &mut [], backend), Ok(()));
    }
}

#[test]
fn backend_reports_shape_and_runtime_support() {
    assert_eq!(Seed::new("#----#").unwrap().backend(), Kernel::Scalar);
    let seed = Seed::new(IEDERA_PATTERN).unwrap();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_eq!(seed.backend(), Kernel::WasmSimd128);
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    assert_eq!(seed.backend(), Kernel::Neon);
    eprintln!("Iedera kernel selected: {}", seed.backend());
}
