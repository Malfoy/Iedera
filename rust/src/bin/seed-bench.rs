use spaced_seed::{Backend, IEDERA_PATTERN, Seed};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

fn benchmark(seed: &Seed, dna: &[u8], output: &mut [u64], backend: Backend, work: usize) -> f64 {
    let rounds = (work / output.len()).max(1);
    let keys = rounds as f64 * output.len() as f64;
    seed.encode(dna, output, backend).unwrap();
    let mut samples = [0.0; 7];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..rounds {
            seed.encode(dna, black_box(output), backend).unwrap();
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / keys;
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let size = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(65_536);
    let pattern = args.next();
    let pattern = pattern.as_deref().unwrap_or(IEDERA_PATTERN);
    if args.next().is_some() {
        return Err("usage: seed-bench [bases] [pattern]".into());
    }
    let seed = Seed::new(pattern)?;
    let count = seed.output_size(size);
    if count == 0 {
        return Err("input is shorter than the pattern".into());
    }

    let mut state = 2026u64;
    let dna: Vec<_> = (0..size)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            b"ACGT"[(state & 3) as usize]
        })
        .collect();
    let mut output = vec![0; count];
    let mut reference = vec![0; count];
    seed.encode(&dna, &mut reference, Backend::Scalar)?;
    let simd = benchmark(&seed, &dna, &mut output, Backend::Automatic, 1 << 24);
    if output != reference {
        return Err("automatic and scalar outputs differ".into());
    }
    let scalar = benchmark(&seed, &dna, &mut output, Backend::Scalar, 1 << 19);

    println!("{pattern}  {size} bases  {count} keys");
    println!(
        "{:<11} {simd:.3} ns/key  {:.3} Mkeys/s",
        seed.backend().to_string(),
        1000.0 / simd
    );
    println!(
        "Scalar      {scalar:.3} ns/key  {:.3} Mkeys/s",
        1000.0 / scalar
    );
    println!("{:.3}x speedup", scalar / simd);
    Ok(())
}
