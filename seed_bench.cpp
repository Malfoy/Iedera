#include "spaced_seed.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <x86intrin.h>
#define SEED_TSC 1
#else
#define SEED_TSC 0
#endif

namespace {

using spaced_seed::Backend;
using Key = std::uint64_t;

struct Measurement {
    double ns_per_key;
    double tsc_ticks_per_key;
};

std::uint64_t timestamp() {
#if SEED_TSC
    _mm_lfence();
    const auto ticks = __rdtsc();
    _mm_lfence();
    return ticks;
#else
    return 0;
#endif
}

Measurement benchmark(const spaced_seed::Seed& seed, std::string_view dna,
                      std::span<Key> output, Backend backend, std::size_t work) {
    using Clock = std::chrono::steady_clock;
    const auto rounds = std::max<std::size_t>(1, work / output.size());
    std::array<Measurement, 7> samples;
    seed.encode(dna, output, backend);
    for (auto& sample : samples) {
        const auto start = Clock::now();
        const auto start_ticks = timestamp();
        for (std::size_t round = 0; round < rounds; ++round) {
            seed.encode(dna, output, backend);
        }
        const auto ticks = timestamp() - start_ticks;
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
        const auto keys = static_cast<double>(rounds) * output.size();
        sample = {elapsed.count() / keys, ticks / keys};
    }
    std::sort(samples.begin(), samples.end(), [](Measurement a, Measurement b) {
        return a.ns_per_key < b.ns_per_key;
    });
    return samples[samples.size() / 2];
}

void print(std::string_view label, Measurement rate) {
    std::cout << label << "  " << rate.ns_per_key << " ns/key  "
              << 1000.0 / rate.ns_per_key << " Mkeys/s";
#if SEED_TSC
    std::cout << "  " << rate.tsc_ticks_per_key << " TSC ticks/key";
#endif
    std::cout << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::size_t size = 1u << 16;
        if (argc > 3) {
            throw std::invalid_argument("usage: seed_bench [bases] [pattern]");
        }
        if (argc > 1) {
            const std::string_view arg(argv[1]);
            const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), size);
            if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size()) {
                throw std::invalid_argument("bases must be a positive integer");
            }
        }
        const auto pattern = argc > 2 ? std::string_view(argv[2]) : spaced_seed::iedera_pattern;
        const spaced_seed::Seed seed(pattern);
        const auto count = seed.output_size(size);
        if (count == 0) {
            throw std::invalid_argument("input is shorter than the pattern");
        }

        std::uint64_t state = 2026;
        std::string dna(size, 'A');
        for (char& base : dna) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            base = "ACGT"[state & 3];
        }
        std::vector<Key> output(count);
        std::vector<Key> reference(count);
        seed.encode(dna, reference, Backend::scalar);
        const auto automatic = benchmark(seed, dna, output, Backend::automatic, 1u << 24);
        if (output != reference) {
            throw std::runtime_error("automatic and scalar outputs differ");
        }
        const auto scalar = benchmark(seed, dna, output, Backend::scalar, 1u << 19);
        std::cout << pattern << "  " << size << " bases  " << count << " keys\n";
        std::cout << std::fixed << std::setprecision(3);
        print(seed.backend_name(), automatic);
        print("Scalar", scalar);
        std::cout << scalar.ns_per_key / automatic.ns_per_key << "x speedup\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
