#include "spaced_seed.h"

#include <stdexcept>

namespace spaced_seed {

Seed::Seed(std::string_view pattern) {
    if (spaced_seed_init(&plan_, pattern.data(), pattern.size()) != SPACED_SEED_OK) {
        throw std::invalid_argument("seed must use # and - with 1 to 32 selected bases");
    }
}

std::size_t Seed::output_size(std::size_t input_size) const noexcept {
    return spaced_seed_output_size(&plan_, input_size);
}

std::string_view Seed::backend_name() const noexcept {
    return spaced_seed_backend_name(&plan_);
}

void Seed::encode(std::string_view dna, std::span<std::uint64_t> output, Backend backend) const {
    const auto mode = backend == Backend::automatic ? SPACED_SEED_AUTOMATIC : SPACED_SEED_SCALAR;
    switch (spaced_seed_encode(&plan_, dna.data(), dna.size(), output.data(), output.size(), mode)) {
        case SPACED_SEED_OK: return;
        case SPACED_SEED_INVALID_DNA:
            throw std::invalid_argument("DNA must contain only A, C, G and T");
        case SPACED_SEED_OUTPUT_TOO_SMALL:
            throw std::invalid_argument("output buffer is too small");
        default:
            throw std::invalid_argument("invalid spaced-seed argument");
    }
}

} // namespace spaced_seed
