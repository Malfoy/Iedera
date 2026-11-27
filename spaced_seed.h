#pragma once

#include "spaced_seed_c.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace spaced_seed {

inline constexpr std::string_view iedera_pattern = SPACED_SEED_IEDERA_PATTERN;
inline constexpr std::string_view iedera_alternate_pattern = SPACED_SEED_IEDERA_ALTERNATE_PATTERN;

enum class Backend { automatic, scalar };

class Seed {
public:
    // '#' selects a base and '-' skips it. Each key holds up to 32 bases.
    explicit Seed(std::string_view pattern);

    [[nodiscard]] std::size_t output_size(std::size_t input_size) const noexcept;
    [[nodiscard]] std::string_view backend_name() const noexcept;

    // Emit one forward key per full window, with its leftmost selected base
    // in the most significant occupied bits. A/a=0, C/c=1, G/g=2, T/t=3.
    // Throws std::invalid_argument on invalid DNA or insufficient output space.
    // The input and output buffers must not overlap.
    void encode(std::string_view dna, std::span<std::uint64_t> output,
                Backend backend = Backend::automatic) const;

private:
    spaced_seed_plan plan_{};
};

} // namespace spaced_seed
