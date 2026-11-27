#include "spaced_seed.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using spaced_seed::Backend;
using spaced_seed::Seed;
using Key = std::uint64_t;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Action>
void require_invalid(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected std::invalid_argument");
}

std::vector<Key> reference(std::string_view dna, std::string_view pattern) {
    constexpr std::string_view alphabet = "ACGTacgt";
    std::vector<Key> keys;
    for (std::size_t start = 0; start + pattern.size() <= dna.size(); ++start) {
        Key key = 0;
        for (std::size_t j = 0; j < pattern.size(); ++j) {
            if (pattern[j] == '#') {
                key = key * 4 + alphabet.find(dna[start + j]) % 4;
            }
        }
        keys.push_back(key);
    }
    return keys;
}

void compare(std::string_view dna, std::string_view pattern) {
    const Seed seed(pattern);
    const auto expected = reference(dna, pattern);
    const auto count = seed.output_size(dna.size());
    require(count == expected.size(), "incorrect output size");
    for (const auto backend : {Backend::automatic, Backend::scalar}) {
        std::vector<Key> actual(count + 2, 0x123456789ABCDEF0);
        seed.encode(dna, std::span(actual).subspan(1), backend);
        require(std::equal(expected.begin(), expected.end(), actual.begin() + 1),
                "encoded keys differ from reference");
        require(actual.front() == 0x123456789ABCDEF0 && actual.back() == actual.front(),
                "encoder wrote beyond output count");
    }
}

void test() {
    using spaced_seed::iedera_pattern;
    std::mt19937 random(2026);
    std::string dna(8192, 'A');
    for (char& base : dna) {
        base = "ACGTacgt"[random() % 8];
    }

    for (const auto pattern : {iedera_pattern, std::string_view("--#-#-"),
                               std::string_view("-#---##-"), std::string_view("#-----#"),
                               std::string_view("--#--"), std::string_view("##"),
                               spaced_seed::iedera_alternate_pattern}) {
        for (std::size_t size = 0; size < 160; ++size) {
            compare(std::string_view(dna).substr(1, size), pattern);
        }
        compare(dna, pattern);
    }

    for (int trial = 0; trial < 200; ++trial) {
        std::string pattern(random() % 4, '-');
        const auto weight = 1 + random() % 32;
        for (unsigned i = 1; i < weight; ++i) {
            pattern += '#';
            pattern.append(random() % 4, '-');
        }
        pattern += '#';
        pattern.append(random() % 4, '-');
        compare(std::string_view(dna).substr(random() % 32, 100 + random() % 300), pattern);
    }

    const Seed seed(iedera_pattern);
    const std::string all_t(300, 't');
    std::vector<Key> output(seed.output_size(all_t.size()));
    seed.encode(all_t, output);
    require(std::all_of(output.begin(), output.end(), [](Key key) {
        return key == std::numeric_limits<Key>::max();
    }), "full-width codeword lost bits");

    for (const auto backend : {Backend::automatic, Backend::scalar}) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            if (std::string_view("ACGTacgt").find(static_cast<char>(byte)) != std::string_view::npos) {
                continue;
            }
            std::string invalid = all_t;
            invalid[47] = static_cast<char>(byte);
            require_invalid([&] { seed.encode(invalid, output, backend); });
        }
        require_invalid([&] { seed.encode(all_t, {}, backend); });
        require_invalid([&] { seed.encode("N", {}, backend); });
        require_invalid([&] { seed.encode(std::string(32, 'A') + "N", {}, backend); });
    }
    require_invalid([] { Seed seed(""); });
    require_invalid([] { Seed seed("---"); });
    require_invalid([] { Seed seed("#@#"); });
    require_invalid([] { Seed seed(std::string(33, '#')); });
}

} // namespace

int main() {
    try {
        test();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
