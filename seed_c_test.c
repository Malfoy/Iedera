#include "spaced_seed_c.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

static void compare(const char *dna, size_t length, const char *pattern,
                    uint64_t *actual, uint64_t *reference, size_t alignment) {
    const uint64_t guard = UINT64_C(0x123456789abcdef0);
    spaced_seed_plan plan;
    require(spaced_seed_init(&plan, pattern, strlen(pattern)) == SPACED_SEED_OK, "pattern rejected");
    const size_t count = spaced_seed_output_size(&plan, length);
    require(count == (length < strlen(pattern) ? 0 : length - strlen(pattern) + 1), "wrong output size");
    uint64_t *output = actual + alignment;
    output[-1] = output[count] = guard;
    require(spaced_seed_encode(&plan, dna, length, reference, count, SPACED_SEED_SCALAR) == SPACED_SEED_OK,
            "scalar encoding failed");
    require(spaced_seed_encode(&plan, dna, length, output, count + 1, SPACED_SEED_AUTOMATIC) == SPACED_SEED_OK,
            "automatic encoding failed");
    require(memcmp(reference, output, count * sizeof(*output)) == 0, "automatic and scalar keys differ");
    require(output[-1] == guard && output[count] == guard, "output guard overwritten");
}

int main(int argc, char **argv) {
    enum { LENGTH = 9997 };
    static char dna[LENGTH + 1];
    static uint64_t actual[LENGTH + 9], reference[LENGTH];
    uint32_t state = 2026;
    for (size_t i = 0; i < sizeof(dna); ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        dna[i] = "ACGTacgt"[state % 8];
    }

    const char *const patterns[] = {
        SPACED_SEED_IEDERA_PATTERN, SPACED_SEED_IEDERA_ALTERNATE_PATTERN,
        "--#-#-", "-#---##-", "#-----#", "--#--", "##",
        "################################"
    };
    for (size_t j = 0; j < sizeof(patterns) / sizeof(patterns[0]); ++j) {
        for (size_t n = 0; n <= 225; ++n) {
            compare(dna + 1, n, patterns[j], actual, reference, 1 + n % 8);
        }
        compare(dna + 1, LENGTH, patterns[j], actual, reference, 1);
    }

    /* Exercise packed startup across the 32-base boundary, an empty first
     * word, and the fallback for spans past the packed startup limit. */
    char boundary[64];
    memset(boundary, '-', sizeof(boundary));
    boundary[31] = boundary[35] = '#';
    boundary[61] = '\0';
    for (size_t n = 59; n <= 70; ++n) {
        compare(dna, n, boundary, actual, reference, 1 + n % 8);
    }
    boundary[31] = '-';
    boundary[39] = '#';
    compare(dna, 128, boundary, actual, reference, 1);
    boundary[61] = '-';
    boundary[62] = '\0';
    compare(dna, 128, boundary, actual, reference, 1);

    spaced_seed_plan plan = {0};
    require(spaced_seed_init(&plan, "#@#", 3) == SPACED_SEED_INVALID_PATTERN, "invalid pattern accepted");
    require(spaced_seed_init(&plan, NULL, 0) == SPACED_SEED_INVALID_PATTERN, "empty pattern accepted");
    require(spaced_seed_init(&plan, patterns[0], strlen(patterns[0])) == SPACED_SEED_OK, "pattern rejected");
    const char *kernel = spaced_seed_backend_name(&plan);
    if (argc > 1) require(strcmp(argv[1], kernel) == 0, "unexpected SIMD backend");
    printf("C backend: %s\n", kernel);

    require(spaced_seed_encode(&plan, NULL, 0, NULL, 0, SPACED_SEED_AUTOMATIC) == SPACED_SEED_OK,
            "empty input failed");
    require(spaced_seed_encode(&plan, dna, LENGTH, NULL, 0, SPACED_SEED_AUTOMATIC) ==
            SPACED_SEED_OUTPUT_TOO_SMALL, "short output accepted");
    const size_t positions[] = {0, 15, 31, 63, 64, LENGTH - 1};
    for (size_t i = 0; i < sizeof(positions) / sizeof(*positions); ++i) {
        const size_t position = positions[i];
        const char old = dna[position];
        for (unsigned byte = 0; byte < 256; ++byte) {
            if (byte && strchr("ACGTacgt", (int)byte)) continue;
            dna[position] = (char)byte;
            actual[0] = 123;
            require(spaced_seed_encode(&plan, dna, LENGTH, actual, LENGTH, SPACED_SEED_AUTOMATIC) ==
                    SPACED_SEED_INVALID_DNA, "invalid nucleotide accepted");
            require(actual[0] == 123, "output written before validation finished");
        }
        dna[position] = old;
    }
    return 0;
}
