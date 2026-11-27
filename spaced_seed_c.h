#ifndef SPACED_SEED_C_H
#define SPACED_SEED_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPACED_SEED_IEDERA_PATTERN "#######--###--#-###-#--##-#-#--#-#-###-#--###-####"
#define SPACED_SEED_IEDERA_ALTERNATE_PATTERN "######-#-#-##--#--##-##-#--###---###--#-#-##--######"

typedef enum spaced_seed_status {
    SPACED_SEED_OK = 0,
    SPACED_SEED_INVALID_PATTERN,
    SPACED_SEED_INVALID_DNA,
    SPACED_SEED_OUTPUT_TOO_SMALL,
    SPACED_SEED_INVALID_ARGUMENT
} spaced_seed_status;

typedef enum spaced_seed_backend {
    SPACED_SEED_AUTOMATIC,
    SPACED_SEED_SCALAR
} spaced_seed_backend;

/* Initialize with spaced_seed_init before use. Treat the fields as read-only. */
typedef struct spaced_seed_plan {
    size_t span;
    size_t weight;
    size_t max_distance;
    size_t offsets[32];
    uint64_t masks[4];
    uint64_t bootstrap_masks[2];
    unsigned bootstrap_tail_shift;
} spaced_seed_plan;

spaced_seed_status spaced_seed_init(spaced_seed_plan *plan, const char *pattern, size_t length);
size_t spaced_seed_output_size(const spaced_seed_plan *plan, size_t input_size);

/* Input and output buffers must be disjoint. A null pointer is allowed for
 * an empty input or when no output is required. All DNA bytes are validated
 * before the first key is written. */
spaced_seed_status spaced_seed_encode(const spaced_seed_plan *plan, const char *dna,
                                      size_t length, uint64_t *output, size_t capacity,
                                      spaced_seed_backend backend);

/* Active kernel for this plan when using SPACED_SEED_AUTOMATIC. Short inputs
 * can use scalar rolling even when a SIMD kernel is available. */
const char *spaced_seed_backend_name(const spaced_seed_plan *plan);

#ifdef __cplusplus
}
#endif

#endif
