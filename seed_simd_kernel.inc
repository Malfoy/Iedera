/* Instantiate the rolling loop with the vector operations for one backend. */
#define SEED_JOIN_(a, b) a##b
#define SEED_JOIN(a, b) SEED_JOIN_(a, b)
#define SEED_KERNEL(suffix) SEED_JOIN(SIMD_NAME, suffix)

static SIMD_TARGET SEED_INLINE SIMD_VECTOR SEED_KERNEL(_roll)(
    size_t distance, SIMD_VECTOR newest,
    SIMD_VECTOR h1, SIMD_VECTOR h2, SIMD_VECTOR h3, SIMD_VECTOR h4,
    SIMD_VECTOR m1, SIMD_VECTOR m2, SIMD_VECTOR m3, SIMD_VECTOR m4) {
    if (distance >= 4) newest = SIMD_MERGE(h4, m4, newest);
    if (distance >= 3) newest = SIMD_MERGE(h3, m3, newest);
    if (distance >= 2) newest = SIMD_MERGE(h2, m2, newest);
    return SIMD_MERGE(h1, m1, newest);
}

static SIMD_TARGET SEED_INLINE void SEED_KERNEL(_encode)(
    const spaced_seed_plan *plan, const char *dna, uint64_t *output, size_t count,
    size_t distance) {
    const size_t initial = count < distance ? count : distance;
#ifdef SIMD_BOOTSTRAP
    const bool packed = SIMD_USE_BOOTSTRAP(plan, count, initial, distance);
    if (packed) {
        SIMD_BOOTSTRAP(plan, dna, count + (plan->span - 1), initial, output);
    } else
#endif
    {
        encode_scalar(plan, dna, output, initial);
    }
#ifdef SIMD_STREAMING
    const size_t align_keys = 8;
#elif defined(SIMD_DECODE_TAIL)
    /* Keep whole eight-step stripes for larger cached outputs. */
    const bool use_partial = count < 8192;
    const size_t align_keys = use_partial ? 2 : SIMD_LANES;
#else
    const size_t align_keys = SIMD_LANES;
#endif
    const size_t prefix = prepare_stripes(plan, dna, output, initial, count, distance,
                                          SIMD_LANES, align_keys);
    if (prefix == 0) return;
    dna += prefix;
    output += prefix;
    count -= prefix;
    size_t stride = count / (SIMD_LANES * STEPS) * STEPS;
#ifdef SIMD_DECODE_TAIL
    if (use_partial) stride = count / (SIMD_LANES * 2) * 2;
#endif
    const size_t last = plan->offsets[plan->weight - 1];
    const SIMD_VECTOR m1 = SIMD_SPLAT(plan->masks[0]);
    const SIMD_VECTOR m2 = SIMD_SPLAT(plan->masks[1]);
    const SIMD_VECTOR m3 = SIMD_SPLAT(plan->masks[2]);
    const SIMD_VECTOR m4 = SIMD_SPLAT(plan->masks[3]);
    const SIMD_VECTOR low_bits = SIMD_SPLAT(3);
    SIMD_VECTOR history[4] = {SIMD_SPLAT(0), SIMD_SPLAT(0), SIMD_SPLAT(0), SIMD_SPLAT(0)};

#ifdef SIMD_BOOTSTRAP
    if (packed) {
        uint64_t starts[SIMD_LANES - 1][4];
        for (size_t lane = 1; lane < SIMD_LANES; ++lane) {
            const size_t start = lane * stride - distance;
            SIMD_BOOTSTRAP(plan, dna + start, count + (plan->span - 1) - start,
                           distance, starts[lane - 1]);
        }
        for (size_t lag = 1; lag <= distance; ++lag) {
            uint64_t words[SIMD_LANES];
            words[0] = *(output - lag) << 2;
            for (size_t lane = 1; lane < SIMD_LANES; ++lane) {
                words[lane] = starts[lane - 1][distance - lag] << 2;
            }
            history[lag - 1] = SIMD_LOAD(words);
        }
    } else
#endif
    {
        for (size_t lag = 1; lag <= distance; ++lag) {
            uint64_t words[SIMD_LANES];
            words[0] = *(output - lag) << 2;
            for (size_t lane = 1; lane < SIMD_LANES; ++lane) {
                words[lane] = encode_word(plan, dna + lane * stride - lag) << 2;
            }
            history[lag - 1] = SIMD_LOAD(words);
        }
    }

    SIMD_VECTOR h1 = history[0], h2 = history[1], h3 = history[2], h4 = history[3];
    const char *newest = dna + last;
#ifdef SIMD_DECODE_TAIL
    const size_t complete = stride / STEPS * STEPS;
#else
    const size_t complete = stride;
#endif
#define STEP(newest, a, b, c, d) SEED_KERNEL(_roll)(distance, newest, a, b, c, d, m1, m2, m3, m4)
#define BASE(byte) SIMD_AND(SIMD_SHR(bases, (byte) * 8), low_bits)
    for (size_t i = 0; i < complete; i += STEPS) {
        const SIMD_VECTOR bases = SIMD_DECODE(newest + i, stride);
        const SIMD_VECTOR a = STEP(SIMD_AND(bases, low_bits), h1, h2, h3, h4);
        const SIMD_VECTOR sa = SIMD_SHL(a, 2);
        const SIMD_VECTOR b = STEP(BASE(1), sa, h1, h2, h3);
#ifdef SIMD_STORE_PAIR
        SIMD_STORE_PAIR(output + i, stride, a, b);
#endif
        const SIMD_VECTOR sb = SIMD_SHL(b, 2);
        const SIMD_VECTOR c = STEP(BASE(2), sb, sa, h1, h2);
        const SIMD_VECTOR sc = SIMD_SHL(c, 2);
        const SIMD_VECTOR d = STEP(BASE(3), sc, sb, sa, h1);
        const SIMD_VECTOR sd = SIMD_SHL(d, 2);
#if defined(SIMD_STORE_PAIR)
        SIMD_STORE_PAIR(output + i + 2, stride, c, d);
#elif SIMD_LANES != 8
        SIMD_STORE(output + i, stride, a, b, c, d);
#endif
        const SIMD_VECTOR e = STEP(BASE(4), sd, sc, sb, sa);
        const SIMD_VECTOR se = SIMD_SHL(e, 2);
        const SIMD_VECTOR f = STEP(BASE(5), se, sd, sc, sb);
#ifdef SIMD_STORE_PAIR
        SIMD_STORE_PAIR(output + i + 4, stride, e, f);
#endif
        const SIMD_VECTOR sf = SIMD_SHL(f, 2);
        const SIMD_VECTOR g = STEP(BASE(6), sf, se, sd, sc);
        const SIMD_VECTOR sg = SIMD_SHL(g, 2);
        const SIMD_VECTOR h = STEP(BASE(7), sg, sf, se, sd);
#if defined(SIMD_STORE_PAIR)
        SIMD_STORE_PAIR(output + i + 6, stride, g, h);
#elif SIMD_LANES == 8
        SIMD_STORE(output + i, stride, a, b, c, d, e, f, g, h);
#else
        SIMD_STORE(output + i + 4, stride, e, f, g, h);
#endif
        h1 = SIMD_SHL(h, 2);
        h2 = sg;
        h3 = sf;
        h4 = se;
    }
#ifdef SIMD_DECODE_TAIL
    const size_t steps = stride - complete;
    if (steps) {
        const SIMD_VECTOR bases = SIMD_DECODE_TAIL(newest + complete, stride, steps);
        const SIMD_VECTOR a = STEP(SIMD_AND(bases, low_bits), h1, h2, h3, h4);
        const SIMD_VECTOR sa = SIMD_SHL(a, 2);
        const SIMD_VECTOR b = STEP(BASE(1), sa, h1, h2, h3);
        SIMD_STORE_PAIR(output + complete, stride, a, b);
        if (steps >= 4) {
            const SIMD_VECTOR sb = SIMD_SHL(b, 2);
            const SIMD_VECTOR c = STEP(BASE(2), sb, sa, h1, h2);
            const SIMD_VECTOR sc = SIMD_SHL(c, 2);
            const SIMD_VECTOR d = STEP(BASE(3), sc, sb, sa, h1);
            SIMD_STORE_PAIR(output + complete + 2, stride, c, d);
            if (steps == 6) {
                const SIMD_VECTOR sd = SIMD_SHL(d, 2);
                const SIMD_VECTOR e = STEP(BASE(4), sd, sc, sb, sa);
                const SIMD_VECTOR se = SIMD_SHL(e, 2);
                const SIMD_VECTOR f = STEP(BASE(5), se, sd, sc, sb);
                SIMD_STORE_PAIR(output + complete + 4, stride, e, f);
            }
        }
    }
#endif
#undef BASE
#undef STEP
#ifdef SIMD_STREAMING
    const size_t vectorized = SIMD_LANES * stride;
    /* Keep cached scalar tail writes outside the streamed region. */
    encode_scalar(plan, dna + vectorized, output + vectorized, count - vectorized);
    _mm_sfence();
#else
    finish_scalar(dna, output, SIMD_LANES * stride, count, last, plan->masks, distance);
#endif
}

#ifdef SIMD_FIXED_DISTANCE
static SIMD_TARGET void SIMD_NAME(const spaced_seed_plan *plan, const char *dna,
                                  uint64_t *output, size_t count) {
    SEED_KERNEL(_encode)(plan, dna, output, count, SIMD_FIXED_DISTANCE);
}
#else
static SIMD_TARGET void SIMD_NAME(const spaced_seed_plan *plan, const char *dna,
                                  uint64_t *output, size_t count, size_t distance) {
    switch (distance) {
        case 1: SEED_KERNEL(_encode)(plan, dna, output, count, 1); break;
        case 2: SEED_KERNEL(_encode)(plan, dna, output, count, 2); break;
        case 3: SEED_KERNEL(_encode)(plan, dna, output, count, 3); break;
        case 4: SEED_KERNEL(_encode)(plan, dna, output, count, 4); break;
    }
}
#endif

#undef SEED_KERNEL
#undef SEED_JOIN
#undef SEED_JOIN_
#undef SIMD_NAME
#undef SIMD_TARGET
#undef SIMD_VECTOR
#undef SIMD_LANES
#undef SIMD_FIXED_DISTANCE
#undef SIMD_SPLAT
#undef SIMD_LOAD
#undef SIMD_AND
#undef SIMD_MERGE
#undef SIMD_SHL
#undef SIMD_SHR
#undef SIMD_DECODE
#undef SIMD_DECODE_TAIL
#undef SIMD_STORE
#undef SIMD_STORE_PAIR
#undef SIMD_BOOTSTRAP
#undef SIMD_USE_BOOTSTRAP

#undef SIMD_STREAMING
