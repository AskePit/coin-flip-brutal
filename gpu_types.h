#ifdef __cplusplus
    #pragma once
    #include <cstdint>
#else
    #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#endif

struct GpuResults { // std430
    uint64_t heads;
};

#define TARGET_FLIPS (1ull << 44)
#define BITS_PER_ITER (32)

#define GROUP_THREADS (256)
#define SHADER_ITERS (1048576)

#define GROUPS (TARGET_FLIPS / BITS_PER_ITER / SHADER_ITERS / GROUP_THREADS)

#ifdef __cplusplus
    static_assert(GROUPS * GROUP_THREADS * SHADER_ITERS * BITS_PER_ITER == TARGET_FLIPS);
#endif
