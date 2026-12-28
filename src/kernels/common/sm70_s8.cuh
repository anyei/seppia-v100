#pragma once

#include "kernels/common/sm70.cuh"

#if SEPPIA_SM70_SHIMS

namespace seppia::kernels::sm70 {

// One column of the m16n8k32 s8 step with 4 shuffles instead of 32: every lane passes words t (x0) and t+4 (x1) of that column,
// multiplies the weight words it already holds, and the four lanes of a row add up. The sums land in both columns of every lane.
// Words picks the weight words to use: 1 = word t, 2 = word t+4, 3 = both.
template <int Words = 3>
__device__ __forceinline__ void s8_one_column(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                              uint32_t a3, uint32_t x0, uint32_t x1) {
    const DotS8 dot;
    int32_t r0 = 0;
    int32_t r1 = 0;
    if constexpr ((Words & 1) != 0) {
        r0 = dot(a0, x0, r0);
        r1 = dot(a1, x0, r1);
    }
    if constexpr ((Words & 2) != 0) {
        r0 = dot(a2, x1, r0);
        r1 = dot(a3, x1, r1);
    }
#pragma unroll
    for (int step = 1; step <= 2; ++step) {
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, step);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, step);
    }
    d[0] = d[1] = r0;
    d[2] = d[3] = r1;
}

}  // namespace seppia::kernels::sm70

#endif  // SEPPIA_SM70_SHIMS
