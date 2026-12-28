#pragma once

#include "core/stream.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstdint>

namespace seppia::kernels::dense {

// Many rows times a matrix on the V100's f16 tensor cores: Q8_0 by rows, or 16x32 tiles of any K-quant or IQ4 format,
// read where they lie. The rows go in as f16 (moe::quantize_f16), not as int8, so
// only the weights are rounded. A row gets the same bits whatever stands beside it.
bool q8_gemm_sm70_supported(const weights::Dense& w, const gpu::Facts& facts) noexcept;
void q8_gemm_sm70(const uint16_t* x_f16, const float* x_scale, int m, const weights::Dense& w, uint16_t* y_bf16, int ldy, Stream stream);

}  // namespace seppia::kernels::dense
