#pragma once

#include "kernels/dense/dense.h"

#include <cuda_bf16.h>

// The layers of a writing round on the V100: K-quant, Q8_0 and IQ4 tiles, 1-32 tokens. docs/v100/TECHNICAL.md.
// Each returns false, having done nothing, when the card, format or shape is not its own.
namespace seppia::kernels::dense::detail {

bool is_sm70_device();  // the current device is older than sm_80

bool s8tc_sm70_takes(const weights::Dense& w, int m);  // s8tc_sm70_gemv() runs it, with any epilogue
bool s8tc_sm70_gemv(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, void* out_bf16, float* out_f32,
                    DenseEpilogue epi, int sms, float* split_partial, uint32_t* split_done, Stream stream);
bool s8tc_sm70_silu(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* silu_bf16_out, float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out, const SiluQ8Spec& spec, int sms, Stream stream);
bool s8tc_sm70_gated_mix(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, const __nv_bfloat16* xn,
                         uint16_t* out_bf16, int32_t* q8_qs_out, float2* q8_ds_out, const GatedMixSpec& spec, Stream stream);
bool s8tc_sm70_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up, int m, const int32_t* q8_qs,
                      const float2* q8_ds, float* split_partial, uint32_t* split_done, uint16_t* out_bf16,
                      int32_t* q8_qs_out, float2* q8_ds_out, int sms, Stream stream);
// The three below and the Q6_K head in s8tc_sm70_gemv(): one arithmetic, same bits. s8tc_sm70_gemv() takes a matrix for a head from
// 512 rows per SM on (36,864 on the V100): with fewer it may be a projection, and all sums can differ from the best few in the last bits.
bool s8tc_sm70_takes_head(int cols);
// Output head, first stage, best token only: one (value, row) per token and block of the shared kernel.
bool s8tc_sm70_q6k_argmax(const uint8_t* w_tiles, int cols, int rows, int m, int stage_blocks, const int32_t* q8_qs,
                          const float2* q8_ds, float* stage_vals, int32_t* stage_ids, Stream stream);
// Output head, first stage, best top_k <= 64: top_k (value, row) pairs per token and block of the shared kernel.
// For drafts: sums not rounded.
bool s8tc_sm70_q6k_topk(const uint8_t* w_tiles, int cols, int rows, int m, int top_k, int stage_blocks, const int32_t* q8_qs,
                        const float* q8_d, float* stage_vals, int32_t* stage_ids, Stream stream);
// Main head: sums rounded to bf16.
bool s8tc_sm70_q6k_topk_bf16(const uint8_t* w_tiles, int cols, int rows, int m, int top_k, int stage_blocks, const int32_t* q8_qs,
                             const float2* q8_ds, float* stage_vals, int32_t* stage_ids, Stream stream);

}  // namespace seppia::kernels::dense::detail
