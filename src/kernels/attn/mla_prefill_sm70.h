#pragma once

#include "core/stream.h"
#include "kernels/attn/mla.h"

namespace seppia::kernels::attn::mla::detail {

struct YarnCoeff;

// Attention of many tokens for cards below sm_80, on their f16 tensor cores. One block per token with all its heads: they
// share the keys and the list of chosen rows, so a token reads only its own rows, and gets the same bits in any batch.
bool dual_branch_prefill_sm70_supported(const DualBranchArgs& args) noexcept;
void launch_dual_branch_prefill_sm70(const DualBranchArgs& args, const YarnCoeff& yc, float softmax_scale, Stream stream);

// The same for up to k_split_sm70_max_tokens tokens, each shared by a fixed number of blocks, so that one token does not
// wait for one block. Needs split_scratch of dual_branch_split_sm70_bytes; false: nothing was launched.
inline constexpr int k_split_sm70_max_tokens = 8;
std::size_t dual_branch_split_sm70_bytes(int batch, int q_heads) noexcept;  // 0: not for this card or batch
bool launch_dual_branch_split_sm70(const DualBranchArgs& args, const YarnCoeff& yc, float softmax_scale, Stream stream);

}  // namespace seppia::kernels::attn::mla::detail
