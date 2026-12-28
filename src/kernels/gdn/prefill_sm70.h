#pragma once

#include "kernels/gdn/gdn.h"

namespace seppia::kernels::gdn {

// The prepare and recurrence steps of prefill_conv on the f16 tensor cores of cards below sm_80. The caller has checked the
// arguments; workspace as in prefill_conv_workspace_bytes.
void prefill_conv_sm70(const Shape& shape, const PrefillConvArgs& args, cudaStream_t stream);

}  // namespace seppia::kernels::gdn
