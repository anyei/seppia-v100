#pragma once

#include "models/common/registry.h"

namespace seppia::models::qwen4 {

const Family& family() noexcept;
draft::Kind native_drafter(const checkpoint::Bundle& bundle, const ModelConfig& model);
// MTP head in a GGUF of its own (Flash-Next, --drafter-path): the number of its block, -1 if it is none. Such a file must never be merged
// with the model's: both have output_hc_*, the last mixer of the model and that of the head.
int mtp_gguf_block(const checkpoint::Bundle& bundle);
draft::Kind sidecar_drafter(const checkpoint::Bundle& bundle);
// Throws unless the file at `path` is an MTP head for this model. Asked before the model is loaded, which can take long.
void check_mtp_file(const checkpoint::Bundle& bundle, const ModelConfig& model, const std::filesystem::path& path);

}
