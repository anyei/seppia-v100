#include "models/deepseek/probe.h"
#include "models/deepseek/load.h"
#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/uploader.h"
#include "kernels/dense/s8tc_sm70.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "lora/lora.h"
#include "models/common/host_table.h"
#include "models/common/moe_lora.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/stage.h"
#include "models/common/weight_layout.h"
#include "models/deepseek/expert_layout.h"
#include "models/deepseek/host_experts.h"

#include "nn/moe.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <span>
#include <optional>
#include <filesystem>
#include <cstdlib>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace seppia::models::deepseek {
namespace {

constexpr double k_gib_bytes = 1073741824.0;
constexpr double k_mib_bytes = 1048576.0;

void* alloc_and_upload(LoadedWeights& out, const void* src, std::size_t bytes, Stream stream) {
    if (bytes == 0) return nullptr;
    cuda::DeviceBuffer buf(bytes);
    CUDA_CHECK(cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyHostToDevice, stream));
    void* ptr = buf.data();
    out.gpu_bufs.push_back(std::move(buf));
    return ptr;
}

void* alloc_zeroed(LoadedWeights& out, std::size_t bytes, Stream stream) {
    if (bytes == 0) return nullptr;
    cuda::DeviceBuffer buf(bytes);
    CUDA_CHECK(cudaMemsetAsync(buf.data(), 0, bytes, stream));
    void* ptr = buf.data();
    out.gpu_bufs.push_back(std::move(buf));
    return ptr;
}

std::size_t tensor_numel(const checkpoint::TensorInfo& ti) noexcept {
    std::size_t n = 1;
    for (int64_t d : ti.shape) n *= static_cast<std::size_t>(d > 0 ? d : 0);
    return n;
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& b, const std::string& name,
                                   std::size_t expected_elems) {
    const checkpoint::TensorInfo* ti = b.find(name);
    if (ti == nullptr) return {};
    const auto src = model::read_tensor_f32(b, *ti);
    std::vector<float> vals(expected_elems, 0.0f);
    const std::size_t n = std::min(expected_elems, src.size());
    std::memcpy(vals.data(), src.data(), n * sizeof(float));
    return vals;
}

const float* load_f32_vec(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                          std::size_t count, float default_val, Stream stream) {
    if (slot.weight.empty()) {
        std::vector<float> fill(count, default_val);
        return static_cast<const float*>(
            alloc_and_upload(out, fill.data(), count * sizeof(float), stream));
    }
    const auto vals = read_tensor_f32(b, slot.weight, count);
    if (vals.empty()) {
        std::vector<float> fill(count, default_val);
        return static_cast<const float*>(
            alloc_and_upload(out, fill.data(), count * sizeof(float), stream));
    }
    return static_cast<const float*>(
        alloc_and_upload(out, vals.data(), count * sizeof(float), stream));
}

const float* load_hc_scale(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                           int hc, float default_val, Stream stream) {
    const std::size_t hc_rows = static_cast<std::size_t>(2 * hc + hc * hc);
    std::vector<float> vals(hc_rows, default_val);
    if (!slot.weight.empty() && b.find(slot.weight) != nullptr) {
        const auto src = model::read_tensor_f32(b, slot.weight);
        if (src.size() == 3u) {
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(i)] = src[0];
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(hc + i)] = src[1];
            for (int i = 0; i < hc * hc; ++i) vals[static_cast<std::size_t>(2 * hc + i)] = src[2];
        } else if (!src.empty()) {
            const std::size_t n = std::min(hc_rows, src.size());
            std::memcpy(vals.data(), src.data(), n * sizeof(float));
        }
    }
    return static_cast<const float*>(
        alloc_and_upload(out, vals.data(), hc_rows * sizeof(float), stream));
}

weights::DenseFormat resolve_dense_format(weights::Storage s, bool has_scale, bool has_factor,
                                          const checkpoint::TensorInfo* scale_ti) {
    if (const auto mapped = model::storage_to_dense(s); mapped.has_value()) {
        return *mapped;
    }
    switch (s) {
        case weights::Storage::fp8_e4m3:
            if (has_scale && scale_ti != nullptr &&
                weights::is_e8m0_scale_storage(scale_ti->storage)) {
                return weights::DenseFormat::mxfp8_block32;
            }
            return weights::DenseFormat::fp8;
        case weights::Storage::fp8_e8m0:
            return weights::DenseFormat::mxfp8_block32;
        case weights::Storage::u8:
            return has_factor ? weights::DenseFormat::nvfp4 : weights::DenseFormat::fp8;
        default:
            throw std::runtime_error("deepseek::load: unsupported dense tensor storage");
    }
}

bool encode_exact_e4m3(float v, uint8_t& out_code) noexcept {
    if (!std::isfinite(v)) return false;
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const float a = std::fabs(v);
    if (a == 0.0f) {
        out_code = sign;
        return true;
    }
    if (a > 448.0f) return false;
    int exp = 0;
    const float frac = std::frexp(a, &exp);
    const int unbiased = exp - 1;
    if (unbiased >= -6) {
        const int e_field = unbiased + 7;
        if (e_field > 15) return false;
        const float scaled = frac * 16.0f;
        const int m_int = static_cast<int>(std::nearbyint(scaled));
        if (std::fabs(scaled - static_cast<float>(m_int)) > 1e-6f) return false;
        const int mant = m_int - 8;
        if (mant < 0 || mant > 7 || (e_field == 15 && mant == 7)) return false;
        out_code = static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_field) << 3) |
                                        static_cast<uint8_t>(mant));
        return true;
    }
    const float sub_scaled = std::ldexp(a, 9);
    const int mant = static_cast<int>(std::nearbyint(sub_scaled));
    if (mant < 0 || mant > 7 || std::fabs(sub_scaled - static_cast<float>(mant)) > 1e-6f) {
        return false;
    }
    out_code = static_cast<uint8_t>(sign | static_cast<uint8_t>(mant));
    return true;
}

bool try_narrow_f32_to_mxfp8_block32(const std::vector<float>& vals, int rows, int cols,
                                     std::vector<uint8_t>& out_codes,
                                     std::vector<uint8_t>& out_scales) {
    if (rows <= 0 || cols <= 0 || (rows % 32) != 0 || (cols % 32) != 0) return false;
    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (vals.size() < n) return false;
    const int br_n = rows / 32;
    const int bc_n = cols / 32;
    out_codes.resize(n);
    out_scales.resize(static_cast<std::size_t>(br_n) * static_cast<std::size_t>(bc_n));

    for (int br = 0; br < br_n; ++br) {
        for (int bc = 0; bc < bc_n; ++bc) {
            float amax = 0.0f;
            for (int r = 0; r < 32; ++r) {
                const std::size_t row_off =
                    static_cast<std::size_t>(br * 32 + r) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(bc * 32);
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(vals[row_off + static_cast<std::size_t>(j)]));
                }
            }
            const int e0 = (amax > 0.0f) ? static_cast<int>(std::ceil(std::log2(amax / 448.0f))) : 0;
            bool fit = false;
            constexpr int k_deltas[3] = {0, 1, -1};
            for (int d : k_deltas) {
                const int e = e0 + d;
                if (e + 127 < 1 || e + 127 > 254) continue;
                const float inv = std::ldexp(1.0f, -e);
                fit = true;
                for (int r = 0; fit && r < 32; ++r) {
                    const std::size_t row_off =
                        static_cast<std::size_t>(br * 32 + r) * static_cast<std::size_t>(cols) +
                        static_cast<std::size_t>(bc * 32);
                    for (int j = 0; fit && j < 32; ++j) {
                        const std::size_t idx = row_off + static_cast<std::size_t>(j);
                        fit = encode_exact_e4m3(vals[idx] * inv, out_codes[idx]);
                    }
                }
                if (fit) {
                    out_scales[static_cast<std::size_t>(br) * static_cast<std::size_t>(bc_n) +
                               static_cast<std::size_t>(bc)] = static_cast<uint8_t>(e + 127);
                    break;
                }
            }
            if (!fit) {
                out_codes.clear();
                out_scales.clear();
                return false;
            }
        }
    }
    return true;
}

struct DeepSeekLoraCtx {
    const lora::Stack* stack = nullptr;
    std::unordered_set<std::string> applied;
};

void fold_deepseek_lora_bf16(DeepSeekLoraCtx& lora_ctx, std::string_view key, void* wbf_ptr,
                             int rows, int cols, Stream stream) {
    const std::size_t fbytes = lora::factor_bytes(*lora_ctx.stack, lora::Apply::fold, key);
    cuda::DeviceBuffer fbuf(std::max<std::size_t>(fbytes, 256));
    const auto factors =
        lora::read_factors(*lora_ctx.stack, lora::Apply::fold, key, fbuf.data(), stream);
    lora::fold_bf16(wbf_ptr, rows, cols, factors, stream);
    cuda::sync_setup(stream);
    lora_ctx.applied.insert(std::string(lora::strip_prefixes(key)));
}

struct Nvfp4Stage {
    std::unique_ptr<cuda::Uploader> uploader;
    std::vector<std::byte> scratch;

    cuda::Uploader& ensure() {
        if (!uploader) uploader = std::make_unique<cuda::Uploader>();
        return *uploader;
    }

    void drain() noexcept {
        if (uploader) uploader->drain();
    }
};

weights::Dense load_dense(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                          int rows, int cols, Stream stream, Nvfp4Stage& nv_stage,
                          bool allow_missing = false, bool allow_nvfp4_swizzle = false,
                          bool try_narrow_fp8 = false, std::size_t* saved_bytes = nullptr,
                          DeepSeekLoraCtx* lora_ctx = nullptr, bool split_q8 = true) {
    weights::Dense d{};
    d.rows = rows;
    d.cols = cols;
    d.format = weights::DenseFormat::bf16;
    if (slot.weight.empty()) {
        if (!allow_missing) {
            throw std::runtime_error("deepseek::load: missing required dense tensor");
        }
        d.data = alloc_zeroed(out, static_cast<std::size_t>(rows) * cols * sizeof(uint16_t),
                              stream);
        return d;
    }
    const checkpoint::TensorInfo* ti = b.find(slot.weight);
    SEPPIA_CHECK(ti != nullptr, "deepseek::load: missing tensor in bundle");
    const bool has_lora = lora_ctx != nullptr && lora_ctx->stack != nullptr &&
                          lora::has_entries(*lora_ctx->stack, lora::Apply::fold, slot.weight);
    if (has_lora) {
        try_narrow_fp8 = false;
        allow_nvfp4_swizzle = false;
    }

    if (try_narrow_fp8 &&
        (ti->storage == weights::Storage::f16 || ti->storage == weights::Storage::bf16) &&
        (rows % 32) == 0 && (cols % 32) == 0) {
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const std::vector<float> f32 = read_tensor_f32(b, slot.weight, n);
        std::vector<uint8_t> codes;
        std::vector<uint8_t> scales;
        if (try_narrow_f32_to_mxfp8_block32(f32, rows, cols, codes, scales)) {
            d.format = weights::DenseFormat::mxfp8_block32;
            d.data = alloc_and_upload(out, codes.data(), codes.size(), stream);
            d.scales = alloc_and_upload(out, scales.data(), scales.size(), stream);
            if (saved_bytes != nullptr) {
                const std::size_t orig_b = n * sizeof(uint16_t);
                const std::size_t new_b = codes.size() + scales.size();
                if (orig_b > new_b) *saved_bytes += (orig_b - new_b);
            }
            return d;
        }
    }

    if (ti->storage == weights::Storage::f32 || ti->storage == weights::Storage::f16) {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<uint16_t> bf(n, 0u);
        const auto f32 = read_tensor_f32(b, slot.weight, n);
        for (std::size_t i = 0; i < n; ++i) {
            const __nv_bfloat16 h = __float2bfloat16_rn(f32[i]);
            std::memcpy(&bf[i], &h, sizeof(uint16_t));
        }
        d.data = alloc_and_upload(out, bf.data(), n * sizeof(uint16_t), stream);
        d.format = weights::DenseFormat::bf16;
        if (has_lora) {
            fold_deepseek_lora_bf16(*lora_ctx, slot.weight, const_cast<void*>(d.data), rows, cols,
                                    stream);
        }
        return d;
    }

    if (ti->storage == weights::Storage::nvfp4_ggml) {
        const model::TensorUploadPart part{ti, rows};
        return model::upload_gguf_nvfp4_dense_parts(
            b, std::span<const model::TensorUploadPart>(&part, 1), rows, cols,
            [&](std::size_t bytes) -> void* {
                out.gpu_bufs.emplace_back(bytes);
                return out.gpu_bufs.back().data();
            },
            nv_stage.ensure(), stream, nv_stage.scratch);
    }

    // Newer cards keep the file's layout: with it one token and up to eight take the same kernel there, with this one not.
    if (split_q8 && kernels::dense::detail::is_sm70_device() && !has_lora && ti->storage == weights::Storage::q8_0 && cols % 256 == 0) {
        const auto planes = model::split_q8_planes(rows, cols);
        out.gpu_bufs.emplace_back(planes.payload_bytes());
        auto* const values = static_cast<std::byte*>(out.gpu_bufs.back().data());
        d.format = weights::DenseFormat::q8_0;
        d.data = values;
        d.scales = values + static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const model::TensorUploadPart part{ti, rows};
        model::upload_split_q8_0_chunked(std::span<const model::TensorUploadPart>(&part, 1), rows, cols, values, const_cast<void*>(d.scales),
                                         nv_stage.ensure(), stream);
        return d;
    }

    const auto raw = b.read_bytes(ti->name);
    const checkpoint::TensorInfo* sc_ti = slot.scale.empty() ? nullptr : b.find(slot.scale);
    const checkpoint::TensorInfo* fac_ti = slot.factor.empty() ? nullptr : b.find(slot.factor);
    d.format = resolve_dense_format(ti->storage, sc_ti != nullptr, fac_ti != nullptr, sc_ti);
    d.data = alloc_and_upload(out, raw.data(), raw.size(), stream);
    if (sc_ti != nullptr) {
        const auto sraw = b.read_bytes(sc_ti->name);
        d.scales = alloc_and_upload(out, sraw.data(), sraw.size(), stream);
    }
    if (fac_ti != nullptr) {
        const auto fvals = read_tensor_f32(b, slot.factor, tensor_numel(*fac_ti));
        if (!fvals.empty()) d.global_scale = fvals[0];
    }
    if (d.format == weights::DenseFormat::nvfp4) {
        if (!slot.input_scale.empty()) {
            const checkpoint::TensorInfo* in_ti = b.find(slot.input_scale);
            if (in_ti != nullptr && weights::is_float_storage(in_ti->storage)) {
                d.act_scale = model::read_nvfp4_input_scale(b, slot.input_scale, false);
            }
        }
        if (d.scales != nullptr && sc_ti != nullptr &&
            model::should_swizzle_nvfp4_dense(rows, cols, d.act_scale, d.nvfp4_act_mode,
                                              allow_nvfp4_swizzle)) {
            const std::size_t expect_s =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
            SEPPIA_CHECK(sc_ti->bytes == expect_s,
                         "deepseek::load: nvfp4 scale size mismatch for " + sc_ti->name);
            const std::size_t swz_bytes = kernels::dense::nvfp4_swizzled_scale_bytes(rows, cols);
            out.gpu_bufs.emplace_back(swz_bytes);
            auto* swz = static_cast<uint8_t*>(out.gpu_bufs.back().data());
            kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(d.scales), rows,
                                                       cols, swz, stream);
            d.swizzled_scales = swz;
        }
    }
    if (has_lora) {
        void* wbf_ptr = nullptr;
        if (d.format == weights::DenseFormat::bf16) {
            wbf_ptr = const_cast<void*>(d.data);
        } else {
            const std::size_t bf_b =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
            out.gpu_bufs.emplace_back(bf_b);
            wbf_ptr = out.gpu_bufs.back().data();
            kernels::dense::dequant_rows(d, wbf_ptr, stream);
        }
        fold_deepseek_lora_bf16(*lora_ctx, slot.weight, wbf_ptr, rows, cols, stream);
        d = weights::Dense{wbf_ptr, nullptr, nullptr, nullptr, rows, cols, 0,
                           weights::DenseFormat::bf16};
    }
    return d;
}

std::vector<std::string> load_vocab_pieces(const checkpoint::Bundle& bundle) {
    if (const gguf::File* gf = bundle.gguf(); gf != nullptr) {
        if (const auto* toks = gf->kv_string_array("tokenizer.ggml.tokens");
            toks != nullptr && !toks->empty()) {
            return *toks;
        }
    }
    const auto tok_json = checkpoint::read_optional_meta_text(bundle.path(), "tokenizer.json");
    if (!tok_json.has_value()) return {};
    try {
        const nlohmann::json j = nlohmann::json::parse(*tok_json);
        if (!j.contains("model") || !j["model"].contains("vocab") || !j["model"]["vocab"].is_object()) {
            return {};
        }
        const auto& vocab = j["model"]["vocab"];
        int max_id = -1;
        for (const auto& [k, v] : vocab.items()) {
            if (v.is_number_integer()) max_id = std::max(max_id, v.get<int>());
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (const auto& at : j["added_tokens"]) {
                if (at.contains("id") && at["id"].is_number_integer()) {
                    max_id = std::max(max_id, at["id"].get<int>());
                }
            }
        }
        if (max_id < 0) return {};
        std::vector<std::string> pieces(static_cast<std::size_t>(max_id + 1));
        for (const auto& [k, v] : vocab.items()) {
            if (v.is_number_integer()) {
                const int id = v.get<int>();
                if (id >= 0 && static_cast<std::size_t>(id) < pieces.size()) {
                    pieces[static_cast<std::size_t>(id)] = k;
                }
            }
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (const auto& at : j["added_tokens"]) {
                if (at.contains("id") && at["id"].is_number_integer() && at.contains("content") &&
                    at["content"].is_string()) {
                    const int id = at["id"].get<int>();
                    if (id >= 0 && static_cast<std::size_t>(id) < pieces.size()) {
                        pieces[static_cast<std::size_t>(id)] = at["content"].get<std::string>();
                    }
                }
            }
        }
        return pieces;
    } catch (...) {
        return {};
    }
}

// The experts of a DSpark drafter in a file of its own: more layers of the same CPU pool.
struct DrafterExperts {
    HostExpertShape shape{};
    std::shared_ptr<HostExperts> host;
};

std::optional<DrafterExperts> load_drafter_experts(const RuntimeConfig& cfg, const ModelConfig& mc, const NodeRows& split,
                                                   const std::optional<std::filesystem::path>& keep) {
    if (!cfg.drafter_path.has_value() || cfg.drafter_path->empty()) return std::nullopt;
    const checkpoint::Bundle bundle(*cfg.drafter_path);
    if (!is_dspark_gguf(bundle)) return std::nullopt;
    DrafterExperts d{};
    d.shape.inter = mc.inter_size;
    d.shape.hidden = mc.hidden;
    d.shape.in_row = static_cast<std::size_t>(mc.hidden) / 32u * 17u;
    d.shape.down_row = static_cast<std::size_t>(mc.inter_size) / 32u * 17u;
    d.shape.is_mxfp4 = true;
    std::vector<HostExpertSource> sources;
    for (int l = 0;; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const std::array<const checkpoint::TensorInfo*, 3> ti{bundle.find(p + "ffn_gate_exps.weight"),
                                                              bundle.find(p + "ffn_up_exps.weight"),
                                                              bundle.find(p + "ffn_down_exps.weight")};
        if (ti[0] == nullptr) break;
        HostExpertSource src{};
        for (std::size_t i = 0; i < 3; ++i) {
            SEPPIA_CHECK(ti[i] != nullptr && ti[i]->storage == weights::Storage::mxfp4 && ti[i]->mapped,
                         "deepseek: the drafter's experts must be MXFP4");
            const std::size_t one = i < 2 ? d.shape.half_bytes() : d.shape.w2_bytes();
            const int experts = static_cast<int>(ti[i]->bytes / one);
            if (d.shape.experts == 0) d.shape.experts = experts;
            SEPPIA_CHECK(experts == d.shape.experts && experts > k_dspark_vram_slots &&
                             ti[i]->bytes == one * static_cast<std::size_t>(experts),
                         "deepseek: unexpected size of the drafter's experts");
            src.file[i] = ti[i]->mapped;
            src.offset[i] = static_cast<std::size_t>(ti[i]->file_offset);
        }
        sources.push_back(src);
    }
    SEPPIA_CHECK(!sources.empty(), "deepseek: the drafter has no experts");
    d.shape.layers = checked::narrow<int>(sources.size());
    std::optional<std::filesystem::path> keep_draft;
    if (keep) keep_draft = std::filesystem::path(keep->string() + ".draft");
    d.host = HostExperts::load(sources, d.shape, split, keep_draft);
    return d;
}

void load_cpu_experts(LoadedWeights& out, const RuntimeConfig& cfg,
                      std::span<const LayerExpertMeta> metas, std::span<const std::size_t> layers,
                      Stream stream) {
    const ModelConfig& mc = out.cfg;
    HostExpertShape shape{};
    shape.layers = checked::narrow<int>(layers.size());
    shape.experts = mc.experts;
    shape.inter = mc.inter_size;
    shape.hidden = mc.hidden;
    shape.in_row = static_cast<std::size_t>(mc.hidden) / 32u * 17u;
    shape.down_row = static_cast<std::size_t>(mc.inter_size) / 32u * 17u;
    shape.is_mxfp4 = true;  // can_compute_on_cpu lets nothing else through
    std::vector<HostExpertSource> sources;
    for (const std::size_t l : layers) {
        const LayerExpertMeta& em = metas[l];
        SEPPIA_CHECK(em.layout.plane_strides[0] == shape.w13_bytes() &&
                         em.layout.plane_strides[3] == shape.w2_bytes(),
                     "deepseek: unexpected expert size");
        HostExpertSource src{};
        const std::array<const checkpoint::TensorInfo*, 3> ti{em.w1_ti, em.w3_ti, em.w2_ti};
        for (std::size_t p = 0; p < 3; ++p) {
            src.file[p] = ti[p]->mapped;
            src.offset[p] = static_cast<std::size_t>(ti[p]->file_offset);
        }
        sources.push_back(src);
    }
    // SEPPIA_KEEP_EXPERTS: a file in a RAM file system, so that the next start need not read the disk.
    std::optional<std::filesystem::path> keep;
    if (const char* p = std::getenv("SEPPIA_KEEP_EXPERTS"); p != nullptr && *p != 0) keep = p;
    const auto t0 = std::chrono::steady_clock::now();
    const NodeRows split = NodeRows::even(os::probe_cpu_topology());
    const std::shared_ptr<HostExperts> host =
        HostExperts::load(sources, shape, split, keep);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    SpillMoeConfig scfg{};
    scfg.device_id = cfg.memory_plan.cards.empty() ? 0 : cfg.memory_plan.cards[0].device_id;
    scfg.max_decode_rows = k_spill_max_decode_rows;
    scfg.is_wddm = os::k_is_windows;
    scfg.pool_plan = split_pool_near_card(split, scfg.device_id);
    scfg.use_vmm = false;
    scfg.use_staged_prefill = false;
    scfg.host_owners.push_back(host);
    int slots = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        SpillMoeLayerDesc desc{};
        desc.layer = static_cast<int>(layers[i]);
        desc.vram_slots = cfg.memory_plan.expert_layers.at(layers[i]).primary_vram_slots;
        desc.w13_stride_bytes = shape.w13_bytes();
        desc.w2_stride_bytes = shape.w2_bytes();
        desc.host_experts.w13_format = weights::ExpertFormat::mxfp4;
        desc.host_experts.w2_format = weights::ExpertFormat::mxfp4;
        desc.host_experts.gate_up = weights::GateUpLayout::split;
        desc.host_experts.w13 = host->w13(static_cast<int>(i));
        desc.host_experts.w2 = host->w2(static_cast<int>(i));
        desc.shape = nn::moe_shape(mc, false);
        desc.is_host_unpinned = true;
        scfg.layers.push_back(desc);
        slots += desc.vram_slots;
    }
    const auto drafter = load_drafter_experts(cfg, mc, split, keep);
    if (drafter) {
        ModelConfig dc = mc;
        dc.experts = drafter->shape.experts;
        dc.top_k = k_mtp_top_k;
        out.drafter_spill_index = static_cast<int>(scfg.layers.size());
        out.drafter_spill_layers = drafter->shape.layers;
        scfg.host_owners.push_back(drafter->host);
        for (int i = 0; i < drafter->shape.layers; ++i) {
            SpillMoeLayerDesc desc = scfg.layers.front();
            desc.layer = mc.num_layers + i;
            desc.vram_slots = k_dspark_vram_slots;
            desc.host_experts.w13 = drafter->host->w13(i);
            desc.host_experts.w2 = drafter->host->w2(i);
            desc.shape = nn::moe_shape(dc, false);
            desc.is_drafter_layer = true;
            scfg.layers.push_back(desc);
        }
    }
    out.spill_moe = SpillMoe::create(scfg, cfg.facts, stream);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        LayerWeights& lw = out.layers[layers[i]];
        lw.experts = out.spill_moe->layer_gpu_view(static_cast<int>(i));
        lw.spill_index = static_cast<int>(i);
    }
    // Step graphs ring the CPU side and wait for it; the runtime opens its window around them.
    out.supports_in_graph_experts = true;
    char msg[200];
    std::snprintf(msg, sizeof(msg),
                  "deepseek: CPU experts active (%zu layers, %d on the card, %.1f GiB in RAM, %s in %.1f s)",
                  layers.size(), slots, static_cast<double>(host->bytes()) / k_gib_bytes,
                  host->was_kept() ? "found" : "read", sec);
    log::info(msg);
    if (drafter) {
        std::snprintf(msg, sizeof(msg), "deepseek: drafter experts in the CPU pool (%d layers, %.1f GiB in RAM, %s)",
                      drafter->shape.layers, static_cast<double>(drafter->host->bytes()) / k_gib_bytes,
                      drafter->host->was_kept() ? "found" : "read");
        log::info(msg);
        if (drafter->host->blocks_outside_f16() != 0) {
            log::warn("deepseek: " + std::to_string(drafter->host->blocks_outside_f16()) +
                      " expert blocks of the drafter have a scale outside f16");
        }
    }
    out.are_experts_f16 = host->blocks_outside_f16() == 0;
    if (!out.are_experts_f16) {
        log::warn("deepseek: " + std::to_string(host->blocks_outside_f16()) +
                  " expert blocks have a scale outside f16; long prompts are read the slower way");
    }
    if (host->misplaced() > 0.02) {
        std::snprintf(msg, sizeof(msg),
                      "deepseek: %.0f %% of the experts' RAM is on the wrong CPU, writing will be slower. Free RAM on "
                      "both CPUs, run with SYS_NICE, and remove a kept expert file",
                      100.0 * host->misplaced());
        log::warn(msg);
    } else if (host->misplaced() < 0.0) {
        log::warn("deepseek: cannot tell which CPU holds the experts' RAM; in a container, run with SYS_NICE");
    }
}

weights::Expert load_experts_resident(LoadedWeights& out, const checkpoint::Bundle& b,
                                      const LayerExpertMeta& meta, int experts, int hidden,
                                      int inter, Stream stream, Nvfp4Stage& nv_stage) {
    weights::Expert ex{};
    ex.gate_up = weights::GateUpLayout::split;
    ex.w13_format = meta.w13_fmt;
    ex.w2_format = meta.w2_fmt;
    auto upload_single = [&](const checkpoint::TensorInfo* ti, const checkpoint::TensorInfo* sti,
                             const checkpoint::TensorInfo* fti, int rows_per_e, int cols,
                             bool is_gate_up, const void*& wptr,
                             const void*& sptr, const float*& fptr) {
        if (ti->storage == weights::Storage::nvfp4_ggml) {
            const auto raw = b.read_bytes(ti->name);
            const std::size_t code_bytes = static_cast<std::size_t>(experts) *
                                           static_cast<std::size_t>(rows_per_e) * (cols / 2);
            const std::size_t scale_bytes = static_cast<std::size_t>(experts) *
                                            static_cast<std::size_t>(rows_per_e) * (cols / 16);
            std::vector<uint8_t> codes(code_bytes);
            std::vector<uint8_t> scales(scale_bytes);
            if (is_gate_up) {
                model::reorder_nvfp4_gate_up_experts(raw.data(), experts, rows_per_e / 2, cols,
                                                     codes.data(), scales.data());
                ex.gate_up = weights::GateUpLayout::interleaved;
            } else {
                model::reorder_nvfp4_down_experts(raw.data(), experts, rows_per_e, cols,
                                                  codes.data(), scales.data());
            }
            wptr = alloc_and_upload(out, codes.data(), codes.size(), stream);
            sptr = alloc_and_upload(out, scales.data(), scales.size(), stream);
            const std::vector<float> factors =
                model::read_gguf_nvfp4_expert_scales(b, ti->name, experts);
            fptr = static_cast<const float*>(
                alloc_and_upload(out, factors.data(), factors.size() * sizeof(float), stream));
            return;
        }
        const auto raw = b.read_bytes(ti->name);
        if (ti->storage == weights::Storage::u8 && sti != nullptr && fti == nullptr) {
            const auto sraw = b.read_bytes(sti->name);
            const int total_rows = experts * rows_per_e;
            const std::size_t n_blk =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
            std::vector<uint8_t> ggml(n_blk * 17u);
            repack_mxfp4_hf_to_ggml(
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()),
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sraw.data()),
                                         sraw.size()),
                ggml, total_rows, cols);
            wptr = alloc_and_upload(out, ggml.data(), ggml.size(), stream);
            return;
        }
        wptr = alloc_and_upload(out, raw.data(), raw.size(), stream);
        if (sti != nullptr) {
            const auto sraw = b.read_bytes(sti->name);
            sptr = alloc_and_upload(out, sraw.data(), sraw.size(), stream);
        }
        if (fti != nullptr) {
            const auto fv = read_tensor_f32(b, fti->name, tensor_numel(*fti));
            fptr = static_cast<const float*>(
                alloc_and_upload(out, fv.data(), fv.size() * sizeof(float), stream));
        }
    };

    if (meta.w1_ti) {
        if (meta.w1_ti->storage == weights::Storage::nvfp4_ggml) {
            const model::GgufNvfp4SeparateGateUpOut res =
                model::upload_gguf_nvfp4_separate_gate_up_experts(
                    b, *meta.w1_ti, *meta.w3_ti, experts, inter, hidden, false,
                    [&](std::size_t bytes, std::string_view, const void*& dev_out,
                        const void**) -> std::byte* {
                        out.gpu_bufs.emplace_back(bytes);
                        auto* ptr = static_cast<std::byte*>(out.gpu_bufs.back().data());
                        dev_out = ptr;
                        return ptr;
                    },
                    nv_stage.ensure(), stream);
            ex.w13 = res.w13;
            ex.w13_scale = res.w13_scale;
            ex.w13_factor = static_cast<const float*>(alloc_and_upload(
                out, res.factors.data(), res.factors.size() * sizeof(float), stream));
            ex.gate_up = weights::GateUpLayout::interleaved;
        } else {
            const std::size_t half = meta.layout.plane_strides[0] / 2u;
            const std::size_t total_w13 = meta.layout.plane_strides[0] * static_cast<std::size_t>(experts);
            cuda::DeviceBuffer w13_buf(total_w13);
            const auto g_raw = b.read_bytes(meta.w1_ti->name);
            const auto u_raw = b.read_bytes(meta.w3_ti->name);
            std::vector<std::byte> merged(total_w13);
            for (int e = 0; e < experts; ++e) {
                const std::size_t src_off = static_cast<std::size_t>(e) * half;
                const std::size_t dst_off = static_cast<std::size_t>(e) * meta.layout.plane_strides[0];
                std::memcpy(merged.data() + dst_off, g_raw.data() + src_off, half);
                std::memcpy(merged.data() + dst_off + half, u_raw.data() + src_off, half);
            }
            CUDA_CHECK(cudaMemcpyAsync(w13_buf.data(), merged.data(), total_w13,
                                       cudaMemcpyHostToDevice, stream));
            ex.w13 = w13_buf.data();
            out.gpu_bufs.push_back(std::move(w13_buf));
        }
    } else {
        upload_single(meta.w13_ti, meta.w13_scale_ti, meta.w13_factor_ti, 2 * inter, hidden, true,
                      ex.w13, ex.w13_scale, ex.w13_factor);
    }

    upload_single(meta.w2_ti, meta.w2_scale_ti, meta.w2_factor_ti, hidden, inter, false,
                  ex.w2, ex.w2_scale, ex.w2_factor);
    return ex;
}

}  // namespace

void LoadedWeights::sleep_to_ram(Stream stream) {
    if (sleeping) return;
    cuda::sync_setup(stream);
    sleep_backup.clear();
    sleep_backup.resize(gpu_bufs.size());
    sleep_old_ptrs.assign(gpu_bufs.size(), nullptr);
    for (std::size_t i = 0; i < gpu_bufs.size(); ++i) {
        const std::size_t n = gpu_bufs[i].bytes();
        sleep_old_ptrs[i] = gpu_bufs[i].data();
        if (n == 0) continue;
        sleep_backup[i].resize(n);
        CUDA_CHECK(cudaMemcpyAsync(sleep_backup[i].data(), gpu_bufs[i].data(), n,
                                   cudaMemcpyDeviceToHost, stream));
    }
    cuda::sync_download(stream);
    for (auto& b : gpu_bufs) b.reset();
    sleeping = true;
}

void LoadedWeights::wake_from_ram(Stream stream) {
    if (!sleeping) return;
    SEPPIA_CHECK(sleep_backup.size() == gpu_bufs.size() &&
                     sleep_old_ptrs.size() == gpu_bufs.size(),
                 "deepseek::wake_from_ram: backup mismatch");
    struct Moved { std::size_t bytes; void* now; };
    std::map<const std::byte*, Moved> moved;  // by old start; some pointers lie inside a buffer (scales behind their values)
    for (std::size_t i = 0; i < gpu_bufs.size(); ++i) {
        const std::size_t n = sleep_backup[i].size();
        if (n == 0) continue;
        gpu_bufs[i] = cuda::DeviceBuffer(n);
        CUDA_CHECK(cudaMemcpyAsync(gpu_bufs[i].data(), sleep_backup[i].data(), n,
                                   cudaMemcpyHostToDevice, stream));
        if (sleep_old_ptrs[i] != nullptr) moved[static_cast<const std::byte*>(sleep_old_ptrs[i])] = {n, gpu_bufs[i].data()};
    }
    const auto now_at = [&](const void* p) -> const void* {
        const auto* const at = static_cast<const std::byte*>(p);
        auto it = moved.upper_bound(at);
        if (p == nullptr || it == moved.begin()) return p;
        --it;
        const auto off = static_cast<std::size_t>(at - it->first);
        return off < it->second.bytes ? static_cast<const std::byte*>(it->second.now) + off : p;
    };
    auto fix_void = [&](const void*& p) { p = now_at(p); };
    auto fix_f32 = [&](const float*& p) { p = static_cast<const float*>(now_at(p)); };
    auto fix_dense = [&](weights::Dense& d) {
        fix_void(d.data);
        fix_void(d.scales);
        fix_void(d.zeros);
        fix_void(d.swizzled_scales);
    };
    fix_dense(embed);
    fix_f32(final_norm);
    fix_dense(lm_head);
    for (auto& lw : layers) {
        fix_dense(lw.hc_attn_fn);
        fix_f32(lw.hc_attn_bias);
        fix_f32(lw.hc_attn_scale);
        fix_dense(lw.hc_ffn_fn);
        fix_f32(lw.hc_ffn_bias);
        fix_f32(lw.hc_ffn_scale);
        fix_f32(lw.input_norm);
        fix_f32(lw.post_attn_norm);
        fix_dense(lw.wq_a);
        fix_f32(lw.q_norm);
        fix_dense(lw.wq_b);
        fix_dense(lw.wkv_a);
        fix_f32(lw.kv_norm);
        fix_dense(lw.wo_a);
        fix_dense(lw.wo_b);
        fix_f32(lw.attn_sink);
        fix_dense(lw.compress_kv);
        fix_dense(lw.compress_gate_mat);
        fix_f32(lw.compress_gate);
        fix_f32(lw.compress_norm);
        fix_dense(lw.indexer_wq);
        fix_dense(lw.indexer_wk);
        fix_dense(lw.indexer_w_proj);
        fix_f32(lw.indexer_k_norm_w);
        fix_f32(lw.indexer_k_norm_b);
        fix_void(lw.router_w);
        fix_f32(lw.router_bias);
        fix_f32(lw.router_bias_vl);
        fix_dense(lw.shared_gate);
        fix_dense(lw.shared_up);
        fix_dense(lw.shared_down);
        if (!lw.experts_offloaded) {
            fix_void(lw.experts.w13);
            fix_void(lw.experts.w13_scale);
            fix_f32(lw.experts.w13_factor);
            fix_void(lw.experts.w2);
            fix_void(lw.experts.w2_scale);
            fix_f32(lw.experts.w2_factor);
        }
        auto fix_u16 = [&](const uint16_t*& p) { p = static_cast<const uint16_t*>(now_at(p)); };
        for (int i = 0; i < lw.expert_lora.n_w1; ++i) {
            fix_u16(lw.expert_lora.w1[i].a);
            fix_u16(lw.expert_lora.w1[i].b);
        }
        for (int i = 0; i < lw.expert_lora.n_w3; ++i) {
            fix_u16(lw.expert_lora.w3[i].a);
            fix_u16(lw.expert_lora.w3[i].b);
        }
        for (int i = 0; i < lw.expert_lora.n_w2; ++i) {
            fix_u16(lw.expert_lora.w2[i].a);
            fix_u16(lw.expert_lora.w2[i].b);
        }
        fix_dense(lw.engram_gpu.wkv);
        fix_f32(lw.engram_gpu.wg_f32);
    }
    cuda::sync_setup(stream);
    sleep_backup.clear();
    sleep_old_ptrs.clear();
    sleeping = false;
}

std::size_t LoadedWeights::resident_vram_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& b : gpu_bufs) total += b.bytes();
    return total;
}

std::unique_ptr<LoadedWeights> load_weights(const RuntimeConfig& cfg, const Schedule& sched,
                                            const gpu::Facts& facts, Stream stream) {
    auto out = std::make_unique<LoadedWeights>();
    out->cfg = cfg.model;
    out->schedule = sched;
    const bool allow_nvfp4_lt =
        facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();

    std::vector<std::filesystem::path> extras = cfg.extra_weights;
    if (cfg.ple_path.has_value() && !cfg.ple_path->empty()) extras.push_back(*cfg.ple_path);
    out->backing_bundle = std::make_unique<checkpoint::Bundle>(cfg.model_path, extras);
    const checkpoint::Bundle& bundle = *out->backing_bundle;

    const GlobalTensorMap gm = resolve_global_tensors(bundle);
    const int d = out->cfg.hidden;
    const int v = out->cfg.vocab_size;
    Nvfp4Stage nv_stage{};
    const int n_layers = out->cfg.num_layers;
    const auto layer_maps = resolve_layers(bundle, out->cfg, sched);

    DeepSeekLoraCtx lora_ctx{};
    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        lora_stack = std::make_unique<lora::Stack>(
            open_adapters(gm, layer_maps, out->cfg, sched, cfg.loras));
        lora_ctx.stack = lora_stack.get();
        out->active_lora_hash = lora::hash_files(14695981039346656037ULL, cfg.loras);
    }
    DeepSeekLoraCtx* const lctx = lora_ctx.stack != nullptr ? &lora_ctx : nullptr;

    out->embed = load_dense(*out, bundle, gm.embed, v, d, stream, nv_stage, false, false, false, nullptr,
                            lctx, false);
    out->final_norm = load_f32_vec(*out, bundle, gm.final_norm, static_cast<std::size_t>(d), 1.0f,
                                   stream);
    if (gm.lm_head.weight.empty()) {
        out->lm_head = out->embed;
    } else {
        out->lm_head = load_dense(*out, bundle, gm.lm_head, v, d, stream, nv_stage, false, false, false,
                                  nullptr, lctx);
    }

    const std::vector<std::string> vocab_pieces = load_vocab_pieces(bundle);
    out->layers.resize(static_cast<std::size_t>(n_layers));

    std::vector<LayerExpertMeta> expert_metas(static_cast<std::size_t>(n_layers));
    std::size_t fp8_narrow_saved_bytes = 0;

    int engram_ord = 0;
    const std::size_t n_engram = std::max<std::size_t>(1, sched.engram_layer_ids.size());
    for (int l = 0; l < n_layers; ++l) {
        log::progress("load", "done=" + std::to_string(l) + " total=" + std::to_string(n_layers) + " label=weights");
        const bool is_kv_src = sched.is_kv_source(l);
        const bool is_idx_src = sched.is_index_source(l);
        const bool is_eng = sched.is_engram_layer(l);
        const LayerTensorMap& tm = layer_maps[static_cast<std::size_t>(l)];
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];

        const int hc = out->cfg.hc_count;
        const int hc_rows = 2 * hc + hc * hc;
        const auto is_plain_f32 = [&](const TensorSlot& slot) {
            const checkpoint::TensorInfo* ti = slot.weight.empty() ? nullptr : bundle.find(slot.weight);
            return ti != nullptr && ti->storage == weights::Storage::f32 &&
                   !(lctx != nullptr && lctx->stack != nullptr &&
                     lora::has_entries(*lctx->stack, lora::Apply::fold, slot.weight));
        };
        lw.is_hc_fn_f32 = is_plain_f32(tm.hc_attn_fn) && is_plain_f32(tm.hc_ffn_fn);
        const auto load_hc_fn = [&](const TensorSlot& slot) {
            if (!lw.is_hc_fn_f32) {
                return load_dense(*out, bundle, slot, hc_rows, hc * d, stream, nv_stage, true, allow_nvfp4_lt, false,
                                  nullptr, lctx);
            }
            weights::Dense fn{};
            fn.rows = hc_rows;
            fn.cols = hc * d;
            fn.data = load_f32_vec(*out, bundle, slot, static_cast<std::size_t>(hc_rows) * hc * d, 0.0f, stream);
            return fn;
        };
        lw.hc_attn_fn = load_hc_fn(tm.hc_attn_fn);
        lw.hc_attn_bias = load_f32_vec(*out, bundle, tm.hc_attn_bias,
                                       static_cast<std::size_t>(hc_rows), 0.0f, stream);
        lw.hc_attn_scale = load_hc_scale(*out, bundle, tm.hc_attn_scale, hc, 0.01f, stream);
        lw.hc_ffn_fn = load_hc_fn(tm.hc_ffn_fn);
        lw.hc_ffn_bias = load_f32_vec(*out, bundle, tm.hc_ffn_bias,
                                      static_cast<std::size_t>(hc_rows), 0.0f, stream);
        lw.hc_ffn_scale = load_hc_scale(*out, bundle, tm.hc_ffn_scale, hc, 0.01f, stream);

        lw.input_norm = load_f32_vec(*out, bundle, tm.input_norm, static_cast<std::size_t>(d),
                                     1.0f, stream);
        lw.post_attn_norm = load_f32_vec(*out, bundle, tm.post_attn_norm,
                                         static_cast<std::size_t>(d), 1.0f, stream);

        lw.wq_a = load_dense(*out, bundle, tm.wq_a, out->cfg.q_lora_rank, d, stream, nv_stage, true,
                             allow_nvfp4_lt, false, nullptr, lctx);
        lw.q_norm = load_f32_vec(*out, bundle, tm.q_norm,
                                 static_cast<std::size_t>(out->cfg.q_lora_rank), 1.0f, stream);
        lw.wq_b = load_dense(*out, bundle, tm.wq_b, out->cfg.q_heads * out->cfg.head_dim,
                             out->cfg.q_lora_rank, stream, nv_stage, true, allow_nvfp4_lt, false, nullptr,
                             lctx);
        lw.wkv_a = load_dense(*out, bundle, tm.wkv_a, out->cfg.head_dim, d, stream, nv_stage, true,
                              allow_nvfp4_lt, false, nullptr, lctx);
        lw.kv_norm = load_f32_vec(*out, bundle, tm.kv_norm,
                                  static_cast<std::size_t>(out->cfg.head_dim), 1.0f, stream);
        lw.wo_a = load_dense(*out, bundle, tm.wo_a, out->cfg.o_groups * out->cfg.o_lora_rank,
                             (out->cfg.q_heads * out->cfg.head_dim) / out->cfg.o_groups, stream, nv_stage,
                             true, allow_nvfp4_lt, false, nullptr, lctx);
        lw.wo_b = load_dense(*out, bundle, tm.wo_b, d, out->cfg.o_groups * out->cfg.o_lora_rank,
                             stream, nv_stage, true, allow_nvfp4_lt, false, nullptr, lctx);
        if (!tm.attn_sink.weight.empty()) {
            lw.attn_sink = load_f32_vec(*out, bundle, tm.attn_sink,
                                        static_cast<std::size_t>(out->cfg.q_heads), 0.0f, stream);
        }

        if (is_kv_src) {
            if (!tm.compress_kv.weight.empty()) {
                lw.compress_kv = load_dense(*out, bundle, tm.compress_kv, out->cfg.head_dim, d,
                                            stream, nv_stage, true, allow_nvfp4_lt, false, nullptr, lctx);
                if (!tm.compress_gate.weight.empty()) {
                    lw.compress_gate_mat = load_dense(*out, bundle, tm.compress_gate,
                                                      out->cfg.head_dim, d, stream, nv_stage, true,
                                                      allow_nvfp4_lt, false, nullptr, lctx);
                }
            } else {
                lw.compress_gate = load_f32_vec(*out, bundle, tm.compress_gate,
                                                static_cast<std::size_t>(out->cfg.head_dim), 0.0f,
                                                stream);
            }
            lw.compress_norm = load_f32_vec(*out, bundle, tm.compress_norm,
                                            static_cast<std::size_t>(out->cfg.head_dim), 1.0f,
                                            stream);
            lw.indexer_wk = load_dense(*out, bundle, tm.indexer_wk, out->cfg.indexer_head_dim,
                                       out->cfg.head_dim, stream, nv_stage, true, allow_nvfp4_lt, false,
                                       nullptr, lctx);
            lw.indexer_k_norm_w = load_f32_vec(*out, bundle, tm.indexer_k_norm_w,
                                               static_cast<std::size_t>(out->cfg.indexer_head_dim),
                                               1.0f, stream);
            if (!tm.indexer_k_norm_b.weight.empty()) {
                lw.indexer_k_norm_b = load_f32_vec(
                    *out, bundle, tm.indexer_k_norm_b,
                    static_cast<std::size_t>(out->cfg.indexer_head_dim), 0.0f, stream);
            }
        }
        if (is_kv_src || is_idx_src) {
            lw.indexer_wq = load_dense(*out, bundle, tm.indexer_wq,
                                       out->cfg.indexer_q_heads * out->cfg.indexer_head_dim,
                                       out->cfg.q_lora_rank, stream, nv_stage, true, allow_nvfp4_lt, true,
                                       &fp8_narrow_saved_bytes, lctx);
            lw.indexer_w_proj = load_dense(*out, bundle, tm.indexer_w_proj,
                                           out->cfg.indexer_q_heads, d, stream, nv_stage, true,
                                           allow_nvfp4_lt, false, nullptr, lctx);
        }

        const weights::Dense rw = load_dense(*out, bundle, tm.router_w, out->cfg.experts, d, stream, nv_stage,
                                             true, false, false, nullptr, lctx);
        lw.router_w = rw.data;
        lw.router_bias = load_f32_vec(*out, bundle, tm.router_bias,
                                      static_cast<std::size_t>(out->cfg.experts), 0.0f, stream);
        lw.router_bias_vl =
            tm.router_bias_vl.weight.empty()
                ? lw.router_bias
                : load_f32_vec(*out, bundle, tm.router_bias_vl,
                               static_cast<std::size_t>(out->cfg.experts), 0.0f, stream);
        lw.shared_gate = load_dense(*out, bundle, tm.shared_gate, out->cfg.shared_inter_size, d,
                                    stream, nv_stage, true, allow_nvfp4_lt, false, nullptr, lctx);
        lw.shared_up = load_dense(*out, bundle, tm.shared_up, out->cfg.shared_inter_size, d, stream, nv_stage,
                                  true, allow_nvfp4_lt, false, nullptr, lctx);
        lw.shared_down = load_dense(*out, bundle, tm.shared_down, d, out->cfg.shared_inter_size,
                                    stream, nv_stage, true, allow_nvfp4_lt, false, nullptr, lctx);

        if (lctx != nullptr) {
            auto alloc_dev = [&](std::size_t bytes) -> void* {
                out->gpu_bufs.emplace_back(bytes);
                return out->gpu_bufs.back().data();
            };
            auto on_applied = [&](std::string_view key, std::size_t) {
                lora_ctx.applied.insert(std::string(lora::strip_prefixes(key)));
            };
            model::load_expert_lora_proj(*lora_ctx.stack, expert_lora_key(l, "gate_proj"),
                                         out->cfg.inter_size, lw.expert_lora.w1,
                                         lw.expert_lora.n_w1, alloc_dev, stream, nullptr,
                                         on_applied, "deepseek::load");
            model::load_expert_lora_proj(*lora_ctx.stack, expert_lora_key(l, "up_proj"),
                                         out->cfg.inter_size, lw.expert_lora.w3,
                                         lw.expert_lora.n_w3, alloc_dev, stream, nullptr,
                                         on_applied, "deepseek::load");
            model::load_expert_lora_proj(*lora_ctx.stack, expert_lora_key(l, "down_proj"), d,
                                         lw.expert_lora.w2, lw.expert_lora.n_w2, alloc_dev, stream,
                                         nullptr, on_applied, "deepseek::load");
        }

        expert_metas[static_cast<std::size_t>(l)] =
            inspect_layer_experts(bundle, tm, out->cfg, l);

        if (is_eng && !tm.engram_table_shards.empty()) {
            EngramHashConfig hcfg{};
            hcfg.layer_id = l;
            hcfg.vocab_size = out->cfg.vocab_size;
            hcfg.max_ngram_size =
                out->cfg.ple_ngram_size > 0 ? out->cfg.ple_ngram_size : k_engram_max_ngram;
            hcfg.heads_per_ngram = out->cfg.ple_heads_per_ngram > 0 ? out->cfg.ple_heads_per_ngram
                                                                    : k_engram_heads_per_ngram;
            hcfg.vocab_base =
                out->cfg.ple_vocab_base > 0 ? out->cfg.ple_vocab_base : k_engram_vocab_base;
            hcfg.layer_ordinal = engram_ord++;
            const EngramParams ep = EngramParams::from_bundle(hcfg, bundle, vocab_pieces);
            lw.has_engram =
                lw.engram_host.load_from_shards(ep, bundle, tm.engram_table_shards, false);
            if (lw.has_engram && cfg.ple_io != PleIoPreference::mmap) {
                const std::size_t tbl_bytes = lw.engram_host.total_bytes();
                const std::optional<std::size_t> per_table_req =
                    cfg.ple_cache_bytes.has_value()
                        ? std::optional<std::size_t>(*cfg.ple_cache_bytes / n_engram)
                        : std::nullopt;
                const std::size_t cache_bytes = select_host_table_cache_bytes(
                    tbl_bytes, per_table_req, "engram_cache_clamped", "deepseek_engram");
                (void)lw.engram_host.enable_direct_io(cache_bytes);
            }
            lw.engram_gpu.wkv = load_dense(*out, bundle, tm.engram_wkv, (hc + 1) * d,
                                           out->cfg.ple_embed_dim, stream, nv_stage, true, allow_nvfp4_lt,
                                           true, &fp8_narrow_saved_bytes, lctx);
            if (!tm.engram_gate.weight.empty()) {
                lw.engram_gpu.wg_f32 = load_f32_vec(
                    *out, bundle, tm.engram_gate, static_cast<std::size_t>(hc) * d, 1.0f, stream);
            } else {
                const auto qn = read_tensor_f32(bundle, tm.engram_q_norm.weight,
                                                static_cast<std::size_t>(hc) * d);
                const auto kn = read_tensor_f32(bundle, tm.engram_k_norm.weight,
                                                static_cast<std::size_t>(hc) * d);
                std::vector<float> wg(static_cast<std::size_t>(hc) * d, 1.0f);
                for (std::size_t i = 0; i < wg.size(); ++i) {
                    const float qv = i < qn.size() ? qn[i] : 1.0f;
                    const float kv = i < kn.size() ? kn[i] : 1.0f;
                    wg[i] = qv * kv;
                }
                lw.engram_gpu.wg_f32 = static_cast<const float*>(
                    alloc_and_upload(*out, wg.data(), wg.size() * sizeof(float), stream));
            }
            lw.engram_gpu.hidden = d;
            lw.engram_gpu.hc_count = hc;
            lw.engram_gpu.embed_dim = out->cfg.ple_embed_dim;
            lw.engram_gpu.rms_eps = out->cfg.rms_norm_eps;
        }
    }

    out->has_dspark_weights = native_drafter(bundle, cfg.model) == draft::Kind::dspark;

    nv_stage.drain();
    cuda::sync_setup(stream);

    std::vector<std::size_t> cpu_layers;
    std::vector<ExpertLayerDesc> tier_descs;
    tier_descs.reserve(expert_metas.size());
    for (const auto& em : expert_metas) {
        const auto lp = expert_binding(cfg.memory_plan, em.layout, expert_metas.size());
        LayerWeights& lw = out->layers[static_cast<std::size_t>(lp.layer)];
        if (lp.primary_vram_slots == em.layout.experts) {
            lw.experts = load_experts_resident(*out, bundle, em, out->cfg.experts, d,
                                               out->cfg.inter_size, stream, nv_stage);
            continue;
        }
        if (cfg.memory_plan.resolved_spill_mode == SpillMode::hybrid) {
            SEPPIA_CHECK(can_compute_on_cpu(em), "deepseek: experts of this format cannot run on the CPU");
            cpu_layers.push_back(static_cast<std::size_t>(lp.layer));
            continue;
        }
        ExpertLayerDesc desc{};
        desc.layer = lp.layer;
        desc.experts = em.layout.experts;
        desc.fetch_scratch_slots = lp.fetch_scratch_slots;
        desc.lru_slots = lp.primary_vram_slots;
        desc.ram_slots = lp.ram_slots;
        desc.nvme_slots = lp.nvme_slots;
        desc.plane_count = 2;

        desc.planes[0].stride_bytes = em.layout.plane_strides[0];
        if (em.w1_ti) {
            desc.planes[0].nvme_file = em.w1_ti->mapped;
            desc.planes[0].nvme_offset_bytes = static_cast<std::size_t>(em.w1_ti->file_offset);
            desc.planes[0].nvme_file_hi = em.w3_ti->mapped;
            desc.planes[0].nvme_offset_hi_bytes =
                static_cast<std::size_t>(em.w3_ti->file_offset);
        } else {
            desc.planes[0].nvme_file = em.w13_ti->mapped;
            desc.planes[0].nvme_offset_bytes = static_cast<std::size_t>(em.w13_ti->file_offset);
        }
        desc.planes[1].stride_bytes = em.layout.plane_strides[3];
        desc.planes[1].nvme_file = em.w2_ti->mapped;
        desc.planes[1].nvme_offset_bytes = static_cast<std::size_t>(em.w2_ti->file_offset);

        SEPPIA_CHECK(desc.planes[0].nvme_file && desc.planes[1].nvme_file &&
                         (!em.w1_ti || desc.planes[0].nvme_file_hi),
                     "deepseek: missing mapped expert planes");
        lw.expert_tier_index = checked::narrow<int>(tier_descs.size());
        lw.experts_offloaded = true;
        tier_descs.push_back(desc);
    }

    if (!cpu_layers.empty()) load_cpu_experts(*out, cfg, expert_metas, cpu_layers, stream);

    if (!tier_descs.empty()) {
        int active_dev = 0;
        CUDA_CHECK(cudaGetDevice(&active_dev));
        out->expert_tier = std::make_unique<ExpertTier>();
        out->expert_tier->init(active_dev, tier_descs, cfg.memory_plan.expert_ram_bytes,
                               0xD541ULL, stream);
        out->has_offloaded_experts = true;
        out->supports_in_graph_experts = out->expert_tier->supports_in_graph_fill();

        std::vector<int32_t> init_ids(static_cast<std::size_t>(out->cfg.experts));
        std::iota(init_ids.begin(), init_ids.end(), 0);
        for (std::size_t ti = 0; ti < tier_descs.size(); ++ti) {
            const int l = tier_descs[ti].layer;
            LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];
            const LayerExpertMeta& em = expert_metas[static_cast<std::size_t>(l)];
            lw.experts.gate_up = weights::GateUpLayout::split;
            lw.experts.w13_format = em.w13_fmt;
            lw.experts.w2_format = em.w2_fmt;
            lw.experts.w13 = out->expert_tier->plane_gpu_base(ti, 0);
            lw.experts.w2 = out->expert_tier->plane_gpu_base(ti, 1);
            lw.moe_cache = out->expert_tier->table(ti);
            lw.experts_in_graph_cache = out->supports_in_graph_experts && lw.moe_cache.is_backed();

            if (tier_descs[ti].ram_slots > 0) {
                const int r_cnt = tier_descs[ti].ram_slots;
                out->expert_tier->seed_ram_from_nvme(
                    ti, std::span<const int32_t>(init_ids.data(), static_cast<std::size_t>(r_cnt)));
            }
            if (lw.experts_in_graph_cache) {
                kernels::moe::cache::seed(lw.moe_cache, stream);
            } else {
                const int v_cnt = tier_descs[ti].fetch_scratch_slots + tier_descs[ti].lru_slots;
                out->expert_tier->seed_lru_experts(
                    ti, std::span<const int32_t>(init_ids.data(), static_cast<std::size_t>(v_cnt)),
                    stream);
            }
        }

        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "deepseek: expert tiers active (%zu layers, fp8 narrow saved %.1f MiB)",
                      tier_descs.size(), static_cast<double>(fp8_narrow_saved_bytes) / k_mib_bytes);
        log::info(msg);
    }

    if (fp8_narrow_saved_bytes > 0 && !out->has_offloaded_experts) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "deepseek: lossless FP8 narrowing saved %.1f MiB VRAM (resident=%.2f GiB)",
                      static_cast<double>(fp8_narrow_saved_bytes) / k_mib_bytes,
                      static_cast<double>(out->resident_vram_bytes()) / k_gib_bytes);
        log::info(msg);
    }

    if (lora_stack != nullptr) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, lora_ctx.applied,
                                 "deepseek::load_weights");
    }

    out->resolved_policy = model::resolve_loaded_policy(
        cfg.policy, out->layers.size(), out->embed.format, out->lm_head.format, false,
        [&](std::size_t i) {
            const LayerWeights& lw = out->layers[i];
            model::ResolvedLayerFormats f{};
            if (lw.wq_a.data != nullptr) f.wproj = lw.wq_a.format;
            if (lw.wo_b.data != nullptr) f.wo = lw.wo_b.format;
            if (lw.experts.w13 != nullptr || lw.experts_offloaded) {
                f.w13 = lw.experts.w13_format;
                f.w2 = lw.experts.w2_format;
            }
            return f;
        });

    nv_stage.drain();
    cuda::sync_setup(stream);
    return out;
}

std::unique_ptr<DSparkWeights> load_dspark_gguf(const checkpoint::Bundle& bundle, const LoadedWeights& target, Stream stream) {
    const gguf::File* const gf = bundle.gguf();
    SEPPIA_CHECK(gf != nullptr && is_dspark_gguf(bundle), "deepseek::load_dspark_gguf: not a DSpark file");
    const ModelConfig& cfg = target.cfg;
    const auto number = [&](const char* key, int64_t fallback) {
        return checked::narrow<int>(gf->kv_i64(std::string("dflash.") + key).value_or(fallback));
    };
    auto out = std::make_unique<DSparkWeights>();
    out->num_layers = number("block_count", k_mtp_layers);
    out->hidden = cfg.hidden;
    out->vocab = cfg.vocab_size;
    out->experts = out->active_experts = number("expert_count", k_mtp_experts);
    out->top_k = number("expert_used_count", k_mtp_top_k);
    out->q_heads = number("attention.head_count", k_q_heads);
    out->head_dim = number("attention.key_length", k_head_dim);
    out->q_lora_rank = number("attention.q_lora_rank", k_q_lora_rank);
    out->o_lora_rank = number("attention.output_lora_rank", k_o_lora_rank);
    out->o_groups = number("attention.output_group_count", k_o_groups);
    out->hc_count = number("hyper_connection.count", k_hc_count);
    out->rms_eps = static_cast<float>(gf->kv_f64("dflash.attention.layer_norm_rms_epsilon").value_or(k_rms_norm_eps));
    out->routed_scaling_factor = static_cast<float>(gf->kv_f64("dflash.expert_weights_scale").value_or(k_routed_scaling_factor));
    out->swiglu_limit = cfg.swiglu_limit;
    SEPPIA_CHECK(number("embedding_length", 0) == cfg.hidden && out->top_k == k_mtp_top_k && out->head_dim == k_head_dim &&
                     number("attention.sliding_window", 0) == k_dspark_history_rows &&
                     number("block_size", 0) >= k_dspark_max_draft && number("feed_forward_length", 0) == k_moe_inter_dim &&
                     number("hyper_connection.sinkhorn_iterations", 0) == k_hc_sinkhorn_iters && number("expert_gating_func", 4) == 4 &&
                     gf->kv_f64("dflash.rope.freq_base").value_or(k_rope_theta_local) == static_cast<double>(k_rope_theta_local),
                 "deepseek: a DSpark drafter of another shape than this engine knows");
    SEPPIA_CHECK(target.spill_moe != nullptr && target.drafter_spill_index >= 0 && target.drafter_spill_layers == out->num_layers,
                 "deepseek: the drafter's experts are not in the CPU pool; give its file with --drafter-path when the engine starts");

    LoadedWeights tmp{};
    tmp.cfg = cfg;
    Nvfp4Stage stage;
    const int d = cfg.hidden, hc = out->hc_count, hc_rows = 2 * hc + hc * hc;
    const auto slot = [&](const std::string& name) {
        SEPPIA_CHECK(bundle.contains(name), ("deepseek: the drafter's file lacks " + name).c_str());
        TensorSlot t{};
        t.weight = name;
        return t;
    };
    const auto dense = [&](const std::string& name, int rows, int cols) {
        const checkpoint::TensorInfo* const ti = bundle.find(slot(name).weight);
        SEPPIA_CHECK(tensor_numel(*ti) == static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols),
                     ("deepseek: unexpected shape of " + name).c_str());
        return load_dense(tmp, bundle, slot(name), rows, cols, stream, stage);
    };
    const auto vec = [&](const std::string& name, int count) {
        SEPPIA_CHECK(tensor_numel(*bundle.find(slot(name).weight)) == static_cast<std::size_t>(count),
                     ("deepseek: unexpected length of " + name).c_str());
        return load_f32_vec(tmp, bundle, slot(name), static_cast<std::size_t>(count), 0.0f, stream);
    };

    out->main_proj = dense("fc.weight", d, out->num_taps * d);
    out->main_norm = vec("enc.output_norm.weight", d);
    out->final_norm = vec("output_norm.weight", d);
    const checkpoint::TensorInfo* const w1 = bundle.find("markov_w1.weight");
    out->markov_rank = checked::narrow<int>(tensor_numel(*w1) / static_cast<std::size_t>(cfg.vocab_size));
    out->markov_w1 = dense("markov_w1.weight", cfg.vocab_size, out->markov_rank);
    out->markov_w2 = dense("markov_w2.weight", cfg.vocab_size, out->markov_rank);
    SEPPIA_CHECK(out->markov_w1.format == weights::DenseFormat::bf16 && out->markov_w2.format == weights::DenseFormat::bf16,
                 "deepseek: the drafter's markov matrices must be bf16 or float");
    if (bundle.contains("conf_proj.weight")) out->conf_proj = vec("conf_proj.weight", d + out->markov_rank);
    SEPPIA_CHECK(!bundle.contains("conf_proj.bias"), "deepseek: the drafter's confidence has a bias, which is not known here");

    out->layers.resize(static_cast<std::size_t>(out->num_layers));
    for (int l = 0; l < out->num_layers; ++l) {
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.is_hc_fn_f32 = true;
        for (const bool ffn : {false, true}) {
            const std::string q = p + (ffn ? "hc_ffn_" : "hc_attn_");
            weights::Dense& fn = ffn ? lw.hc_ffn_fn : lw.hc_attn_fn;
            fn.rows = hc_rows;
            fn.cols = hc * d;
            fn.data = vec(q + "fn.weight", hc_rows * hc * d);
            (ffn ? lw.hc_ffn_bias : lw.hc_attn_bias) = vec(q + "base.weight", hc_rows);
            (ffn ? lw.hc_ffn_scale : lw.hc_attn_scale) = load_hc_scale(tmp, bundle, slot(q + "scale.weight"), hc, 0.01f, stream);
        }
        lw.input_norm = vec(p + "attn_norm.weight", d);
        lw.post_attn_norm = vec(p + "ffn_norm.weight", d);
        lw.wq_a = dense(p + "attn_q_a.weight", out->q_lora_rank, d);
        lw.q_norm = vec(p + "attn_q_a_norm.weight", out->q_lora_rank);
        lw.wq_b = dense(p + "attn_q_b.weight", out->q_heads * out->head_dim, out->q_lora_rank);
        lw.wkv_a = dense(p + "attn_kv.weight", out->head_dim, d);
        lw.kv_norm = vec(p + "attn_kv_a_norm.weight", out->head_dim);
        lw.wo_a = dense(p + "attn_output_a.weight", out->o_groups * out->o_lora_rank, out->q_heads * out->head_dim / out->o_groups);
        lw.wo_b = dense(p + "attn_output_b.weight", d, out->o_groups * out->o_lora_rank);
        lw.attn_sink = vec(p + "attn_sinks.weight", out->q_heads);
        const weights::Dense router = dense(p + "ffn_gate_inp.weight", out->experts, d);
        SEPPIA_CHECK(router.format == weights::DenseFormat::bf16, "deepseek: the drafter's router must be stored unquantized");
        lw.router_w = router.data;
        lw.router_bias = vec(p + "exp_probs_b.bias", out->experts);
        lw.shared_gate = dense(p + "ffn_gate_shexp.weight", k_shared_inter_dim, d);
        lw.shared_up = dense(p + "ffn_up_shexp.weight", k_shared_inter_dim, d);
        lw.shared_down = dense(p + "ffn_down_shexp.weight", d, k_shared_inter_dim);
        lw.spill_index = target.drafter_spill_index + l;
        lw.experts = target.spill_moe->layer_gpu_view(lw.spill_index);
    }
    stage.drain();
    cuda::sync_setup(stream);
    out->gpu_bufs = std::move(tmp.gpu_bufs);

    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](std::string_view v) {
        for (const char ch : v) h = (h ^ static_cast<unsigned char>(ch)) * 1099511628211ULL;
    };
    for (const auto& t : bundle.tensors()) {
        mix(t.name);
        mix(std::to_string(t.file_offset) + ":" + std::to_string(t.bytes));
    }
    // The norm vectors are small and differ between two trainings of the same shape.
    for (const char* name : {"enc.output_norm.weight", "output_norm.weight"}) {
        const auto raw = bundle.read_bytes(name);
        mix(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()));
    }
    out->weights_hash = h;
    return out;
}

}  // namespace seppia::models::deepseek
