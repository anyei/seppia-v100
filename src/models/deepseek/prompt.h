#pragma once

#include "models/deepseek/arch.h"
#include "text/chat.h"

#include <cstdint>
#include <string_view>

namespace seppia::models::deepseek {

inline constexpr std::string_view k_bos_token = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view k_eos_token = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view k_user_token = "<｜User｜>";
inline constexpr std::string_view k_assistant_token = "<｜Assistant｜>";
inline constexpr std::string_view k_think_open = "<think>";
inline constexpr std::string_view k_think_close = "</think>";
inline constexpr std::string_view k_dsml_calls_open = "<｜DSML｜function_calls>";
inline constexpr std::string_view k_dsml_calls_close = "</｜DSML｜function_calls>";
inline constexpr std::string_view k_dsml_invoke_open = "<｜DSML｜invoke name=\"";
inline constexpr std::string_view k_dsml_invoke_name_close = "\">";
inline constexpr std::string_view k_dsml_invoke_close = "</｜DSML｜invoke>";
inline constexpr std::string_view k_dsml_param_open = "<｜DSML｜parameter name=\"";
inline constexpr std::string_view k_dsml_param_name_close = "\">";
inline constexpr std::string_view k_dsml_param_close = "</｜DSML｜parameter>";
inline constexpr std::string_view k_dsml_param_str_true = "\" string=\"true";
inline constexpr std::string_view k_dsml_param_str_false = "\" string=\"false";
// Checkpoint 1214 writes "<｜DSML｜ calls>": a space after the token, and another name for the block.
inline constexpr std::string_view k_dsml_spaced_calls_open = "<｜DSML｜ calls>";
inline constexpr std::string_view k_dsml_spaced_calls_close = "</｜DSML｜ calls>";
inline constexpr std::string_view k_dsml_spaced_invoke_open = "<｜DSML｜ invoke name=\"";
inline constexpr std::string_view k_dsml_spaced_invoke_close = "</｜DSML｜ invoke>";
inline constexpr std::string_view k_dsml_spaced_param_open = "<｜DSML｜ parameter name=\"";
inline constexpr std::string_view k_dsml_spaced_param_close = "</｜DSML｜ parameter>";
inline constexpr std::string_view k_image_placeholder = "<｜image｜>";

const text::ChatDialect& chat_dialect() noexcept;

}  // namespace seppia::models::deepseek
