// Thinking-budget token resolution and startup log formatting shared between xenithium-server and host tests.
#pragma once

#include <string>
#include <string_view>

#include "xenithium/core/batch_engine.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace xenithium::server_cli {

// Escapes control characters (notably \n / \r) so a custom delimiter token never breaks a single-line startup log.
inline std::string sanitize_thinking_end_label(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20 || c == 0x7f) out += ' ';
    else out += static_cast<char>(c);
  }
  return out;
}

// Populates bc.thinking_budget / thinking_open / thinking_close / thinking_end from the server options and tokenizer.
// Returns the resolved single-line close-delimiter label (empty when thinking_budget <= 0 or no end token was found).
inline std::string configure_thinking_budget(const serve::Options &o, const text::Tokenizer &tok, core::BatchConfig &bc) {
  bc.thinking_budget = o.thinking_budget;
  bc.thinking_close.clear();
  bc.thinking_open.clear();
  bc.thinking_end = -1;
  if (o.thinking_budget <= 0) return {};

  bc.thinking_close = tok.encode(o.thinking_end_str);
  if (const int32_t id = tok.token_id("</think>"); id >= 0) {
    bc.thinking_end = id;
    return "</think>";
  }
  if (const int32_t id = tok.token_id("</think:opensource>"); id >= 0) {  // Hy4.1
    bc.thinking_end = id;
    return "</think:opensource>";
  }
  if (const int32_t eom = tok.token_id("<|eom|>"); eom >= 0 && tok.token_id("<|message|>") >= 0) {
    // Muse-Glimmer: reasoning is a message to "self" that <|eom|> ends; the model opens the next one (its answer) itself. The closing
    // text goes without the "</think>" its vocabulary does not have.
    std::string close = o.thinking_end_str;
    if (const size_t p = close.find("</think>"); p != std::string::npos) close.erase(p);
    while (!close.empty() && close.back() == '\n') close.pop_back();
    bc.thinking_close = tok.encode(close);
    bc.thinking_open = tok.encode(" to=self<|message|>");
    bc.thinking_end = eom;
    return "<|eom|>";
  }
  if (const int32_t nemo = tok.token_id("[/THINK]"); nemo >= 0) {
    // NemoChonk: reasoning opens with [THINK] and closes with [/THINK]. Strip the default "</think>"
    // suffix when present (unless the caller explicitly included [/THINK]) so zero-flag --thinking-budget
    // does not inject literal "</think>" before [/THINK].
    std::string close = o.thinking_end_str;
    if (const size_t p = close.find("</think>"); p != std::string::npos && close.find("[/THINK]") == std::string::npos) {
      close.erase(p);
      while (!close.empty() && close.back() == '\n') close.pop_back();
      bc.thinking_close = tok.encode(close);
    }
    if (const int32_t th = tok.token_id("[THINK]"); th >= 0) bc.thinking_open = {th};
    bc.thinking_end = nemo;
    return "[/THINK]";
  }
  if (!o.thinking_end_str.empty()) {
    if (const int32_t custom = tok.token_id(o.thinking_end_str); custom >= 0) {
      bc.thinking_end = custom;
      return o.thinking_end_str;
    }
  }
  return {};
}

// Formats the parenthetical suffix of the startup log line for --thinking-budget.
inline std::string thinking_budget_end_note(int32_t thinking_end, std::string_view end_label) {
  if (thinking_end >= 0) {
    const std::string label = end_label.empty() ? "thinking_end" : sanitize_thinking_end_label(end_label);
    return " (" + label + " = " + std::to_string(thinking_end) + ")";
  }
  return " (this tokenizer has no thinking-end token)";
}

}  // namespace xenithium::server_cli
