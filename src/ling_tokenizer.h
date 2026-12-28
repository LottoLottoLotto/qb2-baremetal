// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Native C++20 HuggingFace tokenizer.json Byte-Level BPE Tokenizer + Official Bailing-V3
// Chat Template formatter for inclusionAI/Ling-3.3-flash.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ling {

struct LingChatMessage {
    std::string role;              // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content; // Optional preserved thinking content for assistant turns
};

class LingTokenizer {
public:
    LingTokenizer() = default;

    // Load HuggingFace tokenizer.json (e.g. /home/ttuser/work/models/Ling-3.3-flash-packed/tokenizer.json).
    bool load(const std::string &tokenizer_json_path, std::string *err = nullptr);
    bool is_loaded() const noexcept { return loaded_; }

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(const int32_t *ids, size_t n, bool skip_special = false) const;
    std::string decode_piece(int32_t id, bool skip_special = false) const;

    bool is_eos(int32_t id) const noexcept;
    bool is_special(int32_t id) const noexcept;
    uint32_t vocab_size() const noexcept { return uint32_t(id_to_token_.size()); }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }

private:
    void encode_ordinary(std::string_view text, std::vector<int32_t> &out) const;
    void encode_piece(std::string_view piece, std::vector<int32_t> &out) const;

    bool loaded_ = false;
    int32_t bos_id_ = 156891; // <|startoftext|>
    int32_t eos_id_ = 156895; // <|role_end|>
    std::unordered_set<int32_t> eos_ids_{156892, 156895}; // <|endoftext|>, <|role_end|>

    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> id_is_special_;
    std::vector<uint8_t> id_is_added_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;

    struct AddedTok {
        std::string content;
        int32_t id = 0;
        bool special = false;
    };
    std::vector<AddedTok> added_tokens_; // Sorted longest-first for greedy matching
    std::array<int16_t, 512> byte_decoder_{};
};

// Format multi-turn conversation using inclusionAI/Ling-3.3-flash's official Bailing-V3 chat template.
std::string format_bailing_v3_chat(const std::vector<LingChatMessage> &messages, bool enable_thinking = true,
                                   bool add_generation_prompt = true);

} // namespace ling
