#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace gemma {

// Matches llama_token_type in gguf metadata
enum class TokenType : int32_t {
    UNDEFINED    = 0,
    NORMAL       = 1,
    UNKNOWN      = 2,
    CONTROL      = 3,
    USER_DEFINED = 4,
    UNUSED       = 5,
    BYTE         = 6,
};

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
public:
    bool load(const GGUFFile& gguf, std::string* err_out = nullptr);

    // Encode text into token IDs (matching llama.cpp SPM tokenization)
    std::vector<int32_t> encode(const std::string& text,
                                bool add_special = true,
                                bool parse_special = true) const;

    // Decode a single token to bytes (empty if skip_special && control token)
    std::string decode_token(int32_t id, bool skip_special = true) const;

    // Decode a sequence of token IDs
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

    // Format OpenAI messages using Gemma 3 chat template
    // Note: does NOT prepend "<bos>" string; caller tokenizes with add_special=true (or we prepend bos_id once).
    std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                    bool add_generation_prompt = true) const;

    int32_t vocab_size() const { return static_cast<int32_t>(tokens_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t eot_id() const { return eot_id_; }
    bool is_eog(int32_t id) const;
    bool is_control(int32_t id) const;

private:
    struct TokenEntry {
        std::string text;
        float score = 0.0f;
        TokenType type = TokenType::NORMAL;
    };

    std::vector<TokenEntry> tokens_;
    std::unordered_map<std::string, int32_t> text_to_id_;
    std::vector<int32_t> special_tokens_; // sorted descending by text.size()
    int32_t byte_tokens_[256];

    int32_t bos_id_ = 2;
    int32_t eos_id_ = 1;
    int32_t eot_id_ = 106; // <end_of_turn> for Gemma 3, resolved dynamically from vocab
    int32_t unk_id_ = 3;
    bool add_bos_ = true;
    bool add_eos_ = false;
    bool add_space_prefix_ = false;
    bool escape_whitespaces_ = true;
};

} // namespace gemma
