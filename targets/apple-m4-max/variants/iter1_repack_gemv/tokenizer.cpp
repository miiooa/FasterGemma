#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <list>
#include <queue>
#include <string_view>

namespace gemma {

namespace {

constexpr const char* kEscapedSpace = "\xe2\x96\x81"; // U+2581 '▁'

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0x00) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string trim_ws(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

bool parse_byte_token(const std::string& tok, uint8_t& out_byte) {
    if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int hi = hex(tok[3]);
        int lo = hex(tok[4]);
        if (hi >= 0 && lo >= 0) {
            out_byte = static_cast<uint8_t>((hi << 4) | lo);
            return true;
        }
    }
    return false;
}

struct Symbol {
    int prev = -1;
    int next = -1;
    const char* text = nullptr;
    size_t n = 0;
};

struct Bigram {
    int left = -1;
    int right = -1;
    float score = 0.0f;
    size_t size = 0;

    bool operator<(const Bigram& other) const {
        // Max-heap by score; tie-break by smaller left index
        return (score < other.score) || (score == other.score && left > other.left);
    }
};

struct Fragment {
    bool is_token = false;
    int32_t token_id = -1;
    size_t offset = 0;
    size_t length = 0;
};

} // namespace

bool Tokenizer::load(const GGUFFile& gguf, std::string* err_out) {
    const auto* kv_tokens = gguf.get_kv("tokenizer.ggml.tokens");
    if (!kv_tokens || kv_tokens->type != GGUFValueType::ARRAY ||
        kv_tokens->arr.elem_type != GGUFValueType::STRING) {
        if (err_out) *err_out = "Missing tokenizer.ggml.tokens array in GGUF";
        return false;
    }

    const auto& strs = kv_tokens->arr.str;
    const size_t n = strs.size();
    tokens_.resize(n);
    text_to_id_.clear();
    text_to_id_.reserve(n * 2);

    const auto* kv_scores = gguf.get_kv("tokenizer.ggml.scores");
    const auto* kv_types = gguf.get_kv("tokenizer.ggml.token_type");

    for (int i = 0; i < 256; ++i) byte_tokens_[i] = -1;

    for (size_t i = 0; i < n; ++i) {
        tokens_[i].text = strs[i];
        if (kv_scores && kv_scores->arr.f32.size() == n) {
            tokens_[i].score = kv_scores->arr.f32[i];
        } else {
            tokens_[i].score = -static_cast<float>(i);
        }
        if (kv_types && kv_types->arr.i32.size() == n) {
            tokens_[i].type = static_cast<TokenType>(kv_types->arr.i32[i]);
        } else if (kv_types && kv_types->arr.u32.size() == n) {
            tokens_[i].type = static_cast<TokenType>(kv_types->arr.u32[i]);
        } else {
            tokens_[i].type = TokenType::NORMAL;
        }

        // First occurrence wins if duplicates exist
        if (text_to_id_.find(tokens_[i].text) == text_to_id_.end()) {
            text_to_id_[tokens_[i].text] = static_cast<int32_t>(i);
        }

        if (tokens_[i].type == TokenType::BYTE) {
            uint8_t b = 0;
            if (parse_byte_token(tokens_[i].text, b)) {
                byte_tokens_[b] = static_cast<int32_t>(i);
            }
        }
    }

    // Fallback check for <0xXX> tokens even if token_type wasn't marked BYTE
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = 0;
        if (parse_byte_token(tokens_[i].text, b) && byte_tokens_[b] < 0) {
            byte_tokens_[b] = static_cast<int32_t>(i);
        }
    }

    bos_id_ = gguf.get_i32("tokenizer.ggml.bos_token_id", 2);
    eos_id_ = gguf.get_i32("tokenizer.ggml.eos_token_id", 1);
    unk_id_ = gguf.get_i32("tokenizer.ggml.unknown_token_id", 3);
    add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", true);
    add_eos_ = gguf.get_bool("tokenizer.ggml.add_eos_token", false);
    add_space_prefix_ = gguf.get_bool("tokenizer.ggml.add_space_prefix", false);
    escape_whitespaces_ = gguf.get_bool("tokenizer.ggml.escape_whitespaces", true);

    auto it_eot = text_to_id_.find("<end_of_turn>");
    if (it_eot != text_to_id_.end()) {
        eot_id_ = it_eot->second;
    } else {
        eot_id_ = gguf.get_i32("tokenizer.ggml.eot_token_id", eos_id_);
    }

    // Build special tokens list (CONTROL | USER_DEFINED | UNKNOWN), sorted longest-first
    special_tokens_.clear();
    for (size_t i = 0; i < n; ++i) {
        auto t = tokens_[i].type;
        if ((t == TokenType::CONTROL || t == TokenType::USER_DEFINED || t == TokenType::UNKNOWN) &&
            !tokens_[i].text.empty()) {
            special_tokens_.push_back(static_cast<int32_t>(i));
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [this](int32_t a, int32_t b) {
                  if (tokens_[a].text.size() != tokens_[b].text.size()) {
                      return tokens_[a].text.size() > tokens_[b].text.size();
                  }
                  return a < b;
              });

    return true;
}

bool Tokenizer::is_eog(int32_t id) const {
    return id == eos_id_ || id == eot_id_;
}

bool Tokenizer::is_control(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return false;
    return tokens_[id].type == TokenType::CONTROL;
}

std::vector<int32_t> Tokenizer::encode(const std::string& raw_text,
                                       bool add_special,
                                       bool parse_special) const {
    std::vector<int32_t> output;
    if (add_special && add_bos_ && bos_id_ >= 0) {
        output.push_back(bos_id_);
    }
    if (raw_text.empty()) {
        if (add_special && add_eos_ && eos_id_ >= 0) {
            output.push_back(eos_id_);
        }
        return output;
    }

    // Partition raw_text by special tokens (matching llama.cpp tokenizer_st_partition)
    std::list<Fragment> fragments;
    fragments.push_back(Fragment{false, -1, 0, raw_text.size()});

    for (int32_t sp_id : special_tokens_) {
        const auto& tok = tokens_[sp_id];
        if (!parse_special && (tok.type == TokenType::CONTROL || tok.type == TokenType::UNKNOWN)) {
            continue;
        }
        const std::string& sp_text = tok.text;
        for (auto it = fragments.begin(); it != fragments.end(); ) {
            if (it->is_token) {
                ++it;
                continue;
            }
            size_t base_off = it->offset;
            size_t base_len = it->length;
            std::string_view sv(raw_text.data() + base_off, base_len);
            size_t rel = sv.find(sp_text);
            if (rel == std::string_view::npos) {
                ++it;
                continue;
            }

            // Replace *it with [left?, token, right?]
            auto next_it = fragments.erase(it);
            if (rel > 0) {
                fragments.insert(next_it, Fragment{false, -1, base_off, rel});
            }
            fragments.insert(next_it, Fragment{true, sp_id, 0, 0});
            size_t right_off = base_off + rel + sp_text.size();
            size_t right_len = base_len - rel - sp_text.size();
            if (right_len > 0) {
                it = fragments.insert(next_it, Fragment{false, -1, right_off, right_len});
            } else {
                it = next_it;
            }
        }
    }

    bool prepend_space = add_space_prefix_;
    for (const auto& frag : fragments) {
        if (frag.is_token) {
            output.push_back(frag.token_id);
            prepend_space = add_space_prefix_;
            continue;
        }

        std::string text = raw_text.substr(frag.offset, frag.length);
        if (escape_whitespaces_) {
            replace_all(text, " ", kEscapedSpace);
        }
        if (prepend_space) {
            text.insert(0, kEscapedSpace);
        }
        prepend_space = false;

        if (text.empty()) continue;

        // Split into UTF-8 codepoints
        std::vector<Symbol> symbols;
        symbols.reserve(text.size());
        size_t offs = 0;
        int idx = 0;
        while (offs < text.size()) {
            size_t len = utf8_char_len(static_cast<unsigned char>(text[offs]));
            if (offs + len > text.size()) len = text.size() - offs;
            Symbol sym;
            sym.text = text.data() + offs;
            sym.n = len;
            sym.prev = idx - 1;
            offs += len;
            sym.next = (offs == text.size()) ? -1 : (idx + 1);
            symbols.push_back(sym);
            ++idx;
        }

        std::priority_queue<Bigram> pq;
        std::unordered_map<std::string, std::pair<int, int>> rev_merge;

        auto try_add_bigram = [&](int left, int right) {
            if (left < 0 || right < 0) return;
            std::string merged(symbols[left].text, symbols[left].n + symbols[right].n);
            auto it = text_to_id_.find(merged);
            if (it == text_to_id_.end()) return;
            int32_t tid = it->second;
            Bigram bg;
            bg.left = left;
            bg.right = right;
            bg.score = tokens_[tid].score;
            bg.size = merged.size();
            pq.push(bg);
            rev_merge[std::move(merged)] = {left, right};
        };

        for (int i = 1; i < static_cast<int>(symbols.size()); ++i) {
            try_add_bigram(i - 1, i);
        }

        while (!pq.empty()) {
            Bigram bg = pq.top();
            pq.pop();
            auto& ls = symbols[bg.left];
            auto& rs = symbols[bg.right];
            if (ls.n == 0 || rs.n == 0 || ls.n + rs.n != bg.size) {
                continue;
            }
            ls.n += rs.n;
            rs.n = 0;
            ls.next = rs.next;
            if (rs.next >= 0) {
                symbols[rs.next].prev = bg.left;
            }
            try_add_bigram(ls.prev, bg.left);
            try_add_bigram(bg.left, ls.next);
        }

        for (int i = 0; i != -1; i = symbols[i].next) {
            std::vector<const Symbol*> todo = {&symbols[i]};
            while (!todo.empty()) {
                const Symbol* cur = todo.back();
                todo.pop_back();
                std::string piece(cur->text, cur->n);
                auto it = text_to_id_.find(piece);
                if (it != text_to_id_.end()) {
                    output.push_back(it->second);
                    continue;
                }
                auto mit = rev_merge.find(piece);
                if (mit == rev_merge.end()) {
                    for (size_t b = 0; b < cur->n; ++b) {
                        uint8_t byte_val = static_cast<uint8_t>(cur->text[b]);
                        int32_t btok = byte_tokens_[byte_val];
                        output.push_back(btok >= 0 ? btok : unk_id_);
                    }
                    continue;
                }
                todo.push_back(&symbols[mit->second.second]);
                todo.push_back(&symbols[mit->second.first]);
            }
        }
    }

    if (add_special && add_eos_ && eos_id_ >= 0) {
        output.push_back(eos_id_);
    }
    return output;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return "";
    const auto& tok = tokens_[id];
    if (skip_special && (tok.type == TokenType::CONTROL || tok.type == TokenType::UNUSED)) {
        return "";
    }
    if (tok.type == TokenType::BYTE) {
        uint8_t b = 0;
        if (parse_byte_token(tok.text, b)) {
            return std::string(1, static_cast<char>(b));
        }
    }
    std::string out = tok.text;
    if (escape_whitespaces_) {
        replace_all(out, kEscapedSpace, " ");
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                           bool add_generation_prompt) const {
    std::string first_user_prefix;
    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        first_user_prefix = messages[0].content + "\n\n";
        start_idx = 1;
    }

    std::string prompt;
    bool is_first = true;
    for (size_t i = start_idx; i < messages.size(); ++i) {
        std::string role = (messages[i].role == "assistant") ? "model" : messages[i].role;
        prompt += "<start_of_turn>";
        prompt += role;
        prompt += "\n";
        if (is_first && !first_user_prefix.empty()) {
            prompt += first_user_prefix;
        }
        prompt += trim_ws(messages[i].content);
        prompt += "<end_of_turn>\n";
        is_first = false;
    }
    if (add_generation_prompt) {
        prompt += "<start_of_turn>model\n";
    }
    return prompt;
}

} // namespace gemma
