// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_tokenizer.h"
#include "unicode.h"

#include "../third_party/yyjson/yyjson.h"

#include <algorithm>
#include <clocale>
#include <cstring>
#include <cwctype>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace ling {

namespace {

inline bool is_ascii_upper(uint32_t c) noexcept { return c >= 'A' && c <= 'Z'; }
inline uint32_t to_ascii_lower(uint32_t c) noexcept { return is_ascii_upper(c) ? (c + ('a' - 'A')) : c; }

inline bool is_uni_space(uint32_t c) noexcept {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
    if (c < 0x80u) return false;
    if (c == 0x00A0u || c == 0x1680u || (c >= 0x2000u && c <= 0x200Au) || c == 0x2028u || c == 0x2029u ||
        c == 0x202Fu || c == 0x205Fu || c == 0x3000u) {
        return true;
    }
    return c <= uint32_t(std::numeric_limits<wchar_t>::max()) && std::iswspace(wint_t(c)) != 0;
}

inline bool is_uni_number(uint32_t c) noexcept {
    if (c >= '0' && c <= '9') return true;
    if (c < 0x80u) return false;
    // Common Unicode Nd/Nl/No decimal digits + libc fallback
    if ((c >= 0x0660u && c <= 0x0669u) || (c >= 0x06F0u && c <= 0x06F9u) || (c >= 0xFF10u && c <= 0xFF19u)) {
        return true;
    }
    return c <= uint32_t(std::numeric_limits<wchar_t>::max()) && std::iswdigit(wint_t(c)) != 0;
}

inline bool is_uni_letter(uint32_t c) noexcept {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    if (c < 0x80u) return false;
    // Explicit CJK / Kana / Hangul / Cyrillic / Greek / Latin-Ext ranges (independent of locale quirks)
    if ((c >= 0x4E00u && c <= 0x9FFFu) || (c >= 0x3400u && c <= 0x4DBFu) || (c >= 0x3040u && c <= 0x30FFu) ||
        (c >= 0xAC00u && c <= 0xD7AFu) || (c >= 0x0400u && c <= 0x04FFu) || (c >= 0x0370u && c <= 0x03FFu)) {
        return true;
    }
    return c <= uint32_t(std::numeric_limits<wchar_t>::max()) && std::iswalpha(wint_t(c)) != 0;
}

struct CpSpan {
    uint32_t cp;
    size_t beg;
    size_t end;
};

std::vector<CpSpan> decode_utf8_spans(std::string_view text) {
    std::vector<CpSpan> out;
    out.reserve(text.size());
    for (size_t off = 0u; off < text.size();) {
        const size_t beg = off;
        const uint32_t cp = next_utf8(text, off);
        out.push_back({cp, beg, off});
    }
    return out;
}

// Exact Bailing-V3 / Qwen2 pre-tokenizer regex:
//   '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
std::vector<std::string_view> split_bailing_v3(std::string_view text) {
    const auto chars = decode_utf8_spans(text);
    const size_t n = chars.size();
    std::vector<std::string_view> pieces;
    auto emit = [&](size_t first, size_t last) {
        pieces.emplace_back(text.data() + chars[first].beg, chars[last - 1u].end - chars[first].beg);
    };

    size_t i = 0u;
    while (i < n) {
        const uint32_t c = chars[i].cp;

        // 1. Contractions: '(?i:[sdmt]|ll|ve|re)
        if (c == '\'' && i + 1u < n) {
            const uint32_t c1 = to_ascii_lower(chars[i + 1u].cp);
            if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') {
                emit(i, i + 2u);
                i += 2u;
                continue;
            }
            if (i + 2u < n) {
                const uint32_t c2 = to_ascii_lower(chars[i + 2u].cp);
                if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) {
                    emit(i, i + 3u);
                    i += 3u;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?+\p{L}+
        if (is_uni_letter(c)) {
            size_t j = i + 1u;
            while (j < n && is_uni_letter(chars[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        if (c != '\r' && c != '\n' && !is_uni_number(c) && i + 1u < n && is_uni_letter(chars[i + 1u].cp)) {
            size_t j = i + 2u;
            while (j < n && is_uni_letter(chars[j].cp)) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 3. \p{N} (single digit at a time)
        if (is_uni_number(c)) {
            emit(i, i + 1u);
            ++i;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]++[\r\n]*
        {
            size_t j = i;
            if (chars[j].cp == ' ' && j + 1u < n && !is_uni_space(chars[j + 1u].cp) &&
                !is_uni_letter(chars[j + 1u].cp) && !is_uni_number(chars[j + 1u].cp)) {
                ++j;
            }
            if (!is_uni_space(chars[j].cp) && !is_uni_letter(chars[j].cp) && !is_uni_number(chars[j].cp)) {
                ++j;
                while (j < n && !is_uni_space(chars[j].cp) && !is_uni_letter(chars[j].cp) && !is_uni_number(chars[j].cp)) {
                    ++j;
                }
                while (j < n && (chars[j].cp == '\r' || chars[j].cp == '\n')) ++j;
                emit(i, j);
                i = j;
                continue;
            }
        }

        // 5, 6, 7. \s*[\r\n] | \s+(?!\S) | \s+
        if (is_uni_space(c)) {
            size_t ws_end = i + 1u;
            size_t last_nl = (c == '\r' || c == '\n') ? (i + 1u) : 0u;
            while (ws_end < n && is_uni_space(chars[ws_end].cp)) {
                if (chars[ws_end].cp == '\r' || chars[ws_end].cp == '\n') last_nl = ws_end + 1u;
                ++ws_end;
            }
            if (last_nl > 0u) {
                emit(i, last_nl);
                i = last_nl;
            } else if (ws_end < n && ws_end - i > 1u) {
                emit(i, ws_end - 1u);
                i = ws_end - 1u;
            } else {
                emit(i, ws_end);
                i = ws_end;
            }
            continue;
        }

        // Fallback single codepoint
        emit(i, i + 1u);
        ++i;
    }
    return pieces;
}

uint32_t byte_to_gpt2_cp(uint8_t byte) noexcept {
    if ((byte >= '!' && byte <= '~') || (byte >= 0xA1u && byte <= 0xACu) || byte >= 0xAEu) {
        return byte;
    }
    uint32_t extra = 0u;
    for (uint32_t b = 0u; b < byte; ++b) {
        if (!((b >= '!' && b <= '~') || (b >= 0xA1u && b <= 0xACu) || b >= 0xAEu)) ++extra;
    }
    return 256u + extra;
}

std::string byte_level_encode(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() * 2u);
    for (const unsigned char b : raw) append_utf8(out, byte_to_gpt2_cp(b));
    return out;
}

std::vector<std::string> split_utf8_symbols(std::string_view s) {
    std::vector<std::string> syms;
    syms.reserve(s.size());
    for (size_t off = 0u; off < s.size();) {
        const size_t beg = off;
        (void)next_utf8(s, off);
        syms.emplace_back(s.substr(beg, off - beg));
    }
    return syms;
}

std::string trim_newlines(std::string_view s) {
    size_t a = 0u, b = s.size();
    while (a < b && s[a] == '\n') ++a;
    while (b > a && s[b - 1u] == '\n') --b;
    return std::string(s.substr(a, b - a));
}

std::string lstrip_newlines(std::string_view s) {
    size_t a = 0u;
    while (a < s.size() && s[a] == '\n') ++a;
    return std::string(s.substr(a));
}

} // namespace

bool LingTokenizer::load(const std::string &tokenizer_json_path, std::string *err) {
    loaded_ = false;
    id_to_token_.clear();
    id_is_special_.clear();
    id_is_added_.clear();
    token_to_id_.clear();
    merge_ranks_.clear();
    added_tokens_.clear();

    if (!std::setlocale(LC_CTYPE, "C.UTF-8")) {
        std::setlocale(LC_CTYPE, "");
    }

    std::ifstream in(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!in) {
        if (err) *err = "Cannot open tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    const std::streamsize sz = in.tellg();
    if (sz <= 0) {
        if (err) *err = "Empty tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    std::string buf(size_t(sz), '\0');
    in.seekg(0, std::ios::beg);
    if (!in.read(buf.data(), sz)) {
        if (err) *err = "Failed reading tokenizer.json";
        return false;
    }

    yyjson_doc *doc = yyjson_read(buf.data(), buf.size(), 0);
    if (!doc) {
        if (err) *err = "Failed parsing tokenizer.json via yyjson";
        return false;
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_val *model = yyjson_obj_get(root, "model");
    yyjson_val *vocab = model ? yyjson_obj_get(model, "vocab") : nullptr;
    yyjson_val *merges = model ? yyjson_obj_get(model, "merges") : nullptr;
    if (!vocab || !yyjson_is_obj(vocab) || !merges || !yyjson_is_arr(merges)) {
        yyjson_doc_free(doc);
        if (err) *err = "tokenizer.json missing model.vocab or model.merges";
        return false;
    }

    size_t max_id = 0u;
    yyjson_obj_iter viter = yyjson_obj_iter_with(vocab);
    while (yyjson_val *k = yyjson_obj_iter_next(&viter)) {
        yyjson_val *v = yyjson_obj_iter_get_val(k);
        if (yyjson_is_int(v)) {
            const int64_t id = yyjson_get_sint(v);
            if (id >= 0 && size_t(id) > max_id) max_id = size_t(id);
        }
    }
    yyjson_val *added = yyjson_obj_get(root, "added_tokens");
    if (added && yyjson_is_arr(added)) {
        yyjson_arr_iter aiter = yyjson_arr_iter_with(added);
        while (yyjson_val *item = yyjson_arr_iter_next(&aiter)) {
            yyjson_val *vid = yyjson_obj_get(item, "id");
            if (vid && yyjson_is_int(vid)) {
                const int64_t id = yyjson_get_sint(vid);
                if (id >= 0 && size_t(id) > max_id) max_id = size_t(id);
            }
        }
    }

    const size_t vsz = max_id + 1u;
    id_to_token_.resize(vsz);
    id_is_special_.assign(vsz, 0u);
    id_is_added_.assign(vsz, 0u);
    token_to_id_.reserve(vsz * 2u);

    viter = yyjson_obj_iter_with(vocab);
    while (yyjson_val *k = yyjson_obj_iter_next(&viter)) {
        yyjson_val *v = yyjson_obj_iter_get_val(k);
        if (!yyjson_is_str(k) || !yyjson_is_int(v)) continue;
        const int32_t id = int32_t(yyjson_get_sint(v));
        if (id < 0 || size_t(id) >= vsz) continue;
        std::string tok(yyjson_get_str(k), yyjson_get_len(k));
        id_to_token_[size_t(id)] = tok;
        token_to_id_.emplace(std::move(tok), id);
    }

    if (added && yyjson_is_arr(added)) {
        yyjson_arr_iter aiter = yyjson_arr_iter_with(added);
        while (yyjson_val *item = yyjson_arr_iter_next(&aiter)) {
            yyjson_val *vid = yyjson_obj_get(item, "id");
            yyjson_val *vcon = yyjson_obj_get(item, "content");
            yyjson_val *vsp = yyjson_obj_get(item, "special");
            if (!vid || !vcon || !yyjson_is_int(vid) || !yyjson_is_str(vcon)) continue;
            const int32_t id = int32_t(yyjson_get_sint(vid));
            if (id < 0 || size_t(id) >= vsz) continue;
            std::string con(yyjson_get_str(vcon), yyjson_get_len(vcon));
            const bool sp = vsp && yyjson_is_bool(vsp) && yyjson_get_bool(vsp);
            id_to_token_[size_t(id)] = con;
            id_is_added_[size_t(id)] = 1u;
            if (sp) id_is_special_[size_t(id)] = 1u;
            token_to_id_[con] = id;
            added_tokens_.push_back({std::move(con), id, sp});
        }
    }
    std::sort(added_tokens_.begin(), added_tokens_.end(), [](const AddedTok &a, const AddedTok &b) {
        if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
        return a.id < b.id;
    });

    merge_ranks_.reserve(yyjson_arr_size(merges) * 2u);
    int32_t rank = 0;
    yyjson_arr_iter miter = yyjson_arr_iter_with(merges);
    while (yyjson_val *m = yyjson_arr_iter_next(&miter)) {
        if (yyjson_is_str(m)) {
            merge_ranks_.emplace(std::string(yyjson_get_str(m), yyjson_get_len(m)), rank++);
        } else if (yyjson_is_arr(m) && yyjson_arr_size(m) == 2u) {
            yyjson_val *a = yyjson_arr_get(m, 0u);
            yyjson_val *b = yyjson_arr_get(m, 1u);
            if (yyjson_is_str(a) && yyjson_is_str(b)) {
                std::string pair;
                pair.reserve(yyjson_get_len(a) + 1u + yyjson_get_len(b));
                pair.append(yyjson_get_str(a), yyjson_get_len(a));
                pair.push_back(' ');
                pair.append(yyjson_get_str(b), yyjson_get_len(b));
                merge_ranks_.emplace(std::move(pair), rank++);
            }
        }
    }
    yyjson_doc_free(doc);

    byte_decoder_.fill(-1);
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t cp = byte_to_gpt2_cp(uint8_t(b));
        if (cp < byte_decoder_.size()) byte_decoder_[cp] = int16_t(b);
    }

    eos_ids_.clear();
    if (auto it = token_to_id_.find("<|startoftext|>"); it != token_to_id_.end()) bos_id_ = it->second;
    if (auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) eos_ids_.insert(it->second);
    if (auto it = token_to_id_.find("<|role_end|>"); it != token_to_id_.end()) {
        eos_id_ = it->second;
        eos_ids_.insert(it->second);
    }
    loaded_ = true;
    return true;
}

bool LingTokenizer::is_eos(int32_t id) const noexcept { return eos_ids_.count(id) > 0u; }

bool LingTokenizer::is_special(int32_t id) const noexcept {
    return id >= 0 && size_t(id) < id_is_special_.size() && id_is_special_[size_t(id)] != 0u;
}

std::vector<int32_t> LingTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    size_t off = 0u;
    while (off < text.size()) {
        size_t best_pos = text.size();
        const AddedTok *best_tok = nullptr;
        for (const auto &at : added_tokens_) {
            if (at.content.empty()) continue;
            const size_t f = text.find(at.content, off);
            if (f != std::string_view::npos) {
                if (f < best_pos || (f == best_pos && best_tok && at.content.size() > best_tok->content.size())) {
                    best_pos = f;
                    best_tok = &at;
                    if (best_pos == off) break; // Sorted longest-first -> immediate match at `off` is optimal!
                }
            }
        }
        if (best_pos > off) {
            encode_ordinary(text.substr(off, best_pos - off), out);
        }
        if (!best_tok) break;
        out.push_back(best_tok->id);
        off = best_pos + best_tok->content.size();
    }
    return out;
}

void LingTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t> &out) const {
    std::string norm;
    try {
        norm = nfc(text);
    } catch (...) {
        norm.assign(text.data(), text.size());
    }
    for (const std::string_view piece : split_bailing_v3(norm)) {
        encode_piece(piece, out);
    }
}

void LingTokenizer::encode_piece(std::string_view piece, std::vector<int32_t> &out) const {
    const std::string encoded = byte_level_encode(piece);
    if (auto it = token_to_id_.find(encoded); it != token_to_id_.end()) {
        out.push_back(it->second);
        return;
    }
    auto syms = split_utf8_symbols(encoded);
    while (syms.size() > 1u) {
        size_t best_i = syms.size();
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        std::string pair;
        for (size_t i = 0u; i + 1u < syms.size(); ++i) {
            pair.clear();
            pair.append(syms[i]);
            pair.push_back(' ');
            pair.append(syms[i + 1u]);
            const auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i == syms.size()) break;
        syms[best_i] += syms[best_i + 1u];
        syms.erase(syms.begin() + ptrdiff_t(best_i + 1u));
    }
    for (const auto &s : syms) {
        if (auto it = token_to_id_.find(s); it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::string LingTokenizer::decode_piece(int32_t id, bool skip_special) const {
    if (!loaded_ || id < 0 || size_t(id) >= id_to_token_.size()) return {};
    if (id_is_added_[size_t(id)]) {
        if (skip_special && id_is_special_[size_t(id)]) return {};
        return id_to_token_[size_t(id)];
    }
    const std::string &tok = id_to_token_[size_t(id)];
    std::string out;
    out.reserve(tok.size());
    for (size_t off = 0u; off < tok.size();) {
        const uint32_t cp = next_utf8(tok, off);
        if (cp < byte_decoder_.size() && byte_decoder_[cp] >= 0) {
            out.push_back(char(byte_decoder_[cp]));
        }
    }
    return out;
}

std::string LingTokenizer::decode(const int32_t *ids, size_t n, bool skip_special) const {
    std::string out;
    if (!loaded_ || !ids || n == 0u) return out;
    out.reserve(n * 4u);
    for (size_t i = 0u; i < n; ++i) {
        out += decode_piece(ids[i], skip_special);
    }
    return out;
}

std::string format_bailing_v3_chat(const std::vector<LingChatMessage> &messages, bool enable_thinking,
                                   bool add_generation_prompt) {
    std::string out;
    const char *think_inst = enable_thinking ? "detailed thinking on" : "detailed thinking off";

    out += "<role>SYSTEM</role>";
    bool has_think_inst = false;
    if (!messages.empty() && messages[0].role == "system") {
        const std::string &sc = messages[0].content;
        if (sc.find("detailed thinking on") != std::string::npos ||
            sc.find("detailed thinking off") != std::string::npos) {
            has_think_inst = true;
        }
        out += sc;
        if (!has_think_inst && !sc.empty() && sc.back() != '\n') out.push_back('\n');
    }
    if (!has_think_inst) out += think_inst;
    out += "<|role_end|>";

    for (size_t i = 0u; i < messages.size(); ++i) {
        const auto &m = messages[i];
        if (m.role == "system") {
            if (i == 0u) continue;
            out += "<role>SYSTEM</role>";
            out += m.content;
            out += "<|role_end|>";
        } else if (m.role == "user") {
            out += "<role>HUMAN</role>";
            out += m.content;
            out += "<|role_end|>";
        } else if (m.role == "assistant") {
            std::string content = m.content;
            std::string rc = m.reasoning_content;
            if (rc.empty()) {
                const size_t et = content.find("</think>");
                if (et != std::string::npos) {
                    std::string pre = content.substr(0u, et);
                    const size_t st = pre.rfind("<think>");
                    if (st != std::string::npos) pre = pre.substr(st + 7u);
                    rc = trim_newlines(pre);
                    content = lstrip_newlines(content.substr(et + 8u));
                }
            }
            if (!rc.empty()) {
                out += "<role>ASSISTANT</role>\n<think>";
                out += trim_newlines(rc);
                out += "</think>";
                out += lstrip_newlines(content);
            } else {
                out += "<role>ASSISTANT</role>\n<think></think>";
                out += content;
            }
            out += "<|role_end|>";
        } else if (m.role == "tool") {
            if (i == 0u || messages[i - 1u].role != "tool") out += "<role>OBSERVATION</role>";
            out += "\n<tool_response>\n";
            out += m.content;
            out += "\n</tool_response>";
            if (i + 1u == messages.size() || messages[i + 1u].role != "tool") out += "<|role_end|>";
        } else {
            out += "<role>";
            out += m.role;
            out += "</role>";
            out += m.content;
            out += "<|role_end|>";
        }
    }

    if (add_generation_prompt) {
        out += "<role>ASSISTANT</role>";
        out += enable_thinking ? "\n<think>" : "\n<think></think>";
    }
    return out;
}

} // namespace ling
