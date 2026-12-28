// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal OpenAI-compatible HTTP/1.1 + Streaming SSE server for inclusionAI/Ling-3.3-flash + DSpark
// on Blackhole QuietBox 2 (with automatic Host-RAM KDA+CSA+DSpark multi-turn prefix caching).
#include "ling_engine.h"
#include "ling_tokenizer.h"

#include "../third_party/yyjson/yyjson.h"

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

bool send_all(int fd, const void *buf, size_t n) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0u;
    while (sent < n) {
        const ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += size_t(w);
    }
    return true;
}

bool send_str(int fd, std::string_view s) { return send_all(fd, s.data(), s.size()); }

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (const unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
        }
    }
    return out;
}

void send_http_json(int fd, int status, const char *reason, const std::string &body) {
    char hdr[512];
    const int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, reason, body.size());
    if (n > 0) {
        send_all(fd, hdr, size_t(n));
        send_str(fd, body);
    }
}

bool const_time_eq_ling(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned int diff = 0u;
    for (size_t i = 0u; i < a.size(); ++i) {
        diff |= static_cast<unsigned int>(static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]));
    }
    return diff == 0u;
}

std::string url_decode_ling(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    auto hex_v = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0u; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2u < s.size()) {
            const int hi = hex_v(s[i + 1u]), lo = hex_v(s[i + 2u]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(char((hi << 4) | lo));
                i += 2u;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

struct LingHttpHeaders {
    std::string authorization;
    std::string x_api_key;
    std::string x_emx_tenant = "default";
};

bool check_ling_auth(std::string_view expected, const LingHttpHeaders &hdrs) {
    if (expected.empty()) return true;
    if (!hdrs.x_api_key.empty() && const_time_eq_ling(expected, hdrs.x_api_key)) return true;
    constexpr std::string_view kBearer = "bearer ";
    if (hdrs.authorization.size() >= kBearer.size()) {
        bool pfx = true;
        for (size_t i = 0u; i < kBearer.size(); ++i) {
            char c = hdrs.authorization[i];
            if (c >= 'A' && c <= 'Z') c = char(c + ('a' - 'A'));
            if (c != kBearer[i]) { pfx = false; break; }
        }
        if (pfx && const_time_eq_ling(expected, std::string_view(hdrs.authorization).substr(kBearer.size()))) {
            return true;
        }
    }
    return false;
}

bool read_http_request(int fd, std::string &method, std::string &path, std::string &body, LingHttpHeaders &hdrs) {
    hdrs = LingHttpHeaders{};
    std::string raw;
    raw.reserve(4096u);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_length = 0u;

    while (header_end == std::string::npos) {
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) return false;
        raw.append(buf, size_t(r));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > (8u << 20)) return false;
    }

    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    const std::string_view req_line(raw.data(), line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos) return false;
    method.assign(req_line.substr(0u, sp1));
    path.assign(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    const size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    // Parse header lines case-insensitively
    size_t pos = line_end + 2u;
    while (pos < header_end) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos || nl > header_end) nl = header_end;
        const std::string_view line(raw.data() + pos, nl - pos);
        const size_t col = line.find(':');
        if (col != std::string_view::npos) {
            std::string key(line.substr(0u, col));
            for (char &ch : key) if (ch >= 'A' && ch <= 'Z') ch = char(ch + ('a' - 'A'));
            size_t vs = col + 1u;
            while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
            const std::string_view val = line.substr(vs);
            if (key == "content-length") {
                content_length = size_t(std::strtoull(std::string(val).c_str(), nullptr, 10));
            } else if (key == "authorization") {
                hdrs.authorization.assign(val.substr(0u, std::min<size_t>(val.size(), 512u)));
            } else if (key == "x-api-key") {
                hdrs.x_api_key.assign(val.substr(0u, std::min<size_t>(val.size(), 512u)));
            } else if (key == "x-emx-tenant") {
                std::string t;
                for (unsigned char ch : val) {
                    if (ch > 0x20u && ch < 0x7Fu && t.size() < 128u) t.push_back(char(ch));
                }
                if (!t.empty()) hdrs.x_emx_tenant = std::move(t);
            }
        }
        pos = nl + 2u;
    }
    if (content_length > (16u << 20)) return false;

    const size_t body_start = header_end + 4u;
    while (raw.size() < body_start + content_length) {
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        raw.append(buf, size_t(r));
    }
    body.assign(raw.data() + body_start, std::min(content_length, raw.size() - body_start));
    return true;
}

struct PrefixSlotTracker {
    std::vector<std::vector<int32_t>> slot_tokens;
    std::vector<std::string> slot_tenants;
    std::vector<uint64_t> last_used;
    uint64_t clock = 0u;

    explicit PrefixSlotTracker(size_t n_slots)
        : slot_tokens(n_slots), slot_tenants(n_slots), last_used(n_slots, 0u) {}

    // Pick slot with longest common prefix for the SAME tenant, or LRU slot if none match.
    int select_slot(const std::string &tenant, const std::vector<int32_t> &prompt, bool *tenant_mismatch_out = nullptr) {
        if (slot_tokens.empty()) return 0;
        size_t best_match = 0u;
        int best_slot = -1;
        size_t lru_slot = 0u;
        for (size_t s = 0u; s < slot_tokens.size(); ++s) {
            if (last_used[s] < last_used[lru_slot]) lru_slot = s;
            const auto &st = slot_tokens[s];
            if (st.empty() || slot_tenants[s] != tenant || st.size() > prompt.size()) continue;
            size_t m = 0u;
            while (m < st.size() && st[m] == prompt[m]) ++m;
            if (m == st.size() && m > best_match) {
                best_match = m;
                best_slot = int(s);
            }
        }
        const int chosen = (best_slot >= 0) ? best_slot : int(lru_slot);
        if (tenant_mismatch_out) {
            *tenant_mismatch_out = (best_slot < 0) || (slot_tenants[size_t(chosen)] != tenant);
        }
        last_used[size_t(chosen)] = ++clock;
        return chosen;
    }

    void record_slot(int slot, const std::string &tenant, const std::vector<int32_t> &tokens) {
        if (slot >= 0 && size_t(slot) < slot_tokens.size()) {
            slot_tokens[size_t(slot)] = tokens;
            slot_tenants[size_t(slot)] = tenant;
            last_used[size_t(slot)] = ++clock;
        }
    }

    uint32_t evict_tenant(const std::string &tenant, std::vector<int> *evicted_slots = nullptr) {
        uint32_t n = 0u;
        for (size_t s = 0u; s < slot_tokens.size(); ++s) {
            if (!slot_tokens[s].empty() && slot_tenants[s] == tenant) {
                slot_tokens[s].clear();
                slot_tenants[s].clear();
                last_used[s] = 0u;
                if (evicted_slots) evicted_slots->push_back(int(s));
                ++n;
            }
        }
        return n;
    }

    uint32_t occupied_count() const {
        uint32_t n = 0u;
        for (const auto &st : slot_tokens) if (!st.empty()) ++n;
        return n;
    }
};

} // namespace

int main(int argc, char **argv) {
    ling_engine_config_t cfg{};
    cfg.packed_dir = "/home/ttuser/work/models/Ling-3.3-flash-packed";
    cfg.sim_path = "/home/ttuser/work/bfp4-quant/kernel/sim/libttsim.so";
    cfg.num_chips = 4u;
    cfg.max_context = 8192u;
    cfg.pinned_expert_slots = 0u;
    cfg.lru_expert_slots = 0u;
    cfg.use_sim = 0u;
    cfg.enable_dspark = 1u;
    cfg.max_kv_slots = 8;

    std::string host = "0.0.0.0";
    int port = 8088;
    std::string tokenizer_path;
    bool use_spec = true;
    float conf_thresh = 0.35f;
    bool default_thinking = true;
    std::string model_name = "inclusionAI/Ling-3.3-flash";
    std::string api_key;
    if (const char *ak = std::getenv("TTX_API_KEY"); ak && *ak) api_key = ak;
    else if (const char *lak = std::getenv("LING_API_KEY"); lak && *lak) api_key = lak;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--packed-dir" && i + 1 < argc) cfg.packed_dir = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--sim") { cfg.use_sim = 1u; cfg.num_chips = 1u; }
        else if (a == "--sim-path" && i + 1 < argc) { cfg.use_sim = 1u; cfg.num_chips = 1u; cfg.sim_path = argv[++i]; }
        else if (a == "--chips" && i + 1 < argc) cfg.num_chips = uint32_t(std::atoi(argv[++i]));
        else if (a == "--max-ctx" && i + 1 < argc) cfg.max_context = uint32_t(std::atoi(argv[++i]));
        else if (a == "--pinned" && i + 1 < argc) cfg.pinned_expert_slots = uint32_t(std::atoi(argv[++i]));
        else if (a == "--lru" && i + 1 < argc) cfg.lru_expert_slots = uint32_t(std::atoi(argv[++i]));
        else if (a == "--kv-slots" && i + 1 < argc) cfg.max_kv_slots = std::atoi(argv[++i]);
        else if (a == "--no-dspark") { cfg.enable_dspark = 0u; use_spec = false; }
        else if (a == "--no-spec") use_spec = false;
        else if (a == "--spec") use_spec = true;
        else if (a == "--conf" && i + 1 < argc) conf_thresh = float(std::atof(argv[++i]));
        else if (a == "--no-think") default_thinking = false;
        else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
    }

    if (tokenizer_path.empty()) tokenizer_path = std::string(cfg.packed_dir) + "/tokenizer.json";
    ling::LingTokenizer tok;
    std::string err;
    const bool has_tok = tok.load(tokenizer_path, &err);
    if (!has_tok) {
        std::fprintf(stderr, "[ling-serve] warning: tokenizer not loaded (%s); falling back to raw token IDs\n",
                     err.c_str());
    } else {
        std::printf("[ling-serve] Loaded tokenizer %s (vocab=%u)\n", tokenizer_path.c_str(), tok.vocab_size());
    }

    ling::LingEngine eng;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.init(cfg, &err)) {
        std::fprintf(stderr, "[ling-serve] engine init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ling-serve] Engine ready (%uL, vocab=%u, chips=%u, aiclk=%u MHz, dspark=%d, spec=%d, load=%.2fs)\n",
                eng.num_layers(), eng.vocab_size(), eng.num_chips(), eng.aiclk_mhz(), eng.has_dspark() ? 1 : 0,
                (use_spec && eng.has_dspark()) ? 1 : 0, load_s);

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[ling-serve] invalid --host %s\n", host.c_str());
        ::close(sfd);
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 16) != 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }
    std::printf("[ling-serve] Listening on http://%s:%d\n", host.c_str(), port);
    std::fflush(stdout);

    PrefixSlotTracker tracker(size_t(cfg.max_kv_slots > 0 ? cfg.max_kv_slots : 8));
    uint64_t req_counter = 0u;

    while (!g_stop) {
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string method, path, body;
        LingHttpHeaders hdrs{};
        if (!read_http_request(cfd, method, path, body, hdrs)) {
            ::close(cfd);
            continue;
        }
        if (method == "OPTIONS") {
            send_str(cfd,
                     "HTTP/1.1 204 No Content\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, X-EMX-Tenant\r\n"
                     "Connection: close\r\n\r\n");
            ::close(cfd);
            continue;
        }
        if (method == "GET" && (path == "/health" || path == "/healthz")) {
            char j[512];
            std::snprintf(j, sizeof(j),
                          "{\"status\":\"ok\",\"model\":\"%s\",\"layers\":%u,\"chips\":%u,\"aiclk_mhz\":%u,"
                          "\"dspark\":%s,\"vocab\":%u}\n",
                          json_escape(model_name).c_str(), eng.num_layers(), eng.num_chips(), eng.aiclk_mhz(),
                          eng.has_dspark() ? "true" : "false", eng.vocab_size());
            send_http_json(cfd, 200, "OK", j);
            ::close(cfd);
            continue;
        }
        if (method == "GET" && path == "/props") {
            char j[512];
            std::snprintf(j, sizeof(j),
                          "{\"total_slots\":1,\"n_ctx\":%u,\"modalities\":{\"vision\":false},"
                          "\"spec_mode\":\"%s\",\"default_generation_settings\":{\"n_ctx\":%u}}\n",
                          cfg.max_context, (use_spec && eng.has_dspark()) ? "dspark" : "none", cfg.max_context);
            send_http_json(cfd, 200, "OK", j);
            ::close(cfd);
            continue;
        }
        if (!check_ling_auth(api_key, hdrs)) {
            send_http_json(cfd, 401, "Unauthorized",
                           "{\"error\":{\"message\":\"Unauthorized\",\"type\":\"authentication_error\"}}\n");
            ::close(cfd);
            continue;
        }
        if (method == "GET" && path == "/v1/models") {
            char j[512];
            std::snprintf(j, sizeof(j),
                          "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                          "\"owned_by\":\"localmaxxing\",\"max_model_len\":%u}]}\n",
                          json_escape(model_name).c_str(), cfg.max_context);
            send_http_json(cfd, 200, "OK", j);
            ::close(cfd);
            continue;
        }
        if (method == "GET" && path == "/admin/status") {
            char j[512];
            std::snprintf(j, sizeof(j),
                          "{\"free_slots\":1,\"active_slots\":0,\"kv_slots_total\":%zu,\"prefix_snaps\":%u,"
                          "\"max_model_len\":%u,\"resident_models\":[\"%s\"]}\n",
                          tracker.slot_tokens.size(), tracker.occupied_count(), cfg.max_context,
                          json_escape(model_name).c_str());
            send_http_json(cfd, 200, "OK", j);
            ::close(cfd);
            continue;
        }
        if (method == "POST" && path.rfind("/admin/tenants/", 0u) == 0u &&
            path.size() > 21u && path.compare(path.size() - 6u, 6u, "/evict") == 0) {
            const std::string tenant = url_decode_ling(path.substr(15u, path.size() - 21u));
            std::vector<int> evicted_slots;
            const uint32_t n_ev = tracker.evict_tenant(tenant, &evicted_slots);
            for (int es : evicted_slots) {
                eng.reset();
                eng.kv_save_slot(es, nullptr, 0);
            }
            char j[512];
            std::snprintf(j, sizeof(j), "{\"tenant\":\"%s\",\"evicted_snapshots\":%u}\n",
                          json_escape(tenant).c_str(), n_ev);
            send_http_json(cfd, 200, "OK", j);
            ::close(cfd);
            continue;
        }
        if (method != "POST" || (path != "/v1/chat/completions" && path != "/v1/completions")) {
            send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}\n");
            ::close(cfd);
            continue;
        }

        yyjson_doc *doc = yyjson_read(body.data(), body.size(), 0);
        if (!doc) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid json\"}\n");
            ::close(cfd);
            continue;
        }
        yyjson_val *root = yyjson_doc_get_root(doc);
        const bool is_chat = (path == "/v1/chat/completions");
        bool stream = false;
        if (yyjson_val *vs = yyjson_obj_get(root, "stream"); vs && yyjson_is_bool(vs)) stream = yyjson_get_bool(vs);
        int max_tokens = 256;
        if (yyjson_val *vm = yyjson_obj_get(root, "max_tokens"); vm && yyjson_is_int(vm)) {
            max_tokens = std::max(1, std::min(4096, int(yyjson_get_sint(vm))));
        } else if (yyjson_val *vmc = yyjson_obj_get(root, "max_completion_tokens"); vmc && yyjson_is_int(vmc)) {
            max_tokens = std::max(1, std::min(4096, int(yyjson_get_sint(vmc))));
        }
        bool enable_thinking = default_thinking;
        if (yyjson_val *vt = yyjson_obj_get(root, "enable_thinking"); vt && yyjson_is_bool(vt)) {
            enable_thinking = yyjson_get_bool(vt);
        }

        std::string prompt_str;
        std::vector<int32_t> prompt_ids;
        if (yyjson_val *vids = yyjson_obj_get(root, "prompt_ids"); vids && yyjson_is_arr(vids)) {
            yyjson_arr_iter it = yyjson_arr_iter_with(vids);
            while (yyjson_val *x = yyjson_arr_iter_next(&it)) {
                if (yyjson_is_int(x)) prompt_ids.push_back(int32_t(yyjson_get_sint(x)));
            }
        } else if (is_chat) {
            std::vector<ling::LingChatMessage> msgs;
            yyjson_val *arr = yyjson_obj_get(root, "messages");
            if (!arr || !yyjson_is_arr(arr) || yyjson_arr_size(arr) == 0u) {
                yyjson_doc_free(doc);
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"messages array required\"}\n");
                ::close(cfd);
                continue;
            }
            yyjson_arr_iter it = yyjson_arr_iter_with(arr);
            while (yyjson_val *m = yyjson_arr_iter_next(&it)) {
                yyjson_val *vr = yyjson_obj_get(m, "role");
                yyjson_val *vc = yyjson_obj_get(m, "content");
                yyjson_val *vrc = yyjson_obj_get(m, "reasoning_content");
                ling::LingChatMessage cm{};
                if (vr && yyjson_is_str(vr)) cm.role.assign(yyjson_get_str(vr), yyjson_get_len(vr));
                if (vc && yyjson_is_str(vc)) cm.content.assign(yyjson_get_str(vc), yyjson_get_len(vc));
                if (vrc && yyjson_is_str(vrc)) cm.reasoning_content.assign(yyjson_get_str(vrc), yyjson_get_len(vrc));
                msgs.push_back(std::move(cm));
            }
            prompt_str = ling::format_bailing_v3_chat(msgs, enable_thinking, true);
        } else {
            yyjson_val *vp = yyjson_obj_get(root, "prompt");
            if (!vp || !yyjson_is_str(vp)) {
                yyjson_doc_free(doc);
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"prompt string required\"}\n");
                ::close(cfd);
                continue;
            }
            prompt_str.assign(yyjson_get_str(vp), yyjson_get_len(vp));
        }
        yyjson_doc_free(doc);

        if (prompt_ids.empty()) {
            if (has_tok) {
                prompt_ids = tok.encode(prompt_str);
            } else {
                // Fallback byte->token ID mapping when testing on synthetic mini-checkpoints without tokenizer.json
                for (const unsigned char ch : prompt_str) prompt_ids.push_back(int32_t(ch % eng.vocab_size()));
            }
        }
        for (auto &tid : prompt_ids) {
            if (tid < 0 || uint32_t(tid) >= eng.vocab_size()) tid = int32_t(uint32_t(tid) % eng.vocab_size());
        }
        if (prompt_ids.empty()) prompt_ids.push_back(1);

        const uint64_t req_id = ++req_counter;
        const long long created = static_cast<long long>(std::time(nullptr));
        bool tenant_mismatch = false;
        const int slot = tracker.select_slot(hdrs.x_emx_tenant, prompt_ids, &tenant_mismatch);
        if (tenant_mismatch) {
            // Zero slot before reuse by another tenant so zero cross-tenant prefix match is possible!
            eng.reset();
            eng.kv_save_slot(slot, nullptr, 0);
        }
        int cached_toks = 0;
        ling_step_stats_t pf_stats{};
        const int first_tok = eng.prefill_cached(slot, prompt_ids.data(), int(prompt_ids.size()), 1, &cached_toks, &pf_stats);
        if (first_tok < 0) {
            send_http_json(cfd, 500, "Internal Server Error", "{\"error\":\"prefill failed\"}\n");
            ::close(cfd);
            continue;
        }
        tracker.record_slot(slot, hdrs.x_emx_tenant, prompt_ids);

        auto decode_tok_text = [&](int32_t tid) -> std::string {
            if (has_tok) return tok.decode_piece(tid, true);
            return std::to_string(tid) + " ";
        };
        auto check_eos = [&](int32_t tid) -> bool { return has_tok && tok.is_eos(tid); };

        if (stream) {
            send_str(cfd,
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/event-stream\r\n"
                     "Cache-Control: no-cache\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n");
        }

        auto emit_sse_delta = [&](const std::string &piece, const char *finish_reason) -> bool {
            char chunk[2048];
            const std::string esc = json_escape(piece);
            int n = 0;
            if (is_chat) {
                if (finish_reason) {
                    n = std::snprintf(
                        chunk, sizeof(chunk),
                        "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                        static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str(),
                        finish_reason);
                } else {
                    n = std::snprintf(
                        chunk, sizeof(chunk),
                        "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
                        static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str(), esc.c_str());
                }
            } else {
                if (finish_reason) {
                    n = std::snprintf(
                        chunk, sizeof(chunk),
                        "data: {\"id\":\"cmpl-%llu\",\"object\":\"text_completion\",\"created\":%lld,"
                        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}\n\n",
                        static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str(),
                        finish_reason);
                } else {
                    n = std::snprintf(
                        chunk, sizeof(chunk),
                        "data: {\"id\":\"cmpl-%llu\",\"object\":\"text_completion\",\"created\":%lld,"
                        "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
                        static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str(), esc.c_str());
                }
            }
            return (n > 0) && send_all(cfd, chunk, size_t(n));
        };

        std::string full_text;
        int comp_tokens = 0;
        const char *finish_reason = "length";
        int32_t cur = int32_t(first_tok);
        uint32_t pos = uint32_t(prompt_ids.size());
        bool client_ok = true;

        if (check_eos(cur)) {
            finish_reason = "stop";
        } else {
            ++comp_tokens;
            const std::string p0 = decode_tok_text(cur);
            if (stream) client_ok = emit_sse_delta(p0, nullptr);
            else full_text += p0;

            while (client_ok && comp_tokens < max_tokens && pos + 1u < cfg.max_context) {
                if (use_spec && eng.has_dspark()) {
                    int32_t acc[6]{};
                    size_t n_acc = 0u;
                    eng.spec_step(cur, pos, conf_thresh, acc, 6u, &n_acc);
                    bool hit_eos = false;
                    for (size_t k = 0u; k < n_acc && comp_tokens < max_tokens; ++k) {
                        if (check_eos(acc[k])) {
                            finish_reason = "stop";
                            hit_eos = true;
                            break;
                        }
                        ++comp_tokens;
                        cur = acc[k];
                        const std::string pk = decode_tok_text(cur);
                        if (stream) {
                            client_ok = emit_sse_delta(pk, nullptr);
                            if (!client_ok) break;
                        } else {
                            full_text += pk;
                        }
                    }
                    pos += uint32_t(n_acc);
                    if (hit_eos) break;
                } else {
                    cur = eng.decode_step(cur, pos++);
                    if (check_eos(cur)) {
                        finish_reason = "stop";
                        break;
                    }
                    ++comp_tokens;
                    const std::string pk = decode_tok_text(cur);
                    if (stream) client_ok = emit_sse_delta(pk, nullptr);
                    else full_text += pk;
                }
            }
        }

        if (stream) {
            if (client_ok) {
                emit_sse_delta("", finish_reason);
                send_str(cfd, "data: [DONE]\n\n");
            }
        } else {
            std::string resp;
            resp.reserve(full_text.size() + 512u);
            char head[512];
            if (is_chat) {
                std::snprintf(
                    head, sizeof(head),
                    "{\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                    static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str());
                resp += head;
                resp += json_escape(full_text);
                char tail[512];
                std::snprintf(
                    tail, sizeof(tail),
                    "\"},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,"
                    "\"total_tokens\":%zu,\"cached_tokens\":%d}}\n",
                    finish_reason, prompt_ids.size(), comp_tokens, prompt_ids.size() + size_t(comp_tokens), cached_toks);
                resp += tail;
            } else {
                std::snprintf(
                    head, sizeof(head),
                    "{\"id\":\"cmpl-%llu\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"text\":\"",
                    static_cast<unsigned long long>(req_id), created, json_escape(model_name).c_str());
                resp += head;
                resp += json_escape(full_text);
                char tail[512];
                std::snprintf(
                    tail, sizeof(tail),
                    "\",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,"
                    "\"total_tokens\":%zu,\"cached_tokens\":%d}}\n",
                    finish_reason, prompt_ids.size(), comp_tokens, prompt_ids.size() + size_t(comp_tokens), cached_toks);
                resp += tail;
            }
            send_http_json(cfd, 200, "OK", resp);
        }
        ::close(cfd);
    }

    ::close(sfd);
    eng.shutdown();
    return 0;
}
