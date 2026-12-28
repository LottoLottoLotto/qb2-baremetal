// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unit & HuggingFace cross-check test for LingTokenizer + Official Bailing-V3 Chat Template.
#include "ling_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_fails = 0;
void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}
} // namespace

int main(int argc, char **argv) {
    const std::string tok_path =
        (argc > 1) ? argv[1] : "/home/ttuser/work/models/Ling-3.3-flash-packed/tokenizer.json";
    ling::LingTokenizer tok;
    std::string err;
    if (!tok.load(tok_path, &err)) {
        std::fprintf(stderr, "[FAIL] load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[test-ling-tokenizer] Loaded %s (vocab=%u, bos=%d, eos=%d)\n",
                tok_path.c_str(), tok.vocab_size(), tok.bos_id(), tok.eos_id());
    check(tok.vocab_size() >= 156896u, "Vocab size >= 156896");
    check(tok.is_eos(156892) && tok.is_eos(156895), "EOS IDs 156892 & 156895 recognized");

    const std::vector<std::string> samples = {
        "Hello, world!",
        "It's 2026, I'll check 3.14159 and We've got 480 Tensix cores!",
        "int main() {\n    for (int i = 0; i < 64; ++i) sum += a[i];\n    return sum;\n}\n",
        "   multiple   spaces\n\n  and\r\nnewlines!   ",
        "Kimi Delta Attention (KDA) + CSA Sparse MLA: 中文测试 + Café + 🚀",
        ling::format_bailing_v3_chat({{"user", "Explain KDA in 2 sentences.", ""}}, true, true),
        ling::format_bailing_v3_chat(
            {{"system", "You are a helpful compiler engineer.", ""},
             {"user", "What is 2+2?", ""},
             {"assistant", "4.", "Simple addition."},
             {"user", "And 3+3?", ""}},
            false, true),
    };

    for (size_t i = 0u; i < samples.size(); ++i) {
        const auto ids = tok.encode(samples[i]);
        const std::string rt = tok.decode(ids.data(), ids.size(), false);
        const bool ok = (rt == samples[i]) && !ids.empty();
        std::printf("  [Sample %zu] len=%zu bytes -> %zu tokens | roundtrip=%d\n",
                    i, samples[i].size(), ids.size(), ok ? 1 : 0);
        if (!ok) {
            std::fprintf(stderr, "    orig: [%s]\n    rt:   [%s]\n", samples[i].c_str(), rt.c_str());
        }
        check(ok, "Exact round-trip decode(encode(s)) == s");
    }

    // Print token IDs for optional Python HF tokenizers parity check when --dump is passed
    if (argc > 2 && std::string(argv[2]) == "--dump") {
        for (size_t i = 0u; i < samples.size(); ++i) {
            const auto ids = tok.encode(samples[i]);
            std::printf("DUMP %zu:", i);
            for (int32_t id : ids) std::printf(" %d", id);
            std::printf("\n");
        }
    }

    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL LING TOKENIZER & BAILING-V3 CHAT TEMPLATE TESTS PASSED!\n");
    return 0;
}
