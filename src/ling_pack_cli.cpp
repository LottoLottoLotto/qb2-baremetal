// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Resumable, disk-safe streaming downloader + near-lossless packer for inclusionAI/Ling-3.3-flash
// and inclusionAI/Ling-3.3-flash-dspark on QuietBox 2 (enforces >= 120 GiB free disk margin!).
#include "ling_pack.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

double free_disk_gib(const std::string &path) {
    struct statvfs vfs{};
    if (::statvfs(path.c_str(), &vfs) != 0) return 0.0;
    return double(vfs.f_bavail) * double(vfs.f_frsize) / double(1024.0 * 1024.0 * 1024.0);
}

std::string prepare_hf_curl_cfg(const std::string &out_dir) {
    const char *home = std::getenv("HOME");
    std::string tok_path = (home && home[0]) ? (std::string(home) + "/.cache/huggingface/token")
                                             : "/home/ttuser/.cache/huggingface/token";
    std::ifstream in(tok_path);
    if (!in) return "";
    std::string tok((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
    size_t lead = 0u;
    while (lead < tok.size() && std::isspace(static_cast<unsigned char>(tok[lead]))) ++lead;
    tok.erase(0u, lead);
    if (tok.empty()) return "";

    const std::string cfg_path = out_dir + "/.curl_hf.cfg";
    const int fd = ::open(cfg_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return "";
    const std::string line = "header = \"Authorization: Bearer " + tok + "\"\n";
    size_t done = 0u;
    while (done < line.size()) {
        const ssize_t w = ::write(fd, line.data() + done, line.size() - done);
        if (w <= 0) {
            ::close(fd);
            ::unlink(cfg_path.c_str());
            return "";
        }
        done += size_t(w);
    }
    ::close(fd);
    return cfg_path;
}

bool download_file(const std::string &url, const std::string &dst, const std::string &out_dir, double min_free_gib,
                   const std::string &curl_cfg) {
    const std::string tmp = dst + ".part";
    std::string cmd =
        "curl -fSL --retry 10 --retry-delay 3 --retry-all-errors --connect-timeout 20 --speed-limit 16384 "
        "--speed-time 45 -C - ";
    if (!curl_cfg.empty()) cmd += "-K \"" + curl_cfg + "\" ";
    cmd += "\"" + url + "\" -o \"" + tmp + "\"";

    for (int attempt = 1; attempt <= 30; ++attempt) {
        if (free_disk_gib(out_dir) < min_free_gib) {
            std::fprintf(stderr, "[ERROR] Free disk dropped below %.1f GiB safety floor during download!\n",
                         min_free_gib);
            return false;
        }
        if (std::system(cmd.c_str()) == 0) {
            return ::rename(tmp.c_str(), dst.c_str()) == 0;
        }
        if (attempt < 30) {
            std::fprintf(stderr, "[ling-pack] Transient download error on attempt %d/30, resuming from .part...\n",
                         attempt);
            std::fflush(stderr);
        }
    }
    return false;
}

std::set<std::string> load_completed(const std::string &path) {
    std::set<std::string> done;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) done.insert(line);
    }
    return done;
}

void record_completed(const std::string &path, const std::string &item) {
    std::ofstream out(path, std::ios::app);
    out << item << '\n';
    out.flush();
}

} // namespace

int main(int argc, char **argv) {
    std::string out_dir = "/home/ttuser/work/models/Ling-3.3-flash-packed";
    uint32_t max_shards = 53u;
    uint32_t start_shard = 1u;
    uint32_t num_threads = std::max(1u, std::thread::hardware_concurrency());
    uint32_t num_phases = 4u;
    double min_free_gib = 120.0;
    bool skip_dspark = false;
    bool dspark_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--max-shards") == 0 && i + 1 < argc) {
            max_shards = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--start-shard") == 0 && i + 1 < argc) {
            start_shard = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            num_threads = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--phases") == 0 && i + 1 < argc) {
            num_phases = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--min-free-gib") == 0 && i + 1 < argc) {
            min_free_gib = std::strtod(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--skip-dspark") == 0) {
            skip_dspark = true;
        } else if (std::strcmp(argv[i], "--dspark-only") == 0) {
            dspark_only = true;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    (void)::mkdir(out_dir.c_str(), 0755);
    const std::string curl_cfg = prepare_hf_curl_cfg(out_dir);
    struct CurlCfgGuard {
        std::string path;
        ~CurlCfgGuard() {
            if (!path.empty()) ::unlink(path.c_str());
        }
    } cfg_guard{curl_cfg};
    const std::string done_path = out_dir + "/completed_shards.txt";
    std::set<std::string> done = load_completed(done_path);

    const std::string base_url = "https://huggingface.co/inclusionAI/Ling-3.3-flash/resolve/main/";
    const std::string dspark_url = "https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve/main/";

    // 1. Metadata files
    const std::vector<std::string> meta_files = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
        "model.safetensors.index.json",
    };
    for (const auto &mf : meta_files) {
        const std::string dst = out_dir + "/" + mf;
        struct stat st{};
        if (::stat(dst.c_str(), &st) == 0 && st.st_size > 0) continue;
        std::printf("[ling-pack] Downloading metadata: %s\n", mf.c_str());
        std::fflush(stdout);
        if (!download_file(base_url + mf, dst, out_dir, min_free_gib, curl_cfg)) {
            std::fprintf(stderr, "[ERROR] Failed downloading %s\n", mf.c_str());
            return 1;
        }
    }

    // 2. Official DSpark drafter (11.97 GiB raw -> ~3.3 GiB packed, unlinked immediately after packing!)
    if (!skip_dspark && done.find("dspark") == done.end()) {
        const double avail = free_disk_gib(out_dir);
        std::printf("[ling-pack] Free disk before DSpark: %.1f GiB (min %.1f GiB)\n", avail, min_free_gib);
        if (avail < min_free_gib) {
            std::fprintf(stderr, "[ERROR] Free disk %.1f GiB < %.1f GiB safety floor!\n", avail, min_free_gib);
            return 1;
        }
        (void)download_file(dspark_url + "config.json", out_dir + "/dspark_config.json", out_dir, min_free_gib,
                            curl_cfg);
        const std::string tmp_draft = out_dir + "/_tmp_dspark.safetensors";
        std::printf("[ling-pack] Downloading inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors...\n");
        std::fflush(stdout);
        if (!download_file(dspark_url + "draft_model.safetensors", tmp_draft, out_dir, min_free_gib, curl_cfg)) {
            std::fprintf(stderr, "[ERROR] Failed downloading draft_model.safetensors\n");
            return 1;
        }
        ling::ShardPackStats st{};
        std::string err;
        if (!ling::pack_ling_dspark_file(tmp_draft, out_dir, num_threads, &st, &err, num_phases)) {
            std::fprintf(stderr, "[ERROR] pack_ling_dspark_file failed: %s\n", err.c_str());
            return 1;
        }
        ::unlink(tmp_draft.c_str());
        record_completed(done_path, "dspark");
        std::printf("[PASS] Packed DSpark: %u experts, %u non-exp tensors, %.2f GiB in %.1f s (free=%.1f GiB)\n",
                    st.experts_packed, st.backbone_tensors, double(st.bytes_written) / (1024.0 * 1024.0 * 1024.0),
                    st.elapsed_sec, free_disk_gib(out_dir));
        std::fflush(stdout);
    }

    if (dspark_only) return 0;

    // 3. Stream main shards 1..53 one at a time -> pack -> fsync -> unlink raw shard immediately!
    uint32_t processed_now = 0u;
    for (uint32_t s = start_shard; s <= 53u && processed_now < max_shards; ++s) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "model-%05u-of-00053.safetensors", s);
        const std::string sname(fname);
        if (done.find(sname) != done.end()) {
            std::printf("[ling-pack] Skipping completed shard %s\n", fname);
            continue;
        }
        const double avail = free_disk_gib(out_dir);
        if (avail < min_free_gib) {
            std::fprintf(stderr, "[ERROR] Free disk %.1f GiB < %.1f GiB safety floor before %s!\n",
                         avail, min_free_gib, fname);
            return 1;
        }
        const std::string tmp_shard = out_dir + "/_tmp_shard.safetensors";
        std::printf("[ling-pack] [%u/53] Downloading %s (free=%.1f GiB)...\n", s, fname, avail);
        std::fflush(stdout);
        if (!download_file(base_url + sname, tmp_shard, out_dir, min_free_gib, curl_cfg)) {
            std::fprintf(stderr, "[ERROR] Failed downloading %s\n", fname);
            return 1;
        }
        ling::ShardPackStats st{};
        std::string err;
        if (!ling::pack_ling_shard_file(tmp_shard, out_dir, num_threads, &st, &err, num_phases)) {
            std::fprintf(stderr, "[ERROR] pack_ling_shard_file(%s) failed: %s\n", fname, err.c_str());
            return 1;
        }
        ::unlink(tmp_shard.c_str());
        record_completed(done_path, sname);
        ++processed_now;
        std::printf("[PASS] [%u/53] Packed %s: experts=%u backbone=%u vit=%u embed=%d (%.2f GiB in %.1f s | free=%.1f GiB)\n",
                    s, fname, st.experts_packed, st.backbone_tensors, st.vit_tensors, st.wrote_embed ? 1 : 0,
                    double(st.bytes_written) / (1024.0 * 1024.0 * 1024.0), st.elapsed_sec, free_disk_gib(out_dir));
        std::fflush(stdout);
    }
    return 0;
}
