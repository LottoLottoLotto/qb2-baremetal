// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Resumable, disk-safe streaming downloader + near-lossless packer for inclusionAI/Ling-3.3-flash
// and inclusionAI/Ling-3.3-flash-dspark on QuietBox 2 (enforces >= 120 GiB free disk margin!).
#include "ling_pack.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

bool download_file(const std::string &url, const std::string &dst) {
    const std::string tmp = dst + ".part";
    const std::string cmd = "curl -fSL --retry 3 --retry-delay 5 -C - \"" + url + "\" -o \"" + tmp + "\"";
    if (std::system(cmd.c_str()) != 0) return false;
    return ::rename(tmp.c_str(), dst.c_str()) == 0;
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
        if (!download_file(base_url + mf, dst)) {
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
        (void)download_file(dspark_url + "config.json", out_dir + "/dspark_config.json");
        const std::string tmp_draft = out_dir + "/_tmp_dspark.safetensors";
        std::printf("[ling-pack] Downloading inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors...\n");
        std::fflush(stdout);
        if (!download_file(dspark_url + "draft_model.safetensors", tmp_draft)) {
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
        if (!download_file(base_url + sname, tmp_shard)) {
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
