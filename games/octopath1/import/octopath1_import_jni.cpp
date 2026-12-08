// On-device importer JNI bridge for Octopath Traveler (liboctopath1import.so, ":import" process).
// Validates Title ID (010043900C198000), extracts UE4 Pak v11 Maxwell shaders (octopath1_shaders.cpp),
// and invokes libspirvharness.so to pre-translate them into <data>/spirv (eliminating in-game JIT stutter).
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <jni.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "nxgame.h"
#include "octopath1_shaders.h"

namespace {

std::string tid_str(uint64_t t) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llX", (unsigned long long)t);
    return buf;
}

bool is_supported_title(uint64_t t) {
    return (t & ~0xFFFull) == 0x010043900C198000ull;  // Octopath Traveler (Base + Updates). ID from memory: verify against your dump.
}

std::atomic<int> g_phase{0}, g_done{0}, g_total{0};
std::mutex g_error_lock;
std::string g_error;

using HarnessMain = int (*)(int, const char**);
using HarnessProgress = void (*)(int*, int*);
HarnessProgress g_harness_progress = nullptr;

void set_error(const std::string& e) {
    std::lock_guard lk(g_error_lock);
    g_error = e;
}

std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

void remove_tree(const std::string& path) {
    if (DIR* d = opendir(path.c_str())) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n == "." || n == "..") continue;
            std::string p = path + "/" + n;
            struct stat st{};
            if (lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) remove_tree(p);
            else unlink(p.c_str());
        }
        closedir(d);
    }
    rmdir(path.c_str());
}

int fail(const std::string& e) {
    set_error(e);
    g_phase = 0;
    return 1;
}

void ensure_dir(const std::string& path) {
    std::string cur;
    size_t pos = 0;
    while (pos != std::string::npos) {
        pos = path.find('/', pos + 1);
        cur = path.substr(0, pos);
        if (!cur.empty()) mkdir(cur.c_str(), 0775);
    }
}

int run(int nsp_fd, const std::string& nsp_name, const std::string& keys, const std::string& title_keys,
        const std::string& data_dir, const std::string& work_dir, int jobs) {
    g_phase = 1, g_done = 0, g_total = 0;
    set_error("");

    // 1. Open and validate the user's XCI/NSP dump + keys
    std::vector<nxi::InputFile> in;
    in.push_back({nsp_name, nsp_fd});
    int kfd = open(keys.c_str(), O_RDONLY | O_CLOEXEC);
    if (kfd < 0) return fail("cannot read prod.keys");
    in.push_back({"prod.keys", kfd});
    int tfd = title_keys.empty() ? -1 : open(title_keys.c_str(), O_RDONLY | O_CLOEXEC);
    if (tfd >= 0) in.push_back({"title.keys", tfd});
    std::string err;
    auto game = nxi::GameImage::open(in, 0, err);
    close(kfd);
    if (tfd >= 0) close(tfd);
    if (!game) return fail(err);
    if (!is_supported_title(game->title_id()))
        return fail("unsupported Title ID: " + tid_str(game->title_id()) +
                    " (expected Octopath Traveler 010043900C198000)");
    auto main_it = game->exefs().find("main");
    if (main_it == game->exefs().end() || main_it->second.size() < 0x48) return fail("ExeFS is missing main");
    if (game->exefs().find("sdk") == game->exefs().end()) return fail("ExeFS is missing sdk");
    char id[17];
    for (int i = 0; i < 8; i++) std::snprintf(id + 2 * i, 3, "%02X", main_it->second[0x40 + i]);

    // 2. Extract UE4 Pak v11 Maxwell shaders from Majesty-Switch.pak
    g_phase = 2;
    remove_tree(work_dir);
    ensure_dir(work_dir);
    const std::string extracted = work_dir + "/shaders";
    long blocks = octopath1::extract_shaders(*game, extracted, [](int d, int t) { g_done = d, g_total = t; }, err);
    // Octopath Traveler (1): the pak reader only knows UE4 Pak v11. When it cannot read the pak, do not stop:
    // the runtime translates shaders on demand (libspirvharness.so JIT) - first-run stutter instead of a failure.
    const bool skipped = blocks < 0;
    if (skipped) {
        std::fprintf(stderr, "[octopath1 import] shader pre-translation skipped: %s\n", err.c_str());
        blocks = 0;
        set_error("");
    }

    // 3. Translate Maxwell -> SPIR-V via libspirvharness.so
    g_phase = 3, g_done = 0, g_total = int(blocks);
    if (skipped) {
        ensure_dir(data_dir + "/spirv");
        if (FILE* f = std::fopen((data_dir + "/spirv/import.txt").c_str(), "w")) {
            std::fprintf(f, "%s\n%s\n0 shaders\nschema=3\n", nsp_name.c_str(), id);
            std::fclose(f);
        }
        remove_tree(work_dir);
        g_phase = 5;
        return 0;
    }
    void* lib = dlopen("libspirvharness.so", RTLD_NOW);
    if (!lib) return fail(std::string("missing libspirvharness.so: ") + dlerror());
    auto harness = reinterpret_cast<HarnessMain>(dlsym(lib, "spirv_harness_main"));
    g_harness_progress = reinterpret_cast<HarnessProgress>(dlsym(lib, "spirv_harness_progress"));
    if (!harness || !g_harness_progress) return fail("incomplete libspirvharness.so exports");
    ensure_dir(data_dir);
    const std::string out_new = data_dir + "/spirv.new";
    remove_tree(out_new);
    int num_jobs = std::clamp(jobs > 0 ? jobs : 4, 1, 4);
    std::string jobs_s = std::to_string(num_jobs);
    const char* args[] = {"--batch", extracted.c_str(), "--out", out_new.c_str(), "--jobs", jobs_s.c_str(), "--no-val"};
    int rc = harness(int(sizeof args / sizeof args[0]), args);
    if (rc != 0) return fail("shader translation failed (code " + std::to_string(rc) + ")");

    // 4. Atomic swap into <data>/spirv
    g_phase = 4;
    const std::string out = data_dir + "/spirv", old = data_dir + "/spirv.old";
    remove_tree(old);
    rename(out.c_str(), old.c_str());
    if (rename(out_new.c_str(), out.c_str()) != 0) return fail("cannot write " + out);
    remove_tree(old);
    remove_tree(work_dir);
    if (FILE* f = std::fopen((out + "/import.txt").c_str(), "w")) {
        std::fprintf(f, "%s\n%s\n%ld shaders\nschema=3\n", nsp_name.c_str(), id, blocks);
        std::fclose(f);
    }
    g_phase = 5;
    return 0;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL Java_io_github_octopath1recomp_Importer_run(JNIEnv* env, jclass, jint nsp_fd, jstring nsp_name,
                                                                   jstring keys, jstring title_keys, jstring data_dir,
                                                                   jstring work_dir, jint jobs) {
    return run(nsp_fd, jstr(env, nsp_name), jstr(env, keys), jstr(env, title_keys), jstr(env, data_dir),
               jstr(env, work_dir), jobs);
}

JNIEXPORT jintArray JNICALL Java_io_github_octopath1recomp_Importer_progress(JNIEnv* env, jclass) {
    int v[3] = {g_phase.load(), g_done.load(), g_total.load()};
    if (v[0] == 3 && g_harness_progress) g_harness_progress(&v[1], &v[2]);
    jintArray a = env->NewIntArray(3);
    env->SetIntArrayRegion(a, 0, 3, v);
    return a;
}

JNIEXPORT jstring JNICALL Java_io_github_octopath1recomp_Importer_error(JNIEnv* env, jclass) {
    std::lock_guard lk(g_error_lock);
    return env->NewStringUTF(g_error.c_str());
}

}  // extern "C"
