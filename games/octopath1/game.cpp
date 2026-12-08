// Octopath Traveler (1) (010043900C198000): game-specific metadata and mobile NVN runtime defaults.
// Port scaffolding derived from the Octopath Traveler II glue (games/octopath2). UNTESTED: needs a real dump.
// Engine: Unreal Engine 4 (older than TC2's 4.27.2) on NVN. The TC2-only shader-hash tweaks in runtime/src/nvn are
// gated on id == "octopath2" and therefore off here.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <nx/game.h>
#include <nx/runtime.h>

#include "platform.h"

namespace nx {

const game::Info game::kInfo = {
    "octopath1",
    "Octopath Traveler",
    0x010043900C198000ull,
    "io.github.octopath1recomp",
    "private/octopath1",
    0 /* main.npdm META +0x14: unknown for TC1; 0 = no virtual address memory */,
    nullptr /* build ID unknown: accept any */
};

static constexpr const char* kPerfBuildTag = "v0.1.0-beta";

namespace {

// Forward guest stderr assertion messages to nx.log before calling the real fputs.
void fputs_logged(CPU& c) {
    static const uint64_t real = find_symbol("fputs");
    const char* s = reinterpret_cast<const char*>(c.x[0]);
    if (s) {
        std::string line(s, strnlen(s, 1024));
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        log("[guest fputs] %s", line.c_str());
    }
    if (real) call(c, real);
    else c.x[0] = 0;
}

// Log UE4 guest thread names (first 64) then forward to sdk.nso's real nn::os::SetThreadName.
void set_thread_name_logged(CPU& c) {
    static const uint64_t real = find_symbol("_ZN2nn2os13SetThreadNameEPNS0_10ThreadTypeEPKc");
    static std::atomic<uint32_t> n{0};
    const char* name = reinterpret_cast<const char*>(c.x[1]);
    if (name && n.fetch_add(1, std::memory_order_relaxed) < 64) {
        char buf[64] = {};
        std::strncpy(buf, name, sizeof(buf) - 1);
        log("[thread-name] type=%llx name=%s", (unsigned long long)c.x[0], buf);
    }
    if (real) call(c, real);
}

}  // namespace

NX_HLE("fputs", fputs_logged);
NX_HLE("_ZN2nn2os13SetThreadNameEPNS0_10ThreadTypeEPKc", set_thread_name_logged);

void game::after_init() {
    game::renderer_start();
#if defined(_WIN32)
    if (!std::getenv("NX_GAME_LANGUAGES")) _putenv_s("NX_GAME_LANGUAGES", "en-us ja fr de it es ko zh-hans zh-hant");
#else
    setenv("NX_GAME_LANGUAGES", "en-us ja fr de it es ko zh-hans zh-hant", 0);
#endif
}

void game::renderer_start() {
    static std::atomic<bool> started{false};
    if (started.exchange(true)) return;
    log("octopath1 build: %s (port scaffolding, untested)",
        kPerfBuildTag);
#if defined(__ANDROID__)
    setenv("NX_CLEARS_V2", "1", 0);
    setenv("NX_LOAD_CLEAR", "0", 0);
    // Keep D32_SFLOAT_S8_UINT (NX_D24S8=0): UE4 uses Reverse-Z depth precision.
    setenv("NX_D24S8", "0", 0);
    // Native 32-bit B10G11R11_UFLOAT HDR (halves tile & DRAM bandwidth on SceneColor/Bloom/Post; NClamp(0,64512) guarded).
    setenv("NX_R11G11B10_NATIVE", "1", 0);
    // Mali Valhall zero-regression SPIR-V optimizations: strip debug/DontUnroll + EarlyFragmentTests (FPK) +
    // strictly allowlisted pure 2D color post-fx FP16 (never SkyLight/LocalLights/3D LUTs/EyeAdaptation).
    setenv("NX_MALI_SPIRV_OPT", "1", 0);
    setenv("NX_MALI_EARLY_TESTS", "1", 0);
    setenv("NX_MALI_FP16_POSTFX", "1", 0);
    setenv("NX_MALI_CAS", "2", 0);
    setenv("NX_SKIP_FXAA", "1", 0);
    // Skip useless GPU->CPU compute write-backs (0% words changed across entire game; GPU->GPU reads stay in g_regions).
    setenv("NX_EXP_NO_WB", "1", 0);
    // Decorate VS Position with Invariant so multi-pass depth prepass/shadow/GBuffer draws match bit-for-bit on Mali.
    setenv("NX_INVARIANT", "1", 0);
    // Keep zero-overhead ref-counted per-incarnation texture pool snapshots enabled.
    setenv("NX_POOL_SNAPSHOT", "1", 0);
    // UE4's nnMain (0x50) spawns the real GameThread (0x52) + RenderThread + AsyncLoadingThread and sleeps in WaitThread.
    // Do not trap UE4's GameThread and loading threads on Little A55 cores while Big A76 CPU 6 sits idle.
    setenv("NX_WORKER_LITTLE", "0", 0);
    // Keep RAM footprint lean on 7.5 GB Android devices so background apps stay alive.
    setenv("NX_BUFFER_CACHE_MB", "48", 0);
    setenv("NX_CMD_BUDGET_MB", "64", 0);
    setenv("NX_IMAGE_VRAM_MB", "300", 0);
#endif
}

void game::first_frame() {
    log("octopath1: first frame presented!");
}

}  // namespace nx
