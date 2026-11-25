// Octopath Traveler II (0100A3501946E000, Base 1.0.0, BID 65619A04B8A04B10):
// Game-specific metadata, diagnostics, and clean initial mobile NVN runtime defaults.
// Engine: Unreal Engine 4.27.2 (codename Majesty) on pure NVN (NintendoSDK 12.3.2.0),
// precompiled NVN/GLSLC Maxwell shaders in Majesty-Switch.pak (Engine/GlobalShaderCache-SF_GLSL_SWITCH.bin + .uexp),
// subsdk0 = multimedia.nss (skipped; movie::* handled natively by hle_movie.cpp),
// audio via CRIWARE Atom (HCA 48 kHz) -> nn::audio AudioRenderer (DFC).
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
    "octopath2",
    "Octopath Traveler II",
    0x0100A3501946E000ull,
    "io.github.octopath2recomp",
    "private/octopath2",
    0x5000000 /* main.npdm META +0x14: 80 MiB system resource (SDK 12.3.2.0) */,
    "65619A04B8A04B10" /* Base 1.0.0 */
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
    log("octopath2 build: %s (UE4 4.27.2 cross-GPU: low-end Adreno + Xclipse/PowerVR ASTC & safety, 5-tap CAS, FXAA bypass, streamed texture fix)",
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
    log("octopath2: first frame presented!");
}

}  // namespace nx
