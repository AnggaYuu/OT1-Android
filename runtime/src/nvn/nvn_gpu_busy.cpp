// The GPU's busy time per frame at the real load (NX_GPU_PROFILE=3; docs/nvn/android-perf/PHASE4.md G0). The per-pass
// profile (NX_GPU_PROFILE=1, nvn_debug.cpp) waits for every submit, so the GPU idles between frames and its clock
// drops: it measured a slower GPU than the game runs on. Here each queued part of a submit or present gets a timestamp
// at its start and its end in its slot's own query pool, and the results are read when the slot is retired (its
// fences passed: no wait); synchronous submits (NX_PIPELINED=0) are one part each, read after their fence. Logged
// every 60 presents: busy = the parts' summed lengths (presents: those of submits that replay nothing), span = first
// start to last end of each slot, and the GPU clock from sysfs when readable.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvn_draw_state.h"
#include "nvn_vk.h"

namespace nx::nvn {

using namespace nx::vk;

namespace {

constexpr uint32_t kSlots = 32, kParts = 8, kMaxPasses = 64;
VkQueryPool g_pools[kSlots] = {};
VkQueryPool g_pass_pools[kSlots] = {};
uint64_t g_pass_keys[kSlots][kMaxPasses] = {};
uint32_t g_pass_cnt[kSlots] = {};
bool g_slot_traced[kSlots] = {};
uint32_t g_active_slot = UINT32_MAX;
int32_t g_open_pass = -1;
int32_t g_open_compute = -1;
double g_period_ns = 1.0;
double g_busy_ns = 0, g_span_ns = 0, g_present_ns = 0;  // present: the parts of submits that replay nothing
uint64_t g_parts = 0, g_not_ready = 0;
struct PassGpuStat {
    double ns = 0.0;
    uint64_t count = 0;
};
std::unordered_map<uint64_t, PassGpuStat> g_pass_gpu;
std::unordered_map<uint64_t, PassGpuStat> g_trace_pass_gpu;
uint32_t g_trace_frames = 0;

std::string format_pass_stats(const std::unordered_map<uint64_t, PassGpuStat>& stats, double divisor, size_t max_entries) {
    std::vector<std::pair<uint64_t, PassGpuStat>> pv(stats.begin(), stats.end());
    std::sort(pv.begin(), pv.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
    static constexpr char kOp[4] = {'L', 'C', 'D', '-'};
    std::string s;
    const size_t n = std::min<size_t>(pv.size(), max_entries);
    for (size_t i = 0; i < n; i++) {
        const uint64_t pk = pv[i].first;
        char buf[96];
        if (pk >> 63) {
            const uint32_t tag = uint32_t(pk & 0xFFFFFFFFu);
            std::snprintf(buf, sizeof buf, "%scs:%08x=%.2fms(%.1f/f)",
                          i ? " " : "", tag, pv[i].second.ns / 1e6 / divisor,
                          double(pv[i].second.count) / divisor);
        } else {
            const uint32_t w = uint32_t((pk >> 51) & 0x1FFFu);
            const uint32_t h = uint32_t((pk >> 38) & 0x1FFFu);
            const uint32_t cc = uint32_t((pk >> 35) & 0x7u);
            const uint32_t l0 = uint32_t((pk >> 33) & 0x3u);
            const uint32_t dl = uint32_t((pk >> 31) & 0x3u);
            const uint32_t f0 = uint32_t((pk >> 22) & 0x1FFu);
            const uint32_t df = uint32_t((pk >> 13) & 0x1FFu);
            std::snprintf(buf, sizeof buf, "%s%ux%u(c%u f%u/%u %c%c)=%.2fms(%.1f/f)",
                          i ? " " : "", w, h, cc, f0, df, kOp[l0], kOp[dl],
                          pv[i].second.ns / 1e6 / divisor,
                          double(pv[i].second.count) / divisor);
        }
        s += buf;
    }
    return s;
}

uint64_t read_sysfs(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (std::fscanf(f, "%llu", &v) != 1) v = 0;
    std::fclose(f);
    return v;
}

}  // namespace

bool gpu_busy_on() {
    static const bool on = [] {
        const char* e = std::getenv("NX_GPU_PROFILE");
        int v = e ? std::atoi(e) : 0;
        return v == 3 || v == 4;
    }();
    return on;
}

bool gpu_busy_passes_on() {
    static const bool on = [] {
        const char* e = std::getenv("NX_GPU_PROFILE");
        return e && std::atoi(e) == 4;
    }();
    return on;
}

void gpu_busy_part_begin(uint32_t slot, uint32_t part, VkCommandBuffer cb) {
    if (!gpu_busy_on() || slot >= kSlots || part >= kParts) return;
    if (!g_pools[slot]) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2 * kParts;
        p_vkCreateQueryPool(vk_device(), &qi, nullptr, &g_pools[slot]);
        static bool once = false;
        if (!once) {
            once = true;
            VkPhysicalDeviceProperties props{};
            p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
            g_period_ns = props.limits.timestampPeriod;
            log("gpu busy: timestamps on (NX_GPU_PROFILE=3), period %.2f ns", g_period_ns);
        }
    }
    const bool want_passes = gpu_busy_passes_on() || replay::draw_trace_active();
    if (want_passes && !g_pass_pools[slot]) {
        VkQueryPoolCreateInfo pqi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        pqi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        pqi.queryCount = 2 * kMaxPasses;
        p_vkCreateQueryPool(vk_device(), &pqi, nullptr, &g_pass_pools[slot]);
    }
    if (part == 0) {
        g_pass_cnt[slot] = 0;
        g_slot_traced[slot] = want_passes;
        if (want_passes && g_pass_pools[slot]) p_vkCmdResetQueryPool(cb, g_pass_pools[slot], 0, 2 * kMaxPasses);
    }
    g_active_slot = slot;
    g_open_pass = -1;
    g_open_compute = -1;
    p_vkCmdResetQueryPool(cb, g_pools[slot], 2 * part, 2);
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_pools[slot], 2 * part);
}

void gpu_busy_part_end(uint32_t slot, uint32_t part, VkCommandBuffer cb) {
    if (!gpu_busy_on() || slot >= kSlots || part >= kParts || !g_pools[slot]) return;
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_pools[slot], 2 * part + 1);
    g_active_slot = UINT32_MAX;
    g_open_pass = -1;
    g_open_compute = -1;
}

void gpu_busy_pass_begin(VkCommandBuffer cb, uint64_t pass_key) {
    if (g_active_slot >= kSlots || !g_slot_traced[g_active_slot] || !g_pass_pools[g_active_slot]) return;
    const uint32_t idx = g_pass_cnt[g_active_slot];
    if (idx >= kMaxPasses) {
        g_open_pass = -1;
        return;
    }
    g_pass_keys[g_active_slot][idx] = pass_key & ((1ull << 63) - 1);
    g_open_pass = int32_t(idx);
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_pass_pools[g_active_slot], 2 * idx);
}

void gpu_busy_pass_end(VkCommandBuffer cb) {
    if (g_active_slot >= kSlots || g_open_pass < 0 || !g_pass_pools[g_active_slot]) return;
    const uint32_t idx = uint32_t(g_open_pass);
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_pass_pools[g_active_slot], 2 * idx + 1);
    g_pass_cnt[g_active_slot] = idx + 1;
    g_open_pass = -1;
}

void gpu_busy_compute_begin(VkCommandBuffer cb, uint64_t shader_tag) {
    if (g_active_slot >= kSlots || !g_slot_traced[g_active_slot] || !g_pass_pools[g_active_slot]) return;
    const uint32_t idx = g_pass_cnt[g_active_slot];
    if (idx >= kMaxPasses) {
        g_open_compute = -1;
        return;
    }
    g_pass_keys[g_active_slot][idx] = (1ull << 63) | (shader_tag & 0xFFFFFFFFull);
    g_open_compute = int32_t(idx);
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_pass_pools[g_active_slot], 2 * idx);
}

void gpu_busy_compute_end(VkCommandBuffer cb) {
    if (g_active_slot >= kSlots || g_open_compute < 0 || !g_pass_pools[g_active_slot]) return;
    const uint32_t idx = uint32_t(g_open_compute);
    p_vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_pass_pools[g_active_slot], 2 * idx + 1);
    g_pass_cnt[g_active_slot] = idx + 1;
    g_open_compute = -1;
}

void gpu_busy_retired(uint32_t slot, uint32_t queued, bool replay) {
    if (!gpu_busy_on() || slot >= kSlots || !g_pools[slot] || !queued) return;
    uint64_t first = UINT64_MAX, last = 0;
    for (uint32_t p = 0; p < kParts; p++) {
        if (!(queued >> p & 1)) continue;
        uint64_t t[2] = {};
        if (p_vkGetQueryPoolResults(vk_device(), g_pools[slot], 2 * p, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) !=
            VK_SUCCESS) {
            g_not_ready++;
            continue;
        }
        if (t[1] < t[0]) continue;
        g_busy_ns += double(t[1] - t[0]) * g_period_ns, g_parts++;
        if (!replay) g_present_ns += double(t[1] - t[0]) * g_period_ns;
        first = std::min(first, t[0]), last = std::max(last, t[1]);
    }
    if (last > first) g_span_ns += double(last - first) * g_period_ns;
    const uint32_t pcnt = g_pass_cnt[slot];
    const bool was_traced = g_slot_traced[slot];
    g_slot_traced[slot] = false;
    if (!gpu_busy_passes_on() && was_traced && !replay) g_trace_frames++;
    if (pcnt > 0 && g_pass_pools[slot]) {
        uint64_t pt[2 * kMaxPasses] = {};
        if (p_vkGetQueryPoolResults(vk_device(), g_pass_pools[slot], 0, 2 * pcnt, sizeof(uint64_t) * 2 * pcnt, pt, 8,
                                    VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            auto& target_map = gpu_busy_passes_on() ? g_pass_gpu : g_trace_pass_gpu;
            for (uint32_t i = 0; i < pcnt; i++) {
                if (pt[2 * i + 1] >= pt[2 * i]) {
                    auto& st = target_map[g_pass_keys[slot][i]];
                    st.ns += double(pt[2 * i + 1] - pt[2 * i]) * g_period_ns;
                    st.count++;
                }
            }
        }
        g_pass_cnt[slot] = 0;
    }
    if (!gpu_busy_passes_on() && !g_trace_pass_gpu.empty() && !replay::draw_trace_active() && !was_traced) {
        const double div = std::max<double>(1.0, double(g_trace_frames));
        log("td: gpu pass-ms (avg/%.0ff): %s", div, format_pass_stats(g_trace_pass_gpu, div, 14).c_str());
        g_trace_pass_gpu.clear();
        g_trace_frames = 0;
    }
}

void gpu_busy_log(uint64_t frames) {
    if (!gpu_busy_on() || !frames) return;
    uint64_t clk = read_sysfs("/sys/class/kgsl/kgsl-3d0/gpuclk");
    uint64_t busy_pct = read_sysfs("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage");
    log("gpu busy: %.2f ms/frame (%.1f parts/frame, presents %.2f ms), span %.2f ms/frame, %llu not ready; clock %llu "
        "MHz, busy %llu%%",
        g_busy_ns / 1e6 / double(frames), double(g_parts) / double(frames), g_present_ns / 1e6 / double(frames),
        g_span_ns / 1e6 / double(frames),
        (unsigned long long)g_not_ready, (unsigned long long)(clk / 1000000), (unsigned long long)busy_pct);
    if (!g_pass_gpu.empty()) {
        log("gpu pass-ms: %s", format_pass_stats(g_pass_gpu, double(frames), 12).c_str());
        g_pass_gpu.clear();
    }
    if (!g_trace_pass_gpu.empty() && !replay::draw_trace_active()) {
        const double div = std::max<double>(1.0, double(g_trace_frames));
        log("td: gpu pass-ms (avg/%.0ff): %s", div, format_pass_stats(g_trace_pass_gpu, div, 14).c_str());
        g_trace_pass_gpu.clear();
        g_trace_frames = 0;
    }
    g_busy_ns = g_span_ns = g_present_ns = 0, g_parts = g_not_ready = 0;
}

}  // namespace nx::nvn
