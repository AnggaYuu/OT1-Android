// Draws (docs/NVN.md, N6): replays the bind, state and draw commands of nvn_state.cpp into Vulkan. Everything a draw
// reads from guest memory (vertices, indices, uniform and storage buffers, textures) is copied at replay time into
// the submit's upload buffer: the replay runs right when the game submits and is waited for, so the memory holds
// what the GPU would have read. Render targets become a dynamic-rendering pass, begun at the first draw and ended
// before any transfer.
#include <algorithm>
#include <atomic>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <map>
#include <set>
#include <unordered_set>

#include <nx/game.h>

#include "nvn_draw_state.h"
#include "nvn_ultrawide.h"
#include "platform.h"

namespace nx::nvn {

using namespace nx::vk;

// The replay state shared with nvn_draw_trace.cpp (nvn_draw_state.h).
namespace replay {

bool draw_trace_active();
State g_state;
Stats g_stats;
bool g_hud_target = false;
bool g_shadow_target = false;
bool g_shadow_up_target = false;
bool g_low_3d_target = false;
bool g_half_rt_target = false;
bool g_is_3d_scene_draw = false;

const uint8_t* guest_bytes(uint64_t gpu) {
    if (!gpu) return nullptr;
    struct DirectPoolSpan {
        uint64_t start = 0, size = 0;
        uint64_t host_base = 0;
        const MemoryPool* pool = nullptr;
    };
    static thread_local DirectPoolSpan s_mru{};
    if (s_mru.size && gpu - s_mru.start < s_mru.size && s_mru.pool && s_mru.pool->gpu == s_mru.start) {
        return reinterpret_cast<const uint8_t*>(s_mru.host_base + (gpu - s_mru.start));
    }
    uint64_t off = 0;
    MemoryPool* p = pool_at_gpu(gpu, &off);
    uint64_t host = p ? pool_host(*p, off) : 0;
    if (p && p->memory && host) {
        s_mru = {p->gpu, p->size, p->memory, p};
    }
    return host ? reinterpret_cast<const uint8_t*>(host) : nullptr;
}

}  // namespace replay

using namespace replay;

std::map<uint64_t, uint32_t> g_pass_hist;

namespace {

bool g_rendering = false;
bool g_render_pass = false;
VkCommandBuffer g_pass_cb = VK_NULL_HANDLE;  // the command buffer the open pass is recorded in
bool g_vertex_pending = false;  // a narrow pass-end barrier since the last one that covers vertex stages (G4)
uint64_t g_pass_serial = 0, g_vertex_visible_at = 0;  // pass ends so far; the serial a full barrier covered
uint64_t g_vertex_barriers = 0;

// Narrow pass barrier: allows Mali Valhall GPUs to overlap next pass vertex binning with previous pass fragment shading.
bool narrow_pass_barrier() {
#if defined(__ANDROID__)
    static const bool on = [] {
        const char* e = std::getenv("NX_PASS_BARRIER_NARROW");
        return !(e && e[0] == '0');
    }();
#else
    static const bool on = std::getenv("NX_PASS_BARRIER_NARROW") != nullptr;
#endif
    return on;
}

// A vertex shader sampling a rendered image after a narrow pass-end barrier: the pass ends (it cannot take a barrier
// inside) and the writes so far are made visible to the vertex stages.
void vertex_read_barrier(VkCommandBuffer cb, const ShaderInfo* vs);  // the open pass is a render pass object (nvn_renderpass.cpp), not dynamic rendering
Targets g_pass;           // what the open pass renders to
GpuImage* g_pass_images[9];  // their images (8: depth), resolved once per pass for gather_textures
uint32_t g_pass_written = 0;  // targets the open pass's draws wrote: bit c colour c, bit 8 depth
uint64_t g_pass_draws = 0;    // draws in the open pass (NX_EXP_RP split)
static thread_local bool s_pass_linear_noted = false;
uint64_t g_pass_ends[8];  // passes ended, by draw_end_rendering reason
uint64_t g_submit_ns = 0;  // when the submit being replayed started
VkExtent2D g_pass_extent{};
VkExtent2D g_pass_render_area{};
uint64_t g_cropped_passes = 0;
uint64_t g_crop_breaks = 0;
bool g_pass_hint_valid = false;
bool g_pass_hint_reads_depth = true;
bool g_pass_hint_writes_depth = true;
bool g_pass_hint_uses_stencil = true;
bool g_pass_hint_writes_stencil = true;
uint64_t g_depth_store_none = 0;
uint64_t g_stencil_store_none = 0;
uint64_t g_depth_load_none = 0;
uint64_t g_stencil_load_none = 0;
uint64_t g_overwrite_dont_care = 0;
uint64_t g_decal_skips = 0;
uint64_t g_ss_shadow_skips = 0;
uint64_t g_noise_skips = 0;
uint64_t g_exposure_skips = 0;
uint64_t g_no_alpha_kill_draws = 0;
uint64_t g_gbuf_dc = 0;
uint64_t g_cpu_cs_skips = 0;

#if defined(VK_ATTACHMENT_LOAD_OP_NONE)
constexpr VkAttachmentLoadOp kLoadOpNone = VK_ATTACHMENT_LOAD_OP_NONE;
#elif defined(VK_ATTACHMENT_LOAD_OP_NONE_EXT)
constexpr VkAttachmentLoadOp kLoadOpNone = VK_ATTACHMENT_LOAD_OP_NONE_EXT;
#else
constexpr VkAttachmentLoadOp kLoadOpNone = VkAttachmentLoadOp(1000400000);
#endif

// What this submit's command buffer already has bound and set. Vulkan keeps the pipeline, vertex and index buffers
// and dynamic state of a command buffer across its dynamic-rendering passes, and most draws repeated what the draw
// before them set (the vertex streams and the viewport of a whole pass): only what differs is recorded. Forgotten
// at each submit, on another command buffer, and when something else binds a pipeline there (the masked clear's
// fullscreen draw, nvn_mask_clear.cpp). NX_DRAW_SLOW: forgotten before every draw.
struct Bound {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t vertex_set = 0;  // bit s: binding s holds vertex[s]
    Upload vertex[16];
    uint32_t vertex_stride[16] = {};
    bool has_index = false, has_dynamic = false;
    Upload index;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    VkViewport viewport{};
    VkRect2D scissor{};
    float blend[4] = {};
    uint32_t stencil[6] = {};  // stencil reference and masks per face
    uint32_t bias[4] = {};     // depth bias factor/units/clamp + equal_slack flag

    VkCullModeFlags cull_mode = VK_CULL_MODE_FLAG_BITS_MAX_ENUM;
    VkFrontFace front_face = VK_FRONT_FACE_MAX_ENUM;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    VkBool32 depth_test = VK_FALSE, depth_write = VK_FALSE, stencil_test = VK_FALSE;
    VkCompareOp depth_compare = VK_COMPARE_OP_MAX_ENUM;
    VkStencilOpState stencil_ops[2]{};
    VkBool32 depth_bias_enable = VK_FALSE;
    VkBool32 primitive_restart = VK_FALSE;
    VkBool32 rasterizer_discard = VK_TRUE;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_MAX_ENUM;
    VkBool32 depth_clamp_enable = VK_FALSE;
    VkBool32 alpha_to_coverage_enable = VK_FALSE;
    uint32_t blend_enable_count = 0, blend_eq_count = 0, write_mask_count = 0;
    VkBool32 blend_enable[8]{};
    VkColorBlendEquationEXT blend_eq[8]{};
    VkColorComponentFlags write_mask[8]{};
    uint32_t dynamic_version = 0;
    uint32_t last_mode = UINT32_MAX;
    bool last_indexed = false;
    bool last_tex_empty = false;
    bool last_ui_draw = false;
    bool last_uw_wide = false;
    bool last_hud_target = false;
    bool last_shadow_target = false;
    bool last_shadow_up_target = false;
    bool last_low_3d_target = false;
    bool last_half_rt_target = false;
    VkFormat last_depth_format = VK_FORMAT_MAX_ENUM;
    uint32_t last_color_count = UINT32_MAX;
    uint32_t last_ufloat_colors = UINT32_MAX;
    uint32_t last_int_colors = UINT32_MAX;
    VkExtent2D last_pass_extent{};
} g_bound;
uint64_t g_state_set = 0, g_state_kept = 0;  // state commands recorded and left out, for the log
VkPipeline g_last_compute_pipeline = VK_NULL_HANDLE;
bool g_compute_barrier_pending = false;

template <typename T>
bool same_bytes(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

void bind_vertex(VkCommandBuffer cb, uint32_t binding, const Upload& u) {
    Upload& now = g_bound.vertex[binding];
    if ((g_bound.vertex_set >> binding & 1) && now.buffer == u.buffer && now.offset == u.offset) {
        g_state_kept++;
        return;
    }
    VkDeviceSize off = u.offset;
    p_vkCmdBindVertexBuffers(cb, binding, 1, &u.buffer, &off);
    now = u, g_bound.vertex_set |= 1u << binding, g_state_set++;
}

// Binds active vertex streams (plus binding 15 zero_stream) in contiguous batches.
void bind_vertex_streams(VkCommandBuffer cb, uint32_t used_mask, const Upload* streams) {
    const DynamicStateCaps& dc = vk_dynamic_caps();
    const bool dyn_stride = dc.vertex_stride;
    if (__builtin_expect(used_mask == 1u && !dyn_stride && (g_bound.vertex_set & (1u << 15)), 1)) {
        const Upload& u = streams[0];
        const Upload& now = g_bound.vertex[0];
        if ((g_bound.vertex_set & 1u) && now.buffer == u.buffer && now.offset == u.offset) {
            g_state_kept += 2;
            return;
        }
        p_vkCmdBindVertexBuffers(cb, 0, 1, &u.buffer, &u.offset);
        g_bound.vertex[0] = u;
        g_bound.vertex_set |= 1u;
        g_state_set++;
        g_state_kept++;
        return;
    }
    uint32_t active_mask = (used_mask & 0xFFFFu) | (1u << 15);
    uint32_t need_mask = 0;
    const Upload zero = zero_stream();
    auto stream_stride = [&](uint32_t s) -> uint32_t {
        return (s < 15 && s < g_state.streams.size()) ? g_state.streams[s].stride : 0u;
    };
    for (uint32_t m = active_mask; m; m &= m - 1) {
        const uint32_t s = uint32_t(__builtin_ctz(m));
        const Upload& u = (s == 15) ? zero : streams[s];
        const Upload& now = g_bound.vertex[s];
        const uint32_t stride = stream_stride(s);
        if ((g_bound.vertex_set >> s & 1) && now.buffer == u.buffer && now.offset == u.offset &&
            (!dyn_stride || g_bound.vertex_stride[s] == stride)) {
            g_state_kept++;
        } else {
            need_mask |= 1u << s;
        }
    }
    if (!need_mask) return;

    while (need_mask) {
        const uint32_t s = uint32_t(__builtin_ctz(need_mask));
        uint32_t n = 1;
        while (s + n < 16 && (need_mask >> (s + n) & 1)) n++;
        VkBuffer bufs[16];
        VkDeviceSize offs[16];
        VkDeviceSize strides[16];
        for (uint32_t i = 0; i < n; i++) {
            const Upload& u = (s + i == 15) ? zero : streams[s + i];
            const uint32_t stride = stream_stride(s + i);
            bufs[i] = u.buffer;
            offs[i] = u.offset;
            strides[i] = stride;
            g_bound.vertex[s + i] = u;
            g_bound.vertex_stride[s + i] = stride;
            g_bound.vertex_set |= 1u << (s + i);
            g_state_set++;
        }
        if (dyn_stride)
            dc.bind_vertex_buffers2(cb, s, n, bufs, offs, nullptr, strides);
        else
            p_vkCmdBindVertexBuffers(cb, s, n, bufs, offs);
        need_mask &= ~(((1u << n) - 1u) << s);
    }
}

// No colour image behind any of the targets' colour slots: P5R binds its shadow maps with two empty colour slots.
bool depth_only(const Targets& t) {
    for (uint32_t k = 0; k < t.color_count; k++)
        if (t.colors[k]) return false;
    return t.depth != 0;
}

// NX_PASS_CENSUS=1: per kind of pass (extent, formats and load operations: L load, C clear, - don't care) how often
// it begins and the bytes its loads and stores move (whole attachments, uncompressed), logged every 300 frames with
// the totals per frame. On a tiler each load and store is a trip to memory (Adreno: the GMEM), whatever the draws.
void pass_census(const Targets& t, const VkRenderingAttachmentInfo* colors, const VkFormat* formats,
                 const GpuImage* dimg, const VkRenderingAttachmentInfo& depth, const VkRenderingAttachmentInfo& stencil,
                 VkExtent2D extent) {
    static const bool on = std::getenv("NX_PASS_CENSUS") != nullptr;
    if (!on) return;
    struct Entry {
        uint64_t passes = 0, load = 0, store = 0;
    };
    static std::map<std::string, Entry> kinds;
    static uint64_t next_log = 0, from = 0;
    const uint64_t frame = g_frame.load();
    if (!next_log) next_log = frame + 300, from = frame;
    if (frame >= next_log && !kinds.empty()) {
        const double n = double(std::max<uint64_t>(1, frame - from));
        std::vector<std::pair<uint64_t, const std::string*>> v;
        Entry all;
        for (auto& [k, e] : kinds) {
            v.push_back({e.load + e.store, &k});
            all.passes += e.passes, all.load += e.load, all.store += e.store;
        }
        std::sort(v.rbegin(), v.rend());
        log("pass census over %.0f frames: %.1f passes, loads %.2f MB, stores %.2f MB per frame", n,
            double(all.passes) / n, double(all.load) / n / 1e6, double(all.store) / n / 1e6);
        for (size_t k = 0; k < v.size() && k < 24; k++) {
            const Entry& e = kinds[*v[k].second];
            log("pass census: %5.1f/frame loads %6.2f MB stores %6.2f MB  %s", double(e.passes) / n,
                double(e.load) / n / 1e6, double(e.store) / n / 1e6, v[k].second->c_str());
        }
        kinds.clear(), from = frame, next_log = frame + 300;
    }
    auto op = [](VkAttachmentLoadOp o) { return o == VK_ATTACHMENT_LOAD_OP_LOAD ? 'L' : o == VK_ATTACHMENT_LOAD_OP_CLEAR ? 'C' : '-'; };
    const uint64_t area = uint64_t(extent.width) * extent.height;
    char key[160];
    int at = std::snprintf(key, sizeof key, "%ux%u", extent.width, extent.height);
    uint64_t load = 0, store = 0;
    for (uint32_t k = 0; k < t.color_count && k < 8; k++) {
        if (!colors[k].imageView) continue;
        const uint64_t bytes = area * std::max(1u, vk_block_bytes(formats[k]));
        if (colors[k].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) load += bytes;
        store += bytes;
        if (at > 0 && at < int(sizeof key) - 16) at += std::snprintf(key + at, sizeof key - at, " c%d%c", int(formats[k]), op(colors[k].loadOp));
    }
    if (dimg) {
        uint32_t b = vk_block_bytes(dimg->format);
        const uint64_t bytes = area * (b ? b : dimg->format == VK_FORMAT_D24_UNORM_S8_UINT ? 4 : 5);
        if (depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || stencil.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) load += bytes;
        store += bytes;
        if (at > 0 && at < int(sizeof key) - 16)
            std::snprintf(key + at, sizeof key - at, " d%d%c%c", int(dimg->format), op(depth.loadOp), op(stencil.loadOp));
    }
    Entry& e = kinds[key];
    e.passes++, e.load += load, e.store += store;
}

bool crop_render_area_on() {
    static const bool on = [] {
        const char* e = std::getenv("NX_CROP_RENDER_AREA");
        return !e || e[0] != '0';
    }();
    return on;
}

bool draw_bounds_fit(VkExtent2D limit, bool is_low_3d, bool is_half_rt = false) {
    if (g_state.has_scissor) {
        int32_t sx0 = std::max(0, g_state.scissor[0]);
        int32_t sy0 = std::max(0, g_state.scissor[1]);
        int32_t sx1 = sx0 + std::max(0, g_state.scissor[2]);
        int32_t sy1 = sy0 + std::max(0, g_state.scissor[3]);
        if (is_low_3d) {
            sx0 = low_3d_down(sx0);
            sy0 = low_3d_down(sy0);
            sx1 = low_3d_down_end(sx1);
            sy1 = low_3d_down_end(sy1);
        } else if (is_half_rt) {
            sx0 /= 2;
            sy0 /= 2;
            sx1 = (sx1 + 1) / 2;
            sy1 = (sy1 + 1) / 2;
        }
        if (sx0 >= 0 && sy0 >= 0 && int64_t(sx1) <= int64_t(limit.width) && int64_t(sy1) <= int64_t(limit.height))
            return true;
    }
    if (g_state.has_viewport) {
        const float k = is_low_3d ? low_3d_scale() : is_half_rt ? 0.5f : 1.0f;
        const float vx0 = float(g_state.viewport[0]) * k;
        const float vy0 = float(g_state.viewport[1]) * k;
        const float vx1 = float(g_state.viewport[0] + g_state.viewport[2]) * k;
        const float vy1 = float(g_state.viewport[1] + g_state.viewport[3]) * k;
        const float min_x = std::min(vx0, vx1), max_x = std::max(vx0, vx1);
        const float min_y = std::min(vy0, vy1), max_y = std::max(vy0, vy1);
        if (min_x >= -0.01f && min_y >= -0.01f && max_x <= float(limit.width) + 0.01f &&
            max_y <= float(limit.height) + 0.01f)
            return true;
    }
    return false;
}

bool draw_covers_extent(VkExtent2D limit, bool is_low_3d, bool is_half_rt = false) {
    if (g_state.has_scissor) {
        int32_t sx0 = std::max(0, g_state.scissor[0]);
        int32_t sy0 = std::max(0, g_state.scissor[1]);
        int32_t sx1 = sx0 + std::max(0, g_state.scissor[2]);
        int32_t sy1 = sy0 + std::max(0, g_state.scissor[3]);
        if (is_low_3d) {
            sx0 = low_3d_down(sx0);
            sy0 = low_3d_down(sy0);
            sx1 = low_3d_down_end(sx1);
            sy1 = low_3d_down_end(sy1);
        } else if (is_half_rt) {
            sx0 /= 2;
            sy0 /= 2;
            sx1 = (sx1 + 1) / 2;
            sy1 = (sy1 + 1) / 2;
        }
        if (sx0 > 0 || sy0 > 0 || int64_t(sx1) < int64_t(limit.width) || int64_t(sy1) < int64_t(limit.height))
            return false;
    }
    if (g_state.has_viewport) {
        const float k = is_low_3d ? low_3d_scale() : is_half_rt ? 0.5f : 1.0f;
        const float vx0 = float(g_state.viewport[0]) * k;
        const float vy0 = float(g_state.viewport[1]) * k;
        const float vx1 = float(g_state.viewport[0] + g_state.viewport[2]) * k;
        const float vy1 = float(g_state.viewport[1] + g_state.viewport[3]) * k;
        const float min_x = std::min(vx0, vx1), max_x = std::max(vx0, vx1);
        const float min_y = std::min(vy0, vy1), max_y = std::max(vy0, vy1);
        if (min_x > 0.01f || min_y > 0.01f || max_x < float(limit.width) - 0.01f ||
            max_y < float(limit.height) - 0.01f)
            return false;
    }
    return true;
}

void begin_rendering(VkCommandBuffer cb, const Targets& t, bool allow_crop = false, bool fs_overwrite = false) {
    const bool use_hint = allow_crop && g_pass_hint_valid && vk_load_store_op_none();
    const bool hint_reads_depth = g_pass_hint_reads_depth;
    const bool hint_writes_depth = g_pass_hint_writes_depth;
    const bool hint_uses_stencil = g_pass_hint_uses_stencil;
    g_pass_hint_valid = false;
    if (clears_pending_other(t)) {  // other targets' clears first, in order (NX_CLEARS_V2: only those on its images)
        if (live_clears_why()) clears_log_mismatch("pass", t);
        clears_flush_reason(10), clears_flush_other(cb, t);
    }
    // An image never written (layout UNDEFINED) has nothing to load: loadOp CLEAR to zero, not a LOAD of whatever
    // the memory held (G3, docs/nvn/DEBUG.md #50); a pending clear still wins (clears_apply). Env: bisecting.
    static const bool load_undefined = std::getenv("NX_UNDEFINED_LOAD") != nullptr;
    uint32_t fresh = 0;  // bit c colour c, bit 8 depth: begun cleared to 0 (depth 0, stencil 0)
    VkRenderingAttachmentInfo colors[8]{};
    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkExtent2D extent{UINT32_MAX, UINT32_MAX};
    VkFormat formats[8]{};  // the views' (render pass objects)
    uint32_t fb_layers = UINT32_MAX;
    auto target_layer_count = [](const GpuImage& img, uint32_t level, uint32_t min_layer, uint16_t view_layers) -> uint32_t {
        const uint32_t total = img.view_type == VK_IMAGE_VIEW_TYPE_3D ? std::max(1u, img.depth >> level) : img.layers;
        const uint32_t avail = min_layer < total ? total - min_layer : 1u;
        if (img.view_type == VK_IMAGE_VIEW_TYPE_3D || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
            img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
            if (view_layers == 1) return 1u;
            return view_layers > 1 ? std::min<uint32_t>(view_layers, avail) : avail;
        }
        if (view_layers > 1) return std::min<uint32_t>(view_layers, avail);
        return 1u;
    };
    for (uint32_t k = 0; k < t.color_count; k++) {
        colors[k].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        GpuImage* img = t.colors[k] ? image_of(t.colors[k]) : nullptr;
        g_pass_images[k] = img;
        if (!img) continue;
        if (img->layout == VK_IMAGE_LAYOUT_UNDEFINED && !load_undefined) fresh |= 1u << k;
        transition(cb, *img, VK_IMAGE_LAYOUT_GENERAL);  // rendered images stay GENERAL (sampled while rendered)
        img->rendered = true;
        img->clean_cleared = false;
        uint32_t level = std::min<uint32_t>(t.views.level[k], img->levels - 1);
        formats[k] = view_format(*img, t.views.format[k]);
        const uint32_t lc = target_layer_count(*img, level, t.views.layer[k], t.views.layers[k]);
        fb_layers = std::min(fb_layers, lc);
        colors[k].imageView = attachment_view(*img, level, t.views.layer[k], formats[k], lc);
        // NX_TRACE_CUBES=<first frame>: writes into cube images from that frame on. With 400 from the start, the log
        // ran out at the first 3D scene (frame ~171) and never reached a course load.
        static const char* trace_cubes = std::getenv("NX_TRACE_CUBES");
        static const uint64_t cube_from = trace_cubes ? std::strtoull(trace_cubes, nullptr, 10) : 0;
        static int cube_logs = 0;
        if (trace_cubes && (img->view_type == VK_IMAGE_VIEW_TYPE_CUBE || img->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) &&
            g_frame >= cube_from && cube_logs++ < 2000)
            log("cubes: render into %llx level %u layer %u (%ux%u, %u levels, %u layers) view %s",
                (unsigned long long)t.colors[k], level, t.views.layer[k], img->width, img->height, img->levels,
                img->layers, colors[k].imageView == img->view ? "WHOLE IMAGE (fallback)" : "ok");
        colors[k].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        colors[k].loadOp = fresh >> k & 1 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        colors[k].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        extent = {std::min(extent.width, std::max(1u, img->width >> level)),
                  std::min(extent.height, std::max(1u, img->height >> level))};
    }
    GpuImage* dimg = t.depth ? image_of(t.depth) : nullptr;
    g_pass_images[8] = dimg;
    if (dimg && dimg->aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
        if (dimg->layout == VK_IMAGE_LAYOUT_UNDEFINED && !load_undefined) fresh |= 1u << 8;
        transition(cb, *dimg, VK_IMAGE_LAYOUT_GENERAL);
        dimg->rendered = true;
        dimg->clean_cleared = false;
        uint32_t level = std::min<uint32_t>(t.views.level[8], dimg->levels - 1);
        const uint32_t lc = target_layer_count(*dimg, level, t.views.layer[8], t.views.layers[8]);
        fb_layers = std::min(fb_layers, lc);
        depth.imageView = attachment_view(*dimg, level, t.views.layer[8], VK_FORMAT_UNDEFINED, lc);
        depth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        depth.loadOp = fresh >> 8 & 1 ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.clearValue.depthStencil = {1.0f, 0};  // far (a fresh depth buffer; the course passes test LESS)
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        extent = {std::min(extent.width, std::max(1u, dimg->width >> level)),
                  std::min(extent.height, std::max(1u, dimg->height >> level))};
    } else {
        dimg = nullptr;
    }
    if (dimg && depth_only(t)) {  // depth-only targets (P5R: its shadow maps), once each
        static std::vector<const GpuImage*> seen;
        if (seen.size() < 32 && std::find(seen.begin(), seen.end(), dimg) == seen.end()) {
            seen.push_back(dimg);
            log("nvn: depth-only pass into %llx: %ux%u, %u layers, format %d, level %u layer %u",
                (unsigned long long)t.depth, dimg->width, dimg->height, dimg->layers, int(dimg->format),
                t.views.level[8], t.views.layer[8]);
        }
    }
    if (extent.width == UINT32_MAX) extent = {1, 1};
    VkRenderingAttachmentInfo stencil = depth;  // same view, its own loadOp
    stencil.storeOp = g_shadow_target ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
    uint32_t cleared = clears_apply(t, colors, depth, stencil);  // pending clears of these targets: loadOp CLEAR
    if (use_hint && dimg && !(fresh & (1u << 8))) {
        if (!hint_writes_depth && depth.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
            depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            g_depth_store_none++;
            if (!hint_reads_depth && depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                depth.loadOp = kLoadOpNone;
                g_depth_load_none++;
            }
        }
        if (!hint_uses_stencil && stencil.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR) {
            stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            g_stencil_store_none++;
            if (stencil.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
                stencil.loadOp = kLoadOpNone;
                g_stencil_load_none++;
            }
        }
    }
    if (exp_render_pass() & 1) {  // NX_EXP_RP=noload: what loading the targets costs (the picture breaks)
        for (uint32_t k = 0; k < t.color_count; k++)
            if (colors[k].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) colors[k].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        if (depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) depth.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        if (stencil.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
    if (gpu_profile_on() && std::getenv("NX_PROFILE_TARGETS")) {  // the targets' formats and load operations (L load, C clear, - don't care)
        auto op = [](VkAttachmentLoadOp o) { return o == VK_ATTACHMENT_LOAD_OP_LOAD ? 'L' : o == VK_ATTACHMENT_LOAD_OP_CLEAR ? 'C' : '-'; };
        std::string s = " [";
        char b[32];
        for (uint32_t k = 0; k < t.color_count; k++)
            if (colors[k].imageView) std::snprintf(b, sizeof b, "c%d%c ", int(formats[k]), op(colors[k].loadOp)), s += b;
        if (dimg) std::snprintf(b, sizeof b, "d%d%c%c", int(dimg->format), op(depth.loadOp), op(stencil.loadOp)), s += b;
        gpu_profile_annotate(s + "]");
    }
    VkExtent2D render_area = extent;
    if (allow_crop && crop_render_area_on() && fresh == 0 &&
        !g_uw_wide && !g_hud_target && !g_shadow_target && !g_half_rt_target) {
        VkExtent2D crop{};
        if (window_crop_extent(crop)) {
            if (g_low_3d_target) {
                crop.width = std::min(extent.width, uint32_t(std::max(1, low_3d_down_end(int32_t(crop.width)))));
                crop.height = std::min(extent.height, uint32_t(std::max(1, low_3d_down_end(int32_t(crop.height)))));
            }
            if (crop.width < extent.width && crop.height < extent.height &&
                draw_bounds_fit(crop, g_low_3d_target)) {
                render_area = crop;
                g_cropped_passes++;
                static bool logged_crop = false;
                if (!logged_crop) {
                    logged_crop = true;
                    log("nvn: renderArea cropped %ux%u -> %ux%u (active window crop; NX_CROP_RENDER_AREA=0 to disable)",
                        extent.width, extent.height, render_area.width, render_area.height);
                }
            }
        }
    }
    static const bool overwrite_dc_on = [] {
        const char* e = std::getenv("NX_OVERWRITE_DONT_CARE");
        return !(e && e[0] == '0');
    }();
    if (overwrite_dc_on && fs_overwrite && !g_uw_wide && !g_hud_target && !g_shadow_target &&
        !g_state.alpha_to_coverage && (render_area.width > 16 || render_area.height > 16) &&
        draw_covers_extent(render_area, g_low_3d_target, g_half_rt_target)) {
        if (t.color_count >= 1 &&
            (!dimg || ((!g_state.depth.depth_test || g_state.depth.depth_func == 8) &&
                       (!g_state.depth.stencil_test ||
                        (g_state.depth.stencil_func[0] == 8 && g_state.depth.stencil_func[1] == 8))))) {
            for (uint32_t k = 0; k < t.color_count && k < 8; k++) {
                if (colors[k].imageView &&
                    (colors[k].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || colors[k].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) &&
                    !g_state.color.blend_enable[k] && (g_state.mask.mask[k] & 0xF) == 0xF) {
                    colors[k].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                    g_overwrite_dont_care++;
                }
            }
        } else if (dimg && t.color_count == 0 && depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
                   g_state.depth.depth_test && g_state.depth.depth_write && g_state.depth.depth_func == 8 &&
                   !g_state.depth.stencil_test) {
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            g_overwrite_dont_care++;
        }
    }
    // FE3H clears D24S8 (depth + stencil) at the start of its 4-MRT G-buffer pass without clearing the 4 color
    // targets because deferred lighting masks sky/unwritten pixels via stencil test. Converting those 4 LOADs
    // to DONT_CARE avoids loading 14.7 MB/frame of stale previous-frame G-buffer data into Mali tile RAM.
    static const bool mali_gbuf_dc = [] {
        if (const char* e = std::getenv("NX_MALI_GBUF_DONT_CARE")) return e[0] != '0';
#if defined(__ANDROID__)
        return is_mali() && std::strcmp(game::kInfo.id, "fe3h") == 0;
#else
        return false;
#endif
    }();
    if (mali_gbuf_dc && t.color_count >= 2 && dimg &&
        depth.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
        (stencil.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || !g_state.depth.stencil_test) &&
        !g_uw_wide) {
        for (uint32_t k = 0; k < t.color_count && k < 8; k++) {
            if (colors[k].imageView && colors[k].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
                !g_state.color.blend_enable[k] && (g_state.mask.mask[k] & 0xF) == 0xF) {
                colors[k].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                g_gbuf_dc++;
            }
        }
    }
    {
        // Lightweight per-window render-pass histogram (0 GPU overhead): identifies the heaviest target sizes/formats.
        auto enc_lop = [](VkAttachmentLoadOp o) -> uint32_t {
            if (o == VK_ATTACHMENT_LOAD_OP_LOAD) return 0u;
            if (o == VK_ATTACHMENT_LOAD_OP_CLEAR) return 1u;
            if (o == VK_ATTACHMENT_LOAD_OP_DONT_CARE) return 2u;
            return 3u;
        };
        const uint32_t f0 = (t.color_count && colors[0].imageView) ? uint32_t(formats[0]) : 0u;
        const uint32_t df = dimg ? uint32_t(dimg->format) : 0u;
        const uint32_t l0 = (t.color_count && colors[0].imageView) ? enc_lop(colors[0].loadOp) : 3u;
        const uint32_t dl = dimg ? enc_lop(depth.loadOp) : 3u;
        const uint64_t pk = (uint64_t(extent.width & 0x1FFFu) << 51) | (uint64_t(extent.height & 0x1FFFu) << 38) |
                            (uint64_t(t.color_count & 0x7u) << 35) | (uint64_t(l0 & 0x3u) << 33) |
                            (uint64_t(dl & 0x3u) << 31) | (uint64_t(f0 & 0x1FFu) << 22) |
                            (uint64_t(df & 0x1FFu) << 13) | uint64_t(t.views.level[0] & 0xFu);
        g_pass_hist[pk]++;
        gpu_busy_pass_begin(cb, pk);
    }
    pass_census(t, colors, formats, dimg, depth, stencil, render_area);  // NX_PASS_CENSUS
    if (fb_layers == UINT32_MAX || fb_layers == 0) fb_layers = 1;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, render_area};
    ri.layerCount = fb_layers;
    ri.colorAttachmentCount = t.color_count;
    ri.pColorAttachments = colors;
    if (dimg) {
        if (dimg->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &depth;
        if (dimg->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &stencil;
    }
    g_render_pass = render_pass_objects();
    if (g_render_pass)
        begin_render_pass(cb, t.color_count, formats, colors, dimg ? dimg->format : VK_FORMAT_UNDEFINED, depth, stencil,
                          extent, render_area, fb_layers);
    else
        p_vkCmdBeginRendering(cb, &ri);
    g_rendering = true;
    g_pass_cb = cb;
    g_pass_written = cleared | fresh | ((fresh & (1u << 8)) ? (1u << 9) : 0u);  // as a clear inside the pass: sampling it needs it stored first
    g_pass_draws = 0;
    s_pass_linear_noted = false;
    trace_pass("begin: cleared, fresh", t, cleared, fresh);
    g_pass = t;
    g_pass_extent = extent;
    g_pass_render_area = render_area;
}

uint64_t g_dump_draws = 0, g_dump_request = 0;

// The graphics stages bound now: one program for all of them (its own list), or a vertex and a fragment program
// bound separately (their stages gathered in `out`).
uint64_t g_bound_pv = 0, g_bound_pf = 0, g_bound_prog_gen = 0;
const std::vector<const ShaderInfo*>* g_bound_out = nullptr;
const std::vector<const ShaderInfo*>* bound_graphics_shaders(std::vector<const ShaderInfo*>& out) {
    const uint64_t pv = g_state.stage_programs[0], pf = g_state.stage_programs[1];
    if (!pv && !pf) return nullptr;
    if (pv == pf) return program_shaders(pv);
    const uint64_t cur_pgen = program_generation();
    if (g_bound_out == &out && g_bound_prog_gen == cur_pgen && g_bound_pv == pv && g_bound_pf == pf && !out.empty())
        return &out;
    out.clear();
    if (const auto* sh = program_shaders(pv))
        for (const ShaderInfo* s : *sh)
            if (s->stage == ShaderStage::Vertex) out.push_back(s);
    if (const auto* sh = program_shaders(pf))
        for (const ShaderInfo* s : *sh)
            if (s->stage == ShaderStage::Fragment) out.push_back(s);
    g_bound_pv = pv, g_bound_pf = pf, g_bound_prog_gen = cur_pgen, g_bound_out = &out;
    return &out;
}

std::vector<const ShaderInfo*> g_bound_shaders;
const std::vector<const ShaderInfo*>* bound_shaders() {
    return bound_graphics_shaders(g_bound_shaders);
}

static inline uint64_t draw_fast_ticks() {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return plat::monotonic_ns();
#endif
}

static inline double draw_ticks_to_ms(uint64_t ticks) {
#if defined(__aarch64__)
    uint64_t f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f ? (double(ticks) * 1000.0 / double(f)) : 0.0;
#else
    return double(ticks) / 1e6;
#endif
}

struct DrawSubStageProfile {
    uint64_t prog = 0;
    uint64_t tex = 0;
    uint64_t pass = 0;
    uint64_t sets = 0;
    uint64_t inputs = 0;
    uint64_t pipe = 0;
    uint64_t bind_vk = 0;
    uint64_t dispatch = 0;
    uint64_t occl_skip = 0;
    uint64_t uub = 0;
    uint64_t pipe_fast_hits = 0;
    uint64_t pipe_mru_hits = 0;
    uint64_t pipe_full_hits = 0;
} g_draw_prof;

// DispatchCompute: the bound program's compute stage over (x, y, z) groups, outside render passes, then a barrier
// so what it wrote is visible to what follows.
void dispatch(VkCommandBuffer cb, const Cmd& c) {
    static const bool off = std::getenv("NX_NO_COMPUTE") != nullptr;  // debug: skip compute dispatches
    if (off) return;
    const uint64_t t_disp0 = draw_fast_ticks();
    g_hud_target = false;  // no render target: render scale 1 in its support buffer
    g_low_3d_target = false;
    g_half_rt_target = false;
    g_is_3d_scene_draw = false;
    const uint64_t cs_prog = g_state.stage_programs[5];
    if (!cs_prog) return;
    const uint64_t cur_pgen = program_generation();
    static thread_local uint64_t s_last_cs_prog = UINT64_MAX;
    static thread_local uint64_t s_last_cs_pgen = 0;
    static thread_local const ShaderInfo* s_cached_cs_stage = nullptr;
    const ShaderInfo* cs = nullptr;
    if (cs_prog == s_last_cs_prog && cur_pgen == s_last_cs_pgen && s_cached_cs_stage) {
        cs = s_cached_cs_stage;
    } else {
        const auto* shaders = program_shaders(cs_prog);
        if (shaders)
            for (const ShaderInfo* s : *shaders)
                if (s->stage == ShaderStage::Compute) cs = s;
        if (cs) {
            s_last_cs_prog = cs_prog;
            s_last_cs_pgen = cur_pgen;
            s_cached_cs_stage = cs;
        }
    }
    if (!cs) return;
    // Octopath Traveler II EyeAdaptation histogram compute shader (60a28e3332c68c4f: 5,000 insns, 16 tex, 2 loops)
    // updates luminance buckets every frame; running every N frames (default 4 on Mali, always on first use) keeps
    // smooth auto-exposure while cutting 75% of its compute cost. NX_MALI_EXPOSURE_CADENCE=1 disables.
    static const uint64_t octopath2_cs_exp_cadence = []() -> uint64_t {
        if (std::strcmp(game::kInfo.id, "octopath2") != 0) return 1ull;
        if (const char* e = std::getenv("NX_MALI_EXPOSURE_CADENCE")) return uint64_t(std::max(1, std::atoi(e)));
        if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return 1ull;
#if defined(__ANDROID__)
        return is_low_end_gpu() ? 4ull : 1ull;
#else
        return 1ull;
#endif
    }();
    if (octopath2_cs_exp_cadence > 1 && cs->hash == "60a28e3332c68c4f") {
        static bool s_octo_hist_ran = false;
        if (s_octo_hist_ran && (g_frame.load(std::memory_order_relaxed) % octopath2_cs_exp_cadence) != 0) {
            g_exposure_skips++;
            return;
        }
        s_octo_hist_ran = true;
    }
    // Octopath Traveler II half-res RGBA16F post-process compute shader (247c5f950eca443b: 12,262 words,
    // 1.63-1.70 ms/frame in every scene into 640x360/448x252 f0x29) is unsampled when Bokeh DoF / SSR are skipped
    // on Mali (GRAPHICS != high). Clear its output once to (0,0,0,0) if never rendered and skip the dispatch.
    // NX_MALI_SKIP_247C=0 disables.
    static const bool skip_octopath2_247c = [] {
        if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
        if (const char* e = std::getenv("NX_MALI_SKIP_247C")) return e[0] != '0';
        if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
        const char* dof = std::getenv("NX_MALI_SKIP_BOKEH_DOF");
        const char* ssr = std::getenv("NX_MALI_SKIP_SSR");
        if ((dof && dof[0] == '0') || (ssr && ssr[0] == '0')) return false;
        if (dof && dof[0] != '0' && ssr && ssr[0] != '0') return true;
#if defined(__ANDROID__)
        return is_low_end_gpu();
#else
        return false;
#endif
    }();
    if (skip_octopath2_247c && cs->hash == "247c5f950eca443b") {
        uint64_t img_h = g_state.images[5][0];
        uint64_t out_tex = 0;
        SamplerInfo si;
        if (img_h) texture_for(img_h & 0xFFFFF, out_tex, si);
        Texture* out_tx = out_tex ? get<Texture>(out_tex) : nullptr;
        if (out_tx && out_tx->format == 0x29 && out_tx->width <= 640 && out_tx->height <= 360) {
            if (GpuImage* img = image_of(out_tex); img && !img->rendered) {
                pass_end_only(cb, 2);
                transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
                VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, img->levels, 0, img->layers};
                p_vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &rng);
                transition(cb, *img, VK_IMAGE_LAYOUT_GENERAL);
                img->rendered = true;
                img->rendered_at = g_pass_serial;
                img->clean_cleared = true;
                img->clean_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                img->clean_color = zero;
            }
            g_noise_skips++;
            return;
        }
    }
    // FE3H clustered light/decal grid compute shaders (4.21 MB + 4.06 MB) output to 1052640x1 / 1016320x1 1D textures
    // which exceed Mali's maxImageDimension2D (16384) and are permanently replaced with zero on Mali. Skipping these
    // unused dispatches saves 8-16 MB/frame of uncached upload memcpy and 491k GPU compute threads/frame.
    static const bool skip_fe3h_cluster_cs = [] {
        if (const char* e = std::getenv("NX_FE3H_CLUSTER_CS"); e && e[0] == '1') return false;
        if (std::strcmp(game::kInfo.id, "fe3h") != 0) return false;
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
        return props.limits.maxImageDimension2D < 65536u;
    }();
    if (skip_fe3h_cluster_cs &&
        (cs->hash == "fec8a2c8cb00dfdb" || cs->hash == "43aee4cffc85f56e")) {
        return;
    }
    // FE3H dispatches a 1x1x1 compute shader (a13f7cf135cd0cac: cp_s0[0] = cp_c3[0].x) twice per frame right
    // in the middle of the 4-MRT G-buffer pass to reset a 4-byte counter. Executing that 4-byte copy on CPU
    // avoids ending and reloading the 4-MRT G-buffer tile pass (~36.8 MB/frame saved) and avoids GPU barriers.
    static const bool mali_cpu_cs = [] {
        if (const char* e = std::getenv("NX_MALI_CPU_CS")) return e[0] != '0';
#if defined(__ANDROID__)
        return is_mali() && std::strcmp(game::kInfo.id, "fe3h") == 0;
#else
        return false;
#endif
    }();
    if (mali_cpu_cs && cs->hash == "a13f7cf135cd0cac" &&
        c.n == 0 && c.i[0] == 1 && c.i[1] == 1 && c.i[2] == 1) {
        int u_slot = -1, s_slot = -1;
        for (const DescriptorBinding& b : cs->refl.bindings) {
            if ((b.nvn.source == NvnSource::UniformBlock || b.nvn.source == NvnSource::UniformAsStorage) &&
                b.nvn.index >= 0 && b.nvn.index < 18)
                u_slot = b.nvn.index;
            else if (b.nvn.source == NvnSource::StorageBuffer && b.nvn.index >= 0 && b.nvn.index < 16)
                s_slot = b.nvn.index;
        }
        if (u_slot >= 0 && s_slot >= 0) {
            const Range& ur = g_state.uniforms[5][u_slot];
            const Range& sr = g_state.storage[5][s_slot];
            const uint8_t* src = (ur.address && ur.size >= 4) ? guest_bytes(ur.address) : nullptr;
            uint8_t* dst = (sr.address && sr.size >= 4) ? const_cast<uint8_t*>(guest_bytes(sr.address)) : nullptr;
            if (src && dst && !written_overlaps(src, 4)) {
                std::memcpy(dst, src, 4);
                dedup_invalidate(dst, 4);
                written_cpu_write(dst, 4);
                g_cpu_cs_skips++;
                return;
            }
        }
    }
    // When NX_IMAGE_STORAGE=0 (FE3H default to keep Mali AFBC enabled), a compute dispatch that writes no storage
    // buffers and only outputs to storage images writes into the 1x1 dummy (e.g. FE3H 31de933ea8fea513 40x23x1).
    static const bool no_img_storage = [] {
        const char* e = std::getenv("NX_IMAGE_STORAGE");
        return e && e[0] == '0';
    }();
    if (no_img_storage && written_storage_bindings(cs) == 0) {
        bool has_simg = false;
        for (const DescriptorBinding& b : cs->refl.bindings) {
            if (b.set == 3) { has_simg = true; break; }
        }
        if (has_simg) return;
    }
    // Mali-G57's offline compiler takes 10-40+ s and 600+ MB RAM compiling huge (>100 KB SPIR-V) compute shaders
    // synchronously (e.g. FE3H combat particle emitters: 573 KB, 953 KB, 1.47 MB SPIR-V), freezing the screen and
    // triggering swap thrashing. Skip >100 KB compute shaders on Mali by default (NX_MALI_HUGE_CS=1 overrides).
    static const bool skip_mali_huge_cs = [] {
        if (const char* e = std::getenv("NX_MALI_HUGE_CS"); e && e[0] == '1') return false;
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
        return props.limits.maxImageDimension2D < 65536u;
    }();
    if (skip_mali_huge_cs && cs->spirv.size() * 4 > 100 * 1024) {
        static std::vector<std::string> logged;
        if (std::find(logged.begin(), logged.end(), cs->hash) == logged.end()) {
            logged.push_back(cs->hash);
            log("nvn/vk: skipping huge compute shader %s (%zu bytes SPIR-V) on Mali (set NX_MALI_HUGE_CS=1 to enable)",
                cs->hash.c_str(), cs->spirv.size() * 4);
        }
        return;
    }
    uint32_t x = uint32_t(c.i[0]), y = uint32_t(c.i[1]), z = uint32_t(c.i[2]);
    const uint8_t* args = c.n == 1 ? guest_bytes(c.a[0]) : nullptr;  // indirect: {x, y, z}
    if (args) {
        flush_compute_barrier(cb);
        frame_guest_read(args, 12);  // deferred write-backs over the arguments land first (nvn_frames.cpp)
    }
    if (c.n == 1 && !args) return;
    // Written by an earlier dispatch of this submit: only the GPU knows them (vkCmdDispatchIndirect, below).
    bool gpu_args = args && !written_separate() && written_overlaps(args, 12);
    if (args && !gpu_args) std::memcpy(&x, args, 4), std::memcpy(&y, args + 4, 4), std::memcpy(&z, args + 8, 4);
    if (!gpu_args && (!x || !y || !z)) return;
    trace_compute_once(cs, x, y, z);  // 0, 0, 0 for GPU arguments
    trace_nan_dispatch(cs);
    static thread_local std::vector<const ShaderInfo*> stages(1);
    static thread_local const ShaderInfo* s_last_cs = nullptr;
    static thread_local const ProgramLayout* s_last_cs_layout = nullptr;
    static thread_local VkPipeline s_last_cs_pipe = VK_NULL_HANDLE;
    stages[0] = cs;
    if (cs != s_last_cs || !s_last_cs_layout || !s_last_cs_pipe) {
        s_last_cs = cs;
        s_last_cs_layout = &program_layout(stages);
        s_last_cs_pipe = compute_pipeline(cs, *s_last_cs_layout);
    }
    const ProgramLayout& layout = *s_last_cs_layout;
    VkPipeline pipeline = s_last_cs_pipe;
    if (!pipeline) return;
    pass_end_only(cb, 2);
    uint32_t gathered = gather_textures(stages);
    if (gathered & kSampledPending) clears_flush_reason(2), clears_flush(cb);
    build_sets(cb, stages, layout);
    if (pipeline != g_last_compute_pipeline) {
        p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        g_last_compute_pipeline = pipeline;
    }
    bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout);
    if (gpu_profile_on()) gpu_profile_mark(cb, "compute " + cs->hash);
    flush_compute_barrier(cb);
    uint64_t cs_tag = 0;
    if (gpu_busy_on() && cs->hash.size() >= 8) {
        for (int k = 0; k < 8; k++) {
            const char ch = cs->hash[k];
            uint64_t nib = (ch >= '0' && ch <= '9') ? uint64_t(ch - '0')
                           : (ch >= 'a' && ch <= 'f') ? uint64_t(10 + ch - 'a')
                           : (ch >= 'A' && ch <= 'F') ? uint64_t(10 + ch - 'A')
                                                      : 0ull;
            cs_tag = (cs_tag << 4) | nib;
        }
        gpu_busy_compute_begin(cb, cs_tag);
    }
    if (!gpu_args || !written_indirect(cb, args)) p_vkCmdDispatch(cb, x, y, z);
    if (gpu_busy_on() && cs_tag) gpu_busy_compute_end(cb);
    if (gpu_profile_on()) gpu_profile_mark(cb, "outside passes (clears, uploads, copies)");

    // Defer compute barrier until vertex/graphics consumption, read-after-write, or transfer.
    g_compute_barrier_pending = true;
    g_stats.dispatches++;
    g_draw_prof.dispatch += draw_fast_ticks() - t_disp0;
}

void vertex_read_barrier(VkCommandBuffer cb, const ShaderInfo* vs) {
    if (!g_vertex_pending || !vs) return;
    bool reads = false;
    const TexBindings& t_bindings = g_textures.active_bindings();
    const std::vector<ResolvedTexture>& t_resolved = g_textures.active_resolved();
    for (size_t k = 0; k < t_bindings.size() && !reads; k++) {
        if (t_bindings[k].first != vs) break;
        if (t_bindings[k].second->type == DescriptorType::UniformTexelBuffer) continue;
        if (k < t_resolved.size() && t_resolved[k].texture) {
            GpuImage* img = t_resolved[k].gpu_image
                                ? t_resolved[k].gpu_image
                                : (t_resolved[k].object ? nullptr : image_of(t_resolved[k].texture));
            if (img) reads = img->rendered && img->rendered_at > g_vertex_visible_at;
        }
    }
    if (!reads) return;
    draw_end_rendering(cb, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    g_vertex_pending = false, g_vertex_barriers++, g_vertex_visible_at = g_pass_serial;
}

}  // namespace

// NX_SHADOWS=0 (the launcher's "Sombras: desactivadas"): no draws into shadow maps, the square depth-only targets of
// 512 or more (P5R: 2048 and 1024, D32). Their clears stay: the maps say "lit" everywhere.
bool shadow_draw_skipped(const Targets& t) {
    static const bool s_shadows_off = [] {
        const char* e = std::getenv("NX_SHADOWS");
        return e && e[0] == '0';
    }();
    if (!s_shadows_off) return false;
    if (depth_only(t)) {
        const GpuImage* d = image_of(t.depth);
        return d && d->width == d->height && (d->width >= 256 || d->shadow) && !(d->aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
    }
    // FE3H renders VSM/ESM shadow maps into a square R32F (0xa) color target + D32F depth (e.g. 1024x1024 / 2048x2048).
    if (t.color_count == 1 && t.colors[0] && t.depth) {
        if (const Texture* ct = get<Texture>(t.colors[0])) {
            if (ct->format == 0xa && ct->width == ct->height && ct->width >= 512) return true;
        }
    }
    return false;
}

// NX_DISABLE_BLOOM=1 (the launcher's "Post-procesado: desactivado"): no draws into bloom/blur mip chains.
bool bloom_draw_skipped(const Targets& t) {
    static const bool s_bloom_disabled = [] {
        const char* e = std::getenv("NX_DISABLE_BLOOM");
        return e && (e[0] == '1' || std::strcmp(e, "true") == 0);
    }();
    if (!s_bloom_disabled) return false;
    if (t.color_count > 0 && t.views.level[0] > 0) return true;
    if (t.color_count == 1 && t.colors[0]) {
        if (const Texture* ct = get<Texture>(t.colors[0])) {
            if ((ct->format == 0x3f || ct->format == 0x29) && ct->width <= 482 && ct->height <= 272) return true;
        }
    }
    return false;
}

uint64_t current_pass_serial() { return g_pass_serial; }
uint32_t current_pass_written() { return g_pass_written; }

namespace {

// Live experiments while playing (debugging HUD glitches without a restart): a file named live_flags in the data
// folder holds words, read about once a second while it exists (removing it turns them off). ui_always: draws into a
// 1280x720 or larger RGBA8 target that test depth use ALWAYS (draw order alone, as if no depth buffer).
// ui_nowrite: those draws do not write depth. For those draws with plain alpha blending (SRC_ALPHA, ONE_MINUS_SRC_ALPHA
// for colour and alpha), the alpha they leave: ui_rgb keeps the target's (no alpha write), ui_amax the larger of the
// two, ui_aone ONE, ONE_MINUS_SRC_ALPHA (the battle portrait's specks, PROGRESO 67).
enum : uint32_t {
    kLiveUiAlways = 1, kLiveUiNoWrite = 2, kLiveUiRgb = 4, kLiveUiAmax = 8, kLiveUiAone = 16,
    kLiveRpNoLoad = 32, kLiveRpNoStore = 64, kLiveRpSplit = 256,  // exp_render_pass
    kLiveNoWb = 512,  // exp_no_write_backs
    kLiveClearsWhy = 128,  // clears_why: the targets of a pending clear and of what flushed it (nvn_clears.cpp)
};

uint32_t live_flags() {
    static const uint32_t s_live_env_flags = [] {
        uint32_t ef = 0;
        if (const char* e = std::getenv("NX_UI_ALWAYS"); e && e[0] == '1') ef |= kLiveUiAlways;
        if (const char* e = std::getenv("NX_UI_NOWRITE"); e && e[0] == '1') ef |= kLiveUiNoWrite;
        if (const char* e = std::getenv("NX_UI_RGB"); e && e[0] == '1') ef |= kLiveUiRgb;
        if (const char* e = std::getenv("NX_UI_AMAX"); e && e[0] == '1') ef |= kLiveUiAmax;
        if (const char* e = std::getenv("NX_UI_AONE"); e && e[0] == '1') ef |= kLiveUiAone;
        return ef;
    }();
    static uint64_t next_check = 0;
    static uint32_t flags = 0;
    const uint64_t f = g_frame.load();
    if (f < next_check) return flags;
    next_check = f + 30;
    uint32_t now = 0;
    if (FILE* file = plat::kDiagnostics ? plat::fopen_utf8(plat::data_root() + "/live_flags", "rb") : nullptr) {
        char words[256] = {};
        std::fread(words, 1, sizeof words - 1, file);
        std::fclose(file);
        if (std::strstr(words, "ui_always")) now |= kLiveUiAlways;
        if (std::strstr(words, "ui_nowrite")) now |= kLiveUiNoWrite;
        if (std::strstr(words, "ui_rgb")) now |= kLiveUiRgb;
        if (std::strstr(words, "ui_amax")) now |= kLiveUiAmax;
        if (std::strstr(words, "ui_aone")) now |= kLiveUiAone;
        if (std::strstr(words, "rp_noload")) now |= kLiveRpNoLoad;
        if (std::strstr(words, "rp_nostore")) now |= kLiveRpNoStore;
        if (std::strstr(words, "rp_split")) now |= kLiveRpSplit;
        if (std::strstr(words, "no_wb")) now |= kLiveNoWb;
        if (std::strstr(words, "clears_why")) now |= kLiveClearsWhy;
    }
    now |= s_live_env_flags;
    if (now != flags) log("live_flags: %x (was %x) at frame %llu", now, flags, (unsigned long long)f);
    flags = now;
    return flags;
}

}  // namespace

bool live_clears_why() { return live_flags() & kLiveClearsWhy; }

bool exp_no_write_backs() {
    static const bool s_exp_no_wb_env = [] {
        const char* e = std::getenv("NX_EXP_NO_WB");
        return e && e[0] != '0';
    }();
    return s_exp_no_wb_env || (live_flags() & kLiveNoWb);
}

int exp_render_pass() {
    static const int s_exp_rp_env = [] {
        const char* e = std::getenv("NX_EXP_RP");
        if (!e) return 0;
        return (std::strstr(e, "noload") ? 1 : 0) | (std::strstr(e, "nostore") ? 2 : 0) | (std::strstr(e, "split") ? 4 : 0);
    }();
    const uint32_t live = live_flags();
    return s_exp_rp_env | (live & kLiveRpNoLoad ? 1 : 0) | (live & kLiveRpNoStore ? 2 : 0) | (live & kLiveRpSplit ? 4 : 0);
}

namespace {

// NX_RESTART_STATS=1: per NVN primitive mode, the indexed draws made while restart is on, how many hold the restart
// index, and of those how many have 32-bit indices (Vulkan would not restart at NVN's 0xFFFF there). Every 600 frames.
// NX_FRAME_DRAWS=1: one line per frame, its depth-tested draws (the 3D) and their vertex shaders' hash
// sum, with the monotonic time (logcat's clock on Android), to line a screen recording up with what the game
// submitted: the Yongen-Jaya pop-ins are ~80 draws the game stops sending (PROGRESO 68).
void frame_draws(const ShaderInfo* vs, uint64_t count) {
    static const bool s_frame_draws_on = std::getenv("NX_FRAME_DRAWS") != nullptr;
    if (!s_frame_draws_on) return;
    static uint64_t frame = 0, draws = 0, verts = 0, sum = 0;
    const uint64_t f = g_frame.load();
    if (f != frame) {
        if (draws) log("frame draws: %llu at %.3f s: %llu 3D draws, %llu indices, vs sum %016llx", (unsigned long long)frame,
                       double(plat::monotonic_ns()) / 1e9, (unsigned long long)draws, (unsigned long long)verts,
                       (unsigned long long)sum);
        frame = f, draws = verts = sum = 0;
    }
    if (!g_state.depth.depth_test) return;
    draws++, verts += count;
    sum += std::strtoull(vs->hash.substr(0, 16).c_str(), nullptr, 16);
}

void restart_stats(uint32_t mode, const Cmd& c) {
    static const bool s_restart_stats_on = std::getenv("NX_RESTART_STATS") != nullptr;
    if (!s_restart_stats_on) return;
    static uint64_t draws[16] = {}, with[16] = {}, wide[16] = {}, logged = 0;
    const uint32_t m = mode & 15, count = uint32_t(c.i[0]), size = index_size(c.mask);
    draws[m]++;
    if (const uint8_t* p = guest_bytes(c.a[0])) {
        bool found = false;
        for (uint32_t k = 0; k < count && !found; k++) {
            uint32_t v = size == 1 ? p[k] : size == 2 ? reinterpret_cast<const uint16_t*>(p)[k] : reinterpret_cast<const uint32_t*>(p)[k];
            found = v == g_state.restart_index;
        }
        if (found) with[m]++, wide[m] += size == 4;
    }
    const uint64_t f = g_frame.load();
    if (f >= logged + 600) {
        logged = f;
        std::string s;
        for (uint32_t k = 0; k < 16; k++)
            if (draws[k]) s += " mode " + std::to_string(k) + ": " + std::to_string(draws[k]) + " (" + std::to_string(with[k]) +
                               " with restart, " + std::to_string(wide[k]) + " of them 32-bit)";
        log("nvn: restart stats, index %#x:%s", g_state.restart_index, s.c_str());
    }
}

// Pitch-linear render targets (a texture with a stride) are read by the CPU in place: P5R draws a depth pyramid
// (R32F, 480x270 down to 15x9, flags 0x44) that nothing samples, and its occlusion culling reads it from guest memory
// (main+fdd6e0); with only the Vulkan image written, the CPU read stale bytes (zeros, another picture's texels) as
// depths, took far buildings for hidden and left them out for whole seconds (the Yongen-Jaya pop-ins, PROGRESO 72).
// The images drawn into in a submit are copied to the upload buffer at its end and written to guest memory once it
// completed, with the other write-backs. NX_LINEAR_WRITE_BACK=0: not (as before).
std::vector<uint64_t> g_linear_targets;  // this submit's (NVNtexture*), drawn into
std::vector<WriteBack> g_late_write_backs;  // their copies: applied when the submit retires, never waited for
uint64_t g_linear_copies = 0;

bool linear_write_back_on() {
    static const bool s_linear_write_back_on = !(std::getenv("NX_LINEAR_WRITE_BACK") && std::getenv("NX_LINEAR_WRITE_BACK")[0] == '0');
    return s_linear_write_back_on;
}

std::atomic<bool> g_linear_paused{false};  // linear_write_back_pause: the game says nobody reads them now

void note_linear_target(uint64_t texture) {
    if (!texture || !linear_write_back_on() || g_linear_paused.load(std::memory_order_relaxed)) return;
    const Texture* tx = get<Texture>(texture);
    if (!tx || !tx->stride || !tx->memory) return;
    if (std::find(g_linear_targets.begin(), g_linear_targets.end(), texture) == g_linear_targets.end())
        g_linear_targets.push_back(texture);
}

// Runtime configurations initialized lazily on first submit (after android_main / game::renderer_start)
struct SnapFsBeforeConfig {
    std::string str;
    uint64_t from = 0;
    bool active = false;
};
struct UwTraceConfig {
    const char* env = nullptr;
    uint64_t from = 0;
    uint64_t count = 0;
    bool active = false;
};
struct SnapFsConfig {
    std::string str;
    uint64_t from = 0;
    int max = 8;
    bool active = false;
};
struct DumpFsConfig {
    std::string str;
    uint64_t from = 0;
    bool any = false;
    bool active = false;
};

static bool s_draw_env_initialized = false;
static SnapFsBeforeConfig s_snap_fs_before;
static int s_snap_fs_before_taken = 0;
static const char* s_dump_draw_textures_env = nullptr;
static int s_dump_draw_textures_done = 0;
static bool s_dump_draw_textures_said = false;
static bool s_targets_memcmp = false;
static int s_keep_hud_alpha = 0;
static bool s_prim_restart_on = true;
static bool s_uw_cam_patch = true;
static bool s_uw_ui_learn = false;
static UwTraceConfig s_uw_trace;
static int s_exp3d = 0;
static SnapFsConfig s_snap_fs;
static int s_snap_fs_count = 0;
static uint64_t s_dump_target = 0;
static DumpFsConfig s_dump_fs;

void init_draw_env_once() {
    if (__builtin_expect(s_draw_env_initialized, 1)) return;
    s_draw_env_initialized = true;
    if (const char* e = std::getenv("NX_SNAP_FS_BEFORE"); e && e[0]) {
        s_snap_fs_before.str = e;
        size_t at = s_snap_fs_before.str.find('@');
        s_snap_fs_before.from = (at != std::string::npos) ? std::strtoull(s_snap_fs_before.str.c_str() + at + 1, nullptr, 10) : 0;
        s_snap_fs_before.active = true;
    }
    s_dump_draw_textures_env = std::getenv("NX_DUMP_DRAW_TEXTURES");
    s_targets_memcmp = std::getenv("NX_TARGETS_MEMCMP") != nullptr;
    if (const char* keep_env = std::getenv("NX_HUD_KEEP_ALPHA")) {
        s_keep_hud_alpha = keep_env[0] == '1' ? 1 : keep_env[0] == 'a' ? 2 : 0;
    } else {
        s_keep_hud_alpha = 0;
    }
    s_prim_restart_on = !(std::getenv("NX_PRIM_RESTART") && std::getenv("NX_PRIM_RESTART")[0] == '0');
    s_uw_cam_patch = !(std::getenv("NX_UW_CAMERA") && std::getenv("NX_UW_CAMERA")[0] == '0');
    if (const char* e = std::getenv("NX_UW_UI")) {
        s_uw_ui_learn = std::strcmp(e, "learn") == 0;
    }
    s_uw_trace.env = std::getenv("NX_UW_TRACE");
    if (s_uw_trace.env && std::sscanf(s_uw_trace.env, "%lu:%lu", &s_uw_trace.from, &s_uw_trace.count) == 2) {
        s_uw_trace.active = true;
    }
    if (const char* e = std::getenv("NX_EXP_3D")) {
        s_exp3d = std::strcmp(e, "scissor") == 0 ? 1 : std::strcmp(e, "tri") == 0 ? 2 : std::strcmp(e, "small") == 0 ? 3 : 0;
    }
    if (const char* e = std::getenv("NX_SNAP_FS"); e && e[0]) {
        s_snap_fs.str = e;
        size_t at = s_snap_fs.str.find('@');
        s_snap_fs.from = (at != std::string::npos) ? std::strtoull(s_snap_fs.str.c_str() + at + 1, nullptr, 10) : 0;
        const char* me = std::getenv("NX_SNAP_FS_MAX");
        s_snap_fs.max = me ? std::atoi(me) : 8;
        s_snap_fs.active = true;
    }
    if (const char* e = std::getenv("NX_DUMP_ON_TARGET")) {
        s_dump_target = std::strtoull(e, nullptr, 16);
    }
    if (const char* e = std::getenv("NX_DUMP_ON_FS"); e && e[0]) {
        s_dump_fs.str = e;
        const char* fe = std::getenv("NX_DUMP_FROM");
        s_dump_fs.from = fe ? std::strtoull(fe, nullptr, 10) : 0;
        s_dump_fs.any = std::getenv("NX_DUMP_ANY") != nullptr;
        s_dump_fs.active = true;
    }
}

// Replay state cached for draw() (under gpu_lock())
static uint64_t s_cached_pv = UINT64_MAX, s_cached_pf = UINT64_MAX;
static std::vector<const ShaderInfo*> s_combined_shaders;
static const std::vector<const ShaderInfo*>* s_cached_shaders = nullptr;
static const ShaderInfo* s_cached_vs = nullptr;
static const ShaderInfo* s_cached_fs = nullptr;
static const ProgramLayout* s_cached_layout = nullptr;
static std::vector<const ShaderInfo*> s_swapped_shaders;

static uint64_t s_cached_target_c0 = UINT64_MAX, s_cached_target_depth = UINT64_MAX;
static uint32_t s_cached_target_color_count = UINT32_MAX;
static bool s_cached_uw_wide = false;
static bool s_cached_hud_target = false;
static bool s_cached_shadow_target = false;
static bool s_cached_shadow_up_target = false;
static bool s_cached_low_3d_target = false;
static bool s_cached_half_rt_target = false;
static bool s_cached_c0_is_1280_bgra8 = false;
static bool s_cached_c0_is_bgra8_rt = false;
static bool s_cached_c0_is_rgba8_screen_ui = false;
static VkFormat s_cached_color_formats[8] = {};
static uint32_t s_cached_ufloat_colors = 0;
static uint32_t s_cached_int_colors = 0;
static VkFormat s_cached_depth_format = VK_FORMAT_UNDEFINED;
static uint64_t s_cached_formats_hash = 0;
static Targets s_cached_format_targets{};
static bool s_cached_formats_valid = false;
static bool s_pass_fresh_bake = false;

struct ProgPairCacheSlot {
    uint64_t pv = UINT64_MAX, pf = UINT64_MAX;
    uint64_t prog_gen = 0;
    std::vector<const ShaderInfo*> shaders;
    const ShaderInfo* vs = nullptr;
    const ShaderInfo* fs = nullptr;
    const ProgramLayout* layout = nullptr;
};
constexpr size_t kProgPairBuckets = 256;
static ProgPairCacheSlot s_prog_pair_cache[kProgPairBuckets][2];
static uint32_t s_pass_targets_ver = 0;
static uint32_t s_format_targets_ver = 0;
struct MruEntry {
    PipelineKey key;
    VkPipelineLayout layout;
    VkPipeline pipeline;
};
static constexpr size_t kMruSize = 8;
static MruEntry s_mru_cache[kMruSize]{};
static uint8_t s_mru_order[kMruSize] = {0, 1, 2, 3, 4, 5, 6, 7};
static size_t s_mru_count = 0;

bool live_ui_draw(const Targets& t) {
    if (t.color_count && t.colors[0] == s_cached_target_c0) {
        return s_cached_c0_is_1280_bgra8 && t.depth && g_state.depth.depth_test;
    }
    const Texture* t0 = t.color_count && t.colors[0] ? get<Texture>(t.colors[0]) : nullptr;
    return t0 && t0->width >= 1280 && t0->format == 0x25 && t.depth && g_state.depth.depth_test;
}

inline bool effective_primitive_restart(uint32_t mode, bool indexed) {
    const bool strip = mode == 3 || mode == 5 || mode == 6, list = mode == 0 || mode == 1 || mode == 4;
    return s_prim_restart_on && indexed && g_state.restart && (strip || (list && vk_list_restart()));
}

inline void effective_draw_state_overrides(const Targets& t, bool tex_empty, BlendTarget (&out_blend)[8],
                                           ChannelMaskInfo& out_mask, DepthStencilInfo& out_depth) {
    std::copy_n(g_state.blend, 8, out_blend);
    out_mask = g_state.mask;
    for (uint32_t k = 0; k < 8; k++) out_mask.mask[k] &= 0xF;
    out_depth = g_state.depth;
    const bool ui = live_ui_draw(t);
    static const bool s_is_p5r = std::strcmp(nx::game::kInfo.id, "p5r") == 0;
    if (s_is_p5r && ui && out_depth.depth_func == 3 && !out_depth.depth_write) out_depth.depth_func = 0x83;
    if (s_is_p5r && s_keep_hud_alpha && g_state.color.blend_enable[0] && (out_mask.mask[0] & 0xF) == 0xF && ui &&
        (s_keep_hud_alpha == 2 || !tex_empty)) {
        const BlendTarget& b = out_blend[0];
        if (b.src_rgb == 5 && b.dst_rgb == 6 && b.src_a == 5 && b.dst_a == 6 && b.eq_rgb <= 1 && b.eq_a <= 1)
            out_mask.mask[0] &= 7;
    }
    if (const uint32_t live = live_flags(); live && ui) {
        if (live & kLiveUiAlways) out_depth.depth_func = 8;  // NVN ALWAYS
        if (live & kLiveUiNoWrite) out_depth.depth_write = 0;
        if (live & kLiveUiRgb) out_mask.mask[0] &= 7;
        BlendTarget& b = out_blend[0];
        if (g_state.color.blend_enable[0] && b.src_rgb == 5 && b.dst_rgb == 6 && b.src_a == 5 && b.dst_a == 6) {
            if (live & kLiveUiAmax) b.eq_a = 5;  // NVN MAX
            if (live & kLiveUiAone) b.src_a = 2;  // NVN ONE
        }
    }
}

void set_dynamic(VkCommandBuffer cb, const VkViewport& vp, const VkRect2D& sc, const Targets& t, uint32_t mode,
                 bool indexed, bool tex_empty) {
    Bound& b = g_bound;
    const State& s = g_state;
    const DynamicStateCaps& dc = vk_dynamic_caps();
    const uint32_t cnt = std::min<uint32_t>(t.color_count, 8);
    const bool ui_draw = live_ui_draw(t);
    bool all = !b.has_dynamic;
    if (!all && !live_flags() && !s_keep_hud_alpha && !s_exp3d &&
        b.dynamic_version == replay::g_dynamic_state_version &&
        b.last_mode == mode && b.last_indexed == indexed && b.last_tex_empty == tex_empty &&
        b.last_ui_draw == ui_draw &&
        b.last_depth_format == s_cached_depth_format && b.last_color_count == cnt &&
        b.last_ufloat_colors == s_cached_ufloat_colors &&
        b.last_int_colors == s_cached_int_colors &&
        same_bytes(b.viewport, vp) && same_bytes(b.scissor, sc)) {
        return;
    }
    b.has_dynamic = true;
    b.dynamic_version = replay::g_dynamic_state_version;
    b.last_mode = mode;
    b.last_indexed = indexed;
    b.last_tex_empty = tex_empty;
    b.last_ui_draw = ui_draw;
    b.last_uw_wide = g_uw_wide;
    b.last_hud_target = g_hud_target;
    b.last_shadow_target = g_shadow_target;
    b.last_shadow_up_target = g_shadow_up_target;
    b.last_low_3d_target = g_low_3d_target;
    b.last_half_rt_target = g_half_rt_target;
    b.last_depth_format = s_cached_depth_format;
    b.last_color_count = cnt;
    b.last_ufloat_colors = s_cached_ufloat_colors;
    b.last_int_colors = s_cached_int_colors;
    b.last_pass_extent = g_pass_extent;
    auto differs = [&](bool d) { return (all || d) ? (g_state_set++, true) : (g_state_kept++, false); };

    if (differs(!same_bytes(b.viewport, vp))) p_vkCmdSetViewport(cb, 0, 1, &vp), b.viewport = vp;
    if (differs(!same_bytes(b.scissor, sc))) p_vkCmdSetScissor(cb, 0, 1, &sc), b.scissor = sc;
    if (differs(std::memcmp(b.blend, s.blend_color, sizeof b.blend) != 0))
        p_vkCmdSetBlendConstants(cb, s.blend_color), std::memcpy(b.blend, s.blend_color, sizeof b.blend);
    uint32_t stencil[6] = {s.stencil_ref[0],          s.stencil_ref[1],
                           s.stencil_compare_mask[0], s.stencil_compare_mask[1],
                           s.stencil_write_mask[0],   s.stencil_write_mask[1]};
    if (differs(std::memcmp(b.stencil, stencil, sizeof stencil) != 0))
        stencil_dynamic(cb), std::memcpy(b.stencil, stencil, sizeof stencil);

    const DepthStencilInfo& ds = s.depth;
    DepthStencilInfo eff_depth = ds;
    BlendTarget eff_blend[8];
    ChannelMaskInfo eff_mask;
    const bool need_blend_override = (cnt > 0 && (dc.color_blend_equation || dc.color_write_mask));
    if (need_blend_override) {
        effective_draw_state_overrides(t, tex_empty, eff_blend, eff_mask, eff_depth);
    } else if (live_ui_draw(t)) {
        if (eff_depth.depth_func == 3 && !eff_depth.depth_write) eff_depth.depth_func = 0x83;
        if (const uint32_t live = live_flags()) {
            if (live & kLiveUiAlways) eff_depth.depth_func = 8;
            if (live & kLiveUiNoWrite) eff_depth.depth_write = 0;
        }
    }

    uint32_t bias[4];
    std::memcpy(bias + 0, &s.bias_factor, 4);
    std::memcpy(bias + 1, &s.bias_units, 4);
    std::memcpy(bias + 2, &s.bias_clamp, 4);
    bool slack = eff_depth.depth_test && equal_slack_pass(eff_depth);
    bias[3] = slack;
    if (differs(std::memcmp(b.bias, bias, sizeof bias) != 0))
        depth_bias_dynamic(cb, slack), std::memcpy(b.bias, bias, sizeof bias);  // (nvn_raster.cpp)

    if (dc.cull_mode) {
        const VkCullModeFlags cm = vk_cull(s.polygon.cull);
        if (differs(b.cull_mode != cm)) dc.set_cull_mode(cb, cm), b.cull_mode = cm;
    }
    if (dc.front_face) {
        const VkFrontFace ff = vk_front_face(s.polygon.front);
        if (differs(b.front_face != ff)) dc.set_front_face(cb, ff), b.front_face = ff;
    }
    if (dc.primitive_topology) {
        const VkPrimitiveTopology top = vk_topology(mode);
        if (differs(b.topology != top)) dc.set_primitive_topology(cb, top), b.topology = top;
    }
    const bool has_depth = s_cached_depth_format != VK_FORMAT_UNDEFINED;
    if (dc.depth_test_enable) {
        const VkBool32 dt = (has_depth && eff_depth.depth_test) ? VK_TRUE : VK_FALSE;
        if (differs(b.depth_test != dt)) dc.set_depth_test_enable(cb, dt), b.depth_test = dt;
    }
    if (dc.depth_write_enable) {
        const VkBool32 dw = (has_depth && eff_depth.depth_write) ? VK_TRUE : VK_FALSE;
        if (differs(b.depth_write != dw)) dc.set_depth_write_enable(cb, dw), b.depth_write = dw;
    }
    if (dc.depth_compare_op) {
        const VkCompareOp op = effective_depth_compare_op(eff_depth);
        if (differs(b.depth_compare != op)) dc.set_depth_compare_op(cb, op), b.depth_compare = op;
    }
    if (dc.stencil_test_enable) {
        const VkBool32 st = (has_depth && eff_depth.stencil_test && !no_stencil_flag()) ? VK_TRUE : VK_FALSE;
        if (differs(b.stencil_test != st)) dc.set_stencil_test_enable(cb, st), b.stencil_test = st;
    }
    if (dc.stencil_op) {
        VkStencilOpState faces[2];
        effective_stencil_ops(eff_depth, s.polygon.cull, faces);
        auto same_op = [](const VkStencilOpState& x, const VkStencilOpState& y) {
            return x.failOp == y.failOp && x.passOp == y.passOp && x.depthFailOp == y.depthFailOp &&
                   x.compareOp == y.compareOp;
        };
        if (differs(!same_op(b.stencil_ops[0], faces[0]) || !same_op(b.stencil_ops[1], faces[1]))) {
            if (same_op(faces[0], faces[1])) {
                dc.set_stencil_op(cb, VK_STENCIL_FACE_FRONT_AND_BACK, faces[0].failOp, faces[0].passOp,
                                  faces[0].depthFailOp, faces[0].compareOp);
            } else {
                dc.set_stencil_op(cb, VK_STENCIL_FACE_FRONT_BIT, faces[0].failOp, faces[0].passOp,
                                  faces[0].depthFailOp, faces[0].compareOp);
                dc.set_stencil_op(cb, VK_STENCIL_FACE_BACK_BIT, faces[1].failOp, faces[1].passOp,
                                  faces[1].depthFailOp, faces[1].compareOp);
            }
            b.stencil_ops[0] = faces[0];
            b.stencil_ops[1] = faces[1];
        }
    }
    if (dc.depth_bias_enable) {
        const VkBool32 dbe = effective_depth_bias_enable(s.polygon, eff_depth) ? VK_TRUE : VK_FALSE;
        if (differs(b.depth_bias_enable != dbe)) dc.set_depth_bias_enable(cb, dbe), b.depth_bias_enable = dbe;
    }
    if (dc.primitive_restart_enable) {
        const VkBool32 pre = effective_primitive_restart(mode, indexed) ? VK_TRUE : VK_FALSE;
        if (differs(b.primitive_restart != pre)) dc.set_primitive_restart_enable(cb, pre), b.primitive_restart = pre;
    }
    if (dc.rasterizer_discard_enable) {
        const VkBool32 rd = s.rasterizer_discard ? VK_TRUE : VK_FALSE;
        if (differs(b.rasterizer_discard != rd))
            dc.set_rasterizer_discard_enable(cb, rd), b.rasterizer_discard = rd;
    }
    if (dc.polygon_mode) {
        const uint32_t pm_raw = (!vk_features().fillModeNonSolid && s.polygon.mode != 2) ? 2u : s.polygon.mode;
        const VkPolygonMode pm = vk_polygon_mode(pm_raw);
        if (differs(b.polygon_mode != pm)) dc.set_polygon_mode(cb, pm), b.polygon_mode = pm;
    }
    if (dc.depth_clamp_enable) {
        const VkBool32 dclamp = (s.depth_clamp && vk_features().depthClamp) ? VK_TRUE : VK_FALSE;
        if (differs(b.depth_clamp_enable != dclamp)) dc.set_depth_clamp_enable(cb, dclamp), b.depth_clamp_enable = dclamp;
    }
    if (dc.alpha_to_coverage_enable) {
        const VkBool32 a2c = (s.alpha_to_coverage && !no_a2c_flag()) ? VK_TRUE : VK_FALSE;
        if (differs(b.alpha_to_coverage_enable != a2c))
            dc.set_alpha_to_coverage_enable(cb, a2c), b.alpha_to_coverage_enable = a2c;
    }
    if (cnt > 0) {
        if (dc.color_blend_enable) {
            VkBool32 en[8];
            for (uint32_t k = 0; k < cnt; k++)
                en[k] = (s.color.blend_enable[k] && !(s_cached_int_colors >> k & 1)) ? VK_TRUE : VK_FALSE;
            if (differs(b.blend_enable_count != cnt || std::memcmp(b.blend_enable, en, cnt * sizeof(VkBool32)) != 0)) {
                dc.set_color_blend_enable(cb, 0, cnt, en);
                std::memcpy(b.blend_enable, en, cnt * sizeof(VkBool32));
                b.blend_enable_count = cnt;
            }
        }
        if (dc.color_blend_equation) {
            VkColorBlendEquationEXT eq[8];
            bool changed = (b.blend_eq_count != cnt);
            for (uint32_t k = 0; k < cnt; k++) {
                const bool ufloat = (s_cached_ufloat_colors >> k & 1) && !ufloat_raw();
                eq[k] = vk_blend_equation(eff_blend[k], ufloat);
                if (!changed) {
                    const VkColorBlendEquationEXT& prev = b.blend_eq[k];
                    changed = prev.srcColorBlendFactor != eq[k].srcColorBlendFactor ||
                              prev.dstColorBlendFactor != eq[k].dstColorBlendFactor ||
                              prev.colorBlendOp != eq[k].colorBlendOp ||
                              prev.srcAlphaBlendFactor != eq[k].srcAlphaBlendFactor ||
                              prev.dstAlphaBlendFactor != eq[k].dstAlphaBlendFactor ||
                              prev.alphaBlendOp != eq[k].alphaBlendOp;
                }
            }
            if (differs(changed)) {
                dc.set_color_blend_equation(cb, 0, cnt, eq);
                std::memcpy(b.blend_eq, eq, cnt * sizeof(VkColorBlendEquationEXT));
                b.blend_eq_count = cnt;
            }
        }
        if (dc.color_write_mask) {
            VkColorComponentFlags masks[8];
            for (uint32_t k = 0; k < cnt; k++) masks[k] = eff_mask.mask[k] & 0xF;
            if (differs(b.write_mask_count != cnt ||
                        std::memcmp(b.write_mask, masks, cnt * sizeof(VkColorComponentFlags)) != 0)) {
                dc.set_color_write_mask(cb, 0, cnt, masks);
                std::memcpy(b.write_mask, masks, cnt * sizeof(VkColorComponentFlags));
                b.write_mask_count = cnt;
            }
        }
    }
}

bool draw(VkCommandBuffer cb, const Targets& t, uint32_t mode, bool indexed, const Cmd& c) {
    const uint64_t t_draw0 = draw_fast_ticks();
    g_stats.total++;
    auto skip_draw = [&]() -> bool {
        g_draw_prof.occl_skip += draw_fast_ticks() - t_draw0;
        return false;
    };
    // A draw hidden by CPU occlusion culling still marks its textures as sampled (gather_textures below): kept
    // textures nothing sampled for 2 s are released and their slots sample the dummy (black buildings when they
    // came back into view). Everything else about the draw is skipped.
    bool hidden_touch = false;
    if (!g_state.render_enable) {
        if (!occlusion_cpu_culling()) return skip_draw();
        hidden_touch = true;
    }
    if (!g_state.rasterizer_discard) {
        if (occlusion_object_skipped() && !g_state.depth.depth_write && !g_state.depth.stencil_test) {
            bool writes_color = false;
            for (uint32_t k = 0; k < t.color_count; k++) {
                if (t.colors[k] && (g_state.mask.mask[k] & 0xF)) {
                    writes_color = true;
                    break;
                }
            }
            if (!writes_color) return skip_draw();
        }
        if (shadow_draw_skipped(t)) return skip_draw();
        if (bloom_draw_skipped(t)) return skip_draw();
    }

    const uint64_t cur_pv = g_state.stage_programs[0];
    const uint64_t cur_pf = g_state.stage_programs[1];
    const uint64_t cur_pgen = program_generation();
    static uint64_t s_cached_pgen = 0;
    const std::vector<const ShaderInfo*>* shaders = nullptr;
    const ShaderInfo* vs = nullptr;
    const ShaderInfo* fs = nullptr;
    const ProgramLayout* layout_ptr = nullptr;

    if (cur_pv == s_cached_pv && cur_pf == s_cached_pf && cur_pgen == s_cached_pgen && s_cached_shaders) {
        shaders = s_cached_shaders;
        vs = s_cached_vs;
        fs = s_cached_fs;
        layout_ptr = s_cached_layout;
    } else {
        const size_t pp_idx = (((cur_pv >> 4) ^ (cur_pv >> 13)) ^ ((cur_pf >> 3) ^ (cur_pf >> 11) * 0x9E3779B97F4A7C15ull)) & (kProgPairBuckets - 1);
        ProgPairCacheSlot* pp_ways = s_prog_pair_cache[pp_idx];
        ProgPairCacheSlot* hit_pp = nullptr;
        if (pp_ways[0].prog_gen == cur_pgen && pp_ways[0].pv == cur_pv && pp_ways[0].pf == cur_pf && !pp_ways[0].shaders.empty() && pp_ways[0].vs && pp_ways[0].layout) {
            hit_pp = &pp_ways[0];
        } else if (pp_ways[1].prog_gen == cur_pgen && pp_ways[1].pv == cur_pv && pp_ways[1].pf == cur_pf && !pp_ways[1].shaders.empty() && pp_ways[1].vs && pp_ways[1].layout) {
            hit_pp = &pp_ways[1];
        }
        if (hit_pp) {
            if (hidden_touch) {
                touch_hidden_textures(hit_pp->shaders);
                return skip_draw();
            }
            shaders = &hit_pp->shaders;
            vs = hit_pp->vs;
            fs = hit_pp->fs;
            layout_ptr = hit_pp->layout;
            s_cached_pv = cur_pv;
            s_cached_pf = cur_pf;
            s_cached_pgen = cur_pgen;
            s_cached_shaders = shaders;
            s_cached_vs = vs;
            s_cached_fs = fs;
            s_cached_layout = layout_ptr;
        } else {
            shaders = bound_graphics_shaders(s_combined_shaders);
            if (!shaders || shaders->empty()) {
                g_stats.no_program++;
                return skip_draw();
            }
            for (const ShaderInfo* s : *shaders) {
                if (s->stage == ShaderStage::Vertex) vs = s;
                if (s->stage == ShaderStage::Fragment) fs = s;
            }
            if (!vs) {
                g_stats.no_vertex++;
                return skip_draw();
            }
            if (hidden_touch) {
                touch_hidden_textures(*shaders);
                return skip_draw();
            }
            layout_ptr = &program_layout(*shaders);
            ProgPairCacheSlot& dst_pp = (pp_ways[0].prog_gen != cur_pgen) ? pp_ways[0]
                                      : (pp_ways[1].prog_gen != cur_pgen) ? pp_ways[1]
                                                                          : pp_ways[1];
            if (&dst_pp == &pp_ways[1] && pp_ways[0].prog_gen == cur_pgen) {
                pp_ways[1] = std::move(pp_ways[0]);
            }
            ProgPairCacheSlot& pp = pp_ways[0];
            pp.pv = cur_pv;
            pp.pf = cur_pf;
            pp.prog_gen = cur_pgen;
            pp.shaders = *shaders;
            pp.vs = vs;
            pp.fs = fs;
            pp.layout = layout_ptr;
            shaders = &pp.shaders;
            s_cached_pv = cur_pv;
            s_cached_pf = cur_pf;
            s_cached_pgen = cur_pgen;
            s_cached_shaders = shaders;
            s_cached_vs = vs;
            s_cached_fs = fs;
            s_cached_layout = layout_ptr;
        }
    }
    if (hidden_touch) {
        touch_hidden_textures(*shaders);
        return skip_draw();
    }
    const bool rdisc = g_state.rasterizer_discard;
    // Layered 6-face cubemap shadow maps (e.g. UE4 OnePassPointLightShadow 100x100x6 D32_SFLOAT) rely on a Geometry
    // Shader (stage 2, FCubeShadowDepthGS) to route geometry across all 6 faces. Because this VS+FS runtime does not
    // execute Geometry Shaders, running the draw without GS projects wrong geometry onto face 0 only, producing a
    // sharp single-face trapezoid artifact on point lights (e.g. Octopath II Boost glow). Flush/clear all 6 faces
    // to unshadowed 1.0 and skip the broken GS-less draw.
    if (!rdisc && depth_only(t) && t.depth && g_state.stage_programs[2] != 0 && t.views.layers[8] != 1) {
        if (GpuImage* dimg = image_of(t.depth);
            dimg && (dimg->view_type == VK_IMAGE_VIEW_TYPE_CUBE || dimg->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) &&
            dimg->layers >= 6) {
            if (clears_pending_image(dimg)) {
                pass_end_only(cb, 1);
                clears_flush_image(cb, t.depth);
            } else if (!dimg->rendered) {
                pass_end_only(cb, 1);
                transition(cb, *dimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkClearDepthStencilValue far_ds{1.0f, 0};
                VkImageSubresourceRange rng{dimg->aspect, 0, dimg->levels, 0, dimg->layers};
                p_vkCmdClearDepthStencilImage(cb, dimg->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far_ds, 1, &rng);
                transition(cb, *dimg, VK_IMAGE_LAYOUT_GENERAL);
                dimg->rendered = true;
                dimg->rendered_at = g_pass_serial;
            }
            static int s_cube_gs_logs = 0;
            if (s_cube_gs_logs++ < 4)
                log("nvn/vk: skipped GS-based cubemap shadow draw into %llx (%ux%u x %u layers; cleared lit)",
                    (unsigned long long)t.depth, dimg->width, dimg->height, dimg->layers);
            g_noise_skips++;
            return skip_draw();
        }
    }
    if (!rdisc && fs) {
        // FE3H clustered decal fragment shaders (ad74b727ceab93fd / 0cc690c14dd0ef57) fetch the 1016320x1
        // decal cluster grid (fp_t_tcb_28), which exceeds Mali's maxImageDimension2D (16384) and is always 0.
        // Every pixel hits OpKill before any output store, yet executing the draw breaks the 4-MRT G-buffer
        // pass twice (~51 MB/frame tile flush/reload) and runs 921k invocations of a 6,198-inst shader.
        static const bool skip_fe3h_cluster_decal = [] {
            if (const char* e = std::getenv("NX_FE3H_CLUSTER_CS"); e && e[0] == '1') return false;
            if (std::strcmp(game::kInfo.id, "fe3h") != 0) return false;
            VkPhysicalDeviceProperties props{};
            p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
            return props.limits.maxImageDimension2D < 65536u;
        }();
        if (skip_fe3h_cluster_decal &&
            (fs->hash == "ad74b727ceab93fd" || fs->hash == "0cc690c14dd0ef57")) {
            g_decal_skips++;
            return skip_draw();
        }
        // Octopath Traveler II Bokeh DoF scatter (da6a000883956a4f into 448x544 RGBA16F) costs 4.3-5.9 ms/frame
        // on Mali-G57 MC2 due to overlapping bokeh sprite overdraw, and DoF setup (67eb208b2972a791 into 448x252
        // RGBA16F) costs ~1.9 ms/frame and is ONLY consumed by da6a000883956a4f. With the scatter target cleared
        // to (0,0,0,0), UE4 BokehDOFRecombine (4fb59cf0f94a3608) sees alpha==0 and outputs exact sharp SceneColor +
        // SeparateTranslucency. Skipping both on Mali (unless GRAPHICS=high or NX_MALI_SKIP_BOKEH_DOF=0) saves
        // ~6-8 ms/frame and keeps HD-2D pixel-art sprites sharper.
        static const bool skip_octopath2_bokeh_dof = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_SKIP_BOKEH_DOF")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        if (skip_octopath2_bokeh_dof && fs->hash == "67eb208b2972a791" &&
            t.color_count == 1 && t.colors[0] && !t.depth) {
            g_noise_skips++;
            return skip_draw();
        }
        // Octopath Traveler II CRIWARE Mana YUV->RGBA video decode (91baff728533f9a6 / 1eee228c23fce9e3 into
        // 1280x720 RGBA8) runs 2x/frame (~6.1 ms/frame on Mali-G57 MC2) even on the New Game World Map when
        // neither target is sampled on screen. Render initial frames (500 ms grace) so the target always holds
        // a valid image, then skip while unsampled (>200 ms since last draw sampled it); resumes immediately
        // if any draw samples the target again.
        static const bool skip_unused_octopath2_yuv = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_SKIP_UNUSED_YUV")) return e[0] != '0';
            return true;
        }();
        if (skip_unused_octopath2_yuv && vs && vs->hash == "91baff728533f9a6" &&
            fs->hash == "1eee228c23fce9e3" && t.color_count == 1 && t.colors[0] && !t.depth) {
            if (GpuImage* img = image_of(t.colors[0]); img && img->rendered) {
                Texture* ct = get<Texture>(t.colors[0]);
                const uint64_t now_ns = submit_start_ns();
                const uint64_t last_ns = ct ? ct->last_sampled.load(std::memory_order_relaxed) : 0;
                if (now_ns > img->created_ns + 500'000'000ull &&
                    (!last_ns || (now_ns > last_ns && now_ns - last_ns > 200'000'000ull))) {
                    static int yuv_skip_logs = 0;
                    if (yuv_skip_logs++ < 4)
                        log("nvn/vk: skipped unsampled 1280x720 YUV decode (tgt=%llx)",
                            (unsigned long long)t.colors[0]);
                    g_noise_skips++;
                    return skip_draw();
                }
            }
        }
        // Octopath Traveler II Character Story Overlay fullscreen additive background shimmer quads
        // (341dfb00c26faa9d 10-tex + cb45f4dd48264b1d 16-tex = 26 tex fetches/px across 1280x720, ~8-9 ms on
        // Mali-G57 MC2). Isolated to the World Map character story preview overlay; UI text, portraits, and
        // borders stay intact. Set NX_MALI_SKIP_STORY_GLOW=0 or GRAPHICS=high to keep the background shimmer.
        static const bool skip_octopath2_story_glow = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_SKIP_STORY_GLOW")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        if (skip_octopath2_story_glow && vs && vs->hash == "2f4e7d5c1ddb9f55" &&
            (fs->hash == "341dfb00c26faa9d" || fs->hash == "cb45f4dd48264b1d" || fs->hash == "1b4c46628c1674ae") &&
            t.color_count == 1 && t.colors[0] && !t.depth) {
            g_noise_skips++;
            return skip_draw();
        }
        // Octopath Traveler II UE4 Slate BackgroundBlur (vs=a9576ebd04a9625d, fs=b0441d0fce76fc68 /
        // 60384f64612b9602 / 13a69e3625c5dd13) runs 70-79 fullscreen 1280x720 ping-pong blur + blit passes
        // per frame in turn-based battle UI (61.9-72.9 ms GPU busy, 12-16 fps on Mali-G57 MC2). Skipping
        // these leaves the crisp scene behind translucent battle HUD panels and locks turn-based battle to 30 fps.
        static const bool skip_octopath2_slate_blur = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_SKIP_SLATE_BLUR")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        if (skip_octopath2_slate_blur && vs && vs->hash == "a9576ebd04a9625d" &&
            (fs->hash == "b0441d0fce76fc68" || fs->hash == "60384f64612b9602" || fs->hash == "13a69e3625c5dd13") &&
            t.color_count == 1 && t.colors[0] &&
            !g_state.depth.depth_test && !g_state.depth.depth_write) {
            g_noise_skips++;
            return skip_draw();
        }
        // Octopath Traveler II dead distortion shader (442adc626f165475: 45 insts, 0 tex, 0 outputs, pure OpKill)
        // runs 40 draws/frame in Hikari's battleground and 4 in battle without writing a single pixel.
        static const bool skip_octopath2_dead_distort = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_SKIP_DEAD_DISTORTION")) return e[0] != '0';
            return true;
        }();
        if (skip_octopath2_dead_distort && fs->hash == "442adc626f165475" &&
            t.color_count == 1 && t.colors[0]) {
            g_noise_skips++;
            return skip_draw();
        }
        // Octopath Traveler II Screen Space Reflections (01dca81ed735ea3c into 896x504 RGBA16F, 22 tex taps,
        // 2093 insns) costs ~4-6 ms/frame on Mali-G57 MC2 (especially on the New Game World Map). With its target
        // cleared to (0,0,0,0), UE4 ReflectionEnvironmentSkyLighting (009002bd85c89b69) still renders full SkyLight
        // and reflection capture cubemaps cleanly without the expensive raymarch.
        static const bool skip_octopath2_ssr = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_SKIP_SSR")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        // Octopath Traveler II Fast 3-Mip Bloom on low-end GPUs (GRAPHICS != high, NX_MALI_FAST_BLOOM=0 disables):
        // UE4's 6-level bloom pyramid runs 19 render passes + 19 GPU barriers/frame, including 9 bottom passes
        // (56x32, 28x16, 14x8 with 13-19 tap separable blurs). Clearing the 56x32 upsample output (aec674b9) once
        // to (0,0,0,0) and skipping the bottom 9 passes preserves crisp 448x252/224x126/112x63 HD-2D bloom while
        // eliminating 9 render passes & 9 barriers every frame.
        static const bool skip_octopath2_fast_bloom = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_FAST_BLOOM")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        if (skip_octopath2_fast_bloom && t.color_count == 1 && t.colors[0] && !t.depth) {
            if (fs->hash == "80261414615f8f01" || fs->hash == "b3cb7d7361cb5647" ||
                fs->hash == "3c846b7f286493cf" || fs->hash == "5913a491fcc49ba8") {
                g_noise_skips++;
                return skip_draw();
            }
            if (fs->hash == "1a6eaa8592c727fa") {
                if (GpuImage* img = image_of(t.colors[0]); img && img->width <= 56 && img->height <= 32) {
                    g_noise_skips++;
                    return skip_draw();
                }
            }
        }
        // Octopath Traveler II scrolling cloud / LightFunction shadow projection (baba02a181428749, 5957 words,
        // 4 tex, 10 fdiv, MIN-blended into LightAttenuation B/A channels already cleared to 1.0) costs ~1.0-1.8 ms/f
        // in outdoor areas (Ku Castle overlook, Hikari Battleground). Skipping on Mali (GRAPHICS != high) preserves
        // 100% of real CSM directional shadows (d1438568, R/G channels). NX_MALI_SKIP_CLOUD_SHADOW=0 disables.
        static const bool skip_octopath2_cloud_shadow = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_MALI_SKIP_CLOUD_SHADOW")) return e[0] != '0';
            if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return false;
#if defined(__ANDROID__)
            return is_low_end_gpu();
#else
            return false;
#endif
        }();
        if (skip_octopath2_cloud_shadow && fs->hash == "baba02a181428749" &&
            t.color_count == 1 && t.colors[0]) {
            g_noise_skips++;
            return skip_draw();
        }
        if (((skip_octopath2_bokeh_dof && fs->hash == "da6a000883956a4f") ||
             (skip_octopath2_ssr && fs->hash == "01dca81ed735ea3c") ||
             (skip_octopath2_fast_bloom && fs->hash == "aec674b9ad2f83f0")) &&
            t.color_count == 1 && t.colors[0] && !t.depth) {
            if (GpuImage* img = image_of(t.colors[0])) {
                if (clears_pending_image(img)) {
                    pass_end_only(cb, 1);
                    clears_flush_image(cb, t.colors[0]);
                }
                if (!img->clean_cleared || img->clean_aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
                    img->clean_color.float32[0] != 0.0f || img->clean_color.float32[1] != 0.0f ||
                    img->clean_color.float32[2] != 0.0f || img->clean_color.float32[3] != 0.0f) {
                    pass_end_only(cb, 1);
                    transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
                    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, img->levels, 0, img->layers};
                    p_vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
                    transition(cb, *img, VK_IMAGE_LAYOUT_GENERAL);
                    img->rendered = true;
                    img->rendered_at = g_pass_serial;
                    img->clean_cleared = true;
                    img->clean_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    img->clean_color = zero;
                }
                g_noise_skips++;
                return skip_draw();
            }
        }
        // When NX_SHADOWS=0, FE3H's shadow map is cleared lit and never drawn into, so the 640x360
        // screen-space shadow mask pass (ad193814a1a7b91d, 2,512 inst) always outputs 1.0 (unshadowed).
        // Clear its R8 target to 1.0 once and skip the redundant pass on subsequent frames.
        static const bool skip_fe3h_ss_shadow = [] {
            const char* e = std::getenv("NX_SHADOWS");
            return e && e[0] == '0' && std::strcmp(game::kInfo.id, "fe3h") == 0;
        }();
        if (skip_fe3h_ss_shadow && fs->hash == "ad193814a1a7b91d" &&
            t.color_count == 1 && t.colors[0] && !t.depth) {
            if (GpuImage* img = image_of(t.colors[0])) {
                if (!img->clean_cleared || img->clean_aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
                    img->clean_color.float32[0] != 1.0f || clears_pending_image(img)) {
                    pass_end_only(cb, 1);
                    clears_flush_image(cb, t.colors[0]);
                    transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    VkClearColorValue white{{1.0f, 1.0f, 1.0f, 1.0f}};
                    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, img->levels, 0, img->layers};
                    p_vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &range);
                    transition(cb, *img, VK_IMAGE_LAYOUT_GENERAL);
                    img->rendered = true;
                    img->rendered_at = g_pass_serial;
                    img->clean_cleared = true;
                    img->clean_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    img->clean_color = white;
                }
                g_ss_shadow_skips++;
                return skip_draw();
            }
        }
        // FE3H regenerates a 768x768 procedural Perlin sky/fog noise texture every single frame using
        // 9c2a7cae0e4c5a44 / 88ba2b20373934a9 / 2b28cc94a580266e (46 taps x 589k px = 27.1M taps/frame).
        // Updating it once every N frames on Mali (default 4; always rendered on first use) keeps smooth
        // drifting clouds/fog while cutting 75% of its GPU cost. NX_MALI_NOISE_CADENCE=1 disables.
        static const uint64_t mali_noise_cadence = []() -> uint64_t {
            if (const char* e = std::getenv("NX_MALI_NOISE_CADENCE")) return uint64_t(std::max(1, std::atoi(e)));
#if defined(__ANDROID__)
            return (is_mali() && std::strcmp(game::kInfo.id, "fe3h") == 0) ? 4ull : 1ull;
#else
            return 1ull;
#endif
        }();
        if (mali_noise_cadence > 1 && t.color_count == 1 && t.colors[0] &&
            (fs->hash == "9c2a7cae0e4c5a44" || fs->hash == "88ba2b20373934a9" || fs->hash == "2b28cc94a580266e" ||
             (fs->hash == "a949e65762c9e0a2" && !t.depth))) {
            if (GpuImage* img = image_of(t.colors[0]); img && img->rendered && !clears_pending_image(img) &&
                ((fs->hash == "a949e65762c9e0a2")
                     ? (img->width == 768 && img->height == 768 && img->nvn_format == 0x25)
                     : (img->width <= 768 && img->height <= 768)) &&
                (g_frame.load(std::memory_order_relaxed) % mali_noise_cadence) != 0) {
                g_noise_skips++;
                return skip_draw();
            }
        }
        // FE3H runs a 5-pass R32F (0xa) <=64x64 auto-exposure luminance chain and Octopath Traveler II runs
        // EyeAdaptation (0f74e927 16x2 + e5d0c288 1x1 f2e) every frame. Updating once every N frames on Mali
        // (default 4; always rendered on first use) eliminates redundant passes & GPU barriers on 75% of frames
        // while keeping smooth eye adaptation.
        static const uint64_t mali_exposure_cadence = []() -> uint64_t {
            if (const char* e = std::getenv("NX_MALI_EXPOSURE_CADENCE")) return uint64_t(std::max(1, std::atoi(e)));
#if defined(__ANDROID__)
            if (std::strcmp(game::kInfo.id, "octopath2") == 0) {
                if (const char* g = std::getenv("GRAPHICS"); g && std::strcmp(g, "high") == 0) return 1ull;
                return is_low_end_gpu() ? 4ull : 1ull;
            }
            return (is_mali() && std::strcmp(game::kInfo.id, "fe3h") == 0) ? 4ull : 1ull;
#else
            return 1ull;
#endif
        }();
        if (mali_exposure_cadence > 1 && t.color_count == 1 && t.colors[0] &&
            !g_state.depth.depth_test && !g_state.depth.depth_write && !g_state.depth.stencil_test) {
            if (GpuImage* img = image_of(t.colors[0]); img && img->rendered && !clears_pending_image(img) &&
                (g_frame.load(std::memory_order_relaxed) % mali_exposure_cadence) != 0 &&
                ((img->nvn_format == 0xa && img->width <= 64 && img->height <= 64) ||
                 (img->nvn_format == 0x2e && img->width <= 16 && img->height <= 2 &&
                  (fs->hash == "0f74e92700c4d6a5" || fs->hash == "e5d0c288277f6786")))) {
                g_exposure_skips++;
                return skip_draw();
            }
        }
    }
    static thread_local std::vector<const ShaderInfo*> s_rdisc_shaders(1);
    if (rdisc) {
        bool vs_side_effects = written_storage_bindings(vs) != 0;
        if (!vs_side_effects) {
            for (const DescriptorBinding& b : vs->refl.bindings) {
                if (b.set == 3) {
                    vs_side_effects = true;
                    break;
                }
            }
        }
        if (!vs_side_effects) return skip_draw();

        static const bool force_vs_to_cs = [] {
            const char* e = std::getenv("NX_VS_TO_CS");
            return e && e[0] == '1';
        }();
        const bool use_vs_to_cs = force_vs_to_cs || !vk_features().vertexPipelineStoresAndAtomics;
        if (use_vs_to_cs) {
            if (indexed || !vs->refl.inputs.empty()) {
                static std::unordered_set<const ShaderInfo*> warned;
                if (warned.insert(vs).second)
                    log("nvn/vk: cannot lower rasterizer_discard VS %s to compute (indexed=%d inputs=%zu)",
                        vs->hash.c_str(), indexed ? 1 : 0, vs->refl.inputs.size());
                return skip_draw();
            }
            const uint32_t first = uint32_t(c.i[0]);
            const uint32_t vcount = uint32_t(c.i[1]);
            if (!vcount) return skip_draw();
            s_rdisc_shaders[0] = vs;
            const ProgramLayout& cs_layout = vs_compute_layout(vs);
            VkPipeline cs_pipe = vs_compute_pipeline(vs, cs_layout);
            if (!cs_pipe) return skip_draw();

            if (clears_keep_pending())
                pass_end_only(cb, 1);
            else
                draw_end_rendering(cb, 1);
            g_uw_wide = false;
            g_hud_target = false;
            g_shadow_target = false;
            g_low_3d_target = false;
            g_half_rt_target = false;
            g_is_3d_scene_draw = false;

            uint32_t gathered = gather_textures(s_rdisc_shaders);
            if (gathered & kSampledPending) {
                if (clears_keep_pending()) {
                    for (const ResolvedTexture& r : g_textures.active_resolved())
                        if (r.texture) clears_flush_reason(11), clears_flush_image(cb, r.texture);
                } else {
                    clears_flush_reason(11), clears_flush(cb);
                }
            }
            build_sets(cb, s_rdisc_shaders, cs_layout);
            flush_compute_barrier(cb);
            VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            pre_mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT;
            pre_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            p_vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &pre_mb, 0, nullptr, 0, nullptr);
            if (cs_pipe != g_last_compute_pipeline) {
                p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
                g_last_compute_pipeline = cs_pipe;
            }
            bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_layout);
            const uint32_t pc[2] = {first, vcount};
            p_vkCmdPushConstants(cb, cs_layout.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
            p_vkCmdDispatch(cb, (vcount + 63u) / 64u, 1, 1);
            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            post_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            post_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            p_vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &post_mb, 0, nullptr, 0, nullptr);
            static uint32_t vs_cs_logs = 0;
            if (vs_cs_logs < 16) {
                vs_cs_logs++;
                log("nvn: vs->cs dispatch %s draw #%llu (first=%u count=%u inst=%d img0=%llx)",
                    vs->hash.c_str(), (unsigned long long)g_stats.total, first, vcount,
                    std::max(1, c.i[3]), (unsigned long long)g_state.images[0][0]);
            }
            g_stats.done++;
            g_stats.dispatches++;
            return true;
        }
        // Native graphics path on GPUs with vertexPipelineStoresAndAtomics: drop any stale FS.
        fs = nullptr;
        s_rdisc_shaders[0] = vs;
        shaders = &s_rdisc_shaders;
        layout_ptr = &program_layout(*shaders);
        static uint32_t rdisc_logs = 0;
        if (rdisc_logs < 16) {
            rdisc_logs++;
            log("nvn: rasterizer_discard VS %s draw #%llu (indexed=%d count=%d inst=%d img0=%llx)",
                vs->hash.c_str(), (unsigned long long)g_stats.total, indexed ? 1 : 0,
                indexed ? c.i[0] : c.i[1], std::max(1, c.i[3]), (unsigned long long)g_state.images[0][0]);
        }
    }
    if (__builtin_expect(debug_shader_overrides_active(), 0)) {
        if (!debug_shader_overrides(shaders, fs, s_swapped_shaders)) return false;
    }
    const ProgramLayout& layout = (shaders == s_cached_shaders || shaders == &s_rdisc_shaders)
                                      ? *layout_ptr
                                      : program_layout(*shaders);

    // NX_SNAP_FS_BEFORE=<hash>[@<first draw>]: snapshot colour target 0 before draws with that fragment shader
    // (what a feedback pass like a tonemap reads), 8 at most.
    if (__builtin_expect(s_snap_fs_before.active, 0)) {
        bool match = (fs && s_snap_fs_before.str.compare(0, 16, fs->hash) == 0) ||
                     s_snap_fs_before.str.compare(0, 16, vs->hash) == 0;
        if (match && g_stats.total >= s_snap_fs_before.from && s_snap_fs_before_taken < 8 &&
            t.color_count && t.colors[0]) {
            if (GpuImage* img = image_of(t.colors[0])) {
                s_snap_fs_before_taken++;
                draw_end_rendering(cb, 6);
                debug_snapshot(cb, *img, 0xB0000000ull + g_stats.total);
            }
        }
    }
    // Textures first: an upload or a layout change cannot happen inside the render pass.
    const uint64_t t_prog_done = draw_fast_ticks();
    g_draw_prof.prog += t_prog_done - t_draw0;
    uint32_t gathered = gather_textures(*shaders);
    const uint64_t t_tex_done = draw_fast_ticks();
    g_draw_prof.tex += t_tex_done - t_prog_done;
    // Octopath Traveler II zero-copy FXAA bypass (64eb197b3e8b2bdb, 896x504 f9a -> f9a):
    // Skips the fullscreen FXAA pass (-0.5..0.6 ms/frame on Mali-G57) and aliases its output target
    // directly to Tonemap's crisp input texture so 15632add / f5c0ee00 sample Tonemap directly.
    // Controlled by NX_SKIP_FXAA (default 1 on Octopath 2 Mali; 0 enables FXAA).
    {
        static const bool skip_octopath2_fxaa = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_SKIP_FXAA")) return e[0] != '0';
#if defined(__ANDROID__)
            return is_mali();
#else
            return false;
#endif
        }();
        if (skip_octopath2_fxaa && fs && fs->hash == "64eb197b3e8b2bdb" &&
            t.color_count == 1 && t.colors[0] && !t.depth && !rdisc) {
            const auto& res = g_textures.active_resolved();
            if (!res.empty() && res[0].texture && res[0].texture != t.colors[0]) {
                GpuImage* src_img = res[0].gpu_image ? res[0].gpu_image : image_of(res[0].texture);
                GpuImage* dst_img = image_of(t.colors[0]);
                if (src_img && dst_img &&
                    src_img->width == dst_img->width && src_img->height == dst_img->height &&
                    src_img->nvn_format == dst_img->nvn_format && !clears_pending_image(src_img)) {
                    set_fxaa_bypass(t.colors[0], res[0].texture);
                    g_noise_skips++;
                    return skip_draw();
                }
            }
        }
    }
    if (__builtin_expect(s_dump_draw_textures_env != nullptr, 0)) {   // NX_DUMP_DRAW_TEXTURES=<fs hash>@<draw>: the images the first such draw samples, snapshotted (frames/00000_c00000NN)
        if (!s_dump_draw_textures_said && fs) {
            s_dump_draw_textures_said = true;
            log("nvn: draw-textures watch %s, first fs %s total %llu", s_dump_draw_textures_env, fs->hash.c_str(),
                (unsigned long long)g_stats.total);
        }
        if (s_dump_draw_textures_done < 6 && fs &&
            std::strncmp(s_dump_draw_textures_env, fs->hash.c_str(), 16) == 0 &&
            s_dump_draw_textures_env[16] == '@' &&
            g_stats.total >= std::strtoull(s_dump_draw_textures_env + 17, nullptr, 10)) {
            const uint64_t tag = uint64_t(s_dump_draw_textures_done++) << 8;
            draw_end_rendering(cb, 6);
            for (size_t k = 0; k < g_textures.active_resolved().size(); k++) {
                const ResolvedTexture& r = g_textures.active_resolved()[k];
                GpuImage* img = r.texture ? image_of(r.texture) : nullptr;
                log("draw textures %zu: texture %llx image %p %ux%u fmt %d levels %u layers %u uploaded %d rendered %d", k,
                    (unsigned long long)r.texture, (void*)img, img ? img->width : 0, img ? img->height : 0,
                    img ? int(img->format) : 0, img ? img->levels : 0, img ? img->layers : 0, img ? int(img->uploaded) : 0,
                    img ? int(img->rendered) : 0);
                if (img)
                    for (uint32_t l = 0; l < (img->layers > 1 ? std::min(img->layers, 12u) : 1u); l++) {
                        g_snap_layer = l, g_snap_level = 0;
                        debug_snapshot(cb, *img, 0xC0000000ull + tag * 4096 + k * 16 + l);
                    }
                g_snap_layer = 0;
            }
        }
    }
    // Feedback lock & pass-continuity optimization:
    // When depth_test, depth_write, and stencil_test are all off:
    // 1. If t.depth != 0 and either dimg is sampled by this draw OR an open color-only pass
    //    is already active on the same color targets (with no pending clears on dimg),
    //    detach t.depth so we don't break the open color-only render pass.
    // 2. Conversely, if t.depth == 0 while an open render pass on the same color targets
    //    already has g_pass.depth != 0 (and g_pass.depth is not sampled by this draw and has
    //    no pending clears), inherit g_pass.depth so the open color+depth pass continues
    //    without a tile flush/reload on Mali TBDR.
    Targets detached;
    const Targets* tp = &t;
    const DepthStencilInfo& d = g_state.depth;
    if (rdisc) {
        // Discarded draws rasterize nothing; use an empty 0-attachment pass to avoid feedback hazards
        // with bound render targets (e.g. a vertex shader sampling a previously written color target
        // while writing a 3D storage image) and avoid tile load/store on TBDR GPUs.
        detached = Targets{};
        tp = &detached;
    } else if (!d.depth_test && !d.stencil_test) {
        if (t.depth != 0) {
            GpuImage* dimg = image_of(t.depth);
            bool sampled = false;
            for (const ResolvedTexture& r : g_textures.active_resolved()) {
                if (r.texture && (r.gpu_image ? r.gpu_image : image_of(r.texture)) == dimg) {
                    sampled = true;
                    break;
                }
            }
            bool keep_color_only_pass = g_rendering && g_pass.depth == 0 &&
                                        dimg && !clears_pending_image(dimg);
            bool size_mismatch = false;
            if (dimg) {
                for (uint32_t k = 0; k < t.color_count; k++) {
                    if (!t.colors[k]) continue;
                    GpuImage* cimg = image_of(t.colors[k]);
                    if (cimg && (cimg->low_3d != dimg->low_3d || cimg->half_rt != dimg->half_rt)) {
                        size_mismatch = true;
                        break;
                    }
                }
            }
            if (sampled || keep_color_only_pass || size_mismatch) {
                detached = t;
                detached.depth = 0;
                tp = &detached;
            }
        } else if (g_rendering && g_pass.depth != 0 && t.color_count == g_pass.color_count) {
            GpuImage* pimg = image_of(g_pass.depth);
            if (pimg && !clears_pending_image(pimg)) {
                bool sampled = false;
                for (const ResolvedTexture& r : g_textures.active_resolved()) {
                    if (r.texture && (r.gpu_image ? r.gpu_image : image_of(r.texture)) == pimg) {
                        sampled = true;
                        break;
                    }
                }
                if (!sampled) {
                    detached = t;
                    detached.depth = g_pass.depth;
                    detached.views.level[8] = g_pass.views.level[8];
                    detached.views.layer[8] = g_pass.views.layer[8];
                    detached.views.format[8] = g_pass.views.format[8];
                    if (targets_same(g_pass, detached)) {
                        tp = &detached;
                    }
                }
            }
        }
    }
    const Targets& tt = *tp;
    clear_fxaa_bypass_for_targets(tt);
    flush_compute_barrier(cb);

    if (rdisc) {
        g_uw_wide = false;
        g_hud_target = false;
        g_shadow_target = false;
        g_shadow_up_target = false;
        g_low_3d_target = false;
        g_half_rt_target = false;
    } else {
        uint64_t cur_c0 = t.color_count ? t.colors[0] : 0;
        if (cur_c0 != s_cached_target_c0 || t.depth != s_cached_target_depth || t.color_count != s_cached_target_color_count) {
            s_cached_target_c0 = cur_c0;
            s_cached_target_depth = t.depth;
            s_cached_target_color_count = t.color_count;
            s_cached_formats_valid = false;

            const Texture* c0_tx = cur_c0 ? get<Texture>(cur_c0) : nullptr;
            s_cached_c0_is_1280_bgra8 = c0_tx && c0_tx->width >= 1280 && c0_tx->format == 0x25;
            s_cached_c0_is_bgra8_rt = c0_tx && c0_tx->format == 0x25 && (c0_tx->flags & 8);
            s_cached_c0_is_rgba8_screen_ui =
                c0_tx && c0_tx->width >= 1280 &&
                (c0_tx->format == 0x25 || c0_tx->format == 0x37 || c0_tx->format == 0x38 ||
                 c0_tx->format == 0x99 || c0_tx->format == 0x9a || c0_tx->format == 0x9b ||
                 c0_tx->format == 0x9c);

            s_cached_uw_wide = false;
            if (uw_on()) {
                GpuImage* wi = cur_c0 ? image_of(cur_c0) : (t.depth ? image_of(t.depth) : nullptr);
                s_cached_uw_wide = wi && wi->uw;
            }
            GpuImage* hi = cur_c0 ? image_of(cur_c0) : (t.depth ? image_of(t.depth) : nullptr);
            s_cached_hud_target = hi && hi->hud;
            s_cached_shadow_target = (hi && hi->shadow) ||
                                     (depth_only(t) && t.depth && image_of(t.depth) && image_of(t.depth)->shadow);
            s_cached_shadow_up_target = (hi && hi->shadow_up) ||
                                        (depth_only(t) && t.depth && image_of(t.depth) && image_of(t.depth)->shadow_up);
            s_cached_low_3d_target = hi && hi->low_3d;
            s_cached_half_rt_target = hi && hi->half_rt;
        }
        g_uw_wide = s_cached_uw_wide;
        g_hud_target = s_cached_hud_target;
        g_shadow_target = s_cached_shadow_target;
        g_shadow_up_target = s_cached_shadow_up_target;
        g_low_3d_target = s_cached_low_3d_target;
        g_half_rt_target = s_cached_half_rt_target;
    }
    const bool used_detached = (tp != &t);
    // Octopath Traveler II bit-exact DistortionApply (62cb33bbde982527) + DistortionMerge (13a69e3625c5dd13)
    // no-op ping-pong skip: when the distortion buffer (t0) is clean-cleared to (0,0,0,0), 62cb33bb samples
    // SceneColor (t1) at unmodified UV into a temp 896x504 R11G11B10F target and 13a69e36 immediately copies it
    // back to SceneColor. Skipping both eliminates 2 fullscreen 896x504 passes + 1 clear + 3 barriers per frame.
    if (!rdisc && fs && tt.color_count == 1 && tt.colors[0]) {
        static const bool skip_noop_distort = [] {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
            if (const char* e = std::getenv("NX_SKIP_NOOP_DISTORTION")) return e[0] != '0';
            return true;
        }();
        static const GpuImage* s_dist_tmp_img = nullptr;
        static const GpuImage* s_dist_src_img = nullptr;
        static uint64_t s_dist_src_serial = 0;
        static uint64_t s_dist_frame = UINT64_MAX;
        if (skip_noop_distort) {
            const uint64_t cur_f = g_frame.load(std::memory_order_relaxed);
            if (fs->hash == "62cb33bbde982527" && g_textures.active_resolved().size() >= 2) {
                const auto& res = g_textures.active_resolved();
                const GpuImage* dist_img = res[0].gpu_image ? res[0].gpu_image : image_of(res[0].texture);
                const GpuImage* src_img = res[1].gpu_image ? res[1].gpu_image : image_of(res[1].texture);
                const GpuImage* dst_img = image_of(tt.colors[0]);
                if (dist_img && src_img && dst_img && dist_img != src_img &&
                    dist_img->nvn_format != 0x3f && src_img->nvn_format == 0x3f && dst_img->nvn_format == 0x3f &&
                    clears_is_zero_color(dist_img) && !pass_wrote(dist_img)) {
                    s_dist_tmp_img = dst_img;
                    s_dist_src_img = src_img;
                    s_dist_src_serial = src_img->rendered_at;
                    s_dist_frame = cur_f;
                    g_noise_skips++;
                    return skip_draw();
                }
                s_dist_tmp_img = nullptr;
            } else if (fs->hash == "13a69e3625c5dd13" && s_dist_tmp_img && cur_f == s_dist_frame &&
                       g_textures.active_resolved().size() >= 1) {
                const auto& res = g_textures.active_resolved();
                const GpuImage* src_img = res[0].gpu_image ? res[0].gpu_image : image_of(res[0].texture);
                const GpuImage* dst_img = image_of(tt.colors[0]);
                if (src_img == s_dist_tmp_img && dst_img == s_dist_src_img &&
                    dst_img->rendered_at == s_dist_src_serial) {
                    s_dist_tmp_img = nullptr;
                    g_noise_skips++;
                    return skip_draw();
                }
                s_dist_tmp_img = nullptr;
            } else if (s_dist_tmp_img) {
                if (image_of(tt.colors[0]) == s_dist_tmp_img) s_dist_tmp_img = nullptr;
            }
        }
    }
    const uint32_t cur_t_ver = replay::g_targets_version;
    bool need_break = (gathered & (kNeedBreak | kSampledPending)) != 0;
    bool targets_changed = !g_rendering ||
                           ((used_detached || cur_t_ver != s_pass_targets_ver) &&
                            (s_targets_memcmp ? std::memcmp(&g_pass, &tt, sizeof tt) != 0 : !targets_same(g_pass, tt)));
    if (g_rendering && !targets_changed &&
        (g_pass_render_area.width < g_pass_extent.width || g_pass_render_area.height < g_pass_extent.height) &&
        !draw_bounds_fit(g_pass_render_area, g_low_3d_target, g_half_rt_target)) {
        need_break = true;
        g_crop_breaks++;
    }
    if (used_detached) {
        s_pass_targets_ver = 0;
    } else if (!targets_changed) {
        s_pass_targets_ver = cur_t_ver;
    }
    if (g_rendering && (need_break || targets_changed)) {
        if (!targets_changed) {
            static int s_tex_break_logs = 0;
            const uint64_t cur_f = g_frame.load(std::memory_order_relaxed);
            if ((s_tex_break_logs < 6 && cur_f >= 600) || (s_tex_break_logs >= 6 && s_tex_break_logs < 12 && cur_f >= 1200)) {
                s_tex_break_logs++;
                GpuImage* pc0 = (g_pass.color_count && g_pass.colors[0]) ? g_pass_images[0] : nullptr;
                log("nvn/diag tex-break #%d f%llu: pass %ux%u c%u(f%#x w=%#x) vs=%s fs=%s g=%#x",
                    s_tex_break_logs, (unsigned long long)cur_f,
                    g_pass_extent.width, g_pass_extent.height, g_pass.color_count,
                    pc0 ? pc0->nvn_format : 0u, g_pass_written,
                    vs ? vs->hash.c_str() : "-", fs ? fs->hash.c_str() : "-", gathered);
            }
        }
        (targets_changed ? g_stats.breaks_targets : g_stats.breaks_textures)++;
        // NX_CLEARS_V2: pending clears wait for the pass that takes them, or for one on their images (begin_rendering).
        if (clears_keep_pending())
            pass_end_only(cb, 1);
        else
            draw_end_rendering(cb, 1);
    }
    if (gathered & kSampledPending) {
        if (clears_keep_pending()) {
            for (const ResolvedTexture& r : g_textures.active_resolved())
                if (r.texture) clears_flush_reason(11), clears_flush_image(cb, r.texture);
        } else {
            clears_flush_reason(11), clears_flush(cb);
        }
    }
    vertex_read_barrier(cb, vs);  // G4

    const bool is_rgba8_screen_ui = !rdisc && s_cached_c0_is_rgba8_screen_ui && t.color_count == 1 && !g_low_3d_target;
    g_is_3d_scene_draw = !rdisc && (g_state.depth.depth_test || g_state.depth.depth_write) && !g_hud_target && !is_rgba8_screen_ui;

    const uint64_t t_before_sets = draw_fast_ticks();
    g_draw_prof.pass += t_before_sets - t_tex_done;
    build_sets(cb, *shaders, layout);
    const uint64_t t_after_sets = draw_fast_ticks();
    g_draw_prof.sets += t_after_sets - t_before_sets;
    // Vertex and index data before the pass begins: a range a dispatch of this submit wrote may need a GPU copy
    // (nvn_written.cpp), which cannot be recorded inside a pass.
    DrawInputs in;
    if (!draw_inputs_shared(cb, vs, indexed, c, in)) {
        g_is_3d_scene_draw = false;
        sets_abort_draw();
        g_stats.no_indices++;
        return false;
    }
    const uint64_t t_after_inputs = draw_fast_ticks();
    g_draw_prof.inputs += t_after_inputs - t_after_sets;
    g_is_3d_scene_draw = false;
    check_vertex_ranges(vs, fs, indexed, c, in);  // NX_CHECK_VERTS (nvn_written.cpp)
    if (rdisc || layout.has_storage_images) {
        if (clears_keep_pending())
            pass_end_only(cb, 1);
        else
            draw_end_rendering(cb, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        p_vkCmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    if (!g_rendering) {
        GpuImage* c0_pre = tt.color_count && tt.colors[0] ? image_of(tt.colors[0]) : nullptr;
        s_pass_fresh_bake = (c0_pre && !c0_pre->rendered && !tt.depth);
        bool fs_overwrite = false;
        if (!rdisc && fs) {
            const uint32_t vcount = uint32_t(indexed ? c.i[0] : c.i[1]);
            static const bool s_is_fe3h = std::strcmp(game::kInfo.id, "fe3h") == 0;
            static const bool s_is_octopath2 = std::strcmp(game::kInfo.id, "octopath2") == 0;
            auto fs_has_no_kill = [&]() -> bool {
                const auto& spv = fs->spirv;
                for (size_t i = 5; i < spv.size();) {
                    uint32_t len = spv[i] >> 16, op = spv[i] & 0xffff;
                    if (!len || i + len > spv.size()) break;
                    if (op == 252 || op == 4416 || op == 5380) return false;
                    i += len;
                }
                return true;
            };
            if (!indexed && (vcount == 3 || vcount == 4 || vcount == 6) && vs->refl.inputs.empty()) {
                // Vertex-less fullscreen quad/triangle (e.g. gl_VertexIndex pass): check FS has no OpKill.
                fs_overwrite = fs_has_no_kill();
            } else if (s_is_octopath2 && vs) {
                // UE4 fullscreen triangle passes (DrawElements idx=3 via FScreenVS / bloom / tonemap / postfx)
                // and FWriteToSliceVS (32x32x32 3D LUT slice quad) overwrite 100% of render_area when
                // draw_covers_extent() holds and FS has no OpKill, avoiding Mali tile LOAD_OP_LOAD DRAM reads.
                // Do NOT include idx=6 quad VS a9576ebd04a9625d (FScreenVS DrawRectangle): UE4 uses it for
                // sub-rectangle passes inside a full viewport (e.g. 9x1 SkyLight SH bands 0..8 via f7d46e001ff429d7),
                // where LOAD_OP_DONT_CARE on band 8 wiped bands 0..7 to 0.0 on Mali TBDR.
                const std::string& vh = vs->hash;
                const bool is_ue4_fs_vs =
                    (indexed && vcount == 3 &&
                     (vh == "65da827cca91ec36" || vh == "abf15817cbbb69a7" || vh == "4af32ba6fb5f5df3" ||
                      vh == "f3a3b5b77dc993fc" || vh == "c235352a929a89dd" || vh == "5da0e3d0f09a89f6" ||
                      vh == "e7524b42196e520b" || vh == "2e1286f42ff90345" || vh == "c9309f1f25e642fd" ||
                      vh == "49f0b5629b86a10a" || vh == "e0fdc5cf247e822c" || vh == "7128d0f526a2e97e")) ||
                    (!indexed && vcount == 4 && (vh == "057ed9f02c169912" || vh == "91baff728533f9a6"));
                if (is_ue4_fs_vs) fs_overwrite = fs_has_no_kill();
            } else if (s_is_fe3h && (vcount == 4 || vcount == 6)) {
                // Verified non-discarding FE3H fullscreen post-fx / copy / exposure shaders (kills == 0).
                const std::string& h = fs->hash;
                if (h == "a949e65762c9e0a2" || h == "17c6d92265e028cc" || h == "8cbc7373fab53a4c" ||
                    h == "fdfee4aebeb47345" || h == "3497714a5468f04e" || h == "ba4c4d23322b8271" ||
                    h == "0015cf9cb46d6145" || h == "40a0fbb8d6b69f0e" || h == "ebb2f1ea156378f6" ||
                    h == "c45413dcadef470a") {
                    fs_overwrite = true;
                }
            }
        }
        if (gpu_profile_on()) {
            GpuImage* img = t.color_count && t.colors[0] ? image_of(t.colors[0]) : nullptr;
            char label[128];
            std::snprintf(label, sizeof label, "%ux%u L%u fs %s", img ? img->width : 0, img ? img->height : 0,
                          t.views.level[0], fs ? fs->hash.c_str() : "-");
            gpu_profile_mark(cb, label);
        }
        if (c0_pre && (c0_pre->width >= 2048 || c0_pre->height >= 2048 || c0_pre->half_rt)) {
            static int s_big_rt_logs = 0;
            if (s_big_rt_logs < 6) {
                s_big_rt_logs++;
                const Texture* c0_tx_d = tt.colors[0] ? get<Texture>(tt.colors[0]) : nullptr;
                uint64_t t0_h = 0;
                uint32_t t0_w = 0, t0_ht = 0, t0_fmt = 0;
                for (const ResolvedTexture& rt : g_textures.active_resolved()) {
                    if (rt.texture) {
                        t0_h = rt.texture;
                        if (Texture* tx = get<Texture>(rt.texture))
                            t0_w = tx->width, t0_ht = tx->height, t0_fmt = tx->format;
                        break;
                    }
                }
                log("nvn/diag big-rt #%d f%llu: tgt=%llx %ux%u(half=%d flags=%#x) fmt=%d(nvn %#x) bl=%d d=%llx vs=%s fs=%s cnt=%d vp=%d,%d,%d,%d t0=%llx(%ux%u f%#x)",
                    s_big_rt_logs, (unsigned long long)g_frame.load(std::memory_order_relaxed),
                    (unsigned long long)tt.colors[0], c0_pre->width, c0_pre->height, c0_pre->half_rt ? 1 : 0,
                    c0_tx_d ? c0_tx_d->flags : 0u, int(c0_pre->format),
                    c0_pre->nvn_format, int(g_state.color.blend_enable[0]), (unsigned long long)tt.depth,
                    vs ? vs->hash.c_str() : "-", fs ? fs->hash.c_str() : "-",
                    indexed ? c.i[0] : c.i[1], g_state.viewport[0], g_state.viewport[1],
                    g_state.viewport[2], g_state.viewport[3], (unsigned long long)t0_h, t0_w, t0_ht, t0_fmt);
            }
        }
        begin_rendering(cb, tt, true, fs_overwrite);
        s_pass_targets_ver = used_detached ? 0 : cur_t_ver;
    }
    {
        static int s_big_rt_use_logs = 0;
        if (s_big_rt_use_logs < 6) {
            for (const ResolvedTexture& rt : g_textures.active_resolved()) {
                if (rt.gpu_image && rt.gpu_image->rendered &&
                    (rt.gpu_image->width >= 2048 || rt.gpu_image->height >= 2048 || rt.gpu_image->half_rt)) {
                    s_big_rt_use_logs++;
                    GpuImage* tgt0 = tt.color_count && tt.colors[0] ? image_of(tt.colors[0]) : nullptr;
                    log("nvn/diag big-rt-use #%d f%llu: src=%llx(%ux%u half=%d f%#x) -> tgt=%llx(%ux%u) vs=%s fs=%s",
                        s_big_rt_use_logs, (unsigned long long)g_frame.load(std::memory_order_relaxed),
                        (unsigned long long)rt.texture, rt.gpu_image->width, rt.gpu_image->height,
                        rt.gpu_image->half_rt ? 1 : 0, rt.gpu_image->nvn_format,
                        (unsigned long long)(tt.color_count ? tt.colors[0] : 0),
                        tgt0 ? tgt0->width : 0, tgt0 ? tgt0->height : 0,
                        vs ? vs->hash.c_str() : "-", fs ? fs->hash.c_str() : "-");
                    break;
                }
            }
        }
    }

    if (!s_cached_formats_valid ||
        ((used_detached || cur_t_ver != s_format_targets_ver) &&
         std::memcmp(&s_cached_format_targets, &tt, sizeof tt) != 0)) {
        uint32_t uf = 0, ic = 0;
        const uint32_t n_col = std::min<uint32_t>(tt.color_count, 8);
        for (uint32_t k = 0; k < n_col; k++) {
            GpuImage* img = tt.colors[k] ? image_of(tt.colors[k]) : nullptr;
            s_cached_color_formats[k] = img ? view_format(*img, tt.views.format[k]) : unused_slot_format();
            if (img && (img->nvn_format == 0x3f || tt.views.format[k] == 0x3f)) uf |= 1u << k;  // G4
            if (format_int_kind(s_cached_color_formats[k]) != 0) ic |= 1u << k;
        }
        s_cached_ufloat_colors = uf;
        s_cached_int_colors = ic;
        GpuImage* dimg = tt.depth ? image_of(tt.depth) : nullptr;
        s_cached_depth_format = dimg && dimg->aspect != VK_IMAGE_ASPECT_COLOR_BIT ? dimg->format : VK_FORMAT_UNDEFINED;
        uint64_t fh = (uint64_t(n_col) << 56) | (uint64_t(uf) << 48) | uint64_t(uint32_t(s_cached_depth_format));
        for (uint32_t k = 0; k < n_col; k++) {
            fh ^= uint64_t(uint32_t(s_cached_color_formats[k])) + 0x9E3779B97F4A7C15ull + (fh << 6) + (fh >> 2);
        }
        s_cached_formats_hash = fh;
        s_cached_format_targets = tt;
        s_cached_formats_valid = true;
        s_format_targets_ver = used_detached ? 0 : cur_t_ver;
    } else {
        s_format_targets_ver = used_detached ? 0 : cur_t_ver;
    }

    static const bool mali_no_alpha_kill = [] {
        if (const char* e = std::getenv("NX_MALI_NO_ALPHA_KILL")) return e[0] != '0';
        const char* et = std::getenv("NX_MALI_EARLY_TESTS");
        if (!et || et[0] != '1') return false;
#if defined(__ANDROID__)
        return is_mali() && std::strcmp(game::kInfo.id, "fe3h") == 0;
#else
        return false;
#endif
    }();
    uint64_t vs_tex_uint = 0, vs_tex_sint = 0, fs_tex_uint = 0, fs_tex_sint = 0, fs_tex_dummy = 0;
    bool fs_tex_signed = false;
    GpuImage* fs_tex_img[64] = {};
    uint8_t fs_tex_a_swiz[64] = {};  // 1=ONE, 5=A, 0=other
    {
        const TexBindings& tb = g_textures.active_bindings();
        const std::vector<ResolvedTexture>& tr = g_textures.active_resolved();
        const size_t tn = std::min(tb.size(), tr.size());
        for (size_t k = 0; k < tn; k++) {
            const auto [sh, db] = tb[k];
            if (db->type == DescriptorType::UniformTexelBuffer) continue;
            const ResolvedTexture& r = tr[k];
            if (!r.texture) continue;
            GpuImage* timg = r.gpu_image ? r.gpu_image : (r.object ? nullptr : image_of(r.texture));
            if (!timg) {
                if (sh == fs && db->binding >= 128 && db->binding < 192) {
                    fs_tex_dummy |= 1ull << (db->binding - 128);
                }
                continue;
            }
            const VkFormat vf = view_format(*timg, r.view.format);
            if (mali_no_alpha_kill && sh == fs) {
                if (db->binding >= 128 && db->binding < 192) {
                    const uint32_t slot = db->binding - 128u;
                    fs_tex_img[slot] = timg;
                    if (r.view.swizzle) {
                        const uint8_t sw_a = uint8_t((r.view.swizzle >> 24) & 0xffu);
                        fs_tex_a_swiz[slot] = (sw_a == 1u || sw_a == 5u) ? sw_a : 0u;
                    } else {
                        const VkComponentSwizzle ca = timg->swizzle.a;
                        fs_tex_a_swiz[slot] = (ca == VK_COMPONENT_SWIZZLE_ONE)
                                                  ? 1u
                                                  : ((ca == VK_COMPONENT_SWIZZLE_A || ca == VK_COMPONENT_SWIZZLE_IDENTITY) ? 5u : 0u);
                    }
                }
                if (!fs_tex_signed) {
                    switch (vf) {
                        case VK_FORMAT_R8_SNORM:
                        case VK_FORMAT_R8G8_SNORM:
                        case VK_FORMAT_R8G8B8A8_SNORM:
                        case VK_FORMAT_R16_SNORM:
                        case VK_FORMAT_R16G16_SNORM:
                        case VK_FORMAT_R16G16B16A16_SNORM:
                        case VK_FORMAT_R16_SFLOAT:
                        case VK_FORMAT_R16G16_SFLOAT:
                        case VK_FORMAT_R16G16B16A16_SFLOAT:
                        case VK_FORMAT_R32_SFLOAT:
                        case VK_FORMAT_R32G32_SFLOAT:
                        case VK_FORMAT_R32G32B32A32_SFLOAT:
                        case VK_FORMAT_BC4_SNORM_BLOCK:
                        case VK_FORMAT_BC5_SNORM_BLOCK:
                        case VK_FORMAT_BC6H_SFLOAT_BLOCK:
                            fs_tex_signed = true;
                            break;
                        default:
                            break;
                    }
                }
            }
            bool stencil_smp = false;
            if (__builtin_expect((timg->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0, 0)) {
                const Texture* tx_obj = r.object ? r.object : get<Texture>(r.texture);
                stencil_smp = view_is_stencil(tx_obj, r.view);
            }
            const uint32_t kind = stencil_smp ? 1u : format_int_kind(vf);
            if (!kind) continue;
            if (sh == vs && db->binding < 64) {
                (kind == 1 ? vs_tex_uint : vs_tex_sint) |= 1ull << db->binding;
            } else if (sh == fs && db->binding >= 128 && db->binding < 192) {
                (kind == 1 ? fs_tex_uint : fs_tex_sint) |= 1ull << (db->binding - 128);
            }
        }
    }
    // Dynamic Early-Z / Mali FPK unlock for opaque draws whose shader only has an alpha-test OpKill:
    // either (a) the sampled albedo texture is proven all-opaque (alpha==1.0 everywhere) or has ONE alpha swizzle
    // and alpha_ref < 1.0 (or <= 1.0 for <), OR (b) alpha_ref < 0.0 (or <= 0.0 for <) on non-negative textures.
    // In both cases OpKill is mathematically unreachable, so we select a no-kill variant with EarlyFragmentTests.
    uint32_t fs_no_alpha_kill = 0;
    if (mali_no_alpha_kill && !rdisc && fs && g_state.depth.depth_test) {
        const FsAlphaTestInfo ati = fs_alpha_test_info(fs);
        if (ati.cb_offset >= 0) {
            const Range& ur = g_state.uniforms[1][0];
            if (ur.address && uint64_t(ati.cb_offset) + 4 <= ur.size) {
                const uint8_t* p = guest_bytes(ur.address);
                if (p && !written_overlaps(p, uint64_t(ati.cb_offset) + 4)) {
                    float ref = 1.0f;
                    std::memcpy(&ref, p + ati.cb_offset, 4);
                    bool alpha_is_one = false;
                    if (ati.tex_binding >= 0 && ati.tex_binding < 64) {
                        GpuImage* aimg = fs_tex_img[ati.tex_binding];
                        const uint8_t asw = fs_tex_a_swiz[ati.tex_binding];
                        if (aimg && !aimg->rendered &&
                            (asw == 1u || (asw == 5u && aimg->alpha_opaque == 1u))) {
                            alpha_is_one = true;
                        }
                    }
                    bool kill_impossible = false;
                    if (alpha_is_one) {
                        kill_impossible = ati.is_le ? (ref < 1.0f) : (ref <= 1.0f);
                    } else if (!fs_tex_signed && !fs_tex_sint) {
                        kill_impossible = ati.is_le ? (ref < 0.0f) : (ref <= 0.0f);
                    }
                    if (kill_impossible) {
                        fs_no_alpha_kill = 1;
                        g_no_alpha_kill_draws++;
                    }
                }
            }
        }
    }

    const uint64_t t_before_pipe = draw_fast_ticks();
    g_draw_prof.pass += t_before_pipe - t_after_inputs;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const DynamicStateCaps& dc = vk_dynamic_caps();
    const uint32_t eff_mode = dc.primitive_topology ? canonical_topology_mode(mode) : mode;

    // 512-slot (256 buckets x 2 ways = 32 KB) fast pipeline table:
    // Keys on a 128-bit content hash of the non-dynamic pipeline state (recomputed only when g_pipeline_state_version
    // changes) instead of a monotonic counter so switching between mesh vertex layouts / blend states never invalidates
    // previously cached pipelines across passes or frames.
    struct PipeMru {
        const ShaderInfo* vs = nullptr;
        const ShaderInfo* fs = nullptr;
        uint64_t formats_hash = 0;
        uint64_t state_hash_lo = 0;
        uint64_t state_hash_hi = 0;
        uint64_t vs_tex_uint = 0;
        uint64_t vs_tex_sint = 0;
        uint64_t fs_tex_uint = 0;
        uint64_t fs_tex_sint = 0;
        uint64_t fs_tex_dummy = 0;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint32_t mode = 0;
        uint32_t fs_no_alpha_kill = 0;
        bool indexed = false;
        bool textures_empty = false;
        bool ui_draw = false;
    };
    static constexpr size_t kPipeFastBuckets = 256;
    static constexpr int kPipeFastWays = 4;
    static PipeMru s_pipe_mru[kPipeFastBuckets][kPipeFastWays]{};
    static uint32_t s_last_pipe_state_ver = 0;
    static uint32_t s_last_attrib_ver_for_hash = 0;
    static uint64_t s_cached_attrib_hash_lo = 0, s_cached_attrib_hash_hi = 0;
    static uint64_t s_cached_pipe_hash_lo = 0, s_cached_pipe_hash_hi = 0;

    if (replay::g_pipeline_state_version != s_last_pipe_state_ver) {
        s_last_pipe_state_ver = replay::g_pipeline_state_version;
        auto mix_bytes = [](const void* data, size_t len, uint64_t& h1, uint64_t& h2) {
            const auto* p = static_cast<const uint8_t*>(data);
            size_t i = 0;
            for (; i + 8 <= len; i += 8) {
                uint64_t v;
                std::memcpy(&v, p + i, 8);
                h1 = (h1 ^ v) * 0x100000001B3ull;
                h2 = (h2 ^ (v * 0x9E3779B97F4A7C15ull)) * 0xC2B2AE3D27D4EB4Full ^ (h2 >> 29);
            }
            if (i < len) {
                uint64_t v = 0;
                std::memcpy(&v, p + i, len - i);
                h1 = (h1 ^ v) * 0x100000001B3ull;
                h2 = (h2 ^ (v * 0x9E3779B97F4A7C15ull)) * 0xC2B2AE3D27D4EB4Full ^ (h2 >> 29);
            }
        };
        if (replay::g_attrib_state_version != s_last_attrib_ver_for_hash) {
            s_last_attrib_ver_for_hash = replay::g_attrib_state_version;
            uint64_t a1 = 0xCBF29CE484222325ull ^ g_state.attribs.size();
            uint64_t a2 = 0x84222325CBF29CE4ull ^ (g_state.attribs.size() * 0x9E3779B97F4A7C15ull);
            const size_t na = std::min<size_t>(g_state.attribs.size(), 16);
            if (na) mix_bytes(g_state.attribs.data(), na * sizeof(VertexAttrib), a1, a2);
            s_cached_attrib_hash_lo = a1;
            s_cached_attrib_hash_hi = a2;
        }
        uint64_t h1 = s_cached_attrib_hash_lo;
        uint64_t h2 = s_cached_attrib_hash_hi;
        const size_t ns = std::min<size_t>(g_state.streams.size(), 16);
        const uint64_t ns_tag = uint64_t(ns) | (uint64_t(s_keep_hud_alpha) << 16);
        mix_bytes(&ns_tag, sizeof ns_tag, h1, h2);
        if (dc.vertex_stride) {
            uint32_t divs[16] = {};
            for (size_t i = 0; i < ns; i++) divs[i] = g_state.streams[i].divisor;
            if (ns) mix_bytes(divs, ns * sizeof(uint32_t), h1, h2);
        } else if (ns) {
            mix_bytes(g_state.streams.data(), ns * sizeof(VertexStream), h1, h2);
        }
        if (!dc.color_blend_equation) mix_bytes(g_state.blend, sizeof g_state.blend, h1, h2);
        if (!dc.color_blend_enable) mix_bytes(&g_state.color, sizeof g_state.color, h1, h2);
        if (!dc.color_write_mask) mix_bytes(&g_state.mask, sizeof g_state.mask, h1, h2);
        if (!dc.depth_test_enable || !dc.depth_write_enable || !dc.depth_compare_op ||
            !dc.depth_bias_enable || !dc.stencil_test_enable || !dc.stencil_op)
            mix_bytes(&g_state.depth, sizeof g_state.depth, h1, h2);
        if (!dc.cull_mode || !dc.front_face || !dc.polygon_mode || !dc.depth_bias_enable || !dc.stencil_op)
            mix_bytes(&g_state.polygon, sizeof g_state.polygon, h1, h2);
        if (!dc.primitive_restart_enable || !dc.depth_clamp_enable || !dc.alpha_to_coverage_enable ||
            !dc.rasterizer_discard_enable) {
            const uint32_t flags = (g_state.restart ? 1u : 0u) |
                                   (g_state.depth_clamp ? 2u : 0u) |
                                   (g_state.alpha_to_coverage ? 4u : 0u) |
                                   (g_state.rasterizer_discard ? 8u : 0u);
            mix_bytes(&flags, sizeof flags, h1, h2);
        }
        s_cached_pipe_hash_lo = h1;
        s_cached_pipe_hash_hi = h2;
    }

    const bool tex_empty = g_textures.active_bindings().empty();
    const bool ui_draw = live_ui_draw(tt);
    if (uw_on() && s_uw_cam_patch && !g_uw_wide && s_cached_c0_is_bgra8_rt) {
        uw_ui_vertex_shader(vs);
    }
    static const bool s_diag_stats_on = std::getenv("NX_RESTART_STATS") != nullptr || std::getenv("NX_FRAME_DRAWS") != nullptr;
    bool allow_fast_pipe = !g_uw_wide && !live_flags() && !__builtin_expect(s_uw_trace.active, 0) && !__builtin_expect(s_diag_stats_on, 0);
    const size_t pf_bucket = (((reinterpret_cast<uintptr_t>(vs) >> 4) ^ (reinterpret_cast<uintptr_t>(fs) >> 3) ^
                               (reinterpret_cast<uintptr_t>(fs) >> 11) ^ (s_cached_pipe_hash_lo >> 17) ^
                               vs_tex_uint ^ vs_tex_sint ^ fs_tex_uint ^ fs_tex_sint ^ fs_tex_dummy ^ eff_mode ^
                               (fs_no_alpha_kill << 5)) &
                              (kPipeFastBuckets - 1));
    if (allow_fast_pipe) {
        PipeMru* ways = s_pipe_mru[pf_bucket];
        for (int w = 0; w < kPipeFastWays; w++) {
            const PipeMru& e = ways[w];
            if (e.pipeline != VK_NULL_HANDLE &&
                e.vs == vs &&
                e.fs == fs &&
                e.formats_hash == s_cached_formats_hash &&
                e.state_hash_lo == s_cached_pipe_hash_lo &&
                e.state_hash_hi == s_cached_pipe_hash_hi &&
                e.vs_tex_uint == vs_tex_uint &&
                e.vs_tex_sint == vs_tex_sint &&
                e.fs_tex_uint == fs_tex_uint &&
                e.fs_tex_sint == fs_tex_sint &&
                e.fs_tex_dummy == fs_tex_dummy &&
                e.mode == eff_mode &&
                e.fs_no_alpha_kill == fs_no_alpha_kill &&
                (dc.primitive_restart_enable || e.indexed == indexed) &&
                e.layout == layout.layout &&
                e.textures_empty == tex_empty &&
                e.ui_draw == ui_draw) {
                pipeline = e.pipeline;
                g_draw_prof.pipe_fast_hits++;
                if (w > 0) {
                    PipeMru hit = ways[w];
                    for (int j = w; j > 0; j--) ways[j] = ways[j - 1];
                    ways[0] = hit;
                }
                break;
            }
        }
    }
    if (pipeline == VK_NULL_HANDLE) {
        // Pipeline.
        PipelineKey key;
        std::memset(&key, 0, sizeof key);  // the key is compared byte for byte
        key.vs = vs, key.fs = fs;
        key.topology = mode;
        key.attrib_count = uint32_t(std::min<size_t>(g_state.attribs.size(), 16));
        std::copy_n(g_state.attribs.begin(), key.attrib_count, key.attribs);
        key.stream_count = uint32_t(std::min<size_t>(g_state.streams.size(), 16));
        std::copy_n(g_state.streams.begin(), key.stream_count, key.streams);
        key.color = g_state.color, key.polygon = g_state.polygon;
        effective_draw_state_overrides(tt, tex_empty, key.blend, key.mask, key.depth);
        key.restart = effective_primitive_restart(mode, indexed) ? 1 : 0;
        if (indexed && g_state.restart) restart_stats(mode, c);
        frame_draws(vs, indexed ? uint64_t(c.i[0]) : uint64_t(c.i[1]));
        key.color_count = tt.color_count, key.depth_clamp = g_state.depth_clamp;
        key.alpha_to_coverage = g_state.alpha_to_coverage;
        key.rasterizer_discard = rdisc ? 1u : 0u;
        std::copy_n(s_cached_color_formats, std::min<uint32_t>(tt.color_count, 8), key.color_formats);
        key.ufloat_colors = s_cached_ufloat_colors;
        key.depth_format = s_cached_depth_format;
        key.vs_tex_uint = vs_tex_uint;
        key.vs_tex_sint = vs_tex_sint;
        key.fs_tex_uint = fs_tex_uint;
        key.fs_tex_sint = fs_tex_sint;
        key.fs_tex_dummy = fs_tex_dummy;
        key.fs_no_alpha_kill = fs_no_alpha_kill;
        // NX_ULTRAWIDE. The world is widened by the camera aspect patch (nvn_ultrawide.cpp), so only the 16:9 UI is
        // squeezed by 1/k (centred safe area). The UI is drawn into small BGRA8 layer targets (430x180 for the HUD, never
        // widened) and composited into the scene target by a quad: the vertex shaders seen drawing into such layer targets
        // are the "UI" ones, and a UI quad into a widened target that does not sample a widened texture is squeezed.
        // NX_UW_CAMERA=0 (no camera patch): every geometry draw is squeezed, a world-and-UI shrink.
        if (uw_on() && s_uw_cam_patch && !g_uw_wide && t.color_count && t.colors[0]) {
            const Texture* lt = get<Texture>(t.colors[0]);
            if (lt && lt->format == 0x25 && (lt->flags & 8)) uw_ui_vertex_shader(vs);
        }
        // NX_UW_UI=learn: only the vertex shaders learned above; default: every draw without depth test (screen-space UI).
        const bool ui_pick = !s_uw_cam_patch || (s_uw_ui_learn ? uw_is_ui_vertex_shader(vs) : !g_state.depth.depth_test);
        if (g_uw_wide && uw_vs_scaled(vs) && ui_pick) {
            // A short draw (a triangle or a quad) that samples a widened render target is a screen-space pass (post
            // chain, composite): it already covers the widened target.
            bool samples_wide = false;
            const uint64_t count = indexed ? uint64_t(c.i[0]) : uint64_t(c.i[1]);
            if (count <= 6)
                for (const ResolvedTexture& r : g_textures.active_resolved())
                    if (r.texture)
                        if (GpuImage* si = image_of(r.texture); si && si->uw) samples_wide = true;
            if (!samples_wide) key.uw_x = 1.0f / uw_factor();
        }
        if (uw_on() && __builtin_expect(s_uw_trace.active, 0)) {  // NX_UW_TRACE=<first draw>:<count>: draws (wide = a widened target)
            if (g_stats.total >= s_uw_trace.from && g_stats.total < s_uw_trace.from + s_uw_trace.count) {
                GpuImage* wi = t.color_count && t.colors[0] ? image_of(t.colors[0]) : nullptr;
                const Texture* tx = t.color_count && t.colors[0] ? get<Texture>(t.colors[0]) : nullptr;
                std::string smp;
                for (const ResolvedTexture& r : g_textures.active_resolved()) {
                    GpuImage* si = r.texture ? image_of(r.texture) : nullptr;
                    char bb[48];
                    const Texture* st = r.texture ? get<Texture>(r.texture) : nullptr;
                    std::snprintf(bb, sizeof bb, " %ux%u%s(f%x,fmt%x,%llx)", si ? si->width : 0, si ? si->height : 0, si && si->uw ? "w" : "", st ? st->flags : 0, st ? st->format : 0, (unsigned long long)r.texture);
                    smp += bb;
                }
                log("uwsamples:%s", smp.c_str());
                log("uwdraw %llu vs %s fs %s %s count %d tgt %ux%u fl %x fmt %x wide %d scaled %d dt %d dw %d bl %d vp %d %d %d %d", (unsigned long long)g_stats.total,
                    vs->hash.c_str(), fs ? fs->hash.c_str() : "-", indexed ? "idx" : "arr", indexed ? c.i[0] : c.i[1],
                    wi ? wi->width : 0, wi ? wi->height : 0, tx ? tx->flags : 0, wi ? wi->nvn_format : 0, g_uw_wide ? 1 : 0, key.uw_x > 0 ? 1 : 0,
                    g_state.depth.depth_test, g_state.depth.depth_write, g_state.color.blend_enable[0],
                    g_state.viewport[0], g_state.viewport[1], g_state.viewport[2], g_state.viewport[3]);
            }
        }
        VkPipeline found = VK_NULL_HANDLE;
        for (size_t i = 0; i < s_mru_count; i++) {
            uint8_t idx = s_mru_order[i];
            const MruEntry& entry = s_mru_cache[idx];
            if (entry.layout == layout.layout &&
                entry.key.fs == key.fs &&
                entry.key.vs == key.vs &&
                entry.key.topology == key.topology &&
                std::memcmp(&entry.key, &key, sizeof(PipelineKey)) == 0) {
                found = entry.pipeline;
                if (i > 0) {
                    uint8_t hit = s_mru_order[i];
                    std::memmove(&s_mru_order[1], &s_mru_order[0], i);
                    s_mru_order[0] = hit;
                }
                break;
            }
        }
        if (found != VK_NULL_HANDLE) {
            pipeline = found;
            g_draw_prof.pipe_mru_hits++;
        } else {
            g_draw_prof.pipe_full_hits++;
            auto is_async_safe_draw = [&]() -> bool {
                if (rdisc) return false;
                if (g_frame.load(std::memory_order_relaxed) < 90) return false;
                if (!fs || depth_only(tt)) return false;
                if (tt.views.level[0] > 0) return false;
                if (s_pass_fresh_bake) return false;
                GpuImage* c0 = tt.color_count && tt.colors[0] ? image_of(tt.colors[0]) : nullptr;
                if (c0 && (c0->view_type == VK_IMAGE_VIEW_TYPE_CUBE || c0->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ||
                           c0->view_type == VK_IMAGE_VIEW_TYPE_3D))
                    return false;
                // Keep non-blended post-fx / blit / Tonemap / FXAA / Bloom / EyeAdaptation passes and 3-vertex
                // fullscreen triangles (deferred Directional Light / SkyLight / Fog) synchronous so the frame never
                // blinks black or unlit; allow blended battle VFX quads and Slate UI quads (vtx_count != 3) to
                // compile asynchronously without stuttering.
                const bool blended_c0 = tt.color_count > 0 && g_state.color.blend_enable[0] != 0;
                const uint32_t vtx_count = indexed ? uint32_t(c.i[0]) : uint32_t(c.i[1]);
                if (!g_state.depth.depth_test && !g_state.depth.depth_write && (!blended_c0 || vtx_count == 3))
                    return false;
                if (s_snap_fs.active || s_snap_fs_before.active || s_dump_fs.active || s_dump_target) return false;
                return true;
            };
            bool used_nak_fallback = false;
            pipeline = graphics_pipeline(key, layout, is_async_safe_draw());
            if (pipeline == VK_NULL_HANDLE && key.fs_no_alpha_kill == 1u) {
                // While the no-kill Early-Z variant compiles asynchronously on the worker,
                // fall back ONLY if the base variant is ALREADY compiled (read-only lookup, never queues a 2nd compile).
                PipelineKey fb = key;
                fb.fs_no_alpha_kill = 0u;
                pipeline = graphics_pipeline_if_ready(fb);
                if (pipeline != VK_NULL_HANDLE) used_nak_fallback = true;
            }
            if (pipeline != VK_NULL_HANDLE && !used_nak_fallback) {
                uint8_t insert_idx;
                if (s_mru_count < kMruSize) {
                    insert_idx = uint8_t(s_mru_count++);
                } else {
                    insert_idx = s_mru_order[kMruSize - 1];
                }
                s_mru_cache[insert_idx] = {key, layout.layout, pipeline};
                size_t shift_len = std::min(s_mru_count - 1, kMruSize - 1);
                if (shift_len > 0) {
                    std::memmove(&s_mru_order[1], &s_mru_order[0], shift_len);
                }
                s_mru_order[0] = insert_idx;
            }
            if (used_nak_fallback) allow_fast_pipe = false;
        }
        if (pipeline != VK_NULL_HANDLE && allow_fast_pipe) {
            PipeMru* ways = s_pipe_mru[pf_bucket];
            for (int j = kPipeFastWays - 1; j > 0; j--) ways[j] = ways[j - 1];
            ways[0] = {vs, fs, s_cached_formats_hash, s_cached_pipe_hash_lo, s_cached_pipe_hash_hi,
                       vs_tex_uint, vs_tex_sint, fs_tex_uint, fs_tex_sint, fs_tex_dummy,
                       layout.layout, pipeline, eff_mode, fs_no_alpha_kill, indexed, tex_empty, ui_draw};
        }
    }
    const uint64_t t_after_pipe = draw_fast_ticks();
    g_draw_prof.pipe += t_after_pipe - t_before_pipe;
    if (!pipeline) {
        sets_abort_draw();
        g_stats.no_pipeline++;
        return false;
    }

    if (g_bound.cb != cb || draw_slow(kSlowState)) g_bound = Bound{}, g_bound.cb = cb;
    if (g_bound.pipeline != pipeline) {
        p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        g_bound.pipeline = pipeline, g_state_set++;
        g_last_compute_pipeline = VK_NULL_HANDLE;
        if (gpu_profile_on()) gpu_profile_count(1);
    } else {
        g_state_kept++;
    }
    bind_sets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout);

    // The vertex buffers resolved above, plus the zero stream (binding 15), batched in contiguous runs.
    bind_vertex_streams(cb, in.used, in.vertex);

    const bool exp_draw = s_exp3d && g_state.depth.depth_test && g_pass_extent.width == 960;
    const bool skip_dynamic =
        g_bound.has_dynamic && !live_flags() && !s_keep_hud_alpha && !s_exp3d &&
        g_bound.dynamic_version == replay::g_dynamic_state_version &&
        g_bound.last_mode == mode && g_bound.last_indexed == indexed &&
        g_bound.last_tex_empty == tex_empty && g_bound.last_ui_draw == ui_draw &&
        g_bound.last_depth_format == s_cached_depth_format &&
        g_bound.last_color_count == std::min<uint32_t>(tt.color_count, 8) &&
        g_bound.last_ufloat_colors == s_cached_ufloat_colors &&
        g_bound.last_int_colors == s_cached_int_colors &&
        g_bound.last_pass_extent.width == g_pass_extent.width &&
        g_bound.last_pass_extent.height == g_pass_extent.height &&
        g_bound.last_uw_wide == g_uw_wide &&
        g_bound.last_hud_target == g_hud_target &&
        g_bound.last_shadow_target == g_shadow_target &&
        g_bound.last_shadow_up_target == g_shadow_up_target &&
        g_bound.last_low_3d_target == g_low_3d_target &&
        g_bound.last_half_rt_target == g_half_rt_target;
    if (!skip_dynamic) {
    VkViewport vp{0, 0, float(g_pass_extent.width), float(g_pass_extent.height), 0, 1};
    if (g_state.has_viewport)
        vp = {float(g_state.viewport[0]), float(g_state.viewport[1]), float(g_state.viewport[2]),
              float(g_state.viewport[3]), g_state.depth_near, g_state.depth_far};
    // NVN's upper-left window origin (what Wonder sets) maps NDC +Y to the top of the render target, like D3D;
    // Vulkan maps it to the bottom. A negative-height viewport gives NVN's mapping, and with it NVN's front faces.
    // (Before this, the front face was inverted instead: triangles were culled right, but every render target was
    // upside down, which the post chain undid in some scenes and not in others: the first course showed a
    // mirrored sky.)
    VkRect2D sc{{0, 0}, g_pass_extent};
    if (g_state.has_scissor)
        sc = {{std::max(0, g_state.scissor[0]), std::max(0, g_state.scissor[1])},
              {uint32_t(std::max(0, g_state.scissor[2])), uint32_t(std::max(0, g_state.scissor[3]))}};
    if (g_uw_wide) {  // NX_ULTRAWIDE: the guest's 16:9 pixel spans, widened
        if (g_state.has_viewport) {
            int32_t x = int32_t(vp.x), w = int32_t(vp.width);
            uw_span(x, w, g_pass_extent.width);
            vp.x = float(x), vp.width = float(w);
        }
        if (g_state.has_scissor) {
            int32_t x = sc.offset.x, w = int32_t(sc.extent.width);
            uw_span(x, w, g_pass_extent.width);
            sc.offset.x = x, sc.extent.width = uint32_t(w);
        }
    }
    if (g_hud_target) {  // NX_HUD_1080: the guest's 1280x720 pixels, 3/2 (or 5/4) each
        const float k = hud_scale();
        if (g_state.has_viewport) vp.x *= k, vp.y *= k, vp.width *= k, vp.height *= k;
        if (g_state.has_scissor) {
            const int32_t x0 = hud_up(sc.offset.x), y0 = hud_up(sc.offset.y);
            const int64_t x1 = std::min<int64_t>(hud_up_end(int32_t(sc.offset.x + int64_t(sc.extent.width))), g_pass_extent.width);
            const int64_t y1 = std::min<int64_t>(hud_up_end(int32_t(sc.offset.y + int64_t(sc.extent.height))), g_pass_extent.height);
            sc = {{x0, y0}, {uint32_t(std::max<int64_t>(0, x1 - x0)), uint32_t(std::max<int64_t>(0, y1 - y0))}};
        }
    }
    if (g_shadow_up_target) {  // Octopath Traveler II 1.5x shadow map (800x800 -> 1200x1200)
        if (g_state.has_viewport) vp.x *= 1.5f, vp.y *= 1.5f, vp.width *= 1.5f, vp.height *= 1.5f;
        if (g_state.has_scissor) {
            const int32_t x0 = (sc.offset.x * 3) / 2, y0 = (sc.offset.y * 3) / 2;
            const int64_t x1 = std::min<int64_t>(((int64_t(sc.offset.x) + int64_t(sc.extent.width)) * 3 + 1) / 2, g_pass_extent.width);
            const int64_t y1 = std::min<int64_t>(((int64_t(sc.offset.y) + int64_t(sc.extent.height)) * 3 + 1) / 2, g_pass_extent.height);
            sc = {{x0, y0}, {uint32_t(std::max<int64_t>(1, x1 - x0)), uint32_t(std::max<int64_t>(1, y1 - y0))}};
        }
    }
    if (g_shadow_target || g_half_rt_target) {  // NX_MALI_LOW_SHADOWS / NX_MALI_HALF_BIG_RT: 0.5x target
        if (g_state.has_viewport) vp.x *= 0.5f, vp.y *= 0.5f, vp.width *= 0.5f, vp.height *= 0.5f;
        if (g_state.has_scissor) {
            const int32_t x0 = sc.offset.x / 2, y0 = sc.offset.y / 2;
            const int64_t x1 = std::min<int64_t>((int64_t(sc.offset.x) + int64_t(sc.extent.width) + 1) / 2, g_pass_extent.width);
            const int64_t y1 = std::min<int64_t>((int64_t(sc.offset.y) + int64_t(sc.extent.height) + 1) / 2, g_pass_extent.height);
            sc = {{x0, y0}, {uint32_t(std::max<int64_t>(1, x1 - x0)), uint32_t(std::max<int64_t>(1, y1 - y0))}};
        }
    }
    if (g_low_3d_target) {  // NX_LOW_3D: scaled 3D render target (720x405 at 480p, 640x360 at 360p)
        const float k = low_3d_scale();
        if (g_state.has_viewport) vp.x *= k, vp.y *= k, vp.width *= k, vp.height *= k;
        if (g_state.has_scissor) {
            const int32_t x0 = low_3d_down(sc.offset.x), y0 = low_3d_down(sc.offset.y);
            const int64_t x1 = std::min<int64_t>(low_3d_down_end(int32_t(sc.offset.x + int64_t(sc.extent.width))), g_pass_extent.width);
            const int64_t y1 = std::min<int64_t>(low_3d_down_end(int32_t(sc.offset.y + int64_t(sc.extent.height))), g_pass_extent.height);
            sc = {{x0, y0}, {uint32_t(std::max<int64_t>(1, x1 - x0)), uint32_t(std::max<int64_t>(1, y1 - y0))}};
        }
    }
    if (exp_draw && s_exp3d == 1) sc = {{0, 0}, {1, 1}};
    if (exp_draw && s_exp3d == 3) {
        vp.x *= 0.75f, vp.y *= 0.75f, vp.width *= 0.75f, vp.height *= 0.75f;
        sc = {{sc.offset.x * 3 / 4, sc.offset.y * 3 / 4}, {sc.extent.width * 3 / 4, sc.extent.height * 3 / 4}};
    }
    if (!window_origin_lower_left()) vp.y += vp.height, vp.height = -vp.height;
    set_dynamic(cb, vp, sc, tt, mode, indexed, tex_empty);
    }

    trace_skin(indexed, c, vs, fs);
    const bool is_quads = (mode == 7 || mode == 8);  // NVN_DRAW_PRIMITIVE_QUADS / QUAD_STRIP -> TRIANGLE_LIST
    if (is_quads) {
        const uint32_t src_count = uint32_t(indexed ? c.i[0] : c.i[1]);
        const uint32_t num_quads = (mode == 7) ? (src_count / 4u) : (src_count >= 4u ? (src_count - 2u) / 2u : 0u);
        if (num_quads > 0) {
            const uint32_t out_indices = num_quads * 6u;
            Upload q_up{};
            VkIndexType q_type = VK_INDEX_TYPE_UINT32;
            int32_t q_voff = indexed ? c.i[1] : int32_t(c.i[0]);
            if (!indexed) {
                constexpr uint32_t kStaticQuads = 4096;
                if (mode == 7 && num_quads <= kStaticQuads) {
                    static const std::vector<uint16_t> s_quad_ib = [] {
                        std::vector<uint16_t> v(kStaticQuads * 6u);
                        for (uint32_t q = 0; q < kStaticQuads; q++) {
                            const uint16_t b = uint16_t(q * 4u);
                            v[q * 6u + 0] = b + 0;
                            v[q * 6u + 1] = b + 1;
                            v[q * 6u + 2] = b + 2;
                            v[q * 6u + 3] = b + 0;
                            v[q * 6u + 4] = b + 2;
                            v[q * 6u + 5] = b + 3;
                        }
                        return v;
                    }();
                    g_upload_kind = kUploadIndex;
                    q_up = dedup_upload(reinterpret_cast<const uint8_t*>(s_quad_ib.data()),
                                        s_quad_ib.size() * sizeof(uint16_t), s_quad_ib.size() * sizeof(uint16_t), 16);
                    g_upload_kind = kUploadOther;
                    q_type = VK_INDEX_TYPE_UINT16;
                } else {
                    q_up = upload_alloc(uint64_t(out_indices) * sizeof(uint32_t), 16);
                    auto* dst = reinterpret_cast<uint32_t*>(q_up.ptr);
                    for (uint32_t q = 0; q < num_quads; q++) {
                        if (mode == 7) {
                            const uint32_t b = q * 4u;
                            dst[q * 6u + 0] = b + 0;
                            dst[q * 6u + 1] = b + 1;
                            dst[q * 6u + 2] = b + 2;
                            dst[q * 6u + 3] = b + 0;
                            dst[q * 6u + 4] = b + 2;
                            dst[q * 6u + 5] = b + 3;
                        } else {
                            const uint32_t b = q * 2u;
                            dst[q * 6u + 0] = b + 0;
                            dst[q * 6u + 1] = b + 1;
                            dst[q * 6u + 2] = b + 3;
                            dst[q * 6u + 3] = b + 0;
                            dst[q * 6u + 4] = b + 3;
                            dst[q * 6u + 5] = b + 2;
                        }
                    }
                    q_type = VK_INDEX_TYPE_UINT32;
                }
            } else {
                const uint8_t* src = guest_bytes(c.a[0]);
                const uint32_t isz = index_size(c.mask);
                auto rd = [&](uint32_t idx) -> uint32_t {
                    if (!src) return 0u;
                    if (isz == 1) return src[idx];
                    if (isz == 2) return reinterpret_cast<const uint16_t*>(src)[idx];
                    return reinterpret_cast<const uint32_t*>(src)[idx];
                };
                q_up = upload_alloc(uint64_t(out_indices) * sizeof(uint32_t), 16);
                auto* dst = reinterpret_cast<uint32_t*>(q_up.ptr);
                for (uint32_t q = 0; q < num_quads; q++) {
                    if (mode == 7) {
                        const uint32_t i0 = rd(q * 4u + 0), i1 = rd(q * 4u + 1), i2 = rd(q * 4u + 2), i3 = rd(q * 4u + 3);
                        dst[q * 6u + 0] = i0;
                        dst[q * 6u + 1] = i1;
                        dst[q * 6u + 2] = i2;
                        dst[q * 6u + 3] = i0;
                        dst[q * 6u + 4] = i2;
                        dst[q * 6u + 5] = i3;
                    } else {
                        const uint32_t i0 = rd(q * 2u + 0), i1 = rd(q * 2u + 1), i2 = rd(q * 2u + 2), i3 = rd(q * 2u + 3);
                        dst[q * 6u + 0] = i0;
                        dst[q * 6u + 1] = i1;
                        dst[q * 6u + 2] = i3;
                        dst[q * 6u + 3] = i0;
                        dst[q * 6u + 4] = i3;
                        dst[q * 6u + 5] = i2;
                    }
                }
                q_type = VK_INDEX_TYPE_UINT32;
            }
            if (g_bound.has_index && g_bound.index.buffer == q_up.buffer && g_bound.index.offset == q_up.offset &&
                g_bound.index_type == q_type) {
                g_state_kept++;
            } else {
                p_vkCmdBindIndexBuffer(cb, q_up.buffer, q_up.offset, q_type);
                g_bound.has_index = true, g_bound.index = q_up, g_bound.index_type = q_type, g_state_set++;
            }
            bool q = zero_draws_on() && zero_draws_begin(cb, vs->hash + " " + (fs ? fs->hash : std::string("-")));
            const int32_t oq = occlusion_query_begin(cb);
            if (!occlusion_draw(cb, true, out_indices, uint32_t(std::max(1, c.i[3])), 0, q_voff, uint32_t(c.i[2])))
                p_vkCmdDrawIndexed(cb, out_indices, uint32_t(std::max(1, c.i[3])), 0, q_voff, uint32_t(c.i[2]));
            occlusion_query_end(cb, oq);
            if (q) zero_draws_end(cb);
        }
    } else if (indexed) {
        uint32_t count = uint32_t(c.i[0]);
        if (exp_draw && s_exp3d == 2) count = std::min(count, 3u);
        if (g_bound.has_index && g_bound.index.buffer == in.index.buffer && g_bound.index.offset == in.index.offset &&
            g_bound.index_type == in.index_type) {
            g_state_kept++;
        } else {
            p_vkCmdBindIndexBuffer(cb, in.index.buffer, in.index.offset, in.index_type);
            g_bound.has_index = true, g_bound.index = in.index, g_bound.index_type = in.index_type, g_state_set++;
        }
        bool q = zero_draws_on() && zero_draws_begin(cb, vs->hash + " " + (fs ? fs->hash : std::string("-")));
        const int32_t oq = occlusion_query_begin(cb);  // P5R's occlusion culling (nvn_occlusion.cpp)
        if (!occlusion_draw(cb, true, count, uint32_t(std::max(1, c.i[3])), 0, c.i[1], uint32_t(c.i[2])))
            p_vkCmdDrawIndexed(cb, count, uint32_t(std::max(1, c.i[3])), 0, c.i[1], uint32_t(c.i[2]));
        occlusion_query_end(cb, oq);
        if (q) zero_draws_end(cb);
    } else {
        bool q = zero_draws_on() && zero_draws_begin(cb, vs->hash + " " + (fs ? fs->hash : std::string("-")));
        const int32_t oq = occlusion_query_begin(cb);
        const uint32_t vcount = exp_draw && s_exp3d == 2 ? std::min(uint32_t(c.i[1]), 3u) : uint32_t(c.i[1]);
        if (!occlusion_draw(cb, false, vcount, uint32_t(std::max(1, c.i[3])), uint32_t(c.i[0]), 0, uint32_t(c.i[2])))
            p_vkCmdDraw(cb, vcount, uint32_t(std::max(1, c.i[3])), uint32_t(c.i[0]), uint32_t(c.i[2]));
        occlusion_query_end(cb, oq);
        if (q) zero_draws_end(cb);
    }
    g_stats.done++;
    note_gpu_op(indexed ? "idx" : "arr", vs->hash.c_str(), fs ? fs->hash.c_str() : "-",
                uint32_t(std::max(0, g_state.viewport[2])), uint32_t(std::max(0, g_state.viewport[3])),
                uint32_t(indexed ? c.i[0] : c.i[1]));
    if (g_pass_draws++ == 0 && (exp_render_pass() & 4)) pass_end_only(cb, 9);  // NX_EXP_RP split: one more store and load
    if (gpu_profile_on())
        gpu_profile_count(0, uint64_t(uint32_t(indexed ? c.i[0] : c.i[1])) * uint64_t(std::max(1, c.i[3])));
    if (!rdisc) {
        uint32_t col_w = 0;
        for (uint32_t k = 0; k < tt.color_count && k < 8; k++)
            if (tt.colors[k] && (g_state.mask.mask[k] & 0xF)) col_w |= 1u << k;
        bool st_writes = false;
        if (g_state.depth.stencil_test) {
            auto op_w = [](uint32_t op) { return op >= 2u && op <= 8u; };
            for (int f = 0; f < 2; f++) {
                if (op_w(g_state.depth.stencil_fail[f]) || op_w(g_state.depth.depth_fail[f]) ||
                    op_w(g_state.depth.depth_pass[f])) {
                    st_writes = true;
                    break;
                }
            }
        }
        g_pass_written |= col_w | (g_state.depth.depth_write ? (1u << 8) : 0u) | (st_writes ? (1u << 9) : 0u);
    }
    if (!s_pass_linear_noted) {
        s_pass_linear_noted = true;
        for (uint32_t k = 0; k < tt.color_count && k < 8; k++) note_linear_target(tt.colors[k]);
    }
    if (rdisc || layout.has_storage_images) {
        pass_end_only(cb, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        p_vkCmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    // NX_SNAP_FS=<hash>,<hash>[@<first draw>]: also snapshot after draws with those fragment shaders (8 at most, or
    // NX_SNAP_FS_MAX).
    bool snap_by_fs = s_snap_fs.active && g_stats.done >= s_snap_fs.from && s_snap_fs_count < s_snap_fs.max &&
                      ((fs && s_snap_fs.str.find(fs->hash) != std::string::npos) ||
                       s_snap_fs.str.find(vs->hash) != std::string::npos) &&
                      ++s_snap_fs_count;  // the vertex shader's hash matches too
    if ((snap_by_fs || snap_follow(t, vs, fs, g_textures.active_handles()) || debug_snap_wanted(g_stats.done)) && t.color_count && t.colors[0])
        if (GpuImage* snap = image_of(t.colors[0])) draw_end_rendering(cb, 6), debug_snapshot(cb, *snap, g_stats.done);
    // On traced frames, also snapshot FE3H Pass 1 terrain splat buffer (t0 of acc7f20d6aab8c23) once to isolate ground black rectangles.
    if (nx::nvn::replay::draw_trace_active() && fs && fs->hash == "acc7f20d6aab8c23" && !g_textures.active_resolved().empty()) {
        static uint64_t s_terrain_snap_frame = UINT64_MAX;
        const uint64_t cur_f = g_frame.load(std::memory_order_relaxed);
        if (s_terrain_snap_frame != cur_f) {
            s_terrain_snap_frame = cur_f;
            if (GpuImage* snap = g_textures.active_resolved()[0].gpu_image)
                draw_end_rendering(cb, 6), debug_snapshot(cb, *snap, g_stats.done);
        }
    }
    // NX_DUMP_ON_TARGET=<hex NVNtexture*>: every NX_DUMP_FRAMES-th draw into it asks for NX_DUMP_TEXTURES to be read
    // back right after this submit (before later frames change them).
    if (s_dump_target && t.colors[0] == s_dump_target) g_dump_request = ++g_dump_draws;
    // NX_DUMP_ON_FS=<fs hash>[,...]: a draw with one of these fragment shaders dumps its target 0 and what it samples.
    if (s_dump_fs.active && fs && g_frame >= s_dump_fs.from && s_dump_fs.str.find(fs->hash) != std::string::npos && g_dump_draws < 400 &&
        t.colors[0] && image_of(t.colors[0]) && (s_dump_fs.any || image_of(t.colors[0])->view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                                                           image_of(t.colors[0])->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)) {
        debug_dump_add(t.colors[0]);
        for (const ResolvedTexture& r : g_textures.active_resolved()) debug_dump_add(r.texture);
        g_dump_request = ++g_dump_draws;
    }
    trace_draw(t, mode, indexed, c, vs, fs, g_textures.active_bindings(), g_textures.active_handles());
    g_draw_prof.bind_vk += draw_fast_ticks() - t_after_pipe;
    return true;
}

}  // namespace

// A game that knows nobody reads its linear targets for a while pauses their copies (P5R: during films, whose
// screen hides the 3D its culling serves; ~1.5 ms of the render thread per frame on the Adreno 610).
void linear_write_back_pause(bool paused) { g_linear_paused.store(paused, std::memory_order_relaxed); }

void linear_targets_write_back(VkCommandBuffer cb) {  // before the submit ends, outside any pass
    if (g_linear_targets.empty()) return;
    static uint64_t bytes = 0, next_log = 0;
    struct Copy {
        GpuImage* img;
        const Texture* tx;
        uint32_t texel;
    };
    static thread_local std::vector<Copy> todo;
    todo.clear();
    for (uint64_t texture : g_linear_targets) {
        const Texture* tx = get<Texture>(texture);
        GpuImage* img = tx ? image_of(texture) : nullptr;
        if (!img || !img->image || img->alpha_from_r || !(img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) ||
            img->layout == VK_IMAGE_LAYOUT_UNDEFINED || img->width != tx->width || img->height != tx->height ||
            tx->target != 1)
            continue;
        uint32_t bw = 1, bh = 1, texel = 0;
        format_block(tx->format, bw, bh, texel);
        if (bw != 1 || bh != 1 || !texel || tx->stride % texel || tx->stride < tx->width * texel) continue;
        todo.push_back({img, tx, texel});
    }
    g_linear_targets.clear();
    if (todo.empty()) return;
    // One barrier into the copies and one out of them. Stack buffers avoid per-submit heap allocations.
    constexpr size_t kStackBarriers = 16;
    VkImageMemoryBarrier to_stack[kStackBarriers];
    VkImageMemoryBarrier back_stack[kStackBarriers];
    std::vector<VkImageMemoryBarrier> to_heap, back_heap;
    VkImageMemoryBarrier* to = to_stack;
    VkImageMemoryBarrier* back = back_stack;
    if (todo.size() > kStackBarriers) {
        to_heap.resize(todo.size());
        back_heap.resize(todo.size());
        to = to_heap.data();
        back = back_heap.data();
    }
    for (size_t k = 0; k < todo.size(); k++) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = todo[k].img->image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = todo[k].img->layout, b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to[k] = b;
        b.srcAccessMask = 0, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.newLayout = todo[k].img->layout;
        back[k] = b;
    }
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, uint32_t(todo.size()), to);
    for (const Copy& c : todo) {
        const uint64_t size = uint64_t(c.tx->stride) * (c.tx->height - 1) + uint64_t(c.tx->width) * c.texel;
        Upload up = upload_alloc(size, 16);
        VkBufferImageCopy r{};
        r.bufferOffset = up.offset;
        r.bufferRowLength = c.tx->stride / c.texel;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {c.tx->width, c.tx->height, 1};
        p_vkCmdCopyImageToBuffer(cb, c.img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, up.buffer, 1, &r);
        g_late_write_backs.push_back({up.ptr, reinterpret_cast<uint8_t*>(c.tx->memory), size, nullptr});
        g_linear_copies++, bytes += size;
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};  // the copies, for the host once the fence signals
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &mb, 0, nullptr, uint32_t(todo.size()), back);
    if (g_frame >= next_log) {
        next_log = g_frame + 600;
        log("nvn: linear render targets written back: %llu copies, %.2f MB so far", (unsigned long long)g_linear_copies,
            double(bytes) / 1e6);
    }
}

void draw_end_submit() {  // after the submit's fence: compute results to guest memory, debug snapshots
    debug_snapshots_write();
    for (const WriteBack& w : draw_take_late_write_backs()) apply_write_back(w);  // synchronous submits only
    for (const WriteBack& w : draw_take_write_backs()) {
        trace_nan_write_back(w.from, w.to, w.size);
        apply_write_back(w);
    }
}

// The linear targets' copies (linear_targets_write_back): unlike compute results, which the next submits may read and
// are waited for, the CPU reads them frames later (P5R's culling), so they land when the submit retires on its own
// and the pipeline never waits for them: waited for, they cost the 3D title 11.5 -> 9.8 fps on the Adreno 610.
std::vector<WriteBack> draw_take_late_write_backs() {
    std::vector<WriteBack> v;
    v.swap(g_late_write_backs);
    return v;
}

namespace replay {
void add_late_write_back(WriteBack wb) {
    g_late_write_backs.push_back(std::move(wb));
}
}  // namespace replay

std::vector<WriteBack> draw_take_write_backs() {  // an asynchronous submit copies them when it is retired
    std::vector<WriteBack> v = written_take();  // one per written range (disjoint), then NX_COMPUTE_SEPARATE's
    v.insert(v.end(), separate_write_backs().begin(), separate_write_backs().end());
    separate_write_backs().clear();
    return v;
}

void draw_begin_submit() {
    init_draw_env_once();
    s_cached_pv = UINT64_MAX, s_cached_pf = UINT64_MAX;
    s_cached_shaders = nullptr, s_cached_vs = nullptr, s_cached_fs = nullptr, s_cached_layout = nullptr;
    g_rendering = false;
    g_pass_hint_valid = false;
    g_pass_cb = VK_NULL_HANDLE;
    s_pass_targets_ver = 0;
    s_format_targets_ver = 0;
    g_linear_targets.clear(), g_late_write_backs.clear();
    g_vertex_pending = false, g_vertex_visible_at = g_pass_serial;  // each command buffer begins with a full barrier
    g_bound = Bound{};  // a new command buffer
    g_last_compute_pipeline = VK_NULL_HANDLE;
    g_compute_barrier_pending = false;
    submit_lists_reset();
    sets_begin_submit();
    clears_begin_submit();
    g_submit_ns = plat::monotonic_ns();
    dedup_reset();
    cache_begin_submit();
    pipeline_begin_submit();
}

uint64_t recorded_draws();

void draw_log_stats() {
    if (g_vertex_barriers) log("nvn passes: %llu vertex-read barriers (G4)", (unsigned long long)g_vertex_barriers);
    dedup_log();
    cache_log();
    render_pass_log();
    written_log();
    sampled_ready_log();
    sets_log();
    if (g_state_set + g_state_kept)
        log("nvn: draw state: %llu binds and sets recorded, %llu already in place", (unsigned long long)g_state_set,
            (unsigned long long)g_state_kept);
    g_state_set = g_state_kept = 0;
    clears_log();
    occlusion_log();
    log("nvn passes ended: %llu submit end, %llu draw, %llu dispatch, %llu clear of other targets, %llu clear larger than "
        "the pass, %llu copy, %llu snapshot, %llu SetRenderTargets", (unsigned long long)g_pass_ends[0],
        (unsigned long long)g_pass_ends[1], (unsigned long long)g_pass_ends[2], (unsigned long long)g_pass_ends[3],
        (unsigned long long)g_pass_ends[4], (unsigned long long)g_pass_ends[5], (unsigned long long)g_pass_ends[6],
        (unsigned long long)g_pass_ends[7]);
    Stats& t = g_stats;
    log("nvn draws: %llu recorded, %llu replayed:", (unsigned long long)recorded_draws(), (unsigned long long)t.total);
    log("nvn draws: %llu total, %llu done, %llu no program, %llu no vertex shader, %llu no pipeline, %llu no indices",
        (unsigned long long)t.total, (unsigned long long)t.done, (unsigned long long)t.no_program,
        (unsigned long long)t.no_vertex, (unsigned long long)t.no_pipeline, (unsigned long long)t.no_indices);
    log("nvn passes: %llu ended by a draw's texture uploads or layout changes, %llu by new targets, %llu dispatches",
        (unsigned long long)t.breaks_textures, (unsigned long long)t.breaks_targets, (unsigned long long)t.dispatches);
    if (g_cropped_passes || g_crop_breaks)
        log("nvn passes: %llu renderArea-cropped to active window crop (%llu crop breaks)",
            (unsigned long long)g_cropped_passes, (unsigned long long)g_crop_breaks);
    if (g_depth_store_none || g_stencil_store_none || g_depth_load_none || g_stencil_load_none ||
        g_overwrite_dont_care || g_decal_skips || g_ss_shadow_skips || g_noise_skips || g_exposure_skips ||
        g_no_alpha_kill_draws || g_gbuf_dc || g_cpu_cs_skips)
        log("nvn passes: %llu depth storeOp NONE (%llu loadOp NONE), %llu stencil storeOp NONE (%llu loadOp NONE), "
            "%llu overwrite DONT_CARE, %llu gbuf-dc, %llu decal skips, %llu ss-shadow skips, %llu noise skips, "
            "%llu exposure skips, %llu cpu-cs, %llu no-kill-ez",
            (unsigned long long)g_depth_store_none, (unsigned long long)g_depth_load_none,
            (unsigned long long)g_stencil_store_none, (unsigned long long)g_stencil_load_none,
            (unsigned long long)g_overwrite_dont_care, (unsigned long long)g_gbuf_dc,
            (unsigned long long)g_decal_skips, (unsigned long long)g_ss_shadow_skips,
            (unsigned long long)g_noise_skips, (unsigned long long)g_exposure_skips,
            (unsigned long long)g_cpu_cs_skips, (unsigned long long)g_no_alpha_kill_draws);
    static uint64_t s_prev_total = 0, s_prev_done = 0, s_prev_breaks_tex = 0, s_prev_linear = 0;
    const uint64_t d_total = t.total - s_prev_total;
    const uint64_t d_done = t.done - s_prev_done;
    const uint64_t d_btex = t.breaks_textures - s_prev_breaks_tex;
    const uint64_t d_lin = g_linear_copies - s_prev_linear;
    s_prev_total = t.total, s_prev_done = t.done, s_prev_breaks_tex = t.breaks_textures, s_prev_linear = g_linear_copies;
    log("nvn window: +%llu draws (%llu done, %llu occluded), +%llu tex-breaks, +%llu linear write-backs",
        (unsigned long long)d_total, (unsigned long long)d_done,
        (unsigned long long)(d_total >= d_done ? d_total - d_done : 0),
        (unsigned long long)d_btex, (unsigned long long)d_lin);
    {
        auto& hm = g_pass_hist;
        if (!hm.empty()) {
            std::vector<std::pair<uint32_t, uint64_t>> top;
            top.reserve(hm.size());
            for (const auto& kv : hm) top.push_back({kv.second, kv.first});
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::string out;
            auto lop = [](uint32_t v) { return v == 0 ? 'L' : v == 1 ? 'C' : v == 2 ? 'D' : '-'; };
            const size_t n = std::min<size_t>(top.size(), 10);
            for (size_t i = 0; i < n; i++) {
                const uint64_t k = top[i].second;
                char buf[64];
                std::snprintf(buf, sizeof buf, "%s%ux%u(c%u f%u/%u %c%c L%u)=%u", i ? " " : "",
                              uint32_t((k >> 51) & 0x1FFFu), uint32_t((k >> 38) & 0x1FFFu),
                              uint32_t((k >> 35) & 0x7u), uint32_t((k >> 22) & 0x1FFu),
                              uint32_t((k >> 13) & 0x1FFu), lop(uint32_t((k >> 33) & 0x3u)),
                              lop(uint32_t((k >> 31) & 0x3u)), uint32_t(k & 0xFu), top[i].first);
                out += buf;
            }
            log("nvn pass-hist: %s", out.c_str());
            hm.clear();
        }
    }
    {
        static uint64_t s_prev_prof_frame = 0;
        const uint64_t cur_prof_frame = g_frame.load(std::memory_order_relaxed);
        const uint64_t d_frames = std::max<uint64_t>(1, cur_prof_frame - s_prev_prof_frame);
        s_prev_prof_frame = cur_prof_frame;
        const double inv_f = 1.0 / double(d_frames);
        const double p_prog = draw_ticks_to_ms(g_draw_prof.prog) * inv_f;
        const double p_tex = draw_ticks_to_ms(g_draw_prof.tex) * inv_f;
        const double p_pass = draw_ticks_to_ms(g_draw_prof.pass) * inv_f;
        const double p_sets = draw_ticks_to_ms(g_draw_prof.sets) * inv_f;
        const double p_in = draw_ticks_to_ms(g_draw_prof.inputs) * inv_f;
        const double p_pipe = draw_ticks_to_ms(g_draw_prof.pipe) * inv_f;
        const double p_bvk = draw_ticks_to_ms(g_draw_prof.bind_vk) * inv_f;
        const double p_disp = draw_ticks_to_ms(g_draw_prof.dispatch) * inv_f;
        const double p_occl = draw_ticks_to_ms(g_draw_prof.occl_skip) * inv_f;
        const double p_uub = draw_ticks_to_ms(g_draw_prof.uub) * inv_f;
        const double p_sum = p_prog + p_tex + p_pass + p_sets + p_in + p_pipe + p_bvk;
        log("nvn profile (ms/frame over %llu): draw %.2f (prog %.2f, tex %.2f, pass %.2f, build_sets %.2f, inputs %.2f, pipe %.2f, bind+vk %.2f), dispatch %.2f, occl_skip %.2f, uub %.2f | pipe hits: fast %llu, mru8 %llu, full %llu",
            (unsigned long long)d_frames, p_sum, p_prog, p_tex, p_pass, p_sets, p_in, p_pipe, p_bvk, p_disp, p_occl, p_uub,
            (unsigned long long)g_draw_prof.pipe_fast_hits,
            (unsigned long long)g_draw_prof.pipe_mru_hits,
            (unsigned long long)g_draw_prof.pipe_full_hits);
        g_draw_prof = {};
    }
}

void pass_end_only(VkCommandBuffer cb, int reason) {
    if (reason != 2 /* Compute */) flush_compute_barrier(cb);
    g_last_compute_pipeline = VK_NULL_HANDLE;
    if (!g_rendering) return;
    g_pass_ends[reason & 7]++, trace_pass("end: reason", g_pass, uint32_t(reason), 0);
    if (g_render_pass)
        p_vkCmdEndRenderPass(cb);
    else
        p_vkCmdEndRendering(cb);
    gpu_busy_pass_end(cb);
    g_rendering = false;
    s_pass_fresh_bake = false;
    s_pass_targets_ver = 0;
    g_bound = Bound{};
    g_bound.cb = cb;
    sets_invalidate_bound();
    // What the pass wrote is read by what follows (sampled, copied, loaded by the next pass), and what it sampled may
    // be rendered over next. The images stay GENERAL, so transition() records no barrier. Metal (MoltenVK) and the
    // Intel driver ordered passes anyway; NVIDIA overlaps them, and later passes read half-written tiles: the course
    // HUD in blocks (DEBUG-2 #71). NX_NO_PASS_BARRIER=1: none, as before (bisecting).
    // Narrow (PHASE4.md G4; NX_PASS_BARRIER_NARROW=1): the later stages only, so the next pass's vertex work and
    // binning may start while this one finishes. A draw whose vertex shader samples a rendered image gets a barrier
    // of its own first (vertex_read_barrier). By default ALL_COMMANDS, as before.
    static const bool no_barrier = std::getenv("NX_NO_PASS_BARRIER") != nullptr;
    if (!no_barrier) {
        const bool narrow = narrow_pass_barrier();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = narrow
                               ? (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                               : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                  VK_ACCESS_SHADER_WRITE_BIT);
        mb.dstAccessMask = narrow
                               ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                  VK_ACCESS_TRANSFER_WRITE_BIT)
                               : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        VkPipelineStageFlags src = narrow
                                       ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                          VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                                       : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
        VkPipelineStageFlags dst = narrow
                                       ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                       : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        p_vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
        g_vertex_pending |= narrow;
    }
    g_pass_serial++;
    for (uint32_t k = 0; k < 9; k++)  // this pass's targets only (the other slots may name freed images)
        if ((k < g_pass.color_count || (k == 8 && g_pass.depth)) && g_pass_images[k])
            g_pass_images[k]->rendered_at = g_pass_serial;
    gpu_profile_mark(cb, "outside passes (clears, uploads, copies)");
}
void draw_end_rendering(VkCommandBuffer cb, int reason) {  // and the pending clears (nvn_clears.cpp)
    pass_end_only(cb, reason);
    clears_flush_reason(reason >= 0 && reason < 10 ? reason : 14);
    clears_flush(cb);
}
bool pass_open() { return g_rendering; }
// A layout change (and the clear or upload after it) about to be recorded while a pass is open in the same command
// buffer: Vulkan allows neither inside a render pass instance (VUID-vkCmdPipelineBarrier-None-07889,
// VUID-vkCmdClearColorImage-renderpass). Textures made or first filled while the draw's descriptor sets are built
// (sampled_ready said ready, ensure_contents then cleared it; a new dummy) did it on P5R's title, and the PowerVR
// driver crashed at the pass's vkCmdEndRenderPass. The pass ends first; the draw begins a new one.
void pass_end_for_transfer(VkCommandBuffer cb) {
    if (!g_rendering || cb != g_pass_cb) return;
    static uint64_t n = 0;
    if (n++ < 8) log("nvn/vk: a layout change inside a pass (%llu so far): the pass ends first", (unsigned long long)n);
    draw_end_rendering(cb, 5);
}
bool pass_open_on(const Targets& t) { return g_rendering && targets_same(g_pass, t); }
bool pass_attaches(const GpuImage* img) {
    if (!g_rendering || !img) return false;
    if (g_pass.depth && g_pass_images[8] == img) return true;
    for (uint32_t c = 0; c < g_pass.color_count && c < 8; c++)
        if (g_pass.colors[c] && g_pass_images[c] == img) return true;
    return false;
}
VkExtent2D pass_extent() { return g_pass_extent; }
VkExtent2D pass_render_area() { return g_pass_render_area; }
void pass_begin(VkCommandBuffer cb, const Targets& t) {
    s_pass_targets_ver = 0;
    begin_rendering(cb, t);
}
void pass_set_ds_store_hint(bool reads_depth, bool writes_depth, bool uses_stencil, bool writes_stencil) {
    g_pass_hint_valid = true;
    g_pass_hint_reads_depth = reads_depth;
    g_pass_hint_writes_depth = writes_depth;
    g_pass_hint_uses_stencil = uses_stencil;
    g_pass_hint_writes_stencil = writes_stencil;
}
void pass_clear_ds_store_hint() { g_pass_hint_valid = false; }
// After a clear inside the pass (nvn_clears.cpp). A masked one is a fullscreen draw with its own pipeline, viewport
// and scissor (nvn_mask_clear.cpp): the next draw sets everything again.
void pass_mark_written(uint32_t bits) { g_pass_written |= bits, g_bound = Bound{}, sets_invalidate_bound(); }

void replay::flush_compute_barrier(VkCommandBuffer cb) {
    if (!g_compute_barrier_pending || cb == VK_NULL_HANDLE) return;
    g_compute_barrier_pending = false;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                       VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    const VkPipelineStageFlags dst_stages = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                           VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                           VK_PIPELINE_STAGE_TRANSFER_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stages, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
}

bool replay::pass_wrote(const GpuImage* img, bool stencil_sample) {
    if (!g_rendering || !img) return false;
    uint32_t hit = 0;
    if (g_pass.depth && g_pass_images[8] == img) hit |= stencil_sample ? (1u << 9) : (1u << 8);
    for (uint32_t c = 0; c < g_pass.color_count; c++)
        if (g_pass.colors[c] && g_pass_images[c] == img) hit |= 1u << c;
    return (hit & g_pass_written) != 0;
}

uint64_t submit_start_ns() { return g_submit_ns; }

// Entry points of the draws and dispatches for draw_command (nvn_draw_state.cpp).
bool draw_call(VkCommandBuffer cb, const Targets& t, uint32_t mode, bool indexed, const Cmd& c) {
    // Emulate layered 3D/array instanced draws (e.g. UE4 FWriteToSliceVS + FWriteToSliceGS rendering 32 slices
    // of the 32x32x32 3D Color Grading LUT and volumetric LUTs) by unrolling one single-layer slice per pass
    // whenever a Geometry Shader is bound (stage 2, not run by this VS+FS runtime) or the GPU lacks Vulkan 1.2
    // shaderOutputLayer. Without this, all N instances land on slice 0 while slices 1..N-1 stay zero.
    const uint32_t inst = uint32_t(c.i[3]);
    if (!g_state.rasterizer_discard && g_state.render_enable && inst > 1 && inst <= 256 &&
        t.color_count > 0 && (g_state.stage_programs[2] != 0 || !vk_shader_output_layer())) {
        uint32_t target_layers = UINT32_MAX;
        bool has_layered = false;
        auto calc_lc = [](const GpuImage& img, uint32_t level, uint32_t min_layer, uint16_t view_layers) -> uint32_t {
            const uint32_t total = img.view_type == VK_IMAGE_VIEW_TYPE_3D ? std::max(1u, img.depth >> level) : img.layers;
            const uint32_t avail = min_layer < total ? total - min_layer : 1u;
            if (img.view_type == VK_IMAGE_VIEW_TYPE_3D) {
                if (view_layers == 1) return 1u;
                return view_layers > 1 ? std::min<uint32_t>(view_layers, avail) : avail;
            }
            if (view_layers > 1) return std::min<uint32_t>(view_layers, avail);
            return 1u;
        };
        for (uint32_t k = 0; k < t.color_count && k < 8; k++) {
            if (!t.colors[k]) continue;
            GpuImage* img = image_of(t.colors[k]);
            if (!img) continue;
            const uint32_t level = std::min<uint32_t>(t.views.level[k], img->levels - 1);
            const uint32_t lc = calc_lc(*img, level, t.views.layer[k], t.views.layers[k]);
            target_layers = std::min(target_layers, lc);
            if (img->view_type == VK_IMAGE_VIEW_TYPE_3D || t.views.layers[k] > 1) has_layered = true;
        }
        if (t.depth) {
            if (GpuImage* dimg = image_of(t.depth); dimg && dimg->aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
                const uint32_t level = std::min<uint32_t>(t.views.level[8], dimg->levels - 1);
                const uint32_t lc = calc_lc(*dimg, level, t.views.layer[8], t.views.layers[8]);
                target_layers = std::min(target_layers, lc);
            }
        }
        if (has_layered && target_layers != UINT32_MAX && target_layers > 1 && inst <= target_layers) {
            uint32_t min_z = 0;
            bool patch_c3 = false;
            const ShaderInfo* vs_dbg = nullptr;
            const ShaderInfo* fs_dbg = nullptr;
            if (const auto* shs = bound_shaders()) {
                for (const ShaderInfo* s : *shs) {
                    if (s->stage == ShaderStage::Vertex) vs_dbg = s;
                    if (s->stage == ShaderStage::Fragment) fs_dbg = s;
                }
            }
            if (vs_dbg) {
                bool has_base_inst = false, has_vp_c3 = false;
                for (uint32_t bi : vs_dbg->refl.builtins_in)
                    if (bi == 4425) has_base_inst = true;  // BuiltIn BaseInstance
                for (const DescriptorBinding& b : vs_dbg->refl.bindings)
                    if (b.nvn.source == NvnSource::UniformBlock && b.nvn.index == 0) has_vp_c3 = true;
                if (has_base_inst && has_vp_c3) {
                    const Range& r = g_state.uniforms[0][0];
                    if (r.address && r.size >= 4) {
                        if (const uint8_t* p = guest_bytes(r.address)) {
                            uint32_t v = 0;
                            std::memcpy(&v, p, 4);
                            if (v + inst <= target_layers) min_z = v;
                        }
                    }
                    patch_c3 = true;
                }
            }
            // Fast path for UE4 FClearVolumePS (1f118a30087c6cb9): writes 4 constant vec4 clear colors from fp_c3[0..3]
            // across all 32 slices of the 32x32x32 3D volumetric lighting targets. Replacing 32 render passes with 4
            // vkCmdClearColorImage calls is bit-exact and saves 2.5-4.1 ms/frame on Mali-G57 MC2.
            if (fs_dbg && fs_dbg->hash == "1f118a30087c6cb9" && !g_state.rasterizer_discard &&
                !t.depth && t.color_count >= 1 && t.color_count <= 4 && min_z == 0) {
                const Range& ubo = g_state.uniforms[1][0];
                const uint8_t* ubo_p = (ubo.address && ubo.size >= uint64_t(t.color_count) * 16)
                                           ? guest_bytes(ubo.address)
                                           : nullptr;
                bool can_fast_clear = (ubo_p != nullptr && !written_overlaps(ubo_p, uint64_t(t.color_count) * 16));
                GpuImage* imgs[4] = {};
                uint32_t lvls[4] = {};
                for (uint32_t k = 0; k < t.color_count && can_fast_clear; k++) {
                    if (!t.colors[k] || g_state.color.blend_enable[k] || (g_state.mask.mask[k] & 0xF) != 0xF) {
                        can_fast_clear = false;
                        break;
                    }
                    GpuImage* img = image_of(t.colors[k]);
                    if (!img || img->view_type != VK_IMAGE_VIEW_TYPE_3D || img->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
                        t.views.layer[k] != 0 || img->depth != inst ||
                        !draw_covers_extent({img->width, img->height}, false, false)) {
                        can_fast_clear = false;
                        break;
                    }
                    imgs[k] = img;
                    lvls[k] = std::min<uint32_t>(t.views.level[k], img->levels - 1);
                }
                if (can_fast_clear) {
                    draw_end_rendering(cb, 7);
                    g_pass_serial++;
                    for (uint32_t k = 0; k < t.color_count; k++) {
                        GpuImage* img = imgs[k];
                        clears_flush_image(cb, t.colors[k]);
                        transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                        VkClearColorValue cv{};
                        std::memcpy(cv.float32, ubo_p + k * 16, 16);
                        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, lvls[k], 1, 0, 1};
                        p_vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
                        img->rendered = true;
                        img->uploaded = true;
                        img->clean_cleared = false;
                        img->rendered_at = g_pass_serial;
                        transition(cb, *img, VK_IMAGE_LAYOUT_GENERAL);
                    }
                    static uint32_t s_fcv_logs = 0;
                    if (s_fcv_logs++ < 4)
                        log("nvn/vk: fast-cleared 3D volume (%u targets, %ux%ux%u) via vkCmdClearColorImage (skipping %u slice passes)",
                            t.color_count, imgs[0]->width, imgs[0]->height, imgs[0]->depth, inst);
                    return true;
                }
            }
            // Zero-visual-loss 3D Color Grading LUT cache (e.g. UE4 CombineLUTs a342d699555c9fb8 / ea461d3253d557fe):
            // 32x32x32 3D LUTs have 0 texture/SSBO inputs and depend solely on their FS uniform buffers. When the
            // target 3D image has not been modified since our last LUT render and all bound FS UBO bytes are identical,
            // skipping all 32 slice render passes is bit-exact and saves 2.5-4.1 ms/frame on Mali-G57 MC2 everywhere.
            struct LutCacheEntry {
                VkImage vk_image = VK_NULL_HANDLE;
                uint64_t rendered_at = 0;
                uint64_t hash = 0;
            };
            static LutCacheEntry s_lut_cache[8]{};
            static uint32_t s_lut_cache_next = 0;
            GpuImage* lut_img = nullptr;
            uint64_t lut_hash = 0;
            bool lut_cacheable = false;
            if (fs_dbg && !g_state.rasterizer_discard && !t.depth && t.color_count == 1 && t.colors[0] &&
                !g_state.color.blend_enable[0] && (g_state.mask.mask[0] & 0xF) == 0xF) {
                GpuImage* img = image_of(t.colors[0]);
                if (img && img->view_type == VK_IMAGE_VIEW_TYPE_3D && img->aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
                    img->width == 32 && img->height == 32 && img->depth == 32 && min_z == 0 && inst == 32 &&
                    !clears_pending_image(img)) {
                    bool pure_ubo = true;
                    uint64_t h = 14695981039346656037ull;
                    auto mix = [&](const void* data, size_t n) {
                        const uint8_t* b = static_cast<const uint8_t*>(data);
                        for (size_t i = 0; i < n; i++) {
                            h ^= b[i];
                            h *= 1099511628211ull;
                        }
                    };
                    mix(fs_dbg->hash.data(), fs_dbg->hash.size());
                    const uint32_t meta[3] = {min_z, inst, t.views.level[0]};
                    mix(meta, sizeof(meta));
                    for (const auto& b : fs_dbg->refl.bindings) {
                        if (b.nvn.source == NvnSource::SupportBuffer || b.nvn.source == NvnSource::ConstantData ||
                            b.nvn.source == NvnSource::DriverConstants) {
                            continue;
                        }
                        if (b.nvn.source == NvnSource::UniformBlock && b.nvn.index >= 0 && b.nvn.index < 16) {
                            const Range& ubo = g_state.uniforms[1][b.nvn.index];
                            if (!ubo.address || ubo.size == 0 || ubo.size > 65536) {
                                pure_ubo = false;
                                break;
                            }
                            const uint8_t* p = guest_bytes(ubo.address);
                            if (!p || written_overlaps(p, ubo.size)) {
                                pure_ubo = false;
                                break;
                            }
                            uint32_t tag[2] = {uint32_t(b.nvn.index), uint32_t(ubo.size)};
                            mix(tag, sizeof(tag));
                            mix(p, size_t(ubo.size));
                        } else {
                            pure_ubo = false;
                            break;
                        }
                    }
                    if (pure_ubo) {
                        lut_img = img;
                        lut_hash = h;
                        lut_cacheable = true;
                        if (img->rendered && !img->clean_cleared) {
                            for (const auto& e : s_lut_cache) {
                                if (e.vk_image == img->image && e.rendered_at == img->rendered_at && e.hash == h) {
                                    static uint32_t s_lut_hit_logs = 0;
                                    if (s_lut_hit_logs++ < 4)
                                        log("nvn/vk: 3D LUT cache hit (%s, 32x32x32, skipped 32 slice passes)",
                                            fs_dbg->hash.c_str());
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            static uint32_t s_unroll_logs = 0;
            if (s_unroll_logs++ < 8)
                log("nvn: unrolling layered 3D draw into %u slices (min_z=%u, target_layers=%u, gs=%llx, vs=%s, fs=%s, patch_c3=%d)",
                    inst, min_z, target_layers, (unsigned long long)g_state.stage_programs[2],
                    vs_dbg ? vs_dbg->hash.c_str() : "-", fs_dbg ? fs_dbg->hash.c_str() : "-", patch_c3 ? 1 : 0);
            draw_end_rendering(cb, 7);
            bool ok = true;
            for (uint32_t s = 0; s < inst; s++) {
                Targets t_slice = t;
                const uint32_t slice = min_z + s;
                for (uint32_t k = 0; k < t_slice.color_count && k < 8; k++) {
                    if (!t_slice.colors[k]) continue;
                    t_slice.views.layer[k] = uint16_t(t.views.layer[k] + slice);
                    t_slice.views.layers[k] = 1;
                }
                if (t_slice.depth) {
                    t_slice.views.layer[8] = uint16_t(t.views.layer[8] + slice);
                    t_slice.views.layers[8] = 1;
                }
                Cmd c_slice = c;
                c_slice.i[2] = c.i[2] + int32_t(s);
                c_slice.i[3] = 1;
                replay::g_targets_version++;
                if (patch_c3) replay::set_slice_ubo0_override(true, slice);
                ok = draw(cb, t_slice, mode, indexed, c_slice) && ok;
                if (patch_c3) replay::set_slice_ubo0_override(false, 0);
            }
            draw_end_rendering(cb, 7);
            replay::g_targets_version++;
            if (ok && lut_cacheable && lut_img && lut_img->rendered && !lut_img->clean_cleared) {
                bool updated = false;
                for (auto& e : s_lut_cache) {
                    if (e.vk_image == lut_img->image) {
                        e.rendered_at = lut_img->rendered_at;
                        e.hash = lut_hash;
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    s_lut_cache[s_lut_cache_next++ & 7u] = {lut_img->image, lut_img->rendered_at, lut_hash};
                }
            }
            return ok;
        }
    }
    return draw(cb, t, mode, indexed, c);
}
void dispatch_call(VkCommandBuffer cb, const Cmd& c) { dispatch(cb, c); }
void note_uub_ticks(uint64_t ticks) { g_draw_prof.uub += ticks; }

uint64_t draw_take_dump_request() {
    uint64_t r = g_dump_request;
    g_dump_request = 0;
    return r;
}

}  // namespace nx::nvn
