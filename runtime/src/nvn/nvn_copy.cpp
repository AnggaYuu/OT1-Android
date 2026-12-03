// NVN copies between textures (docs/NVN.md, N6). nvnCommandBufferCopyTextureToTexture(cmd, const NVNtexture* src,
// const NVNtextureView* srcView, const NVNcopyRegion* srcRegion, const NVNtexture* dst, const NVNtextureView* dstView,
// const NVNcopyRegion* dstRegion, int copyFlags) (Wonder's call sites). NVNcopyRegion {int x, y, z, width, height,
// depth}; for array textures z/depth are layers. Flags: 1 linear filter, 4/8/16 mirror x/y/z (2 selects the 2D
// engine: no difference here). Replayed as a vkCmdCopyImage when formats and sizes match, else a vkCmdBlitImage.
// Wonder copies its frame into a texture for screen transitions (the opening's cloud wipe).
// Copies within one image (another level or layer, or another rectangle of the same one: blur chains, mips, atlases;
// textures over one storage share an image since #36) are replayed with the image in GENERAL, as Vulkan allows when
// the regions do not overlap; overlapping ones are dropped (G10). NX_COPY_NO_SAME_IMAGE=1: all dropped, the old way.
// P5R also fills textures from buffers and clears them outside passes (CopyBufferToTexture, ClearTexture, below).
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include <nx/game.h>

#include "nvn_draw_state.h"
#include "nvn_pipeline.h"
#include "nvn_vk.h"

namespace nx::nvn {

using namespace vk;

namespace {

struct CopyInfo {
    ViewInfo src_view, dst_view;
    int32_t src[6] = {}, dst[6] = {};
    uint32_t flags = 0;
};

void CopyTextureToTexture(CPU& c) {
    CopyInfo info;
    info.src_view = read_view(c, c.x[2]);
    info.dst_view = read_view(c, c.x[5]);
    for (int k = 0; k < 6; k++) {
        info.src[k] = c.x[3] ? ld<int32_t>(c.x[3] + 4ull * k) : 0;
        info.dst[k] = c.x[6] ? ld<int32_t>(c.x[6] + 4ull * k) : 0;
    }
    info.flags = uint32_t(c.x[7]);
    Cmd cmd{Cmd::CopyTextureToTexture};
    cmd.a[0] = c.x[1], cmd.a[1] = c.x[4];
    record(c.x[0], cmd, &info, sizeof info);
}

// nvnCommandBufferCopyBufferToTexture(cmd, NVNbufferAddress src, const NVNtexture* dst, const NVNtextureView* dstView,
// const NVNcopyRegion* dstRegion, int flags): how P5R loads every texture (a staging buffer it reuses after waiting
// for the copy, on a command buffer of its own). The source is tightly packed (P5R never sets a copy stride). Its
// bytes are read when replayed, as the GPU would, and go to the image like nvnTextureWriteTexels data: the texture's
// guest memory never gets them, so the image is not uploaded from there again.
struct BufferCopyInfo {
    ViewInfo dst_view;
    int32_t dst[6] = {};
    uint32_t flags = 0;
};

void CopyBufferToTexture(CPU& c) {
    BufferCopyInfo info;
    info.dst_view = read_view(c, c.x[3]);
    for (int k = 0; k < 6; k++) info.dst[k] = c.x[4] ? ld<int32_t>(c.x[4] + 4ull * k) : 0;
    info.flags = uint32_t(c.x[5]);
    Cmd cmd{Cmd::CopyBufferToTexture};
    cmd.a[0] = c.x[1], cmd.a[1] = c.x[2];
    record(c.x[0], cmd, &info, sizeof info);
}

// nvnCommandBufferCopyBufferToBuffer(cmd, NVNbufferAddress src, NVNbufferAddress dst, size_t size, int flags)
void CopyBufferToBuffer(CPU& c) {
    Cmd cmd{Cmd::CopyBufferToBuffer};
    cmd.a[0] = c.x[1];
    cmd.a[1] = c.x[2];
    cmd.a[2] = c.x[3];
    cmd.mask = uint32_t(c.x[4]);
    record(c.x[0], cmd);
}

// nvnCommandBufferClearBuffer(cmd, NVNbufferAddress buffer, size_t size, uint32_t value)
void ClearBuffer(CPU& c) {
    Cmd cmd{Cmd::ClearBuffer};
    cmd.a[0] = c.x[1];
    cmd.a[1] = c.x[2];
    cmd.n = uint32_t(c.x[3]);
    record(c.x[0], cmd);
}

// nvnCommandBufferCopyTextureToBuffer(cmd, const NVNtexture* src, const NVNtextureView* srcView,
// const NVNcopyRegion* srcRegion, NVNbufferAddress dst, int flags)
void CopyTextureToBuffer(CPU& c) {
    BufferCopyInfo info;
    info.dst_view = read_view(c, c.x[2]);
    for (int k = 0; k < 6; k++) info.dst[k] = c.x[3] ? ld<int32_t>(c.x[3] + 4ull * k) : 0;
    info.flags = uint32_t(c.x[5]);
    Cmd cmd{Cmd::CopyTextureToBuffer};
    cmd.a[0] = c.x[1], cmd.a[1] = c.x[4];
    record(c.x[0], cmd, &info, sizeof info);
}

// nvnCommandBufferSetCopyRowStride(cmd, ptrdiff_t stride)
void SetCopyRowStride(CPU& c) {
    static int logged = 0;
    if (c.x[1] && logged++ < 10)
        log("nvn: SetCopyRowStride(%llu)", (unsigned long long)c.x[1]);
    Cmd cmd{Cmd::SetCopyRowStride};
    cmd.a[0] = c.x[1];
    record(c.x[0], cmd);
}

// nvnCommandBufferSetCopyImageStride(cmd, ptrdiff_t stride)
void SetCopyImageStride(CPU& c) {
    static int logged = 0;
    if (c.x[1] && logged++ < 10)
        log("nvn: SetCopyImageStride(%llu)", (unsigned long long)c.x[1]);
    Cmd cmd{Cmd::SetCopyImageStride};
    cmd.a[0] = c.x[1];
    record(c.x[0], cmd);
}

// nvnCommandBufferClearTexture(cmd, const NVNtexture*, const NVNtextureView*, const NVNcopyRegion*, const float* color,
// int mask): a colour texture (or a rectangle of it) cleared outside any pass. Mask bits 0..3: r, g, b, a.
struct ClearTextureInfo {
    ViewInfo view;
    int32_t region[6] = {};
};

void ClearTexture(CPU& c) {
    ClearTextureInfo info;
    info.view = read_view(c, c.x[2]);
    for (int k = 0; k < 6; k++) info.region[k] = c.x[3] ? ld<int32_t>(c.x[3] + 4ull * k) : 0;
    Cmd cmd{Cmd::ClearTexture};
    cmd.a[0] = c.x[1];
    for (int k = 0; k < 4; k++) cmd.f[k] = c.x[4] ? ld<float>(c.x[4] + 4ull * k) : 0.0f;
    cmd.mask = uint32_t(c.x[5]);
    record(c.x[0], cmd, &info, sizeof info);
}

// The image of a texture a copy or clear is about to fill. One never uploaded is cleared (unless `skip_clear` says
// the caller is about to overwrite the entire single-level/single-layer image), not untiled from its guest memory
// first: the GPU writes such textures, so that memory holds nothing of them here.
GpuImage* fill_target(VkCommandBuffer cb, uint64_t texture, bool skip_clear = false) {
    Texture* t = get<Texture>(texture);
    GpuImage* img = t ? image_of(texture) : nullptr;
    if (!img) return nullptr;
    if (!img->uploaded && !img->rendered && !t->dirty && !t->has_writes.load(std::memory_order_acquire)) {
        img->uploaded = true;
        if (skip_clear) return img;
        clear_image(cb, *img);
    }
    return ensure_contents(cb, texture);
}

void sampled_layout(VkCommandBuffer cb, GpuImage& img) {
    transition(cb, img, img.rendered ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

bool compressed(VkFormat f) {
    return (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK);
}

// A copy within one image keeps it GENERAL, where transition() records nothing: the writes before it (a pass,
// another copy) and the reads after it need a barrier of their own.
void general_barrier(VkCommandBuffer cb, const GpuImage& img) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
}

// Half-open ranges [a0, a0 + an) and [b0, b0 + bn) intersect.
bool ranges_meet(int64_t a0, int64_t an, int64_t b0, int64_t bn) { return a0 < b0 + bn && b0 < a0 + an; }

uint64_t g_same_image = 0, g_same_overlap = 0;
std::shared_ptr<B2tSnapshot> g_b2t_snapshot;

bool walk_has_b2b(const CmdList& list, int depth) {
    if (depth > 8) return true;
    for (const Cmd& c : list.cmds) {
        if (c.op == Cmd::CopyBufferToBuffer || c.op == Cmd::ClearBuffer) return true;
        if (c.op == Cmd::CallList) {
            if (auto sub = command_list(c.a[0])) {
                if (walk_has_b2b(*sub, depth + 1)) return true;
            }
        }
    }
    return false;
}

bool walk_snapshot_b2t(const CmdList& list, int depth, uint64_t& row_stride, uint64_t& img_stride,
                       size_t& cmd_count, uint64_t& total_bytes, B2tSnapshot& out) {
    if (depth > 8) return false;
    for (const Cmd& c : list.cmds) {
        if (++cmd_count > 64) return false;
        switch (c.op) {
            case Cmd::SetCopyRowStride:
                row_stride = c.a[0];
                break;
            case Cmd::SetCopyImageStride:
                img_stride = c.a[0];
                break;
            case Cmd::CallList: {
                auto sub = command_list(c.a[0]);
                if (!sub || !walk_snapshot_b2t(*sub, depth + 1, row_stride, img_stride, cmd_count, total_bytes, out))
                    return false;
                break;
            }
            case Cmd::CopyBufferToTexture: {
                if (c.blob >= list.blobs.size() || list.blob_size(c.blob) != sizeof(BufferCopyInfo)) return false;
                BufferCopyInfo info;
                std::memcpy(&info, list.blob_ptr(c.blob, sizeof(BufferCopyInfo)), sizeof info);
                Texture* t = get<Texture>(c.a[1]);
                uint64_t pool_off = 0;
                MemoryPool* pool = pool_at_gpu(c.a[0], &pool_off);
                const uint8_t* src = replay::guest_bytes(c.a[0]);
                if (!t || !pool || !src) return false;
                uint32_t bw = 1, bh = 1, bytes = 4;
                format_block(t->format, bw, bh, bytes);
                if (!bw || !bh || !bytes) return false;
                const uint32_t w = uint32_t(std::max(info.dst[3], 1));
                const uint32_t h = uint32_t(std::max(info.dst[4], 1));
                const uint32_t d = uint32_t(std::max(info.dst[5], 1));
                const uint32_t bx = (w + bw - 1) / bw, by = (h + bh - 1) / bh;
                const uint64_t tight_row = uint64_t(bx) * bytes;
                const uint64_t src_row = (row_stride && row_stride >= tight_row) ? row_stride : tight_row;
                const uint64_t src_slice = (img_stride && img_stride >= src_row * by) ? img_stride : src_row * by;
                const uint64_t span = (by && d) ? (uint64_t(d - 1) * src_slice + uint64_t(by - 1) * src_row + tight_row) : 0;
                if (!span || pool_off + span > pool->size || total_bytes + span > (16ull << 20)) return false;
                std::vector<uint8_t> copy(span);
                std::memcpy(copy.data(), src, span);
                out.slices.push_back(std::move(copy));
                total_bytes += span;
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

}  // namespace

void set_b2t_snapshot(std::shared_ptr<B2tSnapshot> snap) { g_b2t_snapshot = std::move(snap); }

bool lists_have_b2b(const std::vector<std::shared_ptr<CmdList>>& lists) {
    for (const auto& l : lists)
        if (l && walk_has_b2b(*l, 0)) return true;
    return false;
}

std::shared_ptr<B2tSnapshot> snapshot_pure_b2t(const std::vector<std::shared_ptr<CmdList>>& lists) {
    if (lists.empty()) return nullptr;
    auto snap = std::make_shared<B2tSnapshot>();
    uint64_t row_stride = 0, img_stride = 0, total_bytes = 0;
    size_t cmd_count = 0;
    for (const auto& l : lists) {
        if (!l || !walk_snapshot_b2t(*l, 0, row_stride, img_stride, cmd_count, total_bytes, *snap))
            return nullptr;
    }
    return snap->slices.empty() ? nullptr : snap;
}

void replay_copy(VkCommandBuffer cb, const Cmd& c, const CmdList& list) {
    static const bool off = std::getenv("NX_NO_COPY") != nullptr;  // debug: skip texture copies
    if (off) return;
    if (c.blob >= list.blobs.size() || list.blob_size(c.blob) != sizeof(CopyInfo)) return;
    CopyInfo info;
    std::memcpy(&info, list.blob_ptr(c.blob, sizeof(CopyInfo)), sizeof info);
    GpuImage* src = ensure_contents(cb, c.a[0]);
    Texture* dst_tex = get<Texture>(c.a[1]);
    const bool dst_bc = dst_tex && (bc_host_decode(dst_tex->format) ||
                                    (dst_tex->format >= 0x41 && dst_tex->format <= 0x50) ||
                                    (dst_tex->format >= 0x79 && dst_tex->format <= 0x94));
    GpuImage* dst = dst_bc ? fill_target(cb, c.a[1]) : ensure_contents(cb, c.a[1]);
    if (!src || !dst) return;
    // NX_HUD_1080: a rectangle on a 1920x1080 image of a 1280x720 texture is taken 3/2 (the frame's copy into the
    // window texture: both scaled, a plain copy; one side only: a blit that scales).
    auto hud_rect = [](int32_t* r) {
        const int32_t x1 = hud_up_end(r[0] + r[3]), y1 = hud_up_end(r[1] + r[4]);
        r[0] = hud_up(r[0]), r[1] = hud_up(r[1]), r[3] = x1 - r[0], r[4] = y1 - r[1];
    };
    if (src->hud) hud_rect(info.src);
    if (dst->hud) hud_rect(info.dst);
    auto low_3d_rect = [](int32_t* r) {
        int32_t x0 = low_3d_down(r[0]);
        int32_t y0 = low_3d_down(r[1]);
        int32_t x1 = low_3d_down_end(r[0] + r[3]);
        int32_t y1 = low_3d_down_end(r[1] + r[4]);
        r[0] = x0;
        r[1] = y0;
        r[3] = std::max(1, x1 - x0);
        r[4] = std::max(1, y1 - y0);
    };
    if (src->low_3d) low_3d_rect(info.src);
    if (dst->low_3d) low_3d_rect(info.dst);
    auto half_rt_rect = [](int32_t* r) {
        int32_t x0 = r[0] / 2;
        int32_t y0 = r[1] / 2;
        int32_t x1 = (r[0] + r[3] + 1) / 2;
        int32_t y1 = (r[1] + r[4] + 1) / 2;
        r[0] = x0;
        r[1] = y0;
        r[3] = std::max(1, x1 - x0);
        r[4] = std::max(1, y1 - y0);
    };
    if (src->half_rt) half_rt_rect(info.src);
    if (dst->half_rt) half_rt_rect(info.dst);
    bool same = src == dst;
    static const bool no_same = std::getenv("NX_COPY_NO_SAME_IMAGE") != nullptr;  // bisecting: the old way
    if (same && no_same) return;
    if ((src->mip_skip && info.src_view.base_level < src->mip_skip) ||
        (dst->mip_skip && info.dst_view.base_level < dst->mip_skip))
        return;
    uint32_t sl = std::min(info.src_view.base_level - src->mip_skip, src->levels - 1);
    uint32_t dl = std::min(info.dst_view.base_level - dst->mip_skip, dst->levels - 1);
    const int32_t slw = int32_t(std::max(1u, src->width >> sl));
    const int32_t slh = int32_t(std::max(1u, src->height >> sl));
    const int32_t dlw = int32_t(std::max(1u, dst->width >> dl));
    const int32_t dlh = int32_t(std::max(1u, dst->height >> dl));
    if (info.src[0] < 0 || info.src[1] < 0 || info.dst[0] < 0 || info.dst[1] < 0 ||
        info.src[0] >= slw || info.src[1] >= slh || info.dst[0] >= dlw || info.dst[1] >= dlh)
        return;
    bool s3d = src->view_type == VK_IMAGE_VIEW_TYPE_3D, d3d = dst->view_type == VK_IMAGE_VIEW_TYPE_3D;
    auto sub = [](const GpuImage& img, uint32_t level, int32_t z, int32_t depth, uint32_t view_layer, bool is3d) {
        VkImageAspectFlags aspect = img.aspect;
        uint32_t layer = is3d ? 0 : std::min<uint32_t>(uint32_t(std::max(z, 0)) + view_layer, img.layers - 1);
        uint32_t count = is3d ? 1 : std::clamp<uint32_t>(uint32_t(std::max(depth, 1)), 1, img.layers - layer);
        return VkImageSubresourceLayers{aspect, level, layer, count};
    };
    VkImageSubresourceLayers ss = sub(*src, sl, info.src[2], info.src[5], info.src_view.min_layer, s3d);
    VkImageSubresourceLayers ds = sub(*dst, dl, info.dst[2], info.dst[5], info.dst_view.min_layer, d3d);
    int32_t sw = std::min(std::max(info.src[3], 1), slw - info.src[0]);
    int32_t sh = std::min(std::max(info.src[4], 1), slh - info.src[1]);
    int32_t dw = std::min(std::max(info.dst[3], 1), dlw - info.dst[0]);
    int32_t dh = std::min(std::max(info.dst[4], 1), dlh - info.dst[1]);
    if (same) {
        // One subresource and layer range, and the rectangles (and 3D slices) meet: Vulkan forbids it, dropped.
        bool overlap = ss.mipLevel == ds.mipLevel &&
                       ranges_meet(ss.baseArrayLayer, ss.layerCount, ds.baseArrayLayer, ds.layerCount) &&
                       ranges_meet(info.src[0], sw, info.dst[0], dw) && ranges_meet(info.src[1], sh, info.dst[1], dh) &&
                       (!s3d || ranges_meet(info.src[2], std::max(info.src[5], 1), info.dst[2],
                                            std::max(info.dst[5], 1)));
        g_same_image++, g_same_overlap += overlap;
        if (g_same_image == 1 || g_same_image % 1000 == 0 || (overlap && g_same_overlap <= 5))
            log("nvn: %llu copies within one image (%llu overlapping, dropped); this one %llx level %u -> %u, "
                "layer %u -> %u%s",
                (unsigned long long)g_same_image, (unsigned long long)g_same_overlap, (unsigned long long)c.a[0],
                ss.mipLevel, ds.mipLevel, ss.baseArrayLayer, ds.baseArrayLayer, overlap ? " (overlapping)" : "");
        if (overlap) return;
    }
    static const bool trace_cubes = std::getenv("NX_TRACE_CUBES") != nullptr;
    static int cube_logs = 0;
    if (trace_cubes && (dst->view_type == VK_IMAGE_VIEW_TYPE_CUBE || dst->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) &&
        cube_logs++ < 400)
        log("cubes: copy %llx -> %llx level %u layer %u+%u (z %d depth %d view layer %u) %dx%d", (unsigned long long)c.a[0],
            (unsigned long long)c.a[1], ds.mipLevel, ds.baseArrayLayer, ds.layerCount, info.dst[2], info.dst[5],
            info.dst_view.min_layer, info.dst[3], info.dst[4]);
    VkImageLayout sly = same ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkImageLayout dly = same ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    transition(cb, *src, sly);
    transition(cb, *dst, dly);
    if (same) general_barrier(cb, *src);
    bool mirror = info.flags & (4 | 8 | 16);
    if (src->format == dst->format && sw == dw && sh == dh && !mirror && ss.layerCount == ds.layerCount) {
        VkImageCopy r{};
        r.srcSubresource = ss, r.dstSubresource = ds;
        r.srcOffset = {info.src[0], info.src[1], s3d ? info.src[2] : 0};
        r.dstOffset = {info.dst[0], info.dst[1], d3d ? info.dst[2] : 0};
        r.extent = {uint32_t(sw), uint32_t(sh), s3d ? uint32_t(std::max(info.src[5], 1)) : 1u};
        p_vkCmdCopyImage(cb, src->image, sly, dst->image, dly, 1, &r);
    } else if (!compressed(src->format) && !compressed(dst->format) && src->aspect == dst->aspect) {
        VkImageBlit b{};
        b.srcSubresource = ss, b.dstSubresource = ds;
        ds.layerCount = ss.layerCount = std::min(ss.layerCount, ds.layerCount);
        b.srcSubresource.layerCount = b.dstSubresource.layerCount = ss.layerCount;
        b.srcOffsets[0] = {info.src[0], info.src[1], 0};
        b.srcOffsets[1] = {info.src[0] + sw, info.src[1] + sh, 1};
        b.dstOffsets[0] = {info.dst[0], info.dst[1], 0};
        b.dstOffsets[1] = {info.dst[0] + dw, info.dst[1] + dh, 1};
        if (info.flags & 4) std::swap(b.dstOffsets[0].x, b.dstOffsets[1].x);
        if (info.flags & 8) std::swap(b.dstOffsets[0].y, b.dstOffsets[1].y);
        bool linear = (info.flags & 1) && src->aspect == VK_IMAGE_ASPECT_COLOR_BIT;
        p_vkCmdBlitImage(cb, src->image, sly, dst->image, dly, 1, &b, linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    } else {
        static int logged = 0;
        if (logged++ < 5)
            log("nvn: copy %llx -> %llx not replayed (formats %d -> %d, %dx%d -> %dx%d)", (unsigned long long)c.a[0],
                (unsigned long long)c.a[1], int(src->format), int(dst->format), sw, sh, dw, dh);
        return;
    }
    if (same) general_barrier(cb, *dst);
    if (dst_bc || compressed(dst->format)) {
        dst->texels = true;
        dst->uploaded = true;
        dst->alpha_opaque = 2u;
        dst->clean_cleared = false;
        sampled_layout(cb, *dst);
    } else {
        dst->rendered = true;  // GPU-written from now on
        dst->clean_cleared = false;
    }
}

void replay_buffer_copy(VkCommandBuffer cb, const Cmd& c, const CmdList& list) {
    const uint8_t* snap_ptr = nullptr;
    size_t snap_size = 0;
    if (g_b2t_snapshot && g_b2t_snapshot->cursor < g_b2t_snapshot->slices.size()) {
        const auto& slice = g_b2t_snapshot->slices[g_b2t_snapshot->cursor++];
        snap_ptr = slice.data();
        snap_size = slice.size();
    }
    if (c.blob >= list.blobs.size() || list.blob_size(c.blob) != sizeof(BufferCopyInfo)) return;
    BufferCopyInfo info;
    std::memcpy(&info, list.blob_ptr(c.blob, sizeof(BufferCopyInfo)), sizeof info);
    static uint64_t copies = 0, failed = 0;
    Texture* t = get<Texture>(c.a[1]);
    // Octopath Traveler II: when CRIWARE Mana 1280x720 YUV->RGBA draws are skipped (unsampled on World Map),
    // also skip the 6 per-frame CopyBufferToTexture uploads (2.76 MB/frame) into their unsampled R8 YUV planes.
    static const bool skip_unused_octopath2_yuv = [] {
        if (std::strcmp(game::kInfo.id, "octopath2") != 0) return false;
        if (const char* e = std::getenv("NX_SKIP_UNUSED_YUV")) return e[0] != '0';
        return true;
    }();
    if (skip_unused_octopath2_yuv && t && t->format == 0x1 && t->levels <= 1 &&
        ((t->width == 1280 && t->height == 720) || (t->width == 640 && t->height == 360))) {
        if (GpuImage* cur = image_of(c.a[1]); cur && cur->texels) {
            const uint64_t now_ns = submit_start_ns();
            const uint64_t last_ns = t->last_sampled.load(std::memory_order_relaxed);
            if (now_ns > cur->created_ns + 500'000'000ull &&
                (!last_ns || (now_ns > last_ns && now_ns - last_ns > 300'000'000ull))) {
                return;
            }
        }
    }
    const uint8_t* src = snap_ptr ? snap_ptr : replay::guest_bytes(c.a[0]);
    const bool whole_single = t && t->levels <= 1 && t->depth <= 1 && info.dst[0] <= 0 && info.dst[1] <= 0 &&
                              info.dst[3] >= int32_t(t->width) && info.dst[4] >= int32_t(t->height);
    GpuImage* img = t && src ? fill_target(cb, c.a[1], whole_single) : nullptr;
    if (img && (img->hud || img->low_3d || img->shadow || img->half_rt)) img = nullptr;  // unscaled texels for downscaled/upscaled targets
    if (!img || !upload_region(cb, *t, *img, info.dst_view.base_level, info.dst_view.min_layer, info.dst, src,
                               replay::g_state.copy_row_stride, replay::g_state.copy_image_stride)) {
        if (++failed <= 10)
            log("nvn: buffer-to-texture copy %llx -> %llx not replayed (%s)", (unsigned long long)c.a[0],
                (unsigned long long)c.a[1], !t ? "unknown texture" : !src ? "unknown buffer address" : "no image or format");
        return;
    }
    if (t->width == 256 && t->height == 256 && t->format == 0x25) {
        static int lut_b2t = 0;
        if (lut_b2t++ < 10) {
            size_t nz = 0;
            size_t check_n = std::min<size_t>(uint64_t(std::max(info.dst[3], 1)) * std::max(info.dst[4], 1) * 4, 262144);
            if (snap_ptr) check_n = std::min(check_n, snap_size);
            for (size_t k = 0; k < check_n; k++) nz += (src[k] != 0);
            auto px = [&](int y, int x) -> uint32_t {
                uint32_t v = 0;
                if (size_t(y * 256 + x) * 4 + 4 <= check_n) std::memcpy(&v, src + size_t(y * 256 + x) * 4, 4);
                return v;
            };
            log("nvn: b2t into 256x256 f0x25 %llx: src %llx rect %d,%d %dx%dx%d nz=%zu/%zu r1=%08x/%08x r5=%08x/%08x r11=%08x/%08x r39=%08x/%08x",
                (unsigned long long)c.a[1], (unsigned long long)c.a[0], info.dst[0], info.dst[1],
                info.dst[3], info.dst[4], info.dst[5], nz, check_n,
                px(1, 0), px(1, 200), px(5, 0), px(5, 200), px(11, 0), px(11, 200), px(39, 0), px(39, 200));
        }
    }
    img->texels = true;
    img->clean_cleared = false;
    sampled_layout(cb, *img);
    if (++copies == 1 || copies % 1000 == 0)
        log("nvn: %llu buffer-to-texture copies (%llu not replayed); this one %ux%u f%#x level %u, %dx%dx%d at %d,%d,%d",
            (unsigned long long)copies, (unsigned long long)failed, t->width, t->height, t->format,
            info.dst_view.base_level, info.dst[3], info.dst[4], info.dst[5], info.dst[0], info.dst[1], info.dst[2]);
}

void replay_clear_texture(VkCommandBuffer cb, const Cmd& c, const CmdList& list) {
    if ((c.mask & 15) != 15) return;
    if (c.blob >= list.blobs.size() || list.blob_size(c.blob) != sizeof(ClearTextureInfo)) return;
    ClearTextureInfo info;
    std::memcpy(&info, list.blob_ptr(c.blob, sizeof(ClearTextureInfo)), sizeof info);
    Texture* t = get<Texture>(c.a[0]);
    GpuImage* img = t ? fill_target(cb, c.a[0]) : nullptr;
    if (!img) return;
    uint32_t level = std::min(info.view.base_level, img->levels - 1);
    uint32_t lw = std::max(1u, img->width >> level), lh = std::max(1u, img->height >> level);
    if (img->hud) {  // NX_HUD_1080: the guest rectangle, 3/2
        const int32_t x1 = hud_up_end(info.region[0] + info.region[3]), y1 = hud_up_end(info.region[1] + info.region[4]);
        info.region[0] = hud_up(info.region[0]), info.region[1] = hud_up(info.region[1]);
        info.region[3] = x1 - info.region[0], info.region[4] = y1 - info.region[1];
    }
    if (img->half_rt) {  // NX_MALI_HALF_BIG_RT: 0.5x rectangle
        const int32_t x0 = info.region[0] / 2, y0 = info.region[1] / 2;
        const int32_t x1 = (info.region[0] + info.region[3] + 1) / 2, y1 = (info.region[1] + info.region[4] + 1) / 2;
        info.region[0] = x0, info.region[1] = y0;
        info.region[3] = std::max(1, x1 - x0), info.region[4] = std::max(1, y1 - y0);
    }
    const int32_t* r = info.region;
    bool whole = r[0] <= 0 && r[1] <= 0 && r[0] + r[3] >= int32_t(lw) && r[1] + r[4] >= int32_t(lh);
    static int logged = 0;
    if (img->aspect != VK_IMAGE_ASPECT_COLOR_BIT || compressed(img->format) || !whole || (c.mask & 15) != 15) {
        if (logged++ < 10)
            log("nvn: texture clear not replayed (partial or depth): %llx %ux%u f%#x level %u, rect %d,%d %dx%d, mask %x",
                (unsigned long long)c.a[0], img->width, img->height, t->format, level, r[0], r[1], r[3], r[4], c.mask);
        return;
    }
    bool is3d = img->view_type == VK_IMAGE_VIEW_TYPE_3D;
    uint32_t layer = is3d ? 0 : std::min(uint32_t(std::max(r[2], 0)) + info.view.min_layer, img->layers - 1);
    VkImageSubresourceRange range{img->aspect, level, 1, layer, is3d ? 1u : std::clamp<uint32_t>(uint32_t(r[5]), 1, img->layers - layer)};
    VkClearColorValue v{{c.f[0], c.f[1], c.f[2], c.f[3]}};
    transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    p_vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range);
    img->texels = true;
    img->clean_cleared = false;
    sampled_layout(cb, *img);
}

void replay_buffer_to_buffer(VkCommandBuffer, const Cmd& c) {
    static uint64_t copies = 0, total_bytes = 0, failed = 0;
    const uint64_t size = c.a[2];
    if (!size) return;
    const uint8_t* src = replay::guest_bytes(c.a[0]);
    uint8_t* dst = const_cast<uint8_t*>(replay::guest_bytes(c.a[1]));
    if (!src || !dst) {
        if (++failed <= 10)
            log("nvn: buffer-to-buffer copy %llx -> %llx (%llu bytes) not replayed (%s)",
                (unsigned long long)c.a[0], (unsigned long long)c.a[1], (unsigned long long)size,
                !src ? "unknown src" : "unknown dst");
        return;
    }
    std::memmove(dst, src, size);
    replay::dedup_invalidate(dst, size);
    replay::written_cpu_write(dst, size);
    uint64_t dst_off = 0;
    if (MemoryPool* dp = pool_at_gpu(c.a[1], &dst_off))
        mark_pool_textures_dirty(dp->guest, dst_off, size, true);
    total_bytes += size;
    if (++copies == 1 || copies % 1000 == 0)
        log("nvn: %llu buffer-to-buffer copies (%llu bytes total, %llu failed)",
            (unsigned long long)copies, (unsigned long long)total_bytes, (unsigned long long)failed);
}

void replay_clear_buffer(VkCommandBuffer, const Cmd& c) {
    static uint64_t clears = 0, total_bytes = 0, failed = 0;
    const uint64_t size = c.a[1];
    if (!size) return;
    uint8_t* dst = const_cast<uint8_t*>(replay::guest_bytes(c.a[0]));
    if (!dst) {
        if (++failed <= 10)
            log("nvn: ClearBuffer %llx (%llu bytes, val=%#x) not replayed (unknown dst)",
                (unsigned long long)c.a[0], (unsigned long long)size, c.n);
        return;
    }
    frame_guest_discard(dst, size);
    const uint32_t val = c.n;
    if (val == 0) {
        std::memset(dst, 0, size);
    } else if (val == 0xffffffffu) {
        std::memset(dst, 0xff, size);
    } else {
        uint64_t words = size / 4;
        for (uint64_t i = 0; i < words; i++) std::memcpy(dst + i * 4, &val, 4);
        if (size & 3) std::memcpy(dst + words * 4, &val, size & 3);
    }
    replay::dedup_invalidate(dst, size);
    replay::written_cpu_write(dst, size);
    replay::sets_invalidate_range(dst, size);
    uint64_t dst_off = 0;
    if (MemoryPool* dp = pool_at_gpu(c.a[0], &dst_off))
        mark_pool_textures_dirty(dp->guest, dst_off, size, true);
    total_bytes += size;
    if (++clears == 1 || clears % 1000 == 0)
        log("nvn: %llu ClearBuffer calls (%llu bytes total, %llu failed)",
            (unsigned long long)clears, (unsigned long long)total_bytes, (unsigned long long)failed);
}

void replay_texture_to_buffer(VkCommandBuffer cb, const Cmd& c, const CmdList& list) {
    if (c.blob >= list.blobs.size() || list.blob_size(c.blob) != sizeof(BufferCopyInfo)) return;
    BufferCopyInfo info;
    std::memcpy(&info, list.blob_ptr(c.blob, sizeof(BufferCopyInfo)), sizeof info);
    static uint64_t copies = 0, failed = 0;
    Texture* t = get<Texture>(c.a[0]);
    uint8_t* dst = const_cast<uint8_t*>(replay::guest_bytes(c.a[1]));
    GpuImage* img = t ? image_of(c.a[0]) : nullptr;
    if (!t || !dst || !img || !img->image || img->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        if (++failed <= 10)
            log("nvn: texture-to-buffer copy %llx -> %llx skipped (%s)", (unsigned long long)c.a[0],
                (unsigned long long)c.a[1], !t ? "unknown texture" : !dst ? "unknown dst" : "no image");
        return;
    }
    const uint32_t level = std::min(info.dst_view.base_level, img->levels - 1);
    const uint32_t lw = std::max(1u, img->width >> level);
    const uint32_t lh = std::max(1u, img->height >> level);
    const bool is3d = img->view_type == VK_IMAGE_VIEW_TYPE_3D;
    const uint32_t w = uint32_t(info.dst[3] > 0 ? std::min<int32_t>(info.dst[3], int32_t(lw)) : int32_t(lw));
    const uint32_t h = uint32_t(info.dst[4] > 0 ? std::min<int32_t>(info.dst[4], int32_t(lh)) : int32_t(lh));
    const uint32_t d = uint32_t(info.dst[5] > 0 ? info.dst[5] : 1);
    const uint32_t bpp = vk_block_bytes(img->format);
    if (compressed(img->format) || !bpp || img->aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
        if (++failed <= 10)
            log("nvn: texture-to-buffer copy %llx (%ux%u f%#x) skipped (unsupported format/aspect)",
                (unsigned long long)c.a[0], w, h, t->format);
        return;
    }
    const uint64_t tight_row = uint64_t(w) * bpp;
    const uint64_t row_stride = replay::g_state.copy_row_stride;
    const uint64_t img_stride = replay::g_state.copy_image_stride;
    const uint64_t dst_row = (row_stride >= tight_row && (row_stride % bpp) == 0) ? row_stride : tight_row;
    const uint64_t dst_slice = (img_stride >= dst_row * h && (img_stride % dst_row) == 0) ? img_stride : dst_row * h;
    const uint64_t bytes = (h && d) ? (uint64_t(d - 1) * dst_slice + uint64_t(h - 1) * dst_row + tight_row) : 0;
    if (!bytes || bytes > (16ull << 20)) return;
    Upload u = upload_alloc(bytes, 16);
    if (!u.buffer || !u.ptr) return;
    transition(cb, *img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const uint32_t layer = is3d ? 0u : std::min(uint32_t(std::max(info.dst[2], 0)) + info.dst_view.min_layer, img->layers - 1);
    const uint32_t layers = is3d ? 1u : std::clamp<uint32_t>(d, 1u, img->layers - layer);
    VkBufferImageCopy r{};
    r.bufferOffset = u.offset;
    r.bufferRowLength = (dst_row > tight_row) ? uint32_t(dst_row / bpp) : 0u;
    r.bufferImageHeight = (dst_slice > dst_row * h) ? uint32_t(dst_slice / dst_row) : 0u;
    r.imageSubresource = {img->aspect, level, layer, layers};
    r.imageOffset = {std::max(0, info.dst[0]), std::max(0, info.dst[1]), is3d ? std::max(0, info.dst[2]) : 0};
    r.imageExtent = {w, h, is3d ? d : 1u};
    p_vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, u.buffer, 1, &r);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                           nullptr);
    // Explicit texture readbacks (UE4 SkyLight SH irradiance, EyeAdaptation) must NEVER be dropped by NX_EXP_NO_WB=1.
    replay::add_late_write_back({u.ptr, dst, bytes, nullptr});
    sampled_layout(cb, *img);
    static uint64_t big_copies = 0;
    if ((w > 1 || h > 1 || d > 1) && ++big_copies <= 10)
        log("nvn: texture-to-buffer readback #%llu: %llx %ux%ux%u L%u+%u f%#x -> %llx (%llu B, row=%llu img=%llu)",
            (unsigned long long)big_copies, (unsigned long long)c.a[0], w, h, d, level, layer, t->format,
            (unsigned long long)c.a[1], (unsigned long long)bytes,
            (unsigned long long)row_stride, (unsigned long long)img_stride);
    if (++copies <= 5 || copies % 1000 == 0)
        log("nvn: %llu texture-to-buffer copies (last %llx %ux%u f%#x -> %llx, %llu B)",
            (unsigned long long)copies, (unsigned long long)c.a[0], w, h, t->format,
            (unsigned long long)c.a[1], (unsigned long long)bytes);
}

NX_HLE("nvnCommandBufferCopyTextureToTexture", CopyTextureToTexture);
NX_HLE("nvnCommandBufferCopyBufferToTexture", CopyBufferToTexture);
NX_HLE("nvnCommandBufferCopyBufferToBuffer", CopyBufferToBuffer);
NX_HLE("nvnCommandBufferCopyTextureToBuffer", CopyTextureToBuffer);
NX_HLE("nvnCommandBufferClearBuffer", ClearBuffer);
NX_HLE("nvnCommandBufferSetCopyRowStride", SetCopyRowStride);
NX_HLE("nvnCommandBufferSetCopyImageStride", SetCopyImageStride);
NX_HLE("nvnCommandBufferClearTexture", ClearTexture);

}  // namespace nx::nvn
