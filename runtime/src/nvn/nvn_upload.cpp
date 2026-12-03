// Texture uploads (nvn_pipeline.h): guest pool memory into the host image, untiled, widened where the host stores a
// format wider than NVN does, and checked against what the copies read (docs/nvn/DEBUG.md #50).
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include "nvn_astc.h"
#include "nvn_pipeline.h"
#include "nvn_tiling.h"
#include "platform.h"

namespace nx::nvn {

uint64_t hash_memory(const uint8_t* p, uint64_t size);  // nvn_sampler.cpp

uint64_t tex_sample_hash(const uint8_t* p, uint64_t size) {
    if (!p || !size) return 0;
    if (size <= 192) {
        uint64_t h = hash_memory(p, size) ^ (size * 0x9E3779B97F4A7C15ull);
        for (uint64_t k = size & ~7ull; k < size; k++) h = (h ^ p[k]) * 0x100000001B3ull;
        return h ? h : 1;
    }
    constexpr uint64_t kChunk = 64;
    const uint64_t mid = (size / 2) & ~7ull;
    const uint64_t tail = (size - kChunk) & ~7ull;
    uint64_t h = hash_memory(p, kChunk) ^ (size * 0x9E3779B97F4A7C15ull);
    h ^= hash_memory(p + mid, kChunk) * 0x9E3779B97F4A7C15ull;
    h ^= hash_memory(p + tail, kChunk) * 0xC2B2AE3D27D4EB4Full;
    return h ? h : 1;
}

using namespace nx::vk;

namespace {

// R11G11B10F (NVN 0x3f) is stored as RGBA16F (nvn_format.cpp). Its channels are unsigned floats with half's 5-bit
// exponent and bias 15, and 6 (R, G) or 5 (B) mantissa bits: each is a half with the low mantissa bits zero and no
// sign, so shifting it into place is exact (Inf and NaN included). Alpha is 1. Copying the 4-byte texels as they are
// read twice the data: rows side by side, bits reinterpreted, the bottom half from other uploads (the garbage band).
void widen_r11g11b10(const uint8_t* src, uint8_t* dst, uint64_t texels) {
    for (uint64_t k = 0; k < texels; k++) {
        uint32_t v;
        std::memcpy(&v, src + k * 4, 4);
        uint16_t h[4] = {uint16_t((v & 0x7FF) << 4), uint16_t(((v >> 11) & 0x7FF) << 4),
                         uint16_t(((v >> 22) & 0x3FF) << 5), 0x3C00};
        std::memcpy(dst + k * 8, h, 8);
    }
}

// NX_FULL_UPLOAD=1: a pitch-linear texture the CPU wrote part of is uploaded whole again (bisecting).
bool full_upload() {
    static const bool on = std::getenv("NX_FULL_UPLOAD") != nullptr;
    return on;
}

// Bytes from `base` to the end of what vkCmdCopyBufferToImage reads for `r`, at `bytes` per bw x bh block.
uint64_t copy_end(const VkBufferImageCopy& r, uint64_t base, uint32_t bw, uint32_t bh, uint32_t bytes) {
    uint64_t row_blocks = ((r.bufferRowLength ? r.bufferRowLength : r.imageExtent.width) + bw - 1) / bw;
    uint64_t image_rows = ((r.bufferImageHeight ? r.bufferImageHeight : r.imageExtent.height) + bh - 1) / bh;
    uint64_t w = (r.imageExtent.width + bw - 1) / bw, h = (r.imageExtent.height + bh - 1) / bh;
    uint64_t slices = uint64_t(r.imageExtent.depth) * r.imageSubresource.layerCount;
    if (!w || !h || !slices) return r.bufferOffset - base;
    return r.bufferOffset - base + ((slices - 1) * image_rows + (h - 1)) * row_blocks * bytes + w * bytes;
}

// The copies read at most `staged` bytes from `base`, counted at the host format's size. A copy past it reads other
// uploads of the submit (or past the buffer): garbage, so the image is cleared instead. NX_NO_UPLOAD_GUARD=1: the old
// way (bisecting).
bool copies_fit(const Texture& t, const VkBufferImageCopy* r, uint32_t n, uint64_t base, uint64_t staged, uint32_t bw,
                uint32_t bh, uint32_t bytes) {
    static const bool off = std::getenv("NX_NO_UPLOAD_GUARD") != nullptr;
    uint64_t need = 0;
    for (uint32_t k = 0; k < n; k++) need = std::max(need, copy_end(r[k], base, bw, bh, bytes));
    if (off || need <= staged) return true;
    static std::set<uint32_t> logged;  // once per format
    if (logged.insert(t.format).second)
        log("nvn/vk: upload short: texture %ux%u format %#x reads %llu bytes, %llu staged: cleared instead", t.width,
            t.height, t.format, (unsigned long long)need, (unsigned long long)staged);
    return false;
}

// ASTC on a GPU without it (nvn_format.cpp): the untiled blocks of every level become RGBA8 texels, and the levels
// are re-laid out for them (each level's layers back to back, 16-byte aligned). Logged every 200 textures: count,
// bytes and CPU time, the cost of the decoder at load.
void decode_astc(uint32_t format, std::vector<uint8_t>& linear, std::vector<LinearLevel>& levels, uint32_t layers,
                 uint32_t bw, uint32_t bh, bool is_3d) {
    static uint64_t textures = 0, bytes = 0, ns = 0, invalid = 0;
    const uint64_t t0 = plat::monotonic_ns();
    const bool srgb = format >= 0x87;
    std::vector<LinearLevel> out = levels;
    uint64_t at = 0;
    for (LinearLevel& l : out) {
        const uint32_t slices = is_3d ? l.depth : layers;
        l.offset = at;
        l.layer_size = is_3d ? uint64_t(l.width) * l.height * slices * 4 : uint64_t(l.width) * l.height * 4;
        l.width_blocks = l.width, l.height_blocks = l.height;
        at += ((is_3d ? l.layer_size : l.layer_size * layers) + 15) & ~15ull;
    }
    std::vector<uint8_t> rgba(at);
    for (size_t k = 0; k < levels.size(); k++) {
        const uint32_t slices = is_3d ? levels[k].depth : layers;
        const uint64_t level_bytes = is_3d ? levels[k].layer_size : levels[k].layer_size * layers;
        if (levels[k].offset + level_bytes <= linear.size())
            invalid += astc_decode_image(linear.data() + levels[k].offset, levels[k].width, levels[k].height, slices,
                                         bw, bh, srgb, rgba.data() + out[k].offset);
    }
    linear.swap(rgba);
    levels.swap(out);
    const uint64_t spent = plat::monotonic_ns() - t0;
    note_astc_decoded(spent);  // per timing window (nvn_pipeline_cache.cpp)
    bytes += at, ns += spent;
    if (++textures % 200 == 1)
        log("nvn/vk: ASTC decoded on the CPU: %llu textures, %.1f MB, %.0f ms, %llu invalid blocks",
            (unsigned long long)textures, double(bytes) / 1e6, double(ns) / 1e6, (unsigned long long)invalid);
}

// Whether a 1 MB+ upload gets a staging buffer of its own (PHASE4.md U1). In steady state (a course frame stages ~30
// such textures, ~40 MB per second) the ring takes them: a fresh buffer each was an allocation (a kgsl ioctl that
// zero-fills), a page fault per 4 KB of the copy and a free at retire, on the replay thread. A scene load, which
// stages hundreds of MB in one submit, still gets its own buffers: past a quarter of the ring in this submit, or one
// upload over an eighth of it. NX_STAGING_MIN=0: a staging buffer for every 1 MB+ upload, as before.
bool staging_wanted(uint64_t size) {
    static const bool always = [] {
        const char* e = std::getenv("NX_STAGING_MIN");
        return e && e[0] == '0';
    }();
    uint64_t ring = frame_ring_size();
    return always || !ring || frame_upload_used() + size > ring / 2 || size > ring / 4;
}

// Which uploads may get a staging buffer at all: 1 MB and up, and, once this submit has put a quarter of the ring
// in the ring already (a scene load), 64 KB and up. NX_STAGING_LOAD=0: the 1 MB floor only, as before.
bool staging_candidate(uint64_t size) {
    static const bool load = [] {
        const char* e = std::getenv("NX_STAGING_LOAD");
        return !(e && e[0] == '0');
    }();
    if (size >= (1u << 20)) return true;
    uint64_t ring = frame_ring_size();
    return load && ring && size >= (64u << 10) && frame_upload_used() > ring / 4;
}

// Room for one texture's upload: a staging buffer of its own when it is big (or the submit already is), else the ring.
// NX_STAGING_RING=1: always the ring, as before (bisecting).
Upload texture_stage(uint64_t size) {
    static const bool ring_only = std::getenv("NX_STAGING_RING") != nullptr;
    if (!ring_only && staging_candidate(size) && staging_wanted(size)) return staging_alloc(size);
    return upload_alloc(size, 16);
}

}  // namespace

// NX_1D_IMAGES=1: NVN 1D textures as Vulkan 1D images again (they are 2D of height 1: Ryujinx samples 1D as 2D, G8).
bool vk_1d_images() {
    static const bool on = std::getenv("NX_1D_IMAGES") != nullptr;
    return on;
}

void clear_image(VkCommandBuffer cb, GpuImage& img, bool magenta) {
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageSubresourceRange r{img.aspect, 0, img.levels, 0, img.layers};
    // A block-compressed image (BC, ETC2, ASTC) cannot be cleared (VUID-vkCmdClearColorImage-image-00007): NVIDIA
    // let it pass, the Adreno 610 driver faulted the GPU at the first submit. It is left as it is, ready for copies.
    if (img.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && img.format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) return;
    if (img.aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
        VkClearColorValue v{};
        if (magenta) v = {{1.0f, 0.0f, 1.0f, 1.0f}};
        p_vkCmdClearColorImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &r);
    } else {
        VkClearDepthStencilValue v{1.0f, 0};  // far: the course passes test LESS
        p_vkCmdClearDepthStencilImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &r);
    }
    // Order the clear before any subsequent transfer write (e.g. CopyBufferToTexture -> vkCmdCopyBufferToImage)
    // in the same TRANSFER_DST_OPTIMAL layout: without a TRANSFER_WRITE -> TRANSFER_WRITE barrier, Mali-G57's
    // clear can execute after the copy and wipe the texture back to zero.
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = r;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, 1, &b);
}

// Uploads of large pitch-linear textures: the CPU-written pictures of a film (nvn_queue.cpp counts them per present).
std::atomic<uint64_t> g_linear_uploads{0};

void upload_texture(VkCommandBuffer cb, const Texture& t, GpuImage& img, uint64_t lo, uint64_t hi) {
    if (t.stride && uint64_t(t.width) * t.height >= 640 * 360) {
        g_linear_uploads++;
        static long trace = std::getenv("NX_TRACE_VIDEO") ? 3 * std::atol(std::getenv("NX_TRACE_VIDEO")) : 0;
        if (trace > 0 && trace--)  // the film's cadence (hle_movie.cpp, nvn_queue.cpp)
            log("movie trace: upload %llx %ux%u rows %llu..%llu at %.1f ms", (unsigned long long)t.memory, t.width,
                t.height, (unsigned long long)(hi == UINT64_MAX ? 0 : lo / std::max(1u, t.stride)),
                (unsigned long long)(hi == UINT64_MAX ? t.height : (hi + t.stride - 1) / std::max(1u, t.stride)),
                double(plat::monotonic_ns() % 1000000000000ull) / 1e6);
    }
    const bool was_uploaded = img.uploaded;
    img.uploaded = true;
    img.clean_cleared = false;
    if (gpu_profile_on()) gpu_profile_mark(cb, "texture uploads");
    if (!t.storage_size) return;
    static thread_local std::vector<uint8_t> virtual_bytes;
    const uint8_t* src_mem = reinterpret_cast<const uint8_t*>(t.memory);
    if (src_mem) {
        frame_guest_read(src_mem, t.storage_size);  // deferred write-backs first
    } else {
        if (t.stride || !t.pool) return;
        if (virtual_bytes.capacity() > (16ull << 20)) std::vector<uint8_t>().swap(virtual_bytes);
        if (!read_virtual_pool(t.pool, t.offset, t.storage_size, virtual_bytes)) return;
        src_mem = virtual_bytes.data();
    }
    if (!t.stride) {
        img.upload_sample_hash = tex_sample_hash(src_mem, t.storage_size);
        img.upload_storage_size = t.storage_size;
        img.last_memory = t.memory;
    }
    if (t.width == 256 && t.height == 256 && t.format == 0x25 && t.flags == 4) {
        static std::atomic<int> lut_up{0};
        if (lut_up.fetch_add(1, std::memory_order_relaxed) < 10) {
            size_t nz = 0;
            for (uint64_t k = 0; k < t.storage_size; k++) nz += (src_mem[k] != 0);
            log("nvn: upload 256x256 f0x25 flags4: mem %llx size %llu was_up=%d nz=%zu",
                (unsigned long long)t.memory, (unsigned long long)t.storage_size, int(was_uploaded), nz);
        }
    }
    if (std::getenv("NX_TRACE_UPLOADS") && t.storage_size >= (1u << 20)) {
        size_t nz = 0;
        for (uint64_t k = 0; k < t.storage_size; k += 64) nz += src_mem[k] != 0;
        log("nvn: upload %ux%u fmt %#x stride %u: %zu of %llu sampled bytes non-zero", t.width, t.height, t.format,
            t.stride, nz, (unsigned long long)(t.storage_size / 64));
    }
    uint32_t bw = 1, bh = 1, bytes = 4;
    format_block(t.format, bw, bh, bytes);
    // What the copies read per block: the host format's size (RGBA16F for R11G11B10F), else the NVN one.
    uint32_t host_bytes = vk_block_bytes(img.format) ? vk_block_bytes(img.format) : bytes;
    // NX_R11G11B10_NARROW=1: R11G11B10F copied at 4 bytes per texel, as before (the guard then clears it unless
    // NX_NO_UPLOAD_GUARD=1 too; bisecting).
    static const bool narrow = std::getenv("NX_R11G11B10_NARROW") != nullptr;
    bool widen = !narrow && t.format == 0x3f && img.format == VK_FORMAT_R16G16B16A16_SFLOAT && !img.alpha_from_r;
    static thread_local std::vector<uint8_t> linear;
    static thread_local std::vector<VkBufferImageCopy> copies;
    if (linear.capacity() > (16ull << 20)) {
        std::vector<uint8_t>().swap(linear);
    } else {
        linear.clear();
    }
    copies.clear();
    uint32_t layers = img.view_type == VK_IMAGE_VIEW_TYPE_3D ? std::max(1u, t.depth) : img.layers;
    if (img.alpha_from_r && t.stride) {  // R8 pitch-linear -> RGBA8 (255, 255, 255, R), level 0
        const uint8_t* src = src_mem;
        uint64_t rows = uint64_t(img.height) * layers;
        if (uint64_t(t.stride) * rows > t.storage_size) rows = t.storage_size / t.stride;
        // Only the rows the CPU wrote (a single layer), when the texture is already there (NX_FULL_UPLOAD=1: all).
        uint64_t y0 = 0, y1 = rows;
        if (was_uploaded && layers == 1 && !full_upload() && hi != UINT64_MAX)
            y0 = std::min(rows, lo / t.stride), y1 = std::min(rows, (hi + t.stride - 1) / t.stride);
        if (y1 <= y0) return;
        Upload u = texture_stage((y1 - y0) * img.width * 4);  // the 2048x8192 glyph atlas: 64 MB at its first upload
        for (uint64_t y = y0; y < y1; y++) {
            const uint8_t* s = src + y * t.stride;
            uint32_t* d = reinterpret_cast<uint32_t*>(u.ptr + (y - y0) * img.width * 4);
            for (uint32_t x = 0; x < img.width; x++) d[x] = 0x00FFFFFFu | (uint32_t(s[x]) << 24);
        }
        VkBufferImageCopy r{};
        r.bufferOffset = u.offset;
        r.imageSubresource = {img.aspect, 0, 0, img.layers};
        r.imageOffset = {0, int32_t(y0), 0};
        r.imageExtent = {img.width, uint32_t(std::min<uint64_t>(y1, img.height) - y0), 1};
        transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        p_vkCmdCopyBufferToImage(cb, u.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        return;
    }
    bool decode = bc_host_decode(t.format);  // nvn_bc.cpp: no BC on this GPU
    if (decode && t.stride) {
        static bool logged = false;
        if (!logged) log("nvn/vk: pitch-linear BC texture (format %#x): not decoded, cleared", t.format), logged = true;
        return clear_image(cb, img);
    }
    if (t.stride && astc_decoded(t.format)) {  // never seen: pitch-linear ASTC would need the decoder too
        log("nvn/vk: pitch-linear ASTC texture %ux%u format %#x: cleared", img.width, img.height, t.format);
        return clear_image(cb, img);
    }
    const uint32_t eff_stride = t.stride ? t.stride : (t.target == 10 ? img.width * bytes : 0u);
    if (eff_stride) {  // pitch-linear (or NVN_TEXTURE_TARGET_BUFFER): rows as they are
        uint64_t rows = (img.height + bh - 1) / bh;
        VkBufferImageCopy r{};
        r.imageSubresource = {img.aspect, 0, 0, img.layers};
        r.imageExtent = {img.width, img.height, 1};
        Upload u;
        uint64_t staged = 0;
        if (widen) {  // tightly packed RGBA16F rows; rows past the storage stay zero
            const uint8_t* src = src_mem;
            uint64_t n = rows * layers, have = std::min<uint64_t>(n, t.storage_size / eff_stride);
            uint64_t texels = std::min<uint64_t>(img.width, eff_stride / 4);
            staged = n * img.width * 8;
            u = texture_stage(staged);
            std::memset(u.ptr, 0, staged);
            for (uint64_t y = 0; y < have; y++) widen_r11g11b10(src + y * eff_stride, u.ptr + y * img.width * 8, texels);
        } else {
            uint64_t y0 = 0, y1 = rows;  // only the rows the CPU wrote, for a texture already there
            if (was_uploaded && bw == 1 && bh == 1 && layers == 1 && !full_upload() && hi != UINT64_MAX) {
                y0 = std::min(rows, lo / eff_stride), y1 = std::min(rows, (hi + eff_stride - 1) / eff_stride);
                if (y1 <= y0) return;
                r.imageOffset = {0, int32_t(y0), 0};
                r.imageExtent = {img.width, uint32_t(y1 - y0), 1};
            }
            staged = uint64_t(eff_stride) * (y1 - y0) * layers;
            u = texture_stage(staged);
            plat::fast_memcpy(u.ptr, src_mem + y0 * eff_stride, staged);
            r.bufferRowLength = eff_stride / bytes * bw;
        }
        r.bufferOffset = u.offset;
        if (!copies_fit(t, &r, 1, u.offset, staged, bw, bh, host_bytes)) return clear_image(cb, img);
        transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        p_vkCmdCopyBufferToImage(cb, u.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        return;
    }
    const bool is_3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    const uint32_t src_w = img.mip_skip ? std::max(1u, t.width) : img.width;
    const uint32_t src_h = img.mip_skip ? std::max(1u, t.height) : img.height;
    const uint32_t src_levels = img.mip_skip ? std::max(1u, t.levels) : img.levels;
    auto levels = deswizzle_texture(src_mem, t.storage_size, src_w,
                                    src_h, layers, src_levels, bw, bh, bytes, linear, t.block_height_gobs,
                                    is_3d, t.block_depth_gobs);
    if (levels.empty()) {
        log("nvn/vk: texture %ux%u format %#x: could not untile (%llu bytes)", img.width, img.height, t.format,
            (unsigned long long)t.storage_size);
        return;
    }
    if (is_3d) {
        static std::atomic<int> logged_3d_up{0};
        if (logged_3d_up.fetch_add(1, std::memory_order_relaxed) < 8) {
            if (img.width == 33 && img.height == 33 && img.depth == 33 && bytes == 4 &&
                linear.size() >= 33u * 33u * 33u * 4u) {
                auto corner = [&](uint32_t x, uint32_t y, uint32_t z) -> uint32_t {
                    uint32_t v = 0;
                    std::memcpy(&v, linear.data() + ((uint64_t(z) * 33 + y) * 33 + x) * 4, 4);
                    return v;
                };
                log("nvn/vk: 3D upload %ux%ux%u fmt %#x bh=%u bd=%u storage=%#llx corners=(0:%08x x32:%08x y32:%08x z32:%08x all32:%08x)",
                    img.width, img.height, img.depth, t.format, levels[0].block_height_gobs, levels[0].block_depth_gobs,
                    (unsigned long long)t.storage_size, corner(0, 0, 0), corner(32, 0, 0), corner(0, 32, 0),
                    corner(0, 0, 32), corner(32, 32, 32));
            } else {
                log("nvn/vk: 3D upload %ux%ux%u fmt %#x bh=%u bd=%u storage=%#llx",
                    img.width, img.height, img.depth, t.format, levels[0].block_height_gobs, levels[0].block_depth_gobs,
                    (unsigned long long)t.storage_size);
            }
        }
    }
    if (decode) {  // every level's blocks -> texels (or ASTC 4x4 blocks on Mali), tightly packed, then copied
        const bool astc_out = bc_astc_transcode(t.format);
        uint32_t tb = bc_decoded_bytes(t.format);
        uint32_t first_k = std::min<uint32_t>(img.mip_skip, uint32_t(levels.size()));
        auto level_bytes = [&](uint32_t lw, uint32_t lh, uint32_t sl) -> uint64_t {
            if (astc_out) return uint64_t((lw + 3u) / 4u) * ((lh + 3u) / 4u) * sl * 16ull;
            return uint64_t(lw) * lh * sl * tb;
        };
        uint64_t total = 0;
        for (uint32_t k = first_k; k < levels.size() && (k - first_k) < img.levels; k++) {
            uint32_t slices = is_3d ? levels[k].depth : img.layers;
            total += level_bytes(levels[k].width, levels[k].height, slices);
        }
        Upload u = texture_stage(total);
        if (!u.ptr) return;
        uint64_t at = 0;
        bool all_opaque = true;
        for (uint32_t k = first_k; k < levels.size() && (k - first_k) < img.levels; k++) {
            uint32_t slices = is_3d ? levels[k].depth : img.layers;
            bool lvl_opaque = false;
            bc_decode(t.format, linear.data() + levels[k].offset, levels[k].width, levels[k].height, slices, u.ptr + at,
                      &lvl_opaque);
            if (!lvl_opaque) all_opaque = false;
            VkBufferImageCopy r{};
            r.bufferOffset = u.offset + at;
            r.imageSubresource = {img.aspect, k - first_k, 0, is_3d ? 1u : img.layers};
            r.imageExtent = {levels[k].width, levels[k].height, is_3d ? levels[k].depth : 1u};
            copies.push_back(r);
            at += level_bytes(levels[k].width, levels[k].height, slices);
        }
        img.alpha_opaque = (all_opaque && !img.rendered) ? 1u : 2u;
        if (copies.empty()) return;
        transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        p_vkCmdCopyBufferToImage(cb, u.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()),
                                 copies.data());
        return;
    }
    if (astc_decoded(t.format)) {  // RGBA8 texels from here on
        decode_astc(t.format, linear, levels, layers, bw, bh, is_3d);
        bw = bh = 1, bytes = host_bytes = 4;
    }
    // Widened, every offset in the linear buffer doubles (level offsets are multiples of the 4-byte texel).
    uint64_t scale = widen ? 2 : 1;
    Upload u = texture_stage(linear.size() * scale);
    if (widen)
        widen_r11g11b10(linear.data(), u.ptr, linear.size() / 4);
    else
        plat::fast_memcpy(u.ptr, linear.data(), linear.size());
    for (uint32_t k = 0; k < levels.size(); k++) {
        VkBufferImageCopy r{};
        r.bufferOffset = u.offset + levels[k].offset * scale;
        r.imageSubresource = {img.aspect, k, 0, is_3d ? 1u : img.layers};
        r.imageExtent = {levels[k].width, levels[k].height, is_3d ? levels[k].depth : 1u};
        copies.push_back(r);
    }
    if (!copies_fit(t, copies.data(), uint32_t(copies.size()), u.offset, linear.size() * scale, bw, bh, host_bytes))
        return clear_image(cb, img);
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    p_vkCmdCopyBufferToImage(cb, u.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()),
                             copies.data());
}

bool upload_region(VkCommandBuffer cb, const Texture& t, GpuImage& img, uint32_t level, uint32_t layer0,
                   const int32_t region[6], const uint8_t* src, uint64_t row_stride, uint64_t image_stride) {
    img.clean_cleared = false;
    uint32_t bw = 1, bh = 1, bytes = 4;
    format_block(t.format, bw, bh, bytes);
    const bool is3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    if (img.mip_skip) {
        if (level < img.mip_skip) return true;
        level -= img.mip_skip;
    }
    level = std::min(level, img.levels - 1);
    const uint32_t lw = std::max(1u, img.width >> level), lh = std::max(1u, img.height >> level);
    const uint32_t x = uint32_t(std::max(region[0], 0)), y = uint32_t(std::max(region[1], 0));
    const uint32_t z = uint32_t(std::max(region[2], 0));
    // The source is laid out for the region as given; what lies past the level's edge is not copied.
    const uint32_t w = uint32_t(std::max(region[3], 1)), h = uint32_t(std::max(region[4], 1));
    const uint32_t d = uint32_t(std::max(region[5], 1));
    if (x >= lw || y >= lh) return true;
    const uint32_t bx = (w + bw - 1) / bw, by = (h + bh - 1) / bh;
    const uint64_t blocks = uint64_t(bx) * by * d;
    const uint64_t tight_row = uint64_t(bx) * bytes;
    const uint64_t tight_slice = tight_row * by;
    const uint64_t src_row = (row_stride && row_stride >= tight_row) ? row_stride : tight_row;
    const uint64_t src_slice = (image_stride && image_stride >= src_row * by) ? image_stride : src_row * by;
    std::vector<uint8_t> repacked;
    if (src_row != tight_row || (d > 1 && src_slice != tight_slice)) {
        repacked.resize(tight_slice * d);
        for (uint32_t s = 0; s < d; s++) {
            const uint8_t* s_base = src + s * src_slice;
            uint8_t* d_base = repacked.data() + s * tight_slice;
            for (uint32_t r = 0; r < by; r++)
                std::memcpy(d_base + r * tight_row, s_base + r * src_row, tight_row);
        }
        src = repacked.data();
    }
    const uint32_t host_bytes = vk_block_bytes(img.format) ? vk_block_bytes(img.format) : bytes;
    const bool widen = t.format == 0x3f && img.format == VK_FORMAT_R16G16B16A16_SFLOAT && !img.alpha_from_r;
    Upload u;
    uint32_t texel_w = bw, texel_h = bh;  // the staged data's block, in texels
    if (bc_astc_transcode(t.format)) {
        u = texture_stage(blocks * 16ull);
        if (!u.ptr) return false;
        bool reg_opaque = false;
        bc_decode(t.format, src, w, h, d, u.ptr, &reg_opaque);
        if (img.rendered || !reg_opaque) img.alpha_opaque = 2u;
        else if (img.alpha_opaque == 0u && x == 0 && y == 0 && w >= lw && h >= lh) img.alpha_opaque = 1u;
        texel_w = 4, texel_h = 4;
    } else if (bc_host_decode(t.format)) {
        uint32_t tb = bc_decoded_bytes(t.format);
        u = texture_stage(uint64_t(w) * h * d * tb);
        if (!u.ptr) return false;
        bool reg_opaque = false;
        bc_decode(t.format, src, w, h, d, u.ptr, &reg_opaque);
        if (img.rendered || !reg_opaque) img.alpha_opaque = 2u;
        else if (img.alpha_opaque == 0u && x == 0 && y == 0 && w >= lw && h >= lh) img.alpha_opaque = 1u;
        texel_w = texel_h = 1;
    } else if (astc_decoded(t.format)) {
        img.alpha_opaque = 2u;
        u = texture_stage(uint64_t(w) * h * d * 4);
        astc_decode_image(src, w, h, d, bw, bh, t.format >= 0x87, u.ptr);
        texel_w = texel_h = 1;
    } else if (widen) {
        img.alpha_opaque = 2u;
        u = texture_stage(blocks * 8);
        widen_r11g11b10(src, u.ptr, blocks);
    } else if (img.alpha_from_r) {  // R8 -> RGBA8 (255, 255, 255, R)
        img.alpha_opaque = 2u;
        u = texture_stage(blocks * 4);
        uint32_t* out = reinterpret_cast<uint32_t*>(u.ptr);
        for (uint64_t k = 0; k < blocks; k++) out[k] = 0x00FFFFFFu | (uint32_t(src[k]) << 24);
    } else if (host_bytes == bytes) {
        img.alpha_opaque = 2u;
        u = texture_stage(blocks * bytes);
        plat::fast_memcpy(u.ptr, src, blocks * bytes);
    } else {
        static std::set<uint32_t> logged;
        if (logged.insert(t.format).second)
            log("nvn/vk: buffer-to-texture copy into format %#x (%u bytes per block, host %u): not replayed", t.format,
                bytes, host_bytes);
        return false;
    }
    VkBufferImageCopy r{};
    r.bufferOffset = u.offset;
    r.bufferRowLength = (w + texel_w - 1) / texel_w * texel_w;
    r.bufferImageHeight = (h + texel_h - 1) / texel_h * texel_h;
    VkImageAspectFlags aspect = img.aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                    ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT)
                                    : img.aspect;
    uint32_t layer = is3d ? 0 : std::min(z + layer0, img.layers - 1);
    r.imageSubresource = {aspect, level, layer, is3d ? 1u : std::min(d, img.layers - layer)};
    r.imageOffset = {int32_t(x), int32_t(y), is3d ? int32_t(z) : 0};
    r.imageExtent = {std::min(w, lw - x), std::min(h, lh - y), is3d ? d : 1u};
    transition(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    p_vkCmdCopyBufferToImage(cb, u.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    return true;
}

}  // namespace nx::nvn
