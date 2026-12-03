// The descriptor sets of a draw or dispatch (split from nvn_draw.cpp): the textures its bindings name, resolved once
// per draw (gather_textures), the sets built from the bound state (build_sets) and bound (bind_sets), and the draw's
// shared inputs. The replay's CPU shortcuts of docs/nvn/PERF-PLAN.md live here and in nvn_draw.cpp; NX_DRAW_SLOW
// turns them off (draw_slow, nvn_draw_state.h). Everything here runs under the GPU lock, one draw at a time.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#if defined(__aarch64__)
#include <arm_acle.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#endif
#define HAS_ARM_CRC32 1
#endif

#include "nvn_draw_state.h"
#include "nvn_ultrawide.h"
#include "nvn_vk.h"

namespace nx::nvn::replay {

using namespace nx::vk;

DrawTextures g_textures;

bool draw_slow(uint32_t what) {
    static const uint32_t mask = [] {
        const char* e = std::getenv("NX_DRAW_SLOW");
        if (!e) return 0u;
        uint32_t m = 0;
        for (; *e; e++) {  // only letters of "mehsu": those; anything else (1): all
            const char* letters = "mehsu";
            const char* at = std::strchr(letters, *e);
            if (!at) return ~0u;
            m |= 1u << (at - letters);
        }
        return m ? m : ~0u;
    }();
    return (mask & what) != 0;
}

uint32_t handle_texture(uint64_t handle, uint32_t* sampler) {
    if (sampler) *sampler = uint32_t(handle >> 20) & 0xFFF;
    return uint32_t(handle & 0xFFFFF);
}

namespace {

uint64_t g_tex_ns_lock = 0;

int api_stage(ShaderStage s) { return s == ShaderStage::Fragment ? 1 : s == ShaderStage::Compute ? 5 : 0; }

// The texture and sampler a handle names in the bound pools, looked up (texture_for without its cache).
// `has_sampler`: the sampler pool had the slot (`sampler` is left alone otherwise).
void lookup_handle(uint64_t handle, uint64_t& texture, SamplerInfo& sampler, ViewInfo* view,
                   bool* has_sampler = nullptr, Texture** out_object = nullptr) {
    uint32_t sid = 0;
    uint32_t tid = handle_texture(handle, &sid);
    texture = 0;
    if (view) *view = {};
    if (out_object) *out_object = nullptr;
    static const bool kind_only = std::getenv("NX_SNAPSHOT_SHAPE") == nullptr;
    static const bool memory_rule = [] {
        const char* e = std::getenv("NX_SNAPSHOT_MEMORY");
        return !(e && e[0] == '0');
    }();
    // Single shared_lock acquisition instead of 5-6 separate get<T>() lock round-trips per handle miss.
    uint64_t t_lk0 = plat::monotonic_ns();
    std::shared_lock lk(objects_lock());
    g_tex_ns_lock += plat::monotonic_ns() - t_lk0;
    const uint64_t mark = t_replay_mark;
    auto find_typed = [&](uint64_t guest) -> Object* {
        return guest ? find_object(guest, mark) : nullptr;
    };
    auto* tp = dynamic_cast<DescriptorPool*>(find_typed(g_state.texture_pool));
    auto* sp = dynamic_cast<DescriptorPool*>(find_typed(g_state.sampler_pool));
    PoolEntry e;
    if (tp && (!pool_entry_at(g_state.texture_pool, tid, mark, e) || (!e.has && !mark_empty_old()))) {
        e = (tid < tp->tex_slots.size()) ? tp->tex_slots[tid] : PoolEntry{};
    }
    SamplerSlot ss;
    if (sp && sampler_entry_at(g_state.sampler_pool, sid, mark, ss) && ss.has) {
        sampler = ss.info;
        if (has_sampler) *has_sampler = true;
    } else if (sp && sid < sp->smp_slots.size() && sp->smp_slots[sid].has) {
        sampler = sp->smp_slots[sid].info;
        if (has_sampler) *has_sampler = true;
    }
    if (tp) {
        texture = e.texture;
        Texture* resolved = nullptr;
        if (texture) {
            Texture* now = dynamic_cast<Texture*>(find_typed(texture));
            resolved = now;
            if (e.snapshot && (!now || now->snapshot_key != e.snapshot)) {
                Texture* then = dynamic_cast<Texture*>(find_typed(e.snapshot));
                bool moved = now && then && !kind_only &&
                             (now->memory != then->memory || now->width != then->width || now->height != then->height ||
                              now->depth != then->depth || now->levels != then->levels);
                moved = moved || (now && then && memory_rule && now->memory != then->memory);
                if (then && (!now || moved || now->target != then->target || now->format != then->format)) {
                    texture = e.snapshot;
                    resolved = then;
                }
            }
        }
        if (out_object) *out_object = resolved;
        if (view && e.has_view) *view = e.view;
    }
}

}  // namespace

// NX_FRAME_SIG's watched draws: how a handle's texture slot resolves (the mark's entry against the current one).
std::string explain_texture_slot(uint64_t handle) {
    uint32_t sid = 0, tid = handle_texture(handle, &sid);
    auto* tp = get<DescriptorPool>(g_state.texture_pool);
    if (!tp) return "no pool";
    std::shared_lock lk(objects_lock());
    PoolEntry e;
    bool at_mark = pool_entry_at(g_state.texture_pool, tid, t_replay_mark, e);
    const PoolEntry* cur = (tid < tp->tex_slots.size() && tp->tex_slots[tid].has) ? &tp->tex_slots[tid] : nullptr;
    auto desc = [](uint64_t key) {
        auto o = objects().find(key);
        auto* t = o == objects().end() ? nullptr : dynamic_cast<Texture*>(o->second.get());
        char b[96];
        std::snprintf(b, sizeof b, "%llx(%ux%u f%x m%llx)", (unsigned long long)(key & 0xFFFFF), t ? t->width : 0,
                      t ? t->height : 0, t ? t->format : 0, (unsigned long long)(t ? t->memory : 0));
        return std::string(b);
    };
    char b[160];
    std::snprintf(b, sizeof b, "{id %x mark %llu now %llu: ", tid, (unsigned long long)t_replay_mark,
                  (unsigned long long)current_epoch());
    std::string s = b;
    if (at_mark) s += "at mark " + (e.has ? desc(e.texture) : std::string("empty")) + " snap " + desc(e.snapshot) + "; ";
    s += "current " + (cur ? desc(cur->texture) : std::string("none")) + " snap " +
         (cur && cur->snapshot ? desc(cur->snapshot) : std::string("none")) + "}";
    return s;
}

namespace {

// Direct-indexed texture pool slots (0..65535) and sampler pool slots (0..4095) with LAZY invalidation and
// history-incarnation tracking:
// - Dirty pool slots are invalidated in O(1) at submit start (never eagerly resolved at an older mark).
// - Any slot lazily resolved while mark < current_epoch() is recorded in g_history_tids / g_history_sids and
//   automatically invalidated when mark advances on the next submit, preventing stale textures or dangling pointers.
struct TexSlot {
    uint64_t generation = 0;
    uint64_t pool = 0;
    uint64_t texture = 0;
    Texture* object = nullptr;
    uint64_t empty_pool_seq = 0;
    ViewInfo view{};
    uint64_t last_sampled_ns = 0;
    VkImage vk_image = VK_NULL_HANDLE;
    VkImageView vk_view = VK_NULL_HANDLE;
    uint64_t vk_view_serial = 0;
    ImageShape vk_img_binding{};
    ViewInfo vk_view_info{};
};
struct SmpSlot {
    uint64_t generation = 0;
    uint64_t pool = 0;
    uint64_t empty_pool_seq = 0;
    bool has_sampler = false;
    SamplerInfo sampler{};
    VkSampler vk_sampler[4] = {};
};
constexpr uint32_t kMaxTexSlots = 65536;
constexpr uint32_t kMaxSmpSlots = 4096;
TexSlot g_tex_slots[kMaxTexSlots];
SmpSlot g_smp_slots[kMaxSmpSlots];
std::vector<uint32_t> g_active_tids;
std::vector<uint32_t> g_history_tids;
std::vector<uint32_t> g_history_sids;
uint64_t g_tex_pool_bound = 0, g_smp_pool_bound = 0;
uint64_t g_handle_generation = 1, g_handle_mark = 0, g_handle_epoch = 0;
uint64_t g_handle_obj_seq = 0, g_handle_pool_seq = 0;
uint64_t g_handle_hits = 0, g_handle_misses = 0, g_sets_skipped = 0;
uint64_t g_hreset_cap = 0, g_hreset_obj = 0, g_hreset_pool = 0, g_hempty_re = 0;
uint64_t g_tex_fast_hits = 0, g_tex_slow_draws = 0, g_tex_sampled_ready_calls = 0, g_tex_image_of_calls = 0;
uint64_t g_obj_dirty_seen = 0, g_pool_dirty_seen = 0;
uint64_t g_tex_ns_slot = 0, g_tex_ns_ready = 0;

void handles_reset() {
    g_handle_generation++;
    g_active_tids.clear();
    g_history_tids.clear();
    g_history_sids.clear();
}

static bool resolve_tex_entry_locked(DescriptorPool* tp, uint64_t tp_guest, uint32_t tid, uint64_t mark,
                                     bool kind_only, bool memory_rule,
                                     uint64_t& texture, ViewInfo* view, Texture** out_object) {
    texture = 0;
    if (view) *view = {};
    if (out_object) *out_object = nullptr;
    if (!tp) return false;
    PoolEntry e;
    bool from_history = pool_entry_at(tp_guest, tid, mark, e);
    if (!from_history || (!e.has && !mark_empty_old())) {
        e = (tid < tp->tex_slots.size()) ? tp->tex_slots[tid] : PoolEntry{};
        from_history = false;
    }
    texture = e.texture;
    Texture* resolved = nullptr;
    if (texture) {
        Texture* now = dynamic_cast<Texture*>(find_object(texture, mark));
        resolved = now;
        if (e.snapshot && (!now || now->snapshot_key != e.snapshot)) {
            Texture* then = dynamic_cast<Texture*>(find_object(e.snapshot, mark));
            bool moved = now && then && !kind_only &&
                         (now->memory != then->memory || now->width != then->width || now->height != then->height ||
                          now->depth != then->depth || now->levels != then->levels);
            moved = moved || (now && then && memory_rule && now->memory != then->memory);
            if (then && (!now || moved || now->target != then->target || now->format != then->format)) {
                texture = e.snapshot;
                resolved = then;
            }
        }
    }
    if (out_object) *out_object = resolved;
    if (view && e.has_view) *view = e.view;
    // Only mark as historical if the pool slot or Texture incarnation actually came from history (epoch > mark).
    // Current slots are already invalidated per-slot via take_pool_dirty() / take_obj_dirty(), avoiding full-cache
    // wipes on every async replay submit while the game thread advances current_epoch().
    const bool obj_hist = texture && (resolved != dynamic_cast<Texture*>(find_object(texture, 0)));
    return from_history || obj_hist;
}

static bool resolve_smp_entry_locked(DescriptorPool* sp, uint64_t sp_guest, uint32_t sid, uint64_t mark,
                                     SamplerInfo& sampler, bool* has_sampler) {
    if (has_sampler) *has_sampler = false;
    if (!sp) return false;
    SamplerSlot ss;
    if (sampler_entry_at(sp_guest, sid, mark, ss) && ss.has) {
        sampler = ss.info;
        if (has_sampler) *has_sampler = true;
        return true;
    }
    if (sid < sp->smp_slots.size() && sp->smp_slots[sid].has) {
        sampler = sp->smp_slots[sid].info;
        if (has_sampler) *has_sampler = true;
    }
    return false;
}

// Lazy O(1) invalidation of dirty pool/object slots at submit start.
bool handles_sync_to_mark(uint64_t mark, uint64_t epoch) {
    const uint64_t obj_seq = object_change_seq();
    const uint64_t pool_seq = pool_change_seq();
    if (!mark) {
        handles_reset();
        g_tex_pool_bound = 0;
        g_smp_pool_bound = 0;
        g_handle_mark = mark;
        g_handle_epoch = epoch;
        g_handle_obj_seq = obj_seq;
        g_handle_pool_seq = pool_seq;
        return true;
    }
    bool any_cleared = false;
    static std::vector<uint32_t> re_tids, re_sids;
    re_tids.clear();
    re_sids.clear();
    if (obj_seq != g_handle_obj_seq) {
        static std::vector<uint64_t> dirty_objs;
        uint64_t new_obj_seq = obj_seq;
        dirty_objs.clear();
        take_obj_dirty(dirty_objs, new_obj_seq);
        if (dirty_objs.size() > 16) std::sort(dirty_objs.begin(), dirty_objs.end());
        g_obj_dirty_seen += dirty_objs.size();
        const size_t n_obj_dirty = dirty_objs.size();
        if (n_obj_dirty > 0) {
            const bool obj_sorted = (n_obj_dirty > 16);
            auto has_dirty_obj = [&](uint64_t addr) -> bool {
                if (!addr) return false;
                if (obj_sorted) return std::binary_search(dirty_objs.begin(), dirty_objs.end(), addr);
                for (size_t d = 0; d < n_obj_dirty; d++)
                    if (dirty_objs[d] == addr) return true;
                return false;
            };
            if (has_dirty_obj(g_state.texture_pool) || has_dirty_obj(g_state.sampler_pool)) {
                g_hreset_obj++;
                handles_reset();
                any_cleared = true;
            } else {
                for (size_t idx = 0; idx < g_active_tids.size();) {
                    const uint32_t tid = g_active_tids[idx];
                    TexSlot& ts = g_tex_slots[tid];
                    if (ts.generation != g_handle_generation) {
                        g_active_tids[idx] = g_active_tids.back();
                        g_active_tids.pop_back();
                        continue;
                    }
                    if ((ts.texture && has_dirty_obj(ts.texture)) || (ts.pool && has_dirty_obj(ts.pool))) {
                        ts.generation = 0;
                        g_active_tids[idx] = g_active_tids.back();
                        g_active_tids.pop_back();
                        any_cleared = true;
                    } else {
                        idx++;
                    }
                }
            }
        }
        g_handle_obj_seq = new_obj_seq;
    }
    if (mark != g_handle_mark) {
        if (!g_history_tids.empty()) {
            for (uint32_t tid : g_history_tids) {
                if (g_tex_slots[tid].generation == g_handle_generation &&
                    g_tex_slots[tid].pool == g_state.texture_pool && g_state.texture_pool) {
                    re_tids.push_back(tid);
                }
                g_tex_slots[tid].generation = 0;
            }
            g_history_tids.clear();
            any_cleared = true;
        }
        if (!g_history_sids.empty()) {
            for (uint32_t sid : g_history_sids) {
                if (g_smp_slots[sid].generation == g_handle_generation &&
                    g_smp_slots[sid].pool == g_state.sampler_pool && g_state.sampler_pool) {
                    re_sids.push_back(sid);
                }
                g_smp_slots[sid].generation = 0;
            }
            g_history_sids.clear();
            any_cleared = true;
        }
    }
    if (pool_seq != g_handle_pool_seq) {
        static std::vector<PoolDirtySlot> dirty;
        uint64_t new_seq = pool_seq;
        dirty.clear();
        take_pool_dirty(dirty, new_seq);
        g_pool_dirty_seen += dirty.size();
        for (const PoolDirtySlot& pd : dirty) {
            if (pd.is_sampler) {
                if (pd.id < kMaxSmpSlots && g_smp_slots[pd.id].generation == g_handle_generation &&
                    g_smp_slots[pd.id].pool == pd.pool) {
                    g_smp_slots[pd.id].generation = 0;
                    if (pd.pool == g_state.sampler_pool && g_state.sampler_pool) re_sids.push_back(pd.id);
                    any_cleared = true;
                }
            } else {
                if (pd.id < kMaxTexSlots && g_tex_slots[pd.id].generation == g_handle_generation &&
                    g_tex_slots[pd.id].pool == pd.pool) {
                    g_tex_slots[pd.id].generation = 0;
                    if (pd.pool == g_state.texture_pool && g_state.texture_pool) re_tids.push_back(pd.id);
                    any_cleared = true;
                }
            }
        }
        g_handle_pool_seq = new_seq;
    }
    // Batch pre-resolve all invalidated active slots under ONE shared_lock acquisition at submit start,
    // eliminating hundreds of per-draw objects_lock() acquisitions while moving.
    if (!re_tids.empty() || !re_sids.empty()) {
        static const bool kind_only = std::getenv("NX_SNAPSHOT_SHAPE") == nullptr;
        static const bool memory_rule = [] {
            const char* e = std::getenv("NX_SNAPSHOT_MEMORY");
            return !(e && e[0] == '0');
        }();
        std::shared_lock lk(objects_lock());
        auto* tp = (!re_tids.empty() && g_state.texture_pool)
                       ? dynamic_cast<DescriptorPool*>(find_object(g_state.texture_pool, mark))
                       : nullptr;
        auto* sp = (!re_sids.empty() && g_state.sampler_pool)
                       ? dynamic_cast<DescriptorPool*>(find_object(g_state.sampler_pool, mark))
                       : nullptr;
        for (uint32_t tid : re_tids) {
            TexSlot& ts = g_tex_slots[tid];
            if (ts.generation == g_handle_generation && ts.pool == g_state.texture_pool) continue;
            ts = TexSlot{};
            ts.pool = g_state.texture_pool;
            const bool hist = resolve_tex_entry_locked(tp, g_state.texture_pool, tid, mark, kind_only, memory_rule,
                                                       ts.texture, &ts.view, &ts.object);
            ts.generation = g_handle_generation;
            if (hist) g_history_tids.push_back(tid);
        }
        for (uint32_t sid : re_sids) {
            SmpSlot& ss = g_smp_slots[sid];
            if (ss.generation == g_handle_generation && ss.pool == g_state.sampler_pool) continue;
            ss = SmpSlot{};
            ss.pool = g_state.sampler_pool;
            const bool hist = resolve_smp_entry_locked(sp, g_state.sampler_pool, sid, mark, ss.sampler, &ss.has_sampler);
            ss.generation = g_handle_generation;
            if (hist) g_history_sids.push_back(sid);
        }
    }
    g_handle_mark = mark;
    g_handle_epoch = epoch;
    return any_cleared;
}

bool resolve_handle_slots(uint64_t handle, TexSlot*& out_ts, SmpSlot*& out_ss) {
    uint64_t mark = t_replay_mark;
    if (!mark || draw_slow(kSlowHandles)) return false;
    if (mark != g_handle_mark) {
        handles_sync_to_mark(mark, current_epoch());
    }
    uint32_t sid = 0;
    uint32_t tid = handle_texture(handle, &sid);
    if (tid >= kMaxTexSlots || sid >= kMaxSmpSlots) return false;
    TexSlot& ts = g_tex_slots[tid];
    SmpSlot& ss = g_smp_slots[sid];
    // handles_sync_to_mark() invalidates every dirty (pool, id) via take_pool_dirty() and every historical slot via
    // g_history_tids/sids, so cached empty slots remain valid for the entire submit without polling pool_change_seq().
    const bool ts_ok = (ts.generation == g_handle_generation && ts.pool == g_state.texture_pool);
    const bool ss_ok = (ss.generation == g_handle_generation && ss.pool == g_state.sampler_pool);
    if (__builtin_expect(ts_ok && ss_ok, 1)) {
        g_handle_hits++;
        out_ts = &ts;
        out_ss = &ss;
        return true;
    }
    static const bool kind_only = std::getenv("NX_SNAPSHOT_SHAPE") == nullptr;
    static const bool memory_rule = [] {
        const char* e = std::getenv("NX_SNAPSHOT_MEMORY");
        return !(e && e[0] == '0');
    }();
    uint64_t t_lk0 = plat::monotonic_ns();
    std::shared_lock lk(objects_lock());
    g_tex_ns_lock += plat::monotonic_ns() - t_lk0;
    if (!ts_ok) {
        const bool was_gen = (ts.generation == g_handle_generation);
        if (was_gen && ts.pool == g_state.texture_pool) g_hempty_re++;
        auto* tp = g_state.texture_pool ? dynamic_cast<DescriptorPool*>(find_object(g_state.texture_pool, mark)) : nullptr;
        ts = TexSlot{};
        ts.pool = g_state.texture_pool;
        const bool hist = resolve_tex_entry_locked(tp, g_state.texture_pool, tid, mark, kind_only, memory_rule,
                                                   ts.texture, &ts.view, &ts.object);
        ts.generation = g_handle_generation;
        if (!was_gen) g_active_tids.push_back(tid);
        if (hist) g_history_tids.push_back(tid);
    }
    if (!ss_ok) {
        auto* sp = g_state.sampler_pool ? dynamic_cast<DescriptorPool*>(find_object(g_state.sampler_pool, mark)) : nullptr;
        ss = SmpSlot{};
        ss.pool = g_state.sampler_pool;
        const bool hist = resolve_smp_entry_locked(sp, g_state.sampler_pool, sid, mark, ss.sampler, &ss.has_sampler);
        ss.generation = g_handle_generation;
        if (hist) g_history_sids.push_back(sid);
    }
    g_handle_misses++;
    out_ts = &ts;
    out_ss = &ss;
    return true;
}

// Pre-resolve any missed (tid, sid) slots for a draw's handles under ONE shared_lock acquisition.
void prefill_handle_slots_batch(const uint64_t* handles, size_t n_handles) {
    uint64_t mark = t_replay_mark;
    if (!mark || draw_slow(kSlowHandles) || n_handles == 0) return;
    if (mark != g_handle_mark) {
        handles_sync_to_mark(mark, current_epoch());
    }
    uint32_t miss_tids[32];
    uint32_t miss_sids[32];
    size_t n_mt = 0, n_ms = 0;
    for (size_t i = 0; i < n_handles; i++) {
        uint32_t sid = 0;
        uint32_t tid = handle_texture(handles[i], &sid);
        if (tid < kMaxTexSlots) {
            const TexSlot& ts = g_tex_slots[tid];
            if (!(ts.generation == g_handle_generation && ts.pool == g_state.texture_pool)) {
                bool dup = false;
                for (size_t j = 0; j < n_mt; j++) if (miss_tids[j] == tid) { dup = true; break; }
                if (!dup && n_mt < 32) miss_tids[n_mt++] = tid;
            }
        }
        if (sid < kMaxSmpSlots) {
            const SmpSlot& ss = g_smp_slots[sid];
            if (!(ss.generation == g_handle_generation && ss.pool == g_state.sampler_pool)) {
                bool dup = false;
                for (size_t j = 0; j < n_ms; j++) if (miss_sids[j] == sid) { dup = true; break; }
                if (!dup && n_ms < 32) miss_sids[n_ms++] = sid;
            }
        }
    }
    if (n_mt == 0 && n_ms == 0) return;
    static const bool kind_only = std::getenv("NX_SNAPSHOT_SHAPE") == nullptr;
    static const bool memory_rule = [] {
        const char* e = std::getenv("NX_SNAPSHOT_MEMORY");
        return !(e && e[0] == '0');
    }();
    uint64_t t_lk0 = plat::monotonic_ns();
    std::shared_lock lk(objects_lock());
    g_tex_ns_lock += plat::monotonic_ns() - t_lk0;
    auto* tp = (n_mt && g_state.texture_pool) ? dynamic_cast<DescriptorPool*>(find_object(g_state.texture_pool, mark)) : nullptr;
    auto* sp = (n_ms && g_state.sampler_pool) ? dynamic_cast<DescriptorPool*>(find_object(g_state.sampler_pool, mark)) : nullptr;
    for (size_t i = 0; i < n_mt; i++) {
        const uint32_t tid = miss_tids[i];
        TexSlot& ts = g_tex_slots[tid];
        const bool was_gen = (ts.generation == g_handle_generation);
        if (was_gen && ts.pool == g_state.texture_pool) g_hempty_re++;
        ts = TexSlot{};
        ts.pool = g_state.texture_pool;
        const bool hist = resolve_tex_entry_locked(tp, g_state.texture_pool, tid, mark, kind_only, memory_rule,
                                                   ts.texture, &ts.view, &ts.object);
        ts.generation = g_handle_generation;
        if (!was_gen) g_active_tids.push_back(tid);
        if (hist) g_history_tids.push_back(tid);
        g_handle_misses++;
    }
    for (size_t i = 0; i < n_ms; i++) {
        const uint32_t sid = miss_sids[i];
        SmpSlot& ss = g_smp_slots[sid];
        ss = SmpSlot{};
        ss.pool = g_state.sampler_pool;
        const bool hist = resolve_smp_entry_locked(sp, g_state.sampler_pool, sid, mark, ss.sampler, &ss.has_sampler);
        ss.generation = g_handle_generation;
        if (hist) g_history_sids.push_back(sid);
    }
}

// Host data every draw binds (the support buffer, c[0]) is the same for most draws of a submit, and was built and
// copied for each stage of each draw (~11 KB per draw). DEBUG.md #30's rule stands: dedup shares bytes by address, so
// only bytes that do not change during the submit may go through it, and the stack copies these were built in did.
// Here each distinct content gets a block of its own for the submit, found by what it is made from, and dedup keeps
// one upload of it. The blocks are reused from sets_begin_submit on, where dedup starts over too.
struct SupportBlock {
    float width = 0, height = 0, scale = 1;  // the key: support_buffer_set_viewport's arguments
    uint64_t low_tex_mask = 0;               // fragment texture bindings (128+k) sampling a low_3d image
    float tex_scale = 1;
    SupportBuffer sb;
};
struct ConstantsBlock {
    int hw = 0;         // the key: the Maxwell stage (vertex 0, fragment 4) and the stage's storage bindings,
    Range storage[16];  // all driver_constants reads outside compute
    std::array<uint8_t, 0x1000> bytes;
    uint64_t upload_gen = 0;
    VkDescriptorBufferInfo upload_info{};
};
constexpr size_t kBlocks = 256;  // was 32: prevents >32 skinned vertex SSBO states in a submit from falling back to 4 KB/draw copies
std::vector<std::unique_ptr<SupportBlock>> g_support;
std::vector<std::unique_ptr<ConstantsBlock>> g_constants;
size_t g_support_used = 0, g_constants_used = 0;
static ConstantsBlock* s_last_const_block[2] = {};
static uint32_t s_last_const_block_ver[2] = {};

const SupportBuffer* support_block(float width, float height, float scale, uint64_t low_tex_mask = 0,
                                   float tex_scale = 1.0f) {
    for (size_t k = 0; k < g_support_used; k++)
        if (std::memcmp(&g_support[k]->width, &width, 4) == 0 && std::memcmp(&g_support[k]->height, &height, 4) == 0 &&
            g_support[k]->scale == scale && g_support[k]->low_tex_mask == low_tex_mask &&
            (low_tex_mask == 0 || g_support[k]->tex_scale == tex_scale))
            return &g_support[k]->sb;
    if (g_support_used == kBlocks) return nullptr;
    if (g_support_used == g_support.size()) g_support.push_back(std::make_unique<SupportBlock>());
    SupportBlock& b = *g_support[g_support_used++];
    b.width = width, b.height = height, b.scale = scale;
    b.low_tex_mask = low_tex_mask, b.tex_scale = tex_scale;
    b.sb = support_buffer_defaults();
    support_buffer_set_viewport(b.sb, width, height, false, scale);
    for (uint64_t m = low_tex_mask; m; m &= m - 1) {
        unsigned idx = unsigned(__builtin_ctzll(m));
        b.sb.render_scale[1 + idx][0] = tex_scale;
    }
    return &b.sb;
}

ConstantsBlock* constants_block_obj(ShaderStage stage, int st) {
    if (stage == ShaderStage::Compute) return nullptr;  // its table also lists the uniform blocks; a few per frame
    int hw = stage == ShaderStage::Fragment ? 4 : 0;
    const Range* key = g_state.storage[st];
    if (st >= 0 && st < 2 && s_last_const_block[st] && s_last_const_block[st]->hw == hw) {
        if (s_last_const_block_ver[st] == g_storage_state_version[st]) {
            return s_last_const_block[st];
        }
        if (std::memcmp(s_last_const_block[st]->storage, key, sizeof(s_last_const_block[st]->storage)) == 0) {
            s_last_const_block_ver[st] = g_storage_state_version[st];
            return s_last_const_block[st];
        }
    }
    for (size_t k = 0; k < g_constants_used; k++) {
        if (g_constants[k]->hw == hw && std::memcmp(g_constants[k]->storage, key, sizeof g_constants[k]->storage) == 0) {
            if (st >= 0 && st < 2) {
                s_last_const_block[st] = g_constants[k].get();
                s_last_const_block_ver[st] = g_storage_state_version[st];
            }
            return g_constants[k].get();
        }
    }
    if (g_constants_used == kBlocks) return nullptr;
    if (g_constants_used == g_constants.size()) g_constants.push_back(std::make_unique<ConstantsBlock>());
    ConstantsBlock& b = *g_constants[g_constants_used++];
    b.hw = hw;
    std::memcpy(b.storage, key, sizeof b.storage);
    b.bytes = driver_constants(stage, st);
    b.upload_gen = 0;
    if (st >= 0 && st < 2) {
        s_last_const_block[st] = &b;
        s_last_const_block_ver[st] = g_storage_state_version[st];
    }
    return &b;
}

// The buffer a descriptor points to: `bytes` copied into the upload buffer (at least 16 bytes, zero padded).
// Storage buffers written by compute shaders go back to guest memory after the submit (the GPU's writes are what the
// game and later work read; WriteBack in nvn_vk.h). One copy per written range, shared by the later work of the
// submit (nvn_written.cpp); g_write_backs: NX_COMPUTE_SEPARATE=1, a copy per binding.
std::vector<WriteBack> g_write_backs;
bool all_write_backs() {  // NX_WRITE_BACK_ALL=1: every compute storage binding, written or not (bisecting)
    static const bool on = std::getenv("NX_WRITE_BACK_ALL") != nullptr;
    return on;
}

// Zero padding after bound data (4 KB for uniform blocks, 64 KB for dynamically indexed ones and storage buffers) exists
// because Metal does not bound-check. Where the GPU has robustBufferAccess (Vulkan on Intel, NVIDIA, Adreno: every
// device but MoltenVK) a read past a binding's range returns 0 by itself, so the padding is pure CPU cost (a memset
// and a copy of up to 64 KB per unique block: ~6 MB per frame in gameplay on the Intel iGPU, 30% of the replay thread).
// NX_PAD_BUFFERS=1 brings the padding back (bisecting); Apple always pads.
uint64_t pad_min(uint64_t want) {
    static const bool pad = [] {
#if defined(__APPLE__)
        return true;
#else
        return std::getenv("NX_PAD_BUFFERS") != nullptr || !vk_features().robustBufferAccess;
#endif
    }();
    return pad ? want : 16;
}

// guest: the bytes are guest memory (a copy is shared by later draws of the submit); host scratch data (the support
// buffer, c[0]: on the stack, at the same address for every draw) is copied every time (docs/nvn/DEBUG.md #30).
VkDescriptorBufferInfo buffer_of(VkCommandBuffer cb, const void* bytes, uint64_t size, uint64_t min_size = 16,
                                 bool write_back = false, bool guest = true) {
    uint64_t n = std::max<uint64_t>((size + 15) & ~15ull, min_size);
    const auto* p = static_cast<const uint8_t*>(bytes);
    if (!write_back && guest) {
        g_upload_kind = kUploadBlock;
        Upload u = read_upload(cb, p, size, n, 256);
        g_upload_kind = kUploadOther;
        return {u.buffer, u.offset, n};
    }
    if (write_back && p && size && !written_separate()) {
        Upload u = written_bind(cb, p, size, n);
        return {u.buffer, u.offset, n};
    }
    Upload u = upload_alloc(n, 256);
    std::memset(u.ptr, 0, n);
    if (bytes && size) std::memcpy(u.ptr, bytes, size);
    // Only what a compute shader may have written goes back. Host scratch data came here too and was "written back"
    // after the submit to the stack address it had been built at (the support buffer and c[0] of every stage of every
    // draw, into a dead frame; with NX_ASYNC_GPU from whichever thread retired the submit). NX_DRAW_SLOW keeps that.
    if (bytes && size && (write_back || draw_slow(kSlowUploads)))
        g_write_backs.push_back({u.ptr, const_cast<uint8_t*>(static_cast<const uint8_t*>(bytes)), size});
    return {u.buffer, u.offset, n};
}

struct TexelViewResult {
    VkBufferView view = VK_NULL_HANDLE;
    uint64_t uid = 0;
};

struct SubmitTexelView {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0, range = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkBufferView view = VK_NULL_HANDLE;
    uint64_t uid = 0;
    uint64_t gen = 0;
};
constexpr uint32_t kSubmitTexelSlots = 8192;
SubmitTexelView s_submit_texel_table[kSubmitTexelSlots];
uint64_t s_submit_texel_gen = 1;
constexpr uint32_t kPersistTexelBuckets = 4096;
SubmitTexelView s_persist_texel_table[kPersistTexelBuckets][2];
uint64_t s_texel_view_uid = 1000;

inline uint64_t texel_view_hash(VkBuffer buf, uint64_t offset, uint64_t range, VkFormat fmt) {
    uint64_t bbits = 0;
    std::memcpy(&bbits, &buf, sizeof buf);
    uint64_t h = bbits * 0x9E3779B97F4A7C15ull;
    h ^= (offset + 0x517CC1B727220A95ull) * 0xBF58476D1CE4E5B9ull;
    h ^= (range + (uint64_t(uint32_t(fmt)) << 32)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

VkFormat spirv_image_format_to_vk(uint32_t fmt) {
    switch (fmt) {
        case 1: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case 2: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case 3: return VK_FORMAT_R32_SFLOAT;
        case 4: return VK_FORMAT_R8G8B8A8_UNORM;
        case 5: return VK_FORMAT_R8G8B8A8_SNORM;
        case 6: return VK_FORMAT_R32G32_SFLOAT;
        case 7: return VK_FORMAT_R16G16_SFLOAT;
        case 8: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case 9: return VK_FORMAT_R16_SFLOAT;
        case 10: return VK_FORMAT_R16G16B16A16_UNORM;
        case 11: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case 12: return VK_FORMAT_R16G16_UNORM;
        case 13: return VK_FORMAT_R8G8_UNORM;
        case 14: return VK_FORMAT_R16_UNORM;
        case 15: return VK_FORMAT_R8_UNORM;
        case 21: return VK_FORMAT_R32G32B32A32_SINT;
        case 22: return VK_FORMAT_R16G16B16A16_SINT;
        case 23: return VK_FORMAT_R8G8B8A8_SINT;
        case 24: return VK_FORMAT_R32_SINT;
        case 25: return VK_FORMAT_R32G32_SINT;
        case 26: return VK_FORMAT_R16G16_SINT;
        case 27: return VK_FORMAT_R8G8_SINT;
        case 28: return VK_FORMAT_R16_SINT;
        case 29: return VK_FORMAT_R8_SINT;
        case 30: return VK_FORMAT_R32G32B32A32_UINT;
        case 31: return VK_FORMAT_R16G16B16A16_UINT;
        case 32: return VK_FORMAT_R8G8B8A8_UINT;
        case 33: return VK_FORMAT_R32_UINT;
        case 34: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        case 35: return VK_FORMAT_R32G32_UINT;
        case 36: return VK_FORMAT_R16G16_UINT;
        case 37: return VK_FORMAT_R8G8_UINT;
        case 38: return VK_FORMAT_R16_UINT;
        case 39: return VK_FORMAT_R8_UINT;
        default: return VK_FORMAT_UNDEFINED;
    }
}

VkFormat pick_texel_format(const Texture* tx, const ImageShape& shape, bool storage) {
    VkFormat fmt = tx ? vk_format(tx->format) : VK_FORMAT_UNDEFINED;
    if (fmt == VK_FORMAT_UNDEFINED && shape.format) fmt = spirv_image_format_to_vk(shape.format);
    auto fallback = [&]() -> VkFormat {
        if (shape.component == ScalarType::Uint) return VK_FORMAT_R32_UINT;
        if (shape.component == ScalarType::Sint) return VK_FORMAT_R32_SINT;
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    };
    if (fmt == VK_FORMAT_UNDEFINED) fmt = fallback();
    if (vk_physical() && p_vkGetPhysicalDeviceFormatProperties) {
        const VkFormatFeatureFlags need =
            storage ? VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT : VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
        static VkFormatFeatureFlags s_buf_feat[256] = {};
        static uint8_t s_buf_feat_ok[256] = {};
        VkFormatFeatureFlags feats = 0;
        const uint32_t fi = uint32_t(fmt);
        if (fi < 256 && s_buf_feat_ok[fi]) {
            feats = s_buf_feat[fi];
        } else {
            VkFormatProperties fp{};
            p_vkGetPhysicalDeviceFormatProperties(vk_physical(), fmt, &fp);
            feats = fp.bufferFeatures;
            if (fi < 256) s_buf_feat[fi] = feats, s_buf_feat_ok[fi] = 1;
        }
        if ((feats & need) == 0) fmt = fallback();
    }
    return fmt;
}

TexelViewResult dummy_texel_view(VkFormat fmt) {
    static VkBuffer s_dummy_buf = VK_NULL_HANDLE;
    static VkDeviceMemory s_dummy_mem = VK_NULL_HANDLE;
    static std::vector<std::pair<VkFormat, TexelViewResult>> s_dummies;
    for (const auto& [f, r] : s_dummies)
        if (f == fmt) return r;
    VkDevice dev = vk_device();
    if (!s_dummy_buf) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = 256;
        bi.usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (p_vkCreateBuffer(dev, &bi, nullptr, &s_dummy_buf) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            p_vkGetBufferMemoryRequirements(dev, s_dummy_buf, &req);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = upload_memory_type(req.memoryTypeBits);
            void* p = nullptr;
            if (p_vkAllocateMemory(dev, &ai, nullptr, &s_dummy_mem) == VK_SUCCESS &&
                p_vkBindBufferMemory(dev, s_dummy_buf, s_dummy_mem, 0) == VK_SUCCESS &&
                p_vkMapMemory(dev, s_dummy_mem, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) {
                std::memset(p, 0, 256);
            }
        }
    }
    VkBufferView bv = VK_NULL_HANDLE;
    if (s_dummy_buf) {
        VkBufferViewCreateInfo vi{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
        vi.buffer = s_dummy_buf;
        vi.format = fmt;
        vi.offset = 0;
        vi.range = 256;
        p_vkCreateBufferView(dev, &vi, nullptr, &bv);
    }
    TexelViewResult res{bv, ++s_texel_view_uid};
    s_dummies.push_back({fmt, res});
    return res;
}

TexelViewResult texel_buffer_view(VkCommandBuffer cb, uint64_t texture, const ImageShape& shape, bool storage,
                                  Texture* tx_hint = nullptr) {
    static const struct TexelLimits {
        uint64_t min_align;
        uint64_t max_elems;
    } lim = [] {
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
        return TexelLimits{std::max<uint64_t>(props.limits.minTexelBufferOffsetAlignment, 16),
                           std::max<uint64_t>(props.limits.maxTexelBufferElements, 65536)};
    }();
    Texture* tx = tx_hint ? tx_hint : (texture ? get<Texture>(texture) : nullptr);
    VkFormat fmt = pick_texel_format(tx, shape, storage);
    uint32_t elem_bytes = vk_block_bytes(fmt);
    if (!elem_bytes) elem_bytes = 4;
    const uint8_t* ptr = nullptr;
    if (tx) {
        if (tx->memory) ptr = reinterpret_cast<const uint8_t*>(tx->memory);
        else if (tx->gpu) ptr = guest_bytes(tx->gpu);
    }
    if (!tx || !ptr) {
        static int dummy_logs = 0;
        if (dummy_logs++ < 10)
            log("nvn/vk: texel_buffer_view dummy (tex=%llx tx=%d mem=%llx gpu=%llx fmt=%d storage=%d)",
                (unsigned long long)texture, tx ? 1 : 0, tx ? (unsigned long long)tx->memory : 0ull,
                tx ? (unsigned long long)tx->gpu : 0ull, int(fmt), storage ? 1 : 0);
        return dummy_texel_view(fmt);
    }

    uint64_t copy_size = tx->width ? uint64_t(tx->width) * elem_bytes : tx->storage_size;
    if (!copy_size) copy_size = elem_bytes;
    if (tx->storage_size && copy_size > tx->storage_size) copy_size = tx->storage_size;
    constexpr uint64_t kMaxTexelCopy = 64ull << 20;
    if (copy_size > kMaxTexelCopy) copy_size = kMaxTexelCopy;
    static int ok_logs = 0;
    if (ok_logs++ < 15)
        log("nvn/vk: texel_buffer_view #%d tex=%llx w=%u fmt=0x%x->%d elem=%u stor=%llu copy=%llu storage=%d",
            ok_logs, (unsigned long long)texture, tx->width, tx->format, int(fmt), elem_bytes,
            (unsigned long long)tx->storage_size, (unsigned long long)copy_size, storage ? 1 : 0);

    VkDescriptorBufferInfo info = buffer_of(cb, ptr, copy_size, elem_bytes, storage, true);
    if (!info.buffer || (info.offset % lim.min_align) != 0) {
        uint64_t al = std::max<uint64_t>(lim.min_align, 256);
        uint64_t padded = std::max<uint64_t>((copy_size + 15) & ~15ull, elem_bytes);
        Upload u = upload_alloc(padded, al);
        std::memset(u.ptr, 0, padded);
        std::memcpy(u.ptr, ptr, copy_size);
        if (storage) g_write_backs.push_back({u.ptr, const_cast<uint8_t*>(ptr), copy_size});
        info = {u.buffer, u.offset, padded};
    }

    uint64_t max_bytes = lim.max_elems * elem_bytes;
    uint64_t range = std::min<uint64_t>(info.range, max_bytes);
    range = (range / elem_bytes) * elem_bytes;
    if (range < elem_bytes) range = elem_bytes;

    const uint64_t tv_h = texel_view_hash(info.buffer, info.offset, range, fmt);
    const bool persist = is_buffer_cache_buffer(info.buffer);
    if (persist) {
        SubmitTexelView* ways = s_persist_texel_table[tv_h & (kPersistTexelBuckets - 1)];
        for (int w = 0; w < 2; w++) {
            const SubmitTexelView& sv = ways[w];
            if (sv.view != VK_NULL_HANDLE && sv.buffer == info.buffer && sv.offset == info.offset &&
                sv.range == range && sv.format == fmt) {
                if (w == 1) std::swap(ways[0], ways[1]);
                return {ways[0].view, ways[0].uid};
            }
        }
    } else {
        const uint32_t base = uint32_t(tv_h) & (kSubmitTexelSlots - 1);
        for (uint32_t step = 0; step < 16; step++) {
            const SubmitTexelView& sv = s_submit_texel_table[(base + step) & (kSubmitTexelSlots - 1)];
            if (sv.gen != s_submit_texel_gen) break;
            if (sv.buffer == info.buffer && sv.offset == info.offset && sv.range == range && sv.format == fmt)
                return {sv.view, sv.uid};
        }
    }

    VkBufferViewCreateInfo vi{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    vi.buffer = info.buffer;
    vi.format = fmt;
    vi.offset = info.offset;
    vi.range = range;
    VkBufferView bv = VK_NULL_HANDLE;
    if (p_vkCreateBufferView(vk_device(), &vi, nullptr, &bv) != VK_SUCCESS || !bv) {
        static int logged = 0;
        if (logged++ < 10)
            log("nvn/vk: vkCreateBufferView failed (fmt=%d off=%llu range=%llu), using dummy",
                int(fmt), (unsigned long long)info.offset, (unsigned long long)range);
        return dummy_texel_view(fmt);
    }
    uint64_t uid = ++s_texel_view_uid;
    if (persist) {
        SubmitTexelView* ways = s_persist_texel_table[tv_h & (kPersistTexelBuckets - 1)];
        if (ways[1].view != VK_NULL_HANDLE) defer_buffer_view(ways[1].view);
        ways[1] = ways[0];
        ways[0] = {info.buffer, info.offset, range, fmt, bv, uid, 1};
    } else {
        defer_buffer_view(bv);
        const uint32_t base = uint32_t(tv_h) & (kSubmitTexelSlots - 1);
        for (uint32_t step = 0; step < 16; step++) {
            SubmitTexelView& sv = s_submit_texel_table[(base + step) & (kSubmitTexelSlots - 1)];
            if (sv.gen != s_submit_texel_gen) {
                sv = {info.buffer, info.offset, range, fmt, bv, uid, s_submit_texel_gen};
                break;
            }
        }
    }
    return {bv, uid};
}

inline uint64_t resolve_binding_handle(int st, const DescriptorBinding& b) {
    const NvnMeaning& m = b.nvn;
    if (m.source == NvnSource::SamplerBinding && m.index >= 0 && m.index < 32)
        return g_state.textures[st][m.index];
    if (m.source == NvnSource::ImageBinding && m.index >= 0 && m.index < 16)
        return g_state.images[st][m.index];
    if (m.source == NvnSource::HandleInUniform && m.bank >= 3 && m.bank - 3 < 18) {
        const Range& r = g_state.uniforms[st][m.bank - 3];
        const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
        if (p && uint64_t(m.word) * 4 + 4 <= r.size)
            return *reinterpret_cast<const uint32_t*>(p + m.word * 4);
        return 0;
    }
    if (m.source == NvnSource::SeparateBinding) {
        uint64_t tex_h = 0, smp_h = 0;
        if (m.bank == 2) {
            if (m.index >= 0 && m.index < 128) tex_h = g_state.separate_textures[st][m.index];
            else if (m.word >= 8 && (m.word - 8) % 2 == 0 && (m.word - 8) / 2 < 32)
                tex_h = g_state.textures[st][(m.word - 8) / 2];
        } else if (m.bank >= 3 && m.bank - 3 < 18) {
            const Range& r = g_state.uniforms[st][m.bank - 3];
            const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
            if (p && uint64_t(m.word) * 4 + 4 <= r.size)
                tex_h = *reinterpret_cast<const uint32_t*>(p + m.word * 4);
        }
        if (!tex_h) return 0;
        if (m.sampler_bank == 2) {
            if (m.sampler_index >= 0 && m.sampler_index < 32) smp_h = g_state.separate_samplers[st][m.sampler_index];
        } else if (m.sampler_bank >= 3 && m.sampler_bank - 3 < 18) {
            const Range& r = g_state.uniforms[st][m.sampler_bank - 3];
            const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
            if (p && uint64_t(m.sampler_word) * 4 + 4 <= r.size)
                smp_h = *reinterpret_cast<const uint32_t*>(p + m.sampler_word * 4);
        }
        uint64_t tid = tex_h & 0xFFFFFull;
        uint64_t sid_bits = smp_h & 0xFFF00000ull;
        if (!sid_bits && (smp_h & 0xFFFull)) sid_bits = (smp_h & 0xFFFull) << 20;
        return tid | sid_bits;
    }
    return 0;
}

// The sets being built: scratch kept from draw to draw (three vectors, one of them ~130 KB, were allocated per draw).
struct SetWrite {  // one write of a set, as the set cache compares it
    uint32_t binding = 0, type = 0;
    uint64_t a = 0, b = 0, c = 0;  // buffer, offset, range; or view, sampler, layout; or texel view, uid, 0
};
struct Descriptors {
    VkDescriptorSet sets[4] = {};
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<uint8_t> set_index;  // the set of each write (its dstSet is filled when the set is known)
    std::vector<VkDescriptorBufferInfo> buffers;
    std::vector<VkDescriptorImageInfo> images;
    std::vector<VkBufferView> texel_views;
    std::vector<SetWrite> key;  // scratch for the set cache
    SetWrite set_keys[4][64];
    uint8_t set_counts[4] = {};
    bool direct_keys = false;
    uint64_t dynamic = 0;              // set 0 bindings given a dynamic offset (ProgramLayout::dynamic)
    uint32_t dynamic_offset[64] = {};  // their ring offsets, by binding
    uint64_t dynamic_ssbo = 0;         // set 1 bindings given a dynamic offset (ProgramLayout::dynamic_ssbo)
    uint32_t dynamic_ssbo_offset[64] = {};
};
Descriptors g_sets;

// The set cache (docs/nvn/android-perf/PLAN.md R3): a set with the same layout and the same writes as one made earlier
// in this submit is that set. Every draw allocated and wrote up to four sets (~1,500 allocations and ~5,000 writes per
// course frame), most of it driver time on Adreno; texture sets repeat across the draws of a material, and buffer sets
// whenever dedup gave the same ring offsets. Sets come from the submit's pool and are reset with it, so entries live
// one submit (sets_begin_submit). The writes are compared in full, not by hash only. NX_SET_CACHE=0: off.
struct CachedSet {
    uint64_t generation = 0, hash = 0;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    uint32_t at = 0, n = 0;  // its writes in g_set_arena
    VkDescriptorSet set = VK_NULL_HANDLE;
};
constexpr uint32_t kSetSlots = 32768;  // was 8192: supports dense draw scenes without early cutoff
CachedSet g_set_cache[kSetSlots];
std::vector<SetWrite> g_set_arena;
uint64_t g_set_generation = 1, g_set_hits = 0, g_set_misses = 0;
uint32_t g_set_used = 0;

constexpr uint32_t kSet1Slots = 32768;  // separate Set 1 (SSBO) cache so compute skinning ring churn never wipes Set 0 / Set 2
CachedSet g_set1_cache[kSet1Slots];
std::vector<SetWrite> g_set1_arena;
uint64_t g_set1_generation = 1;
uint32_t g_set1_used = 0;

#if defined(HAS_ARM_CRC32)
__attribute__((target("crc")))
static inline uint64_t hash_step_crc32(uint64_t h, uint64_t v) {
    uint32_t lo = __crc32cd(static_cast<uint32_t>(h), v);
    uint32_t hi = __crc32cd(static_cast<uint32_t>(h >> 32), v ^ 0x9E3779B97F4A7C15ull);
    return (uint64_t(hi) << 32) | lo;
}
#endif

static inline uint64_t hash_step(uint64_t h, uint64_t v) {
#if defined(HAS_ARM_CRC32)
#if defined(__linux__) || defined(__ANDROID__)
    static const bool s_has_crc32 = (getauxval(AT_HWCAP) & (1UL << 7)) != 0;
    if (__builtin_expect(s_has_crc32, 1)) return hash_step_crc32(h, v);
#else
    return hash_step_crc32(h, v);
#endif
#endif
    return (h ^ v) * 0x100000001B3ull ^ (h >> 31);
}

bool set_cache_on() {
    static const bool on = [] {
        const char* e = std::getenv("NX_SET_CACHE");
        return !(e && e[0] == '0') && !draw_slow(kSlowEmptySets);
    }();
    return on;
}

template <typename H>
uint64_t handle_bits(H h) {
    uint64_t v = 0;
    std::memcpy(&v, &h, sizeof h < sizeof v ? sizeof h : sizeof v);
    return v;
}

template <typename H>
H bits_handle(uint64_t v) {
    H h{};
    std::memcpy(&h, &v, sizeof h < sizeof v ? sizeof h : sizeof v);
    return h;
}

void append_write_from_key(Descriptors& d, uint32_t k, const SetWrite& sw, VkDescriptorSet dst_set) {
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = dst_set;
    w.dstBinding = sw.binding;
    w.descriptorCount = 1;
    w.descriptorType = VkDescriptorType(sw.type);
    if (k < 2) {
        d.buffers.push_back({bits_handle<VkBuffer>(sw.a), sw.b, sw.c});
        w.pBufferInfo = &d.buffers.back();
    } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
               w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
        d.texel_views.push_back(bits_handle<VkBufferView>(sw.a));
        w.pTexelBufferView = &d.texel_views.back();
    } else {
        d.images.push_back({bits_handle<VkSampler>(sw.b), bits_handle<VkImageView>(sw.a), VkImageLayout(sw.c)});
        w.pImageInfo = &d.images.back();
    }
    d.writes.push_back(w);
}

static bool set2_reuse_on() {
    static int s_state = -1;
    int st = s_state;
    if (__builtin_expect(st < 0, 0)) {
        const char* e = std::getenv("NX_SET2_REUSE");
        st = (e && e[0] == '0') ? 0 : 1;
        s_state = st;
    }
    return st != 0;
}

static VkDescriptorSetLayout s_last_set2_layout = VK_NULL_HANDLE;
static uint64_t s_last_set2_gen = 0;
static VkDescriptorSet s_last_set2 = VK_NULL_HANDLE;
static uint64_t s_last_set2_serial = ~0ull;  // g_textures.serial the stored set was built for

struct LastResolvedSet {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    uint64_t gen = 0;
    uint64_t hash = 0;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint32_t arena_at = 0, arena_n = 0;
};
constexpr uint32_t kLastResolvedSlots = 512;
static LastResolvedSet s_last_resolved[4][kLastResolvedSlots][2];

struct ShaderTexBindingsSlot {
    const ShaderInfo* sh0 = nullptr;
    const ShaderInfo* sh1 = nullptr;
    size_t n_sh = 0;
    uint32_t need_break = 0;
    bool has_uniform_handle = false;
    bool all_fast_ready = false;
    std::vector<std::pair<const ShaderInfo*, const DescriptorBinding*>> bindings;
    std::vector<uint64_t> handles;
    std::vector<ResolvedTexture> resolved;
    uint64_t tex_pool = 0, smp_pool = 0;
    bool biased = false;
    uint64_t submit_gen = 0;
    uint64_t handle_gen = 0;
    uint64_t vf_serial = 0;
    uint64_t fxaa_gen = 0;
    uint64_t checked_submit_ns = 0;
    uint64_t checked_pass_ser = UINT64_MAX;
    uint32_t checked_pass_wrt = UINT32_MAX;
    VkDescriptorSet last_set0 = VK_NULL_HANDLE;
    VkDescriptorSetLayout last_set0_layout = VK_NULL_HANDLE;
    uint64_t last_set0_gen = 0;
    uint32_t last_set0_arena_at = 0;
    uint8_t last_set0_count = 0;
    VkDescriptorSet last_set1 = VK_NULL_HANDLE;
    VkDescriptorSetLayout last_set1_layout = VK_NULL_HANDLE;
    uint64_t last_set1_gen = 0;
    uint32_t last_set1_arena_at = 0;
    uint8_t last_set1_count = 0;
    VkDescriptorSet last_set2 = VK_NULL_HANDLE;
    VkDescriptorSetLayout last_set2_layout = VK_NULL_HANDLE;
    uint64_t last_set2_gen = 0;
    uint64_t last_set2_serial = ~0ull;
};
constexpr size_t kShaderTexBuckets = 256;
static ShaderTexBindingsSlot s_sh_cache[kShaderTexBuckets][2];
static ShaderTexBindingsSlot* s_active_sh_slot = nullptr;

struct SlotBufferCache {
    uint64_t address = 0;
    const uint8_t* host_p = nullptr;
    uint64_t copy_size = 0;
    uint64_t size = 0;
    uint64_t min_size = 0;
    uint64_t gen = 0;
    bool overlaps = false;
    VkDescriptorBufferInfo info{};
};
static SlotBufferCache s_ubo_cache[2][18] = {};
static SlotBufferCache s_ssbo_cache[2][16] = {};
static uint32_t s_ubo_valid_mask[2] = {};
static uint32_t s_ssbo_valid_mask[2] = {};
static const uint8_t* s_ubo_lo = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);
static const uint8_t* s_ubo_hi = nullptr;
static const uint8_t* s_ssbo_lo = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);
static const uint8_t* s_ssbo_hi = nullptr;

constexpr size_t kAddrUboCacheSlots = 256;
static SlotBufferCache s_addr_ubo_cache[kAddrUboCacheSlots];
static uint64_t s_addr_ubo_valid_words[kAddrUboCacheSlots / 64] = {};
static uint32_t s_addr_ubo_group_mask = 0;
static uint64_t s_addr_ubo_page_bloom = 0;

inline uint64_t ubo_bloom_bit(const uint8_t* p) {
    const uintptr_t pg = reinterpret_cast<uintptr_t>(p) >> 16;
    return 1ull << ((pg ^ (pg >> 6)) & 63);
}

struct SupportUploadCache {
    float vw = -1.0f, vh = -1.0f, scale = -1.0f, tex_scale = 1.0f;
    uint64_t low_tex_mask = 0;
    uint64_t gen = 0;
    VkDescriptorBufferInfo info{};
};
static SupportUploadCache s_support_cache{};

struct ConstDataCache {
    const ShaderInfo* shader = nullptr;
    uint64_t gen = 0;
    VkDescriptorBufferInfo info{};
};
static ConstDataCache s_const_data_cache[2]{};

// d.sets from the cache or newly made, the writes of the cached ones dropped and the rest pointed at their new sets.
void resolve_sets(const ProgramLayout& layout) {
    Descriptors& d = g_sets;
    uint16_t set_indices[4][64];
    uint8_t legacy_counts[4] = {};
    bool overflow = false;
    if (!d.direct_keys) {
        if (d.writes.empty()) {
            for (uint32_t k = 0; k < 4; k++) {
                if (k == 2 && d.sets[2] != VK_NULL_HANDLE) continue;
                d.sets[k] = VK_NULL_HANDLE;
            }
            return;
        }
        for (size_t i = 0; i < d.writes.size(); i++) {
            uint8_t s = d.set_index[i];
            if (s < 4) {
                if (legacy_counts[s] < 64) {
                    set_indices[s][legacy_counts[s]++] = static_cast<uint16_t>(i);
                } else {
                    overflow = true;
                    break;
                }
            }
        }
    }
    for (uint32_t k = 0; k < 4; k++) {
        if (d.sets[k] != VK_NULL_HANDLE) {
            g_set_hits++;
            continue;
        }
        d.sets[k] = VK_NULL_HANDLE;
        const SetWrite* key_ptr = nullptr;
        uint32_t key_n = 0;
        if (d.direct_keys) {
            key_n = d.set_counts[k];
            if (!key_n) continue;
            key_ptr = d.set_keys[k];
        } else {
            if (!overflow && !legacy_counts[k]) continue;
            d.key.clear();
            auto push_from_write = [&](const VkWriteDescriptorSet& w) {
                SetWrite e;
                e.binding = w.dstBinding, e.type = uint32_t(w.descriptorType);
                if (w.pBufferInfo)
                    e.a = handle_bits(w.pBufferInfo->buffer), e.b = w.pBufferInfo->offset, e.c = w.pBufferInfo->range;
                else if (w.pTexelBufferView)
                    e.a = handle_bits(*w.pTexelBufferView), e.b = 0, e.c = 0;
                else if (w.pImageInfo)
                    e.a = handle_bits(w.pImageInfo->imageView), e.b = handle_bits(w.pImageInfo->sampler),
                    e.c = uint64_t(w.pImageInfo->imageLayout);
                d.key.push_back(e);
            };
            if (!overflow) {
                d.key.reserve(legacy_counts[k]);
                for (uint8_t j = 0; j < legacy_counts[k]; j++) push_from_write(d.writes[set_indices[k][j]]);
            } else {
                for (size_t i = 0; i < d.writes.size(); i++)
                    if (d.set_index[i] == k) push_from_write(d.writes[i]);
            }
            if (d.key.empty()) continue;
            key_ptr = d.key.data();
            key_n = uint32_t(d.key.size());
        }

        const bool is_set1 = (k == 1);
        const uint64_t cur_set_gen = is_set1 ? g_set1_generation : g_set_generation;
        CachedSet* const cache_table = is_set1 ? g_set1_cache : g_set_cache;
        const uint32_t cache_mask = (is_set1 ? kSet1Slots : kSetSlots) - 1;
        const uint32_t cache_limit = (is_set1 ? kSet1Slots : kSetSlots) / 2;
        uint32_t& cache_used = is_set1 ? g_set1_used : g_set_used;
        std::vector<SetWrite>& cache_arena = is_set1 ? g_set1_arena : g_set_arena;

        uint64_t h = handle_bits(layout.sets[k]) * 0x9E3779B97F4A7C15ull;
        for (uint32_t j = 0; j < key_n; j++) {
            const SetWrite& e = key_ptr[j];
            for (uint64_t v : {uint64_t(e.binding) << 32 | e.type, e.a, e.b, e.c})
                h = hash_step(h, v);
        }

        const uint32_t lr_idx = uint32_t(((h >> 32) ^ (h >> 16) ^ h) & (kLastResolvedSlots - 1));
        LastResolvedSet* lr_ways = s_last_resolved[k][lr_idx];
        uint32_t resolved_arena_at = 0;
        for (uint32_t w = 0; w < 2; w++) {
            const LastResolvedSet& lr = lr_ways[w];
            if (lr.gen == cur_set_gen && lr.hash == h && lr.layout == layout.sets[k] &&
                lr.set != VK_NULL_HANDLE && lr.arena_n == key_n &&
                lr.arena_at + lr.arena_n <= cache_arena.size() &&
                std::memcmp(&cache_arena[lr.arena_at], key_ptr, key_n * sizeof(SetWrite)) == 0) {
                d.sets[k] = lr.set;
                resolved_arena_at = lr.arena_at;
                g_set_hits++;
                if (w == 1) std::swap(lr_ways[0], lr_ways[1]);
                break;
            }
        }
        if (d.sets[k]) {
            if (s_active_sh_slot && d.direct_keys) {
                if (k == 0) {
                    s_active_sh_slot->last_set0 = d.sets[0];
                    s_active_sh_slot->last_set0_layout = layout.sets[0];
                    s_active_sh_slot->last_set0_gen = cur_set_gen;
                    s_active_sh_slot->last_set0_arena_at = resolved_arena_at;
                    s_active_sh_slot->last_set0_count = uint8_t(key_n);
                } else if (k == 1) {
                    s_active_sh_slot->last_set1 = d.sets[1];
                    s_active_sh_slot->last_set1_layout = layout.sets[1];
                    s_active_sh_slot->last_set1_gen = cur_set_gen;
                    s_active_sh_slot->last_set1_arena_at = resolved_arena_at;
                    s_active_sh_slot->last_set1_count = uint8_t(key_n);
                }
            }
            continue;
        }

        CachedSet* slot = nullptr;
        uint32_t hit_at = 0, hit_n = 0;
        for (uint32_t probe = uint32_t(h >> 32);; probe++) {
            CachedSet& c = cache_table[probe & cache_mask];
            if (c.generation != cur_set_gen) {
                slot = &c;
                break;
            }
            if (c.hash == h && c.layout == layout.sets[k] && c.n == key_n &&
                std::memcmp(&cache_arena[c.at], key_ptr, key_n * sizeof(SetWrite)) == 0) {
                d.sets[k] = c.set, hit_at = c.at, hit_n = c.n, g_set_hits++;
                break;
            }
        }
        if (d.sets[k]) {
            lr_ways[1] = lr_ways[0];
            lr_ways[0] = {layout.sets[k], cur_set_gen, h, d.sets[k], hit_at, hit_n};
            if (s_active_sh_slot && d.direct_keys) {
                if (k == 0) {
                    s_active_sh_slot->last_set0 = d.sets[0];
                    s_active_sh_slot->last_set0_layout = layout.sets[0];
                    s_active_sh_slot->last_set0_gen = cur_set_gen;
                    s_active_sh_slot->last_set0_arena_at = hit_at;
                    s_active_sh_slot->last_set0_count = uint8_t(hit_n);
                } else if (k == 1) {
                    s_active_sh_slot->last_set1 = d.sets[1];
                    s_active_sh_slot->last_set1_layout = layout.sets[1];
                    s_active_sh_slot->last_set1_gen = cur_set_gen;
                    s_active_sh_slot->last_set1_arena_at = hit_at;
                    s_active_sh_slot->last_set1_count = uint8_t(hit_n);
                }
            }
            continue;
        }
        d.sets[k] = is_set1 ? ssbo_descriptor_set(layout.sets[k]) : descriptor_set(layout.sets[k]);
        g_set_misses++;

        if (d.direct_keys) {
            if (d.sets[k]) {
                if (d.buffers.capacity() < 256) d.buffers.reserve(256);
                if (d.images.capacity() < 256) d.images.reserve(256);
                if (d.texel_views.capacity() < 256) d.texel_views.reserve(256);
                if (d.writes.capacity() < 512) d.writes.reserve(512);
                for (uint32_t j = 0; j < key_n; j++) append_write_from_key(d, k, key_ptr[j], d.sets[k]);
            }
        } else if (!overflow) {
            for (uint8_t j = 0; j < legacy_counts[k]; j++)
                d.writes[set_indices[k][j]].dstSet = d.sets[k];
        } else {
            for (size_t i = 0; i < d.writes.size(); i++)
                if (d.set_index[i] == k) d.writes[i].dstSet = d.sets[k];
        }

        if (!d.sets[k] || cache_used >= cache_limit) continue;
        const uint32_t new_at = uint32_t(cache_arena.size());
        *slot = {cur_set_gen, h, layout.sets[k], new_at, key_n, d.sets[k]};
        cache_arena.insert(cache_arena.end(), key_ptr, key_ptr + key_n);
        cache_used++;
        lr_ways[1] = lr_ways[0];
        lr_ways[0] = {layout.sets[k], cur_set_gen, h, d.sets[k], new_at, key_n};
        if (s_active_sh_slot && d.direct_keys) {
            if (k == 0) {
                s_active_sh_slot->last_set0 = d.sets[0];
                s_active_sh_slot->last_set0_layout = layout.sets[0];
                s_active_sh_slot->last_set0_gen = cur_set_gen;
                s_active_sh_slot->last_set0_arena_at = new_at;
                s_active_sh_slot->last_set0_count = uint8_t(key_n);
            } else if (k == 1) {
                s_active_sh_slot->last_set1 = d.sets[1];
                s_active_sh_slot->last_set1_layout = layout.sets[1];
                s_active_sh_slot->last_set1_gen = cur_set_gen;
                s_active_sh_slot->last_set1_arena_at = new_at;
                s_active_sh_slot->last_set1_count = uint8_t(key_n);
            }
        }
    }
    if (d.sets[2] != VK_NULL_HANDLE) {
        s_last_set2 = d.sets[2];
        s_last_set2_layout = layout.sets[2];
        s_last_set2_gen = g_set_generation;
        s_last_set2_serial = g_textures.serial;
        if (s_active_sh_slot) {
            s_active_sh_slot->last_set2 = d.sets[2];
            s_active_sh_slot->last_set2_layout = layout.sets[2];
            s_active_sh_slot->last_set2_gen = g_set_generation;
            s_active_sh_slot->last_set2_serial = g_textures.serial;
        }
    }
    if (!d.direct_keys) {
        size_t kept = 0;  // the writes of new sets only
        for (size_t i = 0; i < d.writes.size(); i++)
            if (d.writes[i].dstSet) d.writes[kept++] = d.writes[i];
        d.writes.resize(kept);
    }
}

static bool s_slice_ubo0_active = false;
static uint32_t s_slice_ubo0_val = 0;

}  // namespace

void set_slice_ubo0_override(bool active, uint32_t word0) {
    s_slice_ubo0_active = active;
    s_slice_ubo0_val = word0;
}

std::vector<WriteBack>& separate_write_backs() { return g_write_backs; }

void texture_for(uint64_t handle, uint64_t& texture, SamplerInfo& sampler, ViewInfo* view) {
    TexSlot* ts = nullptr;
    SmpSlot* ss = nullptr;
    if (!resolve_handle_slots(handle, ts, ss)) return lookup_handle(handle, texture, sampler, view);
    texture = ts->texture;
    if (ss->has_sampler) sampler = ss->sampler;
    if (view) *view = ts->view;
}

// Descriptor sets for a program's stages from the bound state: buffers (sets 0/1), textures (set 2, g_textures as
// gather_textures left them), storage images (set 3). Records uploads and layout changes, so it runs outside render
// passes when textures or images need them. A set is allocated when its first binding is written: the sets no stage
// declares anything in (usually two of the four) are neither allocated nor bound.
void build_sets(VkCommandBuffer cb, const std::vector<const ShaderInfo*>& shaders, const ProgramLayout& layout) {
    Descriptors& d = g_sets;
    if (draw_slow(kSlowScratch)) {
        d = Descriptors{};
    } else {
        if (!d.writes.empty()) d.writes.clear();
        if (!d.set_index.empty()) d.set_index.clear();
        if (!d.buffers.empty()) d.buffers.clear();
        if (!d.images.empty()) d.images.clear();
        if (!d.texel_views.empty()) d.texel_views.clear();
    }
    d.set_counts[0] = d.set_counts[1] = d.set_counts[2] = d.set_counts[3] = 0;
    d.dynamic = 0;
    d.dynamic_ssbo = 0;
    const bool every_set = draw_slow(kSlowEmptySets), shared = !draw_slow(kSlowUploads), cached = set_cache_on();
    d.direct_keys = cached && !every_set;
    auto alloc_set_k = [&](uint32_t k) {
        return k == 1 ? ssbo_descriptor_set(layout.sets[k]) : descriptor_set(layout.sets[k]);
    };
    for (int k = 0; k < 4; k++) d.sets[k] = every_set ? alloc_set_k(uint32_t(k)) : VK_NULL_HANDLE;
    auto set_of = [&](uint32_t k) {  // with the set cache, made (or found) in bind_sets
        d.set_index.push_back(uint8_t(k));
        if (cached) return VkDescriptorSet(VK_NULL_HANDLE);
        if (!d.sets[k]) d.sets[k] = alloc_set_k(k);
        return d.sets[k];
    };
    auto& writes = d.writes;
    auto& buffers = d.buffers;
    auto& images = d.images;
    if (!d.direct_keys) buffers.reserve(1024), images.reserve(1024), d.texel_views.reserve(256), writes.reserve(2048);  // pointers into them are kept
    ShaderTexBindingsSlot* const cs_slot = d.direct_keys ? s_active_sh_slot : nullptr;
    bool set0_slot_match = !s_slice_ubo0_active && cs_slot && cs_slot->last_set0 != VK_NULL_HANDLE &&
                           cs_slot->last_set0_gen == g_set_generation &&
                           cs_slot->last_set0_layout == layout.sets[0] &&
                           cs_slot->last_set0_count > 0 &&
                           cs_slot->last_set0_arena_at + cs_slot->last_set0_count <= g_set_arena.size();
    bool set1_slot_match = cs_slot && cs_slot->last_set1 != VK_NULL_HANDLE &&
                           cs_slot->last_set1_gen == g_set1_generation &&
                           cs_slot->last_set1_layout == layout.sets[1] &&
                           cs_slot->last_set1_count > 0 &&
                           cs_slot->last_set1_arena_at + cs_slot->last_set1_count <= g_set1_arena.size();
    const SetWrite* const prev_set0_keys = set0_slot_match ? &g_set_arena[cs_slot->last_set0_arena_at] : nullptr;
    const SetWrite* const prev_set1_keys = set1_slot_match ? &g_set1_arena[cs_slot->last_set1_arena_at] : nullptr;
    auto materialize_fallback = [&]() {
        if (!d.direct_keys) return;
        d.direct_keys = false;
        set0_slot_match = set1_slot_match = false;
        buffers.reserve(1024), images.reserve(1024), d.texel_views.reserve(256), writes.reserve(2048);
        for (uint32_t sk = 0; sk < 4; sk++) {
            for (uint8_t j = 0; j < d.set_counts[sk]; j++)
                append_write_from_key(d, sk, d.set_keys[sk][j], set_of(sk));
            d.set_counts[sk] = 0;
        }
    };
    VkExtent2D pe = pass_extent();
    const float low_scale = low_3d_scale();
    float fallback_w = g_low_3d_target ? (pe.width ? float(pe.width) : float(low_3d_down(960))) : 1280.0f;
    float fallback_h = g_low_3d_target ? (pe.height ? float(pe.height) : float(low_3d_down(540))) : 720.0f;
    float vw = g_state.has_viewport ? float(g_state.viewport[2]) : fallback_w;
    float vh = g_state.has_viewport ? float(g_state.viewport[3]) : fallback_h;
    if (g_uw_wide && g_state.has_viewport) {  // NX_ULTRAWIDE: the viewport the shaders see is the widened one
        int32_t x = g_state.viewport[0], w = g_state.viewport[2];
        uw_span(x, w, UINT32_MAX);
        vw = float(w);
    }
    if (g_low_3d_target && g_state.has_viewport) {
        vw *= low_scale;
        vh *= low_scale;
    } else if (g_half_rt_target && g_state.has_viewport) {
        vw *= 0.5f;
        vh *= 0.5f;
    }
    const float scale = g_hud_target ? hud_scale() : g_half_rt_target ? 0.5f : g_low_3d_target ? low_scale : 1.0f;  // NX_HUD_1080 / NX_MALI_HALF_BIG_RT / NX_LOW_3D: the shaders' render scale (gl_FragCoord)
    // Populate render_scale[1 + (binding - 128)] for any bound fragment texture backed by a low_3d downscaled target
    // so Ryujinx's ApplyScale() helper scales OpImageFetch coordinates to match the downscaled G-buffer/HDR extent.
    uint64_t low_tex_mask = 0;
    if (low_3d_on()) {
        const auto& tb = g_textures.active_bindings();
        const auto& tr = g_textures.active_resolved();
        const size_t n = std::min(tb.size(), tr.size());
        for (size_t i = 0; i < n; i++) {
            if (tb[i].first->stage == ShaderStage::Fragment && tr[i].gpu_image && tr[i].gpu_image->low_3d) {
                uint32_t b = tb[i].second->binding;
                if (b >= 128 && b < 192) low_tex_mask |= 1ull << (b - 128);
            }
        }
    }
    const uint64_t cur_gen = dedup_generation();
    SupportBuffer sb;  // built when a binding gets a copy of its own
    bool sb_built = false;
    auto support = [&]() -> VkDescriptorBufferInfo {
        if (shared && s_support_cache.gen == cur_gen &&
            s_support_cache.vw == vw && s_support_cache.vh == vh && s_support_cache.scale == scale &&
            s_support_cache.low_tex_mask == low_tex_mask &&
            (low_tex_mask == 0 || s_support_cache.tex_scale == low_scale)) {
            return s_support_cache.info;
        }
        const SupportBuffer* block = shared ? support_block(vw, vh, scale, low_tex_mask, low_scale) : nullptr;
        if (block) {
            Upload u = dedup_upload(reinterpret_cast<const uint8_t*>(block), sizeof sb, sizeof sb, 256);
            VkDescriptorBufferInfo info{u.buffer, u.offset, sizeof sb};
            s_support_cache = {vw, vh, scale, low_scale, low_tex_mask, cur_gen, info};
            return info;
        }
        if (!sb_built) {
            sb = support_buffer_defaults();
            support_buffer_set_viewport(sb, vw, vh, false, scale);
            for (uint64_t m = low_tex_mask; m; m &= m - 1) {
                unsigned idx = unsigned(__builtin_ctzll(m));
                sb.render_scale[1 + idx][0] = low_scale;
            }
            sb_built = true;
        }
        return buffer_of(cb, &sb, sizeof sb, 16, false, false);
    };
    // A storage binding's bytes, and whether this stage writes them (Compute, or rasterizer_discard VS / vs->cs).
    auto storage = [](const ShaderInfo* s, const DescriptorBinding& b, int st, const uint8_t*& p, uint64_t& size) {
        const Range& r = b.nvn.index >= 0 && b.nvn.index < 16 ? g_state.storage[st][b.nvn.index] : Range{};
        p = r.address ? guest_bytes(r.address) : nullptr;
        size = p ? std::min<uint64_t>(r.size, 16ull << 20) : 0;
        const bool can_write = s->stage == ShaderStage::Compute ||
                               (s->stage == ShaderStage::Vertex && g_state.rasterizer_discard);
        return can_write &&
               (all_write_backs() || (b.binding < 64 && written_storage_bindings(s) >> b.binding & 1));
    };
    // The written ranges first (nvn_written.cpp): two bindings of one dispatch that meet get one copy, and bindings
    // that read what the dispatch writes see it, as on the GPU.
    if (shaders.size() == 1 &&
        (shaders[0]->stage == ShaderStage::Compute ||
         (shaders[0]->stage == ShaderStage::Vertex && g_state.rasterizer_discard &&
          written_storage_bindings(shaders[0]) != 0))) {
        const ShaderInfo* s = shaders[0];
        const int st = api_stage(s->stage);
        for (const DescriptorBinding& b : s->refl.bindings) {
            if (b.set >= 2) break;
            const uint8_t* p;
            uint64_t size;
            if (b.nvn.source == NvnSource::StorageBuffer && storage(s, b, st, p, size) &&
                p && size && !written_separate()) {
                written_bind(cb, p, size, std::max<uint64_t>((size + 15) & ~15ull, pad_min(0x10000)));
                if (s->stage == ShaderStage::Vertex) {
                    static uint32_t vs_wb_logs = 0;
                    if (vs_wb_logs++ < 8)
                        log("nvn: rasterizer_discard VS %s written_bind s%d (%llu bytes)",
                            s->hash.c_str(), b.nvn.index, (unsigned long long)size);
                }
            }
        }
    }
    for (const ShaderInfo* s : shaders) {
        int st = api_stage(s->stage);
        for (const DescriptorBinding& b : s->refl.bindings) {
            if (b.set >= 2) break;  // bindings are sorted by (set, binding)
            VkDescriptorBufferInfo info{};
            switch (b.nvn.source) {
                case NvnSource::SupportBuffer: info = support(); break;
                case NvnSource::ConstantData: {
                    const bool const_ready = s->control_ready.load(std::memory_order_acquire);
                    if (shared && const_ready && st < 2 && s_const_data_cache[st].shader == s && s_const_data_cache[st].gen == cur_gen) {
                        info = s_const_data_cache[st].info;
                    } else if (const_ready) {
                        info = buffer_of(cb, s->constants.data(), s->constants.size());
                        if (shared && st < 2) s_const_data_cache[st] = {s, cur_gen, info};
                    } else {
                        info = buffer_of(cb, nullptr, 0x1000, 16, false, false);
                    }
                    break;
                }
                case NvnSource::UniformBlock:
                case NvnSource::UniformAsStorage: {
                    const Range& r = b.nvn.index >= 0 && b.nvn.index < 18 ? g_state.uniforms[st][b.nvn.index] : Range{};
                    const uint64_t max_pad = pad_min(0x10000);
                    const uint64_t want_min = max_pad == 16 ? 16 : pad_min((b.set == 0 && b.binding < 64 && ((s->masks_known ? s->dynamic_uniforms : dynamic_uniform_bindings(s)) >> b.binding & 1)) ? 0x10000 : 0x1000);
                    if (s_slice_ubo0_active && st == 0 && b.nvn.index == 0) {
                        const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
                        const uint64_t raw_sz = p ? std::min<uint64_t>(r.size, 0x10000) : 0;
                        const uint64_t copy_sz = std::max<uint64_t>(raw_sz, 16);
                        std::vector<uint8_t> patched(copy_sz, 0);
                        if (p && raw_sz) std::memcpy(patched.data(), p, raw_sz);
                        std::memcpy(patched.data(), &s_slice_ubo0_val, 4);
                        info = buffer_of(cb, patched.data(), copy_sz, want_min, false, false);
                        break;
                    }
                    const size_t ac_base = ((r.address >> 4) ^ (r.address >> 12)) & (kAddrUboCacheSlots - 1);
                    if (shared && st < 2 && b.nvn.index >= 0 && b.nvn.index < 18 && r.address) {
                        SlotBufferCache& slot = s_ubo_cache[st][b.nvn.index];
                        if (slot.address == r.address && slot.size == r.size && slot.min_size == want_min &&
                            slot.gen == cur_gen) {
                            info = slot.info;
                            break;
                        }
                        bool addr_hit = false;
                        for (size_t step = 0; step < 4; step++) {
                            const SlotBufferCache& ac = s_addr_ubo_cache[(ac_base + step) & (kAddrUboCacheSlots - 1)];
                            if (ac.address == r.address && ac.size == r.size && ac.min_size == want_min &&
                                ac.gen == cur_gen) {
                                info = ac.info;
                                slot = ac;
                                if (ac.host_p) s_ubo_valid_mask[st] |= (1u << b.nvn.index);
                                addr_hit = true;
                                break;
                            }
                        }
                        if (addr_hit) break;
                    }
                    const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
                    // Reads past the bound size return 0 on Maxwell and garbage on Metal (a UI shader read c3[10]
                    // of a 0x90-byte block and wrote Inf): the bound data goes in a zero-padded 4 KB at least.
                    // Banks the shader indexes with a computed value (clamped to 64 KB, nvn_spirv_patch.cpp): all
                    // 64 KB, so every read past the data returns 0 as on Maxwell.
                    if (static const bool tr8 = std::getenv("NX_TRACE_C8") != nullptr; tr8 && s->stage == ShaderStage::Fragment && b.nvn.index == 5 && p) {
                        static int shown = 0;
                        if (shown++ % 5000 == 0) {  // tile light counts of the uber shaders' c8: word at 8196 + tile * 256
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
                            std::string line;
                            uint32_t nonzero = 0;
                            for (uint32_t t = 0; t < 144 && (8196 + t * 256 + 4) <= r.size; t++) {
                                uint32_t c = w[(8196 + t * 256) / 4];
                                nonzero += c != 0;
                                if (t < 24) line += " " + std::to_string(c);
                            }
                            uint64_t nz = 0, first = UINT64_MAX;
                            for (uint64_t k = 0; k < r.size / 4; k++)
                                if (w[k]) nz++, first = std::min<uint64_t>(first, k);
                            log("c8 @%llx: fs %s size %llu overlaps_written %d tiles with lights %u; nonzero words %llu first at %lld; counts:%s",
                                (unsigned long long)r.address, s->hash.c_str(), (unsigned long long)r.size, int(written_overlaps(p, r.size)), nonzero,
                                (unsigned long long)nz, (long long)first, line.c_str());
                        }
                    }
                    const uint64_t copy_sz = p ? std::min<uint64_t>(r.size, 0x10000) : 0;
                    info = buffer_of(cb, p, copy_sz, want_min);
                    if (shared && st < 2 && b.nvn.index >= 0 && b.nvn.index < 18 && r.address && p) {
                        s_ubo_cache[st][b.nvn.index] = {r.address, p, copy_sz, r.size, want_min, cur_gen, false, info};
                        s_ubo_valid_mask[st] |= (1u << b.nvn.index);
                        if (p < s_ubo_lo) s_ubo_lo = p;
                        if (p + copy_sz > s_ubo_hi) s_ubo_hi = p + copy_sz;
                        size_t put_idx = ac_base;
                        for (size_t step = 0; step < 4; step++) {
                            size_t cand = (ac_base + step) & (kAddrUboCacheSlots - 1);
                            if (s_addr_ubo_cache[cand].gen != cur_gen || s_addr_ubo_cache[cand].address == 0) {
                                put_idx = cand;
                                break;
                            }
                        }
                        s_addr_ubo_cache[put_idx] = s_ubo_cache[st][b.nvn.index];
                        const size_t w = put_idx >> 6;
                        s_addr_ubo_valid_words[w] |= 1ull << (put_idx & 63);
                        s_addr_ubo_group_mask |= 1u << w;
                        if ((reinterpret_cast<uintptr_t>(p) >> 16) == ((reinterpret_cast<uintptr_t>(p + copy_sz) - 1) >> 16))
                            s_addr_ubo_page_bloom |= ubo_bloom_bit(p);
                        else
                            s_addr_ubo_page_bloom = ~0ull;
                    }
                    break;
                }
                case NvnSource::StorageBuffer: {
                    const Range& r = b.nvn.index >= 0 && b.nvn.index < 16 ? g_state.storage[st][b.nvn.index] : Range{};
                    const uint64_t want_min = pad_min(0x10000);
                    const bool is_writer = s->stage == ShaderStage::Compute ||
                                           (s->stage == ShaderStage::Vertex && g_state.rasterizer_discard &&
                                            b.binding < 64 && (written_storage_bindings(s) >> b.binding & 1));
                    if (shared && !is_writer && st < 2 && b.nvn.index >= 0 && b.nvn.index < 16 && r.address) {
                        SlotBufferCache& slot = s_ssbo_cache[st][b.nvn.index];
                        if (slot.address == r.address && slot.size == r.size && slot.min_size == want_min &&
                            slot.gen == cur_gen) {
                            if (slot.overlaps) written_count_bind();
                            info = slot.info;
                            break;
                        }
                    }
                    const uint8_t* p;
                    uint64_t size;
                    bool written = storage(s, b, st, p, size);
                    bool ov = !written && !is_writer && written_overlaps(p, size);
                    if (ov) written_count_bind();
                    // At least 64 KB: Metal does not bound-check, and a shader writing past a small or missing
                    // buffer overwrote the next data in the upload buffer (garbage everywhere after a compute).
                    info = buffer_of(cb, p, size, want_min, written);
                    if (shared && !written && !is_writer && st < 2 && b.nvn.index >= 0 && b.nvn.index < 16 && r.address && p) {
                        s_ssbo_cache[st][b.nvn.index] = {r.address, p, size, r.size, want_min, cur_gen, ov, info};
                        s_ssbo_valid_mask[st] |= (1u << b.nvn.index);
                        if (p < s_ssbo_lo) s_ssbo_lo = p;
                        if (p + size > s_ssbo_hi) s_ssbo_hi = p + size;
                    }
                    break;
                }
                case NvnSource::DriverConstants: {
                    if (ConstantsBlock* cb_blk = shared ? constants_block_obj(s->stage, st) : nullptr) {
                        if (cb_blk->upload_gen != cur_gen) {
                            Upload u = dedup_upload(cb_blk->bytes.data(), 0x1000, 0x1000, 256);
                            cb_blk->upload_info = {u.buffer, u.offset, 0x1000};
                            cb_blk->upload_gen = cur_gen;
                        }
                        info = cb_blk->upload_info;
                        break;
                    }
                    auto c0 = driver_constants(s->stage, st);
                    info = buffer_of(cb, c0.data(), c0.size(), 16, false, false);
                    break;
                }
                default: info = buffer_of(cb, nullptr, 0x1000, 16, false, false); break;
            }
            VkDescriptorType type = VkDescriptorType(b.type);
            if (b.set == 0 && b.binding < 64 && layout.dynamic >> b.binding & 1) {  // the offset goes with the bind
                d.dynamic |= 1ull << b.binding, d.dynamic_offset[b.binding] = uint32_t(info.offset);
                info.offset = 0, type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            } else if (b.set == 1 && b.binding < 64 && layout.dynamic_ssbo >> b.binding & 1) {
                d.dynamic_ssbo |= 1ull << b.binding, d.dynamic_ssbo_offset[b.binding] = uint32_t(info.offset);
                info.offset = 0, type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            }
            if (d.direct_keys && b.set < 4 && d.set_counts[b.set] < 64) {
                const uint8_t idx = d.set_counts[b.set]++;
                const uint64_t buf_bits = handle_bits(info.buffer);
                d.set_keys[b.set][idx] = {b.binding, uint32_t(type), buf_bits, info.offset, info.range};
                if (b.set == 0 && set0_slot_match) {
                    if (idx >= cs_slot->last_set0_count) {
                        set0_slot_match = false;
                    } else {
                        const SetWrite& prev = prev_set0_keys[idx];
                        if (prev.a != buf_bits || prev.c != info.range || prev.b != info.offset ||
                            prev.binding != b.binding || prev.type != uint32_t(type))
                            set0_slot_match = false;
                    }
                } else if (b.set == 1 && set1_slot_match) {
                    if (idx >= cs_slot->last_set1_count) {
                        set1_slot_match = false;
                    } else {
                        const SetWrite& prev = prev_set1_keys[idx];
                        if (prev.a != buf_bits || prev.c != info.range || prev.b != info.offset ||
                            prev.binding != b.binding || prev.type != uint32_t(type))
                            set1_slot_match = false;
                    }
                }
            } else {
                materialize_fallback();
                buffers.push_back(info);
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = set_of(b.set);
                w.dstBinding = b.binding;
                w.descriptorCount = 1;
                w.descriptorType = type;
                w.pBufferInfo = &buffers.back();
                writes.push_back(w);
            }
        }
    }
    if (set0_slot_match && d.set_counts[0] == cs_slot->last_set0_count) {
        d.sets[0] = cs_slot->last_set0;
    }
    if (set1_slot_match && d.set_counts[1] == cs_slot->last_set1_count) {
        d.sets[1] = cs_slot->last_set1;
    }
    auto push_image_write = [&](uint32_t set_k, uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo& ii) {
        if (d.direct_keys && d.set_counts[set_k] < 64) {
            d.set_keys[set_k][d.set_counts[set_k]++] = {
                binding, uint32_t(type), handle_bits(ii.imageView), handle_bits(ii.sampler), uint64_t(ii.imageLayout)};
        } else {
            materialize_fallback();
            images.push_back(ii);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set_of(set_k);
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pImageInfo = &images.back();
            writes.push_back(w);
        }
    };
    auto push_texel_write = [&](uint32_t set_k, uint32_t binding, VkDescriptorType type, TexelViewResult tv) {
        if (d.direct_keys && d.set_counts[set_k] < 64) {
            d.set_keys[set_k][d.set_counts[set_k]++] = {binding, uint32_t(type), handle_bits(tv.view), tv.uid, 0};
        } else {
            materialize_fallback();
            d.texel_views.push_back(tv.view);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set_of(set_k);
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pTexelBufferView = &d.texel_views.back();
            writes.push_back(w);
        }
    };
    const DrawTextures& t = g_textures;
    const TexBindings& t_bindings = t.active_bindings();
    const std::vector<uint64_t>& t_handles = t.active_handles();
    std::vector<ResolvedTexture>& t_resolved = g_textures.active_resolved();
    const bool set2_hit_global = (t.same_shader_as_last && s_last_set2 != VK_NULL_HANDLE &&
                                  s_last_set2_layout == layout.sets[2] &&
                                  s_last_set2_gen == g_set_generation && s_last_set2_serial == t.serial);
    const bool set2_hit_slot = (s_active_sh_slot && s_active_sh_slot->last_set2 != VK_NULL_HANDLE &&
                                s_active_sh_slot->last_set2_layout == layout.sets[2] &&
                                s_active_sh_slot->last_set2_gen == g_set_generation);
    if (cached && !every_set && !t_bindings.empty() && !draw_slow(kSlowScratch) &&
        t.set2_unchanged && (set2_hit_slot || set2_hit_global)) {
        d.sets[2] = set2_hit_slot ? s_active_sh_slot->last_set2 : s_last_set2;
    } else {
        const uint64_t vf_ser = view_forget_serial();
        for (size_t k = 0; k < t_bindings.size(); k++) {
            auto [s, b] = t_bindings[k];
            ResolvedTexture& r = t_resolved[k];
            if (b->type == DescriptorType::UniformTexelBuffer) {
                TexelViewResult tv = texel_buffer_view(cb, r.texture, b->image, false, r.object);
                push_texel_write(2, b->binding, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, tv);
                continue;
            }
            VkDescriptorImageInfo ii{};
            GpuImage* cur = set2_reuse_on() && r.texture ? (r.gpu_image ? r.gpu_image : image_of(r.texture)) : nullptr;
            const VkImageLayout want_now = cur ? (cur->rendered ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                               : VK_IMAGE_LAYOUT_UNDEFINED;
            if (cur && r.ready_cached && r.vk_view != VK_NULL_HANDLE && r.vk_image == cur->image &&
                r.vk_view_serial == vf_ser && cur->layout == want_now) {
                ii.imageView = r.vk_view;
                ii.imageLayout = want_now;
            } else {
                ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                ii.imageView = r.texture ? sampled_view(cb, r.texture, b->image, &r.view, &ii.imageLayout)
                                         : dummy_view(cb, b->image);
                if (r.texture) {
                    GpuImage* made = r.gpu_image ? r.gpu_image : image_of(r.texture);
                    r.gpu_image = made;
                    if (made && ii.imageView != VK_NULL_HANDLE) {
                        const uint64_t cur_vf = view_forget_serial();
                        r.vk_view = ii.imageView;
                        r.vk_image = made->image;
                        r.vk_layout = ii.imageLayout;
                        r.vk_view_serial = cur_vf;
                        r.ready_cached = true;
                        if (k < t_handles.size()) {
                            TexSlot* ts = nullptr;
                            SmpSlot* ss = nullptr;
                            if (resolve_handle_slots(t_handles[k], ts, ss) && ts->texture == r.texture) {
                                ts->vk_image = made->image;
                                ts->vk_view = ii.imageView;
                                ts->vk_view_serial = cur_vf;
                                ts->vk_img_binding = b->image;
                                ts->vk_view_info = r.view;
                            }
                        }
                    } else {
                        r.vk_view = VK_NULL_HANDLE;
                        r.ready_cached = false;
                    }
                }
            }
            ii.sampler = r.vk_sampler ? r.vk_sampler : sampler_for(r.sampler, b->image.depth, g_state.depth.depth_test);
            push_image_write(2, b->binding, VkDescriptorType(b->type), ii);
        }
    }
    if (layout.has_storage_images) {
        for (const ShaderInfo* s : shaders) {
            int st = api_stage(s->stage);
            for (const DescriptorBinding& b : s->refl.bindings) {
                if (b.set != 3) continue;
                uint64_t handle = resolve_binding_handle(st, b);
                uint64_t texture = 0;
                SamplerInfo si;
                ViewInfo view;
                if (handle) texture_for(handle & 0xFFFFF, texture, si, &view);
                if (b.type == DescriptorType::StorageTexelBuffer) {
                    TexelViewResult tv = texel_buffer_view(cb, texture, b.image, true);
                    push_texel_write(3, b.binding, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, tv);
                    continue;
                }
                VkDescriptorImageInfo ii{};
                ii.imageView = storage_view(cb, texture, b.image, texture ? &view : nullptr);
                ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                push_image_write(3, b.binding, VkDescriptorType(b.type), ii);
            }
        }
    }
}

// A set with no binding in the layout is statically used by no shader, so nothing need be bound there: the runs of
// sets build_sets allocated are bound, in ascending order (each bind leaves the lower sets, bound with this same
// layout, undisturbed). Redundant binds of sets already in place under the same pipeline layout are skipped.
struct BoundSets {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layouts[4] = {};
    VkDescriptorSet sets[4] = {};
    uint64_t dynamic_mask = 0;
    uint32_t dynamic_offsets[64] = {};
    uint32_t dynamic_count = 0;
    uint64_t dynamic_ssbo_mask = 0;
    uint32_t dynamic_ssbo_offsets[64] = {};
    uint32_t dynamic_ssbo_count = 0;
};
BoundSets g_bound_sets[2] = {};  // 0: graphics, 1: compute
uint64_t g_sets_bind_calls = 0, g_sets_bound = 0, g_sets_bind_skipped = 0;

void sets_invalidate_bound() {
    g_bound_sets[0] = BoundSets{};
    g_bound_sets[1] = BoundSets{};
}

void bind_sets(VkCommandBuffer cb, VkPipelineBindPoint point, const ProgramLayout& layout) {
    Descriptors& d = g_sets;
    if (set_cache_on()) resolve_sets(layout);
    if (!d.writes.empty()) {
        p_vkUpdateDescriptorSets(vk_device(), uint32_t(d.writes.size()), d.writes.data(), 0, nullptr);
        d.writes.clear();
    }
    // Set 0 and Set 1 dynamic offsets, in binding order (every dynamic binding of the layout; one no stage wrote: 0).
    uint32_t offsets[128];
    uint32_t noff0 = 0;
    for (uint64_t m = layout.dynamic; m; m &= m - 1) {
        uint32_t b = uint32_t(__builtin_ctzll(m));
        offsets[noff0++] = d.dynamic >> b & 1 ? d.dynamic_offset[b] : 0;
    }
    uint32_t noff1 = 0;
    for (uint64_t m = layout.dynamic_ssbo; m; m &= m - 1) {
        uint32_t b = uint32_t(__builtin_ctzll(m));
        offsets[noff0 + noff1++] = d.dynamic_ssbo >> b & 1 ? d.dynamic_ssbo_offset[b] : 0;
    }
    if (draw_slow(kSlowEmptySets) || draw_slow(kSlowState)) {
        p_vkCmdBindDescriptorSets(cb, point, layout.layout, 0, 4, d.sets, noff0 + noff1, offsets);
        return;
    }

    const int pt = (point == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0);
    BoundSets& b = g_bound_sets[pt];
    if (b.cb != cb) {
        b = BoundSets{};
        b.cb = cb;
    }
    if (b.layout != layout.layout) {
        b.layout = layout.layout;
        for (int k = 0; k < 4; k++) b.sets[k] = VK_NULL_HANDLE;
        b.dynamic_count = 0;
        b.dynamic_ssbo_count = 0;
    }

    bool need[4] = {};
    for (uint32_t k = 0; k < 4; k++) {
        if (!d.sets[k]) {
            b.sets[k] = VK_NULL_HANDLE;
            g_sets_skipped++;
            continue;
        }
        if (k == 0) {
            need[0] = (b.sets[0] != d.sets[0] || b.dynamic_count != noff0 ||
                       std::memcmp(b.dynamic_offsets, offsets, noff0 * sizeof(uint32_t)) != 0);
        } else if (k == 1) {
            need[1] = (b.sets[1] != d.sets[1] || b.dynamic_ssbo_count != noff1 ||
                       std::memcmp(b.dynamic_ssbo_offsets, offsets + noff0, noff1 * sizeof(uint32_t)) != 0);
        } else {
            need[k] = (b.sets[k] != d.sets[k]);
        }
        if (!need[k]) g_sets_bind_skipped++;
    }
    // On Mali / PowerVR / Adreno drivers, calling vkCmdBindDescriptorSets with firstSet = 1 and dynamic SSBO offsets
    // on a pipeline layout that also declares dynamic UBOs in Set 0 can overwrite Set 0's dynamic offsets in hardware
    // slot 0. Always include Set 0 in the bind range whenever Set 1 is bound with dynamic offsets.
    if (need[1] && noff1 > 0 && noff0 > 0 && d.sets[0] && !need[0]) {
        need[0] = true;
        if (g_sets_bind_skipped > 0) g_sets_bind_skipped--;
    }

    g_sets_bind_calls++;
    for (uint32_t k = 0; k < 4;) {
        if (!need[k]) {
            k++;
            continue;
        }
        uint32_t n = 1;
        while (k + n < 4 && need[k + n]) n++;
        uint32_t dyn_count = 0;
        const uint32_t* dyn_ptr = nullptr;
        if (k == 0) {
            dyn_count = (n >= 2) ? (noff0 + noff1) : noff0;
            dyn_ptr = offsets;
        } else if (k == 1) {
            dyn_count = noff1;
            dyn_ptr = offsets + noff0;
        }
        p_vkCmdBindDescriptorSets(cb, point, layout.layout, k, n, d.sets + k, dyn_count, dyn_ptr);
        if (gpu_profile_on()) gpu_profile_count(2);
        for (uint32_t i = 0; i < n; i++) {
            b.sets[k + i] = d.sets[k + i];
            g_sets_bound++;
        }
        if (k == 0) {
            b.dynamic_count = noff0;
            std::memcpy(b.dynamic_offsets, offsets, noff0 * sizeof(uint32_t));
        }
        if (k <= 1 && k + n > 1) {
            b.dynamic_ssbo_count = noff1;
            std::memcpy(b.dynamic_ssbo_offsets, offsets + noff0, noff1 * sizeof(uint32_t));
        }
        k += n;
    }
}

// Texture bindings of a program's stages and their handles, into g_textures. kNeedBreak: one needs a transfer or a
// layout change (so no render pass may be open while the sets are built); kSampledPending: one has a pending clear.
static const ShaderInfo* s_cached_sh0 = nullptr;
static const ShaderInfo* s_cached_sh1 = nullptr;
static size_t s_cached_sh_count = 0;
static uint32_t s_cached_need_break = 0;
static bool s_cached_biased = false;
static uint64_t s_cached_tex_pool = 0;
static uint64_t s_cached_smp_pool = 0;
static bool s_cached_has_uniform_handle = false;
static bool s_cached_all_fast_ready = false;
static uint64_t s_cached_fast_ready_frame = 0;
static uint32_t s_cached_tex_version = 0;
static uint64_t s_cached_pass_serial = UINT64_MAX;
static uint32_t s_cached_pass_written = UINT32_MAX;
static uint64_t s_cached_vf_serial = 0;
static uint64_t s_cached_fxaa_gen = 0;
static uint64_t g_fxaa_dst_tex = 0;
static uint64_t g_fxaa_src_tex = 0;
static uint64_t g_fxaa_bypass_gen = 1;

void set_fxaa_bypass(uint64_t dst_tex, uint64_t src_tex) {
    g_fxaa_dst_tex = dst_tex;
    g_fxaa_src_tex = src_tex;
    g_fxaa_bypass_gen++;
}

void clear_fxaa_bypass_for_targets(const Targets& t) {
    if (__builtin_expect(g_fxaa_dst_tex == 0, 1)) return;
    for (uint32_t i = 0; i < t.color_count; i++) {
        if (t.colors[i] == g_fxaa_dst_tex || t.colors[i] == g_fxaa_src_tex) {
            g_fxaa_dst_tex = 0;
            g_fxaa_src_tex = 0;
            g_fxaa_bypass_gen++;
            return;
        }
    }
}

// Lightweight touch for hidden/occluded draws (!g_state.render_enable): marks bound textures as sampled so
// expire_kept() retains them, without mutating g_textures, s_sh_cache, or descriptor set serials.
void touch_hidden_textures(const std::vector<const ShaderInfo*>& shaders) {
    const uint64_t submit_ns = submit_start_ns();
    for (const ShaderInfo* s : shaders) {
        int st = api_stage(s->stage);
        for (const DescriptorBinding& b : s->refl.bindings) {
            if (b.set != 2) continue;
            uint64_t handle = resolve_binding_handle(st, b);
            if (!handle) continue;
            TexSlot* ts = nullptr;
            SmpSlot* ss = nullptr;
            if (resolve_handle_slots(handle, ts, ss)) {
                if (ts->object && ts->last_sampled_ns != submit_ns) {
                    ts->last_sampled_ns = submit_ns;
                    ts->object->last_sampled.store(submit_ns, std::memory_order_relaxed);
                }
            } else {
                uint64_t texture = 0;
                SamplerInfo si{};
                lookup_handle(handle, texture, si, nullptr);
                if (Texture* sampled = texture ? get<Texture>(texture) : nullptr) {
                    sampled->last_sampled.store(submit_ns, std::memory_order_relaxed);
                }
            }
        }
    }
}

// Set 2 reuse, cached image views and the fast readiness check (NX_SET2_REUSE=0 disables).
uint32_t gather_textures(const std::vector<const ShaderInfo*>& shaders) {
    DrawTextures& t = g_textures;
    const bool reuse = set2_reuse_on();
    if (draw_slow(kSlowScratch)) {
        s_active_sh_slot = nullptr;
        t = DrawTextures{};
    }

    const size_t n_sh = shaders.size();
    const ShaderInfo* sh0 = n_sh > 0 ? shaders[0] : nullptr;
    const ShaderInfo* sh1 = n_sh > 1 ? shaders[1] : nullptr;
    const bool biased = g_state.depth.depth_test;

    const bool shaders_same = (n_sh == s_cached_sh_count && sh0 == s_cached_sh0 && sh1 == s_cached_sh1 && s_cached_sh_count > 0);
    const bool pools_same = (g_state.texture_pool == s_cached_tex_pool && g_state.sampler_pool == s_cached_smp_pool);
    const bool biased_changed = (biased != s_cached_biased);
    const uint64_t pass_ser = current_pass_serial();
    const uint32_t pass_wrt = current_pass_written();
    const uint64_t vf_ser = view_forget_serial();
    const uint64_t cur_frame_id = g_frame.load(std::memory_order_relaxed) + 1;

    if (shaders_same && pools_same && !biased_changed && reuse && !draw_slow(kSlowScratch) &&
        !s_cached_has_uniform_handle && s_cached_all_fast_ready && s_cached_fast_ready_frame == cur_frame_id &&
        pass_open() && g_tex_state_version == s_cached_tex_version &&
        pass_ser == s_cached_pass_serial && pass_wrt == s_cached_pass_written &&
        vf_ser == s_cached_vf_serial && g_fxaa_bypass_gen == s_cached_fxaa_gen) {
        t.set2_unchanged = true;
        t.same_shader_as_last = true;
        return 0;
    }

    s_cached_tex_pool = g_state.texture_pool;
    s_cached_smp_pool = g_state.sampler_pool;
    s_cached_biased = biased;
    const uint64_t submit_ns = submit_start_ns();

    ShaderTexBindingsSlot* cs_ptr = s_active_sh_slot;
    bool slot_history_valid = false;
    if (!draw_slow(kSlowScratch) && n_sh <= 2) {
        if (!shaders_same || !cs_ptr) {
            const size_t c_idx = ((reinterpret_cast<uintptr_t>(sh0) >> 4) ^ (reinterpret_cast<uintptr_t>(sh1) >> 3) ^
                                  (reinterpret_cast<uintptr_t>(sh1) >> 11) ^ n_sh) & (kShaderTexBuckets - 1);
            ShaderTexBindingsSlot* ways = s_sh_cache[c_idx];
            if (ways[0].n_sh == n_sh && ways[0].sh0 == sh0 && ways[0].sh1 == sh1) {
                cs_ptr = &ways[0];
            } else if (ways[1].n_sh == n_sh && ways[1].sh0 == sh0 && ways[1].sh1 == sh1) {
                cs_ptr = &ways[1];
            } else {
                cs_ptr = (ways[0].submit_gen == 0 || ways[0].checked_submit_ns <= ways[1].checked_submit_ns)
                             ? &ways[0]
                             : &ways[1];
                ShaderTexBindingsSlot& cs = *cs_ptr;
                cs.sh0 = sh0;
                cs.sh1 = sh1;
                cs.n_sh = n_sh;
                cs.need_break = 0;
                cs.has_uniform_handle = false;
                cs.all_fast_ready = false;
                cs.bindings.clear();
                for (const ShaderInfo* s : shaders)
                    for (const DescriptorBinding& b : s->refl.bindings) {
                        if (b.set == 2) {
                            cs.bindings.push_back({s, &b});
                            if (b.nvn.source == NvnSource::HandleInUniform ||
                                (b.nvn.source == NvnSource::SeparateBinding &&
                                 (b.nvn.bank >= 3 || b.nvn.sampler_bank >= 3)) ||
                                b.type == DescriptorType::UniformTexelBuffer)
                                cs.has_uniform_handle = true;
                        }
                        if (b.set == 3) cs.need_break |= kNeedBreak;
                    }
                cs.handles.assign(cs.bindings.size(), 0);
                cs.resolved.assign(cs.bindings.size(), ResolvedTexture{});
                cs.submit_gen = 0;
                cs.handle_gen = 0;
                cs.vf_serial = 0;
                cs.checked_submit_ns = 0;
                cs.checked_pass_ser = UINT64_MAX;
                cs.checked_pass_wrt = UINT32_MAX;
                cs.last_set0 = VK_NULL_HANDLE;
                cs.last_set0_gen = 0;
                cs.last_set0_count = 0;
                cs.last_set1 = VK_NULL_HANDLE;
                cs.last_set1_gen = 0;
                cs.last_set1_count = 0;
                cs.last_set2 = VK_NULL_HANDLE;
                cs.last_set2_gen = 0;
            }
            ShaderTexBindingsSlot& cs = *cs_ptr;
            slot_history_valid = (cs.submit_gen == g_set_generation && cs.handle_gen == g_handle_generation &&
                                  cs.vf_serial == vf_ser && cs.fxaa_gen == g_fxaa_bypass_gen &&
                                  cs.tex_pool == g_state.texture_pool && cs.smp_pool == g_state.sampler_pool &&
                                  cs.biased == biased && cs.handles.size() == cs.bindings.size() &&
                                  cs.resolved.size() == cs.bindings.size());
            if (!slot_history_valid) {
                std::fill(cs.handles.begin(), cs.handles.end(), 0);
                std::fill(cs.resolved.begin(), cs.resolved.end(), ResolvedTexture{});
                cs.all_fast_ready = false;
            }
            t.bind_ptr = &cs.bindings;
            t.hand_ptr = &cs.handles;
            t.res_ptr = &cs.resolved;
            s_cached_need_break = cs.need_break;
            s_cached_has_uniform_handle = cs.has_uniform_handle;
            s_cached_sh0 = sh0;
            s_cached_sh1 = sh1;
            s_cached_sh_count = n_sh;
        } else {
            ShaderTexBindingsSlot& cs = *cs_ptr;
            slot_history_valid = (cs.submit_gen == g_set_generation && cs.handle_gen == g_handle_generation &&
                                  cs.vf_serial == vf_ser && cs.fxaa_gen == g_fxaa_bypass_gen &&
                                  cs.tex_pool == g_state.texture_pool && cs.smp_pool == g_state.sampler_pool &&
                                  cs.biased == biased);
            if (!slot_history_valid) {
                std::fill(cs.handles.begin(), cs.handles.end(), 0);
                std::fill(cs.resolved.begin(), cs.resolved.end(), ResolvedTexture{});
                cs.all_fast_ready = false;
            }
            t.bind_ptr = &cs.bindings;
            t.hand_ptr = &cs.handles;
            t.res_ptr = &cs.resolved;
        }
    } else if (!shaders_same || draw_slow(kSlowScratch)) {
        cs_ptr = nullptr;
        t.bind_ptr = &t.bindings;
        t.hand_ptr = &t.handles;
        t.res_ptr = &t.resolved;
        t.bindings.clear();
        s_cached_need_break = 0;
        s_cached_has_uniform_handle = false;
        for (const ShaderInfo* s : shaders)
            for (const DescriptorBinding& b : s->refl.bindings) {
                if (b.set == 2) {
                    t.bindings.push_back({s, &b});
                    if (b.nvn.source == NvnSource::HandleInUniform ||
                        (b.nvn.source == NvnSource::SeparateBinding &&
                         (b.nvn.bank >= 3 || b.nvn.sampler_bank >= 3)) ||
                        b.type == DescriptorType::UniformTexelBuffer)
                        s_cached_has_uniform_handle = true;
                }
                if (b.set == 3) s_cached_need_break |= kNeedBreak;  // storage images change layout
            }
        s_cached_sh0 = sh0;
        s_cached_sh1 = sh1;
        s_cached_sh_count = n_sh;
        t.handles.assign(t.bindings.size(), 0);
        t.resolved.assign(t.bindings.size(), ResolvedTexture{});
    }
    s_active_sh_slot = cs_ptr;

    const TexBindings& t_bindings = t.active_bindings();
    std::vector<uint64_t>& t_handles = t.active_handles();
    std::vector<ResolvedTexture>& t_resolved = t.active_resolved();

    uint32_t out = s_cached_need_break;
    const bool history_ok = shaders_same ? (pools_same && !biased_changed && (!cs_ptr || slot_history_valid)) : slot_history_valid;

    // Fast path when this shader slot was already verified all_fast_ready in this exact same render pass & submit:
    // If every bound texture handle matches cs_ptr->handles[k], no texture readiness, layout, or pass_wrote state can have changed!
    if (reuse && history_ok && cs_ptr && cs_ptr->all_fast_ready && out == 0 && pass_open() &&
        cs_ptr->checked_submit_ns == submit_ns &&
        cs_ptr->checked_pass_ser == pass_ser &&
        cs_ptr->checked_pass_wrt == pass_wrt &&
        cs_ptr->vf_serial == vf_ser &&
        cs_ptr->last_set2 != VK_NULL_HANDLE &&
        cs_ptr->last_set2_gen == g_set_generation) {
        bool all_handles_match = true;
        for (size_t k = 0; k < t_bindings.size(); k++) {
            auto [s, b] = t_bindings[k];
            int st = api_stage(s->stage);
            uint64_t handle = resolve_binding_handle(st, *b);
            if (handle != t_handles[k]) {
                all_handles_match = false;
                break;
            }
        }
        if (all_handles_match) {
            g_tex_fast_hits++;
            t.same_shader_as_last = shaders_same;
            t.set2_unchanged = true;
            s_cached_all_fast_ready = true;
            s_cached_fast_ready_frame = cur_frame_id;
            s_cached_tex_version = g_tex_state_version;
            s_cached_pass_serial = pass_ser;
            s_cached_pass_written = pass_wrt;
            s_cached_vf_serial = vf_ser;
            return 0;
        }
    }

    g_tex_slow_draws++;
    bool any_changed = !history_ok;
    bool all_fast_ready = (out == 0);

    // Pre-read handles and batch-resolve any missed pool slots under ONE shared_lock acquisition.
    uint64_t cur_handles[32];
    const size_t nb = t_bindings.size();
    uint64_t batch_miss_handles[32];
    size_t n_batch_check = 0;
    for (size_t k = 0; k < nb; k++) {
        auto [s, b] = t_bindings[k];
        int st = api_stage(s->stage);
        uint64_t handle = resolve_binding_handle(st, *b);
        if (k < 32) cur_handles[k] = handle;
        if ((handle != t_handles[k] || !history_ok) && n_batch_check < 32)
            batch_miss_handles[n_batch_check++] = handle;
    }
    if (n_batch_check > 0) {
        uint64_t t_s0 = plat::monotonic_ns();
        prefill_handle_slots_batch(batch_miss_handles, n_batch_check);
        g_tex_ns_slot += plat::monotonic_ns() - t_s0;
    }

    for (size_t k = 0; k < nb; k++) {
        auto [s, b] = t_bindings[k];
        uint64_t handle = (k < 32) ? cur_handles[k] : resolve_binding_handle(api_stage(s->stage), *b);

        ResolvedTexture& r = t_resolved[k];
        if (handle != t_handles[k] || !history_ok) {
            any_changed = true;
            t_handles[k] = handle;
            uint64_t texture = 0;
            Texture* obj = nullptr;
            // A pool entry naming a texture that no longer exists samples the dummy, like no texture: it ended the
            // render pass at every draw (~1.4M times in a run, docs/nvn/DEBUG.md #34).
            uint64_t t_s0 = plat::monotonic_ns();
            TexSlot* ts = nullptr;
            SmpSlot* ss = nullptr;
            if (resolve_handle_slots(handle, ts, ss)) {
                bool fxaa_aliased = false;
                if (ts->object) {
                    texture = ts->texture;
                    obj = ts->object;
                    if (__builtin_expect(g_fxaa_dst_tex && texture == g_fxaa_dst_tex, 0)) {
                        if (Texture* src_obj = get<Texture>(g_fxaa_src_tex)) {
                            texture = g_fxaa_src_tex;
                            obj = src_obj;
                            fxaa_aliased = true;
                            obj->last_sampled.store(submit_ns, std::memory_order_relaxed);
                        }
                    } else if (ts->last_sampled_ns != submit_ns) {
                        ts->last_sampled_ns = submit_ns;
                        obj->last_sampled.store(submit_ns, std::memory_order_relaxed);
                    }
                }
                r.view = ts->view;
                // The same for every draw (a cache key built per binding otherwise, nvn_sampler.cpp). NX_LOD_BIAS applies
                // to the 3D draws only: those that test depth.
                VkSampler& vk = ss->vk_sampler[(b->image.depth ? 1 : 0) + (biased ? 2 : 0)];
                if (!vk) {
                    r.sampler = ss->sampler;
                    vk = sampler_for(ss->sampler, b->image.depth, biased);
                }
                r.vk_sampler = vk;
                r.texture = texture;
                r.object = obj;
                r.gpu_image = obj ? obj->image.get() : nullptr;
                if (!fxaa_aliased && reuse && r.gpu_image && ts->vk_view != VK_NULL_HANDLE &&
                    ts->vk_image == r.gpu_image->image && ts->vk_view_serial == vf_ser &&
                    std::memcmp(&ts->vk_img_binding, &b->image, sizeof(ImageShape)) == 0 &&
                    std::memcmp(&ts->vk_view_info, &r.view, sizeof(ViewInfo)) == 0) {
                    r.vk_view = ts->vk_view;
                    r.vk_image = ts->vk_image;
                    r.vk_layout = r.gpu_image->rendered ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    r.vk_view_serial = vf_ser;
                    r.ready_cached = true;
                } else {
                    r.vk_view = VK_NULL_HANDLE;
                    r.ready_cached = false;
                }
            } else {
                lookup_handle(handle, texture, r.sampler, &r.view);
                if (__builtin_expect(g_fxaa_dst_tex && texture == g_fxaa_dst_tex, 0)) {
                    if (get<Texture>(g_fxaa_src_tex)) texture = g_fxaa_src_tex;
                }
                if (Texture* sampled = texture ? get<Texture>(texture) : nullptr) {
                    obj = sampled;
                    sampled->last_sampled.store(submit_ns, std::memory_order_relaxed);
                } else {
                    texture = 0;
                }
                r.vk_sampler = VK_NULL_HANDLE;
                r.texture = texture;
                r.object = obj;
                r.gpu_image = obj ? obj->image.get() : nullptr;
                r.vk_view = VK_NULL_HANDLE;
                r.ready_cached = false;
            }
            g_tex_ns_slot += plat::monotonic_ns() - t_s0;
        }

        if (b->type == DescriptorType::UniformTexelBuffer) {
            r.ready_cached = false;
            all_fast_ready = false;
            any_changed = true;
            if (r.texture) {
                Texture* tx = r.object ? r.object : get<Texture>(r.texture);
                if (tx) {
                    if (tx->last_sampled.load(std::memory_order_relaxed) != submit_ns)
                        tx->last_sampled.store(submit_ns, std::memory_order_relaxed);
                    if (tx->memory && written_read_needs_copy(reinterpret_cast<const uint8_t*>(tx->memory),
                                                              tx->storage_size ? tx->storage_size : 4))
                        out |= kNeedBreak;
                }
            }
        } else if (r.texture) {
            uint64_t t_r0 = plat::monotonic_ns();
            Texture* tx = reuse ? (r.object ? r.object : get<Texture>(r.texture)) : nullptr;
            if (tx && tx->last_sampled.load(std::memory_order_relaxed) != submit_ns)
                tx->last_sampled.store(submit_ns, std::memory_order_relaxed);
            GpuImage* img = tx ? tx->image.get() : nullptr;
            static const uint64_t s_hash_small = [] {
                const char* e = std::getenv("NX_HASH_SMALL");
                return e ? std::strtoull(e, nullptr, 10) : 0;
            }();
            auto check_tx_fast_ready = [&](Texture* t_obj, GpuImage* g_img) -> bool {
                if (!t_obj) return false;
                if (t_obj->unsupported) return true;
                if (!g_img) return false;
                if ((t_obj->stride || t_obj->target == 10 ||
                     (s_hash_small && t_obj->storage_size <= s_hash_small)) &&
                    !g_img->rendered && t_obj->hashed_submit != cur_frame_id)
                    return false;
                return !(t_obj->dirty.load(std::memory_order_relaxed) && !g_img->rendered) &&
                       !t_obj->has_writes.load(std::memory_order_relaxed) &&
                       (g_img->rendered ? g_img->layout == VK_IMAGE_LAYOUT_GENERAL
                                        : (g_img->uploaded && g_img->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
            };
            bool fast_ready = check_tx_fast_ready(tx, img);
            if (!fast_ready) g_tex_sampled_ready_calls++;
            if (!fast_ready && !sampled_ready(r.texture)) {
                out |= kNeedBreak;
                r.ready_cached = false;
                any_changed = true;
                all_fast_ready = false;
            } else {
                r.ready_cached = true;
                if (!fast_ready) {
                    if (!img && tx) img = tx->image.get();
                    if (!check_tx_fast_ready(tx, img)) all_fast_ready = false;
                }
            }
            if (!img && (!tx || !tx->unsupported)) {
                g_tex_image_of_calls++;
                img = image_of(r.texture);
            }
            r.gpu_image = img;
            // Sampling one of the open pass's targets (a depth buffer read back by the character lighting) needs what
            // was rendered stored first: a fresh pass. SetRenderTargets used to end every pass, which did this by chance
            // (docs/nvn/DEBUG.md #35). Only when a draw of this pass wrote it (pass_wrote, nvn_draw.cpp).
            // These need sampled_view's transition (and pending clear) in build_sets: never the cached view.
            const Texture* tx_obj = tx ? tx : r.object;
            const bool stencil_smp = view_is_stencil(tx_obj, r.view);
            if (img && img->rendered && pass_wrote(img, stencil_smp)) out |= kNeedBreak, any_changed = true, r.ready_cached = false, all_fast_ready = false;
            if (clears_pending_image(img)) out |= kNeedBreak | kSampledPending, any_changed = true, r.ready_cached = false, all_fast_ready = false;
            if (img) {
                VkImageLayout want_layout = img->rendered ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (r.vk_view == VK_NULL_HANDLE || r.vk_layout != want_layout || r.vk_image != img->image ||
                    r.vk_view_serial != vf_ser) {
                    any_changed = true;
                    all_fast_ready = false;
                    if (r.vk_image != img->image || r.vk_view_serial != vf_ser) r.vk_view = VK_NULL_HANDLE;
                }
            }
            g_tex_ns_ready += plat::monotonic_ns() - t_r0;
        } else {
            if (!dummy_ready(b->image)) {
                out |= kNeedBreak, any_changed = true, all_fast_ready = false;
                r.ready_cached = false;
            } else {
                r.ready_cached = true;
            }
        }
    }
    const bool has_valid_slot_set2 = (cs_ptr && cs_ptr->last_set2 != VK_NULL_HANDLE &&
                                      cs_ptr->last_set2_gen == g_set_generation);
    if (any_changed || (!shaders_same && !has_valid_slot_set2)) {
        t.serial++;
        if (cs_ptr) cs_ptr->last_set2 = VK_NULL_HANDLE;
    }
    t.same_shader_as_last = shaders_same;
    t.set2_unchanged = reuse && !any_changed && (shaders_same || has_valid_slot_set2) && !(out & (kNeedBreak | kSampledPending));
    if (cs_ptr) {
        cs_ptr->tex_pool = g_state.texture_pool;
        cs_ptr->smp_pool = g_state.sampler_pool;
        cs_ptr->biased = biased;
        cs_ptr->submit_gen = g_set_generation;
        cs_ptr->handle_gen = g_handle_generation;
        cs_ptr->vf_serial = vf_ser;
        cs_ptr->fxaa_gen = g_fxaa_bypass_gen;
        cs_ptr->all_fast_ready = all_fast_ready && t.set2_unchanged;
        if (cs_ptr->all_fast_ready) {
            cs_ptr->checked_submit_ns = submit_ns;
            cs_ptr->checked_pass_ser = pass_ser;
            cs_ptr->checked_pass_wrt = pass_wrt;
        }
    }
    s_cached_all_fast_ready = all_fast_ready && t.set2_unchanged;
    s_cached_fast_ready_frame = cur_frame_id;
    s_cached_tex_version = g_tex_state_version;
    s_cached_pass_serial = pass_ser;
    s_cached_pass_written = pass_wrt;
    s_cached_vf_serial = vf_ser;
    s_cached_fxaa_gen = g_fxaa_bypass_gen;
    return out;
}

// The zero stream (vertex binding 15): one per submit instead of 64 bytes per draw. Host bytes that never change, so
// dedup may share them.
static Upload s_cached_zero_stream{};
static bool s_cached_zero_valid = false;

Upload zero_stream() {
    if (__builtin_expect(s_cached_zero_valid, 1)) return s_cached_zero_stream;
    static const uint8_t zeros[64] = {};
    if (!draw_slow(kSlowUploads)) {
        s_cached_zero_stream = dedup_upload(zeros, sizeof zeros, sizeof zeros, 16);
        s_cached_zero_valid = true;
        return s_cached_zero_stream;
    }
    Upload z = upload_alloc(64, 16);
    std::memset(z.ptr, 0, 64);
    return z;
}

struct LastIndexEntry {
    const uint8_t* host_p = nullptr;
    uint64_t addr = 0;
    uint64_t bytes = 0;
    uint32_t mask = 0;
    uint64_t gen = 0;
    uint64_t frame_id = 0;
    uint64_t evict_epoch = 0;
    bool is_cached = false;
    Upload upload{};
};
constexpr size_t kIndexCacheSlots = 512;
static LastIndexEntry s_index_cache[kIndexCacheSlots];
static uint64_t s_index_valid_words[kIndexCacheSlots / 64] = {};
static uint32_t s_index_group_mask = 0;
static uint64_t s_index_frame_id = 0;
static uint64_t s_index_evict_epoch = 0;
static const uint8_t* s_index_lo = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);
static const uint8_t* s_index_hi = nullptr;
static uint64_t s_index_page_bloom = 0;

inline uint64_t index_bloom_bit(const uint8_t* p) {
    const uintptr_t pg = reinterpret_cast<uintptr_t>(p) >> 16;
    return 1ull << ((pg ^ (pg >> 6)) & 63);
}

void index_cache_invalidate(const uint8_t* p, uint64_t size) {
    if (!p || !size || !s_index_group_mask || p >= s_index_hi || p + size <= s_index_lo) return;
    const uint8_t* p_end = p + size;
    if ((reinterpret_cast<uintptr_t>(p) >> 16) == ((reinterpret_cast<uintptr_t>(p_end) - 1) >> 16) &&
        !(s_index_page_bloom & index_bloom_bit(p)))
        return;
    uint32_t gm = s_index_group_mask;
    while (gm) {
        const size_t w = uint32_t(__builtin_ctz(gm));
        gm &= gm - 1;
        uint64_t m = s_index_valid_words[w];
        while (m) {
            const uint32_t bit = uint32_t(__builtin_ctzll(m));
            m &= m - 1;
            const size_t k = (w << 6) | bit;
            if (s_index_cache[k].host_p &&
                p < s_index_cache[k].host_p + s_index_cache[k].bytes &&
                s_index_cache[k].host_p < p_end) {
                s_index_cache[k].addr = 0;
                s_index_cache[k].host_p = nullptr;
                s_index_valid_words[w] &= ~(1ull << bit);
            }
        }
        if (!s_index_valid_words[w]) s_index_group_mask &= ~(1u << w);
    }
}

void sets_invalidate_range(const uint8_t* p, uint64_t size) {
    if (!p || !size) return;
    const uint8_t* p_end = p + size;
    const bool check_ubo = ((s_ubo_valid_mask[0] | s_ubo_valid_mask[1]) || s_addr_ubo_group_mask) &&
                           p < s_ubo_hi && p_end > s_ubo_lo;
    const bool check_ssbo = (s_ssbo_valid_mask[0] | s_ssbo_valid_mask[1]) && p < s_ssbo_hi && p_end > s_ssbo_lo;
    if (!check_ubo && !check_ssbo) return;
    if (check_ubo) {
        for (int st = 0; st < 2; st++) {
            uint32_t um = s_ubo_valid_mask[st];
            while (um) {
                const int i = __builtin_ctz(um);
                um &= um - 1;
                SlotBufferCache& s = s_ubo_cache[st][i];
                if (s.host_p && p < s.host_p + s.copy_size && s.host_p < p_end) {
                    s.address = 0;
                    s.host_p = nullptr;
                    s_ubo_valid_mask[st] &= ~(1u << i);
                    g_uniform_state_version[st]++;
                }
            }
        }
        if (s_addr_ubo_group_mask) {
            const bool same_page = (reinterpret_cast<uintptr_t>(p) >> 16) == ((reinterpret_cast<uintptr_t>(p_end) - 1) >> 16);
            if (!same_page || (s_addr_ubo_page_bloom & ubo_bloom_bit(p))) {
                uint32_t gm = s_addr_ubo_group_mask;
                while (gm) {
                    const size_t w = uint32_t(__builtin_ctz(gm));
                    gm &= gm - 1;
                    uint64_t m = s_addr_ubo_valid_words[w];
                    while (m) {
                        const uint32_t bit = uint32_t(__builtin_ctzll(m));
                        m &= m - 1;
                        const size_t k = (w << 6) | bit;
                        SlotBufferCache& ac = s_addr_ubo_cache[k];
                        if (ac.host_p && p < ac.host_p + ac.copy_size && ac.host_p < p_end) {
                            ac.address = 0;
                            ac.host_p = nullptr;
                            s_addr_ubo_valid_words[w] &= ~(1ull << bit);
                        }
                    }
                    if (!s_addr_ubo_valid_words[w]) s_addr_ubo_group_mask &= ~(1u << w);
                }
            }
        }
    }
    if (check_ssbo) {
        for (int st = 0; st < 2; st++) {
            uint32_t sm = s_ssbo_valid_mask[st];
            while (sm) {
                const int i = __builtin_ctz(sm);
                sm &= sm - 1;
                SlotBufferCache& s = s_ssbo_cache[st][i];
                if (s.host_p && p < s.host_p + s.copy_size && s.host_p < p_end) {
                    s.address = 0;
                    s.host_p = nullptr;
                    s_ssbo_valid_mask[st] &= ~(1u << i);
                    g_storage_state_version[st]++;
                }
            }
        }
    }
}

// draw_inputs (nvn_written.cpp) with the indices shared: a mesh drawn in several passes of a submit (depth, shadows,
// colour) had its index buffer copied each time. Guest bytes, like the vertex streams, so dedup's rule holds; 8-bit
// indices are widened per draw as before.
bool draw_inputs_shared(VkCommandBuffer cb, const ShaderInfo* vs, bool indexed, const Cmd& c, DrawInputs& in) {
    if (!indexed || draw_slow(kSlowUploads) || vk_index_type(c.mask) == VK_INDEX_TYPE_UINT8_EXT)
        return draw_inputs(cb, vs, indexed, c, in);
    draw_inputs(cb, vs, false, c, in);  // the vertex streams
    in.index_type = vk_index_type(c.mask);
    uint64_t bytes = uint64_t(uint32_t(c.i[0])) * index_size(c.mask);
    const uint64_t cur_gen = dedup_generation();
    const uint64_t cur_frame_id = g_frame.load(std::memory_order_relaxed) + 1;
    const uint64_t cur_evict_epoch = cache_evict_epoch();
    auto idx_entry_valid = [&](const LastIndexEntry& e) -> bool {
        return e.gen == cur_gen ||
               (e.is_cached && e.frame_id == cur_frame_id && e.evict_epoch == cur_evict_epoch);
    };

    const size_t idx_base = ((c.a[0] >> 4) ^ (c.a[0] >> 12)) & (kIndexCacheSlots - 1);
    if (c.a[0]) {
        for (size_t step = 0; step < 4; step++) {
            const LastIndexEntry& e = s_index_cache[(idx_base + step) & (kIndexCacheSlots - 1)];
            if (e.addr == c.a[0] && e.bytes == bytes && e.mask == c.mask && idx_entry_valid(e)) {
                in.index = e.upload;
                return true;
            }
        }
    }
    const uint8_t* p = guest_bytes(c.a[0]);
    if (!p) return false;
    g_upload_kind = kUploadIndex;
    if (!written_read(cb, p, bytes, bytes, index_size(c.mask), in.index))
        in.index = dedup_upload(p, bytes, bytes, 16);
    g_upload_kind = kUploadOther;
    size_t put_idx = idx_base;
    for (size_t step = 0; step < 4; step++) {
        size_t cand = (idx_base + step) & (kIndexCacheSlots - 1);
        if (!idx_entry_valid(s_index_cache[cand]) || s_index_cache[cand].addr == 0) {
            put_idx = cand;
            break;
        }
    }
    const bool cached_buf = is_buffer_cache_buffer(in.index.buffer);
    s_index_cache[put_idx] = {p, c.a[0], bytes, c.mask, cur_gen, cur_frame_id, cur_evict_epoch, cached_buf, in.index};
    const size_t w = put_idx >> 6;
    s_index_valid_words[w] |= 1ull << (put_idx & 63);
    s_index_group_mask |= 1u << w;
    if (p < s_index_lo) s_index_lo = p;
    if (p + bytes > s_index_hi) s_index_hi = p + bytes;
    if ((reinterpret_cast<uintptr_t>(p) >> 16) == ((reinterpret_cast<uintptr_t>(p + bytes) - 1) >> 16))
        s_index_page_bloom |= index_bloom_bit(p);
    else
        s_index_page_bloom = ~0ull;
    return true;
}

void sets_abort_draw() {
    Descriptors& d = g_sets;
    d.writes.clear(), d.set_index.clear(), d.buffers.clear(), d.images.clear(), d.texel_views.clear();
    d.set_counts[0] = d.set_counts[1] = d.set_counts[2] = d.set_counts[3] = 0;
    for (int k = 0; k < 4; k++) d.sets[k] = VK_NULL_HANDLE;
    s_cached_sh_count = 0;
    s_cached_sh0 = nullptr;
    s_cached_sh1 = nullptr;
    s_cached_all_fast_ready = false;
    s_last_set2 = VK_NULL_HANDLE;
    s_last_set2_layout = VK_NULL_HANDLE;
    s_last_set2_gen = 0;
    if (s_active_sh_slot) {
        s_active_sh_slot->submit_gen = 0;
        s_active_sh_slot->last_set2 = VK_NULL_HANDLE;
        s_active_sh_slot = nullptr;
    }
}

void sets_begin_submit() {
    s_submit_texel_gen++;
    s_active_sh_slot = nullptr;
    s_cached_zero_valid = false;
    s_cached_sh_count = 0;
    s_cached_sh0 = nullptr;
    s_cached_sh1 = nullptr;
    s_cached_need_break = 0;
    s_cached_tex_pool = 0;
    s_cached_smp_pool = 0;
    s_cached_all_fast_ready = false;
    s_cached_fast_ready_frame = 0;
    s_cached_pass_serial = UINT64_MAX;
    s_cached_pass_written = UINT32_MAX;
    s_last_set2 = VK_NULL_HANDLE;
    s_last_set2_layout = VK_NULL_HANDLE;
    s_last_set2_gen = 0;
    s_last_const_block[0] = s_last_const_block[1] = nullptr;
    s_last_const_block_ver[0] = s_last_const_block_ver[1] = 0;
    s_ubo_valid_mask[0] = s_ubo_valid_mask[1] = 0;
    s_ssbo_valid_mask[0] = s_ssbo_valid_mask[1] = 0;
    s_ubo_lo = s_ssbo_lo = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);
    s_ubo_hi = s_ssbo_hi = nullptr;
    if (s_addr_ubo_group_mask) {
        std::memset(s_addr_ubo_valid_words, 0, sizeof s_addr_ubo_valid_words);
        s_addr_ubo_group_mask = 0;
        s_addr_ubo_page_bloom = 0;
    }
    const uint64_t cur_frame_id = g_frame.load(std::memory_order_relaxed) + 1;
    const uint64_t cur_evict_epoch = cache_evict_epoch();
    if (s_index_frame_id != cur_frame_id || s_index_evict_epoch != cur_evict_epoch) {
        s_index_frame_id = cur_frame_id;
        s_index_evict_epoch = cur_evict_epoch;
        if (s_index_group_mask) {
            std::memset(s_index_valid_words, 0, sizeof s_index_valid_words);
            s_index_group_mask = 0;
            s_index_lo = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);
            s_index_hi = nullptr;
            s_index_page_bloom = 0;
        }
    }
    s_support_cache.gen = 0;
    s_const_data_cache[0].gen = s_const_data_cache[1].gen = 0;
    uint64_t mark = t_replay_mark, epoch = current_epoch();
    if (!mark || mark != g_handle_mark || epoch != g_handle_epoch) {
        if (handles_sync_to_mark(mark, epoch)) std::memset(s_last_resolved, 0, sizeof s_last_resolved);
    }
    sets_invalidate_bound();
    static uint64_t s_last_vf_serial = 0;
    static uint64_t s_last_desc_epoch = 0;
    static uint64_t s_last_ssbo_epoch = 0;
    const uint64_t vf_ser = view_forget_serial();
    const bool force_rotate = (g_set_used >= kSetSlots / 2);
    const uint64_t desc_epoch = frame_descriptor_epoch(force_rotate);
    if (desc_epoch != s_last_desc_epoch || vf_ser != s_last_vf_serial) {
        std::memset(s_last_resolved, 0, sizeof s_last_resolved);
        if (g_set_arena.capacity() < 65536) g_set_arena.reserve(65536);
        g_set_generation++, g_set_used = 0, g_set_arena.clear();
        s_last_desc_epoch = desc_epoch;
        s_last_vf_serial = vf_ser;
    }
    const bool force_ssbo_rotate = (g_set1_used >= kSet1Slots / 2);
    const uint64_t ssbo_epoch = frame_ssbo_descriptor_epoch(force_ssbo_rotate);
    if (ssbo_epoch != s_last_ssbo_epoch) {
        if (g_set1_arena.capacity() < 32768) g_set1_arena.reserve(32768);
        g_set1_generation++, g_set1_used = 0, g_set1_arena.clear();
        s_last_ssbo_epoch = ssbo_epoch;
    }
    g_support_used = g_constants_used = 0;
}

void sets_log() {
    if (g_handle_hits + g_handle_misses + g_sets_skipped)
        log("nvn: texture handles: %llu from the submit's cache, %llu looked up; %llu empty descriptor sets skipped (resets: cap=%llu obj=%llu pool=%llu empty_re=%llu | dirty: obj=%llu pool=%llu | tex: fast=%llu slow=%llu sready=%llu imgof=%llu | ns: slot=%.1fms lock=%.1fms ready=%.1fms)",
            (unsigned long long)g_handle_hits, (unsigned long long)g_handle_misses, (unsigned long long)g_sets_skipped,
            (unsigned long long)g_hreset_cap, (unsigned long long)g_hreset_obj, (unsigned long long)g_hreset_pool,
            (unsigned long long)g_hempty_re, (unsigned long long)g_obj_dirty_seen, (unsigned long long)g_pool_dirty_seen,
            (unsigned long long)g_tex_fast_hits, (unsigned long long)g_tex_slow_draws,
            (unsigned long long)g_tex_sampled_ready_calls, (unsigned long long)g_tex_image_of_calls,
            g_tex_ns_slot * 1e-6, g_tex_ns_lock * 1e-6, g_tex_ns_ready * 1e-6);
    if (g_set_hits + g_set_misses)
        log("nvn: descriptor sets: %llu reused from the submit's cache, %llu made", (unsigned long long)g_set_hits,
            (unsigned long long)g_set_misses);
    if (g_sets_bound + g_sets_bind_skipped)
        log("nvn: descriptor set binds: %llu calls, %llu sets bound, %llu redundant binds skipped",
            (unsigned long long)g_sets_bind_calls, (unsigned long long)g_sets_bound,
            (unsigned long long)g_sets_bind_skipped);
    g_handle_hits = g_handle_misses = g_sets_skipped = g_set_hits = g_set_misses = 0;
    g_hreset_cap = g_hreset_obj = g_hreset_pool = g_hempty_re = 0;
    g_obj_dirty_seen = g_pool_dirty_seen = 0;
    g_tex_ns_slot = g_tex_ns_lock = g_tex_ns_ready = 0;
    g_tex_fast_hits = g_tex_slow_draws = g_tex_sampled_ready_calls = g_tex_image_of_calls = 0;
    g_sets_bind_calls = g_sets_bound = g_sets_bind_skipped = 0;
}

}  // namespace nx::nvn::replay
