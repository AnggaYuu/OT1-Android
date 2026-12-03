// Vertex inputs with integer formats (docs/nvn/DEBUG.md #20). The offline translator declares every vertex input as a
// float vec4 (TRANSLATOR.md, "What only the runtime knows"): on Maxwell an attribute of an integer format arrives in
// the shader as the integer's bits, and the code reinterprets them (skinning: `floatBitsToInt(blend_index) * 48`).
// With a float input, Vulkan/Metal convert the integer to a float value (3 -> 3.0 = 0x40400000), so every bone index
// was garbage and skinned models (every character) were drawn with matrices read from past the palette.
//
// patch_int_inputs() rewrites a module so the chosen locations are declared as ivec4/uvec4 and every load is bitcast
// back to the float the rest of the code expects: the Maxwell semantics exactly.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <nx/game.h>

#include "nvn_octopath2_cas_spirv.inc"
#include "nvn_pipeline.h"
#include "nvn_vk.h"

namespace nx::nvn {

namespace {

enum : uint32_t {
    OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32, OpFunction = 54, OpVariable = 59,
    OpLoad = 61, OpAccessChain = 65, OpInBoundsAccessChain = 66, OpDecorate = 71, OpBitcast = 124,
    DecorationLocation = 30, StorageInput = 1,
};

struct Inst {
    size_t at;  // word index
    uint32_t op, len;
};

// True if the instruction at `w` passes pointer `id` to something other than a load or an access chain: OpStore,
// OpCopyMemory, OpFunctionCall, OpCopyObject, OpPtrAccessChain, OpExtInst (InterpolateAt*); with `load`, OpLoad too.
// Only operand positions that hold ids are compared (a literal, such as an OpExtInst number, can equal the id).
bool other_pointer_use(const uint32_t* w, uint32_t op, uint32_t len, uint32_t id, bool load) {
    auto any = [&](uint32_t from, uint32_t to) {
        for (uint32_t k = from; k < std::min(to, len); k++)
            if (w[k] == id) return true;
        return false;
    };
    switch (op) {
        case 61: return load && any(3, 4);                    // OpLoad: the pointer
        case 62: case 63: return any(1, 3);                   // OpStore, OpCopyMemory: the two operands
        case 57: case 12: return any(op == 57 ? 4 : 5, len);  // OpFunctionCall, OpExtInst: the arguments
        case 83: case 67: return any(3, len);                 // OpCopyObject, OpPtrAccessChain
        default: return false;
    }
}

}  // namespace

// 0 float (as is), 1 unsigned integer bits, 2 signed integer bits.
uint32_t vertex_int_kind(uint32_t nvn_format) {
    switch (vk_vertex_format(nvn_format)) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            return 1;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
            return 2;
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT:
            return nvn_format >= 0x55 && nvn_format <= 0x68 ? 0 : 1;  // 32-bit "scaled" wants the value: keep float
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return nvn_format >= 0x55 && nvn_format <= 0x68 ? 0 : 2;
        default: return 0;
    }
}

bool patch_int_inputs(const std::vector<uint32_t>& in, const uint8_t kinds[16], std::vector<uint32_t>& out) {
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> location;               // id -> Location
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ints;  // (width, signed) -> id
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> vecs;  // (component, count) -> id
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ptrs;  // (storage, pointee) -> id
    std::map<uint32_t, size_t> defined_at;               // type id -> word index
    uint32_t f32 = 0;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpTypeInt && n.len == 4) ints[{w[2], w[3]}] = w[1];
        else if (n.op == OpTypeFloat && n.len == 3 && w[2] == 32) f32 = w[1];
        else if (n.op == OpTypeVector && n.len == 4) vecs[{w[2], w[3]}] = w[1];
        else if (n.op == OpTypePointer && n.len == 4) ptrs[{w[2], w[3]}] = w[1];
        if (n.op >= OpTypeInt && n.op <= OpTypePointer) defined_at[w[1]] = n.at;
    }
    if (!f32) return false;
    uint32_t v4f = vecs.count({f32, 4}) ? vecs[{f32, 4}] : 0;
    uint32_t ptr_v4f = v4f && ptrs.count({StorageInput, v4f}) ? ptrs[{StorageInput, v4f}] : 0;
    if (!ptr_v4f) return false;

    // The input variables to change, and the types they need (added before the first function when missing).
    std::map<uint32_t, uint32_t> patched;  // variable or access chain id -> signedness (0 unsigned, 1 signed)
    size_t insert_at = in.size();          // the new types go right before the first patched variable
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len < 4 || w[3] != StorageInput || w[1] != ptr_v4f) continue;
        auto l = location.find(w[2]);
        if (l == location.end() || l->second >= 16 || !kinds[l->second]) continue;
        patched[w[2]] = kinds[l->second] == 2 ? 1 : 0;
        insert_at = std::min(insert_at, n.at);
    }
    if (patched.empty()) return false;
    std::vector<uint32_t> types;
    struct Types { uint32_t scalar, vec4, ptr_scalar, ptr_vec4; } t[2] = {};
    bool ok = true;  // false if an existing type we reuse is declared after the insertion point
    for (uint32_t s = 0; s < 2; s++) {
        bool used = false;
        for (auto& p : patched) used |= p.second == s;
        if (!used) continue;
        auto get = [&](auto& table, std::pair<uint32_t, uint32_t> key, uint32_t op, uint32_t a, uint32_t b) {
            auto it = table.find(key);
            if (it != table.end()) {
                if (defined_at.count(it->second) && defined_at[it->second] > insert_at) ok = false;
                return it->second;
            }
            uint32_t id = bound++;
            types.insert(types.end(), {(4u << 16) | op, id, a, b});
            table[key] = id;
            return id;
        };
        t[s].scalar = get(ints, {32, s}, OpTypeInt, 32, s);
        t[s].vec4 = get(vecs, {t[s].scalar, 4}, OpTypeVector, t[s].scalar, 4);
        t[s].ptr_scalar = get(ptrs, {StorageInput, t[s].scalar}, OpTypePointer, StorageInput, t[s].scalar);
        t[s].ptr_vec4 = get(ptrs, {StorageInput, t[s].vec4}, OpTypePointer, StorageInput, t[s].vec4);
    }

    if (!ok) return false;
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == insert_at) out.insert(out.end(), types.begin(), types.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpVariable && patched.count(w[2])) {
            w[1] = t[patched[w[2]]].ptr_vec4;
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched.count(w[3])) {
            uint32_t s = patched[w[3]];
            if (n.len == 4) return false;  // a chain with no index: not produced by the translator
            w[1] = t[s].ptr_scalar;  // one index into a vec4: a scalar
            patched[w[2]] = s;
        } else if (n.op == OpLoad && n.len >= 4 && patched.count(w[3])) {
            uint32_t s = patched[w[3]], type = w[1], result = w[2], loaded = bound++;
            w[1] = type == v4f ? t[s].vec4 : t[s].scalar;
            w[2] = loaded;
            out.insert(out.end(), w.begin(), w.end());
            out.insert(out.end(), {(4u << 16) | OpBitcast, type, result, loaded});
            continue;
        } else if (n.op == 62 || n.op == 63 || n.op == 57 || n.op == 83 || n.op == 67) {
            // OpStore, OpCopyMemory, OpFunctionCall, OpCopyObject, OpPtrAccessChain on a patched pointer would keep
            // the float type (the translator emits none of them for inputs): leave this module as it is.
            for (uint32_t k = 1; k < n.len; k++)
                if (patched.count(w[k])) return false;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

bool patch_int_outputs(const std::vector<uint32_t>& in, const uint8_t out_kinds[8], std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpEntryPointOp = 15, OpStore = 62, OpCopyMemory = 63, OpFunctionCall = 57,
        OpPtrAccessChain = 67, OpCopyObject = 83, StorageOutput = 3, ModelFragment = 4,
    };
    if (in.size() < 5 || !out_kinds) return false;
    bool any_kind = false;
    for (int k = 0; k < 8; k++) any_kind |= (out_kinds[k] != 0);
    if (!any_kind) return false;

    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t bound = in[3];
    bool is_fragment = false;
    std::map<uint32_t, uint32_t> location;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ints, vecs, ptrs;
    std::map<uint32_t, size_t> defined_at;
    uint32_t f32 = 0;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPointOp && n.len >= 3) is_fragment |= (w[1] == ModelFragment);
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpTypeInt && n.len == 4) ints[{w[2], w[3]}] = w[1];
        else if (n.op == OpTypeFloat && n.len == 3 && w[2] == 32) f32 = w[1];
        else if (n.op == OpTypeVector && n.len == 4) vecs[{w[2], w[3]}] = w[1];
        else if (n.op == OpTypePointer && n.len == 4) ptrs[{w[2], w[3]}] = w[1];
        if (n.op >= 19 && n.op <= 39 && n.len >= 2) defined_at[w[1]] = n.at;
    }
    if (!is_fragment || !f32) return false;
    uint32_t v4f = vecs.count({f32, 4}) ? vecs[{f32, 4}] : 0;
    uint32_t ptr_v4f = v4f && ptrs.count({StorageOutput, v4f}) ? ptrs[{StorageOutput, v4f}] : 0;
    uint32_t ptr_f32 = ptrs.count({StorageOutput, f32}) ? ptrs[{StorageOutput, f32}] : 0;
    if (!ptr_v4f && !ptr_f32) return false;

    struct PatchedOut { uint32_t sign; bool is_vec; };
    std::map<uint32_t, PatchedOut> patched;
    size_t insert_at = in.size();
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len < 4 || w[3] != StorageOutput) continue;
        bool is_vec = (ptr_v4f && w[1] == ptr_v4f);
        if (!is_vec && !(ptr_f32 && w[1] == ptr_f32)) continue;
        auto l = location.find(w[2]);
        if (l == location.end() || l->second >= 8 || !out_kinds[l->second]) continue;
        patched[w[2]] = {out_kinds[l->second] == 2 ? 1u : 0u, is_vec};
        insert_at = std::min(insert_at, n.at);
    }
    if (patched.empty()) return false;

    std::vector<uint32_t> types;
    struct Types { uint32_t scalar, vec4, ptr_scalar, ptr_vec4; } t[2] = {};
    bool ok = true;
    for (uint32_t s = 0; s < 2; s++) {
        bool used = false, need_vec = false;
        for (const auto& [id, p] : patched) {
            if (p.sign == s) used = true, need_vec |= p.is_vec;
        }
        if (!used) continue;
        auto get = [&](auto& table, std::pair<uint32_t, uint32_t> key, uint32_t op, uint32_t a, uint32_t b) {
            auto it = table.find(key);
            if (it != table.end()) {
                if (defined_at.count(it->second) && defined_at[it->second] > insert_at) ok = false;
                return it->second;
            }
            uint32_t id = bound++;
            types.insert(types.end(), {(4u << 16) | op, id, a, b});
            table[key] = id;
            return id;
        };
        t[s].scalar = get(ints, {32, s}, OpTypeInt, 32, s);
        t[s].ptr_scalar = get(ptrs, {StorageOutput, t[s].scalar}, OpTypePointer, StorageOutput, t[s].scalar);
        if (need_vec) {
            t[s].vec4 = get(vecs, {t[s].scalar, 4}, OpTypeVector, t[s].scalar, 4);
            t[s].ptr_vec4 = get(ptrs, {StorageOutput, t[s].vec4}, OpTypePointer, StorageOutput, t[s].vec4);
        }
    }
    if (!ok) return false;

    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == insert_at) out.insert(out.end(), types.begin(), types.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpVariable && patched.count(w[2])) {
            const PatchedOut& p = patched[w[2]];
            w[1] = p.is_vec ? t[p.sign].ptr_vec4 : t[p.sign].ptr_scalar;
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched.count(w[3])) {
            const PatchedOut& p = patched[w[3]];
            if (n.len == 4 || !p.is_vec) return false;
            w[1] = t[p.sign].ptr_scalar;
            patched[w[2]] = {p.sign, false};
        } else if (n.op == OpStore && n.len >= 3 && (patched.count(w[1]) || patched.count(w[2]))) {
            if (!patched.count(w[1]) || patched.count(w[2])) return false;
            const PatchedOut& p = patched[w[1]];
            uint32_t cast_ty = p.is_vec ? t[p.sign].vec4 : t[p.sign].scalar;
            uint32_t cast_id = bound++;
            out.insert(out.end(), {(4u << 16) | OpBitcast, cast_ty, cast_id, w[2]});
            w[2] = cast_id;
        } else if (n.op == OpLoad && n.len >= 4 && patched.count(w[3])) {
            const PatchedOut& p = patched[w[3]];
            uint32_t orig_type = w[1], orig_res = w[2], loaded = bound++;
            w[1] = p.is_vec ? t[p.sign].vec4 : t[p.sign].scalar;
            w[2] = loaded;
            out.insert(out.end(), w.begin(), w.end());
            out.insert(out.end(), {(4u << 16) | OpBitcast, orig_type, orig_res, loaded});
            continue;
        } else if (n.op == OpCopyMemory || n.op == OpFunctionCall || n.op == OpCopyObject || n.op == OpPtrAccessChain) {
            for (uint32_t k = 1; k < n.len; k++)
                if (patched.count(w[k])) return false;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

bool patch_int_samplers(const std::vector<uint32_t>& in, uint32_t binding_base,
                        uint64_t uint_mask, uint64_t sint_mask, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpName = 5, OpMemberName = 6, OpEntryPointOp = 15, OpTypeImage = 25, OpTypeSampledImage = 27,
        OpMemberDecorate = 72, OpImageSampleImplicitLod = 87, OpImageSampleExplicitLod = 88,
        OpImageSampleProjImplicitLod = 91, OpImageSampleProjExplicitLod = 92, OpImageFetch = 95,
        OpImageGather = 96, OpImage = 100, OpImageQuerySizeLod = 103, OpImageQuerySize = 104,
        OpImageQueryLevels = 106, OpImageQuerySamples = 107,
        StorageUniformConstant = 0, DecorationBinding = 33, DecorationDescriptorSet = 34,
    };
    if (in.size() < 5 || (!uint_mask && !sint_mask)) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> dec_set, dec_bind, samp_img_to_img;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ints, vecs;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_info;
    std::map<uint32_t, std::vector<uint32_t>> img_words;
    std::map<uint32_t, size_t> defined_at;
    uint32_t f32 = 0;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpDecorate && n.len >= 4) {
            if (w[2] == DecorationDescriptorSet) dec_set[w[1]] = w[3];
            else if (w[2] == DecorationBinding) dec_bind[w[1]] = w[3];
        } else if (n.op == OpTypeInt && n.len == 4) {
            ints[{w[2], w[3]}] = w[1];
        } else if (n.op == OpTypeFloat && n.len == 3 && w[2] == 32) {
            f32 = w[1];
        } else if (n.op == OpTypeVector && n.len == 4) {
            vecs[{w[2], w[3]}] = w[1];
        } else if (n.op == OpTypeImage && n.len >= 9) {
            img_words[w[1]].assign(w, w + n.len);
        } else if (n.op == OpTypeSampledImage && n.len == 3) {
            samp_img_to_img[w[1]] = w[2];
        } else if (n.op == OpTypePointer && n.len == 4) {
            ptr_info[w[1]] = {w[2], w[3]};
        }
        if (n.op >= 19 && n.op <= 39 && n.len >= 2) defined_at[w[1]] = n.at;
    }
    if (!f32) return false;
    uint32_t v4f = vecs.count({f32, 4}) ? vecs[{f32, 4}] : 0;
    if (!v4f) return false;

    struct VarPatch { uint32_t orig_img; uint32_t sign; bool is_sampled_image; };
    std::map<uint32_t, VarPatch> var_patch;
    size_t insert_at = in.size();
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len < 4 || w[3] != StorageUniformConstant) continue;
        auto ds = dec_set.find(w[2]), db = dec_bind.find(w[2]);
        if (ds == dec_set.end() || db == dec_bind.end() || ds->second != 2) continue;
        uint32_t b = db->second;
        if (b < binding_base || b >= binding_base + 64) continue;
        uint32_t bit = b - binding_base;
        uint32_t sign = 0;
        if (uint_mask >> bit & 1) sign = 0;
        else if (sint_mask >> bit & 1) sign = 1;
        else continue;
        auto pi = ptr_info.find(w[1]);
        if (pi == ptr_info.end()) continue;
        uint32_t pointee = pi->second.second, orig_img = 0;
        bool is_sampled = false;
        if (auto si = samp_img_to_img.find(pointee); si != samp_img_to_img.end()) {
            orig_img = si->second;
            is_sampled = true;
        } else if (img_words.count(pointee)) {
            orig_img = pointee;
            is_sampled = false;
        } else {
            continue;
        }
        auto iw = img_words.find(orig_img);
        if (iw == img_words.end() || iw->second[2] != f32) continue;
        var_patch[w[2]] = {orig_img, sign, is_sampled};
        insert_at = std::min(insert_at, n.at);
    }
    if (var_patch.empty()) return false;

    std::vector<uint32_t> types;
    uint32_t int_ty[2] = {}, vec4_ty[2] = {};
    bool ok = true;
    for (uint32_t s = 0; s < 2; s++) {
        bool used = false;
        for (const auto& [vid, vp] : var_patch) used |= (vp.sign == s);
        if (!used) continue;
        auto get_or_add = [&](auto& table, std::pair<uint32_t, uint32_t> key, uint32_t op, uint32_t a, uint32_t b) {
            auto it = table.find(key);
            if (it != table.end()) {
                if (defined_at.count(it->second) && defined_at[it->second] > insert_at) ok = false;
                return it->second;
            }
            uint32_t id = bound++;
            types.insert(types.end(), {(4u << 16) | op, id, a, b});
            table[key] = id;
            return id;
        };
        int_ty[s] = get_or_add(ints, {32, s}, OpTypeInt, 32, s);
        vec4_ty[s] = get_or_add(vecs, {int_ty[s], 4}, OpTypeVector, int_ty[s], 4);
    }
    if (!ok) return false;

    struct ImgTypes { uint32_t new_img = 0, new_samp = 0, new_ptr_samp = 0, new_ptr_img = 0; };
    std::map<std::pair<uint32_t, uint32_t>, ImgTypes> created;
    for (const auto& [vid, vp] : var_patch) {
        auto key = std::make_pair(vp.orig_img, vp.sign);
        ImgTypes& ct = created[key];
        if (!ct.new_img) {
            std::vector<uint32_t> w = img_words[vp.orig_img];
            ct.new_img = bound++;
            w[1] = ct.new_img;
            w[2] = int_ty[vp.sign];
            types.insert(types.end(), w.begin(), w.end());
        }
        if (vp.is_sampled_image && !ct.new_samp) {
            ct.new_samp = bound++;
            ct.new_ptr_samp = bound++;
            types.insert(types.end(), {(3u << 16) | OpTypeSampledImage, ct.new_samp, ct.new_img});
            types.insert(types.end(), {(4u << 16) | OpTypePointer, ct.new_ptr_samp, StorageUniformConstant, ct.new_samp});
        }
        if (!vp.is_sampled_image && !ct.new_ptr_img) {
            ct.new_ptr_img = bound++;
            types.insert(types.end(), {(4u << 16) | OpTypePointer, ct.new_ptr_img, StorageUniformConstant, ct.new_img});
        }
    }

    std::map<uint32_t, std::pair<uint32_t, uint32_t>> loaded_samp, extracted_img;
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == insert_at) out.insert(out.end(), types.begin(), types.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpVariable && var_patch.count(w[2])) {
            const VarPatch& vp = var_patch[w[2]];
            const ImgTypes& ct = created[{vp.orig_img, vp.sign}];
            w[1] = vp.is_sampled_image ? ct.new_ptr_samp : ct.new_ptr_img;
        } else if (n.op == OpLoad && n.len >= 4 && var_patch.count(w[3])) {
            const VarPatch& vp = var_patch[w[3]];
            const ImgTypes& ct = created[{vp.orig_img, vp.sign}];
            auto key = std::make_pair(vp.orig_img, vp.sign);
            if (vp.is_sampled_image) {
                w[1] = ct.new_samp;
                loaded_samp[w[2]] = key;
            } else {
                w[1] = ct.new_img;
                extracted_img[w[2]] = key;
            }
        } else if (n.op == OpImage && n.len >= 4 && loaded_samp.count(w[3])) {
            auto key = loaded_samp[w[3]];
            w[1] = created[key].new_img;
            extracted_img[w[2]] = key;
        } else if (n.op == OpImageFetch && n.len >= 5 && extracted_img.count(w[3])) {
            if (w[1] != v4f) return false;
            uint32_t s = extracted_img[w[3]].second;
            uint32_t orig_res = w[2], fresh = bound++;
            w[1] = vec4_ty[s];
            w[2] = fresh;
            out.insert(out.end(), w.begin(), w.end());
            out.insert(out.end(), {(4u << 16) | OpBitcast, v4f, orig_res, fresh});
            continue;
        } else if ((n.op == OpImageSampleImplicitLod || n.op == OpImageSampleExplicitLod ||
                    n.op == OpImageSampleProjImplicitLod || n.op == OpImageSampleProjExplicitLod ||
                    n.op == OpImageGather) &&
                   n.len >= 5 && loaded_samp.count(w[3])) {
            if (w[1] != v4f) return false;
            uint32_t s = loaded_samp[w[3]].second;
            uint32_t orig_res = w[2], fresh = bound++;
            w[1] = vec4_ty[s];
            w[2] = fresh;
            out.insert(out.end(), w.begin(), w.end());
            out.insert(out.end(), {(4u << 16) | OpBitcast, v4f, orig_res, fresh});
            continue;
        } else if ((n.op == OpImageQuerySizeLod || n.op == OpImageQuerySize ||
                    n.op == OpImageQueryLevels || n.op == OpImageQuerySamples) &&
                   n.len >= 4 && extracted_img.count(w[3])) {
            // Query ops already return integers regardless of sampled component type.
        } else if (n.op != OpName && n.op != OpMemberName && n.op != OpEntryPointOp &&
                   n.op != OpDecorate && n.op != OpMemberDecorate) {
            for (uint32_t k = 1; k < n.len; k++) {
                if (var_patch.count(w[k]) || loaded_samp.count(w[k]) || extracted_img.count(w[k]))
                    return false;
            }
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

bool decorate_readonly_ssbo_nonwritable(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    constexpr uint32_t StorageUniform = 2, StorageStorageBuffer = 12;
    constexpr uint32_t DecorationNonWritable = 24, DecorationDescriptorSet = 34;
    if (in.size() < 5) return false;
    std::map<uint32_t, uint32_t> dec_set;
    std::unordered_set<uint32_t> has_nw;
    std::vector<uint32_t> targets;
    size_t insert_pos = 0;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        const uint32_t* w = &in[i];
        if (!insert_pos && ((op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59))
            insert_pos = i;
        if (op == OpDecorate && len >= 3) {
            if (w[2] == DecorationDescriptorSet && len >= 4) dec_set[w[1]] = w[3];
            else if (w[2] == DecorationNonWritable) has_nw.insert(w[1]);
        } else if (op == OpVariable && len >= 4 && (w[3] == StorageUniform || w[3] == StorageStorageBuffer)) {
            if (dec_set.count(w[2]) && dec_set[w[2]] == 1 && !has_nw.count(w[2]))
                targets.push_back(w[2]);
        }
        i += len;
    }
    if (targets.empty() || !insert_pos) return false;
    out.assign(in.begin(), in.begin() + long(insert_pos));
    for (uint32_t id : targets) {
        out.push_back((3u << 16) | OpDecorate);
        out.push_back(id);
        out.push_back(DecorationNonWritable);
    }
    out.insert(out.end(), in.begin() + long(insert_pos), in.end());
    return true;
}

// ---- constant buffer reads past the bound size ------------------------------------------------------------------
// On Maxwell a constant buffer read past the bound size returns 0. The translator declares every bank as vec4[4096] and
// Metal checks nothing, so a computed index past the data reads whatever follows in the upload buffer. Wonder's lit
// materials (uber/agl fragment shaders) loop over a screen tile's light list in c[8]: the tile comes from gl_FragCoord
// scaled for a 384x216 grid (c[6][62].zw = 1/384, 1/216), so a 1920x1080 pass computes tiles up to ~800 while the bound
// list (0xb000 bytes) holds 144. The game relies on those reads returning 0 (no lights); here they returned garbage
// light counts, the loop ran for billions of iterations and Metal killed the command buffer (GPU hang ->
// VK_ERROR_DEVICE_LOST): the picture froze at the first talking-flower balloon of the prologue course while the game
// (and its sound) ran on (docs/nvn/DEBUG.md #21). Fix: the array index of such reads is clamped to 4095 (UMin: negative
// indices clamp too) and those bindings are bound zero-padded to 64 KB, so every read past the data returns 0.
bool clamp_uniform_indices(const std::vector<uint32_t>& in, std::vector<uint32_t>& out, uint64_t* bindings) {
    enum : uint32_t {
        OpExtInstImport = 11, OpExtInst = 12, OpConstant = 43, OpStore = 62, OpDecorate = 71, OpLabel = 248,
        DecorationBinding = 33, DecorationDescriptorSet = 34, StorageUniform = 2, GlslUMin = 38,
    };
    if (bindings) *bindings = 0;
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t glsl = 0, bound = in[3];
    std::map<uint32_t, uint32_t> binding, set, type_of;  // id -> Binding, DescriptorSet, value type
    std::map<uint32_t, uint32_t> ints;                    // int type id -> its 4095 constant (0: none yet)
    std::map<uint32_t, bool> uniform_var, constant;
    size_t first_function = in.size();
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpExtInstImport && n.len >= 3 &&
            std::strcmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450") == 0)
            glsl = w[1];
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationBinding) binding[w[1]] = w[3];
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationDescriptorSet) set[w[1]] = w[3];
        else if (n.op == OpTypeInt && n.len == 4 && w[2] == 32) ints.emplace(w[1], 0);
        else if (n.op == OpVariable && n.len >= 4 && w[3] == StorageUniform) uniform_var[w[2]] = true;
        else if (n.op == OpConstant && n.len >= 4) {
            constant[w[2]] = true;
            if (ints.count(w[1]) && w[3] == 4095) ints[w[1]] = w[2];
        } else if (n.op == OpFunction) first_function = std::min(first_function, n.at);
        // Values inside functions: <op> <type> <id> (the few instructions without a result are skipped).
        if (n.at > first_function && n.len >= 3 && n.op != OpStore && n.op != OpDecorate && n.op != OpLabel &&
            n.op != OpFunction && (n.op < 246 || n.op > 256))
            type_of.emplace(w[2], w[1]);
    }
    if (!glsl) return false;
    // The chains to clamp: base a set 0 uniform variable, then member 0, then a computed array index.
    std::map<size_t, uint32_t> clamp;  // word index of the chain -> index type
    uint64_t mask = 0;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if ((n.op != OpAccessChain && n.op != OpInBoundsAccessChain) || n.len < 6 || !uniform_var.count(w[3])) continue;
        if (constant.count(w[5]) || set[w[3]] != 0 || !binding.count(w[3]) || binding[w[3]] >= 64) continue;
        auto t = type_of.find(w[5]);
        if (t == type_of.end() || !ints.count(t->second)) continue;
        clamp[n.at] = t->second;
        mask |= 1ull << binding[w[3]];
    }
    if (bindings) *bindings = mask;
    if (clamp.empty()) return false;
    std::vector<uint32_t> constants;
    for (auto& [type, id] : ints)
        if (!id) {
            id = bound++;
            constants.insert(constants.end(), {(4u << 16) | OpConstant, type, id, 4095});
        }
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == first_function) out.insert(out.end(), constants.begin(), constants.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (auto c = clamp.find(n.at); c != clamp.end()) {
            uint32_t clamped = bound++;
            out.insert(out.end(), {(7u << 16) | OpExtInst, c->second, clamped, glsl, GlslUMin, w[5], ints[c->second]});
            w[5] = clamped;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

// Dynamic indexing into fixed-size Private/Function arrays (e.g. Maxwell local memory lmem arrays translated to
// StorageClass Private uint[16] in FE3H deferred lighting shaders like 8ca706a77050f786) can go out of bounds when
// a uniform index is 0 -> (x - 1) << 4 >> 2 == 0x3FFFFFFC. On Maxwell out-of-bounds LDL returns 0, whereas on Mali
// an out-of-bounds Private/TLS load faults the GPU MMU (VK_ERROR_DEVICE_LOST). Clamp dynamic array indices to
// [0, len - 1] with UMin and zero-initialize uninitialized Private arrays with OpConstantNull.
bool clamp_private_array_indices(const std::vector<uint32_t>& in, std::vector<uint32_t>& out, size_t* clamped_out) {
    enum : uint32_t {
        OpExtInstImport = 11, OpExtInst = 12, OpTypeArray = 28, OpTypePointer = 32, OpConstant = 43,
        OpConstantNull = 46, OpStore = 62, OpDecorate = 71, OpLabel = 248,
        StoragePrivate = 6, StorageFunction = 7, GlslUMin = 38,
    };
    if (clamped_out) *clamped_out = 0;
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t glsl = 0, bound = in[3];
    std::unordered_set<uint32_t> ints, constant;
    std::unordered_map<uint32_t, uint32_t> const_val, ptr_elem, arr_len, type_of;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> int_consts;
    struct ArrayVar {
        uint32_t sc = 0;
        uint32_t arr_type = 0;
        uint32_t len = 0;
        size_t decl_at = 0;
        bool has_init = false;
    };
    std::unordered_map<uint32_t, ArrayVar> arr_vars;
    size_t first_function = in.size();
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpExtInstImport && n.len >= 3 &&
            std::strcmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450") == 0) {
            glsl = w[1];
        } else if (n.op == OpTypeInt && n.len == 4 && w[2] == 32) {
            ints.insert(w[1]);
        } else if (n.op == OpConstant && n.len == 4) {
            constant.insert(w[2]);
            if (ints.count(w[1])) {
                const_val[w[2]] = w[3];
                int_consts.emplace(std::make_pair(w[1], w[3]), w[2]);
            }
        } else if (n.op == OpTypeArray && n.len == 4) {
            if (auto it = const_val.find(w[3]); it != const_val.end() && it->second > 0) {
                arr_len[w[1]] = it->second;
            }
        } else if (n.op == OpTypePointer && n.len == 4) {
            ptr_elem[w[1]] = w[3];
        } else if (n.op == OpVariable && n.len >= 4 && (w[3] == StoragePrivate || w[3] == StorageFunction)) {
            if (auto pit = ptr_elem.find(w[1]); pit != ptr_elem.end()) {
                if (auto ait = arr_len.find(pit->second); ait != arr_len.end()) {
                    arr_vars[w[2]] = {w[3], pit->second, ait->second, n.at, n.len >= 5};
                }
            }
        } else if (n.op == OpFunction) {
            first_function = std::min(first_function, n.at);
        }
        if (n.at > first_function && n.len >= 3 && n.op != OpStore && n.op != OpDecorate && n.op != OpLabel &&
            n.op != OpFunction && (n.op < 246 || n.op > 256)) {
            type_of.emplace(w[2], w[1]);
        }
    }
    if (!glsl || arr_vars.empty()) return false;
    std::map<size_t, std::pair<uint32_t, uint32_t>> clamp;  // chain at -> (index_type, max_idx)
    std::map<size_t, uint32_t> zero_init_priv_at;           // Private OpVariable at -> arr_type
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if ((n.op != OpAccessChain && n.op != OpInBoundsAccessChain) || n.len < 5) continue;
        auto av = arr_vars.find(w[3]);
        if (av == arr_vars.end()) continue;
        if (constant.count(w[4])) continue;
        auto t = type_of.find(w[4]);
        if (t == type_of.end() || !ints.count(t->second)) continue;
        clamp[n.at] = {t->second, av->second.len - 1};
        if (av->second.sc == StoragePrivate && !av->second.has_init) {
            zero_init_priv_at[av->second.decl_at] = av->second.arr_type;
        }
    }
    if (clamp.empty()) return false;
    std::vector<uint32_t> constants;
    for (const auto& [at, tm] : clamp) {
        if (!int_consts.count(tm)) {
            uint32_t cid = bound++;
            int_consts[tm] = cid;
            constants.insert(constants.end(), {(4u << 16) | OpConstant, tm.first, cid, tm.second});
        }
    }
    out.assign(in.begin(), in.begin() + 5);
    out.reserve(in.size() + constants.size() + zero_init_priv_at.size() * 4 + clamp.size() * 7);
    for (const Inst& n : insts) {
        if (n.at == first_function) out.insert(out.end(), constants.begin(), constants.end());
        if (auto zi = zero_init_priv_at.find(n.at); zi != zero_init_priv_at.end()) {
            const uint32_t* w = &in[n.at];
            uint32_t null_id = bound++;
            out.insert(out.end(), {(3u << 16) | OpConstantNull, zi->second, null_id});
            out.insert(out.end(), {(5u << 16) | OpVariable, w[1], w[2], w[3], null_id});
            continue;
        }
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (auto c = clamp.find(n.at); c != clamp.end()) {
            uint32_t clamped = bound++;
            uint32_t max_cid = int_consts[c->second];
            out.insert(out.end(), {(7u << 16) | OpExtInst, c->second.first, clamped, glsl, GlslUMin, w[4], max_cid});
            w[4] = clamped;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    if (clamped_out) *clamped_out = clamp.size();
    return true;
}

// ---- shared memory sized by the translator's default -------------------------------------------------------------
// The translator sizes a compute shader's shared memory with IGpuAccessor.QueryComputeSharedMemorySize(), which the
// harness does not answer: Ryujinx's default is 0xc000, so all 21 of Wonder's compute shaders that use shared memory
// declare uint[12288] (48 KB), past the M1's 32 KB of threadgroup memory, and Metal refuses the pipeline. The size
// the NVN compiler gave the program is in the control section (+0x754: 384..2312 bytes in Wonder; 0 exactly for the
// shaders without shared memory), the size Maxwell allocates per work group (docs/nvn/DEBUG.md #23).
// resize_shared_memory() redeclares the Workgroup array with ceil(bytes / 4) elements. Only shrinks.
bool resize_shared_memory(const std::vector<uint32_t>& in, uint32_t bytes, std::vector<uint32_t>& out) {
    enum : uint32_t { OpTypeArray = 28, OpConstant = 43, StorageWorkgroup = 4 };
    if (in.size() < 5 || !bytes) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> constant, array, ptr;  // id -> (type, value) / (elem, length id)
    std::map<uint32_t, uint32_t> int_width;                                  //   / (storage, pointee)
    uint32_t var = 0, count = 0;
    size_t var_at = 0;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpTypeInt && n.len == 4) int_width[w[1]] = w[2];
        else if (n.op == OpConstant && n.len == 4) constant[w[2]] = {w[1], w[3]};
        else if (n.op == OpTypeArray && n.len == 4) array[w[1]] = {w[2], w[3]};
        else if (n.op == OpTypePointer && n.len == 4) ptr[w[1]] = {w[2], w[3]};
        else if (n.op == OpVariable && n.len >= 4 && w[3] == StorageWorkgroup) var = w[2], var_at = n.at, count++;
    }
    if (count != 1) return false;  // none, or several (the translator declares one): leave the module as it is
    auto p = ptr.find(in[var_at + 1]);
    if (p == ptr.end()) return false;
    auto a = array.find(p->second.second);
    if (a == array.end() || int_width[a->second.first] != 32) return false;  // uint[N]
    auto c = constant.find(a->second.second);
    uint32_t elems = (bytes + 3) / 4;
    if (c == constant.end() || elems >= c->second.second) return false;
    // Uses other than access chains (a load or copy of the whole array) would need the old type.
    // (OpLoad, OpStore, OpCopyMemory, OpFunctionCall, OpCopyObject, OpPtrAccessChain; the translator emits none.)
    for (const Inst& n : insts)
        if (other_pointer_use(&in[n.at], n.op, n.len, var, true)) return false;
    uint32_t bound = in[3], length = bound++, type = bound++, pointer = bound++;
    out.assign(in.begin(), in.begin() + var_at);
    out.insert(out.end(), {(4u << 16) | OpConstant, c->second.first, length, elems,         //
                           (4u << 16) | OpTypeArray, type, a->second.first, length,          //
                           (4u << 16) | OpTypePointer, pointer, StorageWorkgroup, type});
    out.insert(out.end(), in.begin() + var_at, in.end());
    out[var_at + 12 + 1] = pointer;  // the variable's result type
    out[3] = bound;
    return true;
}

// ---- fragment inputs the vertex stage does not write -----------------------------------------------------------
// Metal links the stages by name: a fragment input with no vertex output of the same location fails the pipeline
// ("Fragment input(s) `user(locn6)` mismatching vertex shader output type(s) or not written by vertex shader"). On
// Maxwell such an attribute reads as (0, 0, 0, 1): Ryujinx initializes every output the next stage reads to that
// (Translator.cs, InitializeOutputComponent). default_unwritten_inputs() turns the chosen input locations of a
// fragment module into Private variables with that initializer (docs/nvn/DEBUG.md #24).
bool default_unwritten_inputs(const std::vector<uint32_t>& in, uint32_t locations, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpEntryPoint = 15, OpTypeBool = 20, OpTypeArray = 28, OpConstant = 43, OpConstantComposite = 44,
        OpBitcast = 124, OpLogicalOr = 166, OpSelect = 169, OpIEqual = 170, OpINotEqual = 171,
        OpUGreaterThanEqual = 175, OpShiftLeftLogical = 196, OpBitwiseAnd = 199,
        StoragePrivate = 6, ModelFragment = 4,
    };
    if (in.size() < 5 || !locations) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    std::map<uint32_t, uint32_t> location, scalar_width;         // id -> Location / int or float width
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> vec, ptr;  // id -> (component, count) / (storage, pointee)
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> arr_type;  // id -> (elem_type, len_const_id)
    std::map<uint32_t, uint32_t> const_u32, id_type;
    uint32_t bool_ty = 0, uint_ty = 0, float_ty = 0;
    bool fragment = false;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPoint && n.len >= 3) fragment |= w[1] == ModelFragment;
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpTypeBool && n.len == 2) bool_ty = w[1];
        else if (n.op == OpTypeInt && n.len == 4) {
            scalar_width[w[1]] = w[2];
            if (w[2] == 32 && w[3] == 0) uint_ty = w[1];
        } else if (n.op == OpTypeFloat && n.len == 3) {
            scalar_width[w[1]] = w[2];
            if (w[2] == 32) float_ty = w[1];
        } else if (n.op == OpTypeVector && n.len == 4) vec[w[1]] = {w[2], w[3]};
        else if (n.op == OpTypeArray && n.len == 4) arr_type[w[1]] = {w[2], w[3]};
        else if (n.op == OpTypePointer && n.len == 4) ptr[w[1]] = {w[2], w[3]};
        else if (n.op == OpConstant && n.len == 4) {
            const_u32[w[2]] = w[3];
            id_type[w[2]] = w[1];
        } else if (n.len >= 3 && (n.op == OpLoad || n.op == OpBitcast || n.op == OpShiftLeftLogical ||
                                  n.op == OpBitwiseAnd || n.op == 128 || n.op == 130 || n.op == 194 || n.op == 195)) {
            id_type[w[2]] = w[1];
        }
    }
    if (!fragment) return false;

    // The variables: 32-bit scalars or vectors (the translator declares user attributes as vec4).
    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> patched;  // variable or access chain id -> Private pointer type of its result
    std::map<uint32_t, uint32_t> private_ptr;  // pointee -> new Private pointer type
    std::map<uint32_t, uint32_t> init;         // variable -> initializer
    std::vector<uint32_t> globals;
    size_t insert_at = in.size();
    auto pointer_to = [&](uint32_t pointee) {
        auto& id = private_ptr[pointee];
        if (!id) {
            id = bound++;
            globals.insert(globals.end(), {(4u << 16) | OpTypePointer, id, StoragePrivate, pointee});
        }
        return id;
    };
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len != 4 || w[3] != StorageInput) continue;
        auto l = location.find(w[2]);
        if (l == location.end() || l->second >= 32 || !(locations >> l->second & 1)) continue;
        auto p = ptr.find(w[1]);
        if (p == ptr.end()) return false;
        uint32_t pointee = p->second.second, comp = pointee, count = 1;
        if (auto v = vec.find(pointee); v != vec.end()) comp = v->second.first, count = v->second.second;
        if (scalar_width[comp] != 32) return false;  // arrays, blocks, 16/64-bit: not produced for attributes
        insert_at = std::min(insert_at, n.at);
        uint32_t zero = bound++, one = bound++, value = bound++;
        globals.insert(globals.end(), {(4u << 16) | OpConstant, comp, zero, 0u,  //
                                       (4u << 16) | OpConstant, comp, one, 0x3f800000u});  // 1.0f (bits for ints)
        if (count == 1) {
            value = zero;
        } else {
            globals.insert(globals.end(), {((3u + count) << 16) | OpConstantComposite, pointee, value});
            for (uint32_t k = 0; k < count; k++) globals.push_back(k == 3 ? one : zero);
        }
        pointer_to(comp);  // for the access chains
        patched[w[2]] = pointer_to(pointee);
        init[w[2]] = value;
    }
    if (patched.empty()) {
        // Fallback for array-typed Input attributes (e.g. FE3H eye shader 0501a166fcbfca1c declaring vec4[16] at
        // Location 0 while VS writes only loc 0..9): guard OpLoad of OpAccessChain(V, idx, comp) so reads of
        // unwritten locations return (0, 0, 0, 1) instead of undefined Mali varying garbage.
        if (!bool_ty || !uint_ty || !float_ty) return false;
        struct ArrInput {
            uint32_t base = 0, len = 0, unw_mask = 0;
        };
        std::map<uint32_t, ArrInput> arr_vars;
        size_t const_insert_at = in.size();
        for (const Inst& n : insts) {
            const uint32_t* w = &in[n.at];
            if (n.op != OpVariable || n.len != 4 || w[3] != StorageInput) continue;
            auto l = location.find(w[2]);
            auto p = ptr.find(w[1]);
            if (l == location.end() || p == ptr.end()) continue;
            auto a = arr_type.find(p->second.second);
            if (a == arr_type.end()) continue;
            auto v = vec.find(a->second.first);
            auto lc = const_u32.find(a->second.second);
            if (v == vec.end() || v->second.first != float_ty || v->second.second != 4 || lc == const_u32.end()) continue;
            uint32_t alen = lc->second;
            if (alen == 0 || alen > 32 || l->second >= 32) continue;
            uint32_t mask = (locations >> l->second) & (alen == 32 ? ~0u : ((1u << alen) - 1u));
            if (!mask) continue;
            arr_vars[w[2]] = {l->second, alen, mask};
            const_insert_at = std::min(const_insert_at, n.at);
        }
        if (arr_vars.empty()) return false;
        struct ArrLoadInfo {
            uint32_t len, unw_mask, idx_id, comp_id;
        };
        std::map<uint32_t, ArrLoadInfo> ac_map;
        for (const Inst& n : insts) {
            const uint32_t* w = &in[n.at];
            if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len == 6) {
                auto it = arr_vars.find(w[3]);
                if (it != arr_vars.end()) {
                    ac_map[w[2]] = {it->second.len, it->second.unw_mask, w[4], w[5]};
                }
            }
        }
        if (ac_map.empty()) return false;
        uint32_t c0u = bound++, c1u = bound++, c3u = bound++, c0f = bound++, c1f = bound++;
        std::vector<uint32_t> cdefs = {
            (4u << 16) | OpConstant, uint_ty, c0u, 0u,
            (4u << 16) | OpConstant, uint_ty, c1u, 1u,
            (4u << 16) | OpConstant, uint_ty, c3u, 3u,
            (4u << 16) | OpConstant, float_ty, c0f, 0u,
            (4u << 16) | OpConstant, float_ty, c1f, 0x3f800000u,
        };
        std::map<uint32_t, uint32_t> uconst_cache;
        auto get_uconst = [&](uint32_t val) {
            auto& id = uconst_cache[val];
            if (!id) {
                id = bound++;
                cdefs.insert(cdefs.end(), {(4u << 16) | OpConstant, uint_ty, id, val});
            }
            return id;
        };
        for (const auto& [vid, ai] : arr_vars) {
            (void)vid;
            get_uconst(ai.len);
            get_uconst(ai.unw_mask);
        }
        bool patched_any = false;
        out.assign(in.begin(), in.begin() + 5);
        for (const Inst& n : insts) {
            if (n.at == const_insert_at) out.insert(out.end(), cdefs.begin(), cdefs.end());
            const uint32_t* w = &in[n.at];
            if (n.op == OpLoad && n.len == 4 && w[1] == float_ty) {
                auto it = ac_map.find(w[3]);
                if (it != ac_map.end()) {
                    const ArrLoadInfo& li = it->second;
                    uint32_t raw_id = bound++;
                    out.insert(out.end(), {(4u << 16) | OpLoad, float_ty, raw_id, w[3]});
                    uint32_t idx_u = li.idx_id;
                    if (id_type[li.idx_id] != uint_ty) {
                        idx_u = bound++;
                        out.insert(out.end(), {(4u << 16) | OpBitcast, uint_ty, idx_u, li.idx_id});
                    }
                    uint32_t comp_u = li.comp_id;
                    if (id_type[li.comp_id] != uint_ty) {
                        comp_u = bound++;
                        out.insert(out.end(), {(4u << 16) | OpBitcast, uint_ty, comp_u, li.comp_id});
                    }
                    uint32_t sh = bound++, msk = bound++, bit_set = bound++, oob = bound++, is_unw = bound++;
                    uint32_t is_w = bound++, def_v = bound++;
                    out.insert(out.end(), {
                        (5u << 16) | OpShiftLeftLogical, uint_ty, sh, c1u, idx_u,
                        (5u << 16) | OpBitwiseAnd, uint_ty, msk, sh, get_uconst(li.unw_mask),
                        (5u << 16) | OpINotEqual, bool_ty, bit_set, msk, c0u,
                        (5u << 16) | OpUGreaterThanEqual, bool_ty, oob, idx_u, get_uconst(li.len),
                        (5u << 16) | OpLogicalOr, bool_ty, is_unw, oob, bit_set,
                        (5u << 16) | OpIEqual, bool_ty, is_w, comp_u, c3u,
                        (6u << 16) | OpSelect, float_ty, def_v, is_w, c1f, c0f,
                        (6u << 16) | OpSelect, float_ty, w[2], is_unw, def_v, raw_id,
                    });
                    patched_any = true;
                    continue;
                }
            }
            out.insert(out.end(), in.begin() + long(n.at), in.begin() + long(n.at + n.len));
        }
        if (!patched_any) return false;
        out[3] = bound;
        return true;
    }

    const bool interface_private = in[1] >= 0x10400;  // SPIR-V 1.4+: every global is in the interface list
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == insert_at) out.insert(out.end(), globals.begin(), globals.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpEntryPoint && !interface_private) {
            size_t k = 3;
            while (k < w.size() && (w[k] >> 24) != 0) k++;  // the name: a nul-terminated string
            std::vector<uint32_t> e(w.begin(), w.begin() + std::min(k + 1, w.size()));
            for (size_t j = k + 1; j < w.size(); j++)
                if (!patched.count(w[j])) e.push_back(w[j]);
            e[0] = uint32_t(e.size()) << 16 | OpEntryPoint;
            w = std::move(e);
        } else if (n.op == OpDecorate && n.len >= 3 && patched.count(w[1])) {
            continue;  // Location, interpolation: Input/Output only
        } else if (n.op == OpVariable && patched.count(w[2]) && init.count(w[2])) {
            w = {(5u << 16) | OpVariable, patched[w[2]], w[2], StoragePrivate, init[w[2]]};
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched.count(w[3])) {
            auto p = ptr.find(w[1]);
            if (p == ptr.end() || !private_ptr.count(p->second.second)) return false;
            w[1] = patched[w[2]] = private_ptr[p->second.second];
        } else {
            for (auto& [id, type] : patched)
                if (other_pointer_use(w.data(), n.op, n.len, id, false)) return false;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

bool patch_dual_src_output(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpEntryPointOp = 15, StorageOutput = 3, ModelFragment = 4, DecorationIndex = 31,
    };
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    bool fragment = false;
    std::map<uint32_t, uint32_t> location;
    std::unordered_set<uint32_t> has_index, out_vars;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPointOp && n.len >= 3) fragment |= w[1] == ModelFragment;
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationIndex) has_index.insert(w[1]);
        else if (n.op == OpVariable && n.len >= 4 && w[3] == StorageOutput) out_vars.insert(w[2]);
    }
    if (!fragment) return false;
    std::unordered_set<uint32_t> targets;
    for (uint32_t v : out_vars) {
        auto it = location.find(v);
        if (it != location.end() && it->second == 1 && !has_index.count(v)) targets.insert(v);
    }
    if (targets.empty()) return false;
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation && targets.count(w[1])) {
            w[3] = 0u;  // Location 0
            out.insert(out.end(), w.begin(), w.end());
            out.insert(out.end(), {(4u << 16) | OpDecorate, w[1], DecorationIndex, 1u});  // Index 1
            continue;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    return true;
}

bool strip_unused_fragment_outputs(const std::vector<uint32_t>& in, uint32_t unused_mask, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpName = 5, OpMemberName = 6, OpEntryPointOp = 15, OpStore = 62, OpMemberDecorate = 72,
        StorageOutput = 3, StoragePrivate = 6, ModelFragment = 4,
    };
    if (in.size() < 5 || !unused_mask) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    std::map<uint32_t, uint32_t> location;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ptr;
    std::map<uint32_t, size_t> defined_at;
    bool fragment = false;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPointOp && n.len >= 3) fragment |= w[1] == ModelFragment;
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpTypePointer && n.len == 4) ptr[w[1]] = {w[2], w[3]};
        if (n.op >= 19 && n.op <= 39 && n.len >= 2) defined_at[w[1]] = n.at;
    }
    if (!fragment) return false;

    std::unordered_set<uint32_t> patched_vars;
    std::map<uint32_t, uint32_t> patched;  // var or access-chain id -> pointee type id
    size_t insert_at = in.size();
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len < 4 || w[3] != StorageOutput) continue;
        auto l = location.find(w[2]);
        if (l == location.end() || l->second >= 32 || !(unused_mask >> l->second & 1)) continue;
        auto p = ptr.find(w[1]);
        if (p == ptr.end() || p->second.first != StorageOutput) return false;
        patched_vars.insert(w[2]);
        patched[w[2]] = p->second.second;
        insert_at = std::min(insert_at, n.at);
    }
    if (patched_vars.empty()) return false;

    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched.count(w[3])) {
            auto p = ptr.find(w[1]);
            if (p == ptr.end()) return false;
            patched[w[2]] = p->second.second;
        } else if (n.op == OpLoad && n.len >= 4 && patched.count(w[3])) {
            // Reading a Private variable is valid with the original load type.
        } else if (n.op == OpStore && n.len >= 3) {
            if (patched.count(w[2])) return false;
        } else if (n.op != OpName && n.op != OpMemberName && n.op != OpEntryPointOp &&
                   n.op != OpDecorate && n.op != OpMemberDecorate && n.op != OpVariable) {
            for (const auto& [id, pointee] : patched) {
                for (uint32_t k = 1; k < n.len; k++)
                    if (w[k] == id && (other_pointer_use(w, n.op, n.len, id, false) || n.op == 169 || n.op == 245))
                        return false;
            }
        }
    }

    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> private_ptr;
    std::vector<uint32_t> globals;
    for (const auto& [id, pointee] : patched) {
        auto& pid = private_ptr[pointee];
        if (!pid) {
            if (defined_at.count(pointee) && defined_at[pointee] >= insert_at) return false;
            pid = bound++;
            globals.insert(globals.end(), {(4u << 16) | OpTypePointer, pid, StoragePrivate, pointee});
        }
    }

    const bool interface_private = in[1] >= 0x10400;
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == insert_at) out.insert(out.end(), globals.begin(), globals.end());
        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpEntryPointOp && !interface_private) {
            size_t k = 3;
            while (k < w.size() && (w[k] >> 24) != 0) k++;
            std::vector<uint32_t> e(w.begin(), w.begin() + std::min(k + 1, w.size()));
            for (size_t j = k + 1; j < w.size(); j++)
                if (!patched_vars.count(w[j])) e.push_back(w[j]);
            e[0] = uint32_t(e.size()) << 16 | OpEntryPointOp;
            w = std::move(e);
        } else if (n.op == OpDecorate && n.len >= 3 && patched_vars.count(w[1])) {
            continue;
        } else if (n.op == OpVariable && n.len >= 4 && patched_vars.count(w[2])) {
            w[1] = private_ptr[patched[w[2]]];
            w[3] = StoragePrivate;
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched.count(w[2])) {
            w[1] = private_ptr[patched[w[2]]];
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

bool patch_vertex_to_compute(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpName = 5, OpCapability = 17, OpEntryPointOp = 15, OpExecutionMode = 16,
        OpTypeBool = 20, OpTypeInt = 21, OpTypeVector = 23, OpTypeArray = 28, OpTypeRuntimeArray = 29,
        OpTypeStruct = 30, OpTypePointer = 32, OpConstant = 43, OpFunction = 54, OpFunctionEnd = 56,
        OpVariable = 59, OpLoad = 61, OpStore = 62, OpAccessChain = 65, OpInBoundsAccessChain = 66,
        OpDecorate = 71, OpMemberDecorate = 72, OpCompositeExtract = 81, OpBitcast = 124,
        OpIAdd = 128, OpUGreaterThanEqual = 175, OpPhi = 245, OpSelectionMerge = 247, OpLabel = 248,
        OpBranchConditional = 250, OpReturn = 253,
        ModelVertex = 0, ModelGLCompute = 5, ExecutionModeLocalSize = 17,
        StorageInput = 1, StorageOutput = 3, StoragePrivate = 6, StorageFunction = 7, StoragePushConstant = 9,
        DecorationBlock = 2, DecorationBuiltIn = 11, DecorationOffset = 35,
        BuiltInGlobalInvocationId = 28, BuiltInVertexIndex = 42,
    };
    if (in.size() < 5 || in[0] != 0x07230203u) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }

    uint32_t entry_id = 0;
    bool is_vertex = false;
    std::map<uint32_t, uint32_t> builtin;
    uint32_t u32 = 0, s32 = 0, t_bool = 0;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> vecs;  // (comp, count) -> id
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ptr;    // ptr_id -> (sc, pointee)
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ptr_by_key;
    std::map<uint32_t, uint32_t> arr_elem;
    std::unordered_set<uint32_t> is_struct, out_structs, out_vars;
    std::map<uint32_t, size_t> defined_at;
    size_t first_type_at = in.size(), first_func_at = in.size();

    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (first_type_at == in.size() && ((n.op >= 19 && n.op <= 39) || (n.op >= 41 && n.op <= 52) || n.op == OpVariable))
            first_type_at = n.at;
        if (first_func_at == in.size() && n.op == OpFunction)
            first_func_at = n.at;
        if (n.op == OpEntryPointOp && n.len >= 3) {
            is_vertex = (w[1] == ModelVertex);
            entry_id = w[2];
        } else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationBuiltIn) {
            builtin[w[1]] = w[3];
        } else if (n.op == OpTypeBool && n.len == 2) {
            t_bool = w[1];
        } else if (n.op == OpTypeInt && n.len == 4 && w[2] == 32) {
            if (w[3] == 0) u32 = w[1];
            else if (w[3] == 1) s32 = w[1];
        } else if (n.op == OpTypeVector && n.len == 4) {
            vecs[{w[2], w[3]}] = w[1];
        } else if ((n.op == OpTypeArray || n.op == OpTypeRuntimeArray) && n.len >= 3) {
            arr_elem[w[1]] = w[2];
        } else if (n.op == OpTypeStruct && n.len >= 2) {
            is_struct.insert(w[1]);
        } else if (n.op == OpTypePointer && n.len == 4) {
            ptr[w[1]] = {w[2], w[3]};
            ptr_by_key[{w[2], w[3]}] = w[1];
        }
        if (n.op >= 19 && n.op <= 39 && n.len >= 2) defined_at[w[1]] = n.at;
    }
    if (!is_vertex || !entry_id || first_func_at == in.size() || first_type_at == in.size()) return false;

    uint32_t vidx_var = 0;
    std::map<uint32_t, uint32_t> patched_out;
    size_t out_insert_at = first_func_at;
    auto unwrap_struct = [&](uint32_t ty) -> uint32_t {
        for (int depth = 0; depth < 8; depth++) {
            auto it = arr_elem.find(ty);
            if (it == arr_elem.end()) break;
            ty = it->second;
        }
        return is_struct.count(ty) ? ty : 0u;
    };
    for (const Inst& n : insts) {
        if (n.at >= first_func_at) break;
        const uint32_t* w = &in[n.at];
        if (n.op != OpVariable || n.len < 4) continue;
        if (w[3] == StorageInput) {
            if (builtin.count(w[2]) && builtin[w[2]] == BuiltInVertexIndex && !vidx_var) {
                auto p = ptr.find(w[1]);
                if (p == ptr.end() || (p->second.second != u32 && p->second.second != s32)) return false;
                vidx_var = w[2];
            } else {
                return false;
            }
        } else if (w[3] == StorageOutput) {
            auto p = ptr.find(w[1]);
            if (p == ptr.end() || p->second.first != StorageOutput) return false;
            out_vars.insert(w[2]);
            patched_out[w[2]] = p->second.second;
            out_insert_at = std::min(out_insert_at, n.at);
            if (uint32_t st = unwrap_struct(p->second.second)) out_structs.insert(st);
        }
    }
    if (!vidx_var) return false;

    for (const Inst& n : insts) {
        if (n.at >= first_func_at) break;
        const uint32_t* w = &in[n.at];
        if (n.op == OpVariable && n.len >= 4 && w[3] != StorageOutput) {
            auto p = ptr.find(w[1]);
            if (p != ptr.end()) {
                if (uint32_t st = unwrap_struct(p->second.second)) out_structs.erase(st);
            }
        }
    }

    bool in_main = false;
    uint32_t entry_lbl = 0;
    size_t body_insert_at = in.size();
    bool saw_entry_lbl = false, found_body_pos = false;
    for (const Inst& n : insts) {
        if (n.at < first_func_at) continue;
        const uint32_t* w = &in[n.at];
        if (n.op == OpFunction && n.len >= 5) {
            in_main = (w[2] == entry_id);
        } else if (n.op == OpFunctionEnd) {
            in_main = false;
        } else if (in_main && !found_body_pos) {
            if (!saw_entry_lbl && n.op == OpLabel && n.len >= 2) {
                entry_lbl = w[1];
                saw_entry_lbl = true;
            } else if (saw_entry_lbl && !(n.op == OpVariable && n.len >= 4 && w[3] == StorageFunction)) {
                body_insert_at = n.at;
                found_body_pos = true;
            }
        }
        if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4) {
            if (w[3] == vidx_var) return false;
            if (patched_out.count(w[3])) {
                auto p = ptr.find(w[1]);
                if (p == ptr.end()) return false;
                patched_out[w[2]] = p->second.second;
            }
        } else if (n.op == OpLoad && n.len >= 4) {
            if (w[3] != vidx_var && !patched_out.count(w[3])) {
                for (uint32_t k = 1; k < n.len; k++)
                    if (w[k] == vidx_var) return false;
            }
        } else if (n.op == OpStore && n.len >= 3) {
            if (w[1] == vidx_var || w[2] == vidx_var || patched_out.count(w[2])) return false;
        } else {
            for (uint32_t k = 1; k < n.len; k++) {
                if (w[k] == vidx_var) return false;
                if (patched_out.count(w[k]) &&
                    (other_pointer_use(w, n.op, n.len, w[k], false) || n.op == 169 || n.op == OpPhi))
                    return false;
            }
        }
    }
    if (!entry_lbl || !found_body_pos) return false;

    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> private_ptr;
    std::vector<uint32_t> out_ptr_types;
    for (const auto& [id, pointee] : patched_out) {
        auto& pid = private_ptr[pointee];
        if (!pid) {
            if (auto it = ptr_by_key.find({StoragePrivate, pointee});
                it != ptr_by_key.end() && defined_at.count(it->second) && defined_at[it->second] < out_insert_at) {
                pid = it->second;
            } else {
                if (defined_at.count(pointee) && defined_at[pointee] >= out_insert_at) return false;
                pid = bound++;
                out_ptr_types.insert(out_ptr_types.end(),
                                     {(4u << 16) | OpTypePointer, pid, StoragePrivate, pointee});
            }
        }
    }

    std::vector<uint32_t> cs_globals;
    if (!u32) {
        u32 = bound++;
        cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypeInt, u32, 32, 0});
    }
    if (!t_bool) {
        t_bool = bound++;
        cs_globals.insert(cs_globals.end(), {(2u << 16) | OpTypeBool, t_bool});
    }
    uint32_t v3u = vecs.count({u32, 3}) ? vecs[{u32, 3}] : 0;
    if (!v3u) {
        v3u = bound++;
        cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypeVector, v3u, u32, 3});
    }
    uint32_t ptr_in_v3u = ptr_by_key.count({StorageInput, v3u}) ? ptr_by_key[{StorageInput, v3u}] : 0;
    if (!ptr_in_v3u) {
        ptr_in_v3u = bound++;
        cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypePointer, ptr_in_v3u, StorageInput, v3u});
    }
    const uint32_t gid_var = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpVariable, ptr_in_v3u, gid_var, StorageInput});
    const uint32_t pc_struct = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypeStruct, pc_struct, u32, u32});
    const uint32_t ptr_pc_struct = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypePointer, ptr_pc_struct, StoragePushConstant, pc_struct});
    const uint32_t ptr_pc_u32 = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpTypePointer, ptr_pc_u32, StoragePushConstant, u32});
    const uint32_t pc_var = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpVariable, ptr_pc_struct, pc_var, StoragePushConstant});
    const uint32_t c0_u32 = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpConstant, u32, c0_u32, 0u});
    const uint32_t c1_u32 = bound++;
    cs_globals.insert(cs_globals.end(), {(4u << 16) | OpConstant, u32, c1_u32, 1u});

    const std::vector<uint32_t> new_decs = {
        (4u << 16) | OpDecorate, gid_var, DecorationBuiltIn, BuiltInGlobalInvocationId,
        (3u << 16) | OpDecorate, pc_struct, DecorationBlock,
        (5u << 16) | OpMemberDecorate, pc_struct, 0u, DecorationOffset, 0u,
        (5u << 16) | OpMemberDecorate, pc_struct, 1u, DecorationOffset, 4u,
    };

    const uint32_t ret_lbl = bound++;
    const uint32_t cont_lbl = bound++;
    const uint32_t gid_vec = bound++, gid_x = bound++, cnt_ptr = bound++, cnt_val = bound++, oob = bound++;
    const std::vector<uint32_t> bounds_check = {
        (4u << 16) | OpLoad, v3u, gid_vec, gid_var,
        (5u << 16) | OpCompositeExtract, u32, gid_x, gid_vec, 0u,
        (5u << 16) | OpAccessChain, ptr_pc_u32, cnt_ptr, pc_var, c1_u32,
        (4u << 16) | OpLoad, u32, cnt_val, cnt_ptr,
        (5u << 16) | OpUGreaterThanEqual, t_bool, oob, gid_x, cnt_val,
        (3u << 16) | OpSelectionMerge, cont_lbl, 0u,
        (4u << 16) | OpBranchConditional, oob, ret_lbl, cont_lbl,
        (2u << 16) | OpLabel, ret_lbl,
        (1u << 16) | OpReturn,
        (2u << 16) | OpLabel, cont_lbl,
    };

    auto drop_cap = [](uint32_t cap) {
        return cap == 2 || cap == 3 || cap == 26 || cap == 32 || cap == 33 || cap == 57 || cap == 4427;
    };

    const bool interface_private = in[1] >= 0x10400;
    out.assign(in.begin(), in.begin() + 5);
    bool emitted_decs = false, emitted_out_ptrs = false, emitted_cs_globals = false, emitted_bounds = false;
    in_main = false;
    for (const Inst& n : insts) {
        if (!emitted_decs && n.at == first_type_at) {
            emitted_decs = true;
            out.insert(out.end(), new_decs.begin(), new_decs.end());
        }
        if (!emitted_out_ptrs && !out_ptr_types.empty() && n.at == out_insert_at) {
            emitted_out_ptrs = true;
            out.insert(out.end(), out_ptr_types.begin(), out_ptr_types.end());
        }
        if (!emitted_cs_globals && n.at == first_func_at) {
            emitted_cs_globals = true;
            out.insert(out.end(), cs_globals.begin(), cs_globals.end());
        }
        if (!emitted_bounds && n.at == body_insert_at) {
            emitted_bounds = true;
            out.insert(out.end(), bounds_check.begin(), bounds_check.end());
        }

        std::vector<uint32_t> w(in.begin() + n.at, in.begin() + n.at + n.len);
        if (n.op == OpCapability && n.len == 2 && drop_cap(w[1])) {
            continue;
        } else if (n.op == OpEntryPointOp && n.len >= 4 && w[2] == entry_id) {
            size_t k = 3;
            while (k < w.size() && (w[k] >> 24) != 0) k++;
            std::vector<uint32_t> e(w.begin(), w.begin() + std::min(k + 1, w.size()));
            e[1] = ModelGLCompute;
            for (size_t j = k + 1; j < w.size(); j++) {
                uint32_t id = w[j];
                if (id == vidx_var) continue;
                if (!interface_private && out_vars.count(id)) continue;
                e.push_back(id);
            }
            e.push_back(gid_var);
            if (interface_private) e.push_back(pc_var);
            e[0] = uint32_t(e.size()) << 16 | OpEntryPointOp;
            out.insert(out.end(), e.begin(), e.end());
            out.insert(out.end(), {(6u << 16) | OpExecutionMode, entry_id, ExecutionModeLocalSize, 64u, 1u, 1u});
            continue;
        } else if (n.op == OpName && n.len >= 2 && w[1] == vidx_var) {
            continue;
        } else if (n.op == OpDecorate && n.len >= 3) {
            if (w[1] == vidx_var || out_vars.count(w[1]) ||
                (out_structs.count(w[1]) && w[2] == DecorationBlock))
                continue;
        } else if (n.op == OpMemberDecorate && n.len >= 3 && out_structs.count(w[1])) {
            continue;
        } else if (n.op == OpVariable && n.len >= 4 && n.at < first_func_at) {
            if (w[2] == vidx_var) continue;
            if (out_vars.count(w[2])) {
                w[1] = private_ptr[patched_out[w[2]]];
                w[3] = StoragePrivate;
            }
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 4 && patched_out.count(w[2])) {
            w[1] = private_ptr[patched_out[w[2]]];
        } else if (n.op == OpFunction && n.len >= 5) {
            in_main = (w[2] == entry_id);
        } else if (n.op == OpFunctionEnd) {
            in_main = false;
        } else if (in_main && n.op == OpPhi && n.len >= 5) {
            for (size_t k = 4; k < w.size(); k += 2)
                if (w[k] == entry_lbl) w[k] = cont_lbl;
        } else if (n.op == OpLoad && n.len >= 4 && w[3] == vidx_var) {
            const uint32_t rty = w[1], rid = w[2];
            const uint32_t gv = bound++, gx = bound++, fp = bound++, fv = bound++;
            out.insert(out.end(), {
                (4u << 16) | OpLoad, v3u, gv, gid_var,
                (5u << 16) | OpCompositeExtract, u32, gx, gv, 0u,
                (5u << 16) | OpAccessChain, ptr_pc_u32, fp, pc_var, c0_u32,
                (4u << 16) | OpLoad, u32, fv, fp,
            });
            if (rty == u32) {
                out.insert(out.end(), {(5u << 16) | OpIAdd, u32, rid, gx, fv});
            } else {
                const uint32_t sum = bound++;
                out.insert(out.end(), {
                    (5u << 16) | OpIAdd, u32, sum, gx, fv,
                    (4u << 16) | OpBitcast, rty, rid, sum,
                });
            }
            continue;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    return true;
}

// ---- vertex outputs start at zero ----------------------------------------------------------------------------------
// A vertex shader may write an output only on some paths, or only some of its components: the rest is undefined in
// SPIR-V. On Maxwell it reads back as whatever the register held (zero in practice); Mesa ANV leaves the garbage of
// the previous vertex's registers there, NaN included, and the fragment shader that normalizes the tangent frame turns
// it into NaN lighting (the black characters and terrain on the Intel UHD, docs/nvn/studies/intel-60fps-1710.md).
// zero_vertex_outputs() gives every Location output variable of a vertex module a zero initializer. Defined results
// are unchanged: only a component that was never stored reads 0 instead of an undefined value.
bool zero_vertex_outputs(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    enum : uint32_t { OpEntryPointOp = 15, OpConstantNull = 46, StorageOutput = 3, ModelVertex = 0 };
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    std::map<uint32_t, uint32_t> location, pointee;  // variable -> Location; pointer type -> pointee type
    bool vertex = false;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPointOp && n.len >= 3) vertex |= w[1] == ModelVertex;
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpTypePointer && n.len == 4 && w[2] == StorageOutput) pointee[w[1]] = w[3];
    }
    if (!vertex) return false;
    uint32_t bound = in[3];
    bool any = false;
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpVariable && n.len == 4 && w[3] == StorageOutput && location.count(w[2]) && pointee.count(w[1])) {
            uint32_t zero = bound++;
            out.insert(out.end(), {(3u << 16) | OpConstantNull, pointee[w[1]], zero});
            out.insert(out.end(), {(5u << 16) | OpVariable, w[1], w[2], StorageOutput, zero});
            any = true;
            continue;
        }
        out.insert(out.end(), w, w + n.len);
    }
    out[3] = bound;
    return any;
}

// ---- position invariance ----------------------------------------------------------------------------------------
// The colour pass after a depth pre-pass tests EQUAL against depth another vertex shader wrote (DEBUG-2 #60). Two
// shaders computing the same position can round differently when the driver contracts or reassociates them
// differently; Vulkan guarantees equal results only for outputs decorated Invariant. NVIDIA's compiler happens to
// agree, Mesa ANV (Intel) does not: the characters and the terrain stayed the pre-pass's black (0,0,0,1) on an Intel
// UHD. Decorating every vertex shader's Position Invariant makes the two passes agree (experimental, NX_INVARIANT=1 turns it on).
bool make_position_invariant(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    constexpr uint32_t OpMemberDecorate = 72, DecorationBuiltIn = 11, DecorationInvariant = 18, BuiltInPosition = 0;
    if (in.size() < 5) return false;
    out.assign(in.begin(), in.begin() + 5);
    bool changed = false;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        out.insert(out.end(), in.begin() + i, in.begin() + i + len);
        const uint32_t* w = &in[i];
        if (op == OpDecorate && len == 4 && w[2] == DecorationBuiltIn && w[3] == BuiltInPosition) {
            out.insert(out.end(), {(3u << 16) | OpDecorate, w[1], DecorationInvariant});
            changed = true;
        } else if (op == OpMemberDecorate && len == 5 && w[3] == DecorationBuiltIn && w[4] == BuiltInPosition) {
            out.insert(out.end(), {(4u << 16) | OpMemberDecorate, w[1], w[2], DecorationInvariant});
            changed = true;
        }
        i += len;
    }
    return changed;
}

// ---- float controls ---------------------------------------------------------------------------------------------
// Maxwell shaders keep infinities and NaNs (a min against 1/0, a compare of a NaN), and the translated code relies on it.
// Vulkan lets a compiler assume finite values unless the shader asks for SignedZeroInfNanPreserve (SPV_KHR_float_controls).
// NVIDIA's compiler preserves them anyway; Mesa ANV may fold them away (NX_FLOAT_CONTROLS=1 turns this on, 0 off).
bool preserve_inf_nan(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    constexpr uint32_t OpCapabilityOp = 17, OpExtensionOp = 10, OpEntryPointOp = 15, OpExecutionModeOp = 16;
    constexpr uint32_t CapSignedZeroInfNanPreserve = 4466, ModeSignedZeroInfNanPreserve = 4461;
    if (in.size() < 5) return false;
    size_t after_cap = 0, after_ext = 0, after_mode = 0;
    uint32_t entry = 0;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        if (op == OpCapabilityOp) after_cap = i + len;
        else if (op == OpExtensionOp) after_ext = i + len;
        else if (op == OpEntryPointOp) { if (!entry) entry = in[i + 2]; after_mode = std::max(after_mode, i + len); }
        else if (op == OpExecutionModeOp) after_mode = std::max(after_mode, i + len);
        i += len;
    }
    if (!entry || !after_cap || !after_mode) return false;
    if (!after_ext) after_ext = after_cap;  // extensions follow the capabilities
    // "SPV_KHR_float_controls" as a literal string: 22 characters and a nul, 6 words.
    const char name[] = "SPV_KHR_float_controls";
    std::vector<uint32_t> ext((sizeof name + 3) / 4, 0);
    std::memcpy(ext.data(), name, sizeof name);
    ext.insert(ext.begin(), (uint32_t(ext.size() + 1) << 16) | OpExtensionOp);
    const std::vector<uint32_t> cap = {(2u << 16) | OpCapabilityOp, CapSignedZeroInfNanPreserve};
    const std::vector<uint32_t> mode = {(4u << 16) | OpExecutionModeOp, entry, ModeSignedZeroInfNanPreserve, 32};
    // The three insertion points in file order: capabilities, extensions, execution modes.
    size_t p[3] = {after_cap, std::max(after_ext, after_cap), after_mode};
    out.assign(in.begin(), in.begin() + long(p[0]));
    out.insert(out.end(), cap.begin(), cap.end());
    out.insert(out.end(), in.begin() + long(p[0]), in.begin() + long(p[1]));
    out.insert(out.end(), ext.begin(), ext.end());
    out.insert(out.end(), in.begin() + long(p[1]), in.begin() + long(p[2]));
    out.insert(out.end(), mode.begin(), mode.end());
    out.insert(out.end(), in.begin() + long(p[2]), in.end());
    return true;
}

// The translator declares fragment shader interlock (its host caps say the host has it: StaticGpuAccessor.cs) in
// every graphics stage of P5R, but no block uses it (no OpBegin/EndInvocationInterlockEXT, no interlock execution
// mode). Mobile GPUs lack VK_EXT_fragment_shader_interlock and the device never enables it: the OpCapability lines
// (pixel, sample, shading-rate interlock) and their OpExtension go.
bool strip_interlock(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    constexpr uint32_t OpExtension = 10, OpCapabilityOp = 17, OpFunction = 54;
    if (in.size() < 5) return false;
    out.assign(in.begin(), in.begin() + 5);
    bool changed = false;
    size_t i = 5;
    for (; i < in.size(); ) {
        uint32_t op = in[i] & 0xFFFF, len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        if (op == OpFunction) break;  // past the declarations: the rest is copied as it is
        bool drop = false;
        if (op == OpCapabilityOp && len == 2) drop = in[i + 1] == 5363 || in[i + 1] == 5372 || in[i + 1] == 5378;
        if (op == OpExtension && len >= 2)
            drop = std::strcmp(reinterpret_cast<const char*>(&in[i + 1]), "SPV_EXT_fragment_shader_interlock") == 0;
        if (drop)
            changed = true;
        else
            out.insert(out.end(), in.begin() + long(i), in.begin() + long(i + len));
        i += len;
    }
    out.insert(out.end(), in.begin() + long(i), in.end());
    return changed;
}

// NX_OPAQUE_FS=<fs hash>:<threshold>[,...] (P5R: its HUD pass 21835d19dd86fcec at 0.9, games/p5r/game.cpp). In those
// fragment shaders every `x >= 1.0` (OpFOrdGreaterThanEqual against the float constant 1) compares with the threshold
// instead, through a constant of its own (the 1.0 is shared, by 1/a for one). P5R's HUD pass darkens every HUD pixel
// whose alpha is not exactly 1 to a quarter; its BC3 art has alphas of 246..254 inside the shapes (the blocks' own
// endpoints), which came out as dark specks over the battle portraits and the HP/SP digits (PROGRESO 70).
bool opaque_threshold(const std::vector<uint32_t>& in, float threshold, std::vector<uint32_t>& out) {
    constexpr uint32_t OpTypeFloatOp = 22, OpConstantOp = 43, OpFOrdGreaterThanEqual = 190;
    if (in.size() < 5) return false;
    uint32_t float_type = 0, one = 0;
    size_t one_end = 0;
    std::vector<size_t> compares;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        if (op == OpTypeFloatOp && len == 3 && in[i + 2] == 32) float_type = in[i + 1];
        if (op == OpConstantOp && len == 4 && float_type && in[i + 1] == float_type && in[i + 3] == 0x3f800000u && !one)
            one = in[i + 2], one_end = i + len;
        if (op == OpFOrdGreaterThanEqual && len == 5 && one && in[i + 4] == one) compares.push_back(i);
        i += len;
    }
    if (!one || compares.empty()) return false;
    const uint32_t id = in[3];  // the module's bound: the new constant's id
    uint32_t bits;
    std::memcpy(&bits, &threshold, 4);
    out.assign(in.begin(), in.begin() + long(one_end));
    out.insert(out.end(), {(4u << 16) | OpConstantOp, float_type, id, bits});
    out.insert(out.end(), in.begin() + long(one_end), in.end());
    out[3] = id + 1;
    for (size_t at : compares) out[at + 4 + 4] = id;  // shifted by the 4 words inserted before them
    return true;
}

float opaque_threshold_for(const std::string& hash) {
    static const std::vector<std::pair<std::string, float>> list = [] {
        std::vector<std::pair<std::string, float>> v;
        const char* e = std::getenv("NX_OPAQUE_FS");
        for (const char* p = e; p && *p;) {
            const char* colon = std::strchr(p, ':');
            const char* comma = std::strchr(p, ',');
            if (!colon || (comma && comma < colon)) break;
            v.push_back({std::string(p, colon), std::strtof(colon + 1, nullptr)});
            p = comma ? comma + 1 : nullptr;
        }
        return v;
    }();
    for (const auto& [h, t] : list)
        if (hash.compare(0, h.size(), h) == 0) return t;
    return 0;
}

uint32_t unwritten_inputs(const ShaderInfo* vs, const ShaderInfo* fs) {
    uint32_t mask = 0;
    if (!vs || !fs) return 0;
    for (const ShaderIo& in : fs->refl.inputs)
        for (uint32_t l = in.location; l < in.location + in.array && l < 32; l++) mask |= 1u << l;
    for (const ShaderIo& out : vs->refl.outputs)
        for (uint32_t l = out.location; l < out.location + out.array && l < 32; l++) mask &= ~(1u << l);
    return mask;
}

// Optimization pass for ARM Mali GPUs (e.g. Mali-G57 MC2 Bifrost/Valhall).
// Strips OpNop (0), OpLine (8), OpNoLine (317) to eliminate dead debug code,
// and enforces DontUnroll (0x2) on OpLoopMerge (37) to prevent Mali register file spilling.
bool optimize_spirv_mali(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    if (in.size() < 5) return false;

    out.clear();
    out.reserve(in.size());
    out.assign(in.begin(), in.begin() + 5);

    bool modified = false;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;

        // Strip debug/nop instructions
        if (op == 0 /* OpNop */ || op == 8 /* OpLine */ || op == 317 /* OpNoLine */) {
            modified = true;
            i += len;
            continue;
        }

        // OpLoopMerge: word 0 = (len << 16) | 246, word 1 = merge id, word 2 = continue id, word 3 = loop control mask
        if (op == 246 /* OpLoopMerge */ && len >= 4) {
            uint32_t loop_control = in[i + 3];
            // Clear Unroll (0x1), set DontUnroll (0x2)
            uint32_t new_control = (loop_control & ~1u) | 2u;
            if (new_control != loop_control) {
                modified = true;
            }
            out.push_back(in[i]);
            out.push_back(in[i + 1]);
            out.push_back(in[i + 2]);
            out.push_back(new_control);
            for (size_t k = 4; k < len; ++k) {
                out.push_back(in[i + k]);
            }
            i += len;
            continue;
        }

        out.insert(out.end(), in.begin() + i, in.begin() + i + len);
        i += len;
    }

    return modified;
}

// Injects OpExecutionMode %main EarlyFragmentTests (ExecutionMode 9) for opaque fragment shaders
// on ARM Mali GPUs (e.g. Mali-G57 MC2). This enables Forward Pixel Kill (FPK) hardware to discard
// occluded fragments prior to shader execution, eliminating fragment shading for hidden surfaces.
bool inject_early_fragment_tests_mali(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    constexpr uint32_t OpEntryPointOp = 15, OpExecutionModeOp = 16, OpExecutionModeIdOp = 331;
    constexpr uint32_t ExecutionModelFragment = 4;
    constexpr uint32_t ModeEarlyFragmentTests = 9;
    constexpr uint32_t ModeDepthReplacing = 12;

    if (in.size() < 5) return false;

    uint32_t entry_id = 0;
    size_t after_mode = 0;
    bool has_discard = false;
    bool has_early_tests = false;
    bool is_fragment = false;

    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        const uint32_t* w = &in[i];

        if (op == OpEntryPointOp && len >= 3) {
            if (w[1] == ExecutionModelFragment) {
                is_fragment = true;
                entry_id = w[2];
            }
            after_mode = std::max(after_mode, i + len);
        } else if ((op == OpExecutionModeOp || op == OpExecutionModeIdOp) && len >= 3) {
            after_mode = std::max(after_mode, i + len);
            if (w[2] == ModeEarlyFragmentTests) has_early_tests = true;
            if (w[2] == ModeDepthReplacing) has_discard = true;
        } else if (op == 252 /* OpKill */ || op == 5380 /* OpDemoteToHelperInvocationEXT */ ||
                   op == 4416 /* OpTerminateInvocation */) {
            has_discard = true;
        }
        i += len;
    }

    if (!is_fragment || !entry_id || !after_mode || has_discard || has_early_tests) return false;

    const std::vector<uint32_t> mode_inst = {(3u << 16) | OpExecutionModeOp, entry_id, ModeEarlyFragmentTests};

    out.assign(in.begin(), in.begin() + long(after_mode));
    out.insert(out.end(), mode_inst.begin(), mode_inst.end());
    out.insert(out.end(), in.begin() + long(after_mode), in.end());
    return true;
}

// Inject RelaxedPrecision (FP16 / mediump) for ARM Mali GPUs (e.g. Mali-G57 MC2 Bifrost/Valhall).
// Mali execution engines have 2x peak throughput for FP16 ALU instructions and halved register pressure.
// Uses flow-sensitive backward taint tracking from image coordinates/LOD/Dref, float-to-int conversions,
// float->int OpBitcast consumed by integer/bitwise/pack ops (not plain Maxwell uint32 register-file moves),
// non-Function stores, and FragDepth/BuiltIn stores (passing through Function-scope register temporaries)
// so all UV/addressing/bit-pattern/depth math remains exact FP32 while pure color and lighting chains
// (including Function OpLoad, OpComposite*, OpVectorShuffle, OpCopyObject, OpSelect, OpPhi, and
// GLSL.std.450 Fma/FClamp/FMin/FMax/FMix/FAbs/UnpackHalf2x16) stay end-to-end in native FP16 registers.
// Transcendentals (Exp2/Log2/Sqrt/InverseSqrt) and OpFDiv stay FP32 to avoid FP16 Inf/NaN overflow.
bool inject_fp16_relaxed_precision_mali(const std::vector<uint32_t>& in, std::vector<uint32_t>& out,
                                        bool is_vertex = false, bool allow_gamma_fp16 = false,
                                        bool protect_gbuf_normal = false) {
    if (in.size() < 5) return false;

    uint32_t f32_type = 0;
    uint32_t glsl_id = 0;
    std::unordered_set<uint32_t> fp32_types;
    std::unordered_set<uint32_t> already_relaxed;
    std::unordered_set<uint32_t> builtins;
    std::unordered_set<uint32_t> builtin_types;
    std::unordered_set<uint32_t> frag_depth_vars;
    std::unordered_set<uint32_t> func_vars;
    std::unordered_set<uint32_t> non_func_vars;
    std::unordered_set<uint32_t> output_vars;
    std::unordered_set<uint32_t> vs_protected_outputs;
    std::unordered_map<uint32_t, uint32_t> ptr_elem_type;
    std::unordered_map<uint32_t, uint32_t> var_location;
    std::unordered_map<uint32_t, uint32_t> ptr_base;
    std::unordered_map<uint32_t, uint32_t> type_of;
    std::unordered_map<uint32_t, std::vector<uint32_t>> all_stores;
    std::unordered_set<uint32_t> int_op_args;
    std::unordered_set<uint32_t> fp16_unsafe_consts;

    size_t insert_pos = 0;

    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        const uint32_t* w = &in[i];

        if (!insert_pos && ((op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59)) {
            insert_pos = i;
        }
        if (op == 11 /* OpExtInstImport */ && len >= 3 &&
            std::strcmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450") == 0) {
            glsl_id = w[1];
        } else if (op == 22 /* OpTypeFloat */ && len == 3 && w[2] == 32) {
            f32_type = w[1];
            fp32_types.insert(w[1]);
        } else if (op == 43 /* OpConstant */ && len == 4 && f32_type && w[1] == f32_type) {
            float fv = 0.0f;
            std::memcpy(&fv, &w[3], sizeof(fv));
            const float af = fv < 0.0f ? -fv : fv;
            // Constants outside safe normal FP16 range (max finite FP16 = 65504, min normal = 6.1e-5) overflow to
            // +/-Inf or flush to 0 (e.g. UE4 Tonemap's fract(sin(...)*493013.0) -> Inf - Inf = NaN -> black screen).
            if (af > 16384.0f || (af > 0.0f && af < 1e-4f)) {
                fp16_unsafe_consts.insert(w[2]);
            }
        } else if (op == 23 /* OpTypeVector */ && len == 4) {
            if (f32_type && w[2] == f32_type) {
                fp32_types.insert(w[1]);
            }
        } else if (op == 32 /* OpTypePointer */ && len == 4) {
            ptr_elem_type[w[1]] = w[3];
        } else if (op == 72 /* OpMemberDecorate */ && len >= 4 && w[3] == 11 /* BuiltIn */) {
            builtin_types.insert(w[1]);
        } else if (op == 71 /* OpDecorate */ && len >= 3) {
            if (w[2] == 0 /* DecorationRelaxedPrecision */) {
                already_relaxed.insert(w[1]);
            } else if (w[2] == 11 /* DecorationBuiltIn */) {
                builtins.insert(w[1]);
                if (len >= 4 && w[3] == 22 /* FragDepth */) {
                    frag_depth_vars.insert(w[1]);
                }
            } else if (w[2] == 30 /* DecorationLocation */ && len >= 4) {
                var_location[w[1]] = w[3];
            }
        } else if (op == 59 /* OpVariable */ && len >= 4) {
            ptr_base[w[2]] = w[2];
            if (w[3] == 7 /* StorageClass Function */) {
                func_vars.insert(w[2]);
            } else if (w[3] == 6 /* Private */ || w[3] == 12 /* StorageBuffer */ || w[3] == 2 /* Uniform */) {
                non_func_vars.insert(w[2]);
            } else if (w[3] == 3 /* StorageClass Output */) {
                output_vars.insert(w[2]);
                auto pit = ptr_elem_type.find(w[1]);
                if (pit != ptr_elem_type.end() && builtin_types.count(pit->second)) {
                    builtins.insert(w[2]);
                }
            }
        } else if ((op == 65 /* OpAccessChain */ || op == 66 /* OpInBoundsAccessChain */) && len >= 4) {
            auto it = ptr_base.find(w[3]);
            if (it != ptr_base.end()) ptr_base[w[2]] = it->second;
        } else if (op == 62 /* OpStore */ && len >= 3) {
            auto it = ptr_base.find(w[1]);
            uint32_t base = (it != ptr_base.end()) ? it->second : w[1];
            all_stores[base].push_back(w[2]);
        }
        if (len >= 3 && op != 62 && op != 71 && op != 72 && op != 248 && op != 54 && (op < 246 || op > 256)) {
            type_of[w[2]] = w[1];
        }
        if ((op == 128 || op == 130 || op == 132 || op == 134 || op == 135 ||
             (op >= 137 && op <= 140) || (op >= 170 && op <= 179) || (op >= 194 && op <= 205)) &&
            len >= 4) {
            for (uint32_t k = 3; k < len; k++) int_op_args.insert(w[k]);
        } else if (op == 12 /* OpExtInst */ && len >= 5 && glsl_id && w[3] == glsl_id &&
                   w[4] >= 58 && w[4] <= 61 /* Pack* */) {
            for (uint32_t k = 5; k < len; k++) int_op_args.insert(w[k]);
        }
        i += len;
    }

    if (!f32_type || !insert_pos) return false;
    if (is_vertex) {
        // Keep vertex output Location 0 (UVs) in exact FP32 to prevent texture coordinate swimming.
        for (uint32_t vid : output_vars) {
            auto lit = var_location.find(vid);
            if (lit != var_location.end() && lit->second == 0) {
                vs_protected_outputs.insert(vid);
            }
        }
    } else if (protect_gbuf_normal) {
        // Keep UE4 Deferred BasePass GBufferA normal output (Location 1) in exact FP32 to prevent
        // FP16 normal quantization / water rainbow banding while keeping terrain/albedo math in FP16.
        for (uint32_t vid : output_vars) {
            auto lit = var_location.find(vid);
            if (lit != var_location.end() && lit->second == 1) {
                vs_protected_outputs.insert(vid);
            }
        }
    }

    std::unordered_map<uint32_t, uint32_t> last_bb_store;
    std::unordered_map<uint32_t, std::vector<uint32_t>> deps;
    std::vector<uint32_t> taint_stack;
    std::unordered_set<uint32_t> tainted;
    std::vector<uint32_t> candidates;
    candidates.reserve(1024);

    auto mark_taint = [&](uint32_t id) {
        if (id && tainted.insert(id).second) taint_stack.push_back(id);
    };

    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        const uint32_t* w = &in[i];

        if (op == 248 /* OpLabel */) {
            last_bb_store.clear();
        } else if (op == 62 /* OpStore */ && len >= 3) {
            auto it = ptr_base.find(w[1]);
            uint32_t base = (it != ptr_base.end()) ? it->second : w[1];
            if (func_vars.count(base) && w[1] == base) {
                last_bb_store[base] = w[2];
            } else {
                last_bb_store.erase(base);
            }
            if (frag_depth_vars.count(base) || builtins.count(base) || non_func_vars.count(base) ||
                vs_protected_outputs.count(base)) {
                mark_taint(w[2]);
            }
        } else if (op == 61 /* OpLoad */ && len >= 4) {
            auto it = ptr_base.find(w[3]);
            uint32_t base = (it != ptr_base.end()) ? it->second : w[3];
            auto lbit = last_bb_store.find(base);
            if (lbit != last_bb_store.end() && w[3] == base) {
                deps[w[2]] = {lbit->second};
            } else if (auto sit = all_stores.find(base); sit != all_stores.end()) {
                deps[w[2]] = sit->second;
            }
            if (func_vars.count(base) && fp32_types.count(w[1])) {
                candidates.push_back(w[2]);
            }
        } else if (op >= 87 && op <= 97 && len >= 5) {
            // Image sample/fetch/gather ops: protect coordinates, Dref, LOD, bias, grad, and offset in full FP32.
            mark_taint(w[4]);
            const bool has_dref_or_comp = (op == 89 || op == 90 || op == 93 || op == 94 || op == 96 || op == 97);
            if (has_dref_or_comp && len >= 6 && op != 96) {
                mark_taint(w[5]);
            }
            const uint32_t extra_start = has_dref_or_comp ? 7u : 6u;
            for (uint32_t k = extra_start; k < len; k++) {
                mark_taint(w[k]);
            }
            if ((op == 87 || op == 88) && fp32_types.count(w[1])) {
                candidates.push_back(w[2]);
            }
        } else if ((op == 109 /* OpConvertFToU */ || op == 110 /* OpConvertFToS */) && len >= 4) {
            mark_taint(w[3]);
            deps[w[2]] = {w[3]};
        } else if (op == 124 /* OpBitcast */ && len >= 4) {
            // Taint float -> int/uint bitcast only when consumed by integer/bitwise/pack ops,
            // not plain Maxwell uint32 register-file OpStore/OpLoad round-trips.
            auto tit = type_of.find(w[3]);
            if (tit != type_of.end() && fp32_types.count(tit->second) &&
                !fp32_types.count(w[1]) && int_op_args.count(w[2])) {
                mark_taint(w[3]);
            }
            deps[w[2]] = {w[3]};
        } else if ((op == 111 /* OpConvertSToF */ || op == 112 /* OpConvertUToF */) && len >= 4) {
            deps[w[2]] = {w[3]};
        } else if (op >= 180 && op <= 191 && len >= 5) {
            // Propagate backward taint through float comparisons when they feed coords/depth/ftoi.
            deps[w[2]] = {w[3], w[4]};
        } else if (op == 12 /* OpExtInst */ && len >= 5 && glsl_id && w[3] == glsl_id) {
            const uint32_t ext = w[4];
            auto& d = deps[w[2]];
            bool uses_unsafe_const = false;
            for (uint32_t k = 5; k < len; k++) {
                d.push_back(w[k]);
                if (fp16_unsafe_consts.count(w[k])) uses_unsafe_const = true;
            }
            if (uses_unsafe_const || ext == 8 /* Floor */ || ext == 10 /* Fract */) {
                mark_taint(w[2]);
            }
            // GLSL.std.450: FAbs (4), Sqrt (31), FMin (37), FMax (40), FClamp (43),
            // FMix (46), Step (48), SmoothStep (49), Fma (50), UnpackHalf2x16 (62).
            // For 2D Slate UI (allow_gamma_fp16), also relax Exp2 (29) / Log2 (30) used for sRGB<->Linear gamma.
            // Floor/Fract (hash dithering/coord quantization), InverseSqrt, and OpFDiv stay FP32.
            else if (fp32_types.count(w[1]) &&
                (ext == 4 || ext == 31 || ext == 37 || ext == 40 || ext == 43 ||
                 ext == 46 || ext == 48 || ext == 49 || ext == 50 || ext == 62 ||
                 (allow_gamma_fp16 && (ext == 29 || ext == 30)))) {
                candidates.push_back(w[2]);
            }
        } else if ((op == 127 || op == 129 || op == 131 || op == 133 || op == 136 ||
                    op == 142 || op == 143 || op == 144 || op == 145 || op == 148) &&
                   len >= 4) {
            auto& d = deps[w[2]];
            bool uses_unsafe_const = false;
            for (uint32_t k = 3; k < len; k++) {
                d.push_back(w[k]);
                if (fp16_unsafe_consts.count(w[k])) uses_unsafe_const = true;
            }
            if (uses_unsafe_const) {
                mark_taint(w[2]);
            }
            // OpFNegate (127), OpFAdd (129), OpFSub (131), OpFMul (133), OpVectorTimesScalar (142), OpDot (148)
            else if (fp32_types.count(w[1]) &&
                (op == 127 || op == 129 || op == 131 || op == 133 || op == 142 || op == 148)) {
                candidates.push_back(w[2]);
            }
        } else if (op == 79 /* OpVectorShuffle */ && len >= 5) {
            deps[w[2]] = {w[3], w[4]};
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if (op == 80 /* OpCompositeConstruct */ && len >= 4) {
            auto& d = deps[w[2]];
            for (uint32_t k = 3; k < len; k++) d.push_back(w[k]);
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if ((op == 81 /* OpCompositeExtract */ || op == 83 /* OpCopyObject */) && len >= 4) {
            deps[w[2]] = {w[3]};
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if (op == 82 /* OpCompositeInsert */ && len >= 5) {
            deps[w[2]] = {w[3], w[4]};
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if (op == 169 /* OpSelect */ && len >= 6) {
            deps[w[2]] = {w[3], w[4], w[5]};
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if (op == 245 /* OpPhi */ && len >= 5) {
            auto& d = deps[w[2]];
            for (uint32_t k = 3; k + 1 < len; k += 2) d.push_back(w[k]);
            if (fp32_types.count(w[1])) candidates.push_back(w[2]);
        } else if ((op == 128 || op == 130 || op == 132 || op == 134 || op == 135 ||
                    (op >= 137 && op <= 140) || (op >= 170 && op <= 179) || (op >= 194 && op <= 205)) &&
                   len >= 4) {
            // Int/bitwise ops: pass-through so int->bitcast->float coord chains stay protected.
            auto& d = deps[w[2]];
            for (uint32_t k = 3; k < len; k++) d.push_back(w[k]);
        }
        i += len;
    }

    if (candidates.empty()) return false;

    while (!taint_stack.empty()) {
        uint32_t cur = taint_stack.back();
        taint_stack.pop_back();
        auto dit = deps.find(cur);
        if (dit == deps.end()) continue;
        for (uint32_t d : dit->second) {
            mark_taint(d);
        }
    }

    std::vector<uint32_t> final_targets;
    final_targets.reserve(candidates.size());
    for (uint32_t id : candidates) {
        if (!tainted.count(id) && !already_relaxed.count(id) && !builtins.count(id)) {
            already_relaxed.insert(id);
            final_targets.push_back(id);
        }
    }

    if (final_targets.empty()) return false;

    out.clear();
    out.reserve(in.size() + final_targets.size() * 3);
    out.assign(in.begin(), in.begin() + insert_pos);

    for (uint32_t id : final_targets) {
        out.push_back((3u << 16) | 71u);  // OpDecorate
        out.push_back(id);
        out.push_back(0u);               // DecorationRelaxedPrecision
    }

    out.insert(out.end(), in.begin() + insert_pos, in.end());
    return true;
}

// Sanitize fragment shader outputs targeting native VK_FORMAT_B10G11R11_UFLOAT_PACK32 on Mali/Xclipse GPUs.
// On Maxwell, storing NaN or negative values into R11G11B10F flushes to 0; on Mali/Xclipse, NaN/Inf can
// persist and spread as green/purple/grey flickering through bloom and post-processing. Wrapping every
// OpStore to a B10G11R11_UFLOAT output location with GLSL.std.450 NClamp(x, 0.0, 64512.0) guarantees finite
// non-negative outputs (NClamp returns the non-NaN operand on NaN; 64512 is the max finite 10-bit B float),
// letting Mali use 4 B/px native HDR instead of 8 B/px RGBA16F safely.
bool clamp_ufloat_fragment_outputs(const std::vector<uint32_t>& in, uint32_t ufloat_mask, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpExtInstImport = 11, OpExtInst = 12, OpEntryPointOp = 15, OpConstant = 43, OpConstantComposite = 44,
        OpStore = 62, StorageOutput = 3, ModelFragment = 4, GlslNClamp = 81,
    };
    if (in.size() < 5 || !ufloat_mask) return false;

    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }

    uint32_t glsl_id = 0, f32 = 0, v4f = 0, ptr_f32 = 0, ptr_v4f = 0;
    bool is_fragment = false;
    size_t first_function = in.size();
    std::unordered_map<uint32_t, uint32_t> location;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpExtInstImport && n.len >= 3 &&
            std::strcmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450") == 0) {
            glsl_id = w[1];
        } else if (n.op == OpEntryPointOp && n.len >= 3) {
            is_fragment |= (w[1] == ModelFragment);
        } else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) {
            location[w[1]] = w[3];
        } else if (n.op == OpTypeFloat && n.len == 3 && w[2] == 32) {
            f32 = w[1];
        } else if (n.op == OpTypeVector && n.len == 4 && f32 && w[2] == f32 && w[3] == 4) {
            v4f = w[1];
        } else if (n.op == OpTypePointer && n.len == 4 && w[2] == StorageOutput) {
            if (f32 && w[3] == f32) ptr_f32 = w[1];
            else if (v4f && w[3] == v4f) ptr_v4f = w[1];
        } else if (n.op == OpFunction) {
            first_function = std::min(first_function, n.at);
        }
    }
    if (!is_fragment || !glsl_id || !f32 || first_function == in.size()) return false;

    std::unordered_map<uint32_t, bool> out_ptrs;  // ptr id -> true if vec4, false if scalar f32
    bool need_vec4 = false;
    bool any_store = false;
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpVariable && n.len >= 4 && w[3] == StorageOutput) {
            const bool is_vec = (ptr_v4f && w[1] == ptr_v4f);
            if (!is_vec && !(ptr_f32 && w[1] == ptr_f32)) continue;
            auto lit = location.find(w[2]);
            if (lit == location.end() || lit->second >= 8 || !((ufloat_mask >> lit->second) & 1u)) continue;
            out_ptrs[w[2]] = is_vec;
        } else if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 5 && out_ptrs.count(w[3])) {
            if (out_ptrs[w[3]]) out_ptrs[w[2]] = false;
        } else if (n.op == OpStore && n.len >= 3) {
            auto pit = out_ptrs.find(w[1]);
            if (pit != out_ptrs.end()) {
                any_store = true;
                need_vec4 |= pit->second;
            }
        }
    }
    if (!any_store) return false;

    uint32_t bound = in[3];
    const uint32_t c_zero_f = bound++;
    const uint32_t c_max_f = bound++;
    uint32_t c_zero_v4 = 0, c_max_v4 = 0;
    std::vector<uint32_t> consts;
    consts.insert(consts.end(), {
        (4u << 16) | OpConstant, f32, c_zero_f, 0x00000000u,  // 0.0f
        (4u << 16) | OpConstant, f32, c_max_f, 0x477C0000u,   // 64512.0f (max finite 10-bit B in B10G11R11_UFLOAT)
    });
    if (need_vec4 && v4f) {
        c_zero_v4 = bound++;
        c_max_v4 = bound++;
        consts.insert(consts.end(), {
            (7u << 16) | OpConstantComposite, v4f, c_zero_v4, c_zero_f, c_zero_f, c_zero_f, c_zero_f,
            (7u << 16) | OpConstantComposite, v4f, c_max_v4, c_max_f, c_max_f, c_max_f, c_max_f,
        });
    }

    out.clear();
    out.reserve(in.size() + consts.size() + 32);
    out.assign(in.begin(), in.begin() + 5);
    for (const Inst& n : insts) {
        if (n.at == first_function) out.insert(out.end(), consts.begin(), consts.end());
        if (n.op == OpStore && n.len >= 3) {
            auto pit = out_ptrs.find(in[n.at + 1]);
            if (pit != out_ptrs.end()) {
                const bool is_vec = pit->second;
                const uint32_t ty = is_vec ? v4f : f32;
                const uint32_t lo = is_vec ? c_zero_v4 : c_zero_f;
                const uint32_t hi = is_vec ? c_max_v4 : c_max_f;
                const uint32_t clamped = bound++;
                out.insert(out.end(), {(8u << 16) | OpExtInst, ty, clamped, glsl_id, GlslNClamp, in[n.at + 2], lo, hi});
                std::vector<uint32_t> w(in.begin() + long(n.at), in.begin() + long(n.at + n.len));
                w[2] = clamped;
                out.insert(out.end(), w.begin(), w.end());
                continue;
            }
        }
        out.insert(out.end(), in.begin() + long(n.at), in.begin() + long(n.at + n.len));
    }
    out[3] = bound;
    return true;
}

// Detect fragment shaders with a single alpha-test OpKill guarded by:
//   OpFOrdLessThan[Equal](tex_alpha, fp_c3[0][vec][comp]) -> OpSelectionMerge %m; OpBranchConditional %c %k %m; OpLabel %k; OpKill; OpLabel %m
// Returns the fp_c3 byte offset, the sampled FS texture binding (0..63) feeding tex_alpha, and whether the compare is <= (188) vs < (184).
// At draw time, when either (alpha_ref < 0 / <= 0 on UNORM) OR (the sampled texture has proven all-opaque alpha==1.0 and alpha_ref < 1.0),
// OpKill is impossible, so stripping it lets Mali enable hardware EarlyFragmentTests (Early-Z + FPK culling).
FsAlphaTestInfo fs_alpha_test_info(const ShaderInfo* s) {
    FsAlphaTestInfo result{};
    if (!s || s->stage != ShaderStage::Fragment || s->spirv.size() < 5) return result;
    static std::mutex lock;
    static std::unordered_map<const ShaderInfo*, FsAlphaTestInfo> cache;
    {
        std::lock_guard lk(lock);
        auto it = cache.find(s);
        if (it != cache.end()) return it->second;
    }
    const auto& in = s->spirv;
    std::vector<Inst> insts;
    insts.reserve(in.size() / 4);
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) break;
        insts.push_back({i, op, len});
        i += len;
    }
    size_t kill_idx = SIZE_MAX;
    size_t kill_cnt = 0;
    for (size_t k = 0; k < insts.size(); k++) {
        const uint32_t op = insts[k].op;
        if (op == 252 /* OpKill */ || op == 4416 /* OpTerminateInvocation */ || op == 5380 /* OpDemoteToHelperInvocation */) {
            kill_cnt++;
            if (op == 252) kill_idx = k;
        }
    }
    if (kill_cnt == 1 && kill_idx != SIZE_MAX && kill_idx >= 4 && kill_idx + 1 < insts.size()) {
        const Inst& sm = insts[kill_idx - 3];
        const Inst& bc = insts[kill_idx - 2];
        const Inst& kl = insts[kill_idx - 1];
        const Inst& ml = insts[kill_idx + 1];
        if (sm.op == 247 && sm.len >= 3 && bc.op == 250 && bc.len >= 4 &&
            kl.op == 248 && kl.len >= 2 && ml.op == 248 && ml.len >= 2) {
            const uint32_t merge_lbl = in[sm.at + 1];
            const uint32_t kill_lbl = in[kl.at + 1];
            const uint32_t cond_id = in[bc.at + 1];
            if (in[bc.at + 2] == kill_lbl && in[bc.at + 3] == merge_lbl && in[ml.at + 1] == merge_lbl) {
                std::unordered_map<uint32_t, uint32_t> const_u32, dec_set, dec_bind;
                std::unordered_map<uint32_t, size_t> def_idx;
                for (size_t k = 0; k < insts.size(); k++) {
                    const uint32_t* w = &in[insts[k].at];
                    const uint32_t op = insts[k].op, len = insts[k].len;
                    if (op == 43 && len == 4) const_u32[w[2]] = w[3];
                    else if (op == 71 && len >= 4) {
                        if (w[2] == 34) dec_set[w[1]] = w[3];
                        else if (w[2] == 33) dec_bind[w[1]] = w[3];
                    }
                    if (len >= 3 && op != 62 && op != 71 && op != 72 && op != 248 && op != 54 && (op < 246 || op > 256)) {
                        def_idx[w[2]] = k;
                    }
                }
                auto cit = def_idx.find(cond_id);
                if (cit != def_idx.end() &&
                    (insts[cit->second].op == 184 /* OpFOrdLessThan */ ||
                     insts[cit->second].op == 188 /* OpFOrdLessThanEqual */) &&
                    insts[cit->second].len >= 5) {
                    const bool is_le = (insts[cit->second].op == 188);
                    const uint32_t lhs = in[insts[cit->second].at + 3];
                    const uint32_t rhs = in[insts[cit->second].at + 4];
                    // Verify lhs is component 3 (.a) extracted from a sampled image texture, and capture its FS binding.
                    bool lhs_is_tex_alpha = false;
                    int32_t tex_binding = -1;
                    if (auto lit = def_idx.find(lhs); lit != def_idx.end() &&
                        insts[lit->second].op == 81 /* OpCompositeExtract */ &&
                        insts[lit->second].len == 5 && in[insts[lit->second].at + 4] == 3u) {
                        uint32_t vec_id = in[insts[lit->second].at + 3];
                        // Walk back at most 5 steps through OpLoad(Function) / OpVectorShuffle to OpImageSample*.
                        for (int step = 0; step < 5; step++) {
                            auto vit = def_idx.find(vec_id);
                            if (vit == def_idx.end()) break;
                            const Inst& vi = insts[vit->second];
                            if (vi.op == 87 || vi.op == 88) {
                                lhs_is_tex_alpha = true;
                                const uint32_t samp_id = in[vi.at + 3];
                                if (auto sit2 = def_idx.find(samp_id); sit2 != def_idx.end() &&
                                    insts[sit2->second].op == 61 && insts[sit2->second].len >= 4) {
                                    const uint32_t tvar = in[insts[sit2->second].at + 3];
                                    auto ts = dec_set.find(tvar), tb = dec_bind.find(tvar);
                                    if (ts != dec_set.end() && ts->second == 2u && tb != dec_bind.end() &&
                                        tb->second >= 128u && tb->second < 192u) {
                                        tex_binding = int32_t(tb->second - 128u);
                                    }
                                }
                                break;
                            }
                            if (vi.op == 79 /* OpVectorShuffle */ && vi.len >= 9 && in[vi.at + 8] == 3u) {
                                vec_id = in[vi.at + 3];
                            } else if (vi.op == 61 /* OpLoad */ && vi.len >= 4) {
                                const uint32_t ptr = in[vi.at + 3];
                                uint32_t stored = 0;
                                for (size_t back = vit->second; back > 0 && vit->second - back < 512; back--) {
                                    const Inst& si = insts[back - 1];
                                    if (si.op == 248) break;
                                    if (si.op == 62 && si.len >= 3 && in[si.at + 1] == ptr) {
                                        stored = in[si.at + 2];
                                        break;
                                    }
                                }
                                if (!stored) break;
                                vec_id = stored;
                            } else {
                                break;
                            }
                        }
                    }
                    // Verify rhs is OpLoad(OpAccessChain(fp_c3, 0, vec_idx, comp_idx)).
                    if (lhs_is_tex_alpha) {
                        auto rit = def_idx.find(rhs);
                        if (rit != def_idx.end() && insts[rit->second].op == 61 && insts[rit->second].len >= 4) {
                            const uint32_t ptr = in[insts[rit->second].at + 3];
                            auto ait = def_idx.find(ptr);
                            if (ait != def_idx.end() &&
                                (insts[ait->second].op == 65 || insts[ait->second].op == 66) &&
                                insts[ait->second].len == 7) {
                                const uint32_t* aw = &in[insts[ait->second].at];
                                const uint32_t base = aw[3];
                                auto s_it = dec_set.find(base), b_it = dec_bind.find(base);
                                auto i0 = const_u32.find(aw[4]), i1 = const_u32.find(aw[5]), i2 = const_u32.find(aw[6]);
                                if (s_it != dec_set.end() && b_it != dec_bind.end() &&
                                    i0 != const_u32.end() && i1 != const_u32.end() && i2 != const_u32.end() &&
                                    i0->second == 0u && i1->second < 4096u && i2->second < 4u) {
                                    for (const DescriptorBinding& db : s->refl.bindings) {
                                        if (db.set == s_it->second && db.binding == b_it->second &&
                                            db.nvn.source == NvnSource::UniformBlock && db.nvn.index == 0) {
                                            result.cb_offset = int32_t(i1->second * 16u + i2->second * 4u);
                                            result.tex_binding = tex_binding;
                                            result.is_le = is_le;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::lock_guard lk(lock);
    return cache[s] = result;
}

namespace {

bool strip_dead_alpha_kill(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    insts.reserve(in.size() / 4);
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, op, len});
        i += len;
    }
    size_t kill_idx = SIZE_MAX, kill_cnt = 0;
    for (size_t k = 0; k < insts.size(); k++) {
        const uint32_t op = insts[k].op;
        if (op == 252 || op == 4416 || op == 5380) {
            kill_cnt++;
            if (op == 252) kill_idx = k;
        }
    }
    if (kill_cnt != 1 || kill_idx == SIZE_MAX || kill_idx < 4 || kill_idx + 1 >= insts.size()) return false;
    const Inst& sm = insts[kill_idx - 3];
    const Inst& bc = insts[kill_idx - 2];
    const Inst& kl = insts[kill_idx - 1];
    const Inst& ml = insts[kill_idx + 1];
    if (sm.op != 247 || sm.len < 3 || bc.op != 250 || bc.len < 4 ||
        kl.op != 248 || kl.len < 2 || ml.op != 248 || ml.len < 2)
        return false;
    const uint32_t merge_lbl = in[sm.at + 1];
    const uint32_t kill_lbl = in[kl.at + 1];
    if (in[bc.at + 2] != kill_lbl || in[bc.at + 3] != merge_lbl || in[ml.at + 1] != merge_lbl) return false;

    out.clear();
    out.reserve(in.size());
    out.assign(in.begin(), in.begin() + 5);
    for (size_t k = 0; k < insts.size(); k++) {
        if (k == kill_idx - 3) {
            out.push_back((2u << 16) | 249u);  // OpBranch %merge_lbl
            out.push_back(merge_lbl);
            k = kill_idx;  // skip sm, bc, kl, kill
            continue;
        }
        const Inst& n = insts[k];
        if ((n.op == 5 || n.op == 6 || n.op == 71 || n.op == 72) && n.len >= 2 && in[n.at + 1] == kill_lbl)
            continue;
        out.insert(out.end(), in.begin() + long(n.at), in.begin() + long(n.at + n.len));
    }
    return true;
}

// Prune dead conditional branches (such as FE3H's 543-936 instruction clustered point-light loop) whose
// condition evaluates statically to skip the body when dummy texture OpImageFetches are constant-folded to 0.
// Self-verifying: only prunes [sel_merge .. merge_label) when there are 0 OpPhis in the merge block and
// 0 outside instructions reference any SSA ID defined inside the pruned range.
bool prune_dummy_dead_branches(const std::vector<uint32_t>& in, const std::unordered_set<uint32_t>& zero_seed,
                               std::vector<uint32_t>& out, size_t* pruned_out) {
    if (pruned_out) *pruned_out = 0;
    if (in.size() < 5 || zero_seed.empty()) return false;
    std::vector<Inst> insts;
    insts.reserve(in.size() / 4);
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, op, len});
        i += len;
    }
    std::unordered_set<uint32_t> zero_ids = zero_seed;
    std::unordered_set<uint32_t> func_vars;
    std::unordered_map<uint32_t, std::vector<uint32_t>> var_stores;
    std::unordered_map<uint32_t, size_t> label_idx;
    for (size_t k = 0; k < insts.size(); k++) {
        const uint32_t* w = &in[insts[k].at];
        const uint32_t op = insts[k].op, len = insts[k].len;
        if (op == 43 && len == 4 && w[3] == 0u) zero_ids.insert(w[2]);
        else if (op == 46 && len >= 3) zero_ids.insert(w[2]);
        else if (op == 59 && len >= 4 && w[3] == 7 /* Function */) func_vars.insert(w[2]);
        else if (op == 62 && len >= 3 && func_vars.count(w[1])) var_stores[w[1]].push_back(w[2]);
        else if (op == 248 && len >= 2) label_idx[w[1]] = k;
    }
    // Fixed-point zero propagation across Function variables whose every store is known-zero.
    std::unordered_set<uint32_t> always_zero_vars;
    for (int pass = 0; pass < 4; pass++) {
        bool changed = false;
        for (const auto& kv : var_stores) {
            if (always_zero_vars.count(kv.first) || kv.second.empty()) continue;
            bool all_z = true;
            for (uint32_t v : kv.second) {
                if (!zero_ids.count(v)) { all_z = false; break; }
            }
            if (all_z) {
                always_zero_vars.insert(kv.first);
                changed = true;
            }
        }
        std::unordered_set<uint32_t> bb_zero_vars = always_zero_vars;
        for (const Inst& n : insts) {
            const uint32_t* w = &in[n.at];
            const uint32_t op = n.op, len = n.len;
            if (op == 248) {
                bb_zero_vars = always_zero_vars;
            } else if (op == 61 && len >= 4 && bb_zero_vars.count(w[3])) {
                changed |= zero_ids.insert(w[2]).second;
            } else if (op == 62 && len >= 3 && func_vars.count(w[1])) {
                if (zero_ids.count(w[2])) bb_zero_vars.insert(w[1]);
                else bb_zero_vars.erase(w[1]);
            } else if ((op == 81 /* CompositeExtract */ || op == 83 /* CopyObject */ || op == 124 /* Bitcast */) &&
                       len >= 4 && zero_ids.count(w[3])) {
                changed |= zero_ids.insert(w[2]).second;
            } else if ((op == 194 || op == 195 || op == 196) && len >= 5 && zero_ids.count(w[3])) {
                changed |= zero_ids.insert(w[2]).second;
            } else if (op == 199 /* BitwiseAnd */ && len >= 5 && (zero_ids.count(w[3]) || zero_ids.count(w[4]))) {
                changed |= zero_ids.insert(w[2]).second;
            }
        }
        if (!changed) break;
    }

    // Track boolean outcomes within each basic block and guarded-zero propagation across matching
    // single-sided `if (load P) { dummy_fetch -> store V } ... if (load P) { load V -> loop }` regions
    // (such as FE3H's 3022bd62, 92f4f54f, 0501a166, 4246ff89 deferred/forward lighting shaders).
    // Soundness: guards on (P, sense) are invalidated if P is ever stored to again; guards on V are
    // invalidated if V is stored a non-zero value; and all pruned spans are self-verified (0 OpPhi, 0 outside uses).
    std::unordered_map<uint32_t, uint32_t> load_src;
    for (const Inst& n : insts) {
        if (n.op == 61 && n.len >= 4) load_src[in[n.at + 2]] = in[n.at + 3];
    }
    struct GuardFrame {
        size_t merge_idx;
        uint32_t pred_var;
        bool sense;
        std::unordered_set<uint32_t> written_zero;
    };
    // guard_key = (uint64_t(pred_var) << 1) | (sense ? 1 : 0)
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> guarded_zero;
    std::vector<GuardFrame> gstack;
    std::unordered_set<uint32_t> cur_z = always_zero_vars;
    std::unordered_map<uint32_t, bool> bool_val;
    std::unordered_map<uint32_t, bool> bb_bool_vars;
    struct PruneSpan { size_t sel_idx, merge_idx; uint32_t merge_lbl; };
    std::vector<PruneSpan> spans;
    for (size_t k = 0; k < insts.size(); k++) {
        while (!gstack.empty() && k >= gstack.back().merge_idx) {
            const uint64_t gkey = (uint64_t(gstack.back().pred_var) << 1) | (gstack.back().sense ? 1ull : 0ull);
            for (uint32_t v : gstack.back().written_zero) guarded_zero[v].insert(gkey);
            gstack.pop_back();
        }
        const uint32_t* w = &in[insts[k].at];
        const uint32_t op = insts[k].op, len = insts[k].len;
        if (op == 248) {
            bb_bool_vars.clear();
            cur_z = always_zero_vars;
            for (const GuardFrame& gf : gstack) {
                const uint64_t gkey = (uint64_t(gf.pred_var) << 1) | (gf.sense ? 1ull : 0ull);
                for (const auto& kv : guarded_zero) {
                    if (kv.second.count(gkey)) cur_z.insert(kv.first);
                }
            }
        } else if (op == 61 && len >= 4) {
            if (cur_z.count(w[3])) zero_ids.insert(w[2]);
            auto it = bb_bool_vars.find(w[3]);
            if (it != bb_bool_vars.end()) bool_val[w[2]] = it->second;
        } else if (op == 62 && len >= 3 && func_vars.count(w[1])) {
            const uint32_t dst_v = w[1];
            // If a predicate variable P is overwritten, invalidate any guards keyed on P.
            const uint64_t pk0 = uint64_t(dst_v) << 1, pk1 = pk0 | 1ull;
            for (auto& kv : guarded_zero) {
                kv.second.erase(pk0);
                kv.second.erase(pk1);
            }
            if (zero_ids.count(w[2])) {
                cur_z.insert(dst_v);
                if (!gstack.empty()) gstack.back().written_zero.insert(dst_v);
            } else {
                cur_z.erase(dst_v);
                if (!gstack.empty()) gstack.back().written_zero.erase(dst_v);
                auto lit = load_src.find(w[2]);
                auto git = (lit != load_src.end()) ? guarded_zero.find(lit->second) : guarded_zero.end();
                if (git != guarded_zero.end() && !git->second.empty()) {
                    guarded_zero[dst_v] = git->second;
                } else {
                    guarded_zero.erase(dst_v);
                }
            }
            auto it = bool_val.find(w[2]);
            if (it != bool_val.end()) bb_bool_vars[dst_v] = it->second;
            else bb_bool_vars.erase(dst_v);
        } else if ((op == 81 /* CompositeExtract */ || op == 83 /* CopyObject */ || op == 124 /* Bitcast */) &&
                   len >= 4 && zero_ids.count(w[3])) {
            zero_ids.insert(w[2]);
        } else if ((op == 194 || op == 195 || op == 196) && len >= 5 && zero_ids.count(w[3])) {
            zero_ids.insert(w[2]);
        } else if (op == 199 /* BitwiseAnd */ && len >= 5 && (zero_ids.count(w[3]) || zero_ids.count(w[4]))) {
            zero_ids.insert(w[2]);
        } else if (op == 170 /* IEqual */ && len >= 5 && zero_ids.count(w[3]) && zero_ids.count(w[4])) {
            bool_val[w[2]] = true;
        } else if (op == 171 /* INotEqual */ && len >= 5 && zero_ids.count(w[3]) && zero_ids.count(w[4])) {
            bool_val[w[2]] = false;
        } else if ((op == 172 || op == 173 || op == 176 || op == 177) && len >= 5 &&
                   zero_ids.count(w[3]) && zero_ids.count(w[4])) {
            bool_val[w[2]] = false;
        } else if ((op == 174 || op == 175 || op == 178 || op == 179) && len >= 5 &&
                   zero_ids.count(w[3]) && zero_ids.count(w[4])) {
            bool_val[w[2]] = true;
        } else if (op == 168 /* LogicalNot */ && len >= 4) {
            auto it = bool_val.find(w[3]);
            if (it != bool_val.end()) bool_val[w[2]] = !it->second;
        } else if (op == 250 /* OpBranchConditional */ && len >= 4 && k > 0 && insts[k - 1].op == 247) {
            const uint32_t mlbl = in[insts[k - 1].at + 1];
            auto mit = label_idx.find(mlbl);
            auto it = bool_val.find(w[1]);
            if (it != bool_val.end()) {
                const uint32_t taken = it->second ? w[2] : w[3];
                if (taken == mlbl && mit != label_idx.end() && mit->second > k + 1) {
                    if (spans.empty() || k - 1 >= spans.back().merge_idx) {
                        spans.push_back({k - 1, mit->second, mlbl});
                    }
                    continue;
                }
            }
            if (mit != label_idx.end() && mit->second > k + 1) {
                auto lit = load_src.find(w[1]);
                if (lit != load_src.end() && func_vars.count(lit->second)) {
                    if (w[3] == mlbl) gstack.push_back({mit->second, lit->second, true, {}});
                    else if (w[2] == mlbl) gstack.push_back({mit->second, lit->second, false, {}});
                }
            }
        }
    }
    if (spans.empty()) return false;

    // Self-verify each candidate span: zero OpPhi in merge block, zero outside SSA uses of deleted IDs.
    std::vector<PruneSpan> verified;
    std::unordered_set<uint32_t> deleted_ids;
    size_t total_pruned = 0;
    for (const PruneSpan& sp : spans) {
        bool safe = true;
        for (size_t j = sp.merge_idx + 1; j < insts.size(); j++) {
            const uint32_t mop = insts[j].op;
            if (mop == 245 /* OpPhi */) { safe = false; break; }
            if (mop == 248 || mop == 56) break;
        }
        if (!safe) continue;
        std::unordered_set<uint32_t> inner_defs;
        for (size_t j = sp.sel_idx + 2; j < sp.merge_idx; j++) {
            const uint32_t op = insts[j].op, len = insts[j].len;
            const uint32_t* w = &in[insts[j].at];
            if (op == 248 && len >= 2) inner_defs.insert(w[1]);
            else if (len >= 3 && op != 62 && op != 63 && (op < 246 || op > 256)) inner_defs.insert(w[2]);
        }
        for (size_t j = 0; j < insts.size() && safe; j++) {
            if (j >= sp.sel_idx && j < sp.merge_idx) continue;
            const uint32_t op = insts[j].op, len = insts[j].len;
            if (op == 5 || op == 6 || op == 43 || op == 44 || op == 71 || op == 72 || op == 11 || op == 14 || op == 17)
                continue;
            const uint32_t* w = &in[insts[j].at];
            // Skip literal operands in OpCompositeExtract / OpVectorShuffle? Even stricter: check all operands >=1,
            // only skipping result_type/result_id on non-branch ops isn't needed since inner_defs are > header IDs.
            // To avoid matching small literal indices in OpCompositeExtract/OpVectorShuffle, check ID operand positions:
            uint32_t id_end = len;
            if (op == 81 /* CompositeExtract */) id_end = std::min(len, 4u);
            else if (op == 82 /* CompositeInsert */) id_end = std::min(len, 5u);
            else if (op == 79 /* VectorShuffle */) id_end = std::min(len, 5u);
            for (uint32_t o = 1; o < id_end; o++) {
                if (inner_defs.count(w[o])) { safe = false; break; }
            }
        }
        if (safe) {
            verified.push_back(sp);
            deleted_ids.insert(inner_defs.begin(), inner_defs.end());
            total_pruned += sp.merge_idx - sp.sel_idx;
        }
    }
    if (verified.empty()) return false;

    out.clear();
    out.reserve(in.size());
    out.assign(in.begin(), in.begin() + 5);
    size_t sp_i = 0;
    for (size_t k = 0; k < insts.size(); k++) {
        if (sp_i < verified.size() && k == verified[sp_i].sel_idx) {
            out.push_back((2u << 16) | 249u);  // OpBranch %merge_lbl
            out.push_back(verified[sp_i].merge_lbl);
            k = verified[sp_i].merge_idx - 1;
            sp_i++;
            continue;
        }
        const Inst& n = insts[k];
        if ((n.op == 5 || n.op == 6 || n.op == 71 || n.op == 72) && n.len >= 2 && deleted_ids.count(in[n.at + 1]))
            continue;
        out.insert(out.end(), in.begin() + long(n.at), in.begin() + long(n.at + n.len));
    }
    if (pruned_out) *pruned_out = total_pruned;
    return true;
}

}  // namespace

std::vector<uint32_t> patched_spirv(const ShaderInfo* s, const uint8_t* kinds, uint32_t unwritten, bool* int_inputs,
                                    const uint8_t* out_kinds, uint64_t tex_uint_mask, uint64_t tex_sint_mask,
                                    bool* int_outputs, bool* int_samplers, uint32_t unused_outputs,
                                    bool* stripped_outputs, bool dual_src_output, bool* patched_dual_src,
                                    uint64_t tex_dummy_mask, uint32_t ufloat_outputs, bool no_alpha_kill,
                                    bool force_fp16) {
    std::vector<uint32_t> code = s->spirv, next;  // each pass reads `code` and leaves its result in `next`
    // Octopath Traveler II 3D->720p upscale (f5c0ee00586e6f73): replace UE4's 5-tap Catmull-Rom bicubic
    // shader with 5-tap AMD FidelityFX CAS (same 5 taps, FP16 ALU, respects fp_c3 UV min/max clamping,
    // runs BEFORE Slate UI so HUD text stays crisp and halo-free). NX_MALI_CAS: 0=Off, 1=Low, 2=Medium, 3=High.
    if (s->stage == ShaderStage::Fragment && s->hash == "f5c0ee00586e6f73") {
        static const int octopath2_cas_level = []() -> int {
            if (std::strcmp(game::kInfo.id, "octopath2") != 0) return 0;
            if (const char* e = std::getenv("NX_MALI_CAS")) return std::clamp(std::atoi(e), 0, 3);
#if defined(__ANDROID__)
            return is_mali() ? 2 : 0;
#else
            return 0;
#endif
        }();
        if (octopath2_cas_level > 0) {
            if (int_inputs) *int_inputs = false;
            if (patched_dual_src) *patched_dual_src = false;
            if (stripped_outputs) *stripped_outputs = false;
            if (int_outputs) *int_outputs = false;
            if (int_samplers) *int_samplers = false;
            const uint32_t* src = octopath2_cas_level == 1 ? kOctopath2CasLow
                                : octopath2_cas_level == 2 ? kOctopath2CasMed
                                                           : kOctopath2CasHigh;
            const size_t nwords = octopath2_cas_level == 1 ? (sizeof(kOctopath2CasLow) / sizeof(uint32_t))
                                : octopath2_cas_level == 2 ? (sizeof(kOctopath2CasMed) / sizeof(uint32_t))
                                                           : (sizeof(kOctopath2CasHigh) / sizeof(uint32_t));
            log("nvn/vk: shader %s: Octopath 2 5-tap CAS upscale enabled (level=%d, %zu words)",
                s->hash.c_str(), octopath2_cas_level, nwords);
            return std::vector<uint32_t>(src, src + nwords);
        }
    }
    if (strip_interlock(code, next)) code.swap(next);
    bool is_int = kinds && patch_int_inputs(code, kinds, next);
    if (is_int) code.swap(next);
    if (int_inputs) *int_inputs = is_int;
    bool is_dual_src = false;
    if (s->stage == ShaderStage::Fragment && dual_src_output) {
        is_dual_src = patch_dual_src_output(code, next);
        if (is_dual_src) code.swap(next);
    }
    if (patched_dual_src) *patched_dual_src = is_dual_src;
    bool is_stripped_out = false;
    if (s->stage == ShaderStage::Fragment && unused_outputs) {
        is_stripped_out = strip_unused_fragment_outputs(code, unused_outputs, next);
        if (is_stripped_out) code.swap(next);
    }
    if (stripped_outputs) *stripped_outputs = is_stripped_out;
    static const bool int_out_off = std::getenv("NX_INT_OUTPUTS") && std::getenv("NX_INT_OUTPUTS")[0] == '0';
    bool is_int_out = !int_out_off && s->stage == ShaderStage::Fragment && out_kinds &&
                      patch_int_outputs(code, out_kinds, next);
    if (is_int_out) code.swap(next);
    if (int_outputs) *int_outputs = is_int_out;
    static const bool int_tex_off = std::getenv("NX_INT_SAMPLERS") && std::getenv("NX_INT_SAMPLERS")[0] == '0';
    uint32_t bind_base = s->stage == ShaderStage::Fragment ? 128u : 0u;
    bool is_int_tex = !int_tex_off && (tex_uint_mask || tex_sint_mask) &&
                      patch_int_samplers(code, bind_base, tex_uint_mask, tex_sint_mask, next);
    if (is_int_tex) code.swap(next);
    if (int_samplers) *int_samplers = is_int_tex;
    if (s->stage == ShaderStage::Vertex && written_storage_bindings(s) == 0 &&
        decorate_readonly_ssbo_nonwritable(code, next)) {
        code.swap(next);
    }
    if (s->stage == ShaderStage::Compute && s->control.shared_size &&
        resize_shared_memory(code, s->control.shared_size, next)) {
        code.swap(next);
        log("nvn/vk: shader %s: shared memory declared as %u bytes", s->hash.c_str(), s->control.shared_size);
    }
    if (unwritten) {
        bool ok = default_unwritten_inputs(code, unwritten, next);
        if (ok) code.swap(next);
        log("nvn/vk: shader %s: inputs %#x not written by the vertex stage%s", s->hash.c_str(), unwritten,
            ok ? " read (0, 0, 0, 1)" : ", left as they are");
    }
    if (clamp_uniform_indices(code, next, nullptr)) code.swap(next);
    size_t clamped_priv = 0;
    if (clamp_private_array_indices(code, next, &clamped_priv)) {
        code.swap(next);
        log("nvn/vk: shader %s: clamped %zu dynamic private/function array index(es)",
            s->hash.c_str(), clamped_priv);
    }
    if (s->stage == ShaderStage::Fragment)
        if (float t = opaque_threshold_for(s->hash); t > 0 && opaque_threshold(code, t, next)) {
            code.swap(next);
            static int logged = 0;
            if (logged++ < 8) log("nvn/vk: shader %s: alpha >= 1 tests take %g as opaque", s->hash.c_str(), t);
        }
    static const bool zero_outputs = [] {  // NX_ZERO_VS_OUTPUTS=0 turns it off (1 turns it on for MoltenVK, not tried)
        const char* e = std::getenv("NX_ZERO_VS_OUTPUTS");
#if defined(__APPLE__)
        return e && e[0] == '1';
#else
        return !(e && e[0] == '0');
#endif
    }();
    if (zero_outputs && s->stage == ShaderStage::Vertex && zero_vertex_outputs(code, next)) code.swap(next);
    static const bool invariant = [] {
        const char* e = std::getenv("NX_INVARIANT");  // off by default: it did not change the Intel silhouettes
        return e && std::atoi(e) != 0;
    }();
    if (invariant && s->stage == ShaderStage::Vertex && make_position_invariant(code, next)) code.swap(next);
    static const bool fc = [] {
        const char* e = std::getenv("NX_FLOAT_CONTROLS");
        return e && std::atoi(e) != 0;
    }();
    if (fc && s->stage != ShaderStage::Compute && preserve_inf_nan(code, next)) code.swap(next);
    // Replace OpImageFetch on unsupported/dummy textures (no VkImage -> 1x1 dummy_view) with OpConstantNull (0),
    // then prune any statically dead conditional branches/loops (e.g. FE3H's 543-936 inst clustered light loop)
    // BEFORE Mali loop/Early-Z/FP16 passes so Mali never allocates registers or spills for unreachable code.
    if (tex_dummy_mask && s->stage == ShaderStage::Fragment && code.size() >= 5) {
        std::unordered_map<uint32_t, uint32_t> var_set, var_bind;
        std::unordered_set<uint32_t> dummy_vars;
        std::unordered_map<uint32_t, uint32_t> load_src, img_src;
        std::unordered_map<size_t, std::pair<uint32_t, uint32_t>> fetch_repl;  // at -> (res_type, res_id)
        std::unordered_set<uint32_t> null_types;
        std::unordered_set<uint32_t> dummy_res_ids;
        size_t insert_const_pos = 0;
        for (size_t i = 5; i < code.size();) {
            uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
            if (!len || i + len > code.size()) break;
            if (!insert_const_pos && op == OpFunction) insert_const_pos = i;
            if (op == OpDecorate && len >= 4) {
                if (code[i + 2] == 34 /* DescriptorSet */) var_set[code[i + 1]] = code[i + 3];
                else if (code[i + 2] == 33 /* Binding */) var_bind[code[i + 1]] = code[i + 3];
            } else if (op == OpVariable && len >= 4 && code[i + 3] == 0 /* UniformConstant */) {
                uint32_t vid = code[i + 2];
                auto sit = var_set.find(vid), bit = var_bind.find(vid);
                if (sit != var_set.end() && sit->second == 2 && bit != var_bind.end() &&
                    bit->second >= bind_base && bit->second < bind_base + 64 &&
                    ((tex_dummy_mask >> (bit->second - bind_base)) & 1ull)) {
                    dummy_vars.insert(vid);
                }
            } else if (op == OpLoad && len >= 4) {
                load_src[code[i + 2]] = code[i + 3];
            } else if (op == 100 /* OpImage */ && len >= 4) {
                auto it = load_src.find(code[i + 3]);
                if (it != load_src.end()) img_src[code[i + 2]] = it->second;
            } else if (op == 95 /* OpImageFetch */ && len >= 5) {
                uint32_t iid = code[i + 3];
                uint32_t vid = 0;
                if (auto it = img_src.find(iid); it != img_src.end()) vid = it->second;
                else if (auto it2 = load_src.find(iid); it2 != load_src.end()) vid = it2->second;
                if (vid && dummy_vars.count(vid)) {
                    fetch_repl[i] = {code[i + 1], code[i + 2]};
                    null_types.insert(code[i + 1]);
                    dummy_res_ids.insert(code[i + 2]);
                }
            }
            i += len;
        }
        if (!fetch_repl.empty() && insert_const_pos) {
            uint32_t bound = code[3];
            std::unordered_map<uint32_t, uint32_t> null_id;
            for (uint32_t rt : null_types) null_id[rt] = bound++;
            next.clear();
            next.reserve(code.size() + null_id.size() * 3);
            next.assign(code.begin(), code.begin() + long(insert_const_pos));
            next[3] = bound;
            for (const auto& kv : null_id) {
                next.push_back((3u << 16) | 46u);
                next.push_back(kv.first);
                next.push_back(kv.second);
            }
            for (size_t i = insert_const_pos; i < code.size();) {
                uint32_t len = code[i] >> 16;
                if (!len || i + len > code.size()) break;
                auto rit = fetch_repl.find(i);
                if (rit != fetch_repl.end()) {
                    next.push_back((4u << 16) | 83u);
                    next.push_back(rit->second.first);
                    next.push_back(rit->second.second);
                    next.push_back(null_id[rit->second.first]);
                } else {
                    next.insert(next.end(), code.begin() + long(i), code.begin() + long(i + len));
                }
                i += len;
            }
            code.swap(next);
            size_t pruned_insts = 0;
            static const bool prune_on = [] {
                const char* e = std::getenv("NX_MALI_PRUNE_DEAD_LOOP");
                return !(e && e[0] == '0');
            }();
            if (prune_on && prune_dummy_dead_branches(code, dummy_res_ids, next, &pruned_insts)) {
                code.swap(next);
                log("nvn/vk: shader %s: replaced %zu dummy OpImageFetch(es) (mask %#llx) with zero and pruned %zu dead loop insts",
                    s->hash.c_str(), fetch_repl.size(), (unsigned long long)tex_dummy_mask, pruned_insts);
            } else {
                log("nvn/vk: shader %s: replaced %zu OpImageFetch(es) on dummy texture(s) (mask %#llx) with zero",
                    s->hash.c_str(), fetch_repl.size(), (unsigned long long)tex_dummy_mask);
            }
        }
    }
    if (no_alpha_kill && s->stage == ShaderStage::Fragment && strip_dead_alpha_kill(code, next)) {
        code.swap(next);
        static int nak_logs = 0;
        if (nak_logs++ < 15)
            log("nvn/vk: shader %s: stripped dead alpha-test OpKill (alpha_ref<=0) -> EarlyFragmentTests eligible",
                s->hash.c_str());
    }
    static const bool mali_opt = [] {
        const char* e = std::getenv("NX_MALI_SPIRV_OPT");
        return e && e[0] == '1';
    }();
    if (mali_opt && optimize_spirv_mali(code, next)) code.swap(next);
    static const bool early_tests_on = [] {
        const char* e = std::getenv("NX_MALI_EARLY_TESTS");
        return e && e[0] == '1';
    }();
    if (early_tests_on && s->stage == ShaderStage::Fragment && inject_early_fragment_tests_mali(code, next)) {
        code.swap(next);
        static int early_logs = 0;
        if (early_logs++ < 5) log("nvn/vk: shader %s: injected EarlyFragmentTests for Mali FPK hardware culling", s->hash.c_str());
    }
    static const bool mali_fp16_bloom = [] {
        const char* e = std::getenv("NX_MALI_FP16_BLOOM");
        return e && e[0] == '1';
    }();
    static const bool mali_fp16_postfx = [] {
        const char* e = std::getenv("NX_MALI_FP16_POSTFX");
        return e && e[0] == '1';
    }();
    static const bool mali_fp16_all = [] {
        const char* e = std::getenv("NX_MALI_FP16");
        return e && e[0] == '1';
    }();
    // Protect character 3D cel-shading, G-buffer, and deferred lighting (which have dummy light-grid
    // fetches or > 2 vertex inputs) by restricting default FP16 RelaxedPrecision strictly to genuine
    // post-processing, bloom, blur, and tone mapping passes (<= 2 vertex inputs and no dummy fetches).
    bool is_bloom_postfx = (s->refl.inputs.size() <= 2) && !tex_dummy_mask;
    // Strict allowlist for UE4 / Octopath Traveler II audited post-process and verified 6-MRT GBuffer BasePass shaders.
    // inject_fp16_relaxed_precision_mali keeps Floor/Fract, OpBitcast->int ops, transcendentals, constants outside
    // [1e-4, 16384], and Location 1 GBufferA world normals in exact FP32.
    // Keep !is_int_tex intact and avoid blanket BasePass FP16 (Ku Castle BasePass shaders overflowed HDR SceneColor
    // in r29 while saving <0.4 ms GPU). Excludes DoFSetup/Recombine (4fb59cf0), BloomSetup (d37d1760), depth-tint
    // (15632add), deferred lighting, 3D LUTs, EyeAdaptation, and translucent particles (6c9e6cd2/cb5ece66/15b1eca3).
    const bool is_ue4_safe_postfx =
        mali_fp16_postfx && s->stage == ShaderStage::Fragment &&
        (s->hash == "1a6eaa8592c727fa" || s->hash == "80261414615f8f01" || s->hash == "b3cb7d7361cb5647" ||
         s->hash == "3c846b7f286493cf" || s->hash == "5913a491fcc49ba8" || s->hash == "aec674b9ad2f83f0" ||
         s->hash == "c533cc17957a5ed2" || s->hash == "b657a1c6580f78f9" || s->hash == "263332f5a18978f9" ||
         s->hash == "57b9e079dc5bc028" || s->hash == "f5c0ee00586e6f73" || s->hash == "62cb33bbde982527" ||
         s->hash == "13a69e3625c5dd13" || s->hash == "dbf402fed5f5508e" || s->hash == "1eee228c23fce9e3" ||
         s->hash == "64eb197b3e8b2bdb" || s->hash == "465a94106205f526" || s->hash == "6faf4e61ac04f46d" ||
         s->hash == "3a666423a6627455" || s->hash == "1c96d43f0e691426");
    const bool is_ue4_slate_fp16 = mali_fp16_postfx && force_fp16 && s->stage == ShaderStage::Fragment;
    const bool protect_gbuf_normal = (s->hash == "6faf4e61ac04f46d" || s->hash == "3a666423a6627455" ||
                                      s->hash == "1c96d43f0e691426");
    if (!is_int_out && !is_int_tex &&
        (mali_fp16_all || (mali_fp16_bloom && is_bloom_postfx) || is_ue4_safe_postfx || is_ue4_slate_fp16) &&
        s->stage == ShaderStage::Fragment &&
        inject_fp16_relaxed_precision_mali(code, next, false, is_ue4_slate_fp16, protect_gbuf_normal)) {
        code.swap(next);
        static int fp16_logs = 0;
        if (fp16_logs++ < 100) log("nvn/vk: shader %s (%s): injected FP16 RelaxedPrecision decorations",
                                  s->hash.c_str(),
                                  is_ue4_slate_fp16 ? "ue4-slate-ui"
                                  : is_ue4_safe_postfx ? "ue4-postfx"
                                  : is_bloom_postfx ? "bloom/postfx" : "general");
    }
    // Mali vertex-shader FP16 is opt-in only (NX_MALI_VS_FP16=1): closeup character skinning/outline
    // vertex shaders (e.g. Byleth selection 41da3288/25539d8e/6e40c987/ffe48da2) pack secondary UVs and
    // world/tangent vectors in Output Locations 1..14, causing black blinking & off-colors in FP16.
    static const bool mali_vs_fp16 = [] {
        const char* e = std::getenv("NX_MALI_VS_FP16");
        return e && e[0] == '1';
    }();
    if (mali_vs_fp16 && s->stage == ShaderStage::Vertex &&
        inject_fp16_relaxed_precision_mali(code, next, /*is_vertex=*/true)) {
        code.swap(next);
        static int vs_fp16_logs = 0;
        if (vs_fp16_logs++ < 10)
            log("nvn/vk: shader %s (vertex): injected safe FP16 RelaxedPrecision decorations",
                s->hash.c_str());
    }
    if (!is_int_out && (is_mali() || is_xclipse() || is_powervr()) && s->stage == ShaderStage::Fragment && ufloat_outputs &&
        clamp_ufloat_fragment_outputs(code, ufloat_outputs, next)) {
        code.swap(next);
        static int ufloat_logs = 0;
        if (ufloat_logs++ < 10)
            log("nvn/vk: shader %s: clamped B10G11R11_UFLOAT output(s) %#x with NClamp(0, 64512)",
                s->hash.c_str(), ufloat_outputs);
    }
    // Mali heavy unrolled PCF shadow tap limiter:
    // Fullscreen deferred lighting shaders with 16-64 unrolled OpImageSampleExplicitLod taps on the same
    // shadow sampler inside a single basic block (e.g. FE3H 8ca706a77050f786 with 64 taps x 921k pixels)
    // exceed Mali-G57 MC2's GPU watchdog timeout (VK_ERROR_DEVICE_LOST) and crush frame rates.
    // On Mali GPUs, keep the first N taps (default 4 = 2x2 PCF) and replace the remaining redundant taps
    // with OpCopyObject of tap (k % N), preserving exact SPIR-V SSA validity and averaging weights.
    // Capability-gated to Mali; Adreno/Turnip/desktop run full native taps unless NX_MALI_MAX_PCF_TAPS is set.
    static const bool shadows_off = [] {
        const char* e = std::getenv("NX_SHADOWS");
        return e && e[0] == '0';
    }();
    static const uint32_t mali_max_pcf = []() -> uint32_t {
        if (const char* e = std::getenv("NX_MALI_MAX_PCF_TAPS")) return uint32_t(std::max(0, std::atoi(e)));
#if defined(__ANDROID__)
        return is_mali() ? (shadows_off ? 1u : 4u) : 0u;
#else
        return 0u;
#endif
    }();
    const size_t pcf_min_taps = shadows_off ? 8u : 32u;
    if (mali_max_pcf > 0 && s->stage == ShaderStage::Fragment && code.size() >= 5) {
        std::unordered_map<uint32_t, uint32_t> load_var;
        struct TapInfo {
            size_t at;
            uint32_t res_type;
            uint32_t res_id;
        };
        std::unordered_map<uint32_t, std::vector<TapInfo>> block_taps;
        std::unordered_map<size_t, std::pair<uint32_t, uint32_t>> replacements;
        uint32_t total_taps = 0, kept_taps = 0;
        auto flush_block = [&]() {
            for (auto& kv : block_taps) {
                const auto& taps = kv.second;
                if (taps.size() < pcf_min_taps || taps.size() <= mali_max_pcf) continue;
                total_taps += uint32_t(taps.size());
                kept_taps += mali_max_pcf;
                for (size_t k = mali_max_pcf; k < taps.size(); k++) {
                    const auto& src = taps[k % mali_max_pcf];
                    if (src.res_type == taps[k].res_type) {
                        replacements[taps[k].at] = {taps[k].res_type, src.res_id};
                    }
                }
            }
            block_taps.clear();
        };
        for (size_t i = 5; i < code.size();) {
            uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
            if (!len || i + len > code.size()) break;
            if (op == 248 /* OpLabel */ || op == 56 /* OpFunctionEnd */) {
                flush_block();
            } else if (op == OpLoad && len >= 4) {
                load_var[code[i + 2]] = code[i + 3];
            } else if (op == 88 /* OpImageSampleExplicitLod */ && len >= 5) {
                auto it = load_var.find(code[i + 3]);
                if (it != load_var.end()) {
                    block_taps[it->second].push_back({i, code[i + 1], code[i + 2]});
                }
            }
            i += len;
        }
        flush_block();
        if (!replacements.empty()) {
            next.clear();
            next.reserve(code.size());
            next.assign(code.begin(), code.begin() + 5);
            for (size_t i = 5; i < code.size();) {
                uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
                if (!len || i + len > code.size()) break;
                auto rit = replacements.find(i);
                if (rit != replacements.end()) {
                    // OpCopyObject (opcode 83): word_count=4, result_type, result_id, operand
                    next.push_back((4u << 16) | 83u);
                    next.push_back(rit->second.first);
                    next.push_back(code[i + 2]);
                    next.push_back(rit->second.second);
                } else {
                    next.insert(next.end(), code.begin() + long(i), code.begin() + long(i + len));
                }
                i += len;
            }
            code.swap(next);
            log("nvn/vk: shader %s: Mali PCF limiter reduced %u -> %u shadow taps",
                s->hash.c_str(), total_taps, kept_taps);
        }
    }
    // Mali single-sampler loop-free post-fx blur/volumetric tap decimation:
    // Fullscreen unrolled multi-tap filters (e.g. FE3H 854505d94957f2d7 16-tap HDR volumetric rays,
    // 5cc67f91353dc67b 33-tap HDR blur, a29c885044382dff 13-tap blur) sample the same texture 13-33x
    // per pixel in one basic block. Keeping every Nth tap (default stride 4: 16->4, 33->9, 13->4)
    // and substituting OpCopyObject of the preceding kept tap cuts TMU bandwidth ~73-75% while
    // preserving exact filter weight normalization and SSA dominance. NX_MALI_BLUR_STRIDE=1 disables.
    static const uint32_t mali_blur_stride = []() -> uint32_t {
        if (const char* e = std::getenv("NX_MALI_BLUR_STRIDE")) return uint32_t(std::max(1, std::atoi(e)));
#if defined(__ANDROID__)
        return is_mali() ? 4u : 1u;
#else
        return 1u;
#endif
    }();
    if (mali_blur_stride > 1 && s->stage == ShaderStage::Fragment && code.size() >= 5) {
        uint32_t uc_vars = 0, loop_merges = 0;
        for (size_t i = 5; i < code.size();) {
            uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
            if (!len || i + len > code.size()) break;
            if (op == OpVariable && len >= 4 && code[i + 3] == 0 /* UniformConstant */) uc_vars++;
            else if (op == 246 /* OpLoopMerge */) loop_merges++;
            i += len;
        }
        if (uc_vars == 1 && loop_merges == 0) {
            std::unordered_map<uint32_t, uint32_t> load_var;
            struct BlurTap { size_t at; uint32_t res_type; uint32_t res_id; };
            std::unordered_map<uint32_t, std::vector<BlurTap>> block_taps;
            std::unordered_map<size_t, std::pair<uint32_t, uint32_t>> replacements;
            uint32_t total_taps = 0, kept_taps = 0;
            auto flush_blur = [&]() {
                for (auto& kv : block_taps) {
                    const auto& taps = kv.second;
                    if (taps.size() < 12) continue;
                    total_taps += uint32_t(taps.size());
                    for (size_t k = 0; k < taps.size(); k++) {
                        if (k % mali_blur_stride == 0) {
                            kept_taps++;
                        } else {
                            const auto& src = taps[(k / mali_blur_stride) * mali_blur_stride];
                            if (src.res_type == taps[k].res_type) {
                                replacements[taps[k].at] = {taps[k].res_type, src.res_id};
                            } else {
                                kept_taps++;
                            }
                        }
                    }
                }
                block_taps.clear();
            };
            for (size_t i = 5; i < code.size();) {
                uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
                if (!len || i + len > code.size()) break;
                if (op == 248 /* OpLabel */ || op == 56 /* OpFunctionEnd */) {
                    flush_blur();
                } else if (op == OpLoad && len >= 4) {
                    load_var[code[i + 2]] = code[i + 3];
                } else if (op == 87 /* OpImageSampleImplicitLod */ && len >= 5) {
                    auto it = load_var.find(code[i + 3]);
                    if (it != load_var.end()) {
                        block_taps[it->second].push_back({i, code[i + 1], code[i + 2]});
                    }
                }
                i += len;
            }
            flush_blur();
            if (!replacements.empty()) {
                next.clear();
                next.reserve(code.size());
                next.assign(code.begin(), code.begin() + 5);
                for (size_t i = 5; i < code.size();) {
                    uint32_t len = code[i] >> 16, op = code[i] & 0xffff;
                    if (!len || i + len > code.size()) break;
                    auto rit = replacements.find(i);
                    if (rit != replacements.end()) {
                        next.push_back((4u << 16) | 83u);
                        next.push_back(rit->second.first);
                        next.push_back(code[i + 2]);
                        next.push_back(rit->second.second);
                    } else {
                        next.insert(next.end(), code.begin() + long(i), code.begin() + long(i + len));
                    }
                    i += len;
                }
                code.swap(next);
                log("nvn/vk: shader %s: Mali blur limiter reduced %u -> %u filter taps (stride %u)",
                    s->hash.c_str(), total_taps, kept_taps, mali_blur_stride);
            }
        }
    }
    return code;
}

uint64_t dynamic_uniform_bindings(const ShaderInfo* s) {
    if (s->masks_known) return s->dynamic_uniforms;
    static std::mutex lock;
    static std::map<const ShaderInfo*, uint64_t> cache;
    std::lock_guard lk(lock);
    auto it = cache.find(s);
    if (it != cache.end()) return it->second;
    std::vector<uint32_t> unused;
    uint64_t mask = 0;
    clamp_uniform_indices(s->spirv, unused, &mask);
    return cache[s] = mask;
}

// Bindings (set 0..1, binding < 64) of storage buffers the shader writes: OpStore or an atomic through a pointer into
// them. Compute results are copied back to guest memory after the submit only for these, and a submit with
// write-backs is waited for before the next replay (NX_ASYNC_GPU): read-only storage counted too (DEBUG.md #32).
uint64_t written_storage_bindings(const ShaderInfo* s) {
    if (s->masks_known) return s->written_storage;
    static std::mutex lock;
    static std::map<const ShaderInfo*, uint64_t> cache;
    std::lock_guard lk(lock);
    if (auto it = cache.find(s); it != cache.end()) return it->second;
    const std::vector<uint32_t>& in = s->spirv;
    std::map<uint32_t, uint32_t> binding, base;  // variable -> binding; pointer -> the variable it points into
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) break;
        const uint32_t* w = &in[i];
        if (op == 71 && len >= 4 && w[2] == 33) binding[w[1]] = w[3];  // OpDecorate Binding
        if (op == 59 && len >= 4) base[w[2]] = w[2];                    // OpVariable
        if ((op == 65 || op == 66 || op == 67) && len >= 4 && base.count(w[3])) base[w[2]] = base[w[3]];
        i += len;
    }
    uint64_t mask = 0;
    auto mark = [&](uint32_t ptr) {
        auto b = base.find(ptr);
        if (b == base.end()) mask = ~0ull;  // a pointer not traced to a variable: assume every binding is written
        else if (binding.count(b->second) && binding[b->second] < 64) mask |= 1ull << binding[b->second];
    };
    for (size_t i = 5; i < in.size();) {
        uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) break;
        const uint32_t* w = &in[i];
        if ((op == 62 || op == 63 || op == 228) && len >= 3) mark(w[1]);  // OpStore, OpCopyMemory, OpAtomicStore
        else if (((op >= 229 && op <= 242) || op == 5614 || op == 5615 || op == 6035) && len >= 4)
            mark(w[3]);  // read-modify-write atomics (float ones too)
        i += len;
    }
    return cache[s] = mask;
}

}  // namespace nx::nvn
