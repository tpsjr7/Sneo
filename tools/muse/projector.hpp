#pragma once
#include "../../src/gguf.h"
#include <cmath>
#include <memory>

// Single-file Muse Glimmer 1.5 BF16 mmproj. Sneo's GGUF reader validates
// file offsets and tensor extents before we read any weights.
class MuseProjector {
    ModelFile model;
    std::unique_ptr<FILE, decltype(&std::fclose)> file{nullptr, std::fclose};

    // neox(x, head_dim): reshape(-1, head_dim/2, 2, cols)
    //   .transpose(0, 2, 1, 3).reshape(x.shape)
    // Source row (h, j, s) -> destination row (h, s, j).
    static bool permuteRowsNeox(const uint16_t* src, uint16_t* dst, uint64_t rows, uint64_t cols,
                                uint64_t headDim, std::string& err) {
        if (!src || !dst || headDim < 2 || headDim % 2 != 0 || rows % headDim != 0 || cols == 0) {
            err = "invalid neox permutation geometry";
            return false;
        }
        const uint64_t half = headDim / 2;
        for (uint64_t r = 0; r < rows; ++r) {
            const uint64_t h = r / headDim;
            const uint64_t rem = r % headDim;
            const uint64_t j = rem / 2;
            const uint64_t s = rem % 2;
            const uint64_t d = h * headDim + s * half + j;
            std::memcpy(dst + (size_t)(d * cols), src + (size_t)(r * cols),
                        (size_t)(cols * sizeof(uint16_t)));
        }
        return true;
    }

    bool tensor(const std::string& name, std::initializer_list<uint64_t> shape,
                uint8_t* dst, uint64_t bytes, std::string& err) {
        auto t = findTensor(model, name);
        if (!t || t->dimCount != shape.size() || !std::equal(shape.begin(), shape.end(), t->dims) ||
            (t->type != 0 && t->type != 30) || t->elements * 2 != bytes) {
            err = "Missing or incompatible projector tensor " + name;
            return false;
        }
        std::vector<uint32_t> f32;
        if (t->type == 0) f32.resize(t->elements);
        void* target = f32.empty() ? static_cast<void*>(dst) : f32.data();
        if (_fseeki64(file.get(), t->offset, SEEK_SET) ||
            std::fread(target, 1, t->bytes, file.get()) != t->bytes) {
            err = "Failed reading " + name;
            return false;
        }
        for (size_t i = 0; i < f32.size(); ++i) {
            uint32_t x = f32[i];
            if ((x & 0x7f800000u) == 0x7f800000u) {
                err = "Non-finite weight in " + name;
                return false;
            }
            // Round to nearest even, including BF16 subnormals.
            uint16_t bf = uint16_t((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
            std::memcpy(dst + 2*i, &bf, sizeof(bf));
        }
        return true;
    }

public:
    float eps = 0;
    bool open(const char* path, std::string& err) {
        if (!readGgufFile(path, 0, model, err)) return false;
        const std::string prefix = "clip.vision.";
        eps = float(model.meta[prefix+"attention.layer_norm_epsilon"].real);
        if (model.meta[prefix+"projector_type"].text != "muse-glimmer-1.5" ||
            !(eps > 0 && std::isfinite(eps)) ||
            metaWhole(model, prefix+"embedding_length", 0) != 1536 ||
            metaWhole(model, prefix+"feed_forward_length", 0) != 8960 ||
            metaWhole(model, prefix+"attention.head_count", 0) != 16 ||
            metaWhole(model, prefix+"block_count", 0) != 50 ||
            metaWhole(model, prefix+"patch_size", 0) != 14 ||
            metaWhole(model, prefix+"spatial_merge_size", 0) != 2 ||
            metaWhole(model, prefix+"projection_dim", 0) != 6656) {
            err = "Expected Muse Glimmer 1.5 BF16 mmproj GGUF";
            return false;
        }
        for (size_t i = 0; i < model.tensors.size(); ++i) {
            if (!model.lookup.emplace(model.tensors[i].name, i).second) {
                err = "Duplicate projector tensor " + model.tensors[i].name;
                return false;
            }
        }
        file.reset(std::fopen(path, "rb"));
        if (!file) err = "Cannot open projector";
        return !!file;
    }

    bool read(const std::string& name, uint8_t* dst, uint64_t bytes, std::string& err) {
        constexpr uint64_t W = 1536, F = 8960;
        if (name == "v.patch_embd") {
            // Interleave the two temporal slabs inside each output channel.
            constexpr size_t stride = 14*14*3*2;
            if (bytes != W*stride*2) { err = "Wrong patch size"; return false; }
            std::vector<uint8_t> slab(W*stride);
            for (size_t i = 0; i < 2; ++i) {
                if (!tensor(i ? "v.patch_embd.weight.1" : "v.patch_embd.weight",
                            {14,14,3,W}, slab.data(), slab.size(), err)) return false;
                for (size_t r = 0; r < W; ++r)
                    std::memcpy(dst + (2*r+i)*stride, slab.data() + r*stride, stride);
            }
            return true;
        }
        if (name == "v.position_embd") return tensor(name+".weight", {W,1024}, dst, bytes, err);
        if (name == "v.adapter_fc1") return tensor("mm.0.weight", {6144,4096}, dst, bytes, err);
        if (name == "v.adapter_fc2") return tensor("mm.1.weight", {4096,4096}, dst, bytes, err);
        if (name == "v.projection") return tensor("mm.2.weight", {4096,6656}, dst, bytes, err);
        if (name.starts_with("v.ln_pre.")) return tensor("v.pre_ln."+name.substr(9), {W}, dst, bytes, err);
        if (name.starts_with("v.ln_post.")) return tensor("v.post_ln."+name.substr(10), {W}, dst, bytes, err);

        bool bias = name.ends_with(".bias");
        auto qkv = name.find("attn_qkv.");
        if (qkv != std::string::npos) {
            uint64_t cols = bias ? 1 : W;
            uint64_t part = W*cols*2;
            if (bytes != 3*part) { err = "Wrong QKV size"; return false; }
            std::vector<uint16_t> tmp(W*cols);
            for (char c : {'q','k','v'}) {
                auto key = name.substr(0,qkv)+"attn_"+c+(bias ? ".bias" : ".weight");
                auto into = c == 'v' ? dst : reinterpret_cast<uint8_t*>(tmp.data());
                if (!(bias ? tensor(key,{W},into,part,err) : tensor(key,{W,W},into,part,err))) return false;
                if (c != 'v' && !permuteRowsNeox(tmp.data(), reinterpret_cast<uint16_t*>(dst),
                                                 W, cols, 96, err)) return false;
                dst += part;
            }
            return true;
        }
        bool up = name.find(".ffn_up.") != std::string::npos;
        bool down = name.find(".ffn_down.") != std::string::npos;
        if (bias || name.find(".ln") != std::string::npos)
            return tensor(name, {up ? F : W}, dst, bytes, err);
        return tensor(name, {down ? F : W, up ? F : W}, dst, bytes, err);
    }
};
