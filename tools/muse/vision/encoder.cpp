// Adapted from Basalt-Ampere (MIT). See LICENSE in this directory.
#include "encoder.hpp"
#include "kernels.hpp"
#include "../projector.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace muse::vision {


namespace {

constexpr int kPatchRow = 2 * 3 * 14 * 14;
constexpr int kChunk = 2048;                    // rows of a product's chunk
constexpr int kWindow = 32;                      // patches a window side
constexpr uint64_t kCublasWorkspace = 32ull << 20;

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

// a layer's slices in the staged image and in a device layer buffer
struct Slices {
    uint64_t ln1w, ln1b, ln2w, ln2b, qkv, qkv_b, out, out_b, up, up_b, down, down_b, bytes;
};

struct ImageEncoder::Impl {
    Geometry g;
    Slices ls{};
    // the globals' offsets
    uint64_t g_patch = 0, g_pos = 0, g_pre_w = 0, g_pre_b = 0, g_post_w = 0, g_post_b = 0, g_fc1 = 0, g_fc2 = 0, g_proj = 0,
             g_bytes = 0;
    uint8_t* host = nullptr;       // page-locked: globals, then every layer
    uint64_t host_bytes = 0;
    float inv_freq[24] = {};

    uint8_t* base = nullptr;       // the open region
    int region_patches = 0;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;

    struct Region {
        uint8_t *globals, *layer[2];
        float* x;                // [n][W]
        uint8_t* big1;           // q, k, v fp16 [3][n][W]; the patch rows; the shuffled rows; the projection
        uint8_t* big2;           // the attention's rows fp32 [n][W]; the raster embedding; the adapter's products
        float* cbuf;             // [kChunk][max(3W, F)]
        uint16_t* hb;            // [kChunk][max(W, F)] bf16
        uint8_t* rgb;            // two frames
        int32_t* order;          // [n] the window order's raster patches
        int32_t* at;             // [n] each raster patch's place in it
        AttnBlock* blocks;       // window blocks, then frame blocks
        float* inv;              // [24]
        void* ws;
        uint64_t bytes;
        uint64_t big1_bytes, big2_bytes;
    };
    static int max_blocks(int n) { return n / 64 + 2 * (n / (kWindow * kWindow) + 2) + n / kWindow + 64; }
    Region carve(uint8_t* at, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = at ? at + o : nullptr;
            o += align(b);
            return p;
        };
        const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, m = n / 4;
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.x = (float*) take((uint64_t) n * W * 4);
        r.big1_bytes = std::max({(uint64_t) 3 * n * W * 2, (uint64_t) n * kPatchRow * 4, (uint64_t) m * E * 4,
                                 (uint64_t) m * 4 * W * 2});
        r.big1 = take(r.big1_bytes);
        r.big2_bytes = std::max({(uint64_t) n * W * 4, (uint64_t) m * P * 4});
        r.big2 = take(r.big2_bytes);
        const int wide = std::max(3 * W, F);
        r.cbuf = (float*) take((uint64_t) kChunk * wide * 4);
        r.hb = (uint16_t*) take((uint64_t) kChunk * std::max(W, F) * 2);
        r.rgb = take((uint64_t) 2 * n * 14 * 14 * 3);
        r.order = (int32_t*) take((uint64_t) n * 4);
        r.at = (int32_t*) take((uint64_t) n * 4);
        r.blocks = (AttnBlock*) take((uint64_t) 2 * max_blocks(n) * sizeof(AttnBlock));
        r.inv = (float*) take(24 * 4);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }

    ~Impl() {
        drop();
        if (blas) cublasDestroy(blas);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (freed[i]) cudaEventDestroy(freed[i]);
        }
        if (s) cudaStreamDestroy(s);
        if (cs) cudaStreamDestroy(cs);
        if (host) cudaFreeHost(host);
    }
    void drop() {
        if (!base) return;
        if (s) cudaStreamSynchronize(s);
        if (cs) cudaStreamSynchronize(cs);
        cudaFree(base);
        base = nullptr;
        region_patches = 0;
    }
    bool open(int n, std::string& err) {
        if (base && region_patches >= n) return true;
        drop();
        const uint64_t bytes = carve(nullptr, n).bytes;
        if (!base && cudaMalloc((void**) &base, bytes) != cudaSuccess) {
            cudaGetLastError();
            base = nullptr;
            err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB)";
            return false;
        }
        region_patches = n;
        const Region r = carve(base, n);
        return cuda_ok(cudaMemcpyAsync(r.globals, host, g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err) &&
               cuda_ok(cudaMemcpyAsync(r.inv, inv_freq, sizeof inv_freq, cudaMemcpyHostToDevice, s), "the encoder's tables", err) &&
               cuda_ok(cudaStreamSynchronize(s), "the encoder's weights", err);
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;
void ImageEncoder::release() {
    if (!impl_) return;
    impl_->drop();
}

namespace {
struct Want {
    std::string name;
    uint64_t bytes;   // as stored
    uint64_t ImageEncoder::Impl::*at;
    bool widen;
};
}  // namespace

// The globals' offsets in the staged image (the patch embedding, the position table and the norms widened to fp32: the
// pixels and the stream are fp32; the adapter and projection BF16 as stored) and a layer's slices.
static std::vector<Want> lay_out(ImageEncoder::Impl& m) {
    const Geometry& g = m.g;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, G = g.grid;
    using I = ImageEncoder::Impl;
    std::vector<Want> globals = {
        {"v.patch_embd", (uint64_t) W * kPatchRow * 2, &I::g_patch, true},
        {"v.position_embd", (uint64_t) G * G * W * 2, &I::g_pos, true},
        {"v.ln_pre.weight", (uint64_t) W * 2, &I::g_pre_w, true},
        {"v.ln_pre.bias", (uint64_t) W * 2, &I::g_pre_b, true},
        {"v.ln_post.weight", (uint64_t) W * 2, &I::g_post_w, true},
        {"v.ln_post.bias", (uint64_t) W * 2, &I::g_post_b, true},
        {"v.adapter_fc1", (uint64_t) P * 4 * W * 2, &I::g_fc1, false},
        {"v.adapter_fc2", (uint64_t) P * P * 2, &I::g_fc2, false},
        {"v.projection", (uint64_t) E * P * 2, &I::g_proj, false},
    };
    uint64_t o = 0;
    for (Want& w : globals) {
        m.*w.at = o;
        o += align(w.widen ? w.bytes * 2 : w.bytes);
    }
    m.g_bytes = o;
    Slices& ls = m.ls;
    o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    ls.ln1w = slice((uint64_t) W * 4);
    ls.ln1b = slice((uint64_t) W * 4);
    ls.ln2w = slice((uint64_t) W * 4);
    ls.ln2b = slice((uint64_t) W * 4);
    ls.qkv = slice((uint64_t) 3 * W * W * 2);
    ls.qkv_b = slice((uint64_t) 3 * W * 4);
    ls.out = slice((uint64_t) W * W * 2);
    ls.out_b = slice((uint64_t) W * 4);
    ls.up = slice((uint64_t) F * W * 2);
    ls.up_b = slice((uint64_t) F * 4);
    ls.down = slice((uint64_t) W * F * 2);
    ls.down_b = slice((uint64_t) W * 4);
    ls.bytes = o;
    return globals;
}

uint64_t region_bytes(const Geometry& g, int cells) {
    ImageEncoder::Impl m;
    m.g = g;
    lay_out(m);
    return m.carve(nullptr, cells > 0 ? 4 * cells : g.max_patches()).bytes;
}

bool ImageEncoder::stage(const Geometry& g, MuseProjector& source, std::string& err) {
    auto m = std::make_unique<Impl>();
    m->g = g;
    const std::vector<Want> globals = lay_out(*m);
    const Slices& ls = m->ls;
    const int W = g.width, F = g.ff;
    m->host_bytes = m->g_bytes + (uint64_t) g.layers * ls.bytes;
    if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->host_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err))
        return false;
    std::vector<uint16_t> tmp;
    auto read = [&](const std::string& name, uint64_t bytes, uint8_t* dst, bool widen) {
        uint8_t* into = dst;
        if (widen) {
            tmp.resize(bytes / 2);
            into = (uint8_t*) tmp.data();
        }
        if (!source.read(name, into, bytes, err)) return false;
        if (widen) {
            float* f = (float*) dst;
            for (size_t i = 0; i < tmp.size(); ++i) f[i] = bf16f(tmp[i]);
        }
        return true;
    };
    for (const Want& w : globals)
        if (!read(w.name, w.bytes, m->host + (*m).*w.at, w.widen)) return false;
    for (int l = 0; l < g.layers; ++l) {
        uint8_t* b = m->host + m->g_bytes + (uint64_t) l * ls.bytes;
        const std::string p = "v.blk." + std::to_string(l) + ".";
        if (!read(p + "ln1.weight", (uint64_t) W * 2, b + ls.ln1w, true) ||
            !read(p + "ln1.bias", (uint64_t) W * 2, b + ls.ln1b, true) ||
            !read(p + "ln2.weight", (uint64_t) W * 2, b + ls.ln2w, true) ||
            !read(p + "ln2.bias", (uint64_t) W * 2, b + ls.ln2b, true) ||
            !read(p + "attn_qkv.weight", (uint64_t) 3 * W * W * 2, b + ls.qkv, false) ||
            !read(p + "attn_qkv.bias", (uint64_t) 3 * W * 2, b + ls.qkv_b, true) ||
            !read(p + "attn_out.weight", (uint64_t) W * W * 2, b + ls.out, false) ||
            !read(p + "attn_out.bias", (uint64_t) W * 2, b + ls.out_b, true) ||
            !read(p + "ffn_up.weight", (uint64_t) F * W * 2, b + ls.up, false) ||
            !read(p + "ffn_up.bias", (uint64_t) F * 2, b + ls.up_b, true) ||
            !read(p + "ffn_down.weight", (uint64_t) W * F * 2, b + ls.down, false) ||
            !read(p + "ffn_down.bias", (uint64_t) W * 2, b + ls.down_b, true))
            return false;
    }
    // the rotary frequencies as the reference makes them in float: 1 / theta^(2j / 48)
    for (int j = 0; j < 24; ++j) m->inv_freq[j] = 1.0f / std::pow(g.theta, (float) (2 * j) / 48.0f);
    bool ok = cuda_ok(cudaStreamCreateWithFlags(&m->s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&m->cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&m->ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&m->freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&m->blas), "cublasCreate", err);
    if (!ok) return false;
    cublasSetStream(m->blas, m->s);
    cublasSetMathMode(m->blas, CUBLAS_DEFAULT_MATH);
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) {
    if (!impl_) {
        err = "started without --mmproj";
        return false;
    }
    Rgb src;
    if (!decode_image(data, bytes, src, err)) return false;
    const ImagePlan p = plan_image(src.w, src.h, impl_->g.max_image_tokens);
    const Rgb pic = resize_lanczos(src, p.w(), p.h());
    if (!run(pic, nullptr, 1, rows, err)) return false;
    n_rows = p.cells();
    return true;
}

bool ImageEncoder::run(const Rgb& a, const Rgb* b, int pool, std::vector<float>& out, std::string& err, std::vector<float>* shuffled) {
    if (!impl_) {
        err = "started without --mmproj";
        return false;
    }
    Impl& m = *impl_;
    const Geometry& g = m.g;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, H = g.heads;
    const int cell = 28 * pool;
    if (pool < 1 || a.w % cell || a.h % cell || a.w < cell || a.h < cell || (b && (b->w != a.w || b->h != a.h))) {
        err = "a frame of whole " + std::to_string(cell) + "-pixel cells, both frames of one size";
        return false;
    }
    const int gh = a.h / 14, gw = a.w / 14, n = gh * gw, nm = n / (4 * pool * pool);
    if (n > g.max_patches()) {
        err = "a picture past the encoder's largest";
        return false;
    }
    if (!m.open(n, err)) return false;
    const Impl::Region r = m.carve(m.base, m.region_patches);
    cudaStream_t s = m.s;
    bool ok = true;

    // the window order and the attention's blocks: each window's queries over its keys, then each frame's
    std::vector<int32_t> order;
    std::vector<int> wins;
    window_order(gh, gw, kWindow, order, wins);
    std::vector<AttnBlock> tab;
    int at = 0;
    for (int len : wins) {
        for (int q = 0; q < len; q += 64) tab.push_back({at + q, at + std::min(q + 64, len), at, at + len});
        at += len;
    }
    const int n_win = (int) tab.size();
    for (int q = 0; q < n; q += 64) tab.push_back({q, std::min(q + 64, n), 0, n});
    const int n_full = (int) tab.size() - n_win;
    if ((int) tab.size() > 2 * Impl::max_blocks(m.region_patches)) {
        err = "the encoder's attention table";
        return false;
    }
    const size_t frame = (size_t) n * 14 * 14 * 3;
    std::vector<int32_t> place((size_t) n);   // each raster patch's place in the window order
    for (int i = 0; i < n; ++i) place[(size_t) order[(size_t) i]] = i;
    ok = cuda_ok(cudaMemcpyAsync(r.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice, s), "the window order", err) &&
         cuda_ok(cudaMemcpyAsync(r.at, place.data(), place.size() * 4, cudaMemcpyHostToDevice, s), "the window order", err) &&
         cuda_ok(cudaMemcpyAsync(r.blocks, tab.data(), tab.size() * sizeof(AttnBlock), cudaMemcpyHostToDevice, s), "the blocks", err) &&
         cuda_ok(cudaMemcpyAsync(r.rgb, a.px.data(), frame, cudaMemcpyHostToDevice, s), "the picture", err) &&
         (!b || cuda_ok(cudaMemcpyAsync(r.rgb + frame, b->px.data(), frame, cudaMemcpyHostToDevice, s), "the picture", err));
    if (!ok) return false;

    const float one = 1.f, zero = 0.f;
    cublasSetWorkspace(m.blas, r.ws, kCublasWorkspace);
    // Y[rows][outn] = alpha X[rows][in] . Wt[outn][in]^T
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows, int in, int outn, cudaDataType in_t, cudaDataType w_t,
                      float alpha) {
        return ok && blas_ok(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows, in, &alpha, Wt, w_t, in, X, in_t, in,
                                          &zero, Y, CUDA_R_32F, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "an encoder product", err);
    };
    const uint8_t* host_layers = m.host + m.g_bytes;
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int bi = l & 1;
        if (l >= 2) cudaStreamWaitEvent(m.cs, m.freed[bi], 0);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[bi], host_layers + (uint64_t) l * m.ls.bytes, m.ls.bytes, cudaMemcpyHostToDevice,
                                           m.cs), "streaming a layer", err);
        cudaEventRecord(m.ready[bi], m.cs);
    };
    // the copies wait for what the stream queued so far (the region's globals)
    cudaEvent_t start = nullptr;
    ok = ok && cuda_ok(cudaEventCreateWithFlags(&start, cudaEventDisableTiming), "event", err);
    if (ok) {
        cudaEventRecord(start, s);
        cudaStreamWaitEvent(m.cs, start, 0);
    }
    if (ok && g.layers > 0) fetch(0);
    if (ok && g.layers > 1) fetch(1);

    // the patch rows, their embedding (fp32), the position table and ln_pre into window order
    const uint8_t* G0 = r.globals;
    float* rows = (float*) r.big1;
    float* emb = (float*) r.big2;
    if (ok) {
        launch_patch_rows(r.rgb, b ? r.rgb + frame : r.rgb, gw, n, rows, s);
        ok = blas_ok(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, kPatchRow, &one, G0 + m.g_patch, CUDA_R_32F, kPatchRow,
                                  rows, CUDA_R_32F, kPatchRow, &zero, emb, CUDA_R_32F, W, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                     "the patch embedding", err);
    }
    if (ok)
        launch_embed(emb, r.order, (const float*) (G0 + m.g_pos), g.grid, (const float*) (G0 + m.g_pre_w),
                     (const float*) (G0 + m.g_pre_b), r.x, n, W, gh, gw, g.eps, s);

    uint16_t* q = (uint16_t*) r.big1;
    uint16_t* k = q + (size_t) n * W;
    uint16_t* v = k + (size_t) n * W;
    float* att = (float*) r.big2;
    for (int l = 0; ok && l < g.layers; ++l) {
        const int bi = l & 1;
        cudaStreamWaitEvent(s, m.ready[bi], 0);
        const uint8_t* L = r.layer[bi];
        auto F32 = [&](uint64_t off) { return (const float*) (L + off); };
        // attention: q, k, v a chunk of rows at a time, then the window's or frame's attention, then proj
        for (int r0 = 0; r0 < n; r0 += kChunk) {
            const int rc = std::min(kChunk, n - r0);
            launch_ln_bf16(r.x + (size_t) r0 * W, F32(m.ls.ln1w), F32(m.ls.ln1b), rc, W, g.eps, r.hb, s);
            if (!linear(r.hb, L + m.ls.qkv, r.cbuf, rc, W, 3 * W, CUDA_R_16BF, CUDA_R_16BF, 1.f)) break;
            launch_qkv(r.cbuf, F32(m.ls.qkv_b), r.order, r.inv, gw, r0, rc, n, H, q, k, v, s);
        }
        if (g.full[(size_t) l]) launch_attention(q, k, v, r.blocks + n_win, n_full, n, H, att, s);
        else launch_attention(q, k, v, r.blocks, n_win, n, H, att, s);
        for (int r0 = 0; r0 < n; r0 += kChunk) {
            const int rc = std::min(kChunk, n - r0);
            to_bf16(att + (size_t) r0 * W, r.hb, (int64_t) rc * W, s);
            if (!linear(r.hb, L + m.ls.out, r.cbuf, rc, W, W, CUDA_R_16BF, CUDA_R_16BF, 1.f)) break;
            launch_bias_residual(r.x + (size_t) r0 * W, r.cbuf, F32(m.ls.out_b), rc, W, s);
        }
        for (int r0 = 0; ok && r0 < n; r0 += kChunk) {
            const int rc = std::min(kChunk, n - r0);
            launch_ln_bf16(r.x + (size_t) r0 * W, F32(m.ls.ln2w), F32(m.ls.ln2b), rc, W, g.eps, r.hb, s);
            if (!linear(r.hb, L + m.ls.up, r.cbuf, rc, W, F, CUDA_R_16BF, CUDA_R_16BF, 1.f)) break;
            launch_gelu_bf16(r.cbuf, r.hb, (int64_t) rc * F, s, F32(m.ls.up_b), F);
            if (!linear(r.hb, L + m.ls.down, r.cbuf, rc, F, W, CUDA_R_16BF, CUDA_R_16BF, 1.f)) break;
            launch_bias_residual(r.x + (size_t) r0 * W, r.cbuf, F32(m.ls.down_b), rc, W, s);
        }
        cudaEventRecord(m.freed[bi], s);
        if (ok && l + 2 < g.layers) fetch(l + 2);
    }
    if (ok) {
        // ln_post, the pool x pool average and the 2 x 2 shuffle (raster order again), then gelu(fc2(gelu(fc1 x))), the
        // projection, its RMS norm
        uint16_t* sh = (uint16_t*) r.big1;
        launch_post_pool_shuffle(r.x, r.at, (const float*) (G0 + m.g_post_w), (const float*) (G0 + m.g_post_b), gh, gw, pool, W,
                                 g.eps, sh, s);
        if (shuffled) {
            std::vector<uint16_t> hb((size_t) nm * 4 * W);
            ok = ok && cuda_ok(cudaMemcpyAsync(hb.data(), sh, hb.size() * 2, cudaMemcpyDeviceToHost, s), "the shuffled rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the shuffled rows", err);
            shuffled->resize(hb.size());
            for (size_t i = 0; i < hb.size(); ++i) {
                const uint32_t u = (uint32_t) hb[i] << 16;
                std::memcpy(&(*shuffled)[i], &u, 4);
            }
        }
        float* a1 = (float*) r.big2;
        uint16_t* h1 = (uint16_t*) r.x;
        linear(sh, G0 + m.g_fc1, a1, nm, 4 * W, P, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_gelu_bf16(a1, h1, (int64_t) nm * P, s);
        linear(h1, G0 + m.g_fc2, a1, nm, P, P, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_gelu_bf16(a1, h1, (int64_t) nm * P, s);
        float* y = (float*) r.big1;
        linear(h1, G0 + m.g_proj, y, nm, P, E, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_rms(y, nm, E, g.text_eps, s);
        out.resize((size_t) nm * E);
        ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err);
    }
    ok = cuda_ok(cudaStreamSynchronize(s), "the encoder", err) && ok;
    cudaStreamSynchronize(m.cs);
    if (start) cudaEventDestroy(start);
    if (ok) ok = cuda_ok(cudaGetLastError(), "the encoder's kernels", err);
    return ok;
}

}  // namespace muse::vision
