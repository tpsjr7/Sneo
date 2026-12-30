#include "basalt/platform/file.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/encoder.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

// Compiled separately with C++20. No STL objects cross the boundary.
namespace {
using namespace basalt::models::museglimmer;
vision::ImageEncoder encoder;
thread_local std::string error;
struct File {
    int fd;
    ~File(){ if(fd >= 0) basalt::platform::close_fd(fd); }
};
}
extern "C" const char* museStage(const char* path) try {
    auto& blas = basalt::platform::cublas_library();
    if (!blas.loaded) { error = blas.problem; return error.c_str(); }
    Pack pack;
    vision::Geometry g;
    if (!open_pack(path, pack, error)) return error.c_str();
    auto meta = pack.file.meta().get("gguf_kv");
    if (!meta || !read_geometry(*meta, pack.geo.n_embd, pack.geo.rms_eps, g, error))
        return "Missing or invalid vision geometry";
    if (!g.bf16 || g.text_width != 6656 || g.text_eps != 1e-5f || g.patch != 14 ||
        g.merge != 2 || g.max_image_tokens != 4096 || vision::region_bytes(g) > (1ull<<30))
        return "Unsupported Muse BF16 projector";
    File file{basalt::platform::open_fd_utf8(path)};
    if (file.fd < 0) return "Cannot open vision pack";
    if (!encoder.stage(g, file.fd, [&](const std::string& name, int& type, uint64_t& off, uint64_t& size){
        if (name.rfind("v.",0)) return false;
        auto t=pack.find(name);
        if (!t) return false;
        type=t->type; off=t->offset; size=t->bytes;
        return true;
    }, error)) return error.c_str();
    // Exercise the GPU and cuBLAS before reporting ready.
    vision::Rgb rgb;
    rgb.w = rgb.h = 224;
    rgb.px.assign(224*224*3, 128);
    std::vector<float> rows;
    bool ok=encoder.run(rgb,nullptr,1,rows,error);
    encoder.release();
    if (!ok) return error.c_str();
    if (rows.size()!=64*6656) return "Unexpected Muse projector shape";
    for (float x:rows) if (!std::isfinite(x)) return "Invalid Muse projector output";
    return nullptr;
} catch (...) { return "Vision initialization failed"; }

extern "C" const char* museEncode(const char* bytes, size_t len, void* target,
                                  void (*save)(void*, const float*, int)) try {
    int count=0;
    std::vector<float> rows;
    if (!encoder.encode(reinterpret_cast<const uint8_t*>(bytes),len,rows,count,error))
        return error.c_str();
    if (count<1 || count>4096 || rows.size()!=size_t(count)*6656)
        return "Invalid Muse row count";
    for (float x:rows) if (!std::isfinite(x)) return "Non-finite image embeddings";
    save(target,rows.data(),count);
    return nullptr;
} catch (...) { return "Image encode failed"; }
extern "C" void museRelease(){encoder.release();}
