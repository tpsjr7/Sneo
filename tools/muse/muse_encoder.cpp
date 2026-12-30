#include "projector.hpp"
#include "vision/encoder.hpp"
#include <cmath>

namespace {
using namespace muse;
vision::ImageEncoder encoder;
thread_local std::string error;
}
extern "C" const char* museStage(const char* path) try {
    MuseProjector projector;
    if (!projector.open(path, error)) return error.c_str();
    vision::Geometry g;
    g.layers = 50;
    g.width = 1536;
    g.ff = 8960;
    g.heads = 16;
    g.proj_hidden = 4096;
    g.text_width = 6656;
    g.eps = projector.eps;
    for (int i = 0; i < g.layers; ++i)
        g.full.push_back((i+1)%4 == 0 || i == g.layers-1);
    if (vision::region_bytes(g) > (1ull<<30)) return "Unsupported Muse BF16 projector";
    if (!encoder.stage(g, projector, error)) return error.c_str();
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
