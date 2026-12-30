#pragma once
#include "vision.hpp"
#include <memory>

class MuseProjector;
namespace muse::vision {
bool decode_image(const uint8_t*, size_t, Rgb&, std::string&);
uint64_t region_bytes(const Geometry&, int cells = 0);
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    struct Impl;
    bool stage(const Geometry&, MuseProjector&, std::string&);
    bool encode(const uint8_t*, size_t, std::vector<float>&, int&, std::string&);
    bool run(const Rgb&, const Rgb*, int, std::vector<float>&, std::string&, std::vector<float>* shuffled = nullptr);
    void release();
private:
    std::unique_ptr<Impl> impl_;
};
}
