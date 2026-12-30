// Adapted from Basalt-Ampere (MIT). See LICENSE in this directory.
#pragma once


#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace muse::vision {

// Muse Glimmer BF16 image tower.
struct Geometry {
    int layers = 0, width = 0, ff = 0, heads = 0, patch = 14, merge = 2, temporal = 2, grid = 32, proj_hidden = 0;
    int text_width = 0;
    float eps = 1e-5f, theta = 1e4f, text_eps = 1e-5f;
    std::vector<bool> full;          ///< per layer: full attention over the frame (else 32 x 32-patch windows)
    int max_image_tokens = 4096;
    int head_dim() const { return heads ? width / heads : 0; }
    int max_patches() const { return max_image_tokens * merge * merge; }
};


/// A picture or video frame as the encoder reads it: `rows` x `cols` cells (of 2 x 2 patches for a picture, of 2 pool x 2 pool
/// patches for a video frame), each one row into the text.
struct ImagePlan {
    int rows = 0, cols = 0;
    int w(int cell = 28) const { return cols * cell; }
    int h(int cell = 28) const { return rows * cell; }
    int cells() const { return rows * cols; }
    int patches() const { return cells() * 4; }
};

/// smart_resize (transformers' and vLLM's) for a w x h picture, cells of `cell` pixels and at most `max_cells` of them, its
/// ties settled as Python's set order settles them.
ImagePlan plan_image(int w, int h, int max_cells, int cell = 28);

struct Rgb {
    int w = 0, h = 0;
    std::vector<uint8_t> px;   ///< interleaved, w * h * 3
};

/// The picture over white where `alpha` (w * h values, or empty) is below 255, as Pillow's alpha_composite computes it.
void composite_white(Rgb& img, const std::vector<uint8_t>& alpha);

/// The two LANCZOS resizes the release's runtimes use (antialiased, uint8, the width first): torchvision's CPU kernel (int16
/// weights at the largest precision that fits), which transformers' image processor runs, and Pillow's (Image.resize, 22-bit
/// weights), which vLLM's port runs on video frames.
enum class Lanczos { Torchvision, Pillow };

/// The LANCZOS resize of `src` to ow x oh; the same picture when the size is its own.
Rgb resize_lanczos(const Rgb& src, int ow, int oh, Lanczos kind = Lanczos::Torchvision);

/// The window order of a gh x gw frame (the reference's get_vision_window_index for 32 x 32-patch windows): order[i] is the
/// raster index of the i-th row, `windows` each window's row count (empty windows dropped).
void window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows);
}  // namespace muse::vision
