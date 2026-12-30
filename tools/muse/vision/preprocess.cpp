// Adapted from Basalt-Ampere (MIT). See LICENSE in this directory.
#include "vision.hpp"


#include <algorithm>
#include <cmath>
#include <cstdio>

namespace muse::vision {

namespace {

// CPython's hash of a 2-tuple of small non-negative ints (Objects/tupleobject.c, the xxHash-style mix of 3.8 on).
uint64_t tuple_hash(int64_t a, int64_t b) {
    const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
    uint64_t acc = P5;
    for (const uint64_t lane : {(uint64_t) a, (uint64_t) b}) {
        acc += lane * P2;
        acc = (acc << 31) | (acc >> 33);
        acc *= P1;
    }
    acc += 2ull ^ (P5 ^ 3527539ull);
    if (acc == ~0ull) acc = 1546275796ull;
    return acc;
}

struct Cand {
    int h = 0, w = 0;
};

// set(product([fh, ch], [fw, cw])) in Python's iteration order: a set of up to four entries keeps its first table of 8
// slots, each entry at hash & 7 or, taken, the perturbed probe sequence of Objects/setobject.c.
std::vector<Cand> python_set(const std::vector<Cand>& items) {
    Cand slot[8];
    bool used[8] = {};
    for (const Cand& c : items) {
        const uint64_t hash = tuple_hash(c.h, c.w);
        uint64_t perturb = hash, i = hash & 7;
        while (true) {
            if (!used[i]) {
                used[i] = true;
                slot[i] = c;
                break;
            }
            if (slot[i].h == c.h && slot[i].w == c.w) break;   // already there
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & 7;
        }
    }
    std::vector<Cand> out;
    for (int i = 0; i < 8; ++i)
        if (used[i]) out.push_back(slot[i]);
    return out;
}

double sinc(double x) {
    if (x == 0.0) return 1.0;
    x *= 3.14159265358979323846;
    return std::sin(x) / x;
}

double lanczos(double x) { return (-3.0 <= x && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

// One axis of the antialiased resize (aten's _compute_index_ranges_weights and Pillow's precompute_coeffs: the same Lanczos
// weights), the weights then rounded to int16 at the largest precision whose doubled largest weight stays below 2^15
// (torchvision) or to 22 bits (Pillow's normalize_coeffs_8bpc).
struct Axis {
    std::vector<int> start, size;
    std::vector<int32_t> w;      // [out][taps]: int16 values (torchvision) or Pillow's 22-bit ones
    int taps = 0;
    unsigned precision = 0;
};

Axis axis(int in, int out, Lanczos kind) {
    Axis a;
    const double scale = (double) in / (double) out;
    const double support = scale >= 1.0 ? 3.0 * scale : 3.0;
    const double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    a.taps = (int) std::ceil(support) * 2 + 1;
    std::vector<double> wd((size_t) out * a.taps, 0.0);
    a.start.resize(out);
    a.size.resize(out);
    double wmax = 0.0;
    for (int i = 0; i < out; ++i) {
        const double c = scale * (i + 0.5);
        const int xmin = std::max((int) (c - support + 0.5), 0);
        const int xmax = std::min((int) (c + support + 0.5), in);
        const int n = std::min(xmax - xmin, a.taps);
        double total = 0.0;
        double* w = &wd[(size_t) i * a.taps];
        for (int j = 0; j < n; ++j) {
            w[j] = lanczos((j + xmin - c + 0.5) * inv);
            total += w[j];
        }
        for (int j = 0; j < n; ++j) {
            if (total != 0.0) w[j] /= total;
            wmax = std::max(wmax, w[j]);
        }
        a.start[i] = xmin;
        a.size[i] = n;
    }
    if (kind == Lanczos::Pillow) a.precision = 22;   // Pillow's PRECISION_BITS (32 - 8 - 2), int32 weights
    else
        for (a.precision = 0; a.precision < 22; ++a.precision)
            if ((int) (0.5 + wmax * (double) (1 << (a.precision + 1))) >= (1 << 15)) break;
    a.w.resize(wd.size());
    const double one = (double) (1u << a.precision);
    for (size_t i = 0; i < wd.size(); ++i) a.w[i] = (int32_t) (wd[i] < 0 ? -0.5 + wd[i] * one : 0.5 + wd[i] * one);
    return a;
}

uint8_t clip8(int64_t v, unsigned precision) {
    v >>= precision;
    return (uint8_t) std::clamp<int64_t>(v, 0, 255);
}

}  // namespace

ImagePlan plan_image(int w, int h, int max_cells, int cell_px) {
    const double cell = cell_px;
    double ih = h / cell, iw = w / cell;
    const double ratio = ih > 0 ? iw / ih : 1.0;
    if (ih * iw > max_cells) {
        ih = std::pow(max_cells / ratio, 0.5);
        iw = ih * ratio;
    }
    const int fh = (int) std::floor(ih), ch = (int) std::ceil(ih), fw = (int) std::floor(iw), cw = (int) std::ceil(iw);
    std::vector<Cand> all = python_set({{fh, fw}, {fh, cw}, {ch, fw}, {ch, cw}}), ok;
    for (const Cand& c : all)
        if (c.h >= 1 && c.w >= 1 && (int64_t) c.h * c.w <= max_cells) ok.push_back(c);
    if (ok.empty()) ok.push_back({std::max(1, (int) std::nearbyint(ih)), std::max(1, (int) std::nearbyint(iw))});
    const double want = (double) h / (double) w;
    const Cand* best = &ok[0];
    double bd = std::fabs((double) best->h / best->w - want);
    for (const Cand& c : ok) {   // min() keeps the first of equal keys
        const double d = std::fabs((double) c.h / c.w - want);
        if (d < bd) {
            bd = d;
            best = &c;
        }
    }
    ImagePlan p;
    p.rows = best->h;
    p.cols = best->w;
    return p;
}


void composite_white(Rgb& img, const std::vector<uint8_t>& alpha) {
    if (alpha.empty()) return;
    // Pillow's ImagingAlphaComposite over an opaque white destination: coef1 = a * 128, coef2 = (255 - a) * 128
    for (size_t i = 0; i < alpha.size(); ++i) {
        const uint32_t a = alpha[i];
        if (a == 0) {
            img.px[i * 3] = img.px[i * 3 + 1] = img.px[i * 3 + 2] = 255;
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            const uint32_t t = ((uint32_t) img.px[i * 3 + c] * a * 128u + 255u * (255u - a) * 128u) + (0x80u << 7);
            img.px[i * 3 + c] = (uint8_t) (((((t >> 8) + t) >> 8)) >> 7);
        }
    }
}

Rgb resize_lanczos(const Rgb& src, int ow, int oh, Lanczos kind) {
    if (ow == src.w && oh == src.h) return src;
    Rgb cur = src;
    if (ow != src.w) {   // the width first, every source row
        const Axis ax = axis(src.w, ow, kind);
        Rgb t;
        t.w = ow;
        t.h = src.h;
        t.px.resize((size_t) ow * src.h * 3);
        for (int y = 0; y < src.h; ++y)
            for (int x = 0; x < ow; ++x)
                for (int c = 0; c < 3; ++c) {
                    int64_t s = (int64_t) 1 << (ax.precision - 1);
                    const int32_t* w = &ax.w[(size_t) x * ax.taps];
                    for (int k = 0; k < ax.size[x]; ++k) s += (int64_t) src.px[((size_t) y * src.w + ax.start[x] + k) * 3 + c] * w[k];
                    t.px[((size_t) y * ow + x) * 3 + c] = clip8(s, ax.precision);
                }
        cur = std::move(t);
    }
    if (oh != cur.h) {
        const Axis ax = axis(cur.h, oh, kind);
        Rgb t;
        t.w = cur.w;
        t.h = oh;
        t.px.resize((size_t) cur.w * oh * 3);
        for (int y = 0; y < oh; ++y) {
            const int32_t* w = &ax.w[(size_t) y * ax.taps];
            for (int x = 0; x < cur.w; ++x)
                for (int c = 0; c < 3; ++c) {
                    int64_t s = (int64_t) 1 << (ax.precision - 1);
                    for (int k = 0; k < ax.size[y]; ++k) s += (int64_t) cur.px[((size_t) (ax.start[y] + k) * cur.w + x) * 3 + c] * w[k];
                    t.px[((size_t) y * cur.w + x) * 3 + c] = clip8(s, ax.precision);
                }
        }
        cur = std::move(t);
    }
    return cur;
}

void window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows) {
    order.clear();
    windows.clear();
    const int nh = (gh + window - gh % window) / window, nw = (gw + window - gw % window) / window;   // the reference pads a
    for (int wy = 0; wy < nh; ++wy)                                                                   // whole extra window
        for (int wx = 0; wx < nw; ++wx) {
            int count = 0;
            for (int y = wy * window; y < std::min(gh, (wy + 1) * window); ++y)
                for (int x = wx * window; x < std::min(gw, (wx + 1) * window); ++x) {
                    order.push_back(y * gw + x);
                    ++count;
                }
            if (count) windows.push_back(count);
        }
}

}  // namespace muse::vision
