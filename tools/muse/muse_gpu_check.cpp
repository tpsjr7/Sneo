// All device allocations belong to this short-lived process. No model or server is loaded.
#include <algorithm>
#include <cstring>
#include "cuda.h"
#include <random>
#include <numeric>
#include <stdexcept>
#include <cmath>

static std::string section(const std::string &file, const std::string &start,
                           const std::string &stop = "\n}\n", const std::string &through = "") {
    std::ifstream in(file);
    if (!in)
        throw std::runtime_error("Cannot read " + file);
    std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    auto first = source.find(start);
    if (first == std::string::npos)
        throw std::runtime_error("Kernel source changed near " + start);
    auto body = source.find(through, first + start.size());
    if (body == std::string::npos)
        throw std::runtime_error("Missing " + through);
    auto last = source.find(stop, body + through.size());
    if (last == std::string::npos)
        throw std::runtime_error("Missing end of " + start);
    return source.substr(first, last + stop.size() - first) + "\n";
}

static void check(int e) {
    if (e)
        throw std::runtime_error("CUDA " + std::to_string(e));
}
static uint64_t allocBytes(size_t n) {
    uint64_t p = 0;
    check(cudaLink().alloc(&p, n));
    check(cudaLink().memset(p, 0, n));
    return p;
}
int main(int argc, char **argv) try {
    if (argc != 2 || !useCuda())
        return 2;
    auto &cu = cudaLink();
    char bus[32] = {};
    check(cu.busId(bus, 32, cu.device));
    size_t freeMem, total;
    check(cu.info(&freeMem, &total));
    std::cout << "device " << bus << " SM " << cu.major << cu.minor << " available " << (freeMem >> 20)
              << " MiB\n";
    if (cu.count != 1 || cu.major != 8 || cu.minor != 6 || freeMem < (1024ull << 20))
        return 3;
    std::string dir = argv[1], ms = dir + "/muse.h", ks = dir + "/kernels.h";
    // Extract the two real kernels and their dependencies. Include an in-memory
    // control for the shared page calculation if the original expression exists.
    const std::string look = "extern \"C\" __global__ void __launch_bounds__(256) museLook(";
    std::string code = "#define MUSEBITS 8\n" +
                       section(ks, "typedef unsigned char u8;", "typedef unsigned long long u64;") +
                       section(ks, "__device__ __forceinline__ float half(u16 bits)") +
                       section(dir + "/losas.h", "__device__ float museSum(float x)") +
                       section(ms, "__device__ __forceinline__ u32 museHalves(", "\n}\n", look) +
                       section(ms, "struct MuseBid {", "    return ahead;\n}") +
                       section(ms, "extern \"C\" __global__ void __launch_bounds__(512) museTop(");
    std::vector<std::string> kernels{"museLook"};
    auto control = section(ms, look);
    const std::string expr = "depths?depths[first]:first";
    auto pageStart = control.find(expr);
    if (pageStart != std::string::npos) {
        control.replace(pageStart, expr.size(), "depths?0:first");
        control.replace(control.find("museLook("), 9, "testLook(");
        code += control;
        kernels.emplace_back("testLook");
    }
    KernelModule mod;
    if (!buildModule(code, mod)) {
        std::cerr << mod.log << "\n";
        return 4;
    }
    int rows = 16, span = 4096, window = 2048, base = 2109, parts = 12;
    int depths[] = {0, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 2, 2, 1, 1};
    int parents[] = {-1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 1, 1, 0, 0};
    unsigned masks[16] = {};
    for (int i = 0; i < rows; i++)
        masks[i] = (i ? masks[parents[i]] : 0u) | (1u << i);
    uint64_t q = allocBytes(rows * 32 * 128 * 4), cache = allocBytes(span * 4 * 136), pos = allocBytes(4),
             d = allocBytes(sizeof(depths)), mask = allocBytes(sizeof(masks));
    uint64_t sums = allocBytes(parts * rows * 32 * 128 * 4), tops = allocBytes(parts * rows * 32 * 8);
    check(cu.copyUp(d, depths, sizeof(depths)));
    check(cu.copyUp(mask, masks, sizeof(masks)));
    unsigned char v[136] = {};
    for (int j = 0; j < 128; j++)
        v[j] = 1;
    for (int j = 0; j < 4; j++)
        v[129 + 2 * j] = 0x3c;
    for (int g = 2; g < 4; g++)
        check(cu.copyUp(cache + (63 * 4 + g) * 136, v, sizeof(v)));
    void *args[] = {&q, &cache, &pos, &d, &mask, &sums, &tops, &rows, &span, &window};
    // Every row should see the entire 2,048-token sliding window. A unit
    // value at position 63 tells us which history page the kernel used.
    int failedChecks = 0;
    for (const auto &key : kernels) {
        int mismatches = 0;
        for (base = 2048; base < 2112; base++) {
            check(cu.copyUp(pos, &base, 4));
            check(cu.launch(kernelFunction(mod, key.c_str()), parts, 2, 2, 256, 1, 1, 0, nullptr, args,
                            nullptr));
            check(cu.sync());
            std::vector<float> t(parts * rows * 32 * 2);
            check(cu.copyDown(t.data(), tops, t.size() * 4));
            for (int row = 0; row < rows; row++) {
                float mass = 0, weighted = 0;
                for (int p = 0; p < parts; p++) {
                    size_t j = (p * rows + row) * 32;
                    if (t[2 * j] != 0.f)
                        continue;
                    mass += t[j * 2 + 1];
                    if (base == 2109 && (row == 1 || row == 8 || row == 9)) {
                        float y;
                        check(cu.copyDown(&y, sums + j * 128 * 4, 4));
                        weighted += y;
                    }
                }
                if (base == 2109 && (row == 1 || row == 8 || row == 9))
                    std::cout << key << " base " << base << " row " << row << " depth " << depths[row]
                              << " attention count " << mass << " marker " << weighted / mass << "\n";
                if (mass != 2048)
                    mismatches++;
            }
        }
        failedChecks += mismatches;
        std::cout << key << " wrong counts " << mismatches << " / 1024 first head\n";
    }
    // Compare exact CPU top-64 against shuffled and lane-concentrated rows.
    int vocab = 202048, keep = 64, n = 32;
    float scale = 1, cap = 30;
    uint64_t input = allocBytes(vocab * n * 4), out = allocBytes(n * 2 * keep * 4);
    void *topArgs[] = {&input, &vocab, &keep, &scale, &cap, &out};
    std::mt19937 rand(57);
    std::vector<float> scores(n * vocab);
    for (int r = 0; r < n; r++) {
        for (int j = 0; j < vocab; j++)
            scores[r * vocab + j] = float(j) / vocab;
        if (r + 1 < n)
            std::shuffle(scores.begin() + r * vocab, scores.begin() + (r + 1) * vocab, rand);
        else
            for (int j = 0; j < vocab; j++)
                if (j % 512 < 63)
                    scores[r * vocab + j] += 2;
    }
    check(cu.copyUp(input, scores.data(), scores.size() * 4));
    check(cu.launch(kernelFunction(mod, "museTop"), n, 1, 1, 512, 1, 1, 0, nullptr, topArgs, nullptr));
    check(cu.sync());
    std::vector<float> top(n * keep * 2);
    check(cu.copyDown(top.data(), out, top.size() * 4));
    int errors = 0;
    for (int r = 0; r < n; r++) {
        std::vector<int> sort(vocab);
        std::iota(sort.begin(), sort.end(), 0);
        std::partial_sort(sort.begin(), sort.begin() + keep, sort.end(),
                          [&](int a, int b) { return scores[r * vocab + a] > scores[r * vocab + b]; });
        int bad = 0, first = -1;
        for (int j = 0; j < keep; j++) {
            int id;
            memcpy(&id, &top[r * 2 * keep + keep + j], 4);
            if (!j)
                first = id;
            bad += id != sort[j];
        }
        failedChecks += bad;
        if (r + 1 < n)
            errors += bad;
        else
            std::cout << "museTop concentrated by lane: wrong " << bad << "/64, best " << first
                      << " expected " << sort.front() << "\n";
    }
    std::cout << "museTop shuffled rows: " << errors << " differences / " << (n - 1) * keep << " ids\n";
    return failedChecks ? 5 : 0;
} catch (std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
}
