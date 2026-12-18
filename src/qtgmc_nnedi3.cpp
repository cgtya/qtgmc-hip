#include "qtgmc_nnedi3.hpp"
#include "qtgmc_gpu_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace qtgmc {

namespace {

static constexpr size_t EXPECTED_NNEDI3_FLOATS = 3393732;
static constexpr size_t EXPECTED_NNEDI3_BYTES  = EXPECTED_NNEDI3_FLOATS * sizeof(float);
static_assert(EXPECTED_NNEDI3_BYTES == NNEDI3_WEIGHTS_BYTES, "nnedi3_weights.bin size mismatch");

static constexpr int XDIA_TABLE[7] = { 8, 16, 32, 48, 8, 16, 32 };
static constexpr int YDIA_TABLE[7] = { 6,  6,  6,  6, 4,  4,  4 };
static constexpr int NNS_TABLE[5]  = { 16, 32, 64, 128, 256 };

double mean_f32(const float* buf, size_t n) {
    return std::accumulate(buf, buf + n, 0.0) / static_cast<double>(n);
}

} // namespace

// ============================================================================
// Nnedi3Workspace
// ============================================================================
void Nnedi3Workspace::alloc(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Nnedi3Workspace::alloc requires positive width and height");
    }
    free();
    uint64_t cap64 = static_cast<uint64_t>(width) * static_cast<uint64_t>((height + 1) / 2);
    if (cap64 == 0) cap64 = 1;
    if (cap64 > UINT32_MAX) {
        throw std::overflow_error("Nnedi3Workspace capacity exceeds uint32_t");
    }
    capacity = static_cast<uint32_t>(cap64);
    try {
        HIP_CHECK(hipMalloc(&d_coords, static_cast<size_t>(capacity) * sizeof(uint32_t)));
        HIP_CHECK(hipMalloc(&d_count, sizeof(uint32_t)));
    } catch (...) {
        free();
        throw;
    }
}

void Nnedi3Workspace::free() {
    if (d_coords) { (void)hipFree(d_coords); d_coords = nullptr; }
    if (d_count)  { (void)hipFree(d_count);  d_count  = nullptr; }
    capacity = 0;
}

// ============================================================================
// Nnedi3GpuWeights (bit-accurate znedi3 binary layout & subtract_mean)
// ============================================================================
void Nnedi3GpuWeights::load(const std::string& path, int nsize_idx, int nns_idx, int qual_val,
                            int etype_val, int pscrn_val) {
    if (nsize_idx < 0 || nsize_idx > 6) throw std::invalid_argument("NNEDI3 nsize out of range 0..6");
    if (nns_idx < 0 || nns_idx > 4)     throw std::invalid_argument("NNEDI3 nns out of range 0..4");
    if (etype_val < 0 || etype_val > 1) throw std::invalid_argument("NNEDI3 etype out of range 0..1");
    if (pscrn_val < 0 || pscrn_val > 4) throw std::invalid_argument("NNEDI3 pscrn out of range 0..4");
    qual_val = (qual_val >= 2) ? 2 : 1;

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open NNEDI3 weights file: " + path);
    }
    const std::streamoff raw_size = file.tellg();
    if (raw_size < 0 || static_cast<size_t>(raw_size) != EXPECTED_NNEDI3_BYTES) {
        throw std::runtime_error("Invalid nnedi3_weights.bin size: got " +
                                 std::to_string(raw_size) + ", expected " +
                                 std::to_string(EXPECTED_NNEDI3_BYTES));
    }
    const size_t file_size = static_cast<size_t>(raw_size);
    file.seekg(0, std::ios::beg);

    std::vector<float> raw(EXPECTED_NNEDI3_FLOATS);
    file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(file_size));
    if (!file) {
        throw std::runtime_error("Failed to read NNEDI3 weights file: " + path);
    }

    free();
    nsize       = nsize_idx;
    nns         = nns_idx;
    qual        = qual_val;
    etype       = etype_val;
    pscrn       = pscrn_val;
    xdia        = XDIA_TABLE[nsize];
    ydia        = YDIA_TABLE[nsize];
    num_neurons = NNS_TABLE[nns];

    try {

    // Exact nnedi3_weights.bin layout (verified against znedi3/znedi3/weights.cpp):
    //   [0 .. 252)                : Old prescreener (4*48 + 4 + 4*4 + 4 + 4*8 + 4 = 252)
    //   [252 .. 1092)             : New prescreener x 3 levels (each 4*64 + 4 + 4*4 + 4 = 280, shuffled)
    //   [1092 .. 1092 + 1696320)  : ABS models (etype=0)
    //   [1697412 .. 3393732)      : MSE models (etype=1)
    // Inside each etype, for i=0..4 (nns), j=0..6 (nsize):
    //   Qual 1: softmax_w[nns*asize], elliott_w[nns*asize], softmax_b[nns], elliott_b[nns]
    //   Qual 2: softmax_w[nns*asize], elliott_w[nns*asize], softmax_b[nns], elliott_b[nns]
    constexpr size_t DIMS0_OLD = 4 * 48 + 4 + 4 * 4 + 4 + 4 * 8 + 4; // 252
    constexpr size_t DIMS0_NEW = 4 * 64 + 4 + 4 * 4 + 4;             // 280
    constexpr double PIXEL_HALF = 127.5; // Pipeline stores all planes normalized to [0, 255] float

    // 1. Preprocess & upload selected Prescreener weights (matching znedi3 subtract_mean)
    if (pscrn == 1) {
        // Old prescreener: 4*48 + 4 + 4*4 + 4 + 4*8 + 4 = 252 floats
        std::vector<float> p_old(raw.begin(), raw.begin() + DIMS0_OLD);
        for (int n = 0; n < 4; ++n) {
            float* l0 = p_old.data() + n * 48;
            double m = mean_f32(l0, 48);
            for (int k = 0; k < 48; ++k) {
                l0[k] = static_cast<float>((static_cast<double>(l0[k]) - m) / PIXEL_HALF);
            }
        }
        HIP_CHECK(hipMalloc(&d_prescreen, DIMS0_OLD * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_prescreen, p_old.data(), DIMS0_OLD * sizeof(float), hipMemcpyHostToDevice));
    } else if (pscrn >= 2) {
        // New prescreener level = pscrn - 2 (0, 1, or 2): de-shuffle to row-major + subtract_mean
        const int level = pscrn - 2;
        const float* src_p = raw.data() + DIMS0_OLD + static_cast<size_t>(level) * DIMS0_NEW;
        const float* l0_shuf = src_p;
        const float* b0_src  = src_p + 4 * 64;
        const float* l1_shuf = src_p + 4 * 64 + 4;
        const float* b1_src  = src_p + 4 * 64 + 4 + 4 * 4;

        std::vector<float> p_new(DIMS0_NEW);
        float* l0_dst = p_new.data();
        float* b0_dst = p_new.data() + 4 * 64;
        float* l1_dst = p_new.data() + 4 * 64 + 4;
        float* b1_dst = p_new.data() + 4 * 64 + 4 + 4 * 4;

        for (int n = 0; n < 4; ++n) {
            for (int k = 0; k < 64; ++k) {
                l0_dst[n * 64 + k] = l0_shuf[(k / 8) * 32 + n * 8 + (k % 8)];
            }
            double m = mean_f32(l0_dst + n * 64, 64);
            for (int k = 0; k < 64; ++k) {
                l0_dst[n * 64 + k] = static_cast<float>((static_cast<double>(l0_dst[n * 64 + k]) - m) / PIXEL_HALF);
            }
            b0_dst[n] = b0_src[n];

            for (int k = 0; k < 4; ++k) {
                l1_dst[n * 4 + k] = l1_shuf[k * 4 + n];
            }
            b1_dst[n] = b1_src[n];
        }

        HIP_CHECK(hipMalloc(&d_prescreen, DIMS0_NEW * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_prescreen, p_new.data(), DIMS0_NEW * sizeof(float), hipMemcpyHostToDevice));
    }

    // 2. Locate exact (etype, nns, nsize) predictor model
    size_t etype_stride = 0;
    size_t model_offset = 0;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 7; ++j) {
            const size_t fsz = static_cast<size_t>(XDIA_TABLE[j]) * static_cast<size_t>(YDIA_TABLE[j]);
            const size_t per_qual = static_cast<size_t>(NNS_TABLE[i]) * 2 * (fsz + 1);
            const size_t pair_sz  = per_qual * 2; // Qual 1 + Qual 2 stored consecutively!
            if (i == nns && j == nsize) {
                model_offset = etype_stride;
            }
            etype_stride += pair_sz;
        }
    }

    const size_t asize    = static_cast<size_t>(xdia) * static_cast<size_t>(ydia);
    const size_t nns_u    = static_cast<size_t>(num_neurons);
    const size_t per_qual = nns_u * 2 * (asize + 1);
    const size_t base_off = DIMS0_OLD + 3 * DIMS0_NEW +
                            static_cast<size_t>(etype) * etype_stride + model_offset;

    for (int q = 0; q < qual; ++q) {
        const float* q_ptr = raw.data() + base_off + static_cast<size_t>(q) * per_qual;
        std::vector<float> soft_w(q_ptr, q_ptr + nns_u * asize);
        std::vector<float> elli_w(q_ptr + nns_u * asize, q_ptr + 2 * nns_u * asize);
        std::vector<float> soft_b(q_ptr + 2 * nns_u * asize, q_ptr + 2 * nns_u * asize + nns_u);
        std::vector<float> elli_b(q_ptr + 2 * nns_u * asize + nns_u, q_ptr + per_qual);

        // Apply exact znedi3 subtract_mean preprocessing (znedi3/znedi3/weights.cpp:87-142):
        //   - Removes per-neuron mean from every softmax & elliott filter (eliminates x - mean at runtime)
        //   - Removes pointwise average filter & bias from softmax (centers logits around 0, prevents exp overflow)
        std::vector<double> soft_means(nns_u, 0.0);
        std::vector<double> elli_means(nns_u, 0.0);
        std::vector<double> mean_filter(asize, 0.0);

        for (size_t nn = 0; nn < nns_u; ++nn) {
            soft_means[nn] = mean_f32(soft_w.data() + nn * asize, asize);
            elli_means[nn] = mean_f32(elli_w.data() + nn * asize, asize);
            for (size_t k = 0; k < asize; ++k) {
                mean_filter[k] += static_cast<double>(soft_w[nn * asize + k]) - soft_means[nn];
            }
        }
        for (size_t k = 0; k < asize; ++k) {
            mean_filter[k] /= static_cast<double>(nns_u);
        }
        const double mean_bias = mean_f32(soft_b.data(), nns_u);

        for (size_t nn = 0; nn < nns_u; ++nn) {
            for (size_t k = 0; k < asize; ++k) {
                soft_w[nn * asize + k] -= static_cast<float>(soft_means[nn] + mean_filter[k]);
                elli_w[nn * asize + k] -= static_cast<float>(elli_means[nn]);
            }
            soft_b[nn] -= static_cast<float>(mean_bias);
        }

        // Transpose to coalesced Wave32 layout: [asize][2 * nns]
        //   columns [0 .. nns-1]      = softmax weights
        //   columns [nns .. 2*nns-1]  = elliott weights
        const size_t cols = 2 * nns_u;
        std::vector<float> w_T(asize * cols);
        for (size_t k = 0; k < asize; ++k) {
            float* row = w_T.data() + k * cols;
            for (size_t nn = 0; nn < nns_u; ++nn) {
                row[nn]         = soft_w[nn * asize + k];
                row[nns_u + nn] = elli_w[nn * asize + k];
            }
        }

        // Pack biases [2 * nns]: [softmax_bias, elliott_bias]
        std::vector<float> bias_2n(cols);
        std::copy(soft_b.begin(), soft_b.end(), bias_2n.begin());
        std::copy(elli_b.begin(), elli_b.end(), bias_2n.begin() + static_cast<ptrdiff_t>(nns_u));

        HIP_CHECK(hipMalloc(&d_w_T[q], w_T.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_w_T[q], w_T.data(), w_T.size() * sizeof(float), hipMemcpyHostToDevice));

        HIP_CHECK(hipMalloc(&d_bias[q], bias_2n.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_bias[q], bias_2n.data(), bias_2n.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    loaded = true;
    } catch (...) {
        free();
        throw;
    }
}

void Nnedi3GpuWeights::free() {
    if (d_prescreen) { (void)hipFree(d_prescreen); d_prescreen = nullptr; }
    for (int q = 0; q < 2; ++q) {
        if (d_w_T[q])  { (void)hipFree(d_w_T[q]);  d_w_T[q]  = nullptr; }
        if (d_bias[q]) { (void)hipFree(d_bias[q]); d_bias[q] = nullptr; }
    }
    loaded = false;
}

std::string find_nnedi3_weights(const std::vector<std::filesystem::path>& extra_first,
                                const char* argv0) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;

    // A user/plugin supplied entry may name the weights file itself or a directory holding it
    auto add_file_or_dir = [&](const fs::path& p) {
        if (p.empty()) return;
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            candidates.push_back(p / "nnedi3_weights.bin");
        } else {
            candidates.push_back(p);
        }
    };

    // 0. QTGMC_WEIGHTS_PATH environment override (file or directory)
    if (const char* env = std::getenv("QTGMC_WEIGHTS_PATH"); env && env[0] != '\0') {
        add_file_or_dir(fs::path(env));
    }

    // 0b. Caller-supplied locations (e.g. the VapourSynth plugin directory)
    for (const auto& p : extra_first) add_file_or_dir(p);

    // 1. Executable directory (via /proc/self/exe on Linux, fallback to argv0)
    fs::path exe_dir;
#if defined(__linux__)
    char buf[4096];
    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        exe_dir = fs::path(buf).parent_path();
    }
#endif
    if (exe_dir.empty() && argv0 && argv0[0] != '\0') {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(fs::path(argv0), ec);
        if (!ec) exe_dir = p.parent_path();
    }

    if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / "nnedi3_weights.bin");
        candidates.push_back(exe_dir / ".." / "nnedi3_weights.bin");
        candidates.push_back(exe_dir / ".." / "znedi3" / "nnedi3_weights.bin");
        candidates.push_back(exe_dir / ".." / ".." / "znedi3" / "nnedi3_weights.bin");
    }

    // 2. Working directory & adjacent znedi3 repo
    candidates.push_back(fs::path("nnedi3_weights.bin"));
    candidates.push_back(fs::path("znedi3/nnedi3_weights.bin"));
    candidates.push_back(fs::path("../znedi3/nnedi3_weights.bin"));

    // 3. Common system install paths
    candidates.push_back(fs::path("/usr/share/qtgmc-hip/nnedi3_weights.bin"));
    candidates.push_back(fs::path("/usr/local/share/qtgmc-hip/nnedi3_weights.bin"));
    candidates.push_back(fs::path("/usr/lib/vapoursynth/nnedi3_weights.bin"));
    candidates.push_back(fs::path("/usr/lib/x86_64-linux-gnu/vapoursynth/nnedi3_weights.bin"));

    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec) && fs::file_size(c, ec) == EXPECTED_NNEDI3_BYTES) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return ec ? c.string() : canon.string();
        }
    }
    return {};
}

std::string find_default_nnedi3_weights(const char* argv0) {
    return find_nnedi3_weights({}, argv0);
}

} // namespace qtgmc
