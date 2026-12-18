#pragma once

#include "qtgmc_gpu_api.hpp"
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qtgmc {

// Reusable GPU worklist workspace for zero-divergence compacted NNEDI3 execution
struct Nnedi3Workspace {
    uint32_t* d_coords = nullptr; // Packed (y << 16) | x of pixels requiring neural predictor
    uint32_t* d_count  = nullptr; // Single uint32_t atomic counter on GPU (no CPU readback!)
    uint32_t  capacity = 0;

    void alloc(int width, int height);
    void free();
};

// Loaded NNEDI3 neural network weights resident in GPU VRAM.
// Bit-accurate compatible with standard nnedi3_weights.bin (znedi3 / nnedi3cl / AviSynth NNEDI3).
// Includes znedi3-style subtract_mean preprocessing, prescreener de-shuffling, and
// transposed [k][2*nns] FP32 predictor weight layout for coalesced Wave32/Warp32 loads.
struct Nnedi3GpuWeights {
    bool loaded = false;
    int nsize   = 1; // 0..6: 8x6, 16x6, 32x6, 48x6, 8x4, 16x4, 32x4
    int nns     = 1; // 0..4: 16, 32, 64, 128, 256 neurons
    int qual    = 1; // 1 or 2
    int etype   = 0; // 0 = ABS (default), 1 = MSE
    int pscrn   = 2; // 0 = none, 1 = old, 2 = new L0 (default), 3 = new L1, 4 = new L2

    int xdia        = 0; // horizontal neighborhood size (8, 16, 32, 48)
    int ydia        = 0; // vertical neighborhood size (4 or 6)
    int num_neurons = 0; // 16, 32, 64, 128, or 256

    // Prescreener weights in VRAM (preprocessed with subtract_mean(..., 127.5)):
    //   pscrn == 1 (Old): 4*48 + 4 + 4*4 + 4 + 4*8 + 4 = 252 floats
    //   pscrn >= 2 (New): 4*64 + 4 + 4*4 + 4           = 280 floats (row-major de-shuffled)
    float* d_prescreen = nullptr;

    // Predictor weights (preprocessed with znedi3 subtract_mean):
    //   d_w_T[q]  : transposed [asize][2 * num_neurons] floats (cols 0..nns-1 = softmax, nns..2*nns-1 = elliott)
    //   d_bias[q] : [2 * num_neurons] floats (0..nns-1 = softmax_bias, nns..2*nns-1 = elliott_bias)
    float* d_w_T[2]  = {nullptr, nullptr};
    float* d_bias[2] = {nullptr, nullptr};

    void load(const std::string& path, int nsize_idx, int nns_idx, int qual_val,
              int etype_val = 0, int pscrn_val = 2);
    void free();
};

// Size of a valid nnedi3_weights.bin (3393732 float32 values)
inline constexpr std::uintmax_t NNEDI3_WEIGHTS_BYTES = 3393732ull * sizeof(float);

// Discover nnedi3_weights.bin. Search order (first file of exactly NNEDI3_WEIGHTS_BYTES wins):
//   1. $QTGMC_WEIGHTS_PATH / %QTGMC_WEIGHTS_PATH% (a file, or a directory containing
//      nnedi3_weights.bin; read with GetEnvironmentVariableW on Windows)
//   2. extra_first, in order (each entry a file, or a directory containing nnedi3_weights.bin)
//   3. executable directory and ../, ../znedi3/, ../../znedi3/
//      (Linux: /proc/self/exe; Windows: GetModuleFileNameW(nullptr); fallback: argv0 as UTF-8)
//   4. working directory: ./, ./znedi3/, ../znedi3/
//   5. system paths (qtgmc::platform_weights_dirs()):
//        Linux  : /usr/share/qtgmc-hip, /usr/local/share/qtgmc-hip, /usr/lib/vapoursynth,
//                 /usr/lib/x86_64-linux-gnu/vapoursynth
//        Windows: %APPDATA%\VapourSynth\plugins64, %APPDATA%\VapourSynth\plugins64\qtgmc_hip,
//                 %ProgramFiles%\VapourSynth\plugins
// Returns the canonical path as UTF-8, or an empty string if nothing was found.
std::string find_nnedi3_weights(const std::vector<std::filesystem::path>& extra_first,
                                const char* argv0 = nullptr);

// CLI default discovery: find_nnedi3_weights({}, argv0).
// Returns empty string if not found.
std::string find_default_nnedi3_weights(const char* argv0 = nullptr);

} // namespace qtgmc
