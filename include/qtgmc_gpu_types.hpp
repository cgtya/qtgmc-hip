#pragma once

#include "qtgmc_gpu_api.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "qtgmc_config.hpp"

#define HIP_CHECK(expr)                                                                  \
    do {                                                                                 \
        hipError_t _err = (expr);                                                        \
        if (_err != hipSuccess) {                                                        \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +     \
                                     std::to_string(__LINE__) + " in " + #expr + ": " +  \
                                     hipGetErrorString(_err));                           \
        }                                                                                \
    } while (0)

#define QTGMC_CHECK_KERNEL() HIP_CHECK(hipGetLastError())

namespace qtgmc {

// Single 2D float32 plane in VRAM with 256-byte row alignment for optimal RDNA4 coalescing
struct GpuPlane {
    float* ptr    = nullptr;
    int    width  = 0;
    int    height = 0;
    int    stride = 0; // in float elements (multiple of 64 floats = 256 bytes)

    void alloc(int w, int h) {
        free();
        width  = w;
        height = h;
        stride = (w + 63) & ~63;
        HIP_CHECK(hipMalloc(&ptr, static_cast<size_t>(stride) * height * sizeof(float)));
    }

    void free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        width = height = stride = 0;
    }

    bool valid() const { return ptr != nullptr; }
};

struct GpuFrame {
    GpuPlane planes[3];

    void alloc(const VideoFormat& fmt) {
        for (int p = 0; p < 3; ++p) {
            planes[p].alloc(fmt.plane_width(p), fmt.plane_height(p));
        }
    }

    void free() {
        for (int p = 0; p < 3; ++p) planes[p].free();
    }
};

// Compact 2D uint8 plane in VRAM (256-byte row aligned) for hardware v_sad_u8 Motion Estimation
struct GpuPlaneU8 {
    uint8_t* ptr  = nullptr;
    int    width  = 0;
    int    height = 0;
    int    stride = 0; // in bytes (multiple of 256 bytes, padded with +16 bytes safety tail)

    void alloc(int w, int h) {
        free();
        width  = w;
        height = h;
        stride = (w + 16 + 255) & ~255;
        HIP_CHECK(hipMalloc(&ptr, static_cast<size_t>(stride) * height));
    }

    void free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        width = height = stride = 0;
    }

    bool valid() const { return ptr != nullptr; }
};

// 4-level uint8 Gaussian pyramid for coarse-to-fine hardware v_sad_u8 motion estimation
struct GpuPyramid {
    static constexpr int MAX_LEVELS = 4;
    GpuPlaneU8 u8_levels[MAX_LEVELS]; // levels 0..3 compact uint8 for 4-pixel hardware v_sad_u8
    int num_levels = 0;

    void alloc(int w, int h) {
        free();
        num_levels = 1;
        u8_levels[0].alloc(w, h);
        int cw = w, ch = h;
        for (int l = 1; l < MAX_LEVELS; ++l) {
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
            if (cw < 32 || ch < 32) break;
            u8_levels[l].alloc(cw, ch);
            num_levels = l + 1;
        }
    }

    void free() {
        for (int l = 0; l < MAX_LEVELS; ++l) {
            u8_levels[l].free();
        }
        num_levels = 0;
    }
};

// 16-byte aligned motion vector per block (float4-friendly on gfx1201)
struct alignas(16) MotionVector {
    float dx;    // horizontal displacement in full-res pixels (fractional for HPEL/QPEL)
    float dy;    // vertical displacement in full-res pixels
    float sad;   // normalized 8x8 equivalent SAD
    float flags; // reserved (0 = valid)
};

struct MotionField {
    MotionVector* d_mvs = nullptr;
    int* d_bad_blocks   = nullptr; // device-side SCD counter (no host sync required)
    int bx              = 0;
    int by              = 0;
    int block_size      = 16;
    int overlap         = 8;

    void alloc(int w, int h, int bs, int ov) {
        if (w <= 0 || h <= 0) {
            throw std::invalid_argument("MotionField::alloc requires positive width and height");
        }
        if (bs != 4 && bs != 8 && bs != 16 && bs != 32) {
            throw std::invalid_argument("MotionField::alloc: block_size must be 4, 8, 16, or 32");
        }
        if (ov < 0 || ov > bs / 2) {
            throw std::invalid_argument("MotionField::alloc: overlap must be in [0, block_size / 2]");
        }
        free();
        block_size = bs;
        overlap    = ov;
        int step   = bs - ov;
        bx = std::max(1, (w - ov + step - 1) / step);
        by = std::max(1, (h - ov + step - 1) / step);
        try {
            HIP_CHECK(hipMalloc(&d_mvs, static_cast<size_t>(bx) * by * sizeof(MotionVector)));
            HIP_CHECK(hipMalloc(&d_bad_blocks, sizeof(int)));
        } catch (...) {
            free();
            throw;
        }
    }

    void free() {
        if (d_mvs) { (void)hipFree(d_mvs); d_mvs = nullptr; }
        if (d_bad_blocks) { (void)hipFree(d_bad_blocks); d_bad_blocks = nullptr; }
        bx = by = 0;
    }

    int total_blocks() const { return bx * by; }
};

// Raw packed plane buffer in VRAM for async H2D/D2H transfers
struct GpuRawFrame {
    uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
    int stride[3]   = {0, 0, 0}; // in bytes
    int height[3]   = {0, 0, 0};

    void alloc(const VideoFormat& fmt) {
        free();
        int bps = fmt.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            int row_bytes = fmt.plane_width(p) * bps;
            stride[p] = (row_bytes + 255) & ~255;
            height[p] = fmt.plane_height(p);
            HIP_CHECK(hipMalloc(&ptr[p], static_cast<size_t>(stride[p]) * height[p]));
        }
    }

    void free() {
        for (int p = 0; p < 3; ++p) {
            if (ptr[p]) { (void)hipFree(ptr[p]); ptr[p] = nullptr; }
            stride[p] = height[p] = 0;
        }
    }
};

// Non-owning read-only view of a planar host frame (3 planes). Strides are in bytes and may be
// any value >= width * bytes_per_sample (e.g. a VapourSynth frame plane or a PinnedHostFrame).
struct HostFrameView {
    const uint8_t* ptr[3]    = {nullptr, nullptr, nullptr};
    ptrdiff_t      stride[3] = {0, 0, 0}; // in bytes
    int            width[3]  = {0, 0, 0}; // in samples
    int            height[3] = {0, 0, 0};
};

// Non-owning writable planar host frame (3 planes), the destination of every frame reader: pinned staging
// memory (PinnedHostFrame) or plain memory (HostFrame). Strides are in bytes.
struct HostFrameSpan {
    uint8_t*  ptr[3]    = {nullptr, nullptr, nullptr};
    ptrdiff_t stride[3] = {0, 0, 0}; // in bytes
    int       width[3]  = {0, 0, 0}; // in samples
    int       height[3] = {0, 0, 0};
};

// Host frame in plain, tightly packed memory: needs no GPU, driver or device context
struct HostFrame {
    std::vector<uint8_t> data;
    HostFrameSpan        span;

    HostFrame() = default;
    HostFrame(HostFrame&&) = default;                 // the vector keeps its buffer, so span stays valid
    HostFrame& operator=(HostFrame&&) = default;
    HostFrame(const HostFrame&) = delete;             // a copy would point into the source's buffer
    HostFrame& operator=(const HostFrame&) = delete;

    static size_t bytes(const VideoFormat& fmt) {
        size_t n = 0;
        for (int p = 0; p < 3; ++p) {
            n += static_cast<size_t>(fmt.plane_width(p)) * static_cast<size_t>(fmt.plane_height(p));
        }
        return n * static_cast<size_t>(fmt.bytes_per_sample());
    }

    void alloc(const VideoFormat& fmt) {
        data.resize(bytes(fmt));
        size_t off = 0;
        for (int p = 0; p < 3; ++p) {
            span.width[p]  = fmt.plane_width(p);
            span.height[p] = fmt.plane_height(p);
            span.stride[p] = static_cast<ptrdiff_t>(span.width[p]) * fmt.bytes_per_sample();
            span.ptr[p]    = data.data() + off;
            off += static_cast<size_t>(span.stride[p]) * static_cast<size_t>(span.height[p]);
        }
    }
};

// Pinned host frame for zero-stall async PCIe DMA
struct PinnedHostFrame {
    uint8_t* ptr[3] = {nullptr, nullptr, nullptr};
    int stride[3]   = {0, 0, 0};
    int width[3]    = {0, 0, 0};
    int height[3]   = {0, 0, 0};

    void alloc(const VideoFormat& fmt) {
        free();
        int bps = fmt.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            width[p]  = fmt.plane_width(p);
            height[p] = fmt.plane_height(p);
            int row_bytes = width[p] * bps;
            stride[p] = (row_bytes + 255) & ~255;
            HIP_CHECK(hipHostMalloc(&ptr[p], static_cast<size_t>(stride[p]) * height[p],
                                    hipHostMallocDefault));
        }
    }

    void free() {
        for (int p = 0; p < 3; ++p) {
            if (ptr[p]) { (void)hipHostFree(ptr[p]); ptr[p] = nullptr; }
            stride[p] = width[p] = height[p] = 0;
        }
    }

    HostFrameSpan as_span() const {
        HostFrameSpan v;
        for (int p = 0; p < 3; ++p) {
            v.ptr[p]    = ptr[p];
            v.stride[p] = static_cast<ptrdiff_t>(stride[p]);
            v.width[p]  = width[p];
            v.height[p] = height[p];
        }
        return v;
    }

    HostFrameView as_view() const {
        HostFrameView v;
        for (int p = 0; p < 3; ++p) {
            v.ptr[p]    = ptr[p];
            v.stride[p] = static_cast<ptrdiff_t>(stride[p]);
            v.width[p]  = width[p];
            v.height[p] = height[p];
        }
        return v;
    }
};

} // namespace qtgmc
