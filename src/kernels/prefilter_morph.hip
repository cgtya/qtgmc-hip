#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================================
// 1. Binomial Temporal Smooth (TR0 = 1: [1,2,1]/4, TR0 = 2: [1,4,6,4,1]/16)
//    Frame-level scene-change detection matching TemporalSoften(r, 255, CMts, 28, 2)
//    (QTGMC.avsi:544-545) / AverageFrames(..., scenechange=28/255) (qtgmc.py:648-650):
//    there is NO per-pixel rejection (luma threshold 255); 28 is the per-frame mean
//    absolute luma difference between the center and each neighbor.
// ============================================================================

// Pass 1: per-frame SAD of center vs. each TR0 neighbor -> d_sad[TR0_SAD_SLOTS] (fixed point).
//   Block = 32x8 threads, each thread sums TR0_SAD_ROWS rows of one column, converts its partial
//   sum to fixed point, then a deterministic integer block tree reduction + one 64-bit atomicAdd per
//   block and slot. Portable (no wave-size intrinsics): ROCm wave32/wave64 and CUDA.
constexpr int TR0_SAD_ROWS = 8;

__global__ QTGMC_LAUNCH_BOUNDS_2D
void tr0_frame_sad_kernel(const float* __restrict__ f0, int s0,
                          const float* __restrict__ fm1, int sm1,
                          const float* __restrict__ fp1, int sp1,
                          const float* __restrict__ fm2, int sm2,
                          const float* __restrict__ fp2, int sp2,
                          int num_slots, int w, int h,
                          unsigned long long* __restrict__ d_sad) {
    __shared__ unsigned int s_red[TR0_SAD_SLOTS][256];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int x   = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0  = (blockIdx.y * blockDim.y + threadIdx.y) * TR0_SAD_ROWS;

    float acc[TR0_SAD_SLOTS] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (x < w) {
        for (int r = 0; r < TR0_SAD_ROWS; ++r) {
            int y = y0 + r;
            if (y >= h) break;
            float c = f0[y * s0 + x];
            acc[0] += fabsf(c - fm1[y * sm1 + x]);
            acc[1] += fabsf(c - fp1[y * sp1 + x]);
            if (num_slots > 2) {
                acc[2] += fabsf(c - fm2[y * sm2 + x]);
                acc[3] += fabsf(c - fp2[y * sp2 + x]);
            }
        }
    }
    // Max per thread: 8 rows * 255 * 64 = 130560; per 256-thread block < 2^32.
    #pragma unroll
    for (int k = 0; k < TR0_SAD_SLOTS; ++k) {
        s_red[k][tid] = static_cast<unsigned int>(acc[k] * static_cast<float>(TR0_SAD_FIXED_SCALE) + 0.5f);
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            #pragma unroll
            for (int k = 0; k < TR0_SAD_SLOTS; ++k) s_red[k][tid] += s_red[k][tid + stride];
        }
        __syncthreads();
    }
    if (tid < num_slots) {
        atomicAdd(&d_sad[tid], static_cast<unsigned long long>(s_red[tid][0]));
    }
}

// Pass 2: binomial blend. Each neighbor is kept iff its frame SAD <= limit; otherwise it is
// replaced by the nearest in-scene frame towards the center (±2 gated on ±1), so the binomial
// weights always sum to 1 and brightness never shifts at a cut.
__global__ QTGMC_LAUNCH_BOUNDS_2D
void binomial_tr0_1_kernel(const float* __restrict__ fm1, int sm1,
                           const float* __restrict__ f0,  int s0,
                           const float* __restrict__ fp1, int sp1,
                           float* __restrict__ dst, int ds,
                           int w, int h,
                           const unsigned long long* __restrict__ d_sad,
                           unsigned long long sad_limit) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const bool keep_m1 = d_sad[0] <= sad_limit;
    const bool keep_p1 = d_sad[1] <= sad_limit;

    float v0  = f0[y * s0 + x];
    float vm1 = keep_m1 ? fm1[y * sm1 + x] : v0;
    float vp1 = keep_p1 ? fp1[y * sp1 + x] : v0;

    // Exact QTGMC binomial [1, 2, 1] / 4
    dst[y * ds + x] = (vm1 + 2.0f * v0 + vp1) * 0.25f;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void binomial_tr0_2_kernel(const float* __restrict__ fm2, int sm2,
                           const float* __restrict__ fm1, int sm1,
                           const float* __restrict__ f0,  int s0,
                           const float* __restrict__ fp1, int sp1,
                           const float* __restrict__ fp2, int sp2,
                           float* __restrict__ dst, int ds,
                           int w, int h,
                           const unsigned long long* __restrict__ d_sad,
                           unsigned long long sad_limit) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const bool keep_m1 = d_sad[0] <= sad_limit;
    const bool keep_p1 = d_sad[1] <= sad_limit;
    // Gate ±2 taps on ±1 so pre-cut frames cannot leak across a scene cut
    const bool keep_m2 = keep_m1 && (d_sad[2] <= sad_limit);
    const bool keep_p2 = keep_p1 && (d_sad[3] <= sad_limit);

    float v0  = f0[y * s0 + x];
    float vm1 = keep_m1 ? fm1[y * sm1 + x] : v0;
    float vp1 = keep_p1 ? fp1[y * sp1 + x] : v0;
    float vm2 = keep_m2 ? fm2[y * sm2 + x] : vm1;
    float vp2 = keep_p2 ? fp2[y * sp2 + x] : vp1;

    // Exact QTGMC binomial [1, 4, 6, 4, 1] / 16
    dst[y * ds + x] = (vm2 + 4.0f * vm1 + 6.0f * v0 + 4.0f * vp1 + vp2) * (1.0f / 16.0f);
}

// ============================================================================
// 2. QTGMC_KeepOnlyBobShimmerFixes (Exact Rep=1..7 & ed*10+od vertical morphology)
//    Fused into minimal passes:
//      Pass A: diff = ref - input; vertical erosion (+ fused LDS deflate/inflate when do_xflate!)
//      Pass B: optional 3x3 median (RemoveGrain(4) for ed==2,5)
//      Pass C: vertical dilation (+ optional od over-dilation) + restore LUT + add back
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void shimmer_erode_kernel(const float* __restrict__ input, int si,
                          const float* __restrict__ ref,   int sr,
                          float* __restrict__ choke1_out,  int sc1,
                          float* __restrict__ choke2_out,  int sc2,
                          int w, int h, int erode_r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float vmin =  1e30f;
    float vmax = -1e30f;
    for (int dy = -erode_r; dy <= erode_r; ++dy) {
        int yy = clamp_i(y + dy, 0, h - 1);
        float d = ref[yy * sr + x] - input[yy * si + x];
        vmin = fminf(vmin, d);
        vmax = fmaxf(vmax, d);
    }
    choke1_out[y * sc1 + x] = vmin;
    choke2_out[y * sc2 + x] = vmax;
}

// Fused vertical erosion + 3x3 QTGMC_deflate (choke1) & QTGMC_inflate (choke2) in LDS.
// Eliminates 4 kernel launches + 2 full-frame copies per plane on default Rep0=4 / Rep2=4!
__global__ QTGMC_LAUNCH_BOUNDS_2D
void shimmer_erode_xflate_kernel(const float* __restrict__ input, int si,
                                 const float* __restrict__ ref,   int sr,
                                 float* __restrict__ choke1_out,  int sc1,
                                 float* __restrict__ choke2_out,  int sc2,
                                 int w, int h, int erode_r) {
    __shared__ float s_c1[10][34];
    __shared__ float s_c2[10][34];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int bx0 = blockIdx.x * 32;
    const int by0 = blockIdx.y * 8;

    for (int idx = tid; idx < 340; idx += 256) {
        int ly = idx / 34;
        int lx = idx - ly * 34;
        int gx = clamp_i(bx0 + lx - 1, 0, w - 1);
        int gy = clamp_i(by0 + ly - 1, 0, h - 1);

        float vmin =  1e30f;
        float vmax = -1e30f;
        for (int dy = -erode_r; dy <= erode_r; ++dy) {
            int yy = clamp_i(gy + dy, 0, h - 1);
            float d = ref[yy * sr + gx] - input[yy * si + gx];
            vmin = fminf(vmin, d);
            vmax = fmaxf(vmax, d);
        }
        s_c1[ly][lx] = vmin;
        s_c2[ly][lx] = vmax;
    }
    __syncthreads();

    int x = bx0 + tx;
    int y = by0 + ty;
    if (x >= w || y >= h) return;

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            sum1 += s_c1[ty + dy][tx + dx];
            sum2 += s_c2[ty + dy][tx + dx];
        }
    }
    choke1_out[y * sc1 + x] = fminf(s_c1[ty + 1][tx + 1], sum1 * (1.0f / 9.0f));
    choke2_out[y * sc2 + x] = fmaxf(s_c2[ty + 1][tx + 1], sum2 * (1.0f / 9.0f));
}

// Single-plane QTGMC_deflate (mode=0), QTGMC_inflate (mode=1), 3x3 median RG4 (mode=2),
// 3x3 max expand (mode=3), or 3x3 min inpand (mode=4)
__global__ QTGMC_LAUNCH_BOUNDS_2D
void shimmer_morph_single_kernel(const float* __restrict__ in,  int si,
                                 float* __restrict__ out,       int so,
                                 int w, int h, int mode) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if (mode < 2) {
        float sum = 0.0f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yy = clamp_i(y + dy, 0, h - 1);
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                int xx = clamp_i(x + dx, 0, w - 1);
                sum += in[yy * si + xx];
            }
        }
        float c = in[y * si + x];
        float mean = sum * (1.0f / 9.0f);
        out[y * so + x] = (mode == 0) ? fminf(c, mean) : fmaxf(c, mean);
    } else if (mode == 2) {
        float a[9];
        int k = 0;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yy = clamp_i(y + dy, 0, h - 1);
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                int xx = clamp_i(x + dx, 0, w - 1);
                a[k++] = in[yy * si + xx];
            }
        }
        auto sw = [](float& u, float& v) {
            float lo = fminf(u, v), hi = fmaxf(u, v);
            u = lo; v = hi;
        };
        sw(a[1], a[2]); sw(a[4], a[5]); sw(a[7], a[8]);
        sw(a[0], a[1]); sw(a[3], a[4]); sw(a[6], a[7]);
        sw(a[1], a[2]); sw(a[4], a[5]); sw(a[7], a[8]);
        sw(a[0], a[3]); sw(a[5], a[8]); sw(a[4], a[7]);
        sw(a[3], a[6]); sw(a[1], a[4]); sw(a[2], a[5]);
        sw(a[4], a[7]); sw(a[4], a[2]); sw(a[6], a[4]);
        sw(a[4], a[2]);
        out[y * so + x] = a[4];
    } else {
        float acc = (mode == 3) ? -1e30f : 1e30f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yy = clamp_i(y + dy, 0, h - 1);
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                int xx = clamp_i(x + dx, 0, w - 1);
                float v = in[yy * si + xx];
                acc = (mode == 3) ? fmaxf(acc, v) : fminf(acc, v);
            }
        }
        out[y * so + x] = acc;
    }
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void shimmer_vdilate_only_kernel(const float* __restrict__ in, int si,
                                 float* __restrict__ out,      int so,
                                 int w, int h, int dilate_r, bool is_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float acc = is_max ? -1e30f : 1e30f;
    for (int dy = -dilate_r; dy <= dilate_r; ++dy) {
        int yy = clamp_i(y + dy, 0, h - 1);
        float v = in[yy * si + x];
        acc = is_max ? fmaxf(acc, v) : fminf(acc, v);
    }
    out[y * so + x] = acc;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void shimmer_dilate_restore_kernel(const float* __restrict__ input,  int si,
                                   const float* __restrict__ ref,    int sr,
                                   const float* __restrict__ choke1, int sc1,
                                   const float* __restrict__ choke2, int sc2,
                                   float* __restrict__ dst,          int sd,
                                   int w, int h, int dilate_r, float deadzone) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float c1 = -1e30f; // vertical max of choke1
    float c2 =  1e30f; // vertical min of choke2
    for (int dy = -dilate_r; dy <= dilate_r; ++dy) {
        int yy = clamp_i(y + dy, 0, h - 1);
        c1 = fmaxf(c1, choke1[yy * sc1 + x]);
        c2 = fminf(c2, choke2[yy * sc2 + x]);
    }

    float in_v = input[y * si + x];
    float diff = ref[y * sr + x] - in_v;

    // Exact QTGMC restore LUT (deadzone = one 8-bit step, scale_value(129, 8, bits) - neutral):
    float restore = diff;
    if (diff >= deadzone) {
        restore = fmaxf(0.0f, c1);
    } else if (diff <= -deadzone) {
        restore = fminf(0.0f, c2);
    }

    dst[y * sd + x] = fminf(fmaxf(in_v + restore, 0.0f), 255.0f);
}

// ============================================================================
// 3. SrchClipPP (0..3) + Fused DitherLumaRebuild (VapourSynth QTGMC Str/Amp)
//    Boosts dark-scene luma contrast on srchClip only so ME tracks shadow edges!
// ============================================================================
// havsfunc helpers.py DitherLumaRebuild (integer clips; our float domain is the 8-bit scale):
//   tv_range:  t = clamp((x - 16) / 219, 0, 1),  out = curve(t) * 256
//   pc range:  t = clamp(x / 255, 0, 1),         out = curve(t) * 255
//   curve(t) = k * ((1 + c) - (1 + c) * c / (t + c)) + t * (1 - k),  k = (s0 - 1) * c
// Only called when the rebuild is active (luma_str != 1, see launch_srch_clip_pp).
__device__ __forceinline__ float apply_dither_luma_rebuild(float x, float s0, float c, bool tv_range) {
    float k = (s0 - 1.0f) * c;
    float t, scale;
    if (tv_range) {
        t     = fminf(fmaxf((x - 16.0f) * (1.0f / 219.0f), 0.0f), 1.0f);
        scale = 256.0f;
        // Degenerate curve (c -> 0 or k -> 0): curve(t) == t. Guards a subnormal --luma-amp flushed
        // to zero (FTZ) from 0/0 = NaN at t == 0, while keeping the TV->PC expansion.
        if (c <= 1e-6f || fabsf(k) < 1e-6f) return fminf(fmaxf(t * scale, 0.0f), 255.0f);
    } else {
        if (c <= 1e-6f || fabsf(k) < 1e-6f) return fminf(fmaxf(x, 0.0f), 255.0f);
        t     = fminf(fmaxf(x * (1.0f / 255.0f), 0.0f), 1.0f);
        scale = 255.0f;
    }
    float cp1 = 1.0f + c;
    float y = k * (cp1 - (cp1 * c) / (t + c)) + t * (1.0f - k);
    return fminf(fmaxf(y * scale, 0.0f), 255.0f);
}

// havsfunc DitherLumaRebuild chroma expression (chroma && integer && tv_range), around the neutral
// chroma level of the clip's bit depth: (x - neutral) * 128/112 + neutral
__device__ __forceinline__ float apply_chroma_tv_to_pc(float x, float neutral) {
    return fminf(fmaxf((x - neutral) * (128.0f / 112.0f) + neutral, 0.0f), 255.0f);
}

// rebuild_mode: 1 = luma rebuild curve, 2 = chroma TV->PC expansion
__device__ __forceinline__ float apply_srch_rebuild(float x, int rebuild_mode, float s0, float c,
                                                    bool tv_range, float neutral) {
    if (rebuild_mode == 1) return apply_dither_luma_rebuild(x, s0, c, tv_range);
    if (rebuild_mode == 2) return apply_chroma_tv_to_pc(x, neutral);
    return x;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void luma_rebuild_only_kernel(const float* __restrict__ src, int ss,
                              float* __restrict__ dst, int sd,
                              int w, int h, float s0, float c,
                              int rebuild_mode, bool tv_range, float neutral) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * sd + x] = fminf(fmaxf(apply_srch_rebuild(src[y * ss + x], rebuild_mode, s0, c, tv_range,
                                                     neutral), 0.0f), 255.0f);
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void srch_pp_blur_h_kernel(const float* __restrict__ src, int ss,
                           float* __restrict__ tmp, int st,
                           int w, int h, int pp_mode) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const float* row = src + y * ss;
    auto rx = [&](int dx) { return row[clamp_i(x + dx, 0, w - 1)]; };

    float v;
    if (pp_mode == 1) {
        v = 0.10f * rx(-2) + 0.22f * rx(-1) + 0.36f * rx(0) + 0.22f * rx(1) + 0.10f * rx(2);
    } else {
        v = 0.06136f * rx(-2) + 0.24477f * rx(-1) + 0.38774f * rx(0) +
            0.24477f * rx(1)  + 0.06136f * rx(2);
    }
    tmp[y * st + x] = v;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void srch_pp_blur_v_blend_kernel(const float* __restrict__ tmp,     int st,
                                 const float* __restrict__ repair0, int sr,
                                 const float* __restrict__ bobbed,  int sb,
                                 float* __restrict__ dst,           int sd,
                                 int w, int h, int pp_mode,
                                 float luma_str, float luma_amp,
                                 int rebuild_mode, bool tv_range, float neutral) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    auto ry = [&](int dy) { return tmp[clamp_i(y + dy, 0, h - 1) * st + x]; };
    float out;
    if (pp_mode == 1) {
        out = 0.10f * ry(-2) + 0.22f * ry(-1) + 0.36f * ry(0) + 0.22f * ry(1) + 0.10f * ry(2);
    } else {
        float blur = 0.06136f * ry(-2) + 0.24477f * ry(-1) + 0.38774f * ry(0) +
                     0.24477f * ry(1)  + 0.06136f * ry(2);
        float rep = repair0[y * sr + x];
        // spatialBlur = spatialBlur.Merge(repair0, 0.1)
        float sb_v = 0.9f * blur + 0.1f * rep;
        if (pp_mode == 2) {
            out = sb_v;
        } else {
            // pp_mode == 3 (exact QTGMC.avsi lines 567 & 572):
            // tweaked = clamp(bobbed, repair0 - 3, repair0 + 3)
            float bob = bobbed[y * sb + x];
            float twk = fminf(fmaxf(bob, rep - 3.0f), rep + 3.0f);
            if (sb_v + 7.0f < twk) {
                out = sb_v + 2.0f;
            } else if (sb_v - 7.0f > twk) {
                out = sb_v - 2.0f;
            } else {
                out = 0.51f * sb_v + 0.49f * twk;
            }
        }
    }
    if (rebuild_mode != 0) {
        out = apply_srch_rebuild(out, rebuild_mode, luma_str, luma_amp, tv_range, neutral);
    }
    dst[y * sd + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 4. Pyramid 2x2 Gaussian Downsample Kernel + Hardware v_sad_u8 Quantization
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void quantize_f32_to_u8_x4_kernel(const float* __restrict__ src, int ss,
                                  uint8_t* __restrict__ dst_u8, int ds_u8,
                                  int w, int h) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= w || y >= h) return;

    const float* srow = src + y * ss;
    float p0 = srow[x4];
    float p1 = (x4 + 1 < w) ? srow[x4 + 1] : srow[w - 1];
    float p2 = (x4 + 2 < w) ? srow[x4 + 2] : srow[w - 1];
    float p3 = (x4 + 3 < w) ? srow[x4 + 3] : srow[w - 1];

    uint32_t packed = arch::pack_4x_f32_to_u8(p0, p1, p2, p3);
    reinterpret_cast<uint32_t*>(dst_u8 + y * ds_u8)[x4 >> 2] = packed;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void pyr_down_2x_kernel(const float* __restrict__ src, int ss, int sw, int sh,
                        float* __restrict__ dst, int ds,
                        uint8_t* __restrict__ dst_u8, int ds_u8,
                        int dw, int dh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;

    int sx = x * 2;
    int sy = y * 2;
    // 4x4 gentle Gaussian downsample (weights [1,3,3,1]/8 separable) prevents aliasing in ME
    float acc = 0.0f;
    constexpr float wt[4] = { 0.125f, 0.375f, 0.375f, 0.125f };
    #pragma unroll
    for (int dy = -1; dy <= 2; ++dy) {
        int yy = clamp_i(sy + dy, 0, sh - 1);
        const float* row = src + yy * ss;
        float row_acc = 0.0f;
        #pragma unroll
        for (int dx = -1; dx <= 2; ++dx) {
            int xx = clamp_i(sx + dx, 0, sw - 1);
            row_acc = fmaf(wt[dx + 1], row[xx], row_acc);
        }
        acc = fmaf(wt[dy + 1], row_acc, acc);
    }
    if (dst) dst[y * ds + x] = acc;
    dst_u8[y * ds_u8 + x] = static_cast<uint8_t>(fminf(fmaxf(acc, 0.0f), 255.0f) + 0.5f);
}

// ============================================================================
// Launchers
// ============================================================================
void launch_tr0_frame_sad(const GpuPlane* const* frames, int tr0,
                          unsigned long long* d_sad, hipStream_t stream) {
    if (tr0 <= 0) return;
    HIP_CHECK(hipMemsetAsync(d_sad, 0, sizeof(unsigned long long) * TR0_SAD_SLOTS, stream));

    // Window layout: TR0=1: [-1, 0, +1]; TR0=2: [-2, -1, 0, +1, +2]
    const GpuPlane& c  = (tr0 == 1) ? *frames[1] : *frames[2];
    const GpuPlane& m1 = (tr0 == 1) ? *frames[0] : *frames[1];
    const GpuPlane& p1 = (tr0 == 1) ? *frames[2] : *frames[3];
    const GpuPlane& m2 = (tr0 == 1) ? m1 : *frames[0];
    const GpuPlane& p2 = (tr0 == 1) ? p1 : *frames[4];
    const int num_slots = (tr0 == 1) ? 2 : 4;

    dim3 block(32, 8);
    dim3 grid((c.width + block.x - 1) / block.x,
              (c.height + block.y * TR0_SAD_ROWS - 1) / (block.y * TR0_SAD_ROWS));
    hipLaunchKernelGGL(tr0_frame_sad_kernel, grid, block, 0, stream,
                       c.ptr, c.stride, m1.ptr, m1.stride, p1.ptr, p1.stride,
                       m2.ptr, m2.stride, p2.ptr, p2.stride,
                       num_slots, c.width, c.height, d_sad);
}

void launch_binomial_temporal_smooth(const GpuPlane* const* frames, int tr0,
                                     GpuPlane& dst, const unsigned long long* d_sad,
                                     long long luma_pixels, float scene_thresh,
                                     hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);

    // Frame SAD limit in the same fixed-point units as tr0_frame_sad_kernel (8-bit scale MAD * pixels)
    const unsigned long long sad_limit = static_cast<unsigned long long>(
        static_cast<double>(scene_thresh) * static_cast<double>(luma_pixels) *
        static_cast<double>(TR0_SAD_FIXED_SCALE));

    if (tr0 <= 0) {
        launch_copy_plane(*frames[0], dst, stream);
    } else if (tr0 == 1) {
        hipLaunchKernelGGL(binomial_tr0_1_kernel, grid, block, 0, stream,
                           frames[0]->ptr, frames[0]->stride,
                           frames[1]->ptr, frames[1]->stride,
                           frames[2]->ptr, frames[2]->stride,
                           dst.ptr, dst.stride, dst.width, dst.height, d_sad, sad_limit);
    } else {
        hipLaunchKernelGGL(binomial_tr0_2_kernel, grid, block, 0, stream,
                           frames[0]->ptr, frames[0]->stride,
                           frames[1]->ptr, frames[1]->stride,
                           frames[2]->ptr, frames[2]->stride,
                           frames[3]->ptr, frames[3]->stride,
                           frames[4]->ptr, frames[4]->stride,
                           dst.ptr, dst.stride, dst.width, dst.height, d_sad, sad_limit);
    }
}

void launch_keep_only_bob_shimmer_fixes(const GpuPlane& input, const GpuPlane& ref,
                                        GpuPlane& dst, GpuPlane& tmp1, GpuPlane& tmp2,
                                        int rep, hipStream_t stream, float deadzone) {
    if (rep <= 0) {
        launch_copy_plane(input, dst, stream);
        return;
    }

    int ed = (rep < 10) ? rep : (rep / 10);
    int od = (rep < 10) ? 0   : (rep % 10);
    // Exact QTGMC vertical erosion/dilation radii for ed = 0..7 (QTGMC.avsi lines 1134-1142):
    int erode_r  = 1 + (ed > 2 ? 1 : 0) + (ed > 5 ? 1 : 0);
    int dilate_r = 1 + (ed > 1 ? 1 : 0) + (ed > 4 ? 1 : 0);
    bool do_xflate = (ed % 3 != 0);
    bool do_median = (ed == 2 || ed == 5);

    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);

    // Pass 1: Erode positive & negative diffs (fused with 3x3 deflate/inflate in LDS when do_xflate!)
    if (do_xflate) {
        hipLaunchKernelGGL(shimmer_erode_xflate_kernel, grid, block, 0, stream,
                           input.ptr, input.stride, ref.ptr, ref.stride,
                           tmp1.ptr, tmp1.stride, tmp2.ptr, tmp2.stride,
                           dst.width, dst.height, erode_r);
    } else {
        hipLaunchKernelGGL(shimmer_erode_kernel, grid, block, 0, stream,
                           input.ptr, input.stride, ref.ptr, ref.stride,
                           tmp1.ptr, tmp1.stride, tmp2.ptr, tmp2.stride,
                           dst.width, dst.height, erode_r);
    }

    // Pass 2 (optional): 3x3 median RemoveGrain(4) for ed == 2 or 5
    if (do_median) {
        hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                           tmp1.ptr, tmp1.stride, dst.ptr, dst.stride, dst.width, dst.height, 2);
        launch_copy_plane(dst, tmp1, stream);

        hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                           tmp2.ptr, tmp2.stride, dst.ptr, dst.stride, dst.width, dst.height, 2);
        launch_copy_plane(dst, tmp2, stream);
    }

    // Pass 3: Vertical dilation (+ optional od over-dilation per QTGMC.avsi lines 1145-1162) + restore
    if (od > 0) {
        // First apply vertical dilation in-place via dst scratch, then od over-dilation
        hipLaunchKernelGGL(shimmer_vdilate_only_kernel, grid, block, 0, stream,
                           tmp1.ptr, tmp1.stride, dst.ptr, dst.stride, dst.width, dst.height, dilate_r, true);
        if (od == 1) {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp1.ptr, tmp1.stride, dst.width, dst.height, 1);
        } else if (od == 2) {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp1.ptr, tmp1.stride, dst.width, dst.height, 1);
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               tmp1.ptr, tmp1.stride, dst.ptr, dst.stride, dst.width, dst.height, 1);
            launch_copy_plane(dst, tmp1, stream);
        } else {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp1.ptr, tmp1.stride, dst.width, dst.height, 3);
        }

        hipLaunchKernelGGL(shimmer_vdilate_only_kernel, grid, block, 0, stream,
                           tmp2.ptr, tmp2.stride, dst.ptr, dst.stride, dst.width, dst.height, dilate_r, false);
        if (od == 1) {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp2.ptr, tmp2.stride, dst.width, dst.height, 0);
        } else if (od == 2) {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp2.ptr, tmp2.stride, dst.width, dst.height, 0);
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               tmp2.ptr, tmp2.stride, dst.ptr, dst.stride, dst.width, dst.height, 0);
            launch_copy_plane(dst, tmp2, stream);
        } else {
            hipLaunchKernelGGL(shimmer_morph_single_kernel, grid, block, 0, stream,
                               dst.ptr, dst.stride, tmp2.ptr, tmp2.stride, dst.width, dst.height, 4);
        }

        // Restore with dilate_r = 0 (already dilated above)
        hipLaunchKernelGGL(shimmer_dilate_restore_kernel, grid, block, 0, stream,
                           input.ptr, input.stride, ref.ptr, ref.stride,
                           tmp1.ptr, tmp1.stride, tmp2.ptr, tmp2.stride,
                           dst.ptr, dst.stride, dst.width, dst.height, 0, deadzone);
    } else {
        hipLaunchKernelGGL(shimmer_dilate_restore_kernel, grid, block, 0, stream,
                           input.ptr, input.stride, ref.ptr, ref.stride,
                           tmp1.ptr, tmp1.stride, tmp2.ptr, tmp2.stride,
                           dst.ptr, dst.stride, dst.width, dst.height, dilate_r, deadzone);
    }
}

void launch_srch_clip_pp(const GpuPlane& repair0, const GpuPlane& bobbed,
                         GpuPlane& dst, GpuPlane& tmp, int pp_mode,
                         float luma_str, float luma_amp, bool apply_luma_rebuild,
                         hipStream_t stream, bool tv_range, bool apply_chroma_expand,
                         float neutral) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);

    // DitherLumaRebuild is active only when Str != 1 (QTGMC "Amp: active when Str is different from 1.0")
    const bool rebuild_active = fabsf(luma_str - 1.0f) > 1e-4f;
    int rebuild_mode = 0;
    if (rebuild_active) {
        if (apply_luma_rebuild)                    rebuild_mode = 1;
        else if (apply_chroma_expand && tv_range)  rebuild_mode = 2;
    }

    if (pp_mode <= 0) {
        if (rebuild_mode != 0) {
            hipLaunchKernelGGL(luma_rebuild_only_kernel, grid, block, 0, stream,
                               repair0.ptr, repair0.stride, dst.ptr, dst.stride,
                               dst.width, dst.height, luma_str, luma_amp,
                               rebuild_mode, tv_range, neutral);
        } else {
            launch_copy_plane(repair0, dst, stream);
        }
        return;
    }
    hipLaunchKernelGGL(srch_pp_blur_h_kernel, grid, block, 0, stream,
                       repair0.ptr, repair0.stride, tmp.ptr, tmp.stride,
                       dst.width, dst.height, pp_mode);
    hipLaunchKernelGGL(srch_pp_blur_v_blend_kernel, grid, block, 0, stream,
                       tmp.ptr, tmp.stride, repair0.ptr, repair0.stride,
                       bobbed.ptr, bobbed.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, pp_mode,
                       luma_str, luma_amp, rebuild_mode, tv_range, neutral);
}

void launch_build_pyramid(const GpuPlane& base, GpuPyramid& pyr,
                          GpuPlane& tmp_a, GpuPlane& tmp_b, hipStream_t stream) {
    dim3 block(32, 8);

    // Pack base float32 plane -> u8_levels[0] (4 pixels per thread!)
    {
        int w4 = (base.width + 3) / 4;
        dim3 grid((w4 + block.x - 1) / block.x, (base.height + block.y - 1) / block.y);
        hipLaunchKernelGGL(quantize_f32_to_u8_x4_kernel, grid, block, 0, stream,
                           base.ptr, base.stride,
                           pyr.u8_levels[0].ptr, pyr.u8_levels[0].stride,
                           base.width, base.height);
    }

    const float* src_ptr = base.ptr;
    int src_stride = base.stride;
    int src_w      = base.width;
    int src_h      = base.height;

    for (int l = 1; l < pyr.num_levels; ++l) {
        GpuPlaneU8& dst_u8       = pyr.u8_levels[l];
        const bool need_float_out = (l + 1 < pyr.num_levels);
        GpuPlane& dst_tmp         = (l & 1) ? tmp_a : tmp_b;
        float* dst_f_ptr          = need_float_out ? dst_tmp.ptr : nullptr;
        int dst_f_stride          = need_float_out ? dst_tmp.stride : 0;

        dim3 grid((dst_u8.width + block.x - 1) / block.x, (dst_u8.height + block.y - 1) / block.y);
        hipLaunchKernelGGL(pyr_down_2x_kernel, grid, block, 0, stream,
                           src_ptr, src_stride, src_w, src_h,
                           dst_f_ptr, dst_f_stride,
                           dst_u8.ptr, dst_u8.stride,
                           dst_u8.width, dst_u8.height);

        src_ptr    = dst_tmp.ptr;
        src_stride = dst_tmp.stride;
        src_w      = dst_u8.width;
        src_h      = dst_u8.height;
    }
}

} // namespace kernels
} // namespace qtgmc
