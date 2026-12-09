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
//    Includes soft scene-change / large-diff protection matching TemporalSoften(..., 28, 2)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void binomial_tr0_1_kernel(const float* __restrict__ fm1, int sm1,
                           const float* __restrict__ f0,  int s0,
                           const float* __restrict__ fp1, int sp1,
                           float* __restrict__ dst, int ds,
                           int w, int h, float scene_thresh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v0  = f0[y * s0 + x];
    float vm1 = fm1[y * sm1 + x];
    float vp1 = fp1[y * sp1 + x];

    // Exact QTGMC binomial [1, 2, 1] / 4 (with graceful fallback on huge pixel jump)
    float wm1 = (fabsf(vm1 - v0) <= scene_thresh * 4.0f) ? 1.0f : 0.0f;
    float wp1 = (fabsf(vp1 - v0) <= scene_thresh * 4.0f) ? 1.0f : 0.0f;
    float num = wm1 * vm1 + 2.0f * v0 + wp1 * vp1;
    float den = wm1 + 2.0f + wp1;
    dst[y * ds + x] = num / den;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void binomial_tr0_2_kernel(const float* __restrict__ fm2, int sm2,
                           const float* __restrict__ fm1, int sm1,
                           const float* __restrict__ f0,  int s0,
                           const float* __restrict__ fp1, int sp1,
                           const float* __restrict__ fp2, int sp2,
                           float* __restrict__ dst, int ds,
                           int w, int h, float scene_thresh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v0  = f0[y * s0 + x];
    float vm2 = fm2[y * sm2 + x];
    float vm1 = fm1[y * sm1 + x];
    float vp1 = fp1[y * sp1 + x];
    float vp2 = fp2[y * sp2 + x];

    float th  = scene_thresh * 4.0f;
    float wm1 = (fabsf(vm1 - v0) <= th) ? 4.0f : 0.0f;
    float wp1 = (fabsf(vp1 - v0) <= th) ? 4.0f : 0.0f;
    // Gate ±2 taps on ±1 so pre-cut frames cannot leak across a scene cut
    float wm2 = (wm1 > 0.0f && fabsf(vm2 - v0) <= th) ? 1.0f : 0.0f;
    float wp2 = (wp1 > 0.0f && fabsf(vp2 - v0) <= th) ? 1.0f : 0.0f;

    float num = wm2 * vm2 + wm1 * vm1 + 6.0f * v0 + wp1 * vp1 + wp2 * vp2;
    float den = wm2 + wm1 + 6.0f + wp1 + wp2;
    dst[y * ds + x] = num / den;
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

    // Exact QTGMC restore LUT (bit-depth scaled deadzone = 255 / max_val):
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
__device__ __forceinline__ float apply_dither_luma_rebuild(float x, float s0, float c) {
    float k = (s0 - 1.0f) * c;
    if (c <= 1e-6f || fabsf(k) < 1e-6f) return fminf(fmaxf(x, 0.0f), 255.0f);
    float t = fminf(fmaxf(x * (1.0f / 255.0f), 0.0f), 1.0f);
    float cp1 = 1.0f + c;
    float y = k * (cp1 - (cp1 * c) / (t + c)) + t * (1.0f - k);
    return fminf(fmaxf(y * 255.0f, 0.0f), 255.0f);
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void luma_rebuild_only_kernel(const float* __restrict__ src, int ss,
                              float* __restrict__ dst, int sd,
                              int w, int h, float s0, float c) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * sd + x] = apply_dither_luma_rebuild(src[y * ss + x], s0, c);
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
                                 bool apply_luma_rebuild) {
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
    if (apply_luma_rebuild) {
        out = apply_dither_luma_rebuild(out, luma_str, luma_amp);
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
    dst[y * ds + x] = acc;
    dst_u8[y * ds_u8 + x] = static_cast<uint8_t>(fminf(fmaxf(acc, 0.0f), 255.0f) + 0.5f);
}

// ============================================================================
// Launchers
// ============================================================================
void launch_binomial_temporal_smooth(const GpuPlane* const* frames, int tr0,
                                     GpuPlane& dst, float scene_thresh, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);

    if (tr0 <= 0) {
        launch_copy_plane(*frames[0], dst, stream);
    } else if (tr0 == 1) {
        hipLaunchKernelGGL(binomial_tr0_1_kernel, grid, block, 0, stream,
                           frames[0]->ptr, frames[0]->stride,
                           frames[1]->ptr, frames[1]->stride,
                           frames[2]->ptr, frames[2]->stride,
                           dst.ptr, dst.stride, dst.width, dst.height, scene_thresh);
    } else {
        hipLaunchKernelGGL(binomial_tr0_2_kernel, grid, block, 0, stream,
                           frames[0]->ptr, frames[0]->stride,
                           frames[1]->ptr, frames[1]->stride,
                           frames[2]->ptr, frames[2]->stride,
                           frames[3]->ptr, frames[3]->stride,
                           frames[4]->ptr, frames[4]->stride,
                           dst.ptr, dst.stride, dst.width, dst.height, scene_thresh);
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
                         hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    if (pp_mode <= 0) {
        if (apply_luma_rebuild && fabsf(luma_str - 1.0f) > 1e-4f) {
            hipLaunchKernelGGL(luma_rebuild_only_kernel, grid, block, 0, stream,
                               repair0.ptr, repair0.stride, dst.ptr, dst.stride,
                               dst.width, dst.height, luma_str, luma_amp);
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
                       luma_str, luma_amp, apply_luma_rebuild);
}

void launch_build_pyramid(const GpuPlane& base, GpuPyramid& pyr, hipStream_t stream) {
    pyr.levels[0] = base;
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

    for (int l = 1; l < pyr.num_levels; ++l) {
        const GpuPlane& src = pyr.levels[l - 1];
        GpuPlane& dst       = pyr.levels[l];
        GpuPlaneU8& dst_u8  = pyr.u8_levels[l];
        dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
        hipLaunchKernelGGL(pyr_down_2x_kernel, grid, block, 0, stream,
                           src.ptr, src.stride, src.width, src.height,
                           dst.ptr, dst.stride,
                           dst_u8.ptr, dst_u8.stride,
                           dst.width, dst.height);
    }
}

} // namespace kernels
} // namespace qtgmc
