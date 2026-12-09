#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float ld_c(const float* __restrict__ p, int s, int w, int h, int x, int y) {
    return p[clamp_i(y, 0, h - 1) * s + clamp_i(x, 0, w - 1)];
}

// ============================================================================
// 1. Fused LDS-Tiled Resharpen Kernel (SMode = 1 or 2, with Precise clamping)
//    Computes vertical min/max average ONCE per pixel into a (32+2)x(8+2) tile
//    (cuts SMode=2 global loads from 27/pixel down to ~1.3/pixel!)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void resharpen_kernel(const float* __restrict__ src, int ss,
                      float* __restrict__ dst, int sd,
                      int w, int h, int smode, float sharp_adj, bool precise) {
    __shared__ float s_vr[10][34];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int bx0 = blockIdx.x * 32;
    const int by0 = blockIdx.y * 8;
    const int x   = bx0 + tx;
    const int y   = by0 + ty;

    if (smode == 0 || sharp_adj == 0.0f) {
        if (x < w && y < h) dst[y * sd + x] = src[y * ss + x];
        return;
    }

    for (int idx = tid; idx < 340; idx += 256) {
        int ly = idx / 34;
        int lx = idx - ly * 34;
        int gx = clamp_i(bx0 + lx - 1, 0, w - 1);
        int gy = clamp_i(by0 + ly - 1, 0, h - 1);

        float c = src[gy * ss + gx];
        if (smode != 1) {
            float u = ld_c(src, ss, w, h, gx, gy - 1);
            float d = ld_c(src, ss, w, h, gx, gy + 1);
            float vr = 0.5f * (fmaxf(c, fmaxf(u, d)) + fminf(c, fminf(u, d)));
            if (precise) {
                if (vr < c)      vr = fminf(vr + 1.0f, c);
                else if (vr > c) vr = fmaxf(vr - 1.0f, c);
            }
            c = vr;
        }
        s_vr[ly][lx] = c;
    }
    __syncthreads();

    if (x >= w || y >= h) return;

    float center = src[y * ss + x];
    // RemoveGrain(11/12): 3x3 binomial Gaussian [1,2,1; 2,4,2; 1,2,1] / 16
    float blur =
        1.0f * s_vr[ty    ][tx] + 2.0f * s_vr[ty    ][tx + 1] + 1.0f * s_vr[ty    ][tx + 2] +
        2.0f * s_vr[ty + 1][tx] + 4.0f * s_vr[ty + 1][tx + 1] + 2.0f * s_vr[ty + 1][tx + 2] +
        1.0f * s_vr[ty + 2][tx] + 2.0f * s_vr[ty + 2][tx + 1] + 1.0f * s_vr[ty + 2][tx + 2];
    blur *= 0.0625f;

    float out = center + (center - blur) * sharp_adj;
    dst[y * sd + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 2. BackBlend (Sbb = 1, 2, 3): thin - GaussBlur(RemoveGrain12(thin - lossed1))
//    Exact 7-tap separable convolution of RG12 [1,2,1]/4 with Gaussian sigma=1.0
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void backblend_diff_h_kernel(const float* __restrict__ shp, int ss,
                             const float* __restrict__ raw, int sr,
                             float* __restrict__ tmp, int st, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    auto d = [&](int dx) {
        int xx = clamp_i(x + dx, 0, w - 1);
        return shp[y * ss + xx] - raw[y * sr + xx];
    };
    tmp[y * st + x] = 0.01534f * (d(-3) + d(3)) +
                      0.09187f * (d(-2) + d(2)) +
                      0.23466f * (d(-1) + d(1)) +
                      0.31626f *  d(0);
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void backblend_v_sub_kernel(const float* __restrict__ shp, int ss,
                            const float* __restrict__ tmp, int st,
                            float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    auto t = [&](int dy) { return tmp[clamp_i(y + dy, 0, h - 1) * st + x]; };
    float bdiff = 0.01534f * (t(-3) + t(3)) +
                  0.09187f * (t(-2) + t(2)) +
                  0.23466f * (t(-1) + t(1)) +
                  0.31626f *  t(0);
    float out = shp[y * ss + x] - bdiff;
    dst[y * sd + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 3. Sharpness Limiting (Temporal SLMode 2/4 & Spatial SLMode 1/3)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void sharp_limit_temporal_kernel(const float* __restrict__ src,  int ss,
                                 const float* __restrict__ tmin, int smn,
                                 const float* __restrict__ tmax, int smx,
                                 float* __restrict__ dst,        int sd,
                                 int w, int h, float sovs) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v  = src[y * ss + x];
    float lo = tmin[y * smn + x] - sovs;
    float hi = tmax[y * smx + x] + sovs;
    dst[y * sd + x] = fminf(fmaxf(v, fmaxf(0.0f, lo)), fminf(255.0f, hi));
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void sharp_limit_spatial_kernel(const float* __restrict__ src, int ss,
                                const float* __restrict__ ref, int sr,
                                float* __restrict__ dst,       int sd,
                                int w, int h, int rad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float r0   = ref[y * sr + x];
    float rmin = r0;
    float rmax = r0;
    for (int dy = -rad; dy <= rad; ++dy) {
        int yy = clamp_i(y + dy, 0, h - 1);
        for (int dx = -rad; dx <= rad; ++dx) {
            int xx = clamp_i(x + dx, 0, w - 1);
            float rv = ref[yy * sr + xx];
            rmin = fminf(rmin, rv);
            rmax = fmaxf(rmax, rv);
        }
    }
    float v = src[y * ss + x];
    dst[y * sd + x] = fminf(fmaxf(v, rmin), rmax);
}

// ============================================================================
// 4. SourceMatch Helpers
// ============================================================================
__global__ void source_match_update_kernel(const float* __restrict__ orig,  int so,
                                           const float* __restrict__ deint, int sd_in,
                                           float* __restrict__ dst,         int sd_out,
                                           int w, int h, int parity, float err_adj) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if ((y & 1) == parity) {
        float p0 = orig[y * so + x];
        float p1 = deint[y * sd_in + x];
        float p0_new = p0 + (p0 - p1) * err_adj;
        dst[y * sd_out + x] = fminf(fmaxf(p0_new, 0.0f), 255.0f);
    } else {
        dst[y * sd_out + x] = orig[y * so + x];
    }
}

__global__ void source_match_enhance_kernel(const float* __restrict__ src, int ss,
                                            float* __restrict__ dst, int sd,
                                            int w, int h, float enhance) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float c = src[y * ss + x];
    float blur =
        1.0f * ld_c(src, ss, w, h, x - 1, y - 1) + 2.0f * ld_c(src, ss, w, h, x, y - 1) + 1.0f * ld_c(src, ss, w, h, x + 1, y - 1) +
        2.0f * ld_c(src, ss, w, h, x - 1, y    ) + 4.0f * c                             + 2.0f * ld_c(src, ss, w, h, x + 1, y    ) +
        1.0f * ld_c(src, ss, w, h, x - 1, y + 1) + 2.0f * ld_c(src, ss, w, h, x, y + 1) + 1.0f * ld_c(src, ss, w, h, x + 1, y + 1);
    blur *= 0.0625f;
    dst[y * sd + x] = fminf(fmaxf(c + (c - blur) * enhance, 0.0f), 255.0f);
}

// Single-pass authentic SourceMatch=2/3 residual difference interpolation + anti-combing merge
__global__ void source_match_refine_kernel(const float* __restrict__ orig, int so,
                                           const float* __restrict__ base, int sb,
                                           float* __restrict__ dst,        int sd,
                                           int w, int h, int parity, float weight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float b = base[y * sb + x];
    if ((y & 1) == parity) {
        float d = orig[y * so + x] - b;
        dst[y * sd + x] = fminf(fmaxf(b + weight * d, 0.0f), 255.0f);
        return;
    }

    auto clamp_fy = [&](int yy) {
        if (h <= 1) return 0;
        int max_y = ((h - 1 - parity) >= 0) ? (parity + ((h - 1 - parity) & ~1)) : parity;
        if (yy < parity) return parity;
        if (yy > max_y)  return max_y;
        return yy;
    };

    int ym3 = clamp_fy(y - 3);
    int ym1 = clamp_fy(y - 1);
    int yp1 = clamp_fy(y + 1);
    int yp3 = clamp_fy(y + 3);

    float d_m3 = orig[ym3 * so + x] - base[ym3 * sb + x];
    float d_m1 = orig[ym1 * so + x] - base[ym1 * sb + x];
    float d_p1 = orig[yp1 * so + x] - base[yp1 * sb + x];
    float d_p3 = orig[yp3 * so + x] - base[yp3 * sb + x];

    // Signed Catmull-Rom residual interpolation strictly bounded to [d_m1, d_p1] (zero combing!)
    float d_interp = (-d_m3 + 9.0f * (d_m1 + d_p1) - d_p3) * 0.0625f;
    float d_lo = fminf(d_m1, d_p1);
    float d_hi = fmaxf(d_m1, d_p1);
    d_interp = fminf(fmaxf(d_interp, d_lo), d_hi);

    dst[y * sd + x] = fminf(fmaxf(b + weight * d_interp, 0.0f), 255.0f);
}

// ============================================================================
// 4b. QTGMC SVThin (VapourSynth qtgmc.py lines 1022-1037, luma plane only)
//     Thins 1-pixel horizontal edges widened into neighboring field lines
// ============================================================================
__global__ void svthin_h_kernel(const float* __restrict__ lossed1, int sl,
                                float* __restrict__ tmp, int st,
                                int w, int h, float scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    auto med3 = [](float a, float b, float c) {
        return fmaxf(fminf(a, b), fminf(fmaxf(a, b), c));
    };
    auto vmd = [&](int xx) -> float {
        float c = ld_c(lossed1, sl, w, h, xx, y);
        float u = ld_c(lossed1, sl, w, h, xx, y - 1);
        float d = ld_c(lossed1, sl, w, h, xx, y + 1);
        return (med3(u, c, d) - c) * scale;
    };

    // Horizontal [1, 2, 1] / 4 blur of vertical median difference
    tmp[y * st + x] = 0.25f * (vmd(x - 1) + 2.0f * vmd(x) + vmd(x + 1));
}

__global__ void svthin_apply_kernel(const float* __restrict__ resharp, int sr,
                                    const float* __restrict__ tmp,     int st,
                                    float* __restrict__ dst,           int sd,
                                    int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float c = tmp[y * st + x];
    float b3 =
        1.0f * ld_c(tmp, st, w, h, x - 1, y - 1) + 2.0f * ld_c(tmp, st, w, h, x, y - 1) + 1.0f * ld_c(tmp, st, w, h, x + 1, y - 1) +
        2.0f * ld_c(tmp, st, w, h, x - 1, y    ) + 4.0f * c                             + 2.0f * ld_c(tmp, st, w, h, x + 1, y    ) +
        1.0f * ld_c(tmp, st, w, h, x - 1, y + 1) + 2.0f * ld_c(tmp, st, w, h, x, y + 1) + 1.0f * ld_c(tmp, st, w, h, x + 1, y + 1);
    b3 *= 0.0625f;

    float neighbor_d = (fabsf(b3) > fabsf(c)) ? b3 : 0.0f;
    dst[y * sd + x] = fminf(fmaxf(resharp[y * sr + x] + neighbor_d, 0.0f), 255.0f);
}

__global__ void add_diff_kernel(const float* __restrict__ a, int sa,
                                const float* __restrict__ b, int sb,
                                float* __restrict__ dst, int sd, int w, int h, float sign) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float v = a[y * sa + x] + sign * b[y * sb + x];
    dst[y * sd + x] = (sign > 0.0f) ? fminf(fmaxf(v, 0.0f), 255.0f) : v;
}

// ============================================================================
// 5. QTGMC_MakeLossless (Inject exact source lines + vertical median cleanup)
// ============================================================================
__global__ void make_lossless_weave_kernel(const float* __restrict__ deint, int sd_in,
                                           const float* __restrict__ orig,  int so,
                                           float* __restrict__ tmp,         int st,
                                           int w, int h, int parity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    tmp[y * st + x] = ((y & 1) == parity) ? orig[y * so + x] : deint[y * sd_in + x];
}

__global__ void make_lossless_clean_kernel(const float* __restrict__ weaved, int sw,
                                           float* __restrict__ dst,          int sd,
                                           int w, int h, int parity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float c = weaved[y * sw + x];
    if ((y & 1) == parity) {
        // Keep exact original source lines verbatim (true lossless!)
        dst[y * sd + x] = c;
        return;
    }

    auto med3 = [](float a, float b, float d) {
        return fmaxf(fminf(a, b), fminf(fmaxf(a, b), d));
    };

    auto vmed_diff = [&](int yy) -> float {
        float vc = ld_c(weaved, sw, w, h, x, yy);
        float vu = ld_c(weaved, sw, w, h, x, yy - 1);
        float vd = ld_c(weaved, sw, w, h, x, yy + 1);
        return vc - med3(vu, vc, vd);
    };

    float d_curr = vmed_diff(y);
    float d_up   = vmed_diff(y - 2);
    float d_dn   = vmed_diff(y + 2);
    float d_med  = med3(d_up, d_curr, d_dn);

    // Same-sign smaller magnitude check (QTGMC.avsi line 1208)
    float fix = 0.0f;
    if (d_med * d_curr > 0.0f) {
        fix = (fabsf(d_med) < fabsf(d_curr)) ? d_med : d_curr;
    }
    dst[y * sd + x] = fminf(fmaxf(c - fix, 0.0f), 255.0f);
}

// ============================================================================
// Launchers
// ============================================================================
void launch_resharpen(const GpuPlane& src, GpuPlane& dst,
                      int smode, float sharp_adj, bool precise, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(resharpen_kernel, grid, block, 0, stream,
                       src.ptr, src.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, smode, sharp_adj, precise);
}

void launch_backblend(const GpuPlane& sharpened, const GpuPlane& unsharpened,
                      GpuPlane& dst, GpuPlane& tmp, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(backblend_diff_h_kernel, grid, block, 0, stream,
                       sharpened.ptr, sharpened.stride, unsharpened.ptr, unsharpened.stride,
                       tmp.ptr, tmp.stride, dst.width, dst.height);
    hipLaunchKernelGGL(backblend_v_sub_kernel, grid, block, 0, stream,
                       sharpened.ptr, sharpened.stride, tmp.ptr, tmp.stride,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_sharp_limit_temporal(const GpuPlane& src, const GpuPlane& tmin,
                                 const GpuPlane& tmax, GpuPlane& dst,
                                 float sovs, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(sharp_limit_temporal_kernel, grid, block, 0, stream,
                       src.ptr, src.stride, tmin.ptr, tmin.stride, tmax.ptr, tmax.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, sovs);
}

void launch_sharp_limit_spatial(const GpuPlane& src, const GpuPlane& edi_ref,
                                GpuPlane& dst, int slrad, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    int rad = (slrad > 1) ? 2 : 1;
    hipLaunchKernelGGL(sharp_limit_spatial_kernel, grid, block, 0, stream,
                       src.ptr, src.stride, edi_ref.ptr, edi_ref.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, rad);
}

void launch_source_match_update(const GpuPlane& src_orig, const GpuPlane& deint,
                                GpuPlane& dst_updated, int parity,
                                float error_adjust, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst_updated.width + block.x - 1) / block.x,
              (dst_updated.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(source_match_update_kernel, grid, block, 0, stream,
                       src_orig.ptr, src_orig.stride, deint.ptr, deint.stride,
                       dst_updated.ptr, dst_updated.stride,
                       dst_updated.width, dst_updated.height, parity, error_adjust);
}

void launch_source_match_enhance(const GpuPlane& match1, GpuPlane& dst,
                                 float match_enhance, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(source_match_enhance_kernel, grid, block, 0, stream,
                       match1.ptr, match1.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, match_enhance);
}

void launch_source_match_refine(const GpuPlane& src_orig, const GpuPlane& base,
                                GpuPlane& dst, int parity, float weight,
                                hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(source_match_refine_kernel, grid, block, 0, stream,
                       src_orig.ptr, src_orig.stride, base.ptr, base.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, parity, weight);
}

void launch_svthin(const GpuPlane& lossed1, const GpuPlane& resharp,
                   GpuPlane& dst, GpuPlane& tmp, float sv_thin, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(svthin_h_kernel, grid, block, 0, stream,
                       lossed1.ptr, lossed1.stride, tmp.ptr, tmp.stride,
                       dst.width, dst.height, sv_thin * 6.0f);
    hipLaunchKernelGGL(svthin_apply_kernel, grid, block, 0, stream,
                       resharp.ptr, resharp.stride, tmp.ptr, tmp.stride,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_sub_diff(const GpuPlane& a, const GpuPlane& b,
                     GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(add_diff_kernel, grid, block, 0, stream,
                       a.ptr, a.stride, b.ptr, b.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, -1.0f);
}

void launch_make_lossless(const GpuPlane& deint, const GpuPlane& src_orig,
                          GpuPlane& dst, GpuPlane& tmp, int parity, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(make_lossless_weave_kernel, grid, block, 0, stream,
                       deint.ptr, deint.stride, src_orig.ptr, src_orig.stride,
                       tmp.ptr, tmp.stride, dst.width, dst.height, parity);
    hipLaunchKernelGGL(make_lossless_clean_kernel, grid, block, 0, stream,
                       tmp.ptr, tmp.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, parity);
}

} // namespace kernels
} // namespace qtgmc
