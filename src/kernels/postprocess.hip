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

// Streaming rank-2 tracker: after pushing a multiset, mn1/mn2 hold its smallest and
// 2nd smallest value and mx1/mx2 its largest and 2nd largest (duplicates counted,
// identical to sorted[1] / sorted[n-2] of the RgTools sort networks). Branchless.
__device__ __forceinline__ void pp_push_rank2(float v, float& mn1, float& mn2,
                                              float& mx1, float& mx2) {
    mn2 = fminf(mn2, fmaxf(mn1, v));
    mn1 = fminf(mn1, v);
    mx2 = fmaxf(mx2, fminf(mx1, v));
    mx1 = fmaxf(mx1, v);
}

#define PP_RANK2_INIT(mn1, mn2, mx1, mx2) \
    float mn1 = 1.0e30f, mn2 = 1.0e30f, mx1 = -1.0e30f, mx2 = -1.0e30f

// Field-domain line index clamp: the field consisting of frame rows with
// (y & 1) == fpar has field rows fy = 0..nf-1 at frame rows y = fpar + 2*fy.
__device__ __forceinline__ int pp_field_rows(int h, int fpar) {
    return (h - fpar + 1) >> 1;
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

// SLRad <= 1: src.Repair(edi, 1) -> clamp src to [min, max] of the 3x3 edi window
// (centre included). Reads src only at the centre, so it is safe for any dst.
__global__ QTGMC_LAUNCH_BOUNDS_2D
void sharp_limit_spatial_kernel(const float* __restrict__ src, int ss,
                                const float* __restrict__ ref, int sr,
                                float* __restrict__ dst,       int sd,
                                int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float r0   = ref[y * sr + x];
    float rmin = r0;
    float rmax = r0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = clamp_i(y + dy, 0, h - 1);
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = clamp_i(x + dx, 0, w - 1);
            float rv = ref[yy * sr + xx];
            rmin = fminf(rmin, rv);
            rmax = fmaxf(rmax, rv);
        }
    }
    float v = src[y * ss + x];
    dst[y * sd + x] = fminf(fmaxf(v, rmin), rmax);
}

// SLRad > 1 (D-5, QTGMC.avsi:932/962, qtgmc.py:1046-1050/1092-1096):
//     out = src.Repair( src.Repair(edi, 12), 1 )
// Repair mode 12: lo/hi = 2nd smallest / 2nd largest of the 8 edi neighbours
// (centre excluded), widened by the edi centre; tmp = clamp(src, lo, hi).
// Repair mode 1 : out = clamp(src, min/max of the 3x3 tmp window, centre included).
//
// Fused single pass with a 32x8 block (launcher-enforced):
//   s_ref: edi on rows y0-2..y0+9, cols x0-2..x0+33  (12 x 36)
//   s_tmp: tmp on rows y0-1..y0+8, cols x0-1..x0+32  (10 x 34)
// Every tile entry is evaluated at its edge-CLAMPED image coordinate and every read
// indexes the previous tile with clamped neighbour coordinates. This reproduces the
// two-pass result exactly, including at the borders: pass 2 reads tmp(clamp(p)),
// and tmp(clamp(p)) itself reads edi at clamp(clamp(p) +- 1). Clamping only moves a
// coordinate inward, so every index used stays inside the tiles while x0 < w, y0 < h.
// Requires src != dst (src is read in the 3x3 halo); the pipeline guarantees it.
__global__ QTGMC_LAUNCH_BOUNDS_2D
void sharp_limit_spatial_r2_kernel(const float* __restrict__ src, int ss,
                                   const float* __restrict__ ref, int sr,
                                   float* __restrict__ dst,       int sd,
                                   int w, int h) {
    constexpr int TW = 32, TH = 8;
    constexpr int RW = TW + 4, RH = TH + 4;   // edi tile
    constexpr int MW = TW + 2, MH = TH + 2;   // tmp tile
    __shared__ float s_ref[RH][RW];
    __shared__ float s_tmp[MH][MW];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * TW + tx;
    const int x0  = blockIdx.x * TW;
    const int y0  = blockIdx.y * TH;

    // Stage 1: edi tile (origin x0-2, y0-2)
    for (int idx = tid; idx < RH * RW; idx += TW * TH) {
        int ly = idx / RW;
        int lx = idx - ly * RW;
        int gx = clamp_i(x0 - 2 + lx, 0, w - 1);
        int gy = clamp_i(y0 - 2 + ly, 0, h - 1);
        s_ref[ly][lx] = ref[gy * sr + gx];
    }
    __syncthreads();

    // Stage 2: tmp = Repair(src, edi, 12) (origin x0-1, y0-1)
    for (int idx = tid; idx < MH * MW; idx += TW * TH) {
        int ly = idx / MW;
        int lx = idx - ly * MW;
        int cx = clamp_i(x0 - 1 + lx, 0, w - 1);
        int cy = clamp_i(y0 - 1 + ly, 0, h - 1);

        PP_RANK2_INIT(mn1, mn2, mx1, mx2);
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int ry = clamp_i(cy + dy, 0, h - 1) - (y0 - 2);
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int rx = clamp_i(cx + dx, 0, w - 1) - (x0 - 2);
                pp_push_rank2(s_ref[ry][rx], mn1, mn2, mx1, mx2);
            }
        }
        float rc = s_ref[cy - (y0 - 2)][cx - (x0 - 2)];
        float lo = fminf(mn2, rc);
        float hi = fmaxf(mx2, rc);
        s_tmp[ly][lx] = fminf(fmaxf(src[cy * ss + cx], lo), hi);
    }
    __syncthreads();

    const int x = x0 + tx;
    const int y = y0 + ty;
    if (x >= w || y >= h) return;

    // Stage 3: out = Repair(src, tmp, 1)
    float tmin = 1.0e30f, tmax = -1.0e30f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int my = clamp_i(y + dy, 0, h - 1) - (y0 - 1);
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int mx = clamp_i(x + dx, 0, w - 1) - (x0 - 1);
            float tv = s_tmp[my][mx];
            tmin = fminf(tmin, tv);
            tmax = fmaxf(tmax, tv);
        }
    }
    dst[y * sd + x] = fminf(fmaxf(src[y * ss + x], tmin), tmax);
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

    if ((y & 1) == parity && err_adj > 0.0f) {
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

// +128-centered difference helpers (QTGMC 8-bit mt_makediff / mt_adddiff) and the full-frame
// SourceMatch extrapolation (match3Update). Plain per-pixel ops over the whole plane.
__global__ void make_diff_centered_kernel(const float* __restrict__ a, int sa,
                                          const float* __restrict__ b, int sb,
                                          float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * sd + x] = fminf(fmaxf(a[y * sa + x] - b[y * sb + x] + 128.0f, 0.0f), 255.0f);
}

__global__ void add_diff_centered_kernel(const float* __restrict__ a, int sa,
                                         const float* __restrict__ d, int sdd,
                                         float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * sd + x] = fminf(fmaxf(a[y * sa + x] + d[y * sdd + x] - 128.0f, 0.0f), 255.0f);
}

__global__ void sm_extrapolate_kernel(const float* __restrict__ xs, int sx,
                                      const float* __restrict__ ys, int sy,
                                      float* __restrict__ dst, int sd, int w, int h, float adj) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    dst[y * sd + x] = fminf(fmaxf(xs[y * sx + x] * (adj + 1.0f) - ys[y * sy + x] * adj, 0.0f), 255.0f);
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
        // vertMedD is a clip centered at range_half in the reference, so it saturates like one
        return fminf(fmaxf((med3(u, c, d) - c) * scale, -128.0f), 127.0f);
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

// QTGMC_MakeLossless cleanup (QTGMC.avsi:1205-1211, qtgmc.py:1390-1410), all in the
// "new" field (frame rows with (y & 1) != parity, field row fy at y = opp + 2*fy):
//   vmNewDiff1 = processed - VerticalCleaner(processed)          (frame-domain 3-tap median)
//   vmNewDiff2 = lutxy(VerticalCleaner(vmNewDiff1), vmNewDiff1)   (field-domain 3-tap median;
//                m*d < 0 ? 0 : (|m| < |d| ? m : d))
//   vmNewDiff3 = vmNewDiff2.Repair(vmNewDiff2.RemoveGrain(2), 1)
//                RG2: clamp centre to 2nd min / 2nd max of its 8 neighbours;
//                Repair 1: clamp vmNewDiff2 to min/max of the 3x3 RG2 window (centre incl.)
//   new lines  = processed - vmNewDiff3 ; source lines are copied verbatim.
//
// Fused single pass, one thread per (x, field row), 32x8 block (launcher-enforced):
//   s_d1: vmNewDiff1 on field rows f0-3..f0+10, cols x0-2..x0+33 (14 x 36)
//   s_d2: vmNewDiff2 on field rows f0-2..f0+9,  cols x0-2..x0+33 (12 x 36)
//   s_rg: RG2        on field rows f0-1..f0+8,  cols x0-1..x0+32 (10 x 34)
// Each tile entry is evaluated at its CLAMPED field/column coordinate and every read
// uses clamped neighbour coordinates, so the result is identical to running the
// three clip operations as separate passes with edge clamping (vertical neighbours
// are clamped inside the field, never onto a source line). Only weaved rows of the
// known source parity are read as the 1-row neighbours of the frame-domain median,
// exactly as VerticalCleaner on the woven clip does.
__global__ QTGMC_LAUNCH_BOUNDS_2D
void make_lossless_clean_kernel(const float* __restrict__ weaved, int sw,
                                float* __restrict__ dst,          int sd,
                                int w, int h, int parity) {
    constexpr int TW  = 32, TH = 8;
    constexpr int D1W = TW + 4, D1H = TH + 6;
    constexpr int D2W = TW + 4, D2H = TH + 4;
    constexpr int RGW = TW + 2, RGH = TH + 2;
    __shared__ float s_d1[D1H][D1W];
    __shared__ float s_d2[D2H][D2W];
    __shared__ float s_rg[RGH][RGW];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * TW + tx;
    const int x0  = blockIdx.x * TW;
    const int f0  = blockIdx.y * TH;
    const int x   = x0 + tx;
    const int fy  = f0 + ty;

    const int opp = parity ^ 1;
    const int nf  = pp_field_rows(h, opp);

    // Keep exact original source lines verbatim (true lossless!)
    if (x < w) {
        int ys = parity + 2 * fy;
        if (ys < h) dst[ys * sd + x] = weaved[ys * sw + x];
    }
    if (f0 >= nf) return;   // block-uniform: this tile holds no new-field rows

    auto med3 = [](float a, float b, float d) {
        return fmaxf(fminf(a, b), fminf(fmaxf(a, b), d));
    };
    auto cf_ = [&](int f) { return clamp_i(f, 0, nf - 1); };
    auto cx_ = [&](int xx) { return clamp_i(xx, 0, w - 1); };

    // Stage 1: vmNewDiff1 (origin f0-3, x0-2)
    for (int idx = tid; idx < D1H * D1W; idx += TW * TH) {
        int ly = idx / D1W;
        int lx = idx - ly * D1W;
        int cx = cx_(x0 - 2 + lx);
        int yy = opp + 2 * cf_(f0 - 3 + ly);
        float vc = weaved[yy * sw + cx];
        float vu = weaved[clamp_i(yy - 1, 0, h - 1) * sw + cx];
        float vd = weaved[clamp_i(yy + 1, 0, h - 1) * sw + cx];
        s_d1[ly][lx] = vc - med3(vu, vc, vd);
    }
    __syncthreads();

    // Stage 2: vmNewDiff2 (origin f0-2, x0-2; same columns as s_d1)
    for (int idx = tid; idx < D2H * D2W; idx += TW * TH) {
        int ly = idx / D2W;
        int lx = idx - ly * D2W;
        int cf = cf_(f0 - 2 + ly);
        int c  = cx_(x0 - 2 + lx) - (x0 - 2);
        float du = s_d1[cf_(cf - 1) - (f0 - 3)][c];
        float dc = s_d1[cf          - (f0 - 3)][c];
        float dd = s_d1[cf_(cf + 1) - (f0 - 3)][c];
        float m  = med3(du, dc, dd);
        s_d2[ly][lx] = (m * dc < 0.0f) ? 0.0f : ((fabsf(m) < fabsf(dc)) ? m : dc);
    }
    __syncthreads();

    // Stage 3: RemoveGrain(2) of vmNewDiff2 (origin f0-1, x0-1)
    for (int idx = tid; idx < RGH * RGW; idx += TW * TH) {
        int ly = idx / RGW;
        int lx = idx - ly * RGW;
        int cf = cf_(f0 - 1 + ly);
        int cx = cx_(x0 - 1 + lx);
        PP_RANK2_INIT(mn1, mn2, mx1, mx2);
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int ry = cf_(cf + dy) - (f0 - 2);
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                pp_push_rank2(s_d2[ry][cx_(cx + dx) - (x0 - 2)], mn1, mn2, mx1, mx2);
            }
        }
        float c = s_d2[cf - (f0 - 2)][cx - (x0 - 2)];
        s_rg[ly][lx] = fminf(fmaxf(c, mn2), mx2);
    }
    __syncthreads();

    if (x >= w || fy >= nf) return;

    // Stage 4: vmNewDiff3 = Repair(vmNewDiff2, RG2, 1)
    float rmin = 1.0e30f, rmax = -1.0e30f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int ry = cf_(fy + dy) - (f0 - 1);
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            float v = s_rg[ry][cx_(x + dx) - (x0 - 1)];
            rmin = fminf(rmin, v);
            rmax = fmaxf(rmax, v);
        }
    }
    float d2 = s_d2[fy - (f0 - 2)][x - (x0 - 2)];
    float d3 = fminf(fmaxf(d2, rmin), rmax);

    int yn = opp + 2 * fy;
    dst[yn * sd + x] = fminf(fmaxf(weaved[yn * sw + x] - d3, 0.0f), 255.0f);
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
    if (slrad > 1) {
        // Fused Repair(src, Repair(src, edi, 12), 1); kernel assumes a 32x8 block.
        hipLaunchKernelGGL(sharp_limit_spatial_r2_kernel, grid, block, 0, stream,
                           src.ptr, src.stride, edi_ref.ptr, edi_ref.stride,
                           dst.ptr, dst.stride, dst.width, dst.height);
    } else {
        hipLaunchKernelGGL(sharp_limit_spatial_kernel, grid, block, 0, stream,
                           src.ptr, src.stride, edi_ref.ptr, edi_ref.stride,
                           dst.ptr, dst.stride, dst.width, dst.height);
    }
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

void launch_make_diff_centered(const GpuPlane& a, const GpuPlane& b,
                               GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(make_diff_centered_kernel, grid, block, 0, stream,
                       a.ptr, a.stride, b.ptr, b.stride,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_add_diff_centered(const GpuPlane& a, const GpuPlane& d,
                              GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(add_diff_centered_kernel, grid, block, 0, stream,
                       a.ptr, a.stride, d.ptr, d.stride,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_sm_extrapolate(const GpuPlane& x, const GpuPlane& y, float adj,
                           GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(sm_extrapolate_kernel, grid, block, 0, stream,
                       x.ptr, x.stride, y.ptr, y.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, adj);
}

void launch_source_match_enhance(const GpuPlane& match1, GpuPlane& dst,
                                 float match_enhance, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(source_match_enhance_kernel, grid, block, 0, stream,
                       match1.ptr, match1.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, match_enhance);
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
    // Clean pass runs in the field domain: one thread row per field row pair
    // (source row parity+2*fy and new row (parity^1)+2*fy); 32x8 block required.
    int field_rows = (dst.height + 1) >> 1;
    dim3 grid_f((dst.width + block.x - 1) / block.x, (field_rows + block.y - 1) / block.y);
    hipLaunchKernelGGL(make_lossless_clean_kernel, grid_f, block, 0, stream,
                       tmp.ptr, tmp.stride, dst.ptr, dst.stride,
                       dst.width, dst.height, parity);
}

} // namespace kernels
} // namespace qtgmc
