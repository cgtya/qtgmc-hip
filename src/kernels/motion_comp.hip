#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// 4-tap Catmull-Rom 2D bicubic sampler for crisp motion-compensated subpixel interpolation
__device__ __forceinline__ float catmull_rom_4(float p0, float p1, float p2, float p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1) +
                   (-p0 + p2) * t +
                   (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                   (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

__device__ __forceinline__ float sample_bicubic(const float* __restrict__ p, int s,
                                                int w, int h, float fx, float fy) {
    if (!isfinite(fx) || !isfinite(fy)) {
        fx = 0.0f;
        fy = 0.0f;
    } else {
        fx = fminf(fmaxf(fx, -1.0f), static_cast<float>(w));
        fy = fminf(fmaxf(fy, -1.0f), static_cast<float>(h));
    }
    int x0 = static_cast<int>(floorf(fx));
    int y0 = static_cast<int>(floorf(fy));
    float tx = fx - static_cast<float>(x0);
    float ty = fy - static_cast<float>(y0);

    // Fast paths for exact integer & 1D axis-aligned coordinates
    if (tx == 0.0f && ty == 0.0f) {
        return p[clamp_i(y0, 0, h - 1) * s + clamp_i(x0, 0, w - 1)];
    }
    if (ty == 0.0f) {
        const float* r = p + clamp_i(y0, 0, h - 1) * s;
        float v = catmull_rom_4(r[clamp_i(x0 - 1, 0, w - 1)], r[clamp_i(x0, 0, w - 1)],
                                r[clamp_i(x0 + 1, 0, w - 1)], r[clamp_i(x0 + 2, 0, w - 1)], tx);
        return fminf(fmaxf(v, 0.0f), 255.0f);
    }
    if (tx == 0.0f) {
        int xx = clamp_i(x0, 0, w - 1);
        float v = catmull_rom_4(p[clamp_i(y0 - 1, 0, h - 1) * s + xx],
                                p[clamp_i(y0,     0, h - 1) * s + xx],
                                p[clamp_i(y0 + 1, 0, h - 1) * s + xx],
                                p[clamp_i(y0 + 2, 0, h - 1) * s + xx], ty);
        return fminf(fmaxf(v, 0.0f), 255.0f);
    }

    int xs[4] = {
        clamp_i(x0 - 1, 0, w - 1),
        clamp_i(x0,     0, w - 1),
        clamp_i(x0 + 1, 0, w - 1),
        clamp_i(x0 + 2, 0, w - 1)
    };

    float rows[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int yy = clamp_i(y0 - 1 + j, 0, h - 1);
        const float* r = p + yy * s;
        rows[j] = catmull_rom_4(r[xs[0]], r[xs[1]], r[xs[2]], r[xs[3]], tx);
    }
    float v = catmull_rom_4(rows[0], rows[1], rows[2], rows[3], ty);
    return fminf(fmaxf(v, 0.0f), 255.0f);
}

// Raised-cosine (Hann) window weight for smooth overlap-add between overlapping MV blocks
__device__ __forceinline__ float overlap_window_1d(float local_pos, float bs) {
    float u = (local_pos + 0.5f) / bs;
    return 0.5f - 0.5f * __cosf(6.28318530718f * u);
}

// Exact MVTools Wiener weight: max(0, (ThSAD^2 - SAD^2) / (ThSAD^2 + SAD^2))
__device__ __forceinline__ float mvtools_wiener_weight(float sad, float th_sad) {
    if (!(sad < th_sad)) return 0.0f;
    float s2 = sad * sad;
    float t2 = th_sad * th_sad;
    return (t2 - s2) / (t2 + s2 + 1e-6f);
}

// Precomputed 2x2 covering block indices & normalized Hann weights (computed ONCE per pixel
// instead of recomputing cosf() inside every reference frame loop!)
struct OverlapPatch {
    int   blk_idx[4];
    float win[4];
    int   count;

    __device__ __forceinline__ void init(int x, int y, float cx_scale, float cy_scale,
                                         int bx_cnt, int by_cnt, int bs, int step) {
        float lx = (static_cast<float>(x) + 0.5f) / cx_scale - 0.5f;
        float ly = (static_cast<float>(y) + 0.5f) / cy_scale - 0.5f;

        int b0x = clamp_i(static_cast<int>(floorf(lx)) / step, 0, bx_cnt - 1);
        int b0y = clamp_i(static_cast<int>(floorf(ly)) / step, 0, by_cnt - 1);
        int bx_min = max(0, b0x - 1);
        int bx_max = min(bx_cnt - 1, b0x);
        int by_min = max(0, b0y - 1);
        int by_max = min(by_cnt - 1, b0y);

        float fbs = static_cast<float>(bs);
        float wsum = 0.0f;
        count = 0;

        for (int by = by_min; by <= by_max; ++by) {
            float local_y = ly - static_cast<float>(by * step);
            if (local_y < 0.0f || local_y >= fbs) continue;
            float wy = overlap_window_1d(local_y, fbs);

            for (int bx = bx_min; bx <= bx_max; ++bx) {
                float local_x = lx - static_cast<float>(bx * step);
                if (local_x < 0.0f || local_x >= fbs) continue;
                float wx = overlap_window_1d(local_x, fbs);
                float w = wx * wy + 1e-7f;
                blk_idx[count] = by * bx_cnt + bx;
                win[count]     = w;
                wsum += w;
                ++count;
            }
        }

        if (count == 0) {
            blk_idx[0] = b0y * bx_cnt + b0x;
            win[0]     = 1.0f;
            count      = 1;
        } else {
            float inv_w = 1.0f / wsum;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < count) win[i] *= inv_w;
            }
        }
    }
};

// Evaluate overlap-add weighted sum (out_wval = sum(w_i * sample_i)) and total weight
// Uses MV deduplication across the 2x2 overlapping blocks so identical MVs sample only once!
__device__ __forceinline__ void eval_mc_overlap(
    const OverlapPatch& patch, int x, int y, float cx_scale, float cy_scale,
    const float* __restrict__ ref, int ref_stride, int w, int h,
    const MotionVector* __restrict__ mvs, const int* __restrict__ d_bad_blocks,
    int total_blks, float th_sad, int th_scd2,
    float& out_wval, float& out_weight)
{
    if (static_cast<int64_t>(*d_bad_blocks) * 255 >
        static_cast<int64_t>(total_blks) * static_cast<int64_t>(th_scd2)) {
        out_wval   = 0.0f;
        out_weight = 0.0f;
        return;
    }

    float acc_val = 0.0f;
    float acc_w   = 0.0f;
    float fx_base = static_cast<float>(x);
    float fy_base = static_cast<float>(y);

    float cached_dx[4];
    float cached_dy[4];
    float cached_smp[4];
    int   n_cached = 0;

    for (int i = 0; i < patch.count; ++i) {
        MotionVector mv = mvs[patch.blk_idx[i]];
        float w_sad = mvtools_wiener_weight(mv.sad, th_sad);
        if (w_sad <= 0.0f) continue;

        float sample = 0.0f;
        bool hit = false;
        for (int c = 0; c < n_cached; ++c) {
            if (cached_dx[c] == mv.dx && cached_dy[c] == mv.dy) {
                sample = cached_smp[c];
                hit = true;
                break;
            }
        }
        if (!hit) {
            sample = sample_bicubic(ref, ref_stride, w, h,
                                    fmaf(mv.dx, cx_scale, fx_base),
                                    fmaf(mv.dy, cy_scale, fy_base));
            cached_dx[n_cached]  = mv.dx;
            cached_dy[n_cached]  = mv.dy;
            cached_smp[n_cached] = sample;
            ++n_cached;
        }

        float ww = patch.win[i] * w_sad;
        acc_val = fmaf(ww, sample, acc_val);
        acc_w  += ww;
    }

    out_weight = acc_w;
    out_wval   = acc_val;
}

// ============================================================================
// 1. Fused MDegrain (TR = 1, 2, 3) + Direct QTGMC TR1 Binomial Mode
// ============================================================================
struct RefPack {
    const float*        ptr[6];     // b1, f1, b2, f2, b3, f3
    int                 stride[6];
    const MotionVector* mvs[6];
    const int*          bad[6];
};

__global__ QTGMC_LAUNCH_BOUNDS_2D
void mdegrain_kernel(const float* __restrict__ curr, int cs,
                     RefPack refs, int radius,
                     int w, int h, int bx_cnt, int by_cnt, int bs, int step,
                     float th_sad, int th_scd2, bool is_binomial_tr1,
                     float cx_scale, float cy_scale,
                     float* __restrict__ dst, int ds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v_curr = curr[y * cs + x];
    int total_blks = bx_cnt * by_cnt;

    // Precompute covering blocks & Hann overlap weights ONCE across all reference frames!
    OverlapPatch patch;
    patch.init(x, y, cx_scale, cy_scale, bx_cnt, by_cnt, bs, step);

    if (is_binomial_tr1) {
        float wvb1, wb1, wvf1, wf1;
        eval_mc_overlap(patch, x, y, cx_scale, cy_scale, refs.ptr[0], refs.stride[0], w, h,
                        refs.mvs[0], refs.bad[0], total_blks, th_sad, th_scd2, wvb1, wb1);
        eval_mc_overlap(patch, x, y, cx_scale, cy_scale, refs.ptr[1], refs.stride[1], w, h,
                        refs.mvs[1], refs.bad[1], total_blks, th_sad, th_scd2, wvf1, wf1);
        float d1 = (v_curr + wvb1 + wvf1) / (1.0f + wb1 + wf1);

        float out;
        if (radius == 1) {
            out = fmaf(0.75f, d1, 0.25f * v_curr);
        } else {
            float wvb2, wb2, wvf2, wf2;
            eval_mc_overlap(patch, x, y, cx_scale, cy_scale, refs.ptr[2], refs.stride[2], w, h,
                            refs.mvs[2], refs.bad[2], total_blks, th_sad, th_scd2, wvb2, wb2);
            eval_mc_overlap(patch, x, y, cx_scale, cy_scale, refs.ptr[3], refs.stride[3], w, h,
                            refs.mvs[3], refs.bad[3], total_blks, th_sad, th_scd2, wvf2, wf2);
            float d2 = (v_curr + wvb2 + wvf2) / (1.0f + wb2 + wf2);
            out = 0.75f * d1 + 0.1875f * d2 + 0.0625f * v_curr;
        }
        dst[y * ds + x] = fminf(fmaxf(out, 0.0f), 255.0f);
        return;
    }

    float num = v_curr;
    float den = 1.0f;
    int n_refs = radius * 2;
    for (int i = 0; i < n_refs; ++i) {
        float rwv, rw;
        eval_mc_overlap(patch, x, y, cx_scale, cy_scale, refs.ptr[i], refs.stride[i], w, h,
                        refs.mvs[i], refs.bad[i], total_blks, th_sad, th_scd2, rwv, rw);
        num += rwv;
        den += rw;
    }
    dst[y * ds + x] = fminf(fmaxf(num / den, 0.0f), 255.0f);
}

// ============================================================================
// 2. Fused Temporal Min/Max (tMin, tMax) over Motion-Compensated Neighbors
// ============================================================================
struct MinMaxRefPack {
    const float*        ptr[4];
    int                 stride[4];
    const MotionVector* mvs[4];
    const int*          bad[4];
};

__global__ QTGMC_LAUNCH_BOUNDS_2D
void temporal_minmax_kernel(const float* __restrict__ curr, int cs,
                            MinMaxRefPack refs, int num_refs,
                            int w, int h, int bx_cnt, int by_cnt, int bs, int step,
                            int th_scd2, float cx_scale, float cy_scale,
                            float* __restrict__ out_min, int s_min,
                            float* __restrict__ out_max, int s_max) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v_curr = curr[y * cs + x];
    float vmin = v_curr;
    float vmax = v_curr;

    // Select nearest block center (eliminates overlap/2 spatial shift)
    float lx = (static_cast<float>(x) + 0.5f) / cx_scale - 0.5f;
    float ly = (static_cast<float>(y) + 0.5f) / cy_scale - 0.5f;
    float half_ov = 0.5f * static_cast<float>(bs - step);
    int bx = clamp_i(static_cast<int>(floorf((lx - half_ov) / static_cast<float>(step))), 0, bx_cnt - 1);
    int by = clamp_i(static_cast<int>(floorf((ly - half_ov) / static_cast<float>(step))), 0, by_cnt - 1);
    int total_blks = bx_cnt * by_cnt;
    int blk_idx = by * bx_cnt + bx;

    for (int i = 0; i < num_refs; ++i) {
        if (static_cast<int64_t>(*refs.bad[i]) * 255 >
            static_cast<int64_t>(total_blks) * static_cast<int64_t>(th_scd2)) continue;
        MotionVector mv = refs.mvs[i][blk_idx];
        float s = sample_bicubic(refs.ptr[i], refs.stride[i], w, h,
                                 fmaf(mv.dx, cx_scale, static_cast<float>(x)),
                                 fmaf(mv.dy, cy_scale, static_cast<float>(y)));
        vmin = fminf(vmin, s);
        vmax = fmaxf(vmax, s);
    }

    out_min[y * s_min + x] = vmin;
    out_max[y * s_max + x] = vmax;
}

// ============================================================================
// Launchers
// ============================================================================
void launch_mdegrain(const GpuPlane& curr,
                     const GpuPlane* const* b_refs, const MotionField* const* b_mvs,
                     const GpuPlane* const* f_refs, const MotionField* const* f_mvs,
                     int radius, float th_sad, int th_scd2,
                     bool is_binomial_tr1, float chroma_scale_x, float chroma_scale_y,
                     GpuPlane& dst, hipStream_t stream) {
    if (radius <= 0) {
        launch_copy_plane(curr, dst, stream);
        return;
    }
    if (radius > 3) radius = 3;

    RefPack pack{};
    for (int r = 0; r < radius; ++r) {
        pack.ptr[2 * r]        = b_refs[r]->ptr;
        pack.stride[2 * r]     = b_refs[r]->stride;
        pack.mvs[2 * r]        = b_mvs[r]->d_mvs;
        pack.bad[2 * r]        = b_mvs[r]->d_bad_blocks;

        pack.ptr[2 * r + 1]    = f_refs[r]->ptr;
        pack.stride[2 * r + 1] = f_refs[r]->stride;
        pack.mvs[2 * r + 1]    = f_mvs[r]->d_mvs;
        pack.bad[2 * r + 1]    = f_mvs[r]->d_bad_blocks;
    }

    int bs   = b_mvs[0]->block_size;
    int step = bs - b_mvs[0]->overlap;

    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(mdegrain_kernel, grid, block, 0, stream,
                       curr.ptr, curr.stride, pack, radius,
                       dst.width, dst.height, b_mvs[0]->bx, b_mvs[0]->by, bs, step,
                       th_sad, th_scd2, is_binomial_tr1, chroma_scale_x, chroma_scale_y,
                       dst.ptr, dst.stride);
}

void launch_temporal_minmax(const GpuPlane& curr,
                            const GpuPlane* const* refs, const MotionField* const* mvs,
                            int num_refs, int th_scd2,
                            float chroma_scale_x, float chroma_scale_y,
                            GpuPlane& out_min, GpuPlane& out_max, hipStream_t stream) {
    int n = (num_refs > 4) ? 4 : num_refs;
    if (n <= 0) {
        launch_copy_plane(curr, out_min, stream);
        launch_copy_plane(curr, out_max, stream);
        return;
    }
    MinMaxRefPack pack{};
    for (int i = 0; i < n; ++i) {
        pack.ptr[i]    = refs[i]->ptr;
        pack.stride[i] = refs[i]->stride;
        pack.mvs[i]    = mvs[i]->d_mvs;
        pack.bad[i]    = mvs[i]->d_bad_blocks;
    }

    int bs   = mvs[0]->block_size;
    int step = bs - mvs[0]->overlap;
    dim3 block(32, 8);
    dim3 grid((out_min.width + block.x - 1) / block.x, (out_min.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(temporal_minmax_kernel, grid, block, 0, stream,
                       curr.ptr, curr.stride, pack, n,
                       out_min.width, out_min.height, mvs[0]->bx, mvs[0]->by, bs, step,
                       th_scd2, chroma_scale_x, chroma_scale_y,
                       out_min.ptr, out_min.stride, out_max.ptr, out_max.stride);
}

} // namespace kernels
} // namespace qtgmc
