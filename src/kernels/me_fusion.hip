#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

#include <algorithm>

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct CandPack8 {
    const float* ptr[8];
    int          stride[8];
};

// ============================================================================
// 1. M_QTGMC MostDiffVal (smode = 0):
//    Computes mean of all K candidates, applies GaussBlur (p=2, matching
//    M_QTGMC.avsi GetSharpest2), then selects the candidate with the largest
//    absolute deviation |c_i - blur_avg| at every pixel!
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void fusion_mean_h_blur_kernel(CandPack8 cands, int num_cands,
                               float* __restrict__ tmp_h, int sth,
                               int w, int h) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx0 = blockIdx.x * 32;
    const int x = bx0 + tx;
    const int y = blockIdx.y * 8 + ty;

    // LDS tile: 8 rows x (32 + 4 halo) columns -> ~5x less global memory traffic
    __shared__ float s_mean[8][36];
    const float inv_n = 1.0f / static_cast<float>(num_cands);

    if (y < h) {
        for (int col = tx; col < 36; col += 32) {
            int xx = clamp_i(bx0 + col - 2, 0, w - 1);
            float sum = 0.0f;
            for (int i = 0; i < num_cands; ++i) {
                sum += cands.ptr[i][y * cands.stride[i] + xx];
            }
            s_mean[ty][col] = sum * inv_n;
        }
    }
    __syncthreads();

    if (x >= w || y >= h) return;

    // Separable Gaussian p=2 low-pass filter matching M_QTGMC GetSharpest2
    tmp_h[y * sth + x] = 0.06136f * s_mean[ty][tx + 0] +
                         0.24477f * s_mean[ty][tx + 1] +
                         0.38774f * s_mean[ty][tx + 2] +
                         0.24477f * s_mean[ty][tx + 3] +
                         0.06136f * s_mean[ty][tx + 4];
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void fusion_mostdiff_v_select_kernel(CandPack8 cands, int num_cands,
                                     const float* __restrict__ tmp_h, int sth,
                                     float* __restrict__ dst, int sd,
                                     int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    auto th = [&](int yy) { return tmp_h[clamp_i(yy, 0, h - 1) * sth + x]; };
    float lowpass = 0.06136f * th(y - 2) +
                    0.24477f * th(y - 1) +
                    0.38774f * th(y    ) +
                    0.24477f * th(y + 1) +
                    0.06136f * th(y + 2);

    // Pick candidate with maximum absolute deviation from lowpass average (sharpest detail!)
    float best_val  = cands.ptr[0][y * cands.stride[0] + x];
    float best_diff = fabsf(best_val - lowpass);

    for (int i = 1; i < num_cands; ++i) {
        float v = cands.ptr[i][y * cands.stride[i] + x];
        float d = fabsf(v - lowpass);
        if (d > best_diff) {
            best_diff = d;
            best_val  = v;
        }
    }

    dst[y * sd + x] = fminf(fmaxf(best_val, 0.0f), 255.0f);
}

// ============================================================================
// 2. M_QTGMC Exact Pixel-Wise Median (smode = 1):
//    Register sorting networks for 3 (2+bob), 5 (4+bob), and 9 (8+bob) inputs
//    matching M_QTGMC GetMedian4 / GetMedian8!
// ============================================================================
__device__ __forceinline__ void cswap(float& a, float& b) {
    float lo = fminf(a, b);
    float hi = fmaxf(a, b);
    a = lo;
    b = hi;
}

__device__ __forceinline__ float median3_f(float a, float b, float c) {
    return fmaxf(fminf(a, b), fminf(fmaxf(a, b), c));
}

__device__ __forceinline__ float median5_f(float a[5]) {
    cswap(a[0], a[1]); cswap(a[2], a[3]);
    cswap(a[0], a[2]); cswap(a[1], a[3]);
    cswap(a[1], a[4]); cswap(a[1], a[2]);
    cswap(a[2], a[4]);
    return a[2];
}

__device__ __forceinline__ float median9_f(float a[9]) {
    cswap(a[1], a[2]); cswap(a[4], a[5]); cswap(a[7], a[8]);
    cswap(a[0], a[1]); cswap(a[3], a[4]); cswap(a[6], a[7]);
    cswap(a[1], a[2]); cswap(a[4], a[5]); cswap(a[7], a[8]);
    cswap(a[0], a[3]); cswap(a[5], a[8]); cswap(a[4], a[7]);
    cswap(a[3], a[6]); cswap(a[1], a[4]); cswap(a[2], a[5]);
    cswap(a[4], a[7]); cswap(a[4], a[2]); cswap(a[6], a[4]);
    cswap(a[4], a[2]);
    return a[4];
}

__device__ __forceinline__ float median_n_f(float a[9], int n) {
    for (int i = 1; i < n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
    return (n & 1) ? a[n >> 1] : (0.5f * (a[(n >> 1) - 1] + a[n >> 1]));
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void fusion_median_kernel(CandPack8 cands, int num_cands,
                          const float* __restrict__ bob_ref, int sb,
                          float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float ref = bob_ref[y * sb + x];
    float out;

    if (num_cands == 2) {
        float c0 = cands.ptr[0][y * cands.stride[0] + x];
        float c1 = cands.ptr[1][y * cands.stride[1] + x];
        out = median3_f(c0, c1, ref);
    } else if (num_cands == 4) {
        float a[5];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = cands.ptr[i][y * cands.stride[i] + x];
        }
        a[4] = ref;
        out = median5_f(a);
    } else if (num_cands == 8) {
        float a[9];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = cands.ptr[i][y * cands.stride[i] + x];
        }
        a[8] = ref;
        out = median9_f(a);
    } else {
        float a[9];
        for (int i = 0; i < num_cands; ++i) {
            a[i] = cands.ptr[i][y * cands.stride[i] + x];
        }
        a[num_cands] = ref;
        out = median_n_f(a, num_cands + 1);
    }

    dst[y * sd + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 3. GPU Modernized Adaptive Consensus Fusion (FusionMode::Adaptive):
//    Rejects mis-compensated outlier branches using robust Huber/Tukey weights
//    around the median, while gently biasing toward sharper non-outlier detail!
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void fusion_adaptive_kernel(CandPack8 cands, int num_cands,
                            const float* __restrict__ bob_ref, int sb,
                            float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v[8];
    float sum = 0.0f;
    for (int i = 0; i < num_cands; ++i) {
        v[i] = cands.ptr[i][y * cands.stride[i] + x];
        sum += v[i];
    }
    float mean = sum / static_cast<float>(num_cands);

    // Compute robust center (median with bob tie-breaker)
    float med;
    float ref = bob_ref[y * sb + x];
    if (num_cands == 2) {
        med = median3_f(v[0], v[1], ref);
    } else if (num_cands == 4) {
        float a[5] = { v[0], v[1], v[2], v[3], ref };
        med = median5_f(a);
    } else if (num_cands == 8) {
        float a[9] = { v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], ref };
        med = median9_f(a);
    } else {
        float a[9];
        for (int i = 0; i < num_cands; ++i) a[i] = v[i];
        a[num_cands] = ref;
        med = median_n_f(a, num_cands + 1);
    }

    // MAD (median absolute deviation) scale estimate
    float mad = 0.0f;
    for (int i = 0; i < num_cands; ++i) {
        mad += fabsf(v[i] - med);
    }
    mad = fmaxf(mad / static_cast<float>(num_cands), 1.0f);
    float inv_s2 = 1.0f / (2.5f * mad * mad + 4.0f);

    // Inverse-outlier consensus weighting (suppresses broken MV blocks cleanly)
    float w_sum = 0.0f;
    float acc   = 0.0f;
    for (int i = 0; i < num_cands; ++i) {
        float d  = v[i] - med;
        float wt = 1.0f / (1.0f + d * d * inv_s2);
        // Subtle preference for candidates agreeing with local non-outlier sharpness
        float sp = fabsf(v[i] - mean);
        wt *= (1.0f + 0.05f * fminf(sp, 4.0f));
        acc   = fmaf(wt, v[i], acc);
        w_sum += wt;
    }

    dst[y * sd + x] = fminf(fmaxf(acc / fmaxf(w_sum, 1e-6f), 0.0f), 255.0f);
}

// ============================================================================
// 4. Motion Field Min-SAD Merger (keeps best vectors across same-grid branches)
//    Note: `a` and `dst` may alias (in-place merge), so no __restrict__ on them.
// ============================================================================
__global__ void merge_mv_min_sad_kernel(const MotionVector* a,
                                        const MotionVector* __restrict__ b,
                                        MotionVector* dst,
                                        int total_blocks, float th_scd1,
                                        int* __restrict__ d_bad_blocks) {
    __shared__ int s_bad;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t is_bad = 0u;
    if (idx < total_blocks) {
        MotionVector ma = a[idx];
        MotionVector mb = b[idx];
        MotionVector best = (mb.sad < ma.sad) ? mb : ma;
        dst[idx] = best;
        if (best.sad > th_scd1) is_bad = 1u;
    }

    // Reduce within 32-lane sub-warp, then accumulate once per 32-lane group in LDS
    uint32_t w_bad = arch::wave32_sum_u32(is_bad);
    if ((threadIdx.x & 31) == 0 && w_bad > 0u) {
        atomicAdd(&s_bad, static_cast<int>(w_bad));
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_bad > 0) {
        atomicAdd(d_bad_blocks, s_bad);
    }
}

// ============================================================================
// Host Launchers
// ============================================================================
void launch_me_fusion_select(const GpuPlane* const* candidates, int num_cands,
                             const GpuPlane& bob_ref, FusionMode mode,
                             GpuPlane& dst, GpuPlane& tmp_avg,
                             hipStream_t stream) {
    if (num_cands <= 0) return;
    if (num_cands == 1) {
        launch_copy_plane(*candidates[0], dst, stream);
        return;
    }

    CandPack8 pack{};
    int k = std::min(num_cands, 8);
    for (int i = 0; i < k; ++i) {
        pack.ptr[i]    = candidates[i]->ptr;
        pack.stride[i] = candidates[i]->stride;
    }

    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);

    if (mode == FusionMode::MostDiff) {
        hipLaunchKernelGGL(fusion_mean_h_blur_kernel, grid, block, 0, stream,
                           pack, k, tmp_avg.ptr, tmp_avg.stride, dst.width, dst.height);
        hipLaunchKernelGGL(fusion_mostdiff_v_select_kernel, grid, block, 0, stream,
                           pack, k, tmp_avg.ptr, tmp_avg.stride, dst.ptr, dst.stride,
                           dst.width, dst.height);
    } else if (mode == FusionMode::Median) {
        hipLaunchKernelGGL(fusion_median_kernel, grid, block, 0, stream,
                           pack, k, bob_ref.ptr, bob_ref.stride, dst.ptr, dst.stride,
                           dst.width, dst.height);
    } else {
        hipLaunchKernelGGL(fusion_adaptive_kernel, grid, block, 0, stream,
                           pack, k, bob_ref.ptr, bob_ref.stride, dst.ptr, dst.stride,
                           dst.width, dst.height);
    }
}

void launch_merge_mv_min_sad(const MotionField& a, const MotionField& b,
                             MotionField& dst, float th_scd1, hipStream_t stream) {
    int total = dst.total_blocks();
    HIP_CHECK(hipMemsetAsync(dst.d_bad_blocks, 0, sizeof(int), stream));
    if (total <= 0) return;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);
    hipLaunchKernelGGL(merge_mv_min_sad_kernel, grid, block, 0, stream,
                       a.d_mvs, b.d_mvs, dst.d_mvs, total, th_scd1, dst.d_bad_blocks);
}

} // namespace kernels
} // namespace qtgmc
