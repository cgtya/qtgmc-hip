#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float catmull_rom_4_dn(float p0, float p1, float p2, float p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1) +
                   (-p0 + p2) * t +
                   (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                   (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

__device__ __forceinline__ float sample_bicubic_dn(const float* __restrict__ p, int s,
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

    if (tx == 0.0f && ty == 0.0f) {
        return p[clamp_i(y0, 0, h - 1) * s + clamp_i(x0, 0, w - 1)];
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
        rows[j] = catmull_rom_4_dn(r[xs[0]], r[xs[1]], r[xs[2]], r[xs[3]], tx);
    }
    return catmull_rom_4_dn(rows[0], rows[1], rows[2], rows[3], ty);
}

// ============================================================================
// 1. MCompensate Kernel (used for DenoiseMC and StabilizeNoise)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void mcompensate_kernel(const float* __restrict__ curr_fb, int sc,
                        const float* __restrict__ ref,     int sr,
                        const MotionVector* __restrict__ mvs,
                        const int* __restrict__ d_bad_blocks,
                        int bx_cnt, int by_cnt, int bs, int step, int th_scd2,
                        float cx_scale, float cy_scale, bool clamp_output,
                        float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int total_blks = bx_cnt * by_cnt;
    if (static_cast<int64_t>(*d_bad_blocks) * 255 >
        static_cast<int64_t>(total_blks) * static_cast<int64_t>(th_scd2)) {
        dst[y * sd + x] = curr_fb[y * sc + x];
        return;
    }

    // Select nearest block center (eliminates overlap/2 spatial shift)
    float lx = (static_cast<float>(x) + 0.5f) / cx_scale - 0.5f;
    float ly = (static_cast<float>(y) + 0.5f) / cy_scale - 0.5f;
    float half_ov = 0.5f * static_cast<float>(bs - step);
    int bx = clamp_i(static_cast<int>(floorf((lx - half_ov) / static_cast<float>(step))), 0, bx_cnt - 1);
    int by = clamp_i(static_cast<int>(floorf((ly - half_ov) / static_cast<float>(step))), 0, by_cnt - 1);

    MotionVector mv = mvs[by * bx_cnt + bx];
    float v = sample_bicubic_dn(ref, sr, w, h,
                                fmaf(mv.dx, cx_scale, static_cast<float>(x)),
                                fmaf(mv.dy, cy_scale, static_cast<float>(y)));
    dst[y * sd + x] = clamp_output ? fminf(fmaxf(v, 0.0f), 255.0f) : v;
}

// ============================================================================
// 2. Fused LDS 16x16xT 3D-FFT / DFTTest Wiener Denoiser
//    - Zero global intermediate buffers, zero atomics, zero redundant w_acc plane
//      (4 disjoint 50%-overlap parity grids with exact raised-cosine partition of unity!)
//    - Precomputed constexpr FFT/DFT twiddle & sqrt-Hann tables (zero __sincosf!)
// ============================================================================
struct FrameStack5 {
    const float* ptr[5];
    int          stride[5];
};

__device__ __forceinline__ int bitrev4(int i) {
    return ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
}

// Exact sin(pi*(i+0.5)/16) == sqrt(0.5 - 0.5*cos(2*pi*(i+0.5)/16)):
// Partition of unity: w(i)^2 + w(i+8)^2 == sin^2(theta) + cos^2(theta) == 1.0 EXACTLY!
__device__ __forceinline__ float sqrt_hann16(int i) {
    static constexpr float TBL[16] = {
        0.0980171403f, 0.2902846773f, 0.4713967368f, 0.6343932842f,
        0.7730104534f, 0.8819212643f, 0.9569403357f, 0.9951847267f,
        0.9951847267f, 0.9569403357f, 0.8819212643f, 0.7730104534f,
        0.6343932842f, 0.4713967368f, 0.2902846773f, 0.0980171403f
    };
    return TBL[i];
}

__device__ __forceinline__ void fft16_twiddle(int idx, float dir, float& c, float& s) {
    static constexpr float RE[8] = {
         1.0000000000f,  0.9238795325f,  0.7071067812f,  0.3826834324f,
         0.0000000000f, -0.3826834324f, -0.7071067812f, -0.9238795325f
    };
    static constexpr float IM[8] = {
         0.0000000000f,  0.3826834324f,  0.7071067812f,  0.9238795325f,
         1.0000000000f,  0.9238795325f,  0.7071067812f,  0.3826834324f
    };
    c = RE[idx];
    s = dir * IM[idx];
}

// In-place 16-point Radix-2 DIT FFT along stride-1 or stride-17 line in LDS
// dir = -1.0f for forward FFT, +1.0f for inverse FFT
__device__ __forceinline__ void fft16_lds_row(float re_row[17], float im_row[17],
                                              int tid, float dir) {
    int br = bitrev4(tid);
    float r_in = re_row[br];
    float i_in = im_row[br];
    __syncthreads();
    re_row[tid] = r_in;
    im_row[tid] = i_in;
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        int half_m  = 1 << stage;
        int j       = tid & (half_m - 1);
        int partner = tid ^ half_m;
        bool is_top = (tid < partner);

        float a_re = re_row[tid];
        float a_im = im_row[tid];
        float b_re = re_row[partner];
        float b_im = im_row[partner];
        __syncthreads();

        float c, s;
        fft16_twiddle(j << (3 - stage), dir, c, s);

        if (is_top) {
            float tb_re = c * b_re - s * b_im;
            float tb_im = s * b_re + c * b_im;
            re_row[tid] = a_re + tb_re;
            im_row[tid] = a_im + tb_im;
        } else {
            float ta_re = c * a_re - s * a_im;
            float ta_im = s * a_re + c * a_im;
            re_row[tid] = b_re - ta_re;
            im_row[tid] = b_im - ta_im;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void fft16_lds_col(float re_mat[16][17], float im_mat[16][17],
                                              int col, int tid, float dir) {
    int br = bitrev4(tid);
    float r_in = re_mat[br][col];
    float i_in = im_mat[br][col];
    __syncthreads();
    re_mat[tid][col] = r_in;
    im_mat[tid][col] = i_in;
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        int half_m  = 1 << stage;
        int j       = tid & (half_m - 1);
        int partner = tid ^ half_m;
        bool is_top = (tid < partner);

        float a_re = re_mat[tid][col];
        float a_im = im_mat[tid][col];
        float b_re = re_mat[partner][col];
        float b_im = im_mat[partner][col];
        __syncthreads();

        float c, s;
        fft16_twiddle(j << (3 - stage), dir, c, s);

        if (is_top) {
            float tb_re = c * b_re - s * b_im;
            float tb_im = s * b_re + c * b_im;
            re_mat[tid][col] = a_re + tb_re;
            im_mat[tid][col] = a_im + tb_im;
        } else {
            float ta_re = c * a_re - s * a_im;
            float ta_im = s * a_re + c * a_im;
            re_mat[tid][col] = b_re - ta_re;
            im_mat[tid][col] = b_im - ta_im;
        }
        __syncthreads();
    }
}

template<int T>
__global__ QTGMC_LAUNCH_BOUNDS_2D
void denoise_fft3d_tile_kernel(FrameStack5 stack, int w, int h,
                               int off_x, int off_y, int pass_idx,
                               float sigma, bool dfttest_mode,
                               float* __restrict__ dst, int ds) {
    // Zero-bank-conflict padded LDS for T frames of 16x16 complex values
    __shared__ float s_re[T][16][17];
    __shared__ float s_im[T][16][17];

    const int lx = threadIdx.x; // 0..15
    const int ly = threadIdx.y; // 0..15
    const int gx = blockIdx.x * 16 + off_x + lx;
    const int gy = blockIdx.y * 16 + off_y + ly;

    const float win_1d = sqrt_hann16(lx) * sqrt_hann16(ly);
    const int cx = clamp_i(gx, 0, w - 1);
    const int cy = clamp_i(gy, 0, h - 1);

    // 1. Load T temporal slices multiplied by 2D analysis window + 2D Forward FFT
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        s_re[t][ly][lx] = stack.ptr[t][cy * stack.stride[t] + cx] * win_1d;
        s_im[t][ly][lx] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < T; ++t) {
        fft16_lds_row(s_re[t][ly], s_im[t][ly], lx, -1.0f);
        fft16_lds_col(s_re[t], s_im[t], lx, ly, -1.0f);
    }

    // 2. Register-local Temporal DFT + 3D Wiener / DFTTest Shrinkage + Center Inverse Temporal DFT
    float in_re[T], in_im[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        in_re[t] = s_re[t][ly][lx];
        in_im[t] = s_im[t][ly][lx];
    }

    // Window energy for 16x16 sqrt-Hann window = 64.0; temporal energy factor = T;
    // extra 2.0f factor accounts for complex-spectrum 2-DOF Wiener noise floor matching QTGMC FFT3D/dfttest
    const float eff_sigma  = dfttest_mode ? (sigma * 3.2f) : (sigma * 2.5f);
    const float noise_psd  = 64.0f * static_cast<float>(T) * (eff_sigma * eff_sigma) * 2.0f;
    const bool  is_spatial_dc = (lx == 0 && ly == 0);

    float out_re = 0.0f;
    float out_im = 0.0f;

    if constexpr (T == 1) {
        float psd  = in_re[0] * in_re[0] + in_im[0] * in_im[0];
        float gain = 1.0f;
        if (!is_spatial_dc && sigma > 0.0f) {
            float ratio = fmaxf(0.0f, (psd - noise_psd) / (psd + 1e-6f));
            gain = dfttest_mode ? (ratio * sqrtf(ratio)) : ratio;
        }
        out_re = in_re[0] * gain;
        out_im = in_im[0] * gain;
    } else {
        // Exact precomputed T-point temporal DFT twiddles exp(-i * 2*pi * r / T)
        static constexpr float T3_RE[3] = { 1.0f, -0.5f, -0.5f };
        static constexpr float T3_IM[3] = { 0.0f, -0.8660254038f, 0.8660254038f };
        static constexpr float T5_RE[5] = { 1.0f,  0.3090169944f, -0.8090169944f, -0.8090169944f, 0.3090169944f };
        static constexpr float T5_IM[5] = { 0.0f, -0.9510565163f, -0.5877852523f,  0.5877852523f, 0.9510565163f };

        #pragma unroll
        for (int k = 0; k < T; ++k) {
            float fk_re = 0.0f, fk_im = 0.0f;
            #pragma unroll
            for (int n = 0; n < T; ++n) {
                int r = (k * n) % T;
                float c = (T == 3) ? T3_RE[r] : T5_RE[r];
                float s = (T == 3) ? T3_IM[r] : T5_IM[r];
                fk_re = fmaf(c, in_re[n], fmaf(-s, in_im[n], fk_re));
                fk_im = fmaf(s, in_re[n], fmaf( c, in_im[n], fk_im));
            }
            float psd  = fk_re * fk_re + fk_im * fk_im;
            float gain = 1.0f;
            if (!(is_spatial_dc && k == 0) && sigma > 0.0f) {
                float ratio = fmaxf(0.0f, (psd - noise_psd) / (psd + 1e-6f));
                gain = dfttest_mode ? (ratio * sqrtf(ratio)) : ratio;
            }
            out_re = fmaf(gain, fk_re, out_re);
            out_im = fmaf(gain, fk_im, out_im);
        }
        constexpr float inv_T = 1.0f / static_cast<float>(T);
        out_re *= inv_T;
        out_im *= inv_T;
    }

    // 3. 2D Inverse FFT for ONLY the center frame (slice 0) -> saves (T-1)/T of IFFT work!
    s_re[0][ly][lx] = out_re;
    s_im[0][ly][lx] = out_im;
    __syncthreads();

    fft16_lds_col(s_re[0], s_im[0], lx, ly, +1.0f);
    fft16_lds_row(s_re[0][ly], s_im[0][ly], lx, +1.0f);

    if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
        // Exact partition of unity across all 4 passes: sum of win_1d^2 == 1.0 at every pixel!
        float val = s_re[0][ly][lx] * (1.0f / 256.0f) * win_1d;
        int idx_d = gy * ds + gx;

        if (pass_idx == 0) {
            dst[idx_d] = val;
        } else {
            float new_v = dst[idx_d] + val;
            dst[idx_d] = (pass_idx == 3) ? fminf(fmaxf(new_v, 0.0f), 255.0f) : new_v;
        }
    }
}

// ============================================================================
// 3. GPU 3D Spatiotemporal Non-Local Means (LDS-tiled: 16x16 block + 3px halo)
//    - Spatial search radius a=2 (5x5), patch radius s=1 (3x3), temporal T=1/3/5
//    - LDS tiling cuts global loads from up to 1125/pixel down to ~1.9/pixel/frame!
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void denoise_nlmeans_kernel(FrameStack5 stack, int num_frames,
                            int w, int h, float sigma,
                            float* __restrict__ dst, int ds) {
    // 16x16 tile + 3px halo on all sides (a=2 + s=1) = 22x22 floats (1.9 KB LDS)
    __shared__ float s_tile[22][22];

    const int lx  = threadIdx.x; // 0..15
    const int ly  = threadIdx.y; // 0..15
    const int tid = ly * 16 + lx;
    const int bx0 = blockIdx.x * 16;
    const int by0 = blockIdx.y * 16;
    const int x   = bx0 + lx;
    const int y   = by0 + ly;

    auto load_tile = [&](const float* ptr, int str) {
        for (int idx = tid; idx < 22 * 22; idx += 256) {
            int ty = idx / 22;
            int tx = idx - ty * 22;
            int gx = clamp_i(bx0 + tx - 3, 0, w - 1);
            int gy = clamp_i(by0 + ty - 3, 0, h - 1);
            s_tile[ty][tx] = ptr[gy * str + gx];
        }
        __syncthreads();
    };

    // Load center frame tile & cache 3x3 center patch in registers
    load_tile(stack.ptr[0], stack.stride[0]);
    float cp[9];
    {
        int k = 0;
        #pragma unroll
        for (int py = -1; py <= 1; ++py) {
            #pragma unroll
            for (int px = -1; px <= 1; ++px) {
                cp[k++] = s_tile[ly + 3 + py][lx + 3 + px];
            }
        }
    }

    const float h_param = fmaxf(sigma * 2.4f, 1.0e-3f);
    const float inv_h2  = -1.0f / (9.0f * h_param * h_param);

    float w_sum = 0.0f;
    float v_sum = 0.0f;
    float w_max = 0.0f;

    for (int t = 0; t < num_frames; ++t) {
        if (t > 0) {
            __syncthreads();
            load_tile(stack.ptr[t], stack.stride[t]);
        }

        if (x < w && y < h) {
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    if (t == 0 && dx == 0 && dy == 0) continue;

                    float dist2 = 0.0f;
                    int idx = 0;
                    const int cy = ly + 3 + dy;
                    const int cx = lx + 3 + dx;
                    #pragma unroll
                    for (int py = -1; py <= 1; ++py) {
                        #pragma unroll
                        for (int px = -1; px <= 1; ++px) {
                            float d = cp[idx++] - s_tile[cy + py][cx + px];
                            dist2 = fmaf(d, d, dist2);
                        }
                    }

                    float wt = __expf(dist2 * inv_h2);
                    w_max = fmaxf(w_max, wt);
                    v_sum = fmaf(wt, s_tile[cy][cx], v_sum);
                    w_sum += wt;
                }
            }
        }
    }

    if (x >= w || y >= h) return;

    float w_self = fmaxf(w_max, 0.05f);
    v_sum = fmaf(w_self, cp[4], v_sum);
    w_sum += w_self;

    dst[y * ds + x] = fminf(fmaxf(v_sum / w_sum, 0.0f), 255.0f);
}

// ============================================================================
// 4. QTGMC StabilizeNoise, Noise Restore, and ShowNoise Visualization
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void stabilize_noise_kernel(const float* __restrict__ n_curr, int sc,
                            const float* __restrict__ n_mc,   int sm,
                            float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    // Exact QTGMC.avsi line 834 (centered at 0.0 instead of range_half):
    //   pick = (|x| > |y|) ? x : y
    //   out  = 0.6 * pick + 0.2 * (x + y)
    float nx = n_curr[y * sc + x];
    float ny = n_mc[y * sm + x];
    float pick = (fabsf(nx) > fabsf(ny)) ? nx : ny;
    dst[y * sd + x] = 0.6f * pick + 0.2f * (nx + ny);
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void restore_noise_kernel(const float* base,  int sb,
                          const float* __restrict__ noise, int sn,
                          float scale, float* dst, int sd, int w, int h) {
    // NOTE (H6): no __restrict__ on base/dst — the pipeline calls this in place
    // (base == dst). Each thread reads base[y,x] before writing dst[y,x], so
    // the in-place element-wise update is well defined without the qualifier.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v = fmaf(scale, noise[y * sn + x], base[y * sb + x]);
    dst[y * sd + x] = fminf(fmaxf(v, 0.0f), 255.0f);
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void show_noise_kernel(const float* __restrict__ noise, int sn,
                       float show_scale, float neutral,
                       float* __restrict__ dst, int sd, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float v = fmaf(show_scale, noise[y * sn + x], neutral);
    dst[y * sd + x] = fminf(fmaxf(v, 0.0f), 255.0f);
}

// ============================================================================
// Host Launchers
// ============================================================================
void launch_mcompensate(const GpuPlane& curr_fallback, const GpuPlane& ref,
                        const MotionField& mv, int th_scd2,
                        float chroma_scale_x, float chroma_scale_y,
                        GpuPlane& dst, hipStream_t stream, bool clamp_output) {
    if (!mv.d_mvs || !mv.d_bad_blocks || mv.bx <= 0 || mv.by <= 0) {
        launch_copy_plane(curr_fallback, dst, stream);
        return;
    }
    int step = mv.block_size - mv.overlap;
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(mcompensate_kernel, grid, block, 0, stream,
                       curr_fallback.ptr, curr_fallback.stride,
                       ref.ptr, ref.stride,
                       mv.d_mvs, mv.d_bad_blocks,
                       mv.bx, mv.by, mv.block_size, step, th_scd2,
                       chroma_scale_x, chroma_scale_y, clamp_output,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_denoise_fft3d(const GpuPlane* const* frames, int num_frames,
                          float sigma, bool dfttest_mode,
                          GpuPlane& dst, hipStream_t stream) {
    if (num_frames <= 0) return;
    int n = (num_frames >= 5) ? 5 : ((num_frames >= 3) ? 3 : 1);
    FrameStack5 stack{};
    for (int i = 0; i < n; ++i) {
        stack.ptr[i]    = frames[i]->ptr;
        stack.stride[i] = frames[i]->stride;
    }

    dim3 block(16, 16);
    static constexpr int OFF_X[4] = { 0, -8,  0, -8 };
    static constexpr int OFF_Y[4] = { 0,  0, -8, -8 };

    for (int p = 0; p < 4; ++p) {
        int gx_cnt = (dst.width  - OFF_X[p] + 15) / 16;
        int gy_cnt = (dst.height - OFF_Y[p] + 15) / 16;
        dim3 grid(gx_cnt, gy_cnt);

        if (n == 5) {
            hipLaunchKernelGGL(denoise_fft3d_tile_kernel<5>, grid, block, 0, stream,
                               stack, dst.width, dst.height, OFF_X[p], OFF_Y[p], p,
                               sigma, dfttest_mode, dst.ptr, dst.stride);
        } else if (n == 3) {
            hipLaunchKernelGGL(denoise_fft3d_tile_kernel<3>, grid, block, 0, stream,
                               stack, dst.width, dst.height, OFF_X[p], OFF_Y[p], p,
                               sigma, dfttest_mode, dst.ptr, dst.stride);
        } else {
            hipLaunchKernelGGL(denoise_fft3d_tile_kernel<1>, grid, block, 0, stream,
                               stack, dst.width, dst.height, OFF_X[p], OFF_Y[p], p,
                               sigma, dfttest_mode, dst.ptr, dst.stride);
        }
    }
}

void launch_denoise_nlmeans(const GpuPlane* const* frames, int num_frames,
                            float sigma, GpuPlane& dst, hipStream_t stream) {
    if (num_frames <= 0) return;
    if (sigma <= 0.0f) {   // no denoising requested
        launch_copy_plane(*frames[0], dst, stream);
        return;
    }
    int n = (num_frames > 5) ? 5 : num_frames;
    FrameStack5 stack{};
    for (int i = 0; i < n; ++i) {
        stack.ptr[i]    = frames[i]->ptr;
        stack.stride[i] = frames[i]->stride;
    }
    dim3 block(16, 16);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(denoise_nlmeans_kernel, grid, block, 0, stream,
                       stack, n, dst.width, dst.height, sigma, dst.ptr, dst.stride);
}

void launch_stabilize_noise(const GpuPlane& noise_curr, const GpuPlane& noise_mc,
                            GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(stabilize_noise_kernel, grid, block, 0, stream,
                       noise_curr.ptr, noise_curr.stride,
                       noise_mc.ptr, noise_mc.stride,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_restore_noise(const GpuPlane& base, const GpuPlane& noise,
                          float scale, GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(restore_noise_kernel, grid, block, 0, stream,
                       base.ptr, base.stride, noise.ptr, noise.stride,
                       scale, dst.ptr, dst.stride, dst.width, dst.height);
}

void launch_show_noise(const GpuPlane& noise, float show_scale, float neutral,
                       GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(show_noise_kernel, grid, block, 0, stream,
                       noise.ptr, noise.stride, show_scale, neutral,
                       dst.ptr, dst.stride, dst.width, dst.height);
}

} // namespace kernels
} // namespace qtgmc
