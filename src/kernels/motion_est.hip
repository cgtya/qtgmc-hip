#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

#include <algorithm>

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float load_clamped_f(const float* __restrict__ p, int s,
                                                int w, int h, int x, int y) {
    return p[clamp_i(y, 0, h - 1) * s + clamp_i(x, 0, w - 1)];
}

__device__ __forceinline__ uint8_t load_clamped_u8(const uint8_t* __restrict__ p, int s,
                                                   int w, int h, int x, int y) {
    return p[clamp_i(y, 0, h - 1) * s + clamp_i(x, 0, w - 1)];
}

__device__ __forceinline__ uint32_t load_4u8_clamped(const uint8_t* __restrict__ p, int s,
                                                     int w, int h, int x, int y) {
    int yy = clamp_i(y, 0, h - 1);
    const uint8_t* row = p + yy * s;
    uint32_t b0 = row[clamp_i(x,     0, w - 1)];
    uint32_t b1 = row[clamp_i(x + 1, 0, w - 1)];
    uint32_t b2 = row[clamp_i(x + 2, 0, w - 1)];
    uint32_t b3 = row[clamp_i(x + 3, 0, w - 1)];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float sample_bilinear(const float* __restrict__ p, int s,
                                                 int w, int h, float fx, float fy) {
    int x0 = static_cast<int>(floorf(fx));
    int y0 = static_cast<int>(floorf(fy));
    float ax = fx - static_cast<float>(x0);
    float ay = fy - static_cast<float>(y0);

    int cx0 = clamp_i(x0,     0, w - 1);
    int cx1 = clamp_i(x0 + 1, 0, w - 1);
    int cy0 = clamp_i(y0,     0, h - 1);
    int cy1 = clamp_i(y0 + 1, 0, h - 1);

    const float* r0 = p + cy0 * s;
    const float* r1 = p + cy1 * s;
    float v0 = fmaf(ax, r0[cx1] - r0[cx0], r0[cx0]);
    float v1 = fmaf(ax, r1[cx1] - r1[cx0], r1[cx0]);
    return fmaf(ay, v1 - v0, v0);
}

// ============================================================================
// Packed 4x uint8 Register Block for Hardware v_sad_u8 + v_alignbyte_b32
//   - bs=4  -> 4  words (1 word/lane on lanes 0..3)
//   - bs=8  -> 16 words (1 word/lane on lanes 0..15)
//   - bs=16 -> 64 words (2 words/lane across all 32 lanes -> ONLY 2 v_sad_u8!)
//   - bs=32 -> 256 words (8 words/lane across all 32 lanes -> 8 v_sad_u8!)
// ============================================================================
struct RegBlockU8 {
    uint32_t words[8]; // max 8 words/lane covers up to 32x32!
    int count;
    int wpr_mask;      // (bs/4) - 1
    int wpr_shift;     // log2(bs/4)
    int bs;

    __device__ __forceinline__ void load(const uint8_t* __restrict__ curr, int cs,
                                         int w, int h, int x0, int y0, int blk_sz, int lane) {
        bs = blk_sz;
        int wpr = blk_sz >> 2; // words per row (1, 2, 4, 8)
        wpr_mask  = wpr - 1;
        wpr_shift = __ffs(wpr) - 1;
        int n_words = blk_sz * wpr;

        bool inside = (x0 >= 0 && y0 >= 0 && (x0 + blk_sz) <= w && (y0 + blk_sz) <= h);
        uint32_t byte_off = static_cast<uint32_t>(x0 & 3);
        int word_x0 = x0 >> 2;

        int k = 0;
        if (inside && byte_off == 0) {
            for (int idx = lane; idx < n_words; idx += 32) {
                int wx = idx & wpr_mask;
                int ly = idx >> wpr_shift;
                const uint32_t* row32 = reinterpret_cast<const uint32_t*>(curr + (y0 + ly) * cs);
                words[k++] = row32[word_x0 + wx];
            }
        } else if (inside) {
            for (int idx = lane; idx < n_words; idx += 32) {
                int wx = idx & wpr_mask;
                int ly = idx >> wpr_shift;
                const uint32_t* row32 = reinterpret_cast<const uint32_t*>(curr + (y0 + ly) * cs);
                uint32_t lo = row32[word_x0 + wx];
                uint32_t hi = row32[word_x0 + wx + 1];
                words[k++] = arch::hw_alignbyte(hi, lo, byte_off);
            }
        } else {
            for (int idx = lane; idx < n_words; idx += 32) {
                int wx = idx & wpr_mask;
                int ly = idx >> wpr_shift;
                words[k++] = load_4u8_clamped(curr, cs, w, h, x0 + (wx << 2), y0 + ly);
            }
        }
        count = k;
    }

    // Single candidate hardware v_sad_u8 + 6-instruction DPP wave32 sum
    __device__ __forceinline__ float sad_int(const uint8_t* __restrict__ ref, int rs,
                                             int w, int h, int x0, int y0,
                                             int dx, int dy, int lane) const {
        uint32_t acc = 0;
        int rx0 = x0 + dx;
        int ry0 = y0 + dy;
        bool inside = (rx0 >= 0 && ry0 >= 0 && (rx0 + bs) <= w && (ry0 + bs) <= h);

        if (inside) {
            uint32_t byte_off = static_cast<uint32_t>(rx0 & 3);
            int word_x0 = rx0 >> 2;
            if (byte_off == 0) {
                for (int k = 0, idx = lane; k < count; ++k, idx += 32) {
                    int wx = idx & wpr_mask;
                    int ly = idx >> wpr_shift;
                    const uint32_t* row32 = reinterpret_cast<const uint32_t*>(ref + (ry0 + ly) * rs);
                    acc = arch::hw_sad_u8(words[k], row32[word_x0 + wx], acc);
                }
            } else {
                for (int k = 0, idx = lane; k < count; ++k, idx += 32) {
                    int wx = idx & wpr_mask;
                    int ly = idx >> wpr_shift;
                    const uint32_t* row32 = reinterpret_cast<const uint32_t*>(ref + (ry0 + ly) * rs);
                    uint32_t lo = row32[word_x0 + wx];
                    uint32_t hi = row32[word_x0 + wx + 1];
                    uint32_t rw = arch::hw_alignbyte(hi, lo, byte_off);
                    acc = arch::hw_sad_u8(words[k], rw, acc);
                }
            }
        } else {
            for (int k = 0, idx = lane; k < count; ++k, idx += 32) {
                int wx = idx & wpr_mask;
                int ly = idx >> wpr_shift;
                uint32_t rw = load_4u8_clamped(ref, rs, w, h, rx0 + (wx << 2), ry0 + ly);
                acc = arch::hw_sad_u8(words[k], rw, acc);
            }
        }
        return static_cast<float>(arch::wave32_sum_u32(acc));
    }

#if QTGMC_IS_RDNA4
    // RDNA 4 Dual-Candidate Software-Pipelined SAD:
    // Issues global loads for BOTH candidates together to hide s_wait_loadcnt latency
    // and saturate gfx12 dual-issue VALU + v_sad_u8 + DPP pipeline!
    __device__ __forceinline__ void sad_int_pair(const uint8_t* __restrict__ ref, int rs,
                                                 int w, int h, int x0, int y0,
                                                 int dx0, int dy0, int dx1, int dy1,
                                                 int lane, float& out0, float& out1) const {
        int rx0 = x0 + dx0, ry0 = y0 + dy0;
        int rx1 = x0 + dx1, ry1 = y0 + dy1;
        bool in0 = (rx0 >= 0 && ry0 >= 0 && (rx0 + bs) <= w && (ry0 + bs) <= h);
        bool in1 = (rx1 >= 0 && ry1 >= 0 && (rx1 + bs) <= w && (ry1 + bs) <= h);

        if (in0 && in1) {
            uint32_t acc0 = 0, acc1 = 0;
            uint32_t bo0 = static_cast<uint32_t>(rx0 & 3);
            uint32_t bo1 = static_cast<uint32_t>(rx1 & 3);
            int wx0 = rx0 >> 2;
            int wx1 = rx1 >> 2;

            for (int k = 0, idx = lane; k < count; ++k, idx += 32) {
                int wx = idx & wpr_mask;
                int ly = idx >> wpr_shift;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(ref + (ry0 + ly) * rs);
                const uint32_t* r1 = reinterpret_cast<const uint32_t*>(ref + (ry1 + ly) * rs);
                // Interleaved loads for both candidates before dependent alignbyte + sad_u8
                uint32_t lo0 = r0[wx0 + wx];
                uint32_t hi0 = r0[wx0 + wx + 1];
                uint32_t lo1 = r1[wx1 + wx];
                uint32_t hi1 = r1[wx1 + wx + 1];

                uint32_t rw0 = arch::hw_alignbyte(hi0, lo0, bo0);
                uint32_t rw1 = arch::hw_alignbyte(hi1, lo1, bo1);
                acc0 = arch::hw_sad_u8(words[k], rw0, acc0);
                acc1 = arch::hw_sad_u8(words[k], rw1, acc1);
            }
            out0 = static_cast<float>(arch::wave32_sum_u32(acc0));
            out1 = static_cast<float>(arch::wave32_sum_u32(acc1));
        } else {
            out0 = sad_int(ref, rs, w, h, x0, y0, dx0, dy0, lane);
            out1 = sad_int(ref, rs, w, h, x0, y0, dx1, dy1, lane);
        }
    }
#endif
};

// Float register block used by subpixel refinement
struct RegBlockF32 {
    float vals[32];
    int   count;
    int   bs_mask;
    int   bs_shift;

    __device__ __forceinline__ void load(const float* __restrict__ curr, int cs,
                                         int w, int h, int x0, int y0, int bs, int lane) {
        bs_mask  = bs - 1;
        bs_shift = __ffs(bs) - 1;
        int n_pix = bs * bs;
        int k = 0;
        for (int idx = lane; idx < n_pix; idx += 32) {
            int lx = idx & bs_mask;
            int ly = idx >> bs_shift;
            vals[k++] = load_clamped_f(curr, cs, w, h, x0 + lx, y0 + ly);
        }
        count = k;
    }
};

__device__ __forceinline__ float median5(float a, float b, float c, float d, float e) {
    auto sw = [](float& u, float& v) {
        float lo = fminf(u, v), hi = fmaxf(u, v);
        u = lo; v = hi;
    };
    sw(a, b); sw(c, d); sw(a, c); sw(b, d);
    sw(b, e); sw(b, c); sw(c, e);
    return c;
}

// ============================================================================
// 1. Coarsest Pyramid Level: Hardware v_sad_u8 Exhaustive Search
//    (RDNA 4 uses dual-candidate pipelined evaluation)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_ME
void me_coarse_search_kernel(const uint8_t* __restrict__ curr, int cs,
                             const uint8_t* __restrict__ ref,  int rs,
                             int w, int h, int bs, int step,
                             int bx_cnt, int by_cnt, int search_r,
                             MotionVector* __restrict__ out_mvs) {
    const int lane = threadIdx.x;
    const int blk_linear = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_linear >= bx_cnt * by_cnt) return;

    const int bx = blk_linear % bx_cnt;
    const int by = blk_linear / bx_cnt;
    const int x0 = bx * step;
    const int y0 = by * step;

    RegBlockU8 rb;
    rb.load(curr, cs, w, h, x0, y0, bs, lane);

    float best_dx   = 0.0f;
    float best_dy   = 0.0f;
    float best_sad  = rb.sad_int(ref, rs, w, h, x0, y0, 0, 0, lane);
    float best_cost = best_sad;

    for (int dy = -search_r; dy <= search_r; ++dy) {
#if QTGMC_IS_RDNA4
        int dx = -search_r;
        for (; dx + 1 <= search_r; dx += 2) {
            float s0, s1;
            rb.sad_int_pair(ref, rs, w, h, x0, y0, dx, dy, dx + 1, dy, lane, s0, s1);
            float c0 = s0 + 0.25f * static_cast<float>(dx * dx + dy * dy);
            if (c0 < best_cost) {
                best_cost = c0; best_sad = s0;
                best_dx = static_cast<float>(dx); best_dy = static_cast<float>(dy);
            }
            int dx1 = dx + 1;
            float c1 = s1 + 0.25f * static_cast<float>(dx1 * dx1 + dy * dy);
            if (c1 < best_cost) {
                best_cost = c1; best_sad = s1;
                best_dx = static_cast<float>(dx1); best_dy = static_cast<float>(dy);
            }
        }
        if (dx <= search_r) {
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, dx, dy, lane);
            float cost = sad + 0.25f * static_cast<float>(dx * dx + dy * dy);
            if (cost < best_cost) {
                best_cost = cost; best_sad = sad;
                best_dx = static_cast<float>(dx); best_dy = static_cast<float>(dy);
            }
        }
#else
        for (int dx = -search_r; dx <= search_r; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, dx, dy, lane);
            float cost = sad + 0.25f * static_cast<float>(dx * dx + dy * dy);
            if (cost < best_cost) {
                best_cost = cost;
                best_sad  = sad;
                best_dx   = static_cast<float>(dx);
                best_dy   = static_cast<float>(dy);
            }
        }
#endif
    }

    if (lane == 0) {
        out_mvs[blk_linear] = MotionVector{ best_dx, best_dy, best_sad, 0.0f };
    }
}

// ============================================================================
// 2. Pyramid Refinement Level: Hardware v_sad_u8 Hexagon / Diamond Search
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_ME
void me_refine_level_kernel(const uint8_t* __restrict__ curr, int cs,
                            const uint8_t* __restrict__ ref,  int rs,
                            int w, int h, int bs, int step,
                            int bx_cnt, int by_cnt,
                            const MotionVector* __restrict__ parent_mvs,
                            int p_bx, int p_by, int p_step,
                            int search_param, float lambda_norm,
                            MotionVector* __restrict__ out_mvs) {
    const int lane = threadIdx.x;
    const int blk_linear = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_linear >= bx_cnt * by_cnt) return;

    const int bx = blk_linear % bx_cnt;
    const int by = blk_linear / bx_cnt;
    const int x0 = bx * step;
    const int y0 = by * step;

    RegBlockU8 rb;
    rb.load(curr, cs, w, h, x0, y0, bs, lane);

    int px = clamp_i((x0 / 2) / max(1, p_step), 0, p_bx - 1);
    int py = clamp_i((y0 / 2) / max(1, p_step), 0, p_by - 1);

    auto load_pmv = [&](int ix, int iy) {
        ix = clamp_i(ix, 0, p_bx - 1);
        iy = clamp_i(iy, 0, p_by - 1);
        MotionVector m = parent_mvs[iy * p_bx + ix];
        m.dx *= 2.0f;
        m.dy *= 2.0f;
        return m;
    };

    MotionVector p_c = load_pmv(px,     py);
    MotionVector p_l = load_pmv(px - 1, py);
    MotionVector p_r = load_pmv(px + 1, py);
    MotionVector p_u = load_pmv(px,     py - 1);
    MotionVector p_d = load_pmv(px,     py + 1);

    float pred_x = median5(p_c.dx, p_l.dx, p_r.dx, p_u.dx, p_d.dx);
    float pred_y = median5(p_c.dy, p_l.dy, p_r.dy, p_u.dy, p_d.dy);

    auto mv_penalty = [&](int dx, int dy) -> float {
        float ddx = static_cast<float>(dx) - pred_x;
        float ddy = static_cast<float>(dy) - pred_y;
        return lambda_norm * (ddx * ddx + ddy * ddy);
    };

    int cand_x[7] = {
        0,
        static_cast<int>(rintf(p_c.dx)),
        static_cast<int>(rintf(pred_x)),
        static_cast<int>(rintf(p_l.dx)),
        static_cast<int>(rintf(p_r.dx)),
        static_cast<int>(rintf(p_u.dx)),
        static_cast<int>(rintf(p_d.dx))
    };
    int cand_y[7] = {
        0,
        static_cast<int>(rintf(p_c.dy)),
        static_cast<int>(rintf(pred_y)),
        static_cast<int>(rintf(p_l.dy)),
        static_cast<int>(rintf(p_r.dy)),
        static_cast<int>(rintf(p_u.dy)),
        static_cast<int>(rintf(p_d.dy))
    };

    int best_dx = 0, best_dy = 0;
    float best_sad  = rb.sad_int(ref, rs, w, h, x0, y0, 0, 0, lane);
    float best_cost = best_sad + 0.5f * mv_penalty(0, 0);

    #pragma unroll
    for (int i = 1; i < 7; ++i) {
        int cx = cand_x[i];
        int cy = cand_y[i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (cand_x[j] == cx && cand_y[j] == cy) { dup = true; break; }
        }
        if (dup) continue;
        float sad  = rb.sad_int(ref, rs, w, h, x0, y0, cx, cy, lane);
        float cost = sad + mv_penalty(cx, cy);
        if (cost < best_cost) {
            best_cost = cost;
            best_sad  = sad;
            best_dx   = cx;
            best_dy   = cy;
        }
    }

    static constexpr int HEX_DX[6] = { -2,  2, -1,  1, -1,  1 };
    static constexpr int HEX_DY[6] = {  0,  0, -2, -2,  2,  2 };
    static constexpr int DIA_DX[4] = { -1,  1,  0,  0 };
    static constexpr int DIA_DY[4] = {  0,  0, -1,  1 };

    int max_iters = max(1, search_param);
    for (int it = 0; it < max_iters; ++it) {
        int cur_x = best_dx, cur_y = best_dy;
        bool improved = false;
#if QTGMC_IS_RDNA4
        #pragma unroll
        for (int k = 0; k < 6; k += 2) {
            int tx0 = cur_x + HEX_DX[k],     ty0 = cur_y + HEX_DY[k];
            int tx1 = cur_x + HEX_DX[k + 1], ty1 = cur_y + HEX_DY[k + 1];
            float s0, s1;
            rb.sad_int_pair(ref, rs, w, h, x0, y0, tx0, ty0, tx1, ty1, lane, s0, s1);
            float c0 = s0 + mv_penalty(tx0, ty0);
            if (c0 < best_cost) {
                best_cost = c0; best_sad = s0; best_dx = tx0; best_dy = ty0; improved = true;
            }
            float c1 = s1 + mv_penalty(tx1, ty1);
            if (c1 < best_cost) {
                best_cost = c1; best_sad = s1; best_dx = tx1; best_dy = ty1; improved = true;
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int tx = cur_x + HEX_DX[k];
            int ty = cur_y + HEX_DY[k];
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
            float cost = sad + mv_penalty(tx, ty);
            if (cost < best_cost) {
                best_cost = cost; best_sad = sad; best_dx = tx; best_dy = ty; improved = true;
            }
        }
#endif
        if (!improved) break;
    }

    for (int it = 0; it < 2; ++it) {
        int cur_x = best_dx, cur_y = best_dy;
        bool improved = false;
#if QTGMC_IS_RDNA4
        #pragma unroll
        for (int k = 0; k < 4; k += 2) {
            int tx0 = cur_x + DIA_DX[k],     ty0 = cur_y + DIA_DY[k];
            int tx1 = cur_x + DIA_DX[k + 1], ty1 = cur_y + DIA_DY[k + 1];
            float s0, s1;
            rb.sad_int_pair(ref, rs, w, h, x0, y0, tx0, ty0, tx1, ty1, lane, s0, s1);
            float c0 = s0 + mv_penalty(tx0, ty0);
            if (c0 < best_cost) {
                best_cost = c0; best_sad = s0; best_dx = tx0; best_dy = ty0; improved = true;
            }
            float c1 = s1 + mv_penalty(tx1, ty1);
            if (c1 < best_cost) {
                best_cost = c1; best_sad = s1; best_dx = tx1; best_dy = ty1; improved = true;
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int tx = cur_x + DIA_DX[k];
            int ty = cur_y + DIA_DY[k];
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
            float cost = sad + mv_penalty(tx, ty);
            if (cost < best_cost) {
                best_cost = cost; best_sad = sad; best_dx = tx; best_dy = ty; improved = true;
            }
        }
#endif
        if (!improved) break;
    }

    if (lane == 0) {
        out_mvs[blk_linear] = MotionVector{
            static_cast<float>(best_dx),
            static_cast<float>(best_dy),
            best_sad, 0.0f
        };
    }
}

// ============================================================================
// 3. Parallel Red-Black Spatial Regularization (Hardware v_sad_u8)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_ME
void me_regularize_kernel(const uint8_t* __restrict__ curr, int cs,
                          const uint8_t* __restrict__ ref,  int rs,
                          int w, int h, int bs, int step,
                          int bx_cnt, int by_cnt,
                          MotionVector* __restrict__ mvs,
                          float lambda_norm, int parity_pass) {
    const int lane = threadIdx.x;
    const int half_bx = (bx_cnt + 1) >> 1;
    const int slot = blockIdx.x * blockDim.y + threadIdx.y;
    if (slot >= by_cnt * half_bx) return;

    const int by = slot / half_bx;
    const int bx = (slot % half_bx) * 2 + ((by ^ parity_pass) & 1);
    if (bx >= bx_cnt) return;

    const int blk_linear = by * bx_cnt + bx;
    MotionVector self = mvs[blk_linear];

    auto ld = [&](int ix, int iy) {
        ix = clamp_i(ix, 0, bx_cnt - 1);
        iy = clamp_i(iy, 0, by_cnt - 1);
        return mvs[iy * bx_cnt + ix];
    };

    MotionVector ml = ld(bx - 1, by);
    MotionVector mr = ld(bx + 1, by);
    MotionVector mu = ld(bx,     by - 1);
    MotionVector md = ld(bx,     by + 1);

    float med_x = median5(self.dx, ml.dx, mr.dx, mu.dx, md.dx);
    float med_y = median5(self.dy, ml.dy, mr.dy, mu.dy, md.dy);

    int best_dx = static_cast<int>(rintf(self.dx));
    int best_dy = static_cast<int>(rintf(self.dy));

    int cxs[5] = {
        static_cast<int>(rintf(med_x)),
        static_cast<int>(rintf(ml.dx)),
        static_cast<int>(rintf(mr.dx)),
        static_cast<int>(rintf(mu.dx)),
        static_cast<int>(rintf(md.dx))
    };
    int cys[5] = {
        static_cast<int>(rintf(med_y)),
        static_cast<int>(rintf(ml.dy)),
        static_cast<int>(rintf(mr.dy)),
        static_cast<int>(rintf(mu.dy)),
        static_cast<int>(rintf(md.dy))
    };

    bool any_diff = false;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        if (cxs[i] != best_dx || cys[i] != best_dy) { any_diff = true; break; }
    }
    if (!any_diff) return;

    auto pen = [&](float dx, float dy) {
        float ddx = dx - med_x;
        float ddy = dy - med_y;
        return lambda_norm * (ddx * ddx + ddy * ddy);
    };

    const int x0 = bx * step;
    const int y0 = by * step;

    RegBlockU8 rb;
    rb.load(curr, cs, w, h, x0, y0, bs, lane);

    float best_sad  = self.sad;
    float best_cost = self.sad + pen(self.dx, self.dy);

    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int tx = cxs[i];
        int ty = cys[i];
        if (tx == best_dx && ty == best_dy) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (cxs[j] == tx && cys[j] == ty) { dup = true; break; }
        }
        if (dup) continue;
        float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
        float cost = sad + pen(static_cast<float>(tx), static_cast<float>(ty));
        if (cost < best_cost) {
            best_cost = cost;
            best_sad  = sad;
            best_dx   = tx;
            best_dy   = ty;
        }
    }

    if (lane == 0) {
        mvs[blk_linear] = MotionVector{
            static_cast<float>(best_dx),
            static_cast<float>(best_dy),
            best_sad, 0.0f
        };
    }
}

// ============================================================================
// 4. LDS-Cached Sub-Pixel Refinement (HPEL / QPEL) + Optional Chroma + SCD
//    - RDNA 4 (gfx12): stores LDS tile in FP16 (__half -> 2x smaller LDS footprint!)
//      and evaluates horizontal pixel pairs using packed __half2 (v_pk_fma_f16)!
//    - RDNA 1/2/3 & CUDA: clean float32 LDS tile + 6-instruction DPP/warp reduction!
//    - Uses safe __syncthreads() across entire workgroup (100% Wave32 & Wave64 safe).
// ============================================================================
static constexpr int SUBPEL_WAVES_PER_WG = 4;

// Device-compiled element size queried by host to guarantee exact LDS sizing across
// fat binaries and any GPU architecture (never overflows dynamic shared memory).
__device__ __constant__ uint32_t k_subpel_lds_elem_sz =
#if QTGMC_IS_RDNA4
    static_cast<uint32_t>(sizeof(__half));
#else
    static_cast<uint32_t>(sizeof(float));
#endif

static size_t query_subpel_lds_elem_sz() {
#if defined(QTGMC_BACKEND_CUDA)
    return sizeof(float);   // the FP16 tile is RDNA 4 only: no synchronous symbol read needed
#else
    static thread_local int    cached_dev = -1;
    static thread_local size_t cached_sz  = sizeof(float);
    int cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess) return sizeof(float);
    if (cur_dev != cached_dev) {
        uint32_t dev_sz = static_cast<uint32_t>(sizeof(float));
        if (QTGMC_MEMCPY_FROM_SYMBOL(&dev_sz, k_subpel_lds_elem_sz, sizeof(dev_sz)) == hipSuccess &&
            (dev_sz == sizeof(__half) || dev_sz == sizeof(float))) {
            cached_sz = static_cast<size_t>(dev_sz);
        } else {
            // Falls back to the larger tile; drop the error so that the next QTGMC_CHECK_KERNEL() does
            // not report it as a failed kernel launch
            (void)hipGetLastError();
            cached_sz = sizeof(float);
        }
        cached_dev = cur_dev;
    }
    return cached_sz;
#endif
}

__global__ QTGMC_LAUNCH_BOUNDS_ME
void me_subpel_and_scd_kernel(const float* __restrict__ curr_y, int csy,
                              const float* __restrict__ ref_y,  int rsy,
                              const float* __restrict__ curr_u, int csu, int wu, int hu,
                              const float* __restrict__ ref_u,  int rsu,
                              const float* __restrict__ curr_v, int csv,
                              const float* __restrict__ ref_v,  int rsv,
                              int w, int h, int bs, int step,
                              int bx_cnt, int by_cnt, int subpel,
                              bool chroma_motion, float th_scd1,
                              MotionVector* __restrict__ mvs,
                              int* __restrict__ d_bad_blocks) {
    extern __shared__ uint8_t smem_raw[];

    const int lane = threadIdx.x;
    const int blk_linear = blockIdx.x * blockDim.y + threadIdx.y;
    const bool valid_blk = (blk_linear < bx_cnt * by_cnt);

    const int bx = valid_blk ? (blk_linear % bx_cnt) : 0;
    const int by = valid_blk ? (blk_linear / bx_cnt) : 0;
    const int x0 = bx * step;
    const int y0 = by * step;

    MotionVector mv = valid_blk ? mvs[blk_linear] : MotionVector{0, 0, 0, 0};
    float best_dx  = mv.dx;
    float best_dy  = mv.dy;
    float best_sad = mv.sad;

    const int tile_dim  = bs + 2;
    const int tile_size = tile_dim * tile_dim;

    if (subpel >= 2) {
        const int base_dx = static_cast<int>(rintf(best_dx));
        const int base_dy = static_cast<int>(rintf(best_dy));
        const int rx_origin = x0 + base_dx - 1;
        const int ry_origin = y0 + base_dy - 1;

#if QTGMC_IS_RDNA4
        // RDNA 4 specialized FP16-packed LDS tile + packed __half2 subpixel bilinear SAD
        __half* ref_tile = reinterpret_cast<__half*>(smem_raw) + threadIdx.y * tile_size;
        if (valid_blk) {
            for (int idx = lane; idx < tile_size; idx += 32) {
                int tx = idx % tile_dim;
                int ty = idx / tile_dim;
                ref_tile[idx] = __float2half_rn(
                    load_clamped_f(ref_y, rsy, w, h, rx_origin + tx, ry_origin + ty));
            }
        }
        __syncthreads();

        if (valid_blk) {
            // Load current block in packed __half2 pairs (2 horizontal pixels per lane slot!)
            const int pairs_per_row = bs >> 1;
            const int ppr_mask  = pairs_per_row - 1;
            const int ppr_shift = __ffs(pairs_per_row) - 1;
            const int n_pairs   = bs * pairs_per_row;
            __half2 curr_h2[16]; // up to 32x32 = 512 pairs / 32 lanes = 16 __half2/lane
            int k_cnt = 0;
            for (int idx = lane; idx < n_pairs; idx += 32) {
                int px = (idx & ppr_mask) << 1;
                int py = idx >> ppr_shift;
                float c0 = load_clamped_f(curr_y, csy, w, h, x0 + px,     y0 + py);
                float c1 = load_clamped_f(curr_y, csy, w, h, x0 + px + 1, y0 + py);
                curr_h2[k_cnt++] = __halves2half2(__float2half_rn(c0), __float2half_rn(c1));
            }

            auto lds_sad_h2 = [&](float rel_dx, float rel_dy) -> float {
                float ox = rel_dx + 1.0f;
                float oy = rel_dy + 1.0f;
                int ix = static_cast<int>(floorf(ox));
                int iy = static_cast<int>(floorf(oy));
                float ax = ox - static_cast<float>(ix);
                float ay = oy - static_cast<float>(iy);

                __half2 w00 = __float2half2_rn((1.0f - ax) * (1.0f - ay));
                __half2 w10 = __float2half2_rn(ax * (1.0f - ay));
                __half2 w01 = __float2half2_rn((1.0f - ax) * ay);
                __half2 w11 = __float2half2_rn(ax * ay);

                float acc = 0.0f;
                for (int k = 0, idx = lane; k < k_cnt; ++k, idx += 32) {
                    int lx = ((idx & ppr_mask) << 1) + ix;
                    int ly = (idx >> ppr_shift) + iy;
                    int off = ly * tile_dim + lx;

                    __half r0a = ref_tile[off];
                    __half r0b = ref_tile[off + 1];
                    __half r0c = ref_tile[off + 2];
                    __half r1a = ref_tile[off + tile_dim];
                    __half r1b = ref_tile[off + tile_dim + 1];
                    __half r1c = ref_tile[off + tile_dim + 2];

                    __half2 t00 = __halves2half2(r0a, r0b);
                    __half2 t10 = __halves2half2(r0b, r0c);
                    __half2 t01 = __halves2half2(r1a, r1b);
                    __half2 t11 = __halves2half2(r1b, r1c);

                    __half2 pred = __hfma2(w11, t11, __hfma2(w01, t01, __hfma2(w10, t10, __hmul2(w00, t00))));
                    __half2 diff = __habs2(__hsub2(curr_h2[k], pred));
                    acc += __low2float(diff) + __high2float(diff);
                }
                return arch::wave32_sum_f32(acc);
            };

            static constexpr float OFF_X[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
            static constexpr float OFF_Y[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

            // Evaluate initial center/preserved fractional MV in the exact same FP16/LDS
            // domain as subpixel candidates (fixes uint8-vs-float mismatch & RefineMotion snap)
            float rel_best_x = fminf(fmaxf(best_dx - static_cast<float>(base_dx), -0.5f), 0.5f);
            float rel_best_y = fminf(fmaxf(best_dy - static_cast<float>(base_dy), -0.5f), 0.5f);
            best_sad = lds_sad_h2(rel_best_x, rel_best_y);
            if (rel_best_x != 0.0f || rel_best_y != 0.0f) {
                float sad0 = lds_sad_h2(0.0f, 0.0f);
                if (sad0 < best_sad) {
                    best_sad = sad0; rel_best_x = 0.0f; rel_best_y = 0.0f;
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float tx = 0.5f * OFF_X[k];
                float ty = 0.5f * OFF_Y[k];
                float sad = lds_sad_h2(tx, ty);
                if (sad < best_sad) {
                    best_sad = sad; rel_best_x = tx; rel_best_y = ty;
                }
            }
            if (subpel >= 4) {
                float cx = rel_best_x, cy = rel_best_y;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float tx = fminf(fmaxf(cx + 0.25f * OFF_X[k], -0.75f), 0.75f);
                    float ty = fminf(fmaxf(cy + 0.25f * OFF_Y[k], -0.75f), 0.75f);
                    float sad = lds_sad_h2(tx, ty);
                    if (sad < best_sad) {
                        best_sad = sad; rel_best_x = tx; rel_best_y = ty;
                    }
                }
            }
            best_dx = static_cast<float>(base_dx) + rel_best_x;
            best_dy = static_cast<float>(base_dy) + rel_best_y;
        }
#else
        // RDNA 1/2/3 & portable FP32 LDS path
        float* ref_tile = reinterpret_cast<float*>(smem_raw) + threadIdx.y * tile_size;
        if (valid_blk) {
            for (int idx = lane; idx < tile_size; idx += 32) {
                int tx = idx % tile_dim;
                int ty = idx / tile_dim;
                ref_tile[idx] = load_clamped_f(ref_y, rsy, w, h, rx_origin + tx, ry_origin + ty);
            }
        }
        __syncthreads();

        if (valid_blk) {
            RegBlockF32 rb;
            rb.load(curr_y, csy, w, h, x0, y0, bs, lane);

            auto lds_sad_subpel = [&](float rel_dx, float rel_dy) -> float {
                float ox = rel_dx + 1.0f;
                float oy = rel_dy + 1.0f;
                int ix = static_cast<int>(floorf(ox));
                int iy = static_cast<int>(floorf(oy));
                float ax = ox - static_cast<float>(ix);
                float ay = oy - static_cast<float>(iy);

                float w00 = (1.0f - ax) * (1.0f - ay);
                float w10 = ax * (1.0f - ay);
                float w01 = (1.0f - ax) * ay;
                float w11 = ax * ay;

                float acc = 0.0f;
                for (int k = 0, idx = lane; k < rb.count; ++k, idx += 32) {
                    int lx = (idx & rb.bs_mask) + ix;
                    int ly = (idx >> rb.bs_shift) + iy;
                    int off = ly * tile_dim + lx;
                    float r = w00 * ref_tile[off] +
                              w10 * ref_tile[off + 1] +
                              w01 * ref_tile[off + tile_dim] +
                              w11 * ref_tile[off + tile_dim + 1];
                    acc += fabsf(rb.vals[k] - r);
                }
                return arch::wave32_sum_f32(acc);
            };

            static constexpr float OFF_X[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
            static constexpr float OFF_Y[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

            float rel_best_x = fminf(fmaxf(best_dx - static_cast<float>(base_dx), -0.5f), 0.5f);
            float rel_best_y = fminf(fmaxf(best_dy - static_cast<float>(base_dy), -0.5f), 0.5f);
            best_sad = lds_sad_subpel(rel_best_x, rel_best_y);
            if (rel_best_x != 0.0f || rel_best_y != 0.0f) {
                float sad0 = lds_sad_subpel(0.0f, 0.0f);
                if (sad0 < best_sad) {
                    best_sad = sad0; rel_best_x = 0.0f; rel_best_y = 0.0f;
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float tx = 0.5f * OFF_X[k];
                float ty = 0.5f * OFF_Y[k];
                float sad = lds_sad_subpel(tx, ty);
                if (sad < best_sad) {
                    best_sad = sad; rel_best_x = tx; rel_best_y = ty;
                }
            }
            if (subpel >= 4) {
                float cx = rel_best_x, cy = rel_best_y;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float tx = fminf(fmaxf(cx + 0.25f * OFF_X[k], -0.75f), 0.75f);
                    float ty = fminf(fmaxf(cy + 0.25f * OFF_Y[k], -0.75f), 0.75f);
                    float sad = lds_sad_subpel(tx, ty);
                    if (sad < best_sad) {
                        best_sad = sad; rel_best_x = tx; rel_best_y = ty;
                    }
                }
            }
            best_dx = static_cast<float>(base_dx) + rel_best_x;
            best_dy = static_cast<float>(base_dy) + rel_best_y;
        }
#endif
    }

    // Aggregate bad-block count per workgroup (1 global atomicAdd per WG instead of 4)
    __shared__ int s_wg_bad[SUBPEL_WAVES_PER_WG];
    if (lane == 0) s_wg_bad[threadIdx.y] = 0;

    if (valid_blk) {
        // Optional Chroma SAD contribution (weighted 0.25 each for U and V)
        float chroma_sad = 0.0f;
        if (chroma_motion && curr_u && ref_u && curr_v && ref_v) {
            float sx = static_cast<float>(wu) / static_cast<float>(w);
            float sy = static_cast<float>(hu) / static_cast<float>(h);
            int cbs_x = max(2, static_cast<int>(rintf(bs * sx)));
            int cbs_y = max(2, static_cast<int>(rintf(bs * sy)));
            int cx0   = static_cast<int>(rintf(x0 * sx));
            int cy0   = static_cast<int>(rintf(y0 * sy));
            int cn    = cbs_x * cbs_y;

            float acc = 0.0f;
            for (int idx = lane; idx < cn; idx += 32) {
                int lx = idx % cbs_x;
                int ly = idx / cbs_x;
                float cu = load_clamped_f(curr_u, csu, wu, hu, cx0 + lx, cy0 + ly);
                float ru = sample_bilinear(ref_u, rsu, wu, hu,
                                           static_cast<float>(cx0 + lx) + best_dx * sx,
                                           static_cast<float>(cy0 + ly) + best_dy * sy);
                float cv = load_clamped_f(curr_v, csv, wu, hu, cx0 + lx, cy0 + ly);
                float rv = sample_bilinear(ref_v, rsv, wu, hu,
                                           static_cast<float>(cx0 + lx) + best_dx * sx,
                                           static_cast<float>(cy0 + ly) + best_dy * sy);
                acc += fabsf(cu - ru) + fabsf(cv - rv);
            }
            chroma_sad = arch::wave32_sum_f32(acc) * (0.25f * static_cast<float>(bs * bs) / static_cast<float>(cn));
        }

        float sad_8x8 = (best_sad + chroma_sad) * (64.0f / static_cast<float>(bs * bs));

        if (lane == 0) {
            mvs[blk_linear] = MotionVector{ best_dx, best_dy, sad_8x8, 0.0f };
            if (sad_8x8 > th_scd1) {
                s_wg_bad[threadIdx.y] = 1;
            }
        }
    }

    __syncthreads();
    if (lane == 0 && threadIdx.y == 0) {
        int wg_sum = 0;
        #pragma unroll
        for (int i = 0; i < SUBPEL_WAVES_PER_WG; ++i) wg_sum += s_wg_bad[i];
        if (wg_sum > 0) atomicAdd(d_bad_blocks, wg_sum);
    }
}

// ============================================================================
// Host Launcher
// ============================================================================
void launch_motion_estimate(const GpuPlane& curr_y, const GpuPyramid& curr_pyr,
                            const GpuPlane& ref_y,  const GpuPyramid& ref_pyr,
                            const GpuPlane* curr_u, const GpuPlane* ref_u,
                            const GpuPlane* curr_v, const GpuPlane* ref_v,
                            MotionField& out_mv, MeWorkspace& ws,
                            const QTGMCParams& params, hipStream_t stream) {
    const int n_levels = std::min(curr_pyr.num_levels, ref_pyr.num_levels);
    if (n_levels <= 0 || out_mv.total_blocks() <= 0) return;
    constexpr int WAVES_PER_WG = 4;
    dim3 block(32, WAVES_PER_WG);

    // 1. Coarsest pyramid level: hardware v_sad_u8 exhaustive search
    {
        int L = n_levels - 1;
        const GpuPlaneU8& cp = curr_pyr.u8_levels[L];
        const GpuPlaneU8& rp = ref_pyr.u8_levels[L];
        MotionField& dst     = (L == 0) ? out_mv : ws.coarse_tmp[L];
        int step  = dst.block_size - dst.overlap;
        int total = dst.total_blocks();
        dim3 grid((total + WAVES_PER_WG - 1) / WAVES_PER_WG);
        int coarse_r = (L >= 2) ? 4 : 6;

        hipLaunchKernelGGL(me_coarse_search_kernel, grid, block, 0, stream,
                           cp.ptr, cp.stride, rp.ptr, rp.stride,
                           cp.width, cp.height, dst.block_size, step,
                           dst.bx, dst.by, coarse_r, dst.d_mvs);
    }

    // 2. Refine down pyramid to full resolution (L = n_levels - 2 .. 0)
    for (int L = n_levels - 2; L >= 0; --L) {
        const GpuPlaneU8& cp      = curr_pyr.u8_levels[L];
        const GpuPlaneU8& rp      = ref_pyr.u8_levels[L];
        const MotionField& parent = ws.coarse_tmp[L + 1];
        MotionField& dst          = (L == 0) ? out_mv : ws.coarse_tmp[L];

        int step   = dst.block_size - dst.overlap;
        int p_step = parent.block_size - parent.overlap;
        int total  = dst.total_blocks();
        dim3 grid((total + WAVES_PER_WG - 1) / WAVES_PER_WG);

        float lambda_norm = params.lambda * (1.0f / 256.0f) *
                            static_cast<float>(dst.block_size * dst.block_size) /
                            static_cast<float>(params.block_size * params.block_size);

        hipLaunchKernelGGL(me_refine_level_kernel, grid, block, 0, stream,
                           cp.ptr, cp.stride, rp.ptr, rp.stride,
                           cp.width, cp.height, dst.block_size, step,
                           dst.bx, dst.by,
                           parent.d_mvs, parent.bx, parent.by, p_step,
                           params.search_param, lambda_norm, dst.d_mvs);
    }

    // 3. Full-res In-Place Red-Black Checkerboard Spatial Regularization (2 half-grid passes)
    {
        const GpuPlaneU8& cp = curr_pyr.u8_levels[0];
        const GpuPlaneU8& rp = ref_pyr.u8_levels[0];
        int step       = out_mv.block_size - out_mv.overlap;
        int half_total = out_mv.by * ((out_mv.bx + 1) >> 1);
        dim3 grid((half_total + WAVES_PER_WG - 1) / WAVES_PER_WG);
        float lambda_norm = params.lambda * (1.0f / 256.0f);

        hipLaunchKernelGGL(me_regularize_kernel, grid, block, 0, stream,
                           cp.ptr, cp.stride, rp.ptr, rp.stride,
                           cp.width, cp.height, out_mv.block_size, step,
                           out_mv.bx, out_mv.by,
                           out_mv.d_mvs, lambda_norm, 0);

        hipLaunchKernelGGL(me_regularize_kernel, grid, block, 0, stream,
                           cp.ptr, cp.stride, rp.ptr, rp.stride,
                           cp.width, cp.height, out_mv.block_size, step,
                           out_mv.bx, out_mv.by,
                           out_mv.d_mvs, lambda_norm, 1);
    }

    // 4. LDS-Cached Sub-Pixel Refinement (device-verified LDS size) + Chroma + SCD
    {
        HIP_CHECK(hipMemsetAsync(out_mv.d_bad_blocks, 0, sizeof(int), stream));
        int step  = out_mv.block_size - out_mv.overlap;
        int total = out_mv.total_blocks();
        dim3 grid((total + SUBPEL_WAVES_PER_WG - 1) / SUBPEL_WAVES_PER_WG);
        size_t lds_bytes = 0;
        if (params.subpel >= 2) {
            size_t elem_sz = query_subpel_lds_elem_sz();
            lds_bytes = static_cast<size_t>(SUBPEL_WAVES_PER_WG) *
                        (out_mv.block_size + 2) * (out_mv.block_size + 2) * elem_sz;
        }

        hipLaunchKernelGGL(me_subpel_and_scd_kernel, grid, block, lds_bytes, stream,
                           curr_y.ptr, curr_y.stride, ref_y.ptr, ref_y.stride,
                           curr_u ? curr_u->ptr : nullptr, curr_u ? curr_u->stride : 0,
                           curr_u ? curr_u->width : 0,     curr_u ? curr_u->height : 0,
                           ref_u  ? ref_u->ptr  : nullptr, ref_u  ? ref_u->stride  : 0,
                           curr_v ? curr_v->ptr : nullptr, curr_v ? curr_v->stride : 0,
                           ref_v  ? ref_v->ptr  : nullptr, ref_v  ? ref_v->stride  : 0,
                           curr_y.width, curr_y.height, out_mv.block_size, step,
                           out_mv.bx, out_mv.by, params.subpel,
                           params.chroma_motion, params.eff_th_scd1(),
                           out_mv.d_mvs, out_mv.d_bad_blocks);
        QTGMC_CHECK_KERNEL();
    }
}

// ============================================================================
// 5. RefineMotion (MRecalculate equivalent, VapourSynth QTGMC RefineMotion=True)
//    Projects coarse MVs onto half-block grid; keeps smooth parent MV where
//    SAD <= th_sad1/2 and locally re-searches high-error edge/object blocks!
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_ME
void me_recalculate_kernel(const uint8_t* __restrict__ curr, int cs,
                           const uint8_t* __restrict__ ref,  int rs,
                           int w, int h, int f_bs, int f_step,
                           int f_bx, int f_by,
                           const MotionVector* __restrict__ coarse_mvs,
                           int c_bx, int c_by, int c_bs, int c_step,
                           int search_param, float lambda_norm, float thsad_recalc,
                           MotionVector* __restrict__ out_mvs) {
    const int lane = threadIdx.x;
    const int blk_linear = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_linear >= f_bx * f_by) return;

    const int bx = blk_linear % f_bx;
    const int by = blk_linear / f_bx;
    const int x0 = bx * f_step;
    const int y0 = by * f_step;

    const int cx_center = x0 + (f_bs >> 1);
    const int cy_center = y0 + (f_bs >> 1);
    const int px = clamp_i((cx_center - (c_bs >> 1) + (c_step >> 1)) / max(1, c_step), 0, c_bx - 1);
    const int py = clamp_i((cy_center - (c_bs >> 1) + (c_step >> 1)) / max(1, c_step), 0, c_by - 1);

    auto ld_c = [&](int ix, int iy) {
        return coarse_mvs[clamp_i(iy, 0, c_by - 1) * c_bx + clamp_i(ix, 0, c_bx - 1)];
    };

    MotionVector p_c = ld_c(px,     py);
    RegBlockU8 rb;
    rb.load(curr, cs, w, h, x0, y0, f_bs, lane);

    int best_dx = static_cast<int>(rintf(p_c.dx));
    int best_dy = static_cast<int>(rintf(p_c.dy));
    float parent_sad = rb.sad_int(ref, rs, w, h, x0, y0, best_dx, best_dy, lane);
    float parent_sad_8x8 = parent_sad * (64.0f / static_cast<float>(f_bs * f_bs));

    // MRecalculate threshold: preserve coherent parent vector when block already matches well!
    if (parent_sad_8x8 <= thsad_recalc) {
        if (lane == 0) {
            out_mvs[blk_linear] = MotionVector{ p_c.dx, p_c.dy, parent_sad, 0.0f };
        }
        return;
    }

    MotionVector p_l = ld_c(px - 1, py);
    MotionVector p_r = ld_c(px + 1, py);
    MotionVector p_u = ld_c(px,     py - 1);
    MotionVector p_d = ld_c(px,     py + 1);

    float pred_x = median5(p_c.dx, p_l.dx, p_r.dx, p_u.dx, p_d.dx);
    float pred_y = median5(p_c.dy, p_l.dy, p_r.dy, p_u.dy, p_d.dy);

    auto mv_pen = [&](int dx, int dy) -> float {
        float ddx = static_cast<float>(dx) - pred_x;
        float ddy = static_cast<float>(dy) - pred_y;
        return lambda_norm * (ddx * ddx + ddy * ddy);
    };

    float best_sad  = parent_sad;
    float best_cost = parent_sad + mv_pen(best_dx, best_dy);

    int cxs[7] = {
        best_dx,
        0,
        static_cast<int>(rintf(pred_x)),
        static_cast<int>(rintf(p_l.dx)),
        static_cast<int>(rintf(p_r.dx)),
        static_cast<int>(rintf(p_u.dx)),
        static_cast<int>(rintf(p_d.dx))
    };
    int cys[7] = {
        best_dy,
        0,
        static_cast<int>(rintf(pred_y)),
        static_cast<int>(rintf(p_l.dy)),
        static_cast<int>(rintf(p_r.dy)),
        static_cast<int>(rintf(p_u.dy)),
        static_cast<int>(rintf(p_d.dy))
    };

    #pragma unroll
    for (int i = 1; i < 7; ++i) {
        int tx = cxs[i], ty = cys[i];
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (cxs[j] == tx && cys[j] == ty) { dup = true; break; }
        }
        if (dup) continue;
        float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
        float cost = sad + mv_pen(tx, ty);
        if (cost < best_cost) {
            best_cost = cost; best_sad = sad; best_dx = tx; best_dy = ty;
        }
    }

    static constexpr int HEX_DX[6] = { -2,  2, -1,  1, -1,  1 };
    static constexpr int HEX_DY[6] = {  0,  0, -2, -2,  2,  2 };
    static constexpr int DIA_DX[4] = { -1,  1,  0,  0 };
    static constexpr int DIA_DY[4] = {  0,  0, -1,  1 };

    int max_iters = max(1, search_param);
    for (int it = 0; it < max_iters; ++it) {
        int cur_x = best_dx, cur_y = best_dy;
        bool improved = false;
#if QTGMC_IS_RDNA4
        #pragma unroll
        for (int k = 0; k < 6; k += 2) {
            int tx0 = cur_x + HEX_DX[k],     ty0 = cur_y + HEX_DY[k];
            int tx1 = cur_x + HEX_DX[k + 1], ty1 = cur_y + HEX_DY[k + 1];
            float s0, s1;
            rb.sad_int_pair(ref, rs, w, h, x0, y0, tx0, ty0, tx1, ty1, lane, s0, s1);
            float c0 = s0 + mv_pen(tx0, ty0);
            if (c0 < best_cost) { best_cost = c0; best_sad = s0; best_dx = tx0; best_dy = ty0; improved = true; }
            float c1 = s1 + mv_pen(tx1, ty1);
            if (c1 < best_cost) { best_cost = c1; best_sad = s1; best_dx = tx1; best_dy = ty1; improved = true; }
        }
#else
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int tx = cur_x + HEX_DX[k], ty = cur_y + HEX_DY[k];
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
            float cost = sad + mv_pen(tx, ty);
            if (cost < best_cost) { best_cost = cost; best_sad = sad; best_dx = tx; best_dy = ty; improved = true; }
        }
#endif
        if (!improved) break;
    }

    for (int it = 0; it < 2; ++it) {
        int cur_x = best_dx, cur_y = best_dy;
        bool improved = false;
#if QTGMC_IS_RDNA4
        #pragma unroll
        for (int k = 0; k < 4; k += 2) {
            int tx0 = cur_x + DIA_DX[k],     ty0 = cur_y + DIA_DY[k];
            int tx1 = cur_x + DIA_DX[k + 1], ty1 = cur_y + DIA_DY[k + 1];
            float s0, s1;
            rb.sad_int_pair(ref, rs, w, h, x0, y0, tx0, ty0, tx1, ty1, lane, s0, s1);
            float c0 = s0 + mv_pen(tx0, ty0);
            if (c0 < best_cost) { best_cost = c0; best_sad = s0; best_dx = tx0; best_dy = ty0; improved = true; }
            float c1 = s1 + mv_pen(tx1, ty1);
            if (c1 < best_cost) { best_cost = c1; best_sad = s1; best_dx = tx1; best_dy = ty1; improved = true; }
        }
#else
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int tx = cur_x + DIA_DX[k], ty = cur_y + DIA_DY[k];
            float sad  = rb.sad_int(ref, rs, w, h, x0, y0, tx, ty, lane);
            float cost = sad + mv_pen(tx, ty);
            if (cost < best_cost) { best_cost = cost; best_sad = sad; best_dx = tx; best_dy = ty; improved = true; }
        }
#endif
        if (!improved) break;
    }

    if (lane == 0) {
        out_mvs[blk_linear] = MotionVector{
            static_cast<float>(best_dx),
            static_cast<float>(best_dy),
            best_sad, 0.0f
        };
    }
}

void launch_motion_recalculate(const GpuPlane& curr_y, const GpuPyramid& curr_pyr,
                               const GpuPlane& ref_y,  const GpuPyramid& ref_pyr,
                               const GpuPlane* curr_u, const GpuPlane* ref_u,
                               const GpuPlane* curr_v, const GpuPlane* ref_v,
                               const MotionField& coarse_mv, MotionField& fine_mv,
                               const QTGMCParams& params, hipStream_t stream) {
    constexpr int WAVES_PER_WG = 4;
    dim3 block(32, WAVES_PER_WG);
    const int f_step = fine_mv.block_size - fine_mv.overlap;
    const int c_step = coarse_mv.block_size - coarse_mv.overlap;
    const int total  = fine_mv.total_blocks();
    if (total <= 0) return;
    dim3 grid((total + WAVES_PER_WG - 1) / WAVES_PER_WG);

    // Scale lambda proportionally to fine block area & use th_sad1 / 2 threshold (qtgmc.py:717)
    float lambda_norm  = params.lambda * (1.0f / 256.0f) *
                         static_cast<float>(fine_mv.block_size * fine_mv.block_size) /
                         static_cast<float>(coarse_mv.block_size * coarse_mv.block_size);
    // ChromaMotion parity note: MVTools MRecalculate(chroma=ChromaMotion) compares a
    // luma+chroma SAD against thSAD * 1.5. me_recalculate_kernel's keep-parent gate uses a
    // luma-only u8 SAD, so the matching threshold is the unscaled nominal th_sad1 / 2
    // (luma + 0.5*luma <= 1.5*T  <=>  luma <= T). Deliberately NOT eff_th_sad1(): that
    // would make the gate 1.5x too lenient. The refined vectors' stored SAD and SCD count
    // come from me_subpel_and_scd_kernel below, which adds chroma and uses eff_th_scd1().
    float thsad_recalc = params.th_sad1 * 0.5f;

    hipLaunchKernelGGL(me_recalculate_kernel, grid, block, 0, stream,
                       curr_pyr.u8_levels[0].ptr, curr_pyr.u8_levels[0].stride,
                       ref_pyr.u8_levels[0].ptr,  ref_pyr.u8_levels[0].stride,
                       curr_y.width, curr_y.height,
                       fine_mv.block_size, f_step, fine_mv.bx, fine_mv.by,
                       coarse_mv.d_mvs, coarse_mv.bx, coarse_mv.by,
                       coarse_mv.block_size, c_step,
                       params.search_param, lambda_norm, thsad_recalc,
                       fine_mv.d_mvs);

    // Subpixel refinement + optional chroma SAD + SCD count on refined fine grid
    HIP_CHECK(hipMemsetAsync(fine_mv.d_bad_blocks, 0, sizeof(int), stream));
    dim3 sub_grid((total + SUBPEL_WAVES_PER_WG - 1) / SUBPEL_WAVES_PER_WG);

    size_t lds_bytes = 0;
    if (params.subpel >= 2) {
        size_t elem_sz = query_subpel_lds_elem_sz();
        lds_bytes = static_cast<size_t>(SUBPEL_WAVES_PER_WG) *
                    (fine_mv.block_size + 2) * (fine_mv.block_size + 2) * elem_sz;
    }

    hipLaunchKernelGGL(me_subpel_and_scd_kernel, sub_grid, block, lds_bytes, stream,
                       curr_y.ptr, curr_y.stride, ref_y.ptr, ref_y.stride,
                       curr_u ? curr_u->ptr : nullptr, curr_u ? curr_u->stride : 0,
                       curr_u ? curr_u->width : 0,     curr_u ? curr_u->height : 0,
                       ref_u  ? ref_u->ptr  : nullptr, ref_u  ? ref_u->stride  : 0,
                       curr_v ? curr_v->ptr : nullptr, curr_v ? curr_v->stride : 0,
                       ref_v  ? ref_v->ptr  : nullptr, ref_v  ? ref_v->stride  : 0,
                       curr_y.width, curr_y.height, fine_mv.block_size, f_step,
                       fine_mv.bx, fine_mv.by, params.subpel,
                       params.chroma_motion, params.eff_th_scd1(),
                       fine_mv.d_mvs, fine_mv.d_bad_blocks);
    QTGMC_CHECK_KERNEL();
}

} // namespace kernels
} // namespace qtgmc
