#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"

namespace qtgmc {
namespace kernels {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Clamp a field line index while preserving parity (parity = 0 even, 1 odd)
__device__ __forceinline__ int clamp_field_y(int y, int parity, int h) {
    if (h <= 1) return 0;
    int max_y = ((h - 1 - parity) >= 0) ? (parity + ((h - 1 - parity) & ~1)) : parity;
    if (y < parity) return parity;
    if (y > max_y)  return max_y;
    return y;
}

__device__ __forceinline__ float load_clamped(const float* __restrict__ ptr, int stride,
                                              int w, int h, int x, int y) {
    x = clamp_i(x, 0, w - 1);
    y = clamp_i(y, 0, h - 1);
    return ptr[y * stride + x];
}

// Streaming rank-2 tracker: after pushing a multiset, mn1/mn2 hold its smallest and
// 2nd smallest value and mx1/mx2 its largest and 2nd largest (duplicates counted,
// identical to sorted[1] / sorted[n-2] of the RgTools sort networks). Branchless.
__device__ __forceinline__ void si_push_rank2(float v, float& mn1, float& mn2,
                                              float& mx1, float& mx2) {
    mn2 = fminf(mn2, fmaxf(mn1, v));
    mn1 = fminf(mn1, v);
    mx2 = fmaxf(mx2, fminf(mx1, v));
    mx1 = fmaxf(mx1, v);
}

__device__ __forceinline__ float load_field_lin(const float* __restrict__ ptr, int stride,
                                                int w, int y, float fx) {
    int x0 = static_cast<int>(floorf(fx));
    float a = fx - static_cast<float>(x0);
    int c0 = clamp_i(x0, 0, w - 1);
    int c1 = clamp_i(x0 + 1, 0, w - 1);
    const float* row = ptr + y * stride;
    return fmaf(a, row[c1] - row[c0], row[c0]);
}

// ============================================================================
// 1. Field-Aligned Catmull-Rom Bob (equivalent to QTGMC sh_Bob(0, 0.5))
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void bob_catmull_rom_kernel(const float* __restrict__ src, int src_stride,
                                       float* __restrict__ dst, int dst_stride,
                                       int w, int h, int parity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if ((y & 1) == parity) {
        dst[y * dst_stride + x] = src[y * src_stride + x];
        return;
    }

    int ym3 = clamp_field_y(y - 3, parity, h);
    int ym1 = clamp_field_y(y - 1, parity, h);
    int yp1 = clamp_field_y(y + 1, parity, h);
    int yp3 = clamp_field_y(y + 3, parity, h);

    float p0 = src[ym3 * src_stride + x];
    float p1 = src[ym1 * src_stride + x];
    float p2 = src[yp1 * src_stride + x];
    float p3 = src[yp3 * src_stride + x];

    // Catmull-Rom (b=0, c=0.5) at t=0.5: [-1, 9, 9, -1] / 16
    float v = (-p0 + 9.0f * (p1 + p2) - p3) * 0.0625f;
    dst[y * dst_stride + x] = fminf(fmaxf(v, 0.0f), 255.0f);
}

// ============================================================================
// 2. Built-in GPU Structure-Tensor Guided Multi-Angle Edge-Directed Cubic (EDI)
//    - Computes 2D field structure tensor to separate true 1D diagonal edges
//      (high anisotropy) from 2D textures/plaids (low anisotropy -> exact cubic).
//    - Searches only edge angles consistent with local gradient orientation,
//      preventing periodic phase aliasing on fine textures while keeping
//      stair-step-free diagonals on sharp edges.
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void edi_directional_kernel(const float* __restrict__ src, int src_stride,
                                       float* __restrict__ dst, int dst_stride,
                                       int w, int h, int parity, int max_angle) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if ((y & 1) == parity) {
        dst[y * dst_stride + x] = src[y * src_stride + x];
        return;
    }

    int ym3 = clamp_field_y(y - 3, parity, h);
    int ym1 = clamp_field_y(y - 1, parity, h);
    int yp1 = clamp_field_y(y + 1, parity, h);
    int yp3 = clamp_field_y(y + 3, parity, h);

    const float* r_m3 = src + ym3 * src_stride;
    const float* r_m1 = src + ym1 * src_stride;
    const float* r_p1 = src + yp1 * src_stride;
    const float* r_p3 = src + yp3 * src_stride;

    // 4-tap Catmull-Rom vertical cubic baseline
    float v_m3 = r_m3[x];
    float v_m1 = r_m1[x];
    float v_p1 = r_p1[x];
    float v_p3 = r_p3[x];
    float vert_cubic = (-v_m3 + 9.0f * (v_m1 + v_p1) - v_p3) * 0.0625f;
    vert_cubic = fminf(fmaxf(vert_cubic, 0.0f), 255.0f);

    // Local vertical activity check:
    // Directional search is only needed where known field lines y-1 and y+1 actually
    // disagree vertically (true edge crossing). When v_m1 ~= v_p1 (e.g., interior or
    // tip of a thin object over dark background), vertical cubic is already exact.
    float vert_diff = fabsf(v_m1 - v_p1);
    if (vert_diff < 4.0f) {
        dst[y * dst_stride + x] = vert_cubic;
        return;
    }
    float v_lo = fminf(v_m1, v_p1);
    float v_hi = fmaxf(v_m1, v_p1);
    int eff_max_angle = clamp_i(max_angle, 0, 5);
    if (eff_max_angle == 0) {
        dst[y * dst_stride + x] = vert_cubic;
        return;
    }

    // 2D Structure Tensor over 5x2 known-field neighborhood (ym1, yp1)
    // Distinguishes genuine 1D diagonal edges (anisotropy -> 1) from 2D textures/plaids (anisotropy -> 0)
    float Jxx = 0.0f, Jyy = 0.0f, Jxy = 0.0f;
    #pragma unroll
    for (int k = -2; k <= 2; ++k) {
        int xm = clamp_i(x + k - 1, 0, w - 1);
        int xc = clamp_i(x + k,     0, w - 1);
        int xp = clamp_i(x + k + 1, 0, w - 1);

        // Horizontal derivative (average of top & bottom known lines, scaled to 1px)
        float gx = 0.25f * ((r_m1[xp] - r_m1[xm]) + (r_p1[xp] - r_p1[xm]));
        // Vertical derivative across field gap (2px spacing -> *0.5 for 1px)
        float gy = 0.5f * (r_p1[xc] - r_m1[xc]);

        float wt = (k == 0) ? 2.0f : (abs(k) == 1 ? 1.5f : 1.0f);
        Jxx += wt * gx * gx;
        Jyy += wt * gy * gy;
        Jxy += wt * gx * gy;
    }

    float trace = Jxx + Jyy;
    float disc  = sqrtf(fmaxf(0.0f, (Jxx - Jyy) * (Jxx - Jyy) + 4.0f * Jxy * Jxy));
    // Anisotropy coherence in [0, 1]: high ONLY on clean 1D edges!
    float coherence = disc / (trace + 25.0f);
    if (coherence < 0.35f) {
        dst[y * dst_stride + x] = vert_cubic;
        return;
    }

    // Structure tensor tangent direction: edge runs along (-gy, gx), so dx/dy = -gy/gx -> Jxy sign
    // Specifically, if gx*gy > 0 (brighter bottom-right), isophote goes down-left (dx < 0)
    int dir_sign = (Jxy > 0.0f) ? -1 : 1;

    // Estimated edge slope from tensor to constrain search window around true edge angle
    float tensor_dx = 0.0f;
    if (Jxx > 1.0f) {
        tensor_dx = fminf(fmaxf(-Jxy / (Jxx + 1e-4f), -static_cast<float>(eff_max_angle)),
                          static_cast<float>(eff_max_angle));
    }

    auto eval_dir_cost = [&](float dx) -> float {
        float fx = static_cast<float>(x);
        float a0 = load_field_lin(src, src_stride, w, ym1, fx - dx);
        float b0 = load_field_lin(src, src_stride, w, yp1, fx + dx);
        float center_diff = fabsf(a0 - b0);

        if (fabsf(dx) > 0.01f) {
            // Invariant #1: Directional pair must actually align better than vertical
            // AND interpolate within the local vertical endpoint envelope [v_lo, v_hi].
            // Prevents grabbing unrelated dark/bright background pixels off thin edges.
            float mid = 0.5f * (a0 + b0);
            if (mid < v_lo - 2.0f || mid > v_hi + 2.0f) return 1e9f;
            if (center_diff > vert_diff * 0.75f) return 1e9f;

            // Invariant #2: Span monotonicity between x and x +/- dx.
            // A genuine 1D edge passing through (x, y) transitions monotonically from
            // (x, y-1) -> (x-dx, y-1) and (x, y+1) -> (x+dx, y+1). Rejects wide angles
            // that leap OVER a thin object to match flat background on both sides!
            float adx = fabsf(dx);
            if (adx >= 1.25f) {
                float t_lo = fminf(v_m1, a0) - 6.0f;
                float t_hi = fmaxf(v_m1, a0) + 6.0f;
                float b_lo = fminf(v_p1, b0) - 6.0f;
                float b_hi = fmaxf(v_p1, b0) + 6.0f;

                float tm = load_field_lin(src, src_stride, w, ym1, fx - 0.5f * dx);
                float bm = load_field_lin(src, src_stride, w, yp1, fx + 0.5f * dx);
                if (tm < t_lo || tm > t_hi || bm < b_lo || bm > b_hi) return 1e9f;

                if (adx >= 2.25f) {
                    float t1 = load_field_lin(src, src_stride, w, ym1, fx - 0.25f * dx);
                    float t3 = load_field_lin(src, src_stride, w, ym1, fx - 0.75f * dx);
                    float b1 = load_field_lin(src, src_stride, w, yp1, fx + 0.25f * dx);
                    float b3 = load_field_lin(src, src_stride, w, yp1, fx + 0.75f * dx);
                    if (t1 < t_lo || t1 > t_hi || t3 < t_lo || t3 > t_hi ||
                        b1 < b_lo || b1 > b_hi || b3 < b_lo || b3 > b_hi) {
                        return 1e9f;
                    }
                }
            }
        }

        float cost = 2.0f * center_diff;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            if (k == 0) continue;
            float wt = (abs(k) == 1) ? 1.5f : 1.0f;
            float a = load_field_lin(src, src_stride, w, ym1, fx + static_cast<float>(k) - dx);
            float b = load_field_lin(src, src_stride, w, yp1, fx + static_cast<float>(k) + dx);
            cost += wt * fabsf(a - b);
        }
        // Gentle penalty for steep angles & deviation from tensor slope
        cost += 2.0f * fabsf(dx) + 1.25f * fabsf(dx - tensor_dx);
        return cost;
    };

    float best_dx   = 0.0f;
    float vert_cost = eval_dir_cost(0.0f);
    float best_cost = vert_cost;

    // Search only on the tensor-consistent half-space (1..eff_max_angle in dir_sign)
    // Plus ±1 around vertical for slight angles
    int d_lo_i = (dir_sign < 0) ? -eff_max_angle : -1;
    int d_hi_i = (dir_sign > 0) ?  eff_max_angle :  1;
    for (int d = d_lo_i; d <= d_hi_i; ++d) {
        if (d == 0) continue;
        float c = eval_dir_cost(static_cast<float>(d));
        if (c < best_cost) {
            best_cost = c;
            best_dx   = static_cast<float>(d);
        }
    }

    // Half-pixel angle refinement around best integer angle
    float c_left  = (best_dx - 0.5f >= -static_cast<float>(eff_max_angle))
                        ? eval_dir_cost(best_dx - 0.5f) : 1e9f;
    float c_right = (best_dx + 0.5f <=  static_cast<float>(eff_max_angle))
                        ? eval_dir_cost(best_dx + 0.5f) : 1e9f;
    if (c_left < best_cost && c_left <= c_right) {
        best_cost = c_left;
        best_dx  -= 0.5f;
    } else if (c_right < best_cost) {
        best_cost = c_right;
        best_dx  += 0.5f;
    }

    if (fabsf(best_dx) < 0.25f) {
        dst[y * dst_stride + x] = vert_cubic;
        return;
    }

    // Directional 4-tap Catmull-Rom along optimal edge angle (scale horizontal offset by clamped dy)
    float fx = static_cast<float>(x);
    float d_m3 = load_field_lin(src, src_stride, w, ym3, fx + static_cast<float>(ym3 - y) * best_dx);
    float d_m1 = load_field_lin(src, src_stride, w, ym1, fx + static_cast<float>(ym1 - y) * best_dx);
    float d_p1 = load_field_lin(src, src_stride, w, yp1, fx + static_cast<float>(yp1 - y) * best_dx);
    float d_p3 = load_field_lin(src, src_stride, w, yp3, fx + static_cast<float>(yp3 - y) * best_dx);

    float dir_cubic = (-d_m3 + 9.0f * (d_m1 + d_p1) - d_p3) * 0.0625f;
    float d_lo = fminf(d_m1, d_p1);
    float d_hi = fmaxf(d_m1, d_p1);
    dir_cubic = fminf(fmaxf(dir_cubic, d_lo), d_hi);

    // Blend weight gated by BOTH structure-tensor coherence AND directional gain
    float coh_w = fminf(1.0f, fmaxf(0.0f, (coherence - 0.35f) / 0.45f));
    float gain  = fmaxf(0.0f, vert_cost - best_cost);
    float conf  = gain / (gain + 12.0f + 0.25f * vert_cost);
    float pair_err = fabsf(d_m1 - d_p1);
    float consistency = 1.0f / (1.0f + 0.08f * pair_err);
    float alpha = fminf(1.0f, coh_w * conf * 1.5f * consistency);

    // Invariant #3: Strict vertical-envelope anti-combing clamp.
    // Guarantees EDI can never create a 1-pixel combing spike outside [v_m1, v_p1, vert_cubic].
    float out = fmaf(alpha, dir_cubic - vert_cubic, vert_cubic);
    float safe_lo = fminf(v_lo, vert_cubic);
    float safe_hi = fmaxf(v_hi, vert_cubic);
    out = fminf(fmaxf(out, safe_lo), safe_hi);
    dst[y * dst_stride + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 3. 4-Field BWDIF (Bob Weaver Deinterlacing Filter - authentic 4-field layout)
//    prev2/next2 = same parity as curr (y±1 lines), prev1/next1 = opp parity (y, y±2, y±4)
//    Optional edeint (e.g. GPU NNEDI3 / EDI) replaces the 4-tap vertical spatial
//    fallback on moving edges — matching cqtgmc.py's bwdif.Bwdif(edeint=spatial)!
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void bwdif_kernel(const float* __restrict__ prev2, int sp2,
                  const float* __restrict__ prev1, int sp1,
                  const float* __restrict__ curr,  int sc,
                  const float* __restrict__ next1, int sn1,
                  const float* __restrict__ next2, int sn2,
                  const float* __restrict__ edeint, int sedeint,
                  float* __restrict__ dst, int dst_stride,
                  int w, int h, int parity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if ((y & 1) == parity) {
        dst[y * dst_stride + x] = curr[y * sc + x];
        return;
    }

    // Authentic FFmpeg vf_bwdif.c filter coefficients:
    // LF & SP are normalized by 2^13 (8192); HF has an extra >>2 over (prev+next)=2*val,
    // which equals normalizing single-averaged (d, b+f, h_m4+h_p4) by 2^14 (16384).
    constexpr float coef_lf0 = 4309.0f / 8192.0f;
    constexpr float coef_lf1 = 213.0f  / 8192.0f;
    constexpr float coef_hf0 = 5570.0f / 16384.0f;
    constexpr float coef_hf1 = 3801.0f / 16384.0f;
    constexpr float coef_hf2 = 1016.0f / 16384.0f;
    constexpr float coef_sp0 = 5077.0f / 8192.0f;
    constexpr float coef_sp1 = 981.0f  / 8192.0f;

    const int opp_parity = parity ^ 1;
    auto ld_same = [&](const float* p, int s, int xx, int yy) {
        return p[clamp_field_y(yy, parity, h) * s + clamp_i(xx, 0, w - 1)];
    };
    auto ld_opp = [&](const float* p, int s, int xx, int yy) {
        return p[clamp_field_y(yy, opp_parity, h) * s + clamp_i(xx, 0, w - 1)];
    };

    float c    = ld_same(curr, sc, x, y - 1);
    float e    = ld_same(curr, sc, x, y + 1);
    float p1_y = ld_opp(prev1, sp1, x, y);
    float n1_y = ld_opp(next1, sn1, x, y);
    float d    = 0.5f * (p1_y + n1_y);

    float temporal_diff0 = fabsf(p1_y - n1_y);
    float temporal_diff1 = 0.5f * (fabsf(ld_same(prev2, sp2, x, y - 1) - c) +
                                   fabsf(ld_same(prev2, sp2, x, y + 1) - e));
    float temporal_diff2 = 0.5f * (fabsf(ld_same(next2, sn2, x, y - 1) - c) +
                                   fabsf(ld_same(next2, sn2, x, y + 1) - e));
    float diff = fmaxf(0.5f * temporal_diff0, fmaxf(temporal_diff1, temporal_diff2));

    if (diff < 1e-5f) {
        dst[y * dst_stride + x] = fminf(fmaxf(d, 0.0f), 255.0f);
        return;
    }

    float b = 0.5f * (ld_opp(prev1, sp1, x, y - 2) + ld_opp(next1, sn1, x, y - 2));
    float f = 0.5f * (ld_opp(prev1, sp1, x, y + 2) + ld_opp(next1, sn1, x, y + 2));

    // Check if current temporal center exhibits combing relative to neighbors (all rows)
    float dc_m   = fmaxf(fmaxf(d - e, d - c), fminf(b - c, f - e));
    float dc_n   = fminf(fminf(d - e, d - c), fmaxf(b - c, f - e));
    float diff_c = fmaxf(diff, fmaxf(dc_n, -dc_m));

    // Authentic BWDIF decision (FFmpeg vf_bwdif.c + vs-bwdif edeint extension):
    float inter;
    if (y >= 4 && y < h - 4) {
        float a    = ld_same(curr, sc, x, y - 3);
        float g    = ld_same(curr, sc, x, y + 3);
        float h_m4 = 0.5f * (ld_opp(prev1, sp1, x, y - 4) + ld_opp(next1, sn1, x, y - 4));
        float h_p4 = 0.5f * (ld_opp(prev1, sp1, x, y + 4) + ld_opp(next1, sn1, x, y + 4));

        float all = coef_hf0 * d - coef_hf1 * (b + f) + coef_hf2 * (h_m4 + h_p4) +
                    coef_lf0 * (c + e) - coef_lf1 * (a + g);
        float sp  = (edeint != nullptr)
                        ? edeint[y * sedeint + x]
                        : (coef_sp0 * (c + e) - coef_sp1 * (a + g));

        if (fabsf(c - e) > temporal_diff0) {
            inter = all;
        } else {
            inter = sp;
        }
    } else {
        inter = (edeint != nullptr) ? edeint[y * sedeint + x] : (0.5f * (c + e));
    }

    // Clamp to temporal window [d - diff_c, d + diff_c]
    inter = fminf(fmaxf(inter, d - diff_c), d + diff_c);
    dst[y * dst_stride + x] = fminf(fmaxf(inter, 0.0f), 255.0f);
}

// ============================================================================
// 4. Spatial + Temporal Yadif (authentic 4-field layout + optional RepYadif)
// ============================================================================
__global__ QTGMC_LAUNCH_BOUNDS_2D
void yadif_kernel(const float* __restrict__ prev2, int sp2,
                  const float* __restrict__ prev1, int sp1,
                  const float* __restrict__ curr,  int sc,
                  const float* __restrict__ next1, int sn1,
                  const float* __restrict__ next2, int sn2,
                  const float* __restrict__ bob_ref, int bob_stride,
                  float* __restrict__ dst, int dst_stride,
                  int w, int h, int parity, bool rep_yadif) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    if ((y & 1) == parity) {
        dst[y * dst_stride + x] = curr[y * sc + x];
        return;
    }

    const int opp_parity = parity ^ 1;
    auto ld_same = [&](const float* p, int s, int xx, int yy) {
        return p[clamp_field_y(yy, parity, h) * s + clamp_i(xx, 0, w - 1)];
    };
    auto ld_opp = [&](const float* p, int s, int xx, int yy) {
        return p[clamp_field_y(yy, opp_parity, h) * s + clamp_i(xx, 0, w - 1)];
    };

    float c    = ld_same(curr, sc, x, y - 1);
    float e    = ld_same(curr, sc, x, y + 1);
    float p1_y = ld_opp(prev1, sp1, x, y);
    float n1_y = ld_opp(next1, sn1, x, y);
    float d    = 0.5f * (p1_y + n1_y);

    float tdiff0 = fabsf(p1_y - n1_y);
    float tdiff1 = 0.5f * (fabsf(ld_same(prev2, sp2, x, y - 1) - c) +
                           fabsf(ld_same(prev2, sp2, x, y + 1) - e));
    float tdiff2 = 0.5f * (fabsf(ld_same(next2, sn2, x, y - 1) - c) +
                           fabsf(ld_same(next2, sn2, x, y + 1) - e));
    float diff = fmaxf(0.5f * tdiff0, fmaxf(tdiff1, tdiff2));

    float best_score = fabsf(ld_same(curr, sc, x - 1, y - 1) - ld_same(curr, sc, x - 1, y + 1)) +
                       fabsf(c - e) +
                       fabsf(ld_same(curr, sc, x + 1, y - 1) - ld_same(curr, sc, x + 1, y + 1)) - 1.0f;
    float spatial_pred = 0.5f * (c + e);

    auto check_dir = [&](int off) -> bool {
        float sc_d = fabsf(ld_same(curr, sc, x - 1 + off, y - 1) - ld_same(curr, sc, x - 1 - off, y + 1)) +
                     fabsf(ld_same(curr, sc, x + off,     y - 1) - ld_same(curr, sc, x - off,     y + 1)) +
                     fabsf(ld_same(curr, sc, x + 1 + off, y - 1) - ld_same(curr, sc, x + 1 - off, y + 1));
        if (sc_d < best_score) {
            best_score = sc_d;
            spatial_pred = 0.5f * (ld_same(curr, sc, x + off, y - 1) +
                                   ld_same(curr, sc, x - off, y + 1));
            return true;
        }
        return false;
    };
    if (check_dir(-1)) check_dir(-2);
    if (check_dir(1))  check_dir(2);

    // D-1: QTGMC uses Yadifmod2(mode=3) (QTGMC.avsi:1066/1069): double rate with the
    // spatial interlacing check DISABLED (yadif modes 2/3). The b/f/mx/mn spatial
    // check block of modes 0/1 is therefore intentionally absent here: the
    // temporal window is [d - diff, d + diff] with diff = max(tdiff0/2, tdiff1, tdiff2).
    float out = spatial_pred;
    if (out > d + diff) out = d + diff;
    if (out < d - diff) out = d - diff;

    if (rep_yadif && bob_ref) {
        // D-1: RepYadif = Repair(yadif, bob, 2, 0) (QTGMC.avsi:1069). Repair mode 2
        // clamps to the 2nd smallest / 2nd largest of the full 3x3 reference window
        // (centre included, 9 values; i.e. sorted[1] and sorted[7]).
        float mn1 = 1.0e30f, mn2 = 1.0e30f, mx1 = -1.0e30f, mx2 = -1.0e30f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                float bv = load_clamped(bob_ref, bob_stride, w, h, x + dx, y + dy);
                si_push_rank2(bv, mn1, mn2, mx1, mx2);
            }
        }
        out = fminf(fmaxf(out, mn2), mx2);
    }

    dst[y * dst_stride + x] = fminf(fmaxf(out, 0.0f), 255.0f);
}

// ============================================================================
// 5. True NNEDI3 Neural Network HIP Kernels (znedi3-equivalent)
//    - Pass 1: LDS-tiled PrescreenerNew / PrescreenerOld + exact NNEDI3 cubic
//              [-3, 19, 19, -3]/32 + workgroup-aggregated stream compaction
//    - Pass 2: Zero-divergence Wave32-cooperative transposed MLP predictor
//              with znedi3 subtract_mean FP32 weights and zero-LDS Wave32 DPP
//              butterfly reductions (no CPU sync!)
// ============================================================================
__device__ __forceinline__ float nnedi3_elliott(float x) {
    return x / (1.0f + fabsf(x));
}

__global__ __launch_bounds__(128, 4)
void nnedi3_prescreen_cubic_kernel(const float* __restrict__ src, int src_stride,
                                   float* __restrict__ dst, int dst_stride,
                                   int w, int h, int parity,
                                   const float* __restrict__ pscrn_w, int pscrn_mode,
                                   uint32_t* __restrict__ d_coords,
                                   uint32_t* __restrict__ d_count,
                                   uint32_t coords_capacity) {
    // Block = 32 x 4 threads:
    //   - 32 quads horizontally (128 pixels/row per block)
    //   - 4 rows vertically (2 known parity rows + 2 missing parity rows)
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = ty * 32 + tx;

    const int bx0   = blockIdx.x * 128;
    const int x0    = bx0 + tx * 4;
    const int y_base = blockIdx.y * 4;
    const int y     = y_base + ty;

    // Deduplicated LDS tile: 5 unique known field rows cover BOTH missing rows in this 4-row strip
    // (missing row 0 uses rows 0..3; missing row 1 uses rows 1..4) -> 37.5% less global traffic & LDS!
    __shared__ float    s_rows[5][140];
    __shared__ uint32_t s_block_count;
    __shared__ uint32_t s_global_base;

    if (tid == 0) s_block_count = 0;

    const bool valid_y    = (y < h);
    const bool is_missing = valid_y && ((y & 1) != parity);
    const int  m_idx      = ty >> 1; // 0 for first missing row in strip, 1 for second
    const bool use_pscrn  = (pscrn_mode > 0 && pscrn_w != nullptr);

    if (use_pscrn && y_base < h) {
        const int first_known_y = y_base - 2 - parity;
        for (int r = ty; r < 5; r += 4) {
            int sy = clamp_field_y(first_known_y + 2 * r, parity, h);
            const float* row = src + sy * src_stride;
            for (int c = tx; c < 140; c += 32) {
                int sx = clamp_i(bx0 - 6 + c, 0, w - 1);
                s_rows[r][c] = row[sx];
            }
        }
    }
    __syncthreads();

    uint32_t local_coords[4];
    uint32_t cnt = 0;

    if (valid_y && !is_missing) {
        // Known parity scanline: direct coalesced copy
        const float* srow = src + y * src_stride;
        float*       drow = dst + y * dst_stride;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int x = x0 + p;
            if (x < w) drow[x] = srow[x];
        }
    } else if (is_missing && x0 < w) {
        bool use_cubic[4] = {false, false, false, false};

        if (pscrn_mode >= 2 && pscrn_w != nullptr) {
            // znedi3 PrescreenerNew (4x16 window -> 4 pixels at once)
            const float* l0 = pscrn_w;           // 4 x 64
            const float* b0 = l0 + 4 * 64;       // 4
            const float* l1 = b0 + 4;            // 4 x 4
            const float* b1 = l1 + 4 * 4;        // 4

            float st[4];
            const int col_base = tx * 4;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float* wn = l0 + n * 64;
                float acc = b0[n];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float* sr = &s_rows[m_idx + r][col_base];
                    const float* wr = wn + r * 16;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        acc = fmaf(sr[i], wr[i], acc);
                    }
                }
                st[n] = nnedi3_elliott(acc);
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float* wp = l1 + p * 4;
                float out_p = fmaf(st[0], wp[0],
                              fmaf(st[1], wp[1],
                              fmaf(st[2], wp[2],
                              fmaf(st[3], wp[3], b1[p]))));
                use_cubic[p] = (out_p > 0.0f);
            }
        } else if (pscrn_mode == 1 && pscrn_w != nullptr) {
            // znedi3 PrescreenerOld (4x12 window per pixel, 3 layers)
            const float* l0 = pscrn_w;           // 4 x 48
            const float* b0 = l0 + 4 * 48;       // 4
            const float* l1 = b0 + 4;            // 4 x 4
            const float* b1 = l1 + 4 * 4;        // 4
            const float* l2 = b1 + 4;            // 4 x 8
            const float* b2 = l2 + 4 * 8;        // 4

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (x0 + p >= w) continue;
                float st[12];
                const int col_base = tx * 4 + p + 1; // x - 5 = (bx0 + 4*tx + p - 5) - (bx0 - 6) = 4*tx + p + 1
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float* wn = l0 + n * 48;
                    float acc = b0[n];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float* sr = &s_rows[m_idx + r][col_base];
                        const float* wr = wn + r * 12;
                        #pragma unroll
                        for (int i = 0; i < 12; ++i) {
                            acc = fmaf(sr[i], wr[i], acc);
                        }
                    }
                    // Note: exact znedi3 rule — elliott applied only to st[1..3], NOT st[0]!
                    st[n] = (n == 0) ? acc : nnedi3_elliott(acc);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float* wn = l1 + n * 4;
                    float acc = fmaf(st[0], wn[0], fmaf(st[1], wn[1], fmaf(st[2], wn[2], fmaf(st[3], wn[3], b1[n]))));
                    st[4 + n] = nnedi3_elliott(acc);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float* wn = l2 + n * 8;
                    float acc = b2[n];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc = fmaf(st[k], wn[k], acc);
                    st[8 + n] = acc;
                }
                use_cubic[p] = (fmaxf(st[10], st[11]) <= fmaxf(st[8], st[9]));
            }
        }

        float* drow = dst + y * dst_stride;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int x = x0 + p;
            if (x >= w) continue;
            if (use_cubic[p]) {
                int c = tx * 4 + 6 + p;
                float s0 = s_rows[m_idx + 0][c];
                float s1 = s_rows[m_idx + 1][c];
                float s2 = s_rows[m_idx + 2][c];
                float s3 = s_rows[m_idx + 3][c];
                // Exact NNEDI3 / znedi3 4-tap cubic [-3, 19, 19, -3] / 32
                float cub = (-3.0f * (s0 + s3) + 19.0f * (s1 + s2)) * 0.03125f;
                drow[x] = fminf(fmaxf(cub, 0.0f), 255.0f);
            } else {
                local_coords[cnt++] = (static_cast<uint32_t>(y) << 16) | static_cast<uint32_t>(x);
            }
        }
    }

    // Workgroup-aggregated stream compaction: only 1 global atomicAdd per 512 pixels!
    uint32_t local_off = (cnt > 0) ? atomicAdd(&s_block_count, cnt) : 0;
    __syncthreads();
    if (tid == 0 && s_block_count > 0) {
        s_global_base = atomicAdd(d_count, s_block_count);
    }
    __syncthreads();

    for (uint32_t c = 0; c < cnt; ++c) {
        uint32_t dst_idx = s_global_base + local_off + c;
        if (dst_idx < coords_capacity) {
            d_coords[dst_idx] = local_coords[c];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void nnedi3_predict_worklist_kernel(const float* __restrict__ src, int src_stride,
                                    float* __restrict__ dst, int dst_stride,
                                    int w, int h, int parity,
                                    const uint32_t* __restrict__ d_coords,
                                    const uint32_t* __restrict__ d_count,
                                    uint32_t coords_capacity,
                                    const float* __restrict__ w_f_0,
                                    const float* __restrict__ w_f_1,
                                    const float* __restrict__ b_0,
                                    const float* __restrict__ b_1,
                                    int xdia, int ydia, int num_neurons, int qual) {
    const uint32_t raw_total = *d_count;
    const uint32_t total = (raw_total < coords_capacity) ? raw_total : coords_capacity;
    if (blockIdx.x * 4u >= total) return;

    // 4 logical 32-lane waves per workgroup; each wave collaborates on 1 edge pixel
    const int lane    = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;

    const uint32_t wave_global_id = blockIdx.x * 4u + static_cast<uint32_t>(wave_id);
    const uint32_t total_waves    = gridDim.x * 4u;
    const uint32_t max_iters      = (total + total_waves - 1u) / total_waves;

    __shared__ float s_patch[4][288];
    float* patch = s_patch[wave_id];

    const int   asize  = xdia * ydia;
    const int   half_x = xdia / 2 - 1;
    const int   half_y = ydia / 2;
    const float inv_n  = 1.0f / static_cast<float>(asize);
    const int   cols   = 2 * num_neurons;

    for (uint32_t iter = 0; iter < max_iters; ++iter) {
        const uint32_t idx    = wave_global_id + iter * total_waves;
        const bool     active = (idx < total);

        int   x = 0, y = 0;
        float ref = 0.0f, sum_d = 0.0f, sum_d2 = 0.0f;

        if (active) {
            uint32_t packed = d_coords[idx];
            x = static_cast<int>(packed & 0xFFFFu);
            y = static_cast<int>(packed >> 16);

            int sy_row[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                if (j < ydia) {
                    sy_row[j] = clamp_field_y(y + (2 * (j - half_y) + 1), parity, h);
                }
            }
            ref = src[sy_row[half_y - 1] * src_stride + x];

            // Cooperative coalesced patch gather into LDS (store centered d = v - ref
            // to eliminate FP32 DC cancellation on bright flat patches!)
            int j = 0;
            int i = lane;
            while (i >= xdia) { i -= xdia; ++j; }
            for (int k = lane; k < asize; k += 32) {
                int sx = clamp_i(x + i - half_x, 0, w - 1);
                float v = src[sy_row[j] * src_stride + sx];
                float d = v - ref;
                patch[k] = d;
                sum_d  += d;
                sum_d2  = fmaf(d, d, sum_d2);
                i += 32;
                while (i >= xdia) { i -= xdia; ++j; }
            }
        }
        __syncthreads();

        if (active) {
            sum_d  = arch::wave32_sum_f32(sum_d);
            sum_d2 = arch::wave32_sum_f32(sum_d2);

            float mean_d = sum_d * inv_n;
            float mean   = ref + mean_d;
            float var    = sum_d2 * inv_n - mean_d * mean_d;

            if (var < 1.1920929e-7f) {
                if (lane == 0) {
                    dst[y * dst_stride + x] = fminf(fmaxf(mean, 0.0f), 255.0f);
                }
            } else {
                float stdev   = sqrtf(var);
                float inv_std = 1.0f / stdev;
                float total_pred = 0.0f;

                for (int q = 0; q < qual; ++q) {
                    const float* bias = (q == 0) ? b_0 : b_1;
                    float wsum = 0.0f;
                    float vsum = 0.0f;

                    if (num_neurons == 16) {
                        // All 32 lanes active: lanes 0..15 = softmax, lanes 16..31 = elliott
                        const float* w_f = (q == 0) ? w_f_0 : w_f_1;
                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        for (int k = 0; k < asize; k += 2) {
                            acc0 = fmaf(patch[k],     w_f[k * 32 + lane],       acc0);
                            acc1 = fmaf(patch[k + 1], w_f[(k + 1) * 32 + lane], acc1);
                        }
                        float val = fmaf(acc0 + acc1, inv_std, bias[lane]);
                        float act = (lane < 16)
                                        ? expf(fminf(fmaxf(val, -80.0f), 80.0f))
                                        : nnedi3_elliott(val);
                        float partner = arch::wave32_shfl_xor(act, 16);
                        float w_lane = (lane < 16) ? act : 0.0f;
                        float v_lane = (lane < 16) ? (act * partner) : 0.0f;
                        wsum = arch::wave32_sum_f32(w_lane);
                        vsum = arch::wave32_sum_f32(v_lane);
                    } else {
                        // num_neurons in {32, 64, 128, 256}: tile in coalesced 32-neuron chunks
                        // Unrolled 2x in k with dual independent accumulators for RDNA 3/4 v_dual_fmac_f32!
                        const float* w_f = (q == 0) ? w_f_0 : w_f_1;
                        for (int tile = 0; tile < num_neurons; tile += 32) {
                            const int nn = tile + lane;
                            float s_acc0 = 0.0f, s_acc1 = 0.0f;
                            float e_acc0 = 0.0f, e_acc1 = 0.0f;
                            for (int k = 0; k < asize; k += 2) {
                                float x0 = patch[k];
                                float x1 = patch[k + 1];
                                const float* r0 = w_f + k * cols;
                                const float* r1 = r0 + cols;
                                s_acc0 = fmaf(x0, r0[nn],               s_acc0);
                                e_acc0 = fmaf(x0, r0[num_neurons + nn], e_acc0);
                                s_acc1 = fmaf(x1, r1[nn],               s_acc1);
                                e_acc1 = fmaf(x1, r1[num_neurons + nn], e_acc1);
                            }
                            float s_val = fmaf(s_acc0 + s_acc1, inv_std, bias[nn]);
                            float e_val = fmaf(e_acc0 + e_acc1, inv_std, bias[num_neurons + nn]);
                            float w_exp = expf(fminf(fmaxf(s_val, -80.0f), 80.0f));
                            float elli  = nnedi3_elliott(e_val);
                            wsum += w_exp;
                            vsum  = fmaf(w_exp, elli, vsum);
                        }
                        wsum = arch::wave32_sum_f32(wsum);
                        vsum = arch::wave32_sum_f32(vsum);
                    }

                    total_pred += (wsum > 1e-10f)
                                      ? ((5.0f * vsum / wsum) * stdev + mean)
                                      : mean;
                }

                if (lane == 0) {
                    float out = total_pred / static_cast<float>(qual);
                    dst[y * dst_stride + x] = fminf(fmaxf(out, 0.0f), 255.0f);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Launchers
// ============================================================================
void launch_bob_catmull_rom(const GpuPlane& src_interlaced, GpuPlane& dst,
                            int parity, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(bob_catmull_rom_kernel, grid, block, 0, stream,
                       src_interlaced.ptr, src_interlaced.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, parity);
}

void launch_edi_directional(const GpuPlane& src_interlaced, GpuPlane& dst,
                            int parity, int max_angle, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(edi_directional_kernel, grid, block, 0, stream,
                       src_interlaced.ptr, src_interlaced.stride,
                       dst.ptr, dst.stride, dst.width, dst.height, parity, max_angle);
}

void launch_bwdif(const GpuPlane& prev2, const GpuPlane& prev1,
                  const GpuPlane& curr,
                  const GpuPlane& next1, const GpuPlane& next2,
                  GpuPlane& dst, int parity, hipStream_t stream,
                  const GpuPlane* edeint) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(bwdif_kernel, grid, block, 0, stream,
                       prev2.ptr, prev2.stride,
                       prev1.ptr, prev1.stride,
                       curr.ptr,  curr.stride,
                       next1.ptr, next1.stride,
                       next2.ptr, next2.stride,
                       edeint ? edeint->ptr : nullptr,
                       edeint ? edeint->stride : 0,
                       dst.ptr, dst.stride, dst.width, dst.height, parity);
}

void launch_yadif(const GpuPlane& prev2, const GpuPlane& prev1,
                  const GpuPlane& curr,
                  const GpuPlane& next1, const GpuPlane& next2,
                  const GpuPlane* bob_ref,
                  GpuPlane& dst, int parity, bool rep_yadif, hipStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((dst.width + block.x - 1) / block.x, (dst.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(yadif_kernel, grid, block, 0, stream,
                       prev2.ptr, prev2.stride,
                       prev1.ptr, prev1.stride,
                       curr.ptr,  curr.stride,
                       next1.ptr, next1.stride,
                       next2.ptr, next2.stride,
                       bob_ref ? bob_ref->ptr : nullptr,
                       bob_ref ? bob_ref->stride : 0,
                       dst.ptr, dst.stride, dst.width, dst.height, parity, rep_yadif);
}

void launch_nnedi3(const GpuPlane& src_interlaced, GpuPlane& dst,
                   int parity, const Nnedi3GpuWeights& weights,
                   Nnedi3Workspace& ws, hipStream_t stream) {
    if (!weights.loaded) {
        throw std::runtime_error("launch_nnedi3 called with unloaded NNEDI3 weights");
    }
    if (dst.width <= 0 || dst.height <= 0) return;

    const uint64_t max_missing64 = static_cast<uint64_t>(dst.width) *
                                   static_cast<uint64_t>((dst.height + 1) / 2);
    if (max_missing64 > ws.capacity) {
        ws.alloc(dst.width, dst.height);
    }
    const uint32_t max_missing = static_cast<uint32_t>(max_missing64);

    // Pass 1: Zero worklist counter, copy known scanlines, run prescreener + cubic + compact edges
    HIP_CHECK(hipMemsetAsync(ws.d_count, 0, sizeof(uint32_t), stream));
    {
        dim3 block(32, 4);
        dim3 grid(((dst.width + 3) / 4 + block.x - 1) / block.x,
                  (dst.height + block.y - 1) / block.y);
        hipLaunchKernelGGL(nnedi3_prescreen_cubic_kernel, grid, block, 0, stream,
                           src_interlaced.ptr, src_interlaced.stride,
                           dst.ptr, dst.stride, dst.width, dst.height, parity,
                           weights.d_prescreen, weights.pscrn,
                           ws.d_coords, ws.d_count, ws.capacity);
    }

    // Pass 2: Zero-divergence Wave32 cooperative neural predictor over compacted worklist
    {
        uint32_t blocks = (max_missing + 3u) / 4u;
        if (blocks > 2048u) blocks = 2048u;
        if (blocks == 0u)   blocks = 1u;

        hipLaunchKernelGGL(nnedi3_predict_worklist_kernel, dim3(blocks), dim3(128), 0, stream,
                           src_interlaced.ptr, src_interlaced.stride,
                           dst.ptr, dst.stride, dst.width, dst.height, parity,
                           ws.d_coords, ws.d_count, ws.capacity,
                           weights.d_w_T[0],
                           weights.qual > 1 ? weights.d_w_T[1] : weights.d_w_T[0],
                           weights.d_bias[0],
                           weights.qual > 1 ? weights.d_bias[1] : weights.d_bias[0],
                           weights.xdia, weights.ydia, weights.num_neurons, weights.qual);
        QTGMC_CHECK_KERNEL();
    }
}

} // namespace kernels
} // namespace qtgmc
