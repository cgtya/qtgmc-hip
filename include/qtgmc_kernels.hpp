#pragma once

#include "qtgmc_gpu_types.hpp"
#include "qtgmc_nnedi3.hpp"

#include <algorithm>

namespace qtgmc {
namespace kernels {

// ---- I/O Conversion (8/10/16-bit <-> float32 [0, 255]) with optional Border vertical padding ----
void launch_unpack_to_float(const GpuRawFrame& src, GpuFrame& dst,
                            const VideoFormat& fmt, hipStream_t stream,
                            int pad_y_luma = 0);

void launch_pack_from_float(const GpuFrame& src, GpuRawFrame& dst,
                            const VideoFormat& fmt, hipStream_t stream,
                            int pad_y_luma = 0);

// ---- Spatial Field Interpolation ----
// Exact field-aligned Catmull-Rom Bob (sh_Bob(0, 0.5))
void launch_bob_catmull_rom(const GpuPlane& src_interlaced, GpuPlane& dst,
                            int parity, hipStream_t stream);

// Built-in GPU Multi-Angle Edge-Directed Cubic Interpolator (EDI)
void launch_edi_directional(const GpuPlane& src_interlaced, GpuPlane& dst,
                            int parity, int max_angle, hipStream_t stream);

// 4-field BWDIF (Bob Weaver Deinterlacing Filter), with optional external spatial edeint
// (e.g. GPU NNEDI3 or EDI for cqtgmc.py-style BWDIF+NNEDI3 hybrid deinterlacing!)
void launch_bwdif(const GpuPlane& prev2, const GpuPlane& prev1,
                  const GpuPlane& curr,
                  const GpuPlane& next1, const GpuPlane& next2,
                  GpuPlane& dst, int parity, hipStream_t stream,
                  const GpuPlane* edeint = nullptr);

// Spatial + Temporal Yadif (with optional RepYadif clamping against Bob)
void launch_yadif(const GpuPlane& prev2, const GpuPlane& prev1,
                  const GpuPlane& curr,
                  const GpuPlane& next1, const GpuPlane& next2,
                  const GpuPlane* bob_ref,
                  GpuPlane& dst, int parity, bool rep_yadif, hipStream_t stream);

// True NNEDI3 neural network interpolation (znedi3-equivalent: Prescreener + compacted Wave32 MLP)
void launch_nnedi3(const GpuPlane& src_interlaced, GpuPlane& dst,
                   int parity, const Nnedi3GpuWeights& weights,
                   Nnedi3Workspace& ws, hipStream_t stream);

// ---- Pre-filter, Morphology & Pyramid ----
// Frame-level TR0 scene-change statistics (TemporalSoften(.., 28, 2) / AverageFrames(scenechange=28/255)):
// zeroes d_sad[0..3] and accumulates sum|center - neighbor| over the whole (luma) plane, fully on the GPU
// (deterministic fixed-point, 1/TR0_SAD_FIXED_SCALE units). Slot order: [-1, +1, -2, +2].
// frames[] uses the same window layout as launch_binomial_temporal_smooth (TR0=1: 3 planes, TR0=2: 5).
constexpr int TR0_SAD_SLOTS       = 4;
constexpr int TR0_SAD_FIXED_SCALE = 64;
void launch_tr0_frame_sad(const GpuPlane* const* frames, int tr0,
                          unsigned long long* d_sad, hipStream_t stream);

// Binomial temporal smooth for TR0=1 ([1,2,1]/4) or TR0=2 ([1,4,6,4,1]/16) with frame-level scene
// change detection: a neighbor whose mean absolute luma difference to the center exceeds scene_thresh
// (8-bit scale, read from d_sad on the device: zero host sync) is replaced by the nearest in-scene frame
// towards the center (VapourSynth AverageFrames scenechange semantics), so total weight stays 1.
// luma_pixels = width * height of the luma plane d_sad was computed on (also used for chroma planes).
void launch_binomial_temporal_smooth(const GpuPlane* const* frames, int tr0,
                                     GpuPlane& dst, const unsigned long long* d_sad,
                                     long long luma_pixels, float scene_thresh,
                                     hipStream_t stream);

// QTGMC_KeepOnlyBobShimmerFixes (Rep=1..7 or ed*10+od, vertical morphology + deflate/inflate + restore)
void launch_keep_only_bob_shimmer_fixes(const GpuPlane& input, const GpuPlane& ref,
                                        GpuPlane& dst, GpuPlane& tmp1, GpuPlane& tmp2,
                                        int rep, hipStream_t stream,
                                        float deadzone = 1.0f);

// SrchClipPP (0, 1, 2, 3) + fused DitherLumaRebuild (havsfunc helpers.py), active when luma_str != 1:
//   apply_luma_rebuild (luma plane): Str/Amp dark-scene boost curve; with tv_range the input is
//     treated as TV levels (16..235) and expanded to PC levels ((x-16)/219, *256).
//   apply_chroma_expand (chroma planes, ChromaMotion && tv_range): TV->PC chroma expansion
//     (x - neutral) * 128/112 + neutral, neutral = VideoFormat::neutral_level().
void launch_srch_clip_pp(const GpuPlane& repair0, const GpuPlane& bobbed,
                         GpuPlane& dst, GpuPlane& tmp, int pp_mode,
                         float luma_str, float luma_amp, bool apply_luma_rebuild,
                         hipStream_t stream, bool tv_range = false,
                         bool apply_chroma_expand = false, float neutral = 128.0f);

// Build multi-scale 2x2 Gaussian downsample uint8 pyramid (levels 0..num_levels-1).
// tmp_a / tmp_b are caller-owned float scratch planes (>= base dims) used transiently for
// float32 intermediate downsampling without storing float pyramid levels per ring slot.
void launch_build_pyramid(const GpuPlane& base, GpuPyramid& pyr,
                          GpuPlane& tmp_a, GpuPlane& tmp_b, hipStream_t stream);

// ---- Hierarchical GPU Motion Estimation (Wavefront-32 optimized) ----
struct MeWorkspace {
    MotionField coarse_tmp[GpuPyramid::MAX_LEVELS];

    void alloc(int w, int h, int bs, int ov) {
        free();
        int cw = w, ch = h;
        for (int l = 0; l < GpuPyramid::MAX_LEVELS; ++l) {
            int lbs = std::max(4, bs >> l);
            int lov = std::max(0, ov >> l);
            if (lov >= lbs) lov = lbs / 2;
            coarse_tmp[l].alloc(cw, ch, lbs, lov);
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
            if (cw < 32 || ch < 32) break;
        }
    }

    void free() {
        for (int l = 0; l < GpuPyramid::MAX_LEVELS; ++l) coarse_tmp[l].free();
    }
};

void launch_motion_estimate(const GpuPlane& curr_y, const GpuPyramid& curr_pyr,
                            const GpuPlane& ref_y,  const GpuPyramid& ref_pyr,
                            const GpuPlane* curr_u, const GpuPlane* ref_u,
                            const GpuPlane* curr_v, const GpuPlane* ref_v,
                            MotionField& out_mv, MeWorkspace& ws,
                            const QTGMCParams& params, hipStream_t stream);

// RefineMotion (MRecalculate): refines coarse MVs onto half-block grid where SAD > th_sad1/2
void launch_motion_recalculate(const GpuPlane& curr_y, const GpuPyramid& curr_pyr,
                               const GpuPlane& ref_y,  const GpuPyramid& ref_pyr,
                               const GpuPlane* curr_u, const GpuPlane* ref_u,
                               const GpuPlane* curr_v, const GpuPlane* ref_v,
                               const MotionField& coarse_mv, MotionField& fine_mv,
                               const QTGMCParams& params, hipStream_t stream);

// ---- Motion Compensation & Temporal Degrain (Overlap-Add Hann Window) ----
// MDegrain for radius 1, 2, or 3 with exact MVTools Wiener weight + Hann overlap-add
// When is_binomial_tr1 is true: computes QTGMC TR1 binomial1 directly ([1,2,1]/4 or [1,4,6,4,1]/16)
void launch_mdegrain(const GpuPlane& curr,
                     const GpuPlane* const* b_refs, const MotionField* const* b_mvs,
                     const GpuPlane* const* f_refs, const MotionField* const* f_mvs,
                     int radius, float th_sad, int th_scd2,
                     bool is_binomial_tr1, float chroma_scale_x, float chroma_scale_y,
                     GpuPlane& dst, hipStream_t stream);

// Compute temporal min/max (tMin, tMax) over motion-compensated neighbors for SLMode 2 / 4
void launch_temporal_minmax(const GpuPlane& curr,
                            const GpuPlane* const* refs, const MotionField* const* mvs,
                            int num_refs, int th_scd2,
                            float chroma_scale_x, float chroma_scale_y,
                            GpuPlane& out_min, GpuPlane& out_max, hipStream_t stream);

// ---- Post-Processing: Resharpen, BackBlend, SharpLimit, SourceMatch, Lossless ----
void launch_resharpen(const GpuPlane& src, GpuPlane& dst,
                      int smode, float sharp_adj, bool precise, hipStream_t stream);

void launch_backblend(const GpuPlane& sharpened, const GpuPlane& unsharpened,
                      GpuPlane& dst, GpuPlane& tmp, hipStream_t stream);

void launch_sharp_limit_temporal(const GpuPlane& src, const GpuPlane& tmin,
                                 const GpuPlane& tmax, GpuPlane& dst,
                                 float sovs, hipStream_t stream);

void launch_sharp_limit_spatial(const GpuPlane& src, const GpuPlane& edi_ref,
                                GpuPlane& dst, int slrad, hipStream_t stream);

// SourceMatch Stage 1: update source fields P0' = P0 + k * (P0 - P1).
// error_adjust <= 0 (MatchTR1 == 0, QTGMC match1Update = Source) copies src_orig verbatim.
void launch_source_match_update(const GpuPlane& src_orig, const GpuPlane& deint,
                                GpuPlane& dst_updated, int parity,
                                float error_adjust, hipStream_t stream);

// SourceMatch Stage 2 enhancement: sharpen + diff
void launch_source_match_enhance(const GpuPlane& match1, GpuPlane& dst,
                                 float match_enhance, hipStream_t stream);

// SourceMatch +128-centered difference planes (QTGMC 8-bit mt_makediff / mt_adddiff, D1=(a)).
// The constant is always 128.0f (never a bit-depth dependent neutral value): the pipeline keeps
// every plane as [0,255] float and the downstream EDI / MDegrain kernels clamp to [0,255].
// dst = clamp(a - b + 128, 0, 255)                      (match2Diff = MakeDiff(Source, match2Clip))
void launch_make_diff_centered(const GpuPlane& a, const GpuPlane& b,
                               GpuPlane& dst, hipStream_t stream);
// dst = clamp(a + d - 128, 0, 255)                      (AddDiff(match1Shp, match3))
void launch_add_diff_centered(const GpuPlane& a, const GpuPlane& d,
                              GpuPlane& dst, hipStream_t stream);
// Full-frame SourceMatch extrapolation: dst = clamp(x * (adj + 1) - y * adj, 0, 255)
// (match3Update; the +128 offset of centered inputs is preserved since (adj + 1) - adj = 1)
void launch_sm_extrapolate(const GpuPlane& x, const GpuPlane& y, float adj,
                           GpuPlane& dst, hipStream_t stream);

// QTGMC SVThin: thin 1px widened horizontal edges (luma plane only)
void launch_svthin(const GpuPlane& lossed1, const GpuPlane& resharp,
                   GpuPlane& dst, GpuPlane& tmp, float sv_thin, hipStream_t stream);

// Signed difference: dst = a - b (unclamped, centered at 0.0 for noise extraction)
void launch_sub_diff(const GpuPlane& a, const GpuPlane& b,
                     GpuPlane& dst, hipStream_t stream);

// QTGMC_MakeLossless: inject original source lines + vertical median cleanup
void launch_make_lossless(const GpuPlane& deint, const GpuPlane& src_orig,
                          GpuPlane& dst, GpuPlane& tmp, int parity, hipStream_t stream);

// Utility: copy plane on GPU
void launch_copy_plane(const GpuPlane& src, GpuPlane& dst, hipStream_t stream);

// ---- GPU Noise Processing (Fused LDS 16x16xT 3D-FFT / DFTTest / 3D NLMeans) ----
// Motion-compensate a single reference frame onto current frame (for DenoiseMC & StabilizeNoise)
void launch_mcompensate(const GpuPlane& curr_fallback, const GpuPlane& ref,
                        const MotionField& mv, int th_scd2,
                        float chroma_scale_x, float chroma_scale_y,
                        GpuPlane& dst, hipStream_t stream,
                        bool clamp_output = true);

// Fused LDS 16x16xT 3D-FFT / DFTTest denoiser (T = 1, 3, or 5 frames in temporal stack;
// frames[0] is ALWAYS the center frame, followed by [+1, -1] or [+1, +2, -2, -1])
void launch_denoise_fft3d(const GpuPlane* const* frames, int num_frames,
                          float sigma, bool dfttest_mode,
                          GpuPlane& dst, hipStream_t stream);

// GPU 3D Non-Local Means denoiser (KNLMeansCL equivalent)
void launch_denoise_nlmeans(const GpuPlane* const* frames, int num_frames,
                            float sigma, GpuPlane& dst, hipStream_t stream);

// QTGMC StabilizeNoise: combines deintNoise with MC neighbor noise
void launch_stabilize_noise(const GpuPlane& noise_curr, const GpuPlane& noise_mc,
                            GpuPlane& dst, hipStream_t stream);

// Restore scaled noise: dst = clamp(base + scale * noise, 0, 255)
void launch_restore_noise(const GpuPlane& base, const GpuPlane& noise,
                          float scale, GpuPlane& dst, hipStream_t stream);

// Diagnostic ShowNoise visualization: dst = clamp(neutral + show_scale * noise, 0, 255)
void launch_show_noise(const GpuPlane& noise, float show_scale, float neutral,
                       GpuPlane& dst, hipStream_t stream);

// ---- M_QTGMC Multi-Pass ME Fusion ----
// Combine K candidate frames (K = 2, 4, or 8) into a single fused output plane:
//   mode == MostDiff: sharpest deviation from Gaussian-blurred average (M_QTGMC smode=0)
//   mode == Median:   exact pixel-wise median with bob tie-breaker (M_QTGMC smode=1)
//   mode == Adaptive: outlier-rejected consensus blend (GPU modernization)
void launch_me_fusion_select(const GpuPlane* const* candidates, int num_cands,
                             const GpuPlane& bob_ref, FusionMode mode,
                             GpuPlane& dst, GpuPlane& tmp_avg,
                             hipStream_t stream);

// Merge two MotionFields (same grid) by picking the lower-SAD vector per block
void launch_merge_mv_min_sad(const MotionField& a, const MotionField& b,
                             MotionField& dst, float th_scd1, hipStream_t stream);

} // namespace kernels
} // namespace qtgmc
