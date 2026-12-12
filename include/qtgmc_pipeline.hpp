#pragma once

#include <cassert>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "qtgmc_config.hpp"
#include "qtgmc_gpu_types.hpp"
#include "qtgmc_kernels.hpp"
#include "qtgmc_nnedi3.hpp"

namespace qtgmc {

struct PipelineStats {
    int64_t fields_processed = 0;
    int64_t frames_output    = 0;
    double  ms_h2d_unpack    = 0.0;
    double  ms_spatial_edi   = 0.0;
    double  ms_prefilter_pyr = 0.0;
    double  ms_denoise       = 0.0;
    double  ms_motion_est    = 0.0;
    double  ms_tr1_post      = 0.0;
    double  ms_me_fusion     = 0.0;
    double  ms_tr2_final     = 0.0;
    double  ms_pack_d2h      = 0.0;
    double  ms_total_wall    = 0.0;
};

class QtgmcPipeline {
public:
    QtgmcPipeline(const VideoFormat& fmt, const QTGMCParams& params, bool enable_profiling = false);
    ~QtgmcPipeline();

    QtgmcPipeline(const QtgmcPipeline&) = delete;
    QtgmcPipeline& operator=(const QtgmcPipeline&) = delete;

    using OutputCallback = std::function<void(const PinnedHostFrame& out_frame, int64_t field_idx)>;

    // Push one interlaced host frame (contains 2 fields: TFF or BFF).
    // Calls on_output whenever a deinterlaced frame finishes Stage D.
    void push_interlaced_frame(const PinnedHostFrame& host_in, const OutputCallback& on_output);

    // Flush remaining frames at end-of-stream (edge-clamping last field).
    void flush(const OutputCallback& on_output);

    // Run GPU-only benchmark on N synthetic interlaced frames (zero disk I/O).
    PipelineStats run_benchmark(int num_interlaced_frames);

    const PipelineStats& stats() const { return stats_; }
    const QTGMCParams& params() const { return params_; }
    const VideoFormat& format() const { return fmt_; }

private:
    static constexpr int MAX_MV_RADIUS = 3;
    static constexpr int MAX_FUSION_BRANCHES = 8;

    struct FieldSlot {
        int64_t field_idx = -1;
        int     parity    = 0;   // 0 = top field, 1 = bottom field

        // Stage A outputs (computed once per field)
        GpuFrame bobbed;
        GpuFrame edi;

        // Optional Noise Processing buffers (allocated only if noise_process > 0)
        GpuFrame edi_clean;      // Denoised EDI when noise_process == 1
        GpuFrame noise_raw;      // Extracted noise (edi - denoised), centered at 0
        GpuFrame noise_final;    // Stabilized noise (when stabilize_noise == true)

        // Stage B outputs (computed once field + lookahead arrives)
        GpuFrame   srch_clip;    // SrchClipPP enabled
        GpuPyramid pyramid;
        GpuFrame   srch_nopp;    // SrchClipPP=0 (repair0), allocated only for ME Fusion Medium/High
        GpuPyramid pyramid_nopp;

        // Stage C outputs (computed once field + max_tr has srch_clip)
        GpuFrame    pre_tr2;     // addNoise1 / sharpLimit1 / backBlend2 (or fused candidate)
        GpuFrame    t_min;       // temporal min (for SLMode 2/4)
        GpuFrame    t_max;       // temporal max (for SLMode 2/4)
        MotionField b_vec[MAX_MV_RADIUS];
        MotionField f_vec[MAX_MV_RADIUS];

        bool stage_a_done   = false;
        bool stage_b_done   = false;
        bool stage_c1_done  = false;
        bool edi_clean_done = false;
        bool stage_c_done   = false;
    };

    int slot_of(int64_t idx) const {
        int64_t m = idx % ring_size_;
        return static_cast<int>(m < 0 ? m + ring_size_ : m);
    }

    GpuFrame& src_frame_of(int64_t field_idx) {
        int64_t frame_idx = field_idx >> 1;
        int64_t m = frame_idx % src_ring_size_;
        return src_frames_[static_cast<size_t>(m < 0 ? m + src_ring_size_ : m)];
    }

    const GpuFrame& src_frame_of(int64_t field_idx) const {
        int64_t frame_idx = field_idx >> 1;
        int64_t m = frame_idx % src_ring_size_;
        return src_frames_[static_cast<size_t>(m < 0 ? m + src_ring_size_ : m)];
    }

    // 4-field (temporal) EDI modes that compute slot.edi in Stage B from fields n-2..n+2
    static bool edi_needs_neighbors(EdiMode m) {
        return m == EdiMode::BWDIF || m == EdiMode::Yadif || m == EdiMode::RepYadif ||
               m == EdiMode::BwdifNnedi3 || m == EdiMode::BwdifEdi;
    }

    // Future fields that must exist before Stage B of field n can run
    // (TR0 window, 4-field EDI window, non-MC denoise window)
    int stage_b_lookahead() const;

    void destroy() noexcept;
    void drain_d2h_slot(int buf, const OutputCallback* on_output);

    int64_t clamp_field_idx(int64_t idx, int64_t total_fields) const {
        if (idx < 0) return 0;
        if (idx >= total_fields) return total_fields - 1;
        return idx;
    }

    const GpuFrame& active_edi_for(const FieldSlot& s) const {
        return (params_.noise_process == 1 && s.edi_clean_done && s.edi_clean.planes[0].valid())
                   ? s.edi_clean
                   : s.edi;
    }

    // NoiseProcess=1: edi_clean must be ready before it replaces the raw source (no silent fallback)
    void require_edi_clean(const FieldSlot& s) const {
        assert(params_.noise_process != 1 || s.edi_clean_done);
        if (params_.noise_process == 1 && !(s.edi_clean_done && s.edi_clean.planes[0].valid())) {
            throw std::logic_error("NoiseProcess=1: edi_clean not ready for field " +
                                   std::to_string(s.field_idx));
        }
    }

    const GpuFrame& active_noise_for(const FieldSlot& s) const {
        return (params_.stabilize_noise && s.noise_final.planes[0].valid()) ? s.noise_final : s.noise_raw;
    }

    void run_stage_a(int64_t field_idx, int parity, const GpuFrame& uploaded_frame);
    void run_stage_b(int64_t field_idx, int64_t max_valid_field);
    void run_stage_c1(int64_t field_idx, int64_t max_valid_field);
    void run_stage_c(int64_t field_idx, int64_t max_valid_field);
    void run_stage_d(int64_t field_idx, int64_t max_valid_field, const OutputCallback* on_output);

    void run_primary_me(int64_t field_idx, int64_t total_fields);

    // Helper: run TR1 + Rep1 + SourceMatch + Lossless=2 + Resharpen + BackBlend + SL1/2
    // for a given MV set into dst_pre_tr2
    void run_stage_c_branch_post(int64_t field_idx, int64_t total_fields,
                                 const MotionField* b_vecs, const MotionField* f_vecs,
                                 bool write_slot_minmax, GpuFrame& dst_pre_tr2);

    // Helper: run GPU denoising for current field (non-MC in Stage B, MC in Stage C)
    void run_field_denoise(int64_t field_idx, int64_t total_fields, bool use_mc);

    void advance_pipeline(int64_t max_valid_field, bool flushing, const OutputCallback* on_output);

    VideoFormat fmt_;       // External I/O format (original width x height)
    VideoFormat proc_fmt_;  // Internal processing format (height + 8 when params_.border is true)
    int         border_pad_y_ = 0; // 4 when Border=True, else 0
    bool        use_refine_   = false; // True when RefineMotion active on single-pass ME
    QTGMCParams params_;
    bool        profiling_ = false;
    PipelineStats stats_;

    hipStream_t compute_stream_ = nullptr;
    hipStream_t transfer_stream_ = nullptr;

    // Double-buffered raw I/O staging buffers in VRAM + pinned host output buffers
    GpuRawFrame     d_raw_in_[2];
    GpuRawFrame     d_raw_out_[2];
    PinnedHostFrame h_out_[2];
    hipEvent_t      ev_h2d_done_[2]    = {nullptr, nullptr};
    hipEvent_t      ev_unpack_done_[2] = {nullptr, nullptr};
    hipEvent_t      ev_pack_done_[2]   = {nullptr, nullptr};
    hipEvent_t      ev_d2h_done_[2]    = {nullptr, nullptr};
    bool            d2h_pending_[2]    = {false, false};
    int64_t         d2h_field_idx_[2]  = {-1, -1};
    int             io_buf_idx_ = 0;

    // Scratch buffers for intermediate per-field computations
    GpuFrame scratch_a_;
    GpuFrame scratch_b_;
    GpuFrame scratch_c_;
    GpuFrame scratch_d_;
    GpuFrame scratch_e_;
    kernels::MeWorkspace me_ws_;
    // TR0 frame-level scene-change SADs ([-1, +1, -2, +2], fixed point), device-only (no host sync)
    unsigned long long*  d_tr0_sad_ = nullptr;
    // DitherLumaRebuild level handling: true unless the source is flagged full (PC) range
    bool                 tv_range_  = true;
    MotionField          coarse_mv_tmp_; // Used when RefineMotion (MRecalculate) is active
    Nnedi3GpuWeights nnedi3_weights_;
    Nnedi3Workspace  nnedi3_ws_;

    // Optional Noise Processing scratch buffers (allocated only when noise_process > 0)
    GpuFrame dn_out_;
    GpuFrame dn_mc_frames_[4]; // +1, -1, +2, -2 MC neighbors when denoise_mc == true

    // Optional ME Fusion scratch buffers (allocated only when me_fusion != Off)
    int                  fusion_branches_ = 1;
    GpuFrame             fusion_cands_[MAX_FUSION_BRANCHES];
    GpuFrame             fusion_tmin_;
    GpuFrame             fusion_tmax_;
    kernels::MeWorkspace me_ws_bs8_;
    kernels::MeWorkspace me_ws_bs16_;
    MotionField          branch_b_vec_8_[MAX_MV_RADIUS];
    MotionField          branch_f_vec_8_[MAX_MV_RADIUS];
    MotionField          branch_b_vec_16_[MAX_MV_RADIUS];
    MotionField          branch_f_vec_16_[MAX_MV_RADIUS];

    // Ring buffer + shared per-interlaced-frame source pool (halves src_interlaced VRAM)
    int ring_size_     = 0;
    int src_ring_size_ = 0;
    std::vector<FieldSlot> ring_;
    std::vector<GpuFrame>  src_frames_;

    // Progress cursors (field indices)
    int64_t next_field_in_   = 0;
    int64_t next_stage_b_    = 0;
    int64_t next_stage_c1_   = 0;
    int64_t next_stage_c_    = 0;
    int64_t next_stage_d_    = 0;
};

} // namespace qtgmc
