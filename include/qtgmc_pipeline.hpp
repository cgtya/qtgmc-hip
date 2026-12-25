#pragma once

#include <cassert>
#include <cstdint>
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

// GPU discovery, safe without a GPU / GPU driver: the ONLY runtime calls made are
// hip/cudaGetDeviceCount (+ GetLastError). Returns the device count, 0 if none is usable; `why`
// (optional) receives a short reason when 0 is returned. On the CUDA backend the reason is built
// without cudaGetErrorString/Name: with the static cudart on Windows and no nvcuda.dll (no NVIDIA
// driver), any CUDA runtime call other than the device-count probe is not known to be safe (the
// CLI's former first call, cudaSetDevice + cudaGetErrorString, died with 0xC0000005 there).
int gpu_device_count(std::string* why = nullptr);

// Throws std::runtime_error("no GPU device found (...)") unless at least one GPU is usable, and
// std::out_of_range if device_id >= 0 is not a valid device index (device_id < 0: any device).
// Call it before the first device-bound runtime call (hipSetDevice, hipGetDeviceProperties, ...).
// Returns the device count.
int require_gpu_device(int device_id);

// RAII guard for the calling thread's current GPU device (thread-local runtime state).
// device_id >= 0: makes it current (hipSetDevice) and restores the previous device on scope exit.
// device_id <  0: no-op. With nothrow = true, failures are ignored (destructor / noexcept paths)
// and the runtime's last-error state is cleared (hipGetLastError / cudaGetLastError), so an ignored
// failure is not reported later by an unrelated QTGMC_CHECK_KERNEL().
class DeviceGuard {
public:
    explicit DeviceGuard(int device_id, bool nothrow = false) {
        if (device_id < 0) return;
        int prev = -1;
        hipError_t err = hipGetDevice(&prev);
        if (err == hipSuccess && prev == device_id) return;   // already current: nothing to restore
        if (err != hipSuccess) {
            if (!nothrow) HIP_CHECK(err);
            (void)hipGetLastError();
            prev = -1;
        }
        err = hipSetDevice(device_id);
        if (err != hipSuccess) {
            if (!nothrow) HIP_CHECK(err);
            (void)hipGetLastError();
            return;
        }
        prev_device_ = prev;
        restore_     = (prev >= 0);
    }
    ~DeviceGuard() {
        if (restore_ && hipSetDevice(prev_device_) != hipSuccess) (void)hipGetLastError();
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int  prev_device_ = -1;
    bool restore_     = false;
};

class QtgmcPipeline {
public:
    // Log levels passed to LogCallback
    static constexpr int LOG_DEBUG   = 0;
    static constexpr int LOG_INFO    = 1;
    static constexpr int LOG_WARNING = 2;
    static constexpr int LOG_ERROR   = 3;
    // Receives runtime diagnostics (message without "[Warning] " prefix / trailing newline).
    // Without a callback, warnings/errors go to std::cerr as "[Warning] ..." / "[Error] ...".
    using LogCallback = std::function<void(int level, const std::string& message)>;

    // device_id >= 0: every public entry point (incl. the destructor) runs with that GPU current
    // and restores the caller's device afterwards (DeviceGuard); -1 = use the current device.
    // log_cb (optional) already receives diagnostics emitted during construction.
    QtgmcPipeline(const VideoFormat& fmt, const QTGMCParams& params, bool enable_profiling = false,
                  int device_id = -1, LogCallback log_cb = {});
    ~QtgmcPipeline();

    QtgmcPipeline(const QtgmcPipeline&) = delete;
    QtgmcPipeline& operator=(const QtgmcPipeline&) = delete;

    using OutputCallback = std::function<void(const PinnedHostFrame& out_frame, int64_t field_idx)>;

    // Push one interlaced host frame (contains 2 fields: TFF or BFF).
    // Calls on_output whenever a deinterlaced frame finishes Stage D (the frame passed to the
    // callback is transient: copy it before returning). field_idx is relative to the last reset().
    // The host memory of `view` may be reused as soon as this call returns.
    // Throws std::logic_error after flush() until reset() is called.
    void push_interlaced_frame(const HostFrameView& view, const OutputCallback& on_output);
    void push_interlaced_frame(const PinnedHostFrame& host_in, const OutputCallback& on_output);

    // Flush remaining frames at end-of-stream (edge-clamping last field). Afterwards flushed()
    // is true and further pushes require reset().
    void flush(const OutputCallback& on_output);

    // Lightweight restart (no VRAM reallocation): waits for the GPU, drops undelivered outputs and
    // rewinds every stage cursor so the next pushed frame becomes field 0 / 1 again. The output of
    // a restarted stream equals a fresh pipeline fed with the same frames.
    void reset();

    // Fields a pushed field needs ahead of it before its Stage D can run (pipeline depth Fd)
    int  lookahead_fields() const { return pipeline_depth_; }
    // Conservative backward dependency radius R = Fd + 1 (fields): after reset() on input frame b,
    // output field fa is identical to a sequential run when b == 0 or fa >= 2 * b + R
    int  history_fields() const { return pipeline_depth_ + 1; }
    bool flushed() const { return flushed_; }
    int  device_id() const { return device_id_; }

    void set_log_callback(LogCallback cb) { log_cb_ = std::move(cb); }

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

    // Small per-field sub-ring for SourceMatch intermediates (match1Edi, ...), indexed by field
    // modulo its own size. Size 0 (SourceMatch off / inactive stage) allocates nothing.
    // T1: every slot remembers the field it holds; read_slot() verifies the tag against the
    // *clamped* field index it is asked for, so producer/consumer aliasing can never pass silently.
    struct SmRing {
        std::vector<GpuFrame> frames;
        std::vector<int64_t>  tags;
        int size = 0;

        void alloc(int n, const VideoFormat& fmt) {
            destroy();
            if (n <= 0) return;
            frames.resize(static_cast<size_t>(n));
            tags.assign(static_cast<size_t>(n), -1);
            size = n;
            for (auto& f : frames) f.alloc(fmt);
        }

        void destroy() noexcept {
            for (auto& f : frames) f.free();
            frames.clear();
            tags.clear();
            size = 0;
        }

        GpuFrame& write_slot(int64_t field_idx) {
            if (size <= 0 || field_idx < 0) {
                throw std::logic_error("SmRing::write_slot: invalid field " + std::to_string(field_idx));
            }
            const size_t i = static_cast<size_t>(field_idx % size);
            tags[i] = field_idx;
            return frames[i];
        }

        // clamped_field_idx must already be clamp_field_idx(idx, total_fields)
        const GpuFrame& read_slot(int64_t clamped_field_idx) const {
            const bool ok = size > 0 && clamped_field_idx >= 0 &&
                            tags[static_cast<size_t>(clamped_field_idx % size)] == clamped_field_idx;
            assert(ok && "SmRing::read_slot: tag mismatch (sub-ring aliasing)");
            if (!ok) {
                throw std::logic_error("SmRing::read_slot: field " + std::to_string(clamped_field_idx) +
                                       " is not resident (tag " +
                                       (size > 0 && clamped_field_idx >= 0
                                            ? std::to_string(tags[static_cast<size_t>(clamped_field_idx % size)])
                                            : std::string("n/a")) +
                                       ", size " + std::to_string(size) + ")");
            }
            return frames[static_cast<size_t>(clamped_field_idx % size)];
        }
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
    void log(int level, const std::string& msg) const;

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

    void run_stage_a(int64_t field_idx, int parity);
    void run_stage_b(int64_t field_idx, int64_t max_valid_field);
    void run_stage_c1(int64_t field_idx, int64_t max_valid_field);
    void run_stage_c(int64_t field_idx, int64_t max_valid_field);
    void run_stage_d(int64_t field_idx, int64_t max_valid_field, const OutputCallback* on_output);

    void run_primary_me(int64_t field_idx, int64_t total_fields);

    // SourceMatch stage S1 (SM >= 1): match1 = MDegrain(match1Edi, match1Edi(n +- r)).
    //   SM1: post chain -> GrainRestore -> slot.pre_tr2
    //   SM >= 2: match1Shp -> slot.pre_tr2 (T5 alias), match2Diff (+128) -> MatchEdi2 ->
    //            sm_m2_[n]  (MatchTR2 == 0: AddDiff(match1Shp, match2Edi) -> post chain here)
    void run_stage_sm1(int64_t field_idx, int64_t max_valid_field);
    // SourceMatch stage S2 (SM >= 2, MatchTR2 > 0): match2 = MDegrain(match2Edi(n +- r)).
    //   SM2: AddDiff(match1Shp, match2) -> post chain -> GrainRestore -> slot.pre_tr2
    //   SM3: match3Update = extrapolate(match2Edi, match2) -> sm_m3_[n]
    void run_stage_sm2(int64_t field_idx, int64_t max_valid_field);
    // SourceMatch stage S3 (SM == 3, MatchTR2 > 0): match3 = MDegrain(match3Update(n +- r)),
    //   AddDiff(match1Shp, match3) -> post chain -> GrainRestore -> slot.pre_tr2
    void run_stage_sm3(int64_t field_idx, int64_t max_valid_field);
    // match_n = MDegrain(sub-ring[n], sub-ring[n +- r]) with the slot MVs, radius tr -> dst
    void run_sm_mdegrain(int64_t field_idx, int64_t total_fields, const SmRing& ring, int tr,
                         GpuFrame& dst);
    // AddDiff(slot.pre_tr2 = match1Shp, diff) -> scratch_b_ -> post chain -> pre_tr2 -> GrainRestore (T5)
    void finish_sm_stage(int64_t field_idx, const GpuFrame& diff);

    // Stage C core for a given MV set: tMin/tMax + TR1 MDegrain + Rep1 -> repair1_out
    // (tMin/tMax go to the slot when write_slot_minmax, else to the fusion scratch pair)
    void run_c_tr1_core(int64_t field_idx, int64_t total_fields,
                        const MotionField* b_vecs, const MotionField* f_vecs,
                        bool write_slot_minmax, GpuFrame& repair1_out);

    // Stage C post chain: Lossless=2 + Resharpen + SVThin + BackBlend1 + SL1 + BackBlend2
    // on match_in (repair1 or the SourceMatch result) -> dst_pre_tr2.
    // slot_minmax selects the tMin/tMax pair written by run_c_tr1_core.
    void run_c_post_chain(int64_t field_idx, const GpuFrame& match_in, GpuFrame& dst_pre_tr2,
                          bool slot_minmax = true);

    // SourceMatch C_TR1 tail: match1Update (skipped when TR1 == 0, B1) + MatchEdi -> sm_m1_[n]
    // (repair1 is read from scratch_b_)
    void run_c_sm1_match_edi(int64_t field_idx);

    // SourceMatch spatial interpolation of a whole frame (all planes) for a given EdiMode (D2=(a)):
    // NNEDI3 / BWDIF+NNEDI3 -> NNEDI3 (EDI when no weights), Bob -> Catmull-Rom Bob, every other
    // mode (EDI and the 4-field BWDIF / BWDIF+EDI / Yadif / RepYadif) -> spatial EDI
    void run_sm_interpolate(EdiMode mode, const Nnedi3GpuWeights* weights,
                            const GpuFrame& src, GpuFrame& dst, int parity, hipStream_t stream);

    // GrainRestore on slot.pre_tr2 (noise_process > 0 && grain_restore > 0)
    void apply_grain_restore(FieldSlot& slot);

    // Loads (or shares an already loaded) NNEDI3 weight set for (nsize, nns, qual)
    const Nnedi3GpuWeights* acquire_nnedi3(int nsize, int nns, int qual);

    // SourceMatch stage lookaheads: L1 = MatchTR1 (= TR1), L2 = MatchTR2 (SM >= 2),
    // L3 = MatchTR2 (SM == 3); 0 when the stage is inactive
    int sm_lookahead1() const { return (params_.source_match >= 1) ? params_.tr1 : 0; }
    int sm_lookahead2() const { return (params_.source_match >= 2) ? params_.match_tr2 : 0; }
    int sm_lookahead3() const { return (params_.source_match == 3) ? params_.match_tr2 : 0; }

    // Last Stage C sub-stage cursor that feeds Stage D
    // (SM0: C, SM1 or MatchTR2 == 0: S1, SM2: S2, SM3: S3)
    int64_t c_final_cursor() const {
        if (params_.source_match == 0) return next_stage_c_;
        if (params_.source_match == 1 || params_.match_tr2 == 0) return next_sm1_;
        return (params_.source_match == 2) ? next_sm2_ : next_sm3_;
    }

    // Helper: run GPU denoising for current field (non-MC in Stage B, MC in Stage C)
    void run_field_denoise(int64_t field_idx, int64_t total_fields, bool use_mc);

    void advance_pipeline(int64_t max_valid_field, bool flushing, const OutputCallback* on_output);
    // SourceMatch > 0 scheduler: B -> (C1) -> C_TR1 -> S1 -> (S2) -> (S3) -> D with sub-ring
    // backpressure and a lockstep (one step per stage per round) flush
    void advance_pipeline_sm(int64_t max_valid_field, bool flushing, const OutputCallback* on_output);

    VideoFormat fmt_;       // External I/O format (original width x height)
    VideoFormat proc_fmt_;  // Internal processing format (height + 8 when params_.border is true)
    int         border_pad_y_ = 0; // 4 when Border=True, else 0
    bool        use_refine_   = false; // True when RefineMotion active on single-pass ME
    QTGMCParams params_;
    bool        profiling_ = false;
    int         device_id_ = -1;
    LogCallback log_cb_;
    PipelineStats stats_;
    int         pipeline_depth_ = 0;   // Fd (see lookahead_fields())
    bool        flushed_        = false;
    int64_t     out_seq_        = 0;   // Stage D outputs since the last reset() (D2H buffer parity)

    hipStream_t compute_stream_ = nullptr;
    // Shared by uploads and downloads on purpose: on an RX 9070 XT a separate upload stream gained 1-2%
    // at best and lost 22% when the same streams were created in another order.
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
    kernels::MeWorkspace me_ws_;
    // TR0 frame-level scene-change SADs ([-1, +1, -2, +2], fixed point), device-only (no host sync)
    unsigned long long*  d_tr0_sad_ = nullptr;
    // DitherLumaRebuild level handling: true unless the source is flagged full (PC) range
    bool                 tv_range_  = true;
    MotionField          coarse_mv_tmp_; // Used when RefineMotion (MRecalculate) is active
    // Up to 3 distinct NNEDI3 weight sets (main EDI, MatchEdi, MatchEdi2); identical
    // (nsize, nns, qual) configurations share one set. One workspace serves all of them.
    static constexpr int MAX_NNEDI3_SETS = 3;
    Nnedi3GpuWeights        nnedi3_pool_[MAX_NNEDI3_SETS];
    int                     nnedi3_pool_count_ = 0;
    const Nnedi3GpuWeights* nnedi3_main_   = nullptr;
    const Nnedi3GpuWeights* nnedi3_match1_ = nullptr;
    const Nnedi3GpuWeights* nnedi3_match2_ = nullptr;
    Nnedi3Workspace         nnedi3_ws_;

    // SourceMatch sub-rings (size 0 = no VRAM): m1 = match1Edi (L1 + L1 + 2 when SM >= 1),
    // m2 = match2Edi (L2 + L2 + 2 when SM >= 2 && MatchTR2 > 0),
    // m3 = match3Update (L3 + L3 + 2 when SM == 3 && MatchTR2 > 0)
    SmRing sm_m1_;
    SmRing sm_m2_;
    SmRing sm_m3_;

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
    int64_t next_sm1_        = 0;   // SourceMatch S1 (SM >= 1)
    int64_t next_sm2_        = 0;   // SourceMatch S2 (SM >= 2 && MatchTR2 > 0)
    int64_t next_sm3_        = 0;   // SourceMatch S3 (SM == 3 && MatchTR2 > 0)
    int64_t next_stage_d_    = 0;
};

} // namespace qtgmc
