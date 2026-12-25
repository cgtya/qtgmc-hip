#include "qtgmc_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <utility>

namespace qtgmc {

namespace {

#if defined(QTGMC_BACKEND_CUDA)
// Reason for a failed cudaGetDeviceCount, deliberately without cudaGetErrorString / cudaGetErrorName
// (see gpu_device_count in qtgmc_pipeline.hpp). Codes from driver_types.h (cudaError_t).
std::string cuda_probe_reason(cudaError_t err) {
    const std::string code = "CUDA error " + std::to_string(static_cast<int>(err));
    switch (err) {
        case cudaErrorInsufficientDriver:
            return "no NVIDIA driver (nvcuda.dll / libcuda.so not loadable) or the driver is older than "
                   "the CUDA runtime; " + code;
        case cudaErrorNoDevice:
            return "no CUDA-capable device is detected; " + code;
        case cudaErrorStubLibrary:
            return "the CUDA driver is a stub library; " + code;
        case cudaErrorDevicesUnavailable:
            return "all CUDA devices are busy or unavailable; " + code;
        default:
            return "cudaGetDeviceCount failed; " + code;
    }
}
#endif

class GpuTimer {
public:
    GpuTimer(hipStream_t stream, bool enabled, double& accum_ms)
        : stream_(stream), enabled_(enabled), accum_(accum_ms), start_(nullptr), stop_(nullptr) {
        if (enabled_) {
            // The destructor does not run if the constructor throws: release partial state here
            try {
                HIP_CHECK(hipEventCreate(&start_));
                HIP_CHECK(hipEventCreate(&stop_));
                HIP_CHECK(hipEventRecord(start_, stream_));
            } catch (...) {
                if (start_) { (void)hipEventDestroy(start_); start_ = nullptr; }
                if (stop_)  { (void)hipEventDestroy(stop_);  stop_  = nullptr; }
                throw;
            }
        }
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    ~GpuTimer() {
        if (enabled_) {
            (void)hipEventRecord(stop_, stream_);
            (void)hipEventSynchronize(stop_);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, start_, stop_);
            accum_ += static_cast<double>(ms);
            (void)hipEventDestroy(start_);
            (void)hipEventDestroy(stop_);
        }
    }

private:
    hipStream_t stream_;
    bool        enabled_;
    double&     accum_;
    hipEvent_t  start_ = nullptr;
    hipEvent_t  stop_  = nullptr;
};

struct MeBranchSpec {
    int  block_size;
    int  overlap;
    bool use_pp;
    bool true_motion;
};

std::vector<MeBranchSpec> get_fusion_branches(MeFusionPreset preset) {
    switch (preset) {
        case MeFusionPreset::Low:
            return {
                {16, 8, true, true},
                { 8, 4, true, true}
            };
        case MeFusionPreset::Medium:
            // Matches M_QTGMC / M_QTGMC_medhigh: {bs=16, bs=8} x {PP, NoPP}
            return {
                {16, 8, true,  true},
                {16, 8, false, true},
                { 8, 4, true,  true},
                { 8, 4, false, true}
            };
        case MeFusionPreset::High:
            // Matches M_QTGMC_high: {bs=16, bs=8} x {PP, NoPP} x {TrueMotion=true, false}
            return {
                {16, 8, true,  true},
                {16, 8, false, true},
                {16, 8, true,  false},
                {16, 8, false, false},
                { 8, 4, true,  true},
                { 8, 4, false, true},
                { 8, 4, true,  false},
                { 8, 4, false, false}
            };
        case MeFusionPreset::Off:
        default:
            return {};
    }
}

} // namespace

int gpu_device_count(std::string* why) {
    int count = 0;
#if defined(QTGMC_BACKEND_CUDA)
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();   // clear the (non-sticky) error state
        if (why) *why = cuda_probe_reason(err);
        return 0;
    }
#else
    const hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        if (why) *why = std::string("hipGetDeviceCount: ") + hipGetErrorString(err);
        return 0;
    }
#endif
    if (count <= 0) {
        if (why) *why = "the GPU runtime reports 0 devices";
        return 0;
    }
    return count;
}

int require_gpu_device(int device_id) {
    std::string why;
    const int count = gpu_device_count(&why);
    if (count <= 0) throw std::runtime_error("no GPU device found (" + why + ")");
    if (device_id >= count) {
        throw std::out_of_range("GPU device " + std::to_string(device_id) + " is out of range (" +
                                std::to_string(count) + " GPU device" + (count == 1 ? "" : "s") +
                                " available: 0.." + std::to_string(count - 1) + ")");
    }
    return count;
}

QtgmcPipeline::QtgmcPipeline(const VideoFormat& fmt, const QTGMCParams& params, bool enable_profiling,
                             int device_id, LogCallback log_cb)
    : fmt_(fmt), proc_fmt_(fmt), params_(params), profiling_(enable_profiling),
      device_id_(device_id), log_cb_(std::move(log_cb)) {
    // Probe before the first device-bound call (DeviceGuard: hipGetDevice / hipSetDevice), so a
    // machine without a GPU or GPU driver gets a clean exception instead of an unprobed runtime call
    require_gpu_device(device_id_);
    if (fmt_.width < 1 || fmt_.height < 2) {
        throw std::invalid_argument("QTGMC: frame size " + std::to_string(fmt_.width) + "x" +
                                    std::to_string(fmt_.height) +
                                    " is not supported (an interlaced frame needs a width >= 1 and two "
                                    "fields, height >= 2)");
    }
    DeviceGuard device_guard(device_id_);
    try {
    // Discover the weights before resolve(): a preset-default MatchEdi2=NNEDI3 only falls back to
    // EDI when no nnedi3_weights.bin can be found at all
    if (params_.nnedi3_weights_path.empty()) {
        params_.nnedi3_weights_path = find_default_nnedi3_weights();
    }
    params_.resolve();
    // D3=(c): resolve() rejects ME Fusion + SourceMatch; the stage C fusion path relies on it
    if (params_.source_match > 0 && params_.me_fusion != MeFusionPreset::Off) {
        throw std::logic_error("QtgmcPipeline: ME Fusion cannot be combined with SourceMatch");
    }
    fusion_branches_ = params_.fusion_branch_count();
    border_pad_y_    = params_.border ? 4 : 0;
    proc_fmt_.height = fmt_.height + 2 * border_pad_y_;

    // T2: a preset-default MatchEdi2=NNEDI3 (the only non-strict NNEDI3 user) must not break a
    // command without usable weights: fall back to EDI with a warning. The main EDI and an
    // explicit NNEDI3 MatchEdi / MatchEdi2 still require the weights.
    auto fall_back_match_edi2 = [&](const std::string& why) {
        log(LOG_WARNING, why + ": SourceMatch MatchEdi2 falls back from NNEDI3 to EDI "
                               "(pass --nnedi3-weights <path> or --match-edi2 <mode>)");
        params_.match_edi2                 = EdiMode::EDI;
        params_.match_edi2_nnedi3_fallback = true;
    };
    if (params_.needs_nnedi3_weights() && params_.nnedi3_weights_path.empty()) {
        if (params_.nnedi3_strictly_required()) {
            throw std::invalid_argument(
                "EdiMode=NNEDI3/BWDIF+NNEDI3 requires nnedi3_weights.bin (pass --nnedi3-weights <path> "
                "or place nnedi3_weights.bin next to qtgmc-hip; or use --edi EDI / --edi BWDIF+EDI)");
        }
        fall_back_match_edi2("nnedi3_weights.bin not found");
    }
    if (QTGMCParams::edi_uses_nnedi3(params_.edi_mode)) {
        nnedi3_main_ = acquire_nnedi3(params_.nn_size, params_.n_neurons, params_.edi_qual);
    }
    if (params_.source_match >= 1 && QTGMCParams::edi_uses_nnedi3(params_.match_edi)) {
        nnedi3_match1_ = acquire_nnedi3(params_.match_nn_size, params_.match_n_neurons,
                                        params_.match_edi_qual);
    }
    if (params_.source_match >= 2 && QTGMCParams::edi_uses_nnedi3(params_.match_edi2)) {
        if (params_.nnedi3_strictly_required()) {
            nnedi3_match2_ = acquire_nnedi3(params_.match_nn_size2, params_.match_n_neurons2,
                                            params_.match_edi_qual2);
        } else {
            try {
                nnedi3_match2_ = acquire_nnedi3(params_.match_nn_size2, params_.match_n_neurons2,
                                                params_.match_edi_qual2);
            } catch (const std::exception& e) {
                fall_back_match_edi2(std::string("cannot load NNEDI3 weights (") + e.what() + ")");
            }
        }
    }
    if (nnedi3_pool_count_ > 0) {
        nnedi3_ws_.alloc(proc_fmt_.width, proc_fmt_.height);
    }

    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream_, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&transfer_stream_, hipStreamNonBlocking));

    for (int i = 0; i < 2; ++i) {
        d_raw_in_[i].alloc(fmt_);
        d_raw_out_[i].alloc(fmt_);
        h_out_[i].alloc(fmt_);
        HIP_CHECK(hipEventCreateWithFlags(&ev_h2d_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_unpack_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_pack_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_d2h_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventRecord(ev_unpack_done_[i], compute_stream_));
    }

    scratch_a_.alloc(proc_fmt_);
    scratch_b_.alloc(proc_fmt_);
    scratch_c_.alloc(proc_fmt_);
    scratch_d_.alloc(proc_fmt_);

    const bool use_fusion  = (params_.me_fusion != MeFusionPreset::Off);
    const bool need_nopp   = (params_.me_fusion == MeFusionPreset::Medium ||
                              params_.me_fusion == MeFusionPreset::High);
    const bool use_noise   = (params_.noise_process > 0);
    const bool need_temporal_sl = (params_.slmode == 2 || params_.slmode == 4);
    use_refine_ = params_.refine_motion && !use_fusion && (params_.block_size >= 8);

    // Primary MV grid stored on FieldSlot:
    //   - ME Fusion: always bs=16, ov=8
    //   - RefineMotion: half-block grid (bs/2, max(ov/2, 2))
    //   - Standard: (params_.block_size, params_.overlap)
    const int slot_bs = use_fusion ? 16 : (use_refine_ ? std::max(params_.block_size / 2, 4) : params_.block_size);
    const int slot_ov = use_fusion ? 8  : (use_refine_ ? std::max(params_.overlap / 2, 2)    : params_.overlap);

    if (!use_fusion) {
        me_ws_.alloc(proc_fmt_.width, proc_fmt_.height, params_.block_size, params_.overlap);
        if (use_refine_) {
            coarse_mv_tmp_.alloc(proc_fmt_.width, proc_fmt_.height, params_.block_size, params_.overlap);
        }
    } else {
        me_ws_bs16_.alloc(proc_fmt_.width, proc_fmt_.height, 16, 8);
        me_ws_bs8_.alloc(proc_fmt_.width, proc_fmt_.height, 8, 4);
        for (int b = 0; b < fusion_branches_; ++b) {
            fusion_cands_[b].alloc(proc_fmt_);
        }
        if (need_temporal_sl) {
            fusion_tmin_.alloc(proc_fmt_);
            fusion_tmax_.alloc(proc_fmt_);
        }
        for (int r = 0; r < params_.max_tr; ++r) {
            branch_b_vec_16_[r].alloc(proc_fmt_.width, proc_fmt_.height, 16, 8);
            branch_f_vec_16_[r].alloc(proc_fmt_.width, proc_fmt_.height, 16, 8);
            branch_b_vec_8_[r].alloc(proc_fmt_.width, proc_fmt_.height, 8, 4);
            branch_f_vec_8_[r].alloc(proc_fmt_.width, proc_fmt_.height, 8, 4);
        }
    }

    if (use_noise) {
        dn_out_.alloc(proc_fmt_);
        if (params_.denoise_mc && params_.noise_tr > 0) {
            int n_mc = params_.noise_tr * 2;
            for (int i = 0; i < n_mc; ++i) {
                dn_mc_frames_[i].alloc(proc_fmt_);
            }
        }
    }

    // TR0 frame-level scene-change SADs (device-only, consumed on-GPU by the TR0 kernels)
    if (params_.tr0 > 0) {
        HIP_CHECK(hipMalloc(&d_tr0_sad_, sizeof(unsigned long long) * kernels::TR0_SAD_SLOTS));
        HIP_CHECK(hipMemsetAsync(d_tr0_sad_, 0, sizeof(unsigned long long) * kernels::TR0_SAD_SLOTS,
                                 compute_stream_));
    }

    // DitherLumaRebuild levels: AVColorRange 2 (JPEG/PC) = full range; 1 (MPEG/TV) and
    // 0 (unspecified: Y4M, benchmark, typical interlaced broadcast/DVD video) = TV range
    tv_range_ = (fmt_.color_range != 2);

    // Tight, exact ring buffer capacity (cuts VRAM ~45-50% while preventing all slot aliasing)
    const int b_lookahead = stage_b_lookahead();
    const bool need_mc_clean = (params_.noise_process == 1 && params_.denoise_mc);
    // SourceMatch: S1 lags C_TR1 by L1 = MatchTR1 (= TR1), S2 lags S1 by L2 = MatchTR2 (SM >= 2)
    // and S3 lags S2 by L3 = MatchTR2 (SM == 3) fields (SM0: +0, SM1: +L1 only)
    const int sm_depth       = sm_lookahead1() + sm_lookahead2() + sm_lookahead3();
    const int pipeline_depth = b_lookahead + (need_mc_clean ? 2 : 1) * params_.max_tr + params_.tr2 +
                               sm_depth;
    const int back_ref       = std::max({params_.tr2, params_.max_tr, b_lookahead});
    pipeline_depth_ = pipeline_depth;
    ring_size_     = pipeline_depth + back_ref + 4;
    src_ring_size_ = (ring_size_ + 1) / 2 + 2;

    ring_.resize(static_cast<size_t>(ring_size_));
    src_frames_.resize(static_cast<size_t>(src_ring_size_));

    for (int i = 0; i < src_ring_size_; ++i) {
        src_frames_[static_cast<size_t>(i)].alloc(proc_fmt_);
    }

    for (int i = 0; i < ring_size_; ++i) {
        FieldSlot& s = ring_[static_cast<size_t>(i)];
        s.bobbed.alloc(proc_fmt_);
        s.edi.alloc(proc_fmt_);
        if (use_noise) {
            if (params_.noise_process == 1) s.edi_clean.alloc(proc_fmt_);
            s.noise_raw.alloc(proc_fmt_);
            if (params_.stabilize_noise) s.noise_final.alloc(proc_fmt_);
        }
        // Only ChromaMotion searches (and therefore writes) the chroma planes of the search clips
        auto alloc_search_clip = [&](GpuFrame& f) {
            if (params_.chroma_motion) f.alloc(proc_fmt_);
            else f.planes[0].alloc(proc_fmt_.plane_width(0), proc_fmt_.plane_height(0));
        };
        alloc_search_clip(s.srch_clip);
        s.pyramid.alloc(proc_fmt_.width, proc_fmt_.height);
        if (need_nopp) {
            alloc_search_clip(s.srch_nopp);
            s.pyramid_nopp.alloc(proc_fmt_.width, proc_fmt_.height);
        }
        s.pre_tr2.alloc(proc_fmt_);
        if (need_temporal_sl) {
            s.t_min.alloc(proc_fmt_);
            s.t_max.alloc(proc_fmt_);
        }
        for (int r = 0; r < params_.max_tr; ++r) {
            s.b_vec[r].alloc(proc_fmt_.width, proc_fmt_.height, slot_bs, slot_ov);
            s.f_vec[r].alloc(proc_fmt_.width, proc_fmt_.height, slot_bs, slot_ov);
        }
    }

    // SourceMatch sub-rings: each holds the window [n - L, n + L] of its consumer plus the
    // producer lead (L + L + 2). SM0 allocates nothing; m2 / m3 exist only for SM >= 2 / SM == 3
    // with MatchTR2 > 0 (MatchTR2 == 0 takes the S1 shortcut without any sub-ring).
    if (params_.source_match >= 1) {
        const int L1 = sm_lookahead1();
        sm_m1_.alloc(L1 + L1 + 2, proc_fmt_);
    }
    if (params_.source_match >= 2 && params_.match_tr2 > 0) {
        const int L2 = sm_lookahead2();
        sm_m2_.alloc(L2 + L2 + 2, proc_fmt_);
    }
    if (params_.source_match == 3 && params_.match_tr2 > 0) {
        const int L3 = sm_lookahead3();
        sm_m3_.alloc(L3 + L3 + 2, proc_fmt_);
    }
    } catch (...) {
        destroy();
        throw;
    }
}

const Nnedi3GpuWeights* QtgmcPipeline::acquire_nnedi3(int nsize, int nns, int qual) {
    const int q = (qual >= 2) ? 2 : 1;   // Nnedi3GpuWeights::load normalizes qual the same way
    for (int i = 0; i < nnedi3_pool_count_; ++i) {
        const Nnedi3GpuWeights& w = nnedi3_pool_[i];
        if (w.loaded && w.nsize == nsize && w.nns == nns && w.qual == q) return &w;
    }
    if (nnedi3_pool_count_ >= MAX_NNEDI3_SETS) {
        throw std::logic_error("QtgmcPipeline: more than 3 distinct NNEDI3 weight sets requested");
    }
    Nnedi3GpuWeights& w = nnedi3_pool_[nnedi3_pool_count_];
    w.load(params_.nnedi3_weights_path, nsize, nns, qual, params_.nn_etype, params_.nn_pscrn);
    ++nnedi3_pool_count_;
    return &w;
}

int QtgmcPipeline::stage_b_lookahead() const {
    const bool non_mc_denoise = (params_.noise_process > 0 && !params_.denoise_mc);
    return std::max({
        params_.tr0,
        edi_needs_neighbors(params_.edi_mode) ? 2 : 0,
        non_mc_denoise ? params_.noise_tr : 0
    });
}

void QtgmcPipeline::log(int level, const std::string& msg) const {
    if (log_cb_) {
        try {
            log_cb_(level, msg);
        } catch (...) {
            // a throwing log sink must never break the pipeline
        }
        return;
    }
    if (level >= LOG_ERROR) {
        std::cerr << "[Error] " << msg << "\n";
    } else if (level == LOG_WARNING) {
        std::cerr << "[Warning] " << msg << "\n";
    } else {
        std::cerr << "[Info] " << msg << "\n";
    }
}

void QtgmcPipeline::destroy() noexcept {
    DeviceGuard device_guard(device_id_, /*nothrow=*/true);
    if (compute_stream_)  (void)hipStreamSynchronize(compute_stream_);
    if (transfer_stream_) (void)hipStreamSynchronize(transfer_stream_);

    if (d_tr0_sad_) { (void)hipFree(d_tr0_sad_); d_tr0_sad_ = nullptr; }

    for (auto& sf : src_frames_) sf.free();
    src_frames_.clear();

    for (auto& s : ring_) {
        s.bobbed.free();
        s.edi.free();
        s.edi_clean.free();
        s.noise_raw.free();
        s.noise_final.free();
        s.srch_clip.free();
        s.pyramid.free();
        s.srch_nopp.free();
        s.pyramid_nopp.free();
        s.pre_tr2.free();
        s.t_min.free();
        s.t_max.free();
        for (int r = 0; r < MAX_MV_RADIUS; ++r) {
            s.b_vec[r].free();
            s.f_vec[r].free();
        }
    }
    ring_.clear();

    for (int b = 0; b < MAX_FUSION_BRANCHES; ++b) fusion_cands_[b].free();
    fusion_tmin_.free();
    fusion_tmax_.free();
    me_ws_bs8_.free();
    me_ws_bs16_.free();
    for (int r = 0; r < MAX_MV_RADIUS; ++r) {
        branch_b_vec_8_[r].free();
        branch_f_vec_8_[r].free();
        branch_b_vec_16_[r].free();
        branch_f_vec_16_[r].free();
    }

    dn_out_.free();
    for (int i = 0; i < 4; ++i) dn_mc_frames_[i].free();

    me_ws_.free();
    coarse_mv_tmp_.free();
    scratch_a_.free();
    scratch_b_.free();
    scratch_c_.free();
    scratch_d_.free();
    sm_m1_.destroy();
    sm_m2_.destroy();
    sm_m3_.destroy();
    for (auto& w : nnedi3_pool_) w.free();
    nnedi3_pool_count_ = 0;
    nnedi3_main_ = nnedi3_match1_ = nnedi3_match2_ = nullptr;
    nnedi3_ws_.free();

    for (int i = 0; i < 2; ++i) {
        d_raw_in_[i].free();
        d_raw_out_[i].free();
        h_out_[i].free();
        if (ev_h2d_done_[i])    { (void)hipEventDestroy(ev_h2d_done_[i]);    ev_h2d_done_[i]    = nullptr; }
        if (ev_unpack_done_[i]) { (void)hipEventDestroy(ev_unpack_done_[i]); ev_unpack_done_[i] = nullptr; }
        if (ev_pack_done_[i])   { (void)hipEventDestroy(ev_pack_done_[i]);   ev_pack_done_[i]   = nullptr; }
        if (ev_d2h_done_[i])    { (void)hipEventDestroy(ev_d2h_done_[i]);    ev_d2h_done_[i]    = nullptr; }
    }

    if (compute_stream_)  { (void)hipStreamDestroy(compute_stream_);  compute_stream_  = nullptr; }
    if (transfer_stream_) { (void)hipStreamDestroy(transfer_stream_); transfer_stream_ = nullptr; }
}

QtgmcPipeline::~QtgmcPipeline() {
    destroy();
}

void QtgmcPipeline::push_interlaced_frame(const PinnedHostFrame& host_in,
                                          const OutputCallback& on_output) {
    push_interlaced_frame(host_in.as_view(), on_output);
}

void QtgmcPipeline::push_interlaced_frame(const HostFrameView& view,
                                          const OutputCallback& on_output) {
    if (flushed_) {
        throw std::logic_error("QtgmcPipeline::push_interlaced_frame: pipeline was flushed; "
                               "call reset() before pushing new frames");
    }
    DeviceGuard device_guard(device_id_);
    const int bps = fmt_.bytes_per_sample();
    for (int p = 0; p < 3; ++p) {
        if (!view.ptr[p] || view.width[p] != fmt_.plane_width(p) ||
            view.height[p] != fmt_.plane_height(p) ||
            view.stride[p] < static_cast<ptrdiff_t>(view.width[p]) * bps) {
            throw std::invalid_argument("QtgmcPipeline::push_interlaced_frame: plane " + std::to_string(p) +
                                        " does not match the pipeline format (" +
                                        std::to_string(view.width[p]) + "x" + std::to_string(view.height[p]) +
                                        ", stride " + std::to_string(view.stride[p]) + ", expected " +
                                        std::to_string(fmt_.plane_width(p)) + "x" +
                                        std::to_string(fmt_.plane_height(p)) + ")");
        }
    }

    int buf = io_buf_idx_ & 1;
    io_buf_idx_ ^= 1;

    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_h2d_unpack);
        HIP_CHECK(hipStreamWaitEvent(transfer_stream_, ev_unpack_done_[buf], 0));
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(view.width[p]) * bps;
            HIP_CHECK(hipMemcpy2DAsync(d_raw_in_[buf].ptr[p], d_raw_in_[buf].stride[p],
                                       view.ptr[p], static_cast<size_t>(view.stride[p]),
                                       row_bytes, view.height[p],
                                       hipMemcpyHostToDevice, transfer_stream_));
        }
        HIP_CHECK(hipEventRecord(ev_h2d_done_[buf], transfer_stream_));
        HIP_CHECK(hipStreamWaitEvent(compute_stream_, ev_h2d_done_[buf], 0));
        // Straight into the source ring: both fields of the frame share this entry
        kernels::launch_unpack_to_float(d_raw_in_[buf], src_frame_of(next_field_in_), fmt_, compute_stream_,
                                        border_pad_y_);
        HIP_CHECK(hipEventRecord(ev_unpack_done_[buf], compute_stream_));
        // The caller may reuse its frame memory on return
        HIP_CHECK(hipEventSynchronize(ev_h2d_done_[buf]));
    }

    const int first_parity  = (fmt_.order == FieldOrder::BFF) ? 1 : 0;
    const int second_parity = first_parity ^ 1;

    run_stage_a(next_field_in_, first_parity);
    next_field_in_++;
    advance_pipeline(next_field_in_ - 1, false, &on_output);

    run_stage_a(next_field_in_, second_parity);
    next_field_in_++;
    advance_pipeline(next_field_in_ - 1, false, &on_output);
}

void QtgmcPipeline::drain_d2h_slot(int buf, const OutputCallback* on_output) {
    if (!d2h_pending_[buf]) return;
    HIP_CHECK(hipEventSynchronize(ev_d2h_done_[buf]));
    d2h_pending_[buf] = false;
    int64_t fidx = d2h_field_idx_[buf];
    d2h_field_idx_[buf] = -1;
    if (on_output && *on_output) {
        (*on_output)(h_out_[buf], fidx);
    }
}

void QtgmcPipeline::flush(const OutputCallback& on_output) {
    if (flushed_) return;
    if (next_field_in_ == 0) {
        flushed_ = true;
        return;
    }
    DeviceGuard device_guard(device_id_);
    advance_pipeline(next_field_in_ - 1, true, &on_output);
    // Drain any in-flight async D2H output frames in chronological field order
    if (d2h_pending_[0] && d2h_pending_[1]) {
        int first  = (d2h_field_idx_[0] < d2h_field_idx_[1]) ? 0 : 1;
        int second = first ^ 1;
        drain_d2h_slot(first, &on_output);
        drain_d2h_slot(second, &on_output);
    } else if (d2h_pending_[0]) {
        drain_d2h_slot(0, &on_output);
    } else if (d2h_pending_[1]) {
        drain_d2h_slot(1, &on_output);
    }
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    HIP_CHECK(hipStreamSynchronize(transfer_stream_));
    flushed_ = true;
}

// Lightweight restart without reallocation. Correct because no stage ever reads a ring / sub-ring
// slot before writing it for the current field (a freshly constructed pipeline starts from
// uninitialized VRAM and is still deterministic), so stale contents are equivalent to
// uninitialized ones; per-launch device counters (TR0 SADs, SCD bad blocks, NNEDI3 worklist)
// are cleared by every launch.
void QtgmcPipeline::reset() {
    DeviceGuard device_guard(device_id_);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    HIP_CHECK(hipStreamSynchronize(transfer_stream_));

    // Undelivered outputs are dropped; ev_unpack_done_ / ev_h2d_done_ are complete after the syncs
    d2h_pending_[0]   = d2h_pending_[1]   = false;
    d2h_field_idx_[0] = d2h_field_idx_[1] = -1;
    io_buf_idx_ = 0;
    out_seq_    = 0;

    next_field_in_ = next_stage_b_ = next_stage_c1_ = next_stage_c_ = 0;
    next_sm1_ = next_sm2_ = next_sm3_ = next_stage_d_ = 0;

    for (auto& s : ring_) {
        s.field_idx      = -1;
        s.parity         = 0;
        s.stage_a_done   = false;
        s.stage_b_done   = false;
        s.stage_c1_done  = false;
        s.edi_clean_done = false;
        s.stage_c_done   = false;
    }
    // Stale tags could otherwise satisfy a read of the same field index after the restart
    for (SmRing* r : {&sm_m1_, &sm_m2_, &sm_m3_}) {
        std::fill(r->tags.begin(), r->tags.end(), int64_t{-1});
    }

    flushed_ = false;
}

void QtgmcPipeline::advance_pipeline(int64_t max_valid_field, bool flushing,
                                     const OutputCallback* on_output) {
    if (params_.source_match > 0) {
        advance_pipeline_sm(max_valid_field, flushing, on_output);
        return;
    }
    const int b_lookahead = stage_b_lookahead();
    const bool need_mc_clean = (params_.noise_process == 1 && params_.denoise_mc);

    bool progress = true;
    while (progress) {
        progress = false;

        while (next_stage_b_ < next_field_in_ &&
               (flushing || max_valid_field >= next_stage_b_ + b_lookahead)) {
            run_stage_b(next_stage_b_, max_valid_field);
            next_stage_b_++;
            progress = true;
        }

        if (need_mc_clean) {
            while (next_stage_c1_ < next_stage_b_ &&
                   (flushing || (next_stage_b_ - 1) >= next_stage_c1_ + params_.max_tr)) {
                run_stage_c1(next_stage_c1_, max_valid_field);
                next_stage_c1_++;
                progress = true;
            }

            while (next_stage_c_ < next_stage_c1_ &&
                   (flushing || (next_stage_c1_ - 1) >= next_stage_c_ + params_.max_tr)) {
                run_stage_c(next_stage_c_, max_valid_field);
                next_stage_c_++;
                progress = true;
            }
        } else {
            while (next_stage_c_ < next_stage_b_ &&
                   (flushing || (next_stage_b_ - 1) >= next_stage_c_ + params_.max_tr)) {
                run_stage_c(next_stage_c_, max_valid_field);
                next_stage_c_++;
                progress = true;
            }
        }

        while (next_stage_d_ < next_stage_c_ &&
               (flushing || (next_stage_c_ - 1) >= next_stage_d_ + params_.tr2)) {
            run_stage_d(next_stage_d_, max_valid_field, on_output);
            next_stage_d_++;
            progress = true;
        }
    }
}

// SourceMatch > 0 scheduler. Each stage of field n waits until its producer cursor has passed
// min(n + lookahead, last_field) (last_field = the final field while flushing, unbounded otherwise):
//   B(n):     next_field_in_ - 1 >= n + b_lookahead
//   C1(n):    next_stage_b_  - 1 >= n + max_tr                      (NoiseProcess=1 + DenoiseMC)
//   C_TR1(n): next_stage_c1_ / next_stage_b_ - 1 >= n + max_tr  &&  backpressure (T1)
//   S1(n):    next_stage_c_  - 1 >= n + L1                          (L1 = MatchTR1 = TR1)
//   S2(n):    next_sm1_      - 1 >= n + L2   (SM >= 2 && MatchTR2 > 0, L2 = MatchTR2)
//   S3(n):    next_sm2_      - 1 >= n + L3   (SM == 3 && MatchTR2 > 0, L3 = MatchTR2)
//   D(n):     c_final_cursor() - 1 >= n + tr2
// T1 backpressure: a producer writing field n into a sub-ring of size L + L + 2 overwrites the
// slot of field n - size, while its consumer still needs fields >= next_consumer - L, so the
// producer may only run while n - next_consumer < size - L (= L + 2):
//   C_TR1 -> sm_m1_ -> S1,  S1 -> sm_m2_ -> S2,  S2 -> sm_m3_ -> S3.
// While flushing every stage advances at most one field per round (lockstep), so no producer
// races ahead of its consumer through the end-of-stream clamps.
void QtgmcPipeline::advance_pipeline_sm(int64_t max_valid_field, bool flushing,
                                        const OutputCallback* on_output) {
    const int  b_lookahead   = stage_b_lookahead();
    const bool need_mc_clean = (params_.noise_process == 1 && params_.denoise_mc);
    const int  L1            = sm_lookahead1();
    const int  L2            = sm_lookahead2();
    const int  L3            = sm_lookahead3();
    const bool use_s2        = (params_.source_match >= 2 && params_.match_tr2 > 0);
    const bool use_s3        = (params_.source_match == 3 && params_.match_tr2 > 0);
    const int64_t m1_lead    = static_cast<int64_t>(sm_m1_.size) - L1;   // = L1 + 2
    const int64_t m2_lead    = static_cast<int64_t>(sm_m2_.size) - L2;   // = L2 + 2 (S2 active)
    const int64_t m3_lead    = static_cast<int64_t>(sm_m3_.size) - L3;   // = L3 + 2 (S3 active)
    const int64_t last_field = flushing ? max_valid_field : std::numeric_limits<int64_t>::max();
    const int64_t max_steps  = flushing ? 1 : std::numeric_limits<int64_t>::max();

    // producer cursor (one past its last finished field) covers field n plus its lookahead
    auto ready = [&](int64_t producer, int64_t n, int lookahead) {
        return producer - 1 >= std::min(n + lookahead, last_field);
    };

    bool progress = true;
    while (progress) {
        progress = false;

        for (int64_t k = 0; k < max_steps && next_stage_b_ < next_field_in_ &&
                            ready(next_field_in_, next_stage_b_, b_lookahead); ++k) {
            run_stage_b(next_stage_b_, max_valid_field);
            next_stage_b_++;
            progress = true;
        }

        if (need_mc_clean) {
            for (int64_t k = 0; k < max_steps && next_stage_c1_ < next_stage_b_ &&
                                ready(next_stage_b_, next_stage_c1_, params_.max_tr); ++k) {
                run_stage_c1(next_stage_c1_, max_valid_field);
                next_stage_c1_++;
                progress = true;
            }
        }

        const int64_t c_producer = need_mc_clean ? next_stage_c1_ : next_stage_b_;
        for (int64_t k = 0; k < max_steps && next_stage_c_ < c_producer &&
                            ready(c_producer, next_stage_c_, params_.max_tr) &&
                            (next_stage_c_ - next_sm1_) < m1_lead; ++k) {
            run_stage_c(next_stage_c_, max_valid_field);
            next_stage_c_++;
            progress = true;
        }

        for (int64_t k = 0; k < max_steps && next_sm1_ < next_stage_c_ &&
                            ready(next_stage_c_, next_sm1_, L1) &&
                            (!use_s2 || (next_sm1_ - next_sm2_) < m2_lead); ++k) {
            run_stage_sm1(next_sm1_, max_valid_field);
            next_sm1_++;
            progress = true;
        }

        if (use_s2) {
            for (int64_t k = 0; k < max_steps && next_sm2_ < next_sm1_ &&
                                ready(next_sm1_, next_sm2_, L2) &&
                                (!use_s3 || (next_sm2_ - next_sm3_) < m3_lead); ++k) {
                run_stage_sm2(next_sm2_, max_valid_field);
                next_sm2_++;
                progress = true;
            }
        }

        if (use_s3) {
            for (int64_t k = 0; k < max_steps && next_sm3_ < next_sm2_ &&
                                ready(next_sm2_, next_sm3_, L3); ++k) {
                run_stage_sm3(next_sm3_, max_valid_field);
                next_sm3_++;
                progress = true;
            }
        }

        const int64_t d_producer = c_final_cursor();
        for (int64_t k = 0; k < max_steps && next_stage_d_ < d_producer &&
                            ready(d_producer, next_stage_d_, params_.tr2); ++k) {
            run_stage_d(next_stage_d_, max_valid_field, on_output);
            next_stage_d_++;
            progress = true;
        }
    }
}

// ============================================================================
// Stage A: Compute Bob + spatial EDI (when single-field)
// ============================================================================
void QtgmcPipeline::run_stage_a(int64_t field_idx, int parity) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    slot.field_idx      = field_idx;
    slot.parity         = parity;
    slot.stage_a_done   = false;
    slot.stage_b_done   = false;
    slot.stage_c1_done  = false;
    slot.edi_clean_done = false;
    slot.stage_c_done   = false;

    GpuTimer t(compute_stream_, profiling_, stats_.ms_spatial_edi);

    const GpuFrame& src_interlaced = src_frame_of(field_idx);

    for (int p = 0; p < 3; ++p) {
        kernels::launch_bob_catmull_rom(src_interlaced.planes[p], slot.bobbed.planes[p],
                                        parity, compute_stream_);

        if (params_.edi_mode == EdiMode::Bob) {
            kernels::launch_copy_plane(slot.bobbed.planes[p], slot.edi.planes[p], compute_stream_);
        } else if (params_.edi_mode == EdiMode::EDI || params_.edi_mode == EdiMode::BwdifEdi) {
            int max_angle = (p == 0) ? 7 : 4;
            kernels::launch_edi_directional(src_interlaced.planes[p], slot.edi.planes[p],
                                            parity, max_angle, compute_stream_);
        } else if (params_.edi_mode == EdiMode::NNEDI3 || params_.edi_mode == EdiMode::BwdifNnedi3) {
            kernels::launch_nnedi3(src_interlaced.planes[p], slot.edi.planes[p],
                                   parity, *nnedi3_main_, nnedi3_ws_, compute_stream_);
        }
    }

    QTGMC_CHECK_KERNEL();
    slot.stage_a_done = true;
}

// ============================================================================
// Helper: GPU 3D Noise Processing (FFT3D / DFTTest / NLMeans + StabilizeNoise)
// ============================================================================
void QtgmcPipeline::run_field_denoise(int64_t field_idx, int64_t total_fields, bool use_mc) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    GpuTimer t(compute_stream_, profiling_, stats_.ms_denoise);

    const int max_planes = params_.chroma_noise ? 3 : 1;
    const int n_frames   = 1 + 2 * params_.noise_tr; // 1, 3, or 5

    // Temporal neighbors of the denoise window:
    //  - use_mc (Stage C1/C): every neighbor in [n - max_tr, n + max_tr] has finished Stage B,
    //    so its final edi is always available and is motion-compensated onto the center.
    //  - !use_mc with a 4-field EDI (BWDIF/Yadif/RepYadif/BWDIF+*): Stage B of n+1/n+2 has NOT
    //    run yet (their edi is still empty/stale), while n-1/n-2 are done. Instead of mixing
    //    edi (past) with bob (future) asymmetrically, ALL neighbors deliberately use slot.bobbed,
    //    matching AVS QTGMC's non-MC noiseWindow = sh_Bob design (zero extra ring/VRAM).
    //    The center frame stays slot.edi (stack[0]).
    //  - !use_mc with a single-field EDI: edi is produced in Stage A, so it is ready for all.
    const bool neighbors_use_bob = !use_mc && edi_needs_neighbors(params_.edi_mode);
    auto get_edi_or_bob = [&](int64_t idx, int p) -> const GpuPlane& {
        const FieldSlot& ns = ring_[static_cast<size_t>(slot_of(clamp_field_idx(idx, total_fields)))];
        if (neighbors_use_bob) {
            return ns.bobbed.planes[p];
        }
        // Defensive only (max_tr >= noise_tr guarantees Stage B is done for MC neighbors)
        if (use_mc && edi_needs_neighbors(params_.edi_mode) && !ns.stage_b_done) {
            return ns.bobbed.planes[p];
        }
        return ns.edi.planes[p];
    };

    for (int p = 0; p < 3; ++p) {
        if (p >= max_planes) {
            // Untouched chroma plane when !chroma_noise
            if (params_.noise_process == 1) {
                kernels::launch_copy_plane(slot.edi.planes[p], slot.edi_clean.planes[p], compute_stream_);
            }
            HIP_CHECK(hipMemsetAsync(slot.noise_raw.planes[p].ptr, 0,
                                     static_cast<size_t>(slot.noise_raw.planes[p].stride) *
                                         slot.noise_raw.planes[p].height * sizeof(float),
                                     compute_stream_));
            if (params_.stabilize_noise && slot.noise_final.planes[p].valid()) {
                HIP_CHECK(hipMemsetAsync(slot.noise_final.planes[p].ptr, 0,
                                         static_cast<size_t>(slot.noise_final.planes[p].stride) *
                                             slot.noise_final.planes[p].height * sizeof(float),
                                         compute_stream_));
            }
            continue;
        }

        // Build temporal stack with center frame ALWAYS at index 0:
        //   T=1: [f(0)]
        //   T=3: [f(0), f(+1), f(-1)]
        //   T=5: [f(0), f(+1), f(+2), f(-2), f(-1)]
        const GpuPlane* stack[5];
        stack[0] = &slot.edi.planes[p];

        if (params_.noise_tr >= 1) {
            float csx = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_x()));
            float csy = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_y()));

            if (use_mc) {
                const GpuPlane& fp1 = get_edi_or_bob(field_idx + 1, p);
                const GpuPlane& fm1 = get_edi_or_bob(field_idx - 1, p);
                kernels::launch_mcompensate(slot.edi.planes[p], fp1, slot.f_vec[0], params_.th_scd2,
                                            csx, csy, dn_mc_frames_[0].planes[p], compute_stream_);
                kernels::launch_mcompensate(slot.edi.planes[p], fm1, slot.b_vec[0], params_.th_scd2,
                                            csx, csy, dn_mc_frames_[1].planes[p], compute_stream_);
                if (params_.noise_tr == 1) {
                    stack[1] = &dn_mc_frames_[0].planes[p];
                    stack[2] = &dn_mc_frames_[1].planes[p];
                } else {
                    const GpuPlane& fp2 = get_edi_or_bob(field_idx + 2, p);
                    const GpuPlane& fm2 = get_edi_or_bob(field_idx - 2, p);
                    kernels::launch_mcompensate(slot.edi.planes[p], fp2, slot.f_vec[1], params_.th_scd2,
                                                csx, csy, dn_mc_frames_[2].planes[p], compute_stream_);
                    kernels::launch_mcompensate(slot.edi.planes[p], fm2, slot.b_vec[1], params_.th_scd2,
                                                csx, csy, dn_mc_frames_[3].planes[p], compute_stream_);
                    stack[1] = &dn_mc_frames_[0].planes[p]; // +1
                    stack[2] = &dn_mc_frames_[2].planes[p]; // +2
                    stack[3] = &dn_mc_frames_[3].planes[p]; // -2
                    stack[4] = &dn_mc_frames_[1].planes[p]; // -1
                }
            } else {
                if (params_.noise_tr == 1) {
                    stack[1] = &get_edi_or_bob(field_idx + 1, p);
                    stack[2] = &get_edi_or_bob(field_idx - 1, p);
                } else {
                    stack[1] = &get_edi_or_bob(field_idx + 1, p);
                    stack[2] = &get_edi_or_bob(field_idx + 2, p);
                    stack[3] = &get_edi_or_bob(field_idx - 2, p);
                    stack[4] = &get_edi_or_bob(field_idx - 1, p);
                }
            }
        }

        GpuPlane& denoised_dst = (params_.noise_process == 1) ? slot.edi_clean.planes[p]
                                                              : dn_out_.planes[p];

        if (params_.denoiser == Denoiser::NLMeans) {
            kernels::launch_denoise_nlmeans(stack, n_frames, params_.sigma,
                                            denoised_dst, compute_stream_);
        } else {
            bool is_dfttest = (params_.denoiser == Denoiser::DFTTest);
            kernels::launch_denoise_fft3d(stack, n_frames, params_.sigma, is_dfttest,
                                          denoised_dst, compute_stream_);
        }

        // Extract raw noise = orig_edi - denoised (centered at 0.0)
        kernels::launch_sub_diff(slot.edi.planes[p], denoised_dst,
                                 slot.noise_raw.planes[p], compute_stream_);
    }

    QTGMC_CHECK_KERNEL();
    if (params_.noise_process == 1) {
        slot.edi_clean_done = true;
    }
}

// ============================================================================
// Stage B: 3-field EDI (if BWDIF/Yadif) + TR0 + Rep0 + SrchClipPP + Pyramids
//          + Non-MC Noise Processing (when noise_process > 0 && !denoise_mc)
// ============================================================================
void QtgmcPipeline::run_stage_b(int64_t field_idx, int64_t max_valid_field) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const int64_t total_fields = max_valid_field + 1;

    // 1. If EdiMode is BWDIF, BWDIF+NNEDI3, BWDIF+EDI, Yadif or RepYadif, compute edi[k] now that k-2..k+2 exist
    if (edi_needs_neighbors(params_.edi_mode)) {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_spatial_edi);
        const GpuFrame& prev2_src = src_frame_of(clamp_field_idx(field_idx - 2, total_fields));
        const GpuFrame& prev1_src = src_frame_of(clamp_field_idx(field_idx - 1, total_fields));
        const GpuFrame& curr_src  = src_frame_of(field_idx);
        const GpuFrame& next1_src = src_frame_of(clamp_field_idx(field_idx + 1, total_fields));
        const GpuFrame& next2_src = src_frame_of(clamp_field_idx(field_idx + 2, total_fields));

        const bool is_hybrid = (params_.edi_mode == EdiMode::BwdifNnedi3 ||
                                params_.edi_mode == EdiMode::BwdifEdi);
        for (int p = 0; p < 3; ++p) {
            if (params_.edi_mode == EdiMode::BWDIF) {
                kernels::launch_bwdif(prev2_src.planes[p],
                                      prev1_src.planes[p],
                                      curr_src.planes[p],
                                      next1_src.planes[p],
                                      next2_src.planes[p],
                                      slot.edi.planes[p], slot.parity, compute_stream_, nullptr);
            } else if (is_hybrid) {
                // Stage A already placed GPU NNEDI3 (or EDI) spatial estimate in slot.edi
                kernels::launch_bwdif(prev2_src.planes[p],
                                      prev1_src.planes[p],
                                      curr_src.planes[p],
                                      next1_src.planes[p],
                                      next2_src.planes[p],
                                      scratch_a_.planes[p], slot.parity, compute_stream_,
                                      &slot.edi.planes[p]);
                std::swap(scratch_a_.planes[p], slot.edi.planes[p]);   // same geometry (proc_fmt_)
            } else {
                // Yadif / RepYadif. RepYadif = Repair(Yadifmod2(mode=3), sh_Bob, 2, 0) (QTGMC.avsi:1069):
                // Repair mode 2 on luma only, chroma mode 0 = untouched Yadif chroma.
                const bool is_rep_yadif = (params_.edi_mode == EdiMode::RepYadif);
                kernels::launch_yadif(prev2_src.planes[p],
                                      prev1_src.planes[p],
                                      curr_src.planes[p],
                                      next1_src.planes[p],
                                      next2_src.planes[p],
                                      &slot.bobbed.planes[p],
                                      slot.edi.planes[p], slot.parity,
                                      is_rep_yadif && (p == 0), compute_stream_);
            }
        }
    }

    // 2. Build srchClip (TR0 -> Rep0 -> SrchClipPP) + shared Gaussian Pyramid(s)
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_prefilter_pyr);
        const bool need_nopp = slot.srch_nopp.planes[0].valid();
        const int max_planes = params_.chroma_motion ? 3 : 1;

        // TR0 window over bobbed fields: TR0=1: [-1, 0, +1]; TR0=2: [-2, -1, 0, +1, +2]
        auto build_tr0_window = [&](int p, const GpuPlane** win) {
            if (params_.tr0 <= 0) {
                win[0] = &slot.bobbed.planes[p];
                return;
            }
            for (int d = -params_.tr0; d <= params_.tr0; ++d) {
                int64_t ni = clamp_field_idx(field_idx + d, total_fields);
                win[d + params_.tr0] = &ring_[static_cast<size_t>(slot_of(ni))].bobbed.planes[p];
            }
        };

        // Frame-level TR0 scene-change SADs on luma (once per field, consumed on-GPU by all planes)
        constexpr float kTr0SceneThresh = 28.0f; // TemporalSoften(.., 28, 2) / scenechange=28/255
        const long long luma_pixels =
            static_cast<long long>(slot.bobbed.planes[0].width) * slot.bobbed.planes[0].height;
        if (params_.tr0 > 0) {
            const GpuPlane* win_y[5];
            build_tr0_window(0, win_y);
            kernels::launch_tr0_frame_sad(win_y, params_.tr0, d_tr0_sad_, compute_stream_);
        }

        for (int p = 0; p < max_planes; ++p) {
            const GpuPlane* win[5];
            build_tr0_window(p, win);
            kernels::launch_binomial_temporal_smooth(win, params_.tr0, scratch_a_.planes[p],
                                                     d_tr0_sad_, luma_pixels, kTr0SceneThresh,
                                                     compute_stream_);

            const GpuPlane* repair0 = &scratch_a_.planes[p];
            bool do_rep0 = (params_.rep0 > 0) && (p == 0 || (params_.rep_chroma && params_.chroma_motion));
            if (do_rep0) {
                kernels::launch_keep_only_bob_shimmer_fixes(scratch_a_.planes[p], slot.bobbed.planes[p],
                                                            scratch_b_.planes[p],
                                                            scratch_c_.planes[p], scratch_d_.planes[p],
                                                            params_.rep0, compute_stream_, fmt_.step_8bit());
                repair0 = &scratch_b_.planes[p];
            }

            // DitherLumaRebuild(chroma=ChromaMotion): TV->PC chroma expansion on searched chroma planes
            // (launcher applies it only when the rebuild is active, i.e. luma_str != 1, and tv_range)
            const bool chroma_expand = (p > 0) && params_.chroma_motion && tv_range_;

            // Save SrchClipPP=0 (repair0 + optional DitherLumaRebuild) for M_QTGMC NoPP branches
            if (need_nopp) {
                kernels::launch_srch_clip_pp(*repair0, slot.bobbed.planes[p],
                                             slot.srch_nopp.planes[p], scratch_c_.planes[p],
                                             0, params_.luma_str, params_.luma_amp, (p == 0),
                                             compute_stream_, tv_range_, chroma_expand,
                                             fmt_.neutral_level());
            }

            kernels::launch_srch_clip_pp(*repair0, slot.bobbed.planes[p],
                                         slot.srch_clip.planes[p], scratch_c_.planes[p],
                                         params_.srch_clip_pp, params_.luma_str, params_.luma_amp,
                                         (p == 0), compute_stream_, tv_range_, chroma_expand,
                                         fmt_.neutral_level());
        }

        kernels::launch_build_pyramid(slot.srch_clip.planes[0], slot.pyramid,
                                      scratch_a_.planes[0], scratch_b_.planes[0], compute_stream_);
        if (need_nopp) {
            kernels::launch_build_pyramid(slot.srch_nopp.planes[0], slot.pyramid_nopp,
                                          scratch_a_.planes[0], scratch_b_.planes[0], compute_stream_);
        }
    }

    // 3. Non-MC Denoising runs right here in Stage B so edi_clean is ready for ALL neighbors in Stage C!
    if (params_.noise_process > 0 && !params_.denoise_mc) {
        run_field_denoise(field_idx, total_fields, false);
    }

    QTGMC_CHECK_KERNEL();
    slot.stage_b_done = true;
}

// ============================================================================
// Helper: Stage C core (tMin/tMax + TR1 MDegrain + Rep1) -> repair1_out
// ============================================================================
void QtgmcPipeline::run_c_tr1_core(int64_t field_idx, int64_t total_fields,
                                   const MotionField* b_vecs, const MotionField* f_vecs,
                                   bool write_slot_minmax, GpuFrame& repair1_out) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const bool temporal_sl = (params_.slmode == 2 || params_.slmode == 4);
    GpuFrame& tmin_dst = write_slot_minmax ? slot.t_min : fusion_tmin_;
    GpuFrame& tmax_dst = write_slot_minmax ? slot.t_max : fusion_tmax_;

    require_edi_clean(slot);
    const GpuFrame& curr_edi = active_edi_for(slot);

    for (int p = 0; p < 3; ++p) {
        float csx = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_x()));
        float csy = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_y()));

        const GpuPlane* b_refs[MAX_MV_RADIUS];
        const GpuPlane* f_refs[MAX_MV_RADIUS];
        const MotionField* b_mvs[MAX_MV_RADIUS];
        const MotionField* f_mvs[MAX_MV_RADIUS];
        for (int r = 0; r < params_.max_tr; ++r) {
            int64_t bi = clamp_field_idx(field_idx - (r + 1), total_fields);
            int64_t fi = clamp_field_idx(field_idx + (r + 1), total_fields);
            const FieldSlot& bs_slot = ring_[static_cast<size_t>(slot_of(bi))];
            const FieldSlot& fs_slot = ring_[static_cast<size_t>(slot_of(fi))];
            b_refs[r] = &active_edi_for(bs_slot).planes[p];
            f_refs[r] = &active_edi_for(fs_slot).planes[p];
            b_mvs[r]  = &b_vecs[r];
            f_mvs[r]  = &f_vecs[r];
        }

        // Temporal Min/Max (tMin, tMax) for SLMode 2/4
        if (temporal_sl) {
            const GpuPlane* mm_refs[4];
            const MotionField* mm_mvs[4];
            int mm_cnt = 2;
            mm_refs[0] = b_refs[0]; mm_mvs[0] = b_mvs[0];
            mm_refs[1] = f_refs[0]; mm_mvs[1] = f_mvs[0];
            if (params_.slrad > 1 && params_.max_tr >= 3) {
                mm_refs[2] = b_refs[2]; mm_mvs[2] = b_mvs[2];
                mm_refs[3] = f_refs[2]; mm_mvs[3] = f_mvs[2];
                mm_cnt = 4;
            }
            kernels::launch_temporal_minmax(curr_edi.planes[p], mm_refs, mm_mvs, mm_cnt,
                                            params_.th_scd2, csx, csy,
                                            tmin_dst.planes[p], tmax_dst.planes[p],
                                            compute_stream_);
        }

        // TR1 motion-compensated binomial smooth, then Rep1 -> repair1_out. A disabled step hands its
        // input to the next one instead of copying it.
        const bool do_rep1 = params_.rep1 > 0 && (p == 0 || params_.rep_chroma);
        const GpuPlane* tr1 = &curr_edi.planes[p];
        if (params_.tr1 > 0) {
            GpuPlane& tr1_dst = do_rep1 ? scratch_a_.planes[p] : repair1_out.planes[p];
            kernels::launch_mdegrain(curr_edi.planes[p],
                                     b_refs, b_mvs, f_refs, f_mvs,
                                     params_.tr1, params_.eff_th_sad1(), params_.th_scd2,
                                     true, csx, csy, tr1_dst, compute_stream_);
            tr1 = &tr1_dst;
        }
        if (do_rep1) {
            kernels::launch_keep_only_bob_shimmer_fixes(*tr1, curr_edi.planes[p],
                                                        repair1_out.planes[p],
                                                        scratch_c_.planes[p], scratch_d_.planes[p],
                                                        params_.rep1, compute_stream_, fmt_.step_8bit());
        } else if (tr1 != &repair1_out.planes[p]) {
            kernels::launch_copy_plane(*tr1, repair1_out.planes[p], compute_stream_);
        }
    }
}

// ============================================================================
// Helper: Stage C post chain (Lossless=2 + Resharpen + SVThin + BackBlend + SL1)
//         match_in -> dst_pre_tr2
//         match_in may be scratch_b_ but not scratch_a_ / _c_ / _d_; disabled steps are skipped, not
//         copied, and dst_pre_tr2 is written by the last step only.
// ============================================================================
void QtgmcPipeline::run_c_post_chain(int64_t field_idx, const GpuFrame& match_in,
                                     GpuFrame& dst_pre_tr2, bool slot_minmax) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const GpuFrame& tmin_src = slot_minmax ? slot.t_min : fusion_tmin_;
    const GpuFrame& tmax_src = slot_minmax ? slot.t_max : fusion_tmax_;

    // H1: with NoiseProcess=1 the whole pipeline works on the denoised clip, so SourceMatch and
    // Lossless=2 must take their "source" lines from edi_clean (whose known-parity rows are the
    // denoised source lines) instead of the raw noisy field, or they re-inject the noise.
    // The SM/Lossless kernels only read known-parity rows of this reference.
    require_edi_clean(slot);
    const GpuFrame& curr_edi = active_edi_for(slot);
    const GpuFrame& src_ref  = (params_.noise_process == 1) ? curr_edi : src_frame_of(field_idx);

    for (int p = 0; p < 3; ++p) {
        const bool do_ll2     = (params_.lossless == 2);
        const bool do_sharp   = (params_.smode > 0 && params_.sharp_adj != 0.0f);
        const bool do_svthin  = (p == 0 && params_.sv_thin > 0.0f);
        const bool do_bblend1 = (p == 0 && (params_.sbb == 1 || params_.sbb == 3));
        const bool do_sl      = (params_.slmode == 1 || params_.slmode == 2);
        const bool do_bblend2 = (p == 0 && params_.sbb >= 2);
        int steps_left = int{do_sharp} + int{do_svthin} + int{do_bblend1} + int{do_sl} + int{do_bblend2};

        // "lossed1" stays readable for SVThin and both BackBlends; the other steps ping-pong
        // between the two free scratch planes
        const GpuPlane* lossed1 = &match_in.planes[p];
        if (do_ll2) {
            kernels::launch_make_lossless(*lossed1, src_ref.planes[p],
                                          scratch_c_.planes[p], scratch_d_.planes[p],
                                          slot.parity, compute_stream_);
            lossed1 = &scratch_c_.planes[p];
        }
        GpuPlane* work[2] = { &scratch_a_.planes[p], do_ll2 ? &scratch_b_.planes[p] : &scratch_c_.planes[p] };
        const GpuPlane* cur = lossed1;
        auto next_dst = [&]() -> GpuPlane& {
            if (--steps_left == 0) return dst_pre_tr2.planes[p];
            std::swap(work[0], work[1]);
            return *work[1];
        };

        if (do_sharp) {
            GpuPlane& out = next_dst();
            kernels::launch_resharpen(*cur, out, params_.smode, params_.sharp_adj, params_.precise,
                                      compute_stream_);
            cur = &out;
        }

        // Optional SVThin (QTGMC vertical thinning on luma, qtgmc.py lines 1022-1037)
        if (do_svthin) {
            GpuPlane& out = next_dst();
            kernels::launch_svthin(*lossed1, *cur, out, scratch_d_.planes[p],
                                   params_.sv_thin, compute_stream_);
            cur = &out;
        }

        // BackBlend 1 (Sbb == 1 or 3, luma only)
        if (do_bblend1) {
            GpuPlane& out = next_dst();
            kernels::launch_backblend(*cur, *lossed1, out, scratch_d_.planes[p], compute_stream_);
            cur = &out;
        }

        // Sharpness Limiting 1 (SLMode 1 spatial, 2 temporal)
        if (do_sl) {
            GpuPlane& out = next_dst();
            if (params_.slmode == 1) {
                kernels::launch_sharp_limit_spatial(*cur, curr_edi.planes[p], out, params_.slrad,
                                                    compute_stream_);
            } else {
                kernels::launch_sharp_limit_temporal(*cur, tmin_src.planes[p], tmax_src.planes[p],
                                                     out, params_.sovs, compute_stream_);
            }
            cur = &out;
        }

        // BackBlend 2 (Sbb == 2 or 3, luma only)
        if (do_bblend2) {
            GpuPlane& out = next_dst();
            kernels::launch_backblend(*cur, *lossed1, out, scratch_d_.planes[p], compute_stream_);
            cur = &out;
        }

        if (cur != &dst_pre_tr2.planes[p]) {
            kernels::launch_copy_plane(*cur, dst_pre_tr2.planes[p], compute_stream_);
        }
    }
}

// ============================================================================
// Helper: SourceMatch spatial interpolation (QTGMC_Interpolate for MatchEdi / MatchEdi2, D2=(a))
// ============================================================================
void QtgmcPipeline::run_sm_interpolate(EdiMode mode, const Nnedi3GpuWeights* weights,
                                       const GpuFrame& src, GpuFrame& dst, int parity,
                                       hipStream_t stream) {
    for (int p = 0; p < 3; ++p) {
        switch (mode) {
            case EdiMode::NNEDI3:
            case EdiMode::BwdifNnedi3:
                if (weights && weights->loaded) {
                    kernels::launch_nnedi3(src.planes[p], dst.planes[p], parity, *weights,
                                           nnedi3_ws_, stream);
                } else {
                    kernels::launch_edi_directional(src.planes[p], dst.planes[p], parity,
                                                    (p == 0) ? 7 : 4, stream);
                }
                break;
            case EdiMode::Bob:
                kernels::launch_bob_catmull_rom(src.planes[p], dst.planes[p], parity, stream);
                break;
            case EdiMode::EDI:
            case EdiMode::BwdifEdi:
            case EdiMode::BWDIF:
            case EdiMode::Yadif:
            case EdiMode::RepYadif:
            default:
                kernels::launch_edi_directional(src.planes[p], dst.planes[p], parity,
                                                (p == 0) ? 7 : 4, stream);
                break;
        }
    }
}

// ============================================================================
// Helper: SourceMatch C_TR1 tail (QTGMC match1Update + match1Edi) -> sm_m1_[field_idx]
// repair1 (bobbed TR1 result) is in scratch_b_
// ============================================================================
void QtgmcPipeline::run_c_sm1_match_edi(int64_t field_idx) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    // H1: "Source" = denoised source lines (edi_clean) when NoiseProcess=1
    require_edi_clean(slot);
    const GpuFrame& src_ref = (params_.noise_process == 1) ? active_edi_for(slot)
                                                           : src_frame_of(field_idx);
    GpuFrame& m1_edi = sm_m1_.write_slot(field_idx);

    if (params_.tr1 == 0) {
        // B1: MatchTR1 == 0 -> match1Update = Source (no error adjustment at all)
        run_sm_interpolate(params_.match_edi, nnedi3_match1_, src_ref, m1_edi, slot.parity,
                           compute_stream_);
    } else {
        const float err_adj = QTGMCParams::sm_error_adjust(params_.tr1);
        for (int p = 0; p < 3; ++p) {
            kernels::launch_source_match_update(src_ref.planes[p], scratch_b_.planes[p],
                                                scratch_c_.planes[p], slot.parity, err_adj,
                                                compute_stream_);
        }
        run_sm_interpolate(params_.match_edi, nnedi3_match1_, scratch_c_, m1_edi, slot.parity,
                           compute_stream_);
    }
}

// ============================================================================
// Helper: GrainRestore on slot.pre_tr2 (before TR2)
// ============================================================================
void QtgmcPipeline::apply_grain_restore(FieldSlot& slot) {
    const int max_planes = params_.chroma_noise ? 3 : 1;
    const GpuFrame& n_src = active_noise_for(slot);
    for (int p = 0; p < max_planes; ++p) {
        kernels::launch_restore_noise(slot.pre_tr2.planes[p], n_src.planes[p],
                                      params_.grain_restore, slot.pre_tr2.planes[p],
                                      compute_stream_);
    }
}

// ============================================================================
// Helper: SourceMatch binomial MDegrain of a sub-ring (QTGMC match1 / match2 / match3):
//   dst = MDegrain(ring[n], ring[n - r], ring[n + r]) with the slot MVs of field n, radius tr
//   (tr == 0 copies ring[n]). All three SM MDegrains use ThSAD1 (x1.5 with ChromaMotion).
// ============================================================================
void QtgmcPipeline::run_sm_mdegrain(int64_t field_idx, int64_t total_fields, const SmRing& ring,
                                    int tr, GpuFrame& dst) {
    const FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const GpuFrame& curr = ring.read_slot(clamp_field_idx(field_idx, total_fields));

    if (tr == 0) {
        for (int p = 0; p < 3; ++p) {
            kernels::launch_copy_plane(curr.planes[p], dst.planes[p], compute_stream_);
        }
        return;
    }

    const GpuFrame* nb_b[MAX_MV_RADIUS];
    const GpuFrame* nb_f[MAX_MV_RADIUS];
    for (int r = 1; r <= tr; ++r) {
        nb_b[r - 1] = &ring.read_slot(clamp_field_idx(field_idx - r, total_fields));
        nb_f[r - 1] = &ring.read_slot(clamp_field_idx(field_idx + r, total_fields));
    }
    for (int p = 0; p < 3; ++p) {
        float csx = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_x()));
        float csy = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_y()));
        const GpuPlane* b_refs[MAX_MV_RADIUS];
        const GpuPlane* f_refs[MAX_MV_RADIUS];
        const MotionField* b_mvs[MAX_MV_RADIUS];
        const MotionField* f_mvs[MAX_MV_RADIUS];
        for (int r = 0; r < tr; ++r) {
            b_refs[r] = &nb_b[r]->planes[p];
            f_refs[r] = &nb_f[r]->planes[p];
            b_mvs[r]  = &slot.b_vec[r];
            f_mvs[r]  = &slot.f_vec[r];
        }
        kernels::launch_mdegrain(curr.planes[p], b_refs, b_mvs, f_refs, f_mvs,
                                 tr, params_.eff_th_sad1(), params_.th_scd2,
                                 true, csx, csy, dst.planes[p], compute_stream_);
    }
}

// ============================================================================
// Helper: last SourceMatch stage for SM >= 2 (T5):
//   scratch_b_ = AddDiff(match1Shp = slot.pre_tr2, diff) -> post chain -> slot.pre_tr2
//   -> GrainRestore. AddDiff reads pre_tr2 and writes scratch_b_ only; the post chain reads
//   scratch_b_ and writes pre_tr2 only as its last step, so the alias is never read stale.
// ============================================================================
void QtgmcPipeline::finish_sm_stage(int64_t field_idx, const GpuFrame& diff) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
        for (int p = 0; p < 3; ++p) {
            kernels::launch_add_diff_centered(slot.pre_tr2.planes[p], diff.planes[p],
                                              scratch_b_.planes[p], compute_stream_);
        }
        run_c_post_chain(field_idx, scratch_b_, slot.pre_tr2, true);
    }
    if (params_.noise_process > 0 && params_.grain_restore > 0.0f) {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_denoise);
        apply_grain_restore(slot);
    }
}

// ============================================================================
// Stage S1 (SourceMatch >= 1): match1 = binomial MDegrain over match1Edi(n - L1 .. n + L1)
//   (O-1: the neighbors are the neighbors' own match1Edi, QTGMC.avsi ApplySourceMatch)
//   SM1:      post chain + GrainRestore -> slot.pre_tr2
//   SM >= 2:  match1Shp -> slot.pre_tr2 (T5 alias), match2Diff = MakeDiff(Source, match1Shp)
//             (+128 centered) -> MatchEdi2 -> match2Edi (sm_m2_[n]; MatchTR2 == 0: final here)
// ============================================================================
void QtgmcPipeline::run_stage_sm1(int64_t field_idx, int64_t max_valid_field) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const int64_t total_fields = max_valid_field + 1;

    if (params_.source_match == 1) {
        {
            GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
            run_sm_mdegrain(field_idx, total_fields, sm_m1_, sm_lookahead1(), scratch_b_);   // match1
            run_c_post_chain(field_idx, scratch_b_, slot.pre_tr2, true);
        }
        // T5: GrainRestore runs in the last SourceMatch stage, right before Stage D reads pre_tr2
        if (params_.noise_process > 0 && params_.grain_restore > 0.0f) {
            GpuTimer t(compute_stream_, profiling_, stats_.ms_denoise);
            apply_grain_restore(slot);
        }
        QTGMC_CHECK_KERNEL();
        return;
    }

    // ---- SM >= 2 (QTGMC.avsi:1263-1297) ----
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
        run_sm_mdegrain(field_idx, total_fields, sm_m1_, sm_lookahead1(), scratch_b_);       // match1

        // match1Shp = match1 + (match1 - RG12(match1)) * MatchEnhance -> slot.pre_tr2 (T5 alias:
        // pre_tr2 is not read by Stage D before the last SM stage of this field has finished)
        for (int p = 0; p < 3; ++p) {
            if (params_.match_enhance > 0.0f) {
                kernels::launch_source_match_enhance(scratch_b_.planes[p], slot.pre_tr2.planes[p],
                                                     params_.match_enhance, compute_stream_);
            } else {
                kernels::launch_copy_plane(scratch_b_.planes[p], slot.pre_tr2.planes[p],
                                           compute_stream_);
            }
        }

        // H1: "Source" = denoised source lines (edi_clean) when NoiseProcess=1
        require_edi_clean(slot);
        const GpuFrame& src_ref = (params_.noise_process == 1) ? active_edi_for(slot)
                                                               : src_frame_of(field_idx);
        // match2Diff = MakeDiff(Source, match2Clip) (+128 centered, all planes); MatchEdi2 only
        // keeps the field's own parity rows of it, so match2Clip = match1Shp itself
        for (int p = 0; p < 3; ++p) {
            kernels::launch_make_diff_centered(src_ref.planes[p], slot.pre_tr2.planes[p],
                                               scratch_c_.planes[p], compute_stream_);
        }

        if (params_.match_tr2 > 0) {
            // match2Edi -> sm_m2_[n]; S2 (and S3) finish the chain
            run_sm_interpolate(params_.match_edi2, nnedi3_match2_, scratch_c_,
                               sm_m2_.write_slot(field_idx), slot.parity, compute_stream_);
            QTGMC_CHECK_KERNEL();
            return;
        }
        // MatchTR2 == 0 (QTGMC.avsi:1280-1297): match2 = match3Update = match3 = match2Edi
        run_sm_interpolate(params_.match_edi2, nnedi3_match2_, scratch_c_, scratch_d_,
                           slot.parity, compute_stream_);
    }
    finish_sm_stage(field_idx, scratch_d_);
    QTGMC_CHECK_KERNEL();
}

// ============================================================================
// Stage S2 (SourceMatch >= 2, MatchTR2 > 0): match2 = MDegrain(match2Edi(n - L2 .. n + L2))
//   SM2: AddDiff(match1Shp, match2) -> post chain -> GrainRestore -> slot.pre_tr2
//   SM3: match3Update = clamp(match2Edi * (a2 + 1) - match2 * a2) -> sm_m3_[n]
// ============================================================================
void QtgmcPipeline::run_stage_sm2(int64_t field_idx, int64_t max_valid_field) {
    const int64_t total_fields = max_valid_field + 1;
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
        run_sm_mdegrain(field_idx, total_fields, sm_m2_, sm_lookahead2(), scratch_a_);       // match2
        if (params_.source_match == 3) {
            const GpuFrame& m2_edi = sm_m2_.read_slot(clamp_field_idx(field_idx, total_fields));
            GpuFrame& m3_upd = sm_m3_.write_slot(field_idx);
            const float err_adj2 = QTGMCParams::sm_error_adjust(params_.match_tr2);
            for (int p = 0; p < 3; ++p) {
                kernels::launch_sm_extrapolate(m2_edi.planes[p], scratch_a_.planes[p], err_adj2,
                                               m3_upd.planes[p], compute_stream_);
            }
            QTGMC_CHECK_KERNEL();
            return;
        }
    }
    finish_sm_stage(field_idx, scratch_a_);
    QTGMC_CHECK_KERNEL();
}

// ============================================================================
// Stage S3 (SourceMatch == 3, MatchTR2 > 0): match3 = MDegrain(match3Update(n - L3 .. n + L3)),
//   AddDiff(match1Shp, match3) -> post chain -> GrainRestore -> slot.pre_tr2
// ============================================================================
void QtgmcPipeline::run_stage_sm3(int64_t field_idx, int64_t max_valid_field) {
    const int64_t total_fields = max_valid_field + 1;
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
        run_sm_mdegrain(field_idx, total_fields, sm_m3_, sm_lookahead3(), scratch_a_);       // match3
    }
    finish_sm_stage(field_idx, scratch_a_);
    QTGMC_CHECK_KERNEL();
}

// ============================================================================
// Helper: Primary Motion Estimation into slot.b_vec / slot.f_vec
// ============================================================================
void QtgmcPipeline::run_primary_me(int64_t field_idx, int64_t total_fields) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    GpuTimer t(compute_stream_, profiling_, stats_.ms_motion_est);

    QTGMCParams me_params = params_;
    kernels::MeWorkspace* ws_ptr = &me_ws_;
    if (params_.me_fusion != MeFusionPreset::Off) {
        const auto branches = get_fusion_branches(params_.me_fusion);
        const MeBranchSpec& br = branches[0];
        me_params.block_size  = br.block_size;
        me_params.overlap     = br.overlap;
        me_params.true_motion = br.true_motion;
        me_params.lambda      = (br.true_motion ? 1000.0f : 100.0f) *
                                static_cast<float>(br.block_size * br.block_size) / 64.0f;
        ws_ptr = &me_ws_bs16_;
    }

    for (int r = 1; r <= params_.max_tr; ++r) {
        int64_t bi = clamp_field_idx(field_idx - r, total_fields);
        int64_t fi = clamp_field_idx(field_idx + r, total_fields);
        const FieldSlot& bs_slot = ring_[static_cast<size_t>(slot_of(bi))];
        const FieldSlot& fs_slot = ring_[static_cast<size_t>(slot_of(fi))];

        const GpuPlane* cu = params_.chroma_motion ? &slot.srch_clip.planes[1] : nullptr;
        const GpuPlane* cv = params_.chroma_motion ? &slot.srch_clip.planes[2] : nullptr;
        const GpuPlane* bu = params_.chroma_motion ? &bs_slot.srch_clip.planes[1] : nullptr;
        const GpuPlane* bv = params_.chroma_motion ? &bs_slot.srch_clip.planes[2] : nullptr;
        const GpuPlane* fu = params_.chroma_motion ? &fs_slot.srch_clip.planes[1] : nullptr;
        const GpuPlane* fv = params_.chroma_motion ? &fs_slot.srch_clip.planes[2] : nullptr;

        if (use_refine_) {
            kernels::launch_motion_estimate(slot.srch_clip.planes[0], slot.pyramid,
                                            bs_slot.srch_clip.planes[0], bs_slot.pyramid,
                                            cu, bu, cv, bv,
                                            coarse_mv_tmp_, *ws_ptr, me_params, compute_stream_);
            kernels::launch_motion_recalculate(slot.srch_clip.planes[0], slot.pyramid,
                                               bs_slot.srch_clip.planes[0], bs_slot.pyramid,
                                               cu, bu, cv, bv,
                                               coarse_mv_tmp_, slot.b_vec[r - 1], me_params, compute_stream_);

            kernels::launch_motion_estimate(slot.srch_clip.planes[0], slot.pyramid,
                                            fs_slot.srch_clip.planes[0], fs_slot.pyramid,
                                            cu, fu, cv, fv,
                                            coarse_mv_tmp_, *ws_ptr, me_params, compute_stream_);
            kernels::launch_motion_recalculate(slot.srch_clip.planes[0], slot.pyramid,
                                               fs_slot.srch_clip.planes[0], fs_slot.pyramid,
                                               cu, fu, cv, fv,
                                               coarse_mv_tmp_, slot.f_vec[r - 1], me_params, compute_stream_);
        } else {
            kernels::launch_motion_estimate(slot.srch_clip.planes[0], slot.pyramid,
                                            bs_slot.srch_clip.planes[0], bs_slot.pyramid,
                                            cu, bu, cv, bv,
                                            slot.b_vec[r - 1], *ws_ptr, me_params, compute_stream_);

            kernels::launch_motion_estimate(slot.srch_clip.planes[0], slot.pyramid,
                                            fs_slot.srch_clip.planes[0], fs_slot.pyramid,
                                            cu, fu, cv, fv,
                                            slot.f_vec[r - 1], *ws_ptr, me_params, compute_stream_);
        }
    }
}

// ============================================================================
// Stage C1 (when noise_process == 1 && denoise_mc):
//          Primary ME + MC Denoise so edi_clean is ready for ALL neighbors
//          in [field_idx - max_tr .. field_idx + max_tr] before Stage C TR1!
// ============================================================================
void QtgmcPipeline::run_stage_c1(int64_t field_idx, int64_t max_valid_field) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const int64_t total_fields = max_valid_field + 1;
    run_primary_me(field_idx, total_fields);
    run_field_denoise(field_idx, total_fields, true);
    QTGMC_CHECK_KERNEL();
    slot.stage_c1_done = true;
}

// ============================================================================
// Stage C: Motion Estimation (Single-Pass OR Shared-Pyramid M_QTGMC Fusion)
//          + MC Denoising / StabilizeNoise + TR1/Post + GrainRestore -> pre_tr2
// ============================================================================
void QtgmcPipeline::run_stage_c(int64_t field_idx, int64_t max_valid_field) {
    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];

    // Stage D drops this field (FPSDivisor > 1). Its Stage C outputs (pre_tr2, vectors, t_min/t_max)
    // are read by other fields only through TR2, SourceMatch or noise processing.
    if (params_.fps_divisor > 1 && (field_idx % params_.fps_divisor) != 0 &&
        params_.tr2 == 0 && params_.source_match == 0 && params_.noise_process == 0) {
        slot.stage_c_done = true;
        return;
    }

    const int64_t total_fields = max_valid_field + 1;
    // SourceMatch > 0: this is stage C_TR1 (ME + TR1 core -> repair1 -> match1Update + match1Edi);
    // the post chain and GrainRestore move to the last SourceMatch stage (T5).
    // D3=(c): ME Fusion + SourceMatch is rejected by QTGMCParams::resolve().
    const bool use_sm = (params_.source_match > 0);

    if (params_.me_fusion == MeFusionPreset::Off) {
        // ---- Standard Single-Pass QTGMC ----
        if (!slot.stage_c1_done) {
            run_primary_me(field_idx, total_fields);

            // Motion-compensated denoising runs right after ME
            if (params_.noise_process > 0 && params_.denoise_mc) {
                run_field_denoise(field_idx, total_fields, true);
            }
        }

        {
            GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
            run_c_tr1_core(field_idx, total_fields, slot.b_vec, slot.f_vec, true, scratch_b_);
            if (!use_sm) {
                run_c_post_chain(field_idx, scratch_b_, slot.pre_tr2, true);
            }
        }
    } else {
        // ---- Shared-Pyramid GPU M_QTGMC Multi-Pass ME Fusion ----
        const auto branches = get_fusion_branches(params_.me_fusion);
        bool first_bs16_done = false;

        for (size_t bi_idx = 0; bi_idx < branches.size(); ++bi_idx) {
            const MeBranchSpec& br = branches[bi_idx];

            QTGMCParams bparams = params_;
            bparams.block_size  = br.block_size;
            bparams.overlap     = br.overlap;
            bparams.true_motion = br.true_motion;
            bparams.lambda      = (br.true_motion ? 1000.0f : 100.0f) *
                                  static_cast<float>(br.block_size * br.block_size) / 64.0f;

            const bool is_bs16 = (br.block_size == 16);
            kernels::MeWorkspace& ws = is_bs16 ? me_ws_bs16_ : me_ws_bs8_;
            MotionField* b_vecs = is_bs16 ? (first_bs16_done ? branch_b_vec_16_ : slot.b_vec)
                                          : branch_b_vec_8_;
            MotionField* f_vecs = is_bs16 ? (first_bs16_done ? branch_f_vec_16_ : slot.f_vec)
                                          : branch_f_vec_8_;

            // 1. Motion estimation for this branch on shared PP or NoPP pyramid
            //    (Branch 0 reuses slot.b_vec/slot.f_vec if Stage C1 already ran them)
            if (!(bi_idx == 0 && slot.stage_c1_done)) {
                GpuTimer t(compute_stream_, profiling_, stats_.ms_motion_est);
                const GpuFrame&   curr_srch = br.use_pp ? slot.srch_clip : slot.srch_nopp;
                const GpuPyramid& curr_pyr  = br.use_pp ? slot.pyramid   : slot.pyramid_nopp;

                for (int r = 1; r <= params_.max_tr; ++r) {
                    int64_t b_f = clamp_field_idx(field_idx - r, total_fields);
                    int64_t f_f = clamp_field_idx(field_idx + r, total_fields);
                    const FieldSlot& bs_slot = ring_[static_cast<size_t>(slot_of(b_f))];
                    const FieldSlot& fs_slot = ring_[static_cast<size_t>(slot_of(f_f))];

                    const GpuFrame&   b_srch = br.use_pp ? bs_slot.srch_clip : bs_slot.srch_nopp;
                    const GpuPyramid& b_pyr  = br.use_pp ? bs_slot.pyramid   : bs_slot.pyramid_nopp;
                    const GpuFrame&   f_srch = br.use_pp ? fs_slot.srch_clip : fs_slot.srch_nopp;
                    const GpuPyramid& f_pyr  = br.use_pp ? fs_slot.pyramid   : fs_slot.pyramid_nopp;

                    const GpuPlane* cu = params_.chroma_motion ? &curr_srch.planes[1] : nullptr;
                    const GpuPlane* cv = params_.chroma_motion ? &curr_srch.planes[2] : nullptr;
                    const GpuPlane* bu = params_.chroma_motion ? &b_srch.planes[1] : nullptr;
                    const GpuPlane* bv = params_.chroma_motion ? &b_srch.planes[2] : nullptr;
                    const GpuPlane* fu = params_.chroma_motion ? &f_srch.planes[1] : nullptr;
                    const GpuPlane* fv = params_.chroma_motion ? &f_srch.planes[2] : nullptr;

                    kernels::launch_motion_estimate(curr_srch.planes[0], curr_pyr,
                                                    b_srch.planes[0], b_pyr,
                                                    cu, bu, cv, bv,
                                                    b_vecs[r - 1], ws, bparams, compute_stream_);

                    kernels::launch_motion_estimate(curr_srch.planes[0], curr_pyr,
                                                    f_srch.planes[0], f_pyr,
                                                    cu, fu, cv, fv,
                                                    f_vecs[r - 1], ws, bparams, compute_stream_);

                    // Merge min-SAD into slot.b_vec / slot.f_vec across bs=16 branches for Stage D TR2!
                    if (is_bs16 && first_bs16_done) {
                        kernels::launch_merge_mv_min_sad(slot.b_vec[r - 1], b_vecs[r - 1],
                                                         slot.b_vec[r - 1], params_.eff_th_scd1(), compute_stream_);
                        kernels::launch_merge_mv_min_sad(slot.f_vec[r - 1], f_vecs[r - 1],
                                                         slot.f_vec[r - 1], params_.eff_th_scd1(), compute_stream_);
                    }
                }
            }

            // Run MC denoising once (immediately after first primary bs=16 branch ME finishes!)
            if (bi_idx == 0 && !slot.stage_c1_done && params_.noise_process > 0 && params_.denoise_mc) {
                run_field_denoise(field_idx, total_fields, true);
            }

            // 2. Branch TR1 + Resharpen + SL -> fusion_cands_[bi_idx]
            {
                GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
                bool write_slot_mm = (bi_idx == 0);
                run_c_tr1_core(field_idx, total_fields, b_vecs, f_vecs, write_slot_mm, scratch_b_);
                run_c_post_chain(field_idx, scratch_b_, fusion_cands_[bi_idx], write_slot_mm);
            }

            if (is_bs16) first_bs16_done = true;
        }

        // 3. Fuse all K candidate frames into slot.pre_tr2 in a single GPU pass!
        {
            GpuTimer t(compute_stream_, profiling_, stats_.ms_me_fusion);
            const int k = static_cast<int>(branches.size());
            for (int p = 0; p < 3; ++p) {
                const GpuPlane* cands[MAX_FUSION_BRANCHES];
                for (int i = 0; i < k; ++i) cands[i] = &fusion_cands_[i].planes[p];
                kernels::launch_me_fusion_select(cands, k, slot.bobbed.planes[p],
                                                 params_.fusion_mode,
                                                 slot.pre_tr2.planes[p],
                                                 scratch_a_.planes[p],
                                                 compute_stream_);
            }
        }
    }

    // SourceMatch: match1Update + MatchEdi on repair1 (scratch_b_) -> sm_m1_[field_idx]
    if (use_sm) {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr1_post);
        run_c_sm1_match_edi(field_idx);
    }

    // StabilizeNoise (QTGMC.avsi line 834) & GrainRestore (before TR2; with SourceMatch the
    // GrainRestore runs in stage S1 instead)
    if (params_.noise_process > 0) {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_denoise);
        const int max_planes = params_.chroma_noise ? 3 : 1;

        if (params_.stabilize_noise) {
            int64_t prev_idx = clamp_field_idx(field_idx - 1, total_fields);
            const FieldSlot& prev_slot = ring_[static_cast<size_t>(slot_of(prev_idx))];
            for (int p = 0; p < max_planes; ++p) {
                float csx = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_x()));
                float csy = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_y()));
                kernels::launch_mcompensate(slot.noise_raw.planes[p], prev_slot.noise_raw.planes[p],
                                            slot.b_vec[0], params_.th_scd2, csx, csy,
                                            scratch_a_.planes[p], compute_stream_, false);
                kernels::launch_stabilize_noise(slot.noise_raw.planes[p], scratch_a_.planes[p],
                                                slot.noise_final.planes[p], compute_stream_);
            }
        }

        if (!use_sm && params_.grain_restore > 0.0f) {
            apply_grain_restore(slot);
        }
    }

    QTGMC_CHECK_KERNEL();
    slot.stage_c_done = true;
}

// ============================================================================
// Stage D: Final TR2 MDegrain + Rep2 + SLMode(3,4) + Lossless=1
//          + NoiseRestore / ShowNoise + Pack & D2H
// ============================================================================
void QtgmcPipeline::run_stage_d(int64_t field_idx, int64_t max_valid_field,
                                const OutputCallback* on_output) {
    stats_.fields_processed++;

    if (params_.fps_divisor > 1 && (field_idx % params_.fps_divisor) != 0) {
        return;
    }

    FieldSlot& slot = ring_[static_cast<size_t>(slot_of(field_idx))];
    const int64_t total_fields = max_valid_field + 1;
    const GpuFrame& curr_edi   = active_edi_for(slot);
    // H1: Lossless=1 reference = denoised source lines when NoiseProcess=1 (see run_c_post_chain)
    require_edi_clean(slot);
    const GpuFrame& src_ref    = (params_.noise_process == 1) ? curr_edi : src_frame_of(field_idx);

    // Planes handed to the packer: views of whichever buffer holds the last step's output. A disabled
    // step passes its input on instead of copying it, so with everything off this is pre_tr2 itself.
    GpuFrame final_view;
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_tr2_final);

        if (params_.show_noise > 0.0f) {
            const GpuFrame& n_src = active_noise_for(slot);
            for (int p = 0; p < 3; ++p) {
                const float amp = (p == 0 || params_.chroma_noise) ? params_.show_noise : 0.0f;
                kernels::launch_show_noise(n_src.planes[p], amp, fmt_.neutral_level(),
                                           scratch_b_.planes[p], compute_stream_);
                final_view.planes[p] = scratch_b_.planes[p];
            }
        } else {
            for (int p = 0; p < 3; ++p) {
                float csx = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_x()));
                float csy = (p == 0) ? 1.0f : (1.0f / static_cast<float>(1 << fmt_.chroma_shift_y()));

                GpuPlane* work[2] = { &scratch_a_.planes[p], &scratch_b_.planes[p] };
                const GpuPlane* cur = &slot.pre_tr2.planes[p];
                auto next_dst = [&]() -> GpuPlane& {
                    std::swap(work[0], work[1]);
                    return *work[1];
                };

                // 1. Final TR2 MDegrain (1..3) on pre_tr2 neighbors
                if (params_.tr2 > 0) {
                    const GpuPlane* b_refs[MAX_MV_RADIUS];
                    const GpuPlane* f_refs[MAX_MV_RADIUS];
                    const MotionField* b_mvs[MAX_MV_RADIUS];
                    const MotionField* f_mvs[MAX_MV_RADIUS];
                    for (int r = 0; r < params_.tr2; ++r) {
                        int64_t bi = clamp_field_idx(field_idx - (r + 1), total_fields);
                        int64_t fi = clamp_field_idx(field_idx + (r + 1), total_fields);
                        b_refs[r] = &ring_[static_cast<size_t>(slot_of(bi))].pre_tr2.planes[p];
                        f_refs[r] = &ring_[static_cast<size_t>(slot_of(fi))].pre_tr2.planes[p];
                        b_mvs[r]  = &slot.b_vec[r];
                        f_mvs[r]  = &slot.f_vec[r];
                    }
                    GpuPlane& out = next_dst();
                    kernels::launch_mdegrain(*cur, b_refs, b_mvs, f_refs, f_mvs,
                                             params_.tr2, params_.eff_th_sad2(), params_.th_scd2,
                                             false, csx, csy, out, compute_stream_);
                    cur = &out;
                }

                // 2. Rep2: KeepOnlyBobShimmerFixes vs edi
                if (params_.rep2 > 0 && (p == 0 || params_.rep_chroma)) {
                    GpuPlane& out = next_dst();
                    kernels::launch_keep_only_bob_shimmer_fixes(*cur, curr_edi.planes[p], out,
                                                                scratch_c_.planes[p], scratch_d_.planes[p],
                                                                params_.rep2, compute_stream_, fmt_.step_8bit());
                    cur = &out;
                }

                // 3. Sharpness Limiting 2 (SLMode 3 spatial, 4 temporal)
                if (params_.slmode == 3) {
                    GpuPlane& out = next_dst();
                    kernels::launch_sharp_limit_spatial(*cur, curr_edi.planes[p], out, params_.slrad,
                                                        compute_stream_);
                    cur = &out;
                } else if (params_.slmode == 4) {
                    GpuPlane& out = next_dst();
                    kernels::launch_sharp_limit_temporal(*cur, slot.t_min.planes[p], slot.t_max.planes[p],
                                                         out, params_.sovs, compute_stream_);
                    cur = &out;
                }

                // 4. Optional Lossless == 1
                if (params_.lossless == 1) {
                    GpuPlane& out = next_dst();
                    kernels::launch_make_lossless(*cur, src_ref.planes[p], out, scratch_d_.planes[p],
                                                  slot.parity, compute_stream_);
                    cur = &out;
                }

                // 5. Optional NoiseRestore (after TR2, QTGMC.avsi line 972). Never in place: cur may be
                //    pre_tr2, which later fields still read as a TR2 neighbor.
                if (params_.noise_process > 0 && params_.noise_restore > 0.0f &&
                    (p == 0 || params_.chroma_noise)) {
                    GpuPlane& out = next_dst();
                    kernels::launch_restore_noise(*cur, active_noise_for(slot).planes[p],
                                                  params_.noise_restore, out, compute_stream_);
                    cur = &out;
                }
                final_view.planes[p] = *cur;
            }
        }
    }

    // 6. Pack float32 -> raw format & overlapped async D2H on dedicated transfer_stream_
    // out_seq_ (not the cumulative stats_) so the double-buffer parity restarts at 0 after reset()
    int out_buf  = static_cast<int>(out_seq_ & 1);
    int prev_buf = out_buf ^ 1;
    // Ensure out_buf is free before compute_stream_ overwrites d_raw_out_[out_buf]
    if (d2h_pending_[out_buf]) {
        drain_d2h_slot(out_buf, on_output);
    }
    {
        GpuTimer t(compute_stream_, profiling_, stats_.ms_pack_d2h);
        kernels::launch_pack_from_float(final_view, d_raw_out_[out_buf], fmt_, compute_stream_, border_pad_y_);
        if (on_output && *on_output) {
            HIP_CHECK(hipEventRecord(ev_pack_done_[out_buf], compute_stream_));
            HIP_CHECK(hipStreamWaitEvent(transfer_stream_, ev_pack_done_[out_buf], 0));
            for (int p = 0; p < 3; ++p) {
                size_t row_bytes = static_cast<size_t>(h_out_[out_buf].width[p]) * fmt_.bytes_per_sample();
                HIP_CHECK(hipMemcpy2DAsync(h_out_[out_buf].ptr[p], h_out_[out_buf].stride[p],
                                           d_raw_out_[out_buf].ptr[p], d_raw_out_[out_buf].stride[p],
                                           row_bytes, h_out_[out_buf].height[p],
                                           hipMemcpyDeviceToHost, transfer_stream_));
            }
            HIP_CHECK(hipEventRecord(ev_d2h_done_[out_buf], transfer_stream_));
            d2h_pending_[out_buf]   = true;
            d2h_field_idx_[out_buf] = field_idx;
        }
    }
    QTGMC_CHECK_KERNEL();

    stats_.frames_output++;
    out_seq_++;
    // Deliver previous frame while current frame's D2H & next frame's GPU compute overlap!
    if (d2h_pending_[prev_buf]) {
        drain_d2h_slot(prev_buf, on_output);
    }
}

// ============================================================================
// Built-in Synthetic GPU Benchmark (Moving Diagonal Grating + Interlacing)
// ============================================================================
PipelineStats QtgmcPipeline::run_benchmark(int num_interlaced_frames) {
    DeviceGuard device_guard(device_id_);
    // Read-only ring-capacity report (benchmark only; lets tests assert SM0 allocates no sub-ring)
    std::cerr << "[Ring] ring=" << ring_size_ << " src=" << src_ring_size_ << " sm=" << sm_m1_.size
              << "/" << sm_m2_.size << "/" << sm_m3_.size << "\n";

    // Local RAII owner so pinned host memory is released on every exit path (incl. exceptions)
    struct ScopedPinned {
        PinnedHostFrame f;
        ScopedPinned() = default;
        ScopedPinned(const ScopedPinned&) = delete;
        ScopedPinned& operator=(const ScopedPinned&) = delete;
        ~ScopedPinned() { f.free(); }
    };

    ScopedPinned synth_holder;
    PinnedHostFrame& synth = synth_holder.f;
    synth.alloc(fmt_);

    auto fill_frame = [&](int fidx) {
        int w = fmt_.width, h = fmt_.height;
        int bd = fmt_.bit_depth();
        float maxv = static_cast<float>((1 << bd) - 1);
        for (int y = 0; y < h; ++y) {
            float t = static_cast<float>(2 * fidx + (y & 1));
            float shift = 2.5f * t;
            if (bd == 8) {
                uint8_t* row = synth.ptr[0] + y * synth.stride[0];
                for (int x = 0; x < w; ++x) {
                    float v = 128.0f + 90.0f * std::sin(0.08f * (x - shift) + 0.05f * y)
                                     + 20.0f * std::cos(0.35f * (x + 0.5f * y - shift));
                    row[x] = static_cast<uint8_t>(std::clamp(v, 16.0f, 235.0f));
                }
            } else {
                uint16_t* row = reinterpret_cast<uint16_t*>(synth.ptr[0] + y * synth.stride[0]);
                for (int x = 0; x < w; ++x) {
                    float v = (0.5f + 0.35f * std::sin(0.08f * (x - shift) + 0.05f * y)) * maxv;
                    row[x] = static_cast<uint16_t>(std::clamp(v, 0.0f, maxv));
                }
            }
        }
        for (int p = 1; p < 3; ++p) {
            int cw = fmt_.plane_width(p), ch = fmt_.plane_height(p);
            for (int y = 0; y < ch; ++y) {
                if (bd == 8) {
                    std::memset(synth.ptr[p] + y * synth.stride[p], 128, static_cast<size_t>(cw));
                } else {
                    uint16_t mid = static_cast<uint16_t>(1 << (bd - 1));
                    uint16_t* row = reinterpret_cast<uint16_t*>(synth.ptr[p] + y * synth.stride[p]);
                    for (int x = 0; x < cw; ++x) row[x] = mid;
                }
            }
        }
    };

    ScopedPinned frames[4];
    for (int i = 0; i < 4; ++i) {
        frames[i].f.alloc(fmt_);
        fill_frame(i);
        for (int p = 0; p < 3; ++p) {
            std::memcpy(frames[i].f.ptr[p], synth.ptr[p],
                        static_cast<size_t>(synth.stride[p]) * synth.height[p]);
        }
    }
    synth.free();

    OutputCallback noop_cb = [](const PinnedHostFrame&, int64_t) {};

    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < num_interlaced_frames; ++f) {
        push_interlaced_frame(frames[f & 3].f, noop_cb);
    }
    flush(noop_cb);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
    auto t1 = std::chrono::steady_clock::now();

    stats_.ms_total_wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return stats_;
}

} // namespace qtgmc
