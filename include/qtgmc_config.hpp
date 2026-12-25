#pragma once

#include <cstdint>
#include <string>

namespace qtgmc {

enum class Preset : int {
    Placebo   = 0,
    VerySlow  = 1,
    Slower    = 2,
    Slow      = 3,
    Medium    = 4,
    Fast      = 5,
    Faster    = 6,
    VeryFast  = 7,
    SuperFast = 8,
    UltraFast = 9,
    Draft     = 10
};

enum class EdiMode : int {
    EDI         = 0, // Built-in GPU Structure-Tensor Multi-Angle Cubic (fallback if no weights)
    NNEDI3      = 1, // True GPU NNEDI3 neural network (znedi3-equivalent, default with weights)
    BWDIF       = 2, // 4-field Bob Weaver Deinterlacing Filter
    Yadif       = 3, // Spatial + Temporal Yadif (plain, no Bob repair)
    Bob         = 4, // Field-aligned Catmull-Rom Bob (sh_Bob(0, 0.5))
    BwdifNnedi3 = 5, // Hybrid 4-field BWDIF with GPU NNEDI3 spatial edeint (cqtgmc.py style)
    BwdifEdi    = 6, // Hybrid 4-field BWDIF with GPU Directional EDI spatial edeint
    RepYadif    = 7  // Yadif + Repair against Bob (QTGMC.avsi EdiMode="RepYadif", UltraFast default)
};

enum class Denoiser : int {
    FFT3D   = 0, // Fused LDS 16x16xT 3D-FFT Wiener filter (FFT3DFilter equivalent)
    DFTTest = 1, // Fused LDS 16x16xT 3D-DFT smooth Wiener shrinkage (dfttest equivalent)
    NLMeans = 2  // GPU 3D Spatiotemporal Non-Local Means (KNLMeansCL equivalent)
};

enum class NoisePreset : int {
    Slower = 0,
    Slow   = 1,
    Medium = 2,
    Fast   = 3,
    Faster = 4
};

// M_QTGMC Multi-Pass Motion Estimation Fusion presets
enum class MeFusionPreset : int {
    Off    = 0,  // Single-pass standard QTGMC
    Low    = 1,  // 2 branches: bs=8(PP) + bs=16(PP)
    Medium = 2,  // 4 branches: {bs=8, bs=16} x {PP, NoPP} (M_QTGMC default)
    High   = 3   // 8 branches: {bs=8, bs=16} x {PP, NoPP} x {TrueMotion=true, false} (M_QTGMC_high)
};

// Pixel-wise multi-branch selection mode (M_QTGMC smode + GPU adaptive mode)
enum class FusionMode : int {
    MostDiff = 0, // M_QTGMC smode=0: sharpest deviation from Gaussian-blurred average
    Median   = 1, // M_QTGMC smode=1: exact pixel-wise median (with Bob tie-breaker)
    Adaptive = 2  // GPU modernization: outlier-rejected inverse-variance consensus blend
};

enum class FieldOrder : int {
    Auto = 0,
    TFF  = 1,    // Top Field First
    BFF  = 2     // Bottom Field First
};

enum class PixelFormat : int {
    YUV420P   = 0,
    YUV422P   = 1,
    YUV444P   = 2,
    YUV420P10 = 3,
    YUV422P10 = 4,
    YUV444P10 = 5,
    YUV420P16 = 6,
    YUV422P16 = 7,
    YUV444P16 = 8,
    YUV420P12 = 9,
    YUV422P12 = 10,
    YUV444P12 = 11
};

struct VideoFormat {
    int width       = 0;
    int height      = 0;
    int fps_num     = 25;
    int fps_den     = 1;
    int sar_num     = 1;
    int sar_den     = 1;
    int color_range     = 0; // AVColorRange (0=unspecified, 1=MPEG/TV, 2=JPEG/PC)
    int color_primaries = 2; // AVColorPrimaries (2=unspecified)
    int color_trc       = 2; // AVColorTransferCharacteristic (2=unspecified)
    int color_space     = 2; // AVColorSpace (2=unspecified)
    int chroma_location = 0; // AVChromaLocation (0=unspecified)
    PixelFormat fmt = PixelFormat::YUV420P;
    FieldOrder order = FieldOrder::TFF;

    int bit_depth() const {
        switch (fmt) {
            case PixelFormat::YUV420P:
            case PixelFormat::YUV422P:
            case PixelFormat::YUV444P:   return 8;
            case PixelFormat::YUV420P10:
            case PixelFormat::YUV422P10:
            case PixelFormat::YUV444P10: return 10;
            case PixelFormat::YUV420P12:
            case PixelFormat::YUV422P12:
            case PixelFormat::YUV444P12: return 12;
            default:                     return 16;
        }
    }

    int bytes_per_sample() const { return bit_depth() > 8 ? 2 : 1; }
    int max_val() const { return (1 << bit_depth()) - 1; }

    // Kernels work on code * 255 / max_val. In that scale the integer mid code 1 << (bd - 1) (neutral
    // chroma) is 128 only at 8 bits (127.625 at 10 bits), and one 8-bit step, 1 << (bd - 8) codes, is
    // slightly below 1.
    float neutral_level() const { return static_cast<float>(1 << (bit_depth() - 1)) * 255.0f / static_cast<float>(max_val()); }
    float step_8bit() const { return static_cast<float>(1 << (bit_depth() - 8)) * 255.0f / static_cast<float>(max_val()); }

    int chroma_shift_x() const {
        switch (fmt) {
            case PixelFormat::YUV420P:
            case PixelFormat::YUV422P:
            case PixelFormat::YUV420P10:
            case PixelFormat::YUV422P10:
            case PixelFormat::YUV420P12:
            case PixelFormat::YUV422P12:
            case PixelFormat::YUV420P16:
            case PixelFormat::YUV422P16: return 1;
            default:                     return 0;
        }
    }

    int chroma_shift_y() const {
        switch (fmt) {
            case PixelFormat::YUV420P:
            case PixelFormat::YUV420P10:
            case PixelFormat::YUV420P12:
            case PixelFormat::YUV420P16: return 1;
            default:                     return 0;
        }
    }

    int plane_width(int p) const {
        if (p == 0) return width;
        int s = chroma_shift_x();
        return (width + (1 << s) - 1) >> s;
    }
    int plane_height(int p) const {
        if (p == 0) return height;
        int s = chroma_shift_y();
        return (height + (1 << s) - 1) >> s;
    }
};

struct QTGMCParams {
    Preset preset = Preset::Slower;

    // Temporal radii
    int tr0 = -1;        // Pre-filter binomial radius (0..2)
    int tr1 = -1;        // Motion-compensated binomial radius (0..2)
    int tr2 = -1;        // Final MDegrain radius (0..3)

    // Shimmer repair levels (KeepOnlyBobShimmerFixes)
    int rep0 = -1;       // 0..7
    int rep1 = -1;       // 0..7
    int rep2 = -1;       // 0..7
    bool rep_chroma = true;

    // Spatial interpolation
    EdiMode edi_mode = EdiMode::EDI;
    bool edi_mode_override = false;
    int nn_size   = -1;  // NNEDI3 nsize (0..6)
    int n_neurons = -1;  // NNEDI3 nns (0..4)
    int edi_qual  = 1;   // NNEDI3 qual (1 or 2)
    int nn_pscrn  = 2;   // NNEDI3 prescreener (0=none, 1=old, 2=new L0, 3=new L1, 4=new L2)
    int nn_etype  = 0;   // NNEDI3 etype (0=ABS, 1=MSE)
    std::string nnedi3_weights_path;

    // Sharpness & limiting
    float sharpness = -1.0f;  // Default 1.0 (0.2 if source_match > 0)
    int smode   = -1;         // 0=off, 1=unsharp, 2=vertical+unsharp
    int slmode  = -1;         // 0=off, 1=spatial pre, 2=temporal pre, 3=spatial post, 4=temporal post
    int slrad   = -1;         // 1..3
    float sovs  = 0.0f;       // Sharpness limit overshoot
    int sbb     = -1;         // Back-blend (0..3)
    float sv_thin = 0.0f;     // Vertical line thinning strength (QTGMC SVThin, default 0.0)
    bool precise = false;
    bool precise_override = false;

    // Motion analysis
    int srch_clip_pp = -1;    // 0..3
    float luma_str   = 2.0f;  // DitherLumaRebuild dark boost strength on srchClip (1.0=off, 2.0=VS default)
    float luma_amp   = 0.0625f; // DitherLumaRebuild curve amplitude (0.0625=VS default)
    bool refine_motion = false; // MRecalculate 2nd ME pass at half block size (RefineMotion)
    int subpel       = -1;    // 1=FPEL, 2=HPEL, 4=QPEL
    int block_size   = -1;    // 8, 16, 32
    int overlap      = -1;    // bs/2 or bs/4
    int search_param = -1;    // Search radius per pyramid level
    bool chroma_motion = false;
    bool chroma_motion_override = false;
    bool true_motion   = false;
    float lambda       = -1.0f;
    float th_sad1      = 640.0f;
    float th_sad2      = 256.0f;
    float th_scd1      = 180.0f;
    int   th_scd2      = 98;

    // Noise processing (QTGMC EZDenoise / EZKeepGrain / NoiseProcess)
    int         noise_process = -1;     // 0=off, 1=denoise before deint, 2=extract & restore grain
    float       ez_denoise    = 0.0f;   // >0 enables NoiseProcess=1 with sigma=ez_denoise
    float       ez_keep_grain = 0.0f;   // >0 enables NoiseProcess=2 with grain preservation
    NoisePreset noise_preset  = NoisePreset::Fast;
    Denoiser    denoiser      = Denoiser::FFT3D;
    bool        denoiser_override = false;
    int         noise_tr      = -1;     // 0, 1, or 2 (temporal window T = 1, 3, 5)
    bool        denoise_mc    = false;  // Motion-compensated temporal denoising
    bool        denoise_mc_override = false;
    float       sigma         = -1.0f;  // Noise strength (default 2.0 or from EZ*)
    bool        chroma_noise  = false;  // Also denoise/restore U and V planes
    float       grain_restore = -1.0f;  // Restore fine grain before TR2
    float       noise_restore = -1.0f;  // Restore remaining noise after TR2
    bool        stabilize_noise = false;
    bool        stabilize_noise_override = false;
    float       show_noise    = 0.0f;   // >0 visualizes extracted noise amplified by show_noise

    // Multi-pass ME Fusion (M_QTGMC on GPU with shared EDI & pyramids)
    MeFusionPreset me_fusion   = MeFusionPreset::Off;
    FusionMode     fusion_mode = FusionMode::MostDiff;

    // SourceMatch, Lossless & Border padding
    int source_match  = 0;    // 0..3 (1=basic, 2=refined, 3=twice refined)
    float match_enhance = 0.5f;

    // SourceMatch user inputs (QTGMC.avsi:263-291, 349-391 / qtgmc.py:397-413, 471-512)
    int match_preset  = -1;   // Preset index 0..9 (Placebo..UltraFast) for the basic match; -1 = auto
    int match_preset2 = -1;   // Preset index 0..9 for the refined match (SM >= 2); -1 = auto
    EdiMode match_edi  = EdiMode::NNEDI3;  // --match-edi: main-path EDI when SM > 0 (see resolve())
    bool match_edi_override  = false;
    EdiMode match_edi2 = EdiMode::NNEDI3;  // --match-edi2: refined-match EDI (SM >= 2)
    bool match_edi2_override = false;
    int match_tr2 = -1;       // Refined-match MDegrain radius 0..2; -1 = auto (1)
    int lossless      = 0;    // 0=off, 1=true lossless, 2=pre-sharpen lossless
    bool border       = false; // Pad 4 rows top & bottom during processing (QTGMC Border=True)

    // Output control
    int fps_divisor = 1;      // 1=double rate (bob), 2=same rate (SelectEven)
    FieldOrder field_order = FieldOrder::Auto;

    // Derived values computed by resolve()
    float sharp_adj = 0.0f;
    int   max_tr    = 1;

    // SourceMatch values resolved by resolve() (SM > 0 only; Phase 3B/3C pipeline inputs).
    // With SM > 0 the main path (edi_mode / nn_size / n_neurons / edi_qual) is swapped to the
    // MatchPreset tables and the user's/preset's values move to the basic match (match1):
    //   match_edi + match_nn_size / match_n_neurons / match_edi_qual   -> match1Edi
    //   match_edi2 + match_nn_size2 / match_n_neurons2 / match_edi_qual2 -> match2Edi (SM >= 2)
    int  resolved_match_preset1 = -1;
    int  resolved_match_preset2 = -1;
    int  match_nn_size    = 1;
    int  match_n_neurons  = 1;
    int  match_edi_qual   = 1;
    int  match_nn_size2   = 1;
    int  match_n_neurons2 = 0;
    int  match_edi_qual2  = 1;
    bool match_edi2_is_default = false;       // MatchEdi2=NNEDI3 came from the preset table, not the user
    bool match_edi2_nnedi3_fallback = false;  // default NNEDI3 MatchEdi2 fell back to EDI (no weights)

    // resolve() idempotency: raw user values of every field resolve() swaps in place, captured on
    // the first call and restored at the start of each later call (main.cpp and the pipeline
    // constructor both call resolve(); re-swapping already swapped values would undo the swap).
    bool    sm_resolved_          = false;
    EdiMode sm_raw_edi_mode_      = EdiMode::EDI;
    int     sm_raw_nn_size_       = -1;
    int     sm_raw_n_neurons_     = -1;
    int     sm_raw_edi_qual_      = 1;
    EdiMode sm_raw_match_edi_     = EdiMode::NNEDI3;
    EdiMode sm_raw_match_edi2_    = EdiMode::NNEDI3;
    int     sm_raw_match_tr2_     = -1;

    // QTGMC errorAdjust for MatchTR1 / MatchTR2 (MatchEnhance-independent S = 0.5):
    // Select(tr, 1.0, 2 / (1 + S), 8 / (3 + 5 S)) = 1.0, 1.3333, 1.4545
    static constexpr float sm_error_adjust(int tr) {
        return tr <= 0 ? 1.0f : (tr == 1 ? 2.0f / 1.5f : 8.0f / 5.5f);
    }

    static constexpr bool edi_uses_nnedi3(EdiMode m) {
        return m == EdiMode::NNEDI3 || m == EdiMode::BwdifNnedi3;
    }
    // Any active interpolation (main, match1 with SM >= 1, match2 with SM >= 2) runs NNEDI3
    bool needs_nnedi3_weights() const {
        return edi_uses_nnedi3(edi_mode) ||
               (source_match >= 1 && edi_uses_nnedi3(match_edi)) ||
               (source_match >= 2 && edi_uses_nnedi3(match_edi2));
    }
    // As needs_nnedi3_weights(), but a preset-default MatchEdi2=NNEDI3 is not a hard requirement
    // (it falls back to EDI with a warning when nnedi3_weights.bin is missing)
    bool nnedi3_strictly_required() const {
        return edi_uses_nnedi3(edi_mode) ||
               (source_match >= 1 && edi_uses_nnedi3(match_edi)) ||
               (source_match >= 2 && edi_uses_nnedi3(match_edi2) && !match_edi2_is_default);
    }

    int fusion_branch_count() const {
        switch (me_fusion) {
            case MeFusionPreset::Off:    return 1;
            case MeFusionPreset::Low:    return 2;
            case MeFusionPreset::Medium: return 4;
            case MeFusionPreset::High:   return 8;
        }
        return 1;
    }

    // MVTools chroma=true SAD threshold parity (VS mvtools MVAnalysisData.cpp scaleThSCD,
    // AVS pfmod MVClip.cpp): with ChromaMotion the stored block SAD is luma + chroma and
    // thSCD1 / thSAD are scaled by 1 + 2 / (xRatioUV * yRatioUV). me_subpel_and_scd_kernel
    // always normalizes chroma SAD to a fixed 4:2:0-equivalent area (U and V each 1/4 of the
    // luma block area, for 4:2:0, 4:2:2 and 4:4:4 alike), so the factor is a constant 1.5.
    // Kernels must receive the eff_* values; the nominal fields stay untouched so resolve()
    // remains idempotent and the [Config] summary shows the user/QTGMC nominal thresholds.
    // RefineMotion's recalculation SAD is luma-only, so its th_sad1/2 gate is NOT scaled.
    float chroma_sad_scale() const { return chroma_motion ? 1.5f : 1.0f; }
    float eff_th_scd1() const { return th_scd1 * chroma_sad_scale(); }
    float eff_th_sad1() const { return th_sad1 * chroma_sad_scale(); }
    float eff_th_sad2() const { return th_sad2 * chroma_sad_scale(); }

    void resolve();
    std::string summary() const;

private:
    void validate() const;
    void resolve_source_match(int preset_idx);

public:
};

Preset parse_preset(const std::string& name);
std::string preset_name(Preset p);
EdiMode parse_edi_mode(const std::string& name);
std::string edi_mode_name(EdiMode m);
Denoiser parse_denoiser(const std::string& name);
std::string denoiser_name(Denoiser d);
NoisePreset parse_noise_preset(const std::string& name);
std::string noise_preset_name(NoisePreset p);
MeFusionPreset parse_me_fusion(const std::string& name);
std::string me_fusion_name(MeFusionPreset m);
FusionMode parse_fusion_mode(const std::string& name);
std::string fusion_mode_name(FusionMode m);
// Short planar YUV name, e.g. "YUV420P", "YUV422P10", "YUV444P12"
const char* pixel_format_name(PixelFormat f);

} // namespace qtgmc
