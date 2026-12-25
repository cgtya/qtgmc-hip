#include "qtgmc_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace qtgmc {

static std::string to_lower_trim(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) {
        return std::isspace(c) || c == '-' || c == '_';
    }), s.end());
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

Preset parse_preset(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "placebo")   return Preset::Placebo;
    if (k == "veryslow")  return Preset::VerySlow;
    if (k == "slower")    return Preset::Slower;
    if (k == "slow")      return Preset::Slow;
    if (k == "medium")    return Preset::Medium;
    if (k == "fast")      return Preset::Fast;
    if (k == "faster")    return Preset::Faster;
    if (k == "veryfast")  return Preset::VeryFast;
    if (k == "superfast") return Preset::SuperFast;
    if (k == "ultrafast") return Preset::UltraFast;
    if (k == "draft")     return Preset::Draft;
    throw std::invalid_argument("Unknown QTGMC preset: '" + name + "'");
}

std::string preset_name(Preset p) {
    static const char* names[] = {
        "Placebo", "Very Slow", "Slower", "Slow", "Medium",
        "Fast", "Faster", "Very Fast", "Super Fast", "Ultra Fast", "Draft"
    };
    int idx = static_cast<int>(p);
    return (idx >= 0 && idx <= 10) ? names[idx] : "Unknown";
}

EdiMode parse_edi_mode(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "edi" || k == "eedi")                           return EdiMode::EDI;
    if (k == "nnedi3" || k == "nnedi")                       return EdiMode::NNEDI3;
    if (k == "bwdif")                                        return EdiMode::BWDIF;
    if (k == "yadif")                                        return EdiMode::Yadif;
    if (k == "repyadif")                                     return EdiMode::RepYadif;
    if (k == "bob")                                          return EdiMode::Bob;
    if (k == "bwdif+nnedi3" || k == "bwdifnnedi3" ||
        k == "hybrid" || k == "cqtgmc")                      return EdiMode::BwdifNnedi3;
    if (k == "bwdif+edi" || k == "bwdifedi")                 return EdiMode::BwdifEdi;
    throw std::invalid_argument("Unknown EdiMode: '" + name + "'");
}

std::string edi_mode_name(EdiMode m) {
    switch (m) {
        case EdiMode::EDI:         return "EDI";
        case EdiMode::NNEDI3:      return "NNEDI3";
        case EdiMode::BWDIF:       return "BWDIF";
        case EdiMode::Yadif:       return "Yadif";
        case EdiMode::Bob:         return "Bob";
        case EdiMode::BwdifNnedi3: return "BWDIF+NNEDI3";
        case EdiMode::BwdifEdi:    return "BWDIF+EDI";
        case EdiMode::RepYadif:    return "RepYadif";
    }
    return "EDI";
}

Denoiser parse_denoiser(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "fft3d" || k == "fft3df" || k == "fft3dfilter") return Denoiser::FFT3D;
    if (k == "dfttest" || k == "dft")                        return Denoiser::DFTTest;
    if (k == "nlmeans" || k == "knlmeans" || k == "knlmeanscl" || k == "nlm") return Denoiser::NLMeans;
    throw std::invalid_argument("Unknown denoiser: '" + name + "' (use fft3d, dfttest, or nlmeans)");
}

std::string denoiser_name(Denoiser d) {
    switch (d) {
        case Denoiser::FFT3D:   return "FFT3D";
        case Denoiser::DFTTest: return "DFTTest";
        case Denoiser::NLMeans: return "NLMeans";
    }
    return "FFT3D";
}

NoisePreset parse_noise_preset(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "slower") return NoisePreset::Slower;
    if (k == "slow")   return NoisePreset::Slow;
    if (k == "medium") return NoisePreset::Medium;
    if (k == "fast")   return NoisePreset::Fast;
    if (k == "faster") return NoisePreset::Faster;
    throw std::invalid_argument("Unknown NoisePreset: '" + name + "'");
}

std::string noise_preset_name(NoisePreset p) {
    static const char* names[] = { "Slower", "Slow", "Medium", "Fast", "Faster" };
    int idx = static_cast<int>(p);
    return (idx >= 0 && idx <= 4) ? names[idx] : "Fast";
}

MeFusionPreset parse_me_fusion(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "off" || k == "none" || k == "0") return MeFusionPreset::Off;
    if (k == "low" || k == "2")                return MeFusionPreset::Low;
    if (k == "medium" || k == "med" || k == "default" || k == "4") return MeFusionPreset::Medium;
    if (k == "high" || k == "8")               return MeFusionPreset::High;
    throw std::invalid_argument("Unknown ME fusion preset: '" + name + "' (use off, low, medium, high)");
}

std::string me_fusion_name(MeFusionPreset m) {
    switch (m) {
        case MeFusionPreset::Off:    return "Off";
        case MeFusionPreset::Low:    return "Low(2x)";
        case MeFusionPreset::Medium: return "Medium(4x)";
        case MeFusionPreset::High:   return "High(8x)";
    }
    return "Off";
}

FusionMode parse_fusion_mode(const std::string& name) {
    std::string k = to_lower_trim(name);
    if (k == "mostdiff" || k == "mostdiffval" || k == "sharpest" || k == "0") return FusionMode::MostDiff;
    if (k == "median" || k == "med" || k == "1")                              return FusionMode::Median;
    if (k == "adaptive" || k == "consensus" || k == "2")                      return FusionMode::Adaptive;
    throw std::invalid_argument("Unknown fusion mode: '" + name + "' (use mostdiff, median, adaptive)");
}

std::string fusion_mode_name(FusionMode m) {
    switch (m) {
        case FusionMode::MostDiff: return "MostDiff";
        case FusionMode::Median:   return "Median";
        case FusionMode::Adaptive: return "Adaptive";
    }
    return "MostDiff";
}

const char* pixel_format_name(PixelFormat f) {
    switch (f) {
        case PixelFormat::YUV420P:   return "YUV420P";
        case PixelFormat::YUV422P:   return "YUV422P";
        case PixelFormat::YUV444P:   return "YUV444P";
        case PixelFormat::YUV420P10: return "YUV420P10";
        case PixelFormat::YUV422P10: return "YUV422P10";
        case PixelFormat::YUV444P10: return "YUV444P10";
        case PixelFormat::YUV420P12: return "YUV420P12";
        case PixelFormat::YUV422P12: return "YUV422P12";
        case PixelFormat::YUV444P12: return "YUV444P12";
        case PixelFormat::YUV420P16: return "YUV420P16";
        case PixelFormat::YUV422P16: return "YUV422P16";
        case PixelFormat::YUV444P16: return "YUV444P16";
    }
    return "unknown";
}

namespace {

// -1 is the "use the preset default" value of every option that has one
void check_int(const char* opt, int v, int lo, int hi, bool has_auto = true) {
    if ((v >= lo && v <= hi) || (has_auto && v == -1)) return;
    throw std::invalid_argument(std::string("QTGMC: ") + opt + " must be " + std::to_string(lo) + ".." +
                                std::to_string(hi) + " (got " + std::to_string(v) + ")");
}

void check_float(const char* opt, float v, bool non_negative, bool has_auto = false) {
    if (std::isfinite(v) && (!non_negative || v >= 0.0f || (has_auto && v == -1.0f))) return;
    std::ostringstream os;
    os << "QTGMC: " << opt << " must be " << (non_negative ? "a finite number >= 0" : "finite")
       << " (got " << v << ")";
    throw std::invalid_argument(os.str());
}

void check_rep(const char* opt, int v) {
    // ED = 0..7, or ED * 10 + OD (QTGMC: every OD above 2 selects the same strongest over-dilation)
    if (v >= -1 && (v <= 7 || (v >= 10 && v <= 79))) return;
    throw std::invalid_argument(std::string("QTGMC: ") + opt + " must be 0..7, or 10..79 for ED * 10 + OD (got " +
                                std::to_string(v) + ")");
}

} // namespace

// Rejects values that would otherwise be clamped or replaced by a default without notice. Runs at the
// start of every resolve(), so it must also accept already resolved values.
void QTGMCParams::validate() const {
    check_int("--tr0", tr0, 0, 2);
    check_int("--tr1", tr1, 0, 2);
    check_int("--tr2", tr2, 0, 3);
    check_rep("--rep0", rep0);
    check_rep("Rep1", rep1);
    check_rep("--rep2", rep2);
    check_int("--nsize", nn_size, 0, 6);
    check_int("--nns", n_neurons, 0, 4);
    check_int("--qual", edi_qual, 1, 2, false);
    check_int("--pscrn", nn_pscrn, 0, 4, false);
    check_int("--etype", nn_etype, 0, 1, false);
    check_int("SMode", smode, 0, 2);
    check_int("SLMode", slmode, 0, 4);
    check_int("SLRad", slrad, 0, 3);
    check_int("Sbb", sbb, 0, 3);
    check_int("SrchClipPP", srch_clip_pp, 0, 3);
    check_int("ThSCD2", th_scd2, 0, 255, false);
    check_int("--source-match", source_match, 0, 3, false);
    check_int("--lossless", lossless, 0, 2, false);
    check_int("--noise-process", noise_process, 0, 2);
    check_int("--noise-tr", noise_tr, 0, 2);
    if (overlap < -1 || search_param < -1) {
        throw std::invalid_argument("QTGMC: Overlap and SearchParam must be >= 0");
    }

    check_float("--sharpness", sharpness, true, true);
    check_float("SOvs", sovs, false);
    check_float("--svthin", sv_thin, true);
    check_float("Lambda", lambda, true, true);
    check_float("ThSAD1", th_sad1, true);
    check_float("ThSAD2", th_sad2, true);
    check_float("ThSCD1", th_scd1, true);
    check_float("--match-enhance", match_enhance, true);
    check_float("--ez-denoise", ez_denoise, true);
    check_float("--ez-keep-grain", ez_keep_grain, true);
    check_float("--sigma", sigma, true, true);
    check_float("--grain-restore", grain_restore, true, true);
    check_float("--noise-restore", noise_restore, true, true);
    check_float("--show-noise", show_noise, true);
}

void QTGMCParams::resolve() {
    const int p = static_cast<int>(preset);
    if (p < 0 || p > 10) {
        throw std::invalid_argument("Invalid preset enum value");
    }
    validate();

    if (ez_denoise > 0.0f && ez_keep_grain > 0.0f) {
        throw std::invalid_argument("QTGMC: --ez-denoise and --ez-keep-grain cannot be used together");
    }

    // Idempotency: the SourceMatch block below swaps edi_mode / nn_size / n_neurons / edi_qual /
    // match_edi in place (and fills match_edi2 / match_tr2). Capture their raw user values on the
    // first call and restore them on every later call, so the whole resolution is recomputed from
    // identical inputs (a plain "skip if resolved" guard is not enough: the EdiMode preset default
    // below would overwrite the swapped main EDI on the 2nd call).
    if (!sm_resolved_) {
        sm_raw_edi_mode_   = edi_mode;
        sm_raw_nn_size_    = nn_size;
        sm_raw_n_neurons_  = n_neurons;
        sm_raw_edi_qual_   = edi_qual;
        sm_raw_match_edi_  = match_edi;
        sm_raw_match_edi2_ = match_edi2;
        sm_raw_match_tr2_  = match_tr2;
        sm_resolved_       = true;
    } else {
        edi_mode   = sm_raw_edi_mode_;
        nn_size    = sm_raw_nn_size_;
        n_neurons  = sm_raw_n_neurons_;
        edi_qual   = sm_raw_edi_qual_;
        match_edi  = sm_raw_match_edi_;
        match_edi2 = sm_raw_match_edi2_;
        match_tr2  = sm_raw_match_tr2_;
    }

    // Exact QTGMC.avsi preset tables (Placebo=0 .. Draft=10)
    //                                 Pla  VSlo Sler Slow Med  Fast Fter VFst SFst UFst Drft
    static constexpr int T_TR0[11]  = { 2,   2,   2,   2,   2,   2,   1,   1,   1,   1,   0 };
    static constexpr int T_TR1[11]  = { 2,   2,   2,   1,   1,   1,   1,   1,   1,   1,   1 };
    static constexpr int T_TR2[11]  = { 3,   2,   1,   1,   1,   0,   0,   0,   0,   0,   0 };
    static constexpr int T_Rep0[11] = { 4,   4,   4,   4,   3,   3,   0,   0,   0,   0,   0 };
    static constexpr int T_Rep1[11] = { 0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0 };
    static constexpr int T_Rep2[11] = { 4,   4,   4,   4,   4,   4,   4,   4,   3,   3,   0 };
    static constexpr int T_NNSz[11] = { 1,   1,   1,   1,   5,   5,   4,   4,   4,   4,   4 };
    static constexpr int T_NNeu[11] = { 2,   2,   1,   1,   1,   0,   0,   0,   0,   0,   0 };
    static constexpr int T_SMd[11]  = { 2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   0 };
    static constexpr int T_SLMd[11] = { 2,   2,   2,   2,   2,   2,   2,   2,   0,   0,   0 };
    static constexpr int T_SLRd[11] = { 3,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1 };
    static constexpr int T_Sbb[11]  = { 3,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0 };
    static constexpr int T_PP[11]   = { 3,   3,   3,   3,   3,   2,   2,   2,   1,   1,   0 };
    static constexpr int T_SPel[11] = { 2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1 };
    static constexpr int T_BS[11]   = {16,  16,  16,  16,  16,  16,  32,  32,  32,  32,  32 };
    static constexpr int T_SPrm[11] = { 2,   2,   2,   2,   2,   2,   2,   1,   1,   1,   1 };
    static constexpr bool T_CM[11]  = {true,true,true,false,false,false,false,false,false,false,false};
    static constexpr bool T_Prc[11] = {true,true,false,false,false,false,false,false,false,false,false};

    // Noise presets (QTGMC.avsi lines 342-347): Slower=0, Slow=1, Medium=2, Fast=3, Faster=4
    static constexpr Denoiser T_Den[5]  = { Denoiser::DFTTest, Denoiser::DFTTest, Denoiser::DFTTest, Denoiser::FFT3D, Denoiser::FFT3D };
    static constexpr bool     T_DMC[5]  = { true, true, false, false, false };
    static constexpr int      T_NTR[5]  = { 2, 1, 1, 1, 0 };
    static constexpr bool     T_Stab[5] = { true, true, true, false, false };

    if (tr0 < 0) tr0 = T_TR0[p];
    if (tr1 < 0) tr1 = T_TR1[p];
    // QTGMC.avsi:315,381 / qtgmc.py:509: TR2 defaults to at least 1 with SourceMatch,
    // but only when the user did not set TR2 explicitly (an explicit --tr2 0 is kept).
    const bool tr2_user = (tr2 >= 0);
    if (tr2 < 0) tr2 = T_TR2[p];
    if (!tr2_user && source_match > 0 && tr2 == 0) tr2 = 1;

    if (rep0 < 0) rep0 = (tr0 < 1) ? 0 : T_Rep0[p];
    if (rep1 < 0) rep1 = T_Rep1[p];
    if (rep2 < 0) rep2 = T_Rep2[p];
    auto clamp_rep = [](int r) -> int {
        if (r <= 0) return 0;
        if (r < 10) return r;
        int ed = std::clamp(r / 10, 0, 7);
        int od = std::clamp(r % 10, 0, 3);
        return ed * 10 + od;
    };
    rep0 = clamp_rep(rep0);
    rep1 = clamp_rep(rep1);
    rep2 = clamp_rep(rep2);

    if (!edi_mode_override) {
        if (p == 10) {
            edi_mode = EdiMode::Bob;
        } else if (p == 9) {
            edi_mode = EdiMode::RepYadif;   // QTGMC.avsi:320 (UltraFast -> "RepYadif")
        } else {
            edi_mode = nnedi3_weights_path.empty() ? EdiMode::EDI : EdiMode::NNEDI3;
        }
    }

    if (nn_size < 0)   nn_size   = T_NNSz[p];
    if (n_neurons < 0) n_neurons = T_NNeu[p];

    if (smode < 0) smode = T_SMd[p];
    if (sharpness >= 0.0f && sharpness == 0.0f) smode = 0;

    if (slmode < 0) slmode = (source_match > 0) ? 0 : T_SLMd[p];
    if (slrad < 0)  slrad  = T_SLRd[p];
    if (slrad <= 0) slmode = 0;

    if (sharpness < 0.0f) {
        sharpness = (smode == 0) ? 0.0f : (source_match > 0 ? 0.2f : 1.0f);
    }

    bool spatial_sl  = (slmode == 1 || slmode == 3);
    bool temporal_sl = (slmode == 2 || slmode == 4);
    float sharp_mul  = temporal_sl ? 2.0f : (spatial_sl ? 1.5f : 1.0f);
    sharp_adj = sharpness * (sharp_mul * (0.2f + tr1 * 0.15f + tr2 * 0.25f) + (smode == 1 ? 0.1f : 0.0f));

    if (sbb < 0) sbb = T_Sbb[p];
    if (smode == 0) sbb = 0;

    if (srch_clip_pp < 0) srch_clip_pp = T_PP[p];
    if (subpel < 0)       subpel       = T_SPel[p];
    if (subpel != 1 && subpel != 2 && subpel != 4) {
        throw std::invalid_argument("QTGMC: --subpel must be 1, 2, or 4");
    }
    if (block_size < 0)   block_size   = T_BS[p];
    if (block_size != 8 && block_size != 16 && block_size != 32) {
        throw std::invalid_argument("QTGMC: --block-size must be 8, 16, or 32");
    }
    if (overlap < 0)      overlap      = (p <= 6) ? (block_size / 2) : (block_size / 4);
    if (overlap < 0 || overlap > block_size / 2) {
        throw std::invalid_argument("QTGMC: overlap must be in [0, block_size / 2]");
    }
    if (search_param < 0) search_param = T_SPrm[p];
    if (search_param < 1) search_param = 1;
    if (!(luma_amp > 0.0f) || !std::isfinite(luma_amp)) {
        throw std::invalid_argument("QTGMC: --luma-amp must be finite and > 0");
    }
    if (!std::isfinite(luma_str)) {
        throw std::invalid_argument("QTGMC: --luma-str must be finite");
    }

    // D3=(c): ME Fusion + SourceMatch did not pass the D3 quality gate (Fusion+SM1 >= SM1 - 0.05 dB),
    // so the combination is rejected instead of silently running a lower-quality path
    if (source_match > 0 && me_fusion != MeFusionPreset::Off) {
        throw std::invalid_argument("QTGMC: --me-fusion cannot be combined with --source-match >= 1 "
                                    "(use --me-fusion off or --source-match 0)");
    }

    resolve_source_match(p);

    if (!chroma_motion_override) chroma_motion = T_CM[p];
    if (!precise_override)       precise       = T_Prc[p];

    if (lambda < 0.0f) {
        lambda = (true_motion ? 1000.0f : 100.0f) *
                 static_cast<float>(block_size * block_size) / 64.0f;
    }

    // Resolve Noise Processing settings (QTGMC.avsi lines 410-437)
    const int np = std::clamp(static_cast<int>(noise_preset), 0, 4);
    if (!denoiser_override)        denoiser        = T_Den[np];
    if (!denoise_mc_override)      denoise_mc      = T_DMC[np];
    if (noise_tr < 0)              noise_tr        = T_NTR[np];
    if (!stabilize_noise_override) stabilize_noise = T_Stab[np];

    // QTGMC.avsi:410-414 / qtgmc.py:531-537. noise_process < 0 means "not given by the user";
    // an explicit --noise-process 0 is >= 0 and is never overridden by the preset default.
    if (noise_process < 0) {
        if (ez_denoise > 0.0f)                                        noise_process = 1;
        else if (ez_keep_grain > 0.0f)                                noise_process = 2;
        else if (preset == Preset::Placebo || preset == Preset::VerySlow) noise_process = 2;
        else                                                          noise_process = 0;
    }
    if (show_noise > 0.0f) {
        noise_process = 2;
        noise_restore = 1.0f;
    }

    if (grain_restore < 0.0f) {
        if (ez_denoise > 0.0f)         grain_restore = 0.0f;
        else if (ez_keep_grain > 0.0f) grain_restore = 0.3f * std::sqrt(ez_keep_grain);
        else                           grain_restore = (noise_process == 1) ? 0.7f : (noise_process == 2 ? 0.3f : 0.0f);
    }
    if (noise_restore < 0.0f) {
        if (ez_denoise > 0.0f)         noise_restore = 0.0f;
        else if (ez_keep_grain > 0.0f) noise_restore = 0.1f * std::sqrt(ez_keep_grain);
        else                           noise_restore = (noise_process == 1) ? 0.3f : (noise_process == 2 ? 0.1f : 0.0f);
    }
    if (sigma < 0.0f) {
        if (ez_denoise > 0.0f)         sigma = ez_denoise;
        else if (ez_keep_grain > 0.0f) sigma = 4.0f * ez_keep_grain;
        else                           sigma = 2.0f;
    }

    if (noise_process == 0) {
        noise_tr        = 0;
        grain_restore   = 0.0f;
        noise_restore   = 0.0f;
        stabilize_noise = false;
    } else {
        if (grain_restore + noise_restore <= 0.0f) {
            stabilize_noise = false;
        }
    }

    // Clamp max_tr to [1..3] (supported MV radius); SLRad > 1 uses bComp3/fComp3 per QTGMC.avsi
    int needed_sl    = temporal_sl ? ((slrad > 1) ? 3 : 1) : 0;
    int needed_noise = (noise_process > 0 && denoise_mc) ? noise_tr : 0;
    int needed_stab  = stabilize_noise ? 1 : 0;
    // QTGMC.avsi:481 / qtgmc.py:592 include MatchTR2 in maxTR; it only drives MVs for SM >= 2,
    // so SM0 / SM1 keep their HEAD radius
    int needed_match = (source_match >= 2) ? match_tr2 : 0;
    max_tr = std::max({1, tr1, tr2, needed_sl, needed_noise, needed_stab, needed_match});
    if (max_tr > 3) max_tr = 3;

    if (fps_divisor < 1) {
        throw std::invalid_argument("QTGMC: --fps-divisor must be >= 1");
    }
}

// SourceMatch parameter resolution (QTGMC.avsi:263-291, 349-391 / qtgmc.py:397-413, 471-512).
// Runs after the main preset defaults; preset_idx is the main pNum (Placebo=0 .. Draft=10, the
// Preset enum values are the AVS/VS pNum indices 1:1).
void QTGMCParams::resolve_source_match(int preset_idx) {
    const int p = preset_idx;
    // MatchPreset / MatchPreset2 accept Placebo..UltraFast only (AVS: Assert(mpNum < 10))
    constexpr int kMaxMatchPreset = static_cast<int>(Preset::UltraFast);   // 9
    // Basic / refined source-match tables, indexed by mpNum (QTGMC.avsi:355-358, 371-374)
    //                                  Pla  VSlo Sler Slow Med  Fast Fter VFst SFst UFst
    static constexpr int T_MNNSz[10] = { 1,   1,   1,   1,   5,   5,   4,   4,   4,   4 };
    static constexpr int T_MNNeu[10] = { 2,   2,   1,   1,   1,   0,   0,   0,   0,   0 };
    static constexpr int T_MEdiQ[10] = { 1,   1,   1,   1,   1,   1,   1,   1,   1,   1 };

    auto check_mp = [&](int mp, const char* opt) {
        if (mp != -1 && (mp < 0 || mp > kMaxMatchPreset)) {
            throw std::invalid_argument(std::string("QTGMC: ") + opt +
                " must be Placebo..UltraFast (Draft is not supported for source-match)");
        }
    };
    check_mp(match_preset, "--match-preset");
    check_mp(match_preset2, "--match-preset2");
    if (match_tr2 != -1 && (match_tr2 < 0 || match_tr2 > 2)) {
        throw std::invalid_argument("QTGMC: --match-tr2 must be 0, 1, or 2");
    }
    if (match_tr2 < 0) match_tr2 = (source_match > 0) ? 1 : 0;   // QTGMC MatchTR2 default = 1

    match_edi2_is_default      = false;
    match_edi2_nnedi3_fallback = false;
    if (source_match == 0) {
        resolved_match_preset1 = -1;
        resolved_match_preset2 = -1;
        return;
    }

    if (preset == Preset::Draft) {
        throw std::invalid_argument(
            "QTGMC: --source-match cannot be used with --preset Draft "
            "(QTGMC: 'MatchPreset' cannot use a slower setting than 'Preset')");
    }
    const int mp1 = (match_preset >= 0) ? match_preset : std::min(p + 3, kMaxMatchPreset);
    if (mp1 < p) {
        throw std::invalid_argument(
            "QTGMC: --match-preset " + preset_name(static_cast<Preset>(mp1)) +
            " cannot use a slower setting than --preset " + preset_name(preset));
    }
    const int mp2 = (match_preset2 >= 0) ? match_preset2 : std::min(mp1 + 2, kMaxMatchPreset);
    resolved_match_preset1 = mp1;
    resolved_match_preset2 = mp2;

    // NN swap (QTGMC.avsi:349-363): the user's / preset's NNEDI3 settings go to the basic match,
    // the main interpolation uses the faster MatchPreset table
    match_nn_size   = nn_size;
    match_n_neurons = n_neurons;
    match_edi_qual  = edi_qual;
    nn_size   = T_MNNSz[mp1];
    n_neurons = T_MNNeu[mp1];
    edi_qual  = T_MEdiQ[mp1];

    // EdiMode swap (QTGMC.avsi:364-366): main = MatchEdi ?? (mpNum1 < 9 ? EdiMode : "Yadif"),
    // MatchEdi = the user's / preset's EdiMode
    const EdiMode temp_edi = edi_mode;
    edi_mode  = match_edi_override ? match_edi
                                   : ((mp1 < kMaxMatchPreset) ? temp_edi : EdiMode::Yadif);
    match_edi = temp_edi;

    // Refined match (QTGMC.avsi:368-374 / qtgmc.py:494-502, VS table: NNEDI3 for mpNum2 < 9,
    // "" (= Bob) for Ultra Fast)
    match_nn_size2   = T_MNNSz[mp2];
    match_n_neurons2 = T_MNNeu[mp2];
    match_edi_qual2  = T_MEdiQ[mp2];
    if (!match_edi2_override) {
        if (mp2 < kMaxMatchPreset) {
            match_edi2            = EdiMode::NNEDI3;
            match_edi2_is_default = true;
            // Missing nnedi3_weights.bin must not break a command that worked before
            // (e.g. --edi EDI --source-match 2): a preset-default MatchEdi2 falls back to EDI
            // (only when nothing else strictly needs NNEDI3: then the run fails with a clean
            // error instead of a pointless fallback warning first)
            if (source_match >= 2 && nnedi3_weights_path.empty() && !nnedi3_strictly_required()) {
                match_edi2                 = EdiMode::EDI;
                match_edi2_nnedi3_fallback = true;
            }
        } else {
            match_edi2 = EdiMode::Bob;
        }
    }
}

static std::string edi_desc(EdiMode m, int nn_size, int n_neurons, int qual) {
    std::string s = edi_mode_name(m);
    if (m == EdiMode::NNEDI3 || m == EdiMode::BwdifNnedi3) {
        static constexpr const char* NNSZ_STR[7] = {"8x6","16x6","32x6","48x6","8x4","16x4","32x4"};
        static constexpr int NNS_NUM[5] = {16, 32, 64, 128, 256};
        s += std::string("(") + NNSZ_STR[std::clamp(nn_size, 0, 6)] +
             ",nns=" + std::to_string(NNS_NUM[std::clamp(n_neurons, 0, 4)]) +
             ",q=" + std::to_string(qual) + ")";
    }
    return s;
}

static std::string compact_preset_name(int idx) {
    std::string s = preset_name(static_cast<Preset>(idx));
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

std::string QTGMCParams::summary() const {
    std::ostringstream oss;
    oss << "Preset=" << preset_name(preset)
        << " | EdiMode=" << edi_mode_name(edi_mode);
    if (edi_mode == EdiMode::NNEDI3 || edi_mode == EdiMode::BwdifNnedi3) {
        static constexpr const char* NNSZ_STR[7] = {"8x6","16x6","32x6","48x6","8x4","16x4","32x4"};
        static constexpr int NNS_NUM[5] = {16, 32, 64, 128, 256};
        oss << "(" << NNSZ_STR[std::clamp(nn_size, 0, 6)]
            << ",nns=" << NNS_NUM[std::clamp(n_neurons, 0, 4)]
            << ",q=" << edi_qual
            << ",pscrn=" << nn_pscrn << ")";
    }
    oss << " | TR0/1/2=" << tr0 << "/" << tr1 << "/" << tr2
        << " | Rep0/1/2=" << rep0 << "/" << rep1 << "/" << rep2
        << " | BS=" << block_size << " OV=" << overlap << " SubPel=" << subpel
        << (refine_motion ? " RefineME=1" : "")
        << " | SrchPP=" << srch_clip_pp << " LumaStr=" << luma_str << " CM=" << (chroma_motion ? 1 : 0)
        << " | SMode=" << smode << " SLMode=" << slmode << " SLRad=" << slrad
        << " Sbb=" << sbb << " Sharp=" << sharpness;
    if (sv_thin > 0.0f) oss << " SVThin=" << sv_thin;
    if (border)         oss << " Border=1";
    if (noise_process > 0) {
        oss << " | Noise=" << noise_process << "(" << denoiser_name(denoiser)
            << ",sig=" << sigma << ",TR=" << noise_tr
            << ",MC=" << (denoise_mc ? 1 : 0)
            << ",GR=" << grain_restore << ",NR=" << noise_restore
            << ",Stab=" << (stabilize_noise ? 1 : 0)
            << ",UV=" << (chroma_noise ? 1 : 0) << ")";
    }
    if (me_fusion != MeFusionPreset::Off) {
        oss << " | MEFusion=" << me_fusion_name(me_fusion)
            << "(" << fusion_mode_name(fusion_mode) << ")";
    }
    oss << " | SrcMatch=" << source_match << " Lossless=" << lossless
        << " | FPSDiv=" << fps_divisor;
    if (source_match > 0) {
        // Resolved source-match settings (main EdiMode above is the swapped MatchPreset one)
        oss << " | SM: MatchTR2=" << match_tr2
            << " MatchEdi=" << edi_desc(match_edi, match_nn_size, match_n_neurons, match_edi_qual);
        oss << " MatchEdi2=" << edi_desc(match_edi2, match_nn_size2, match_n_neurons2, match_edi_qual2)
            << (match_edi2_nnedi3_fallback ? "(no-weights-fallback)" : "");
        oss << " MP=" << compact_preset_name(resolved_match_preset1)
            << "/" << compact_preset_name(resolved_match_preset2);
    }
    return oss.str();
}

} // namespace qtgmc
