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

void QTGMCParams::resolve() {
    const int p = static_cast<int>(preset);
    if (p < 0 || p > 10) {
        throw std::invalid_argument("Invalid preset enum value");
    }

    if (ez_denoise > 0.0f && ez_keep_grain > 0.0f) {
        throw std::invalid_argument("QTGMC: --ez-denoise and --ez-keep-grain cannot be used together");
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

    tr0 = std::clamp(tr0, 0, 2);
    tr1 = std::clamp(tr1, 0, 2);
    tr2 = std::clamp(tr2, 0, 3);

    if (rep0 < 0) rep0 = (tr0 < 1) ? 0 : T_Rep0[p];
    if (rep1 < 0) rep1 = T_Rep1[p];
    if (rep2 < 0) rep2 = T_Rep2[p];
    auto clamp_rep = [](int r) -> int {
        if (r <= 0) return 0;
        if (r < 10) return std::min(r, 7);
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
    srch_clip_pp = std::clamp(srch_clip_pp, 0, 3);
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
    source_match = std::clamp(source_match, 0, 3);
    lossless     = std::clamp(lossless, 0, 2);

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
    noise_process = std::clamp(noise_process, 0, 2);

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
        noise_tr = std::clamp(noise_tr, 0, 2);
        if (grain_restore + noise_restore <= 0.0f) {
            stabilize_noise = false;
        }
    }

    // Clamp max_tr to [1..3] (supported MV radius); SLRad > 1 uses bComp3/fComp3 per QTGMC.avsi
    int needed_sl    = temporal_sl ? ((slrad > 1) ? 3 : 1) : 0;
    int needed_noise = (noise_process > 0 && denoise_mc) ? noise_tr : 0;
    int needed_stab  = stabilize_noise ? 1 : 0;
    max_tr = std::max({1, tr1, tr2, needed_sl, needed_noise, needed_stab});
    if (max_tr > 3) max_tr = 3;

    if (fps_divisor < 1) {
        throw std::invalid_argument("QTGMC: --fps-divisor must be >= 1");
    }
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
    return oss.str();
}

} // namespace qtgmc
