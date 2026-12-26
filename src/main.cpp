#include "qtgmc_gpu_api.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "qtgmc_arch.hpp"
#include "qtgmc_autotune.hpp"
#include "qtgmc_config.hpp"
#include "qtgmc_io.hpp"
#include "qtgmc_pipeline.hpp"
#include "qtgmc_platform.hpp"

using namespace qtgmc;

static void print_usage(const char* prog) {
    std::cerr <<
        "qtgmc-hip - Standalone GPU Deinterlacer (AMD ROCm/HIP RDNA 1-4 & NVIDIA CUDA)\n\n"
        "Usage:\n"
        "  " << prog << " -i <input> -o <output> [options]\n"
        "  " << prog << " --benchmark [options]\n\n"
        "I/O Options:\n"
        "  -i, --input <path>        Input video (any FFmpeg format, .y4m, or '-' for Y4M stdin)\n"
        "  -o, --output <path>       Output video (.mkv/.mp4/.y4m, or '-' for Y4M stdout)\n"
        "  --codec <name>            FFmpeg output encoder (default: libx264, e.g. ffv1, libx265)\n"
        "  --crf <int>               Encoder CRF quality (default: 16)\n"
        "  --order <auto|tff|bff>    Field order (default: auto -> TFF)\n"
        "  --fps-divisor <1|2>       1 = double-rate 50p/59.94p (default), 2 = same-rate 25p/29.97p\n\n"
        "QTGMC Core Options:\n"
        "  --preset <name>           Placebo | VerySlow | Slower (default) | Slow | Medium |\n"
        "                            Fast | Faster | VeryFast | SuperFast | UltraFast | Draft\n"
        "  --edi <mode>              NNEDI3 (default if weights found) | BWDIF+NNEDI3 | BWDIF+EDI |\n"
        "                            EDI | BWDIF | Yadif | RepYadif | Bob\n"
        "                            (RepYadif = Yadif repaired against Bob, UltraFast default;\n"
        "                             Yadif = plain Yadif without Bob repair)\n"
        "  --nnedi3-weights <path>   Path to nnedi3_weights.bin (auto-detected if omitted)\n"
        "  --nsize <0..6>            NNEDI3 window (0:8x6 1:16x6 2:32x6 3:48x6 4:8x4 5:16x4 6:32x4)\n"
        "  --nns <0..4>              NNEDI3 neurons (0:16 1:32 2:64 3:128 4:256)\n"
        "  --qual <1|2>              NNEDI3 quality ensemble passes (default: 1)\n"
        "  --pscrn <0..4>            NNEDI3 prescreener (0:none 1:old 2:newL0 [default] 3:L1 4:L2)\n"
        "  --etype <0|1>             NNEDI3 error model (0:ABS [default] 1:MSE)\n"
        "  --tr0 <0..2>              Pre-filter binomial radius\n"
        "  --tr1 <0..2>              Motion-compensated binomial radius\n"
        "  --tr2 <0..3>              Final MDegrain radius\n"
        "  --rep0 <0..7>             Pre-filter shimmer repair\n"
        "  --rep2 <0..7>             Final shimmer repair\n"
        "  --sharpness <float>       Resharpen strength (default: 1.0)\n"
        "  --svthin <float>          Thin 1px widened horizontal edges (default: 0.0, e.g. 0.5-1.0)\n"
        "  --luma-str <float>        DitherLumaRebuild shadow boost on ME clip (default: 2.0, 1.0=off)\n"
        "  --luma-amp <float>        DitherLumaRebuild curve amplitude (default: 0.0625)\n"
        "  --refine-motion           Enable MRecalculate 2nd ME pass at half block size\n"
        "  --subpel <1|2|4>          Motion estimation precision (1=FPEL, 2=HPEL, 4=QPEL)\n"
        "  --block-size <8|16|32>    Motion estimation block size\n"
        "  --source-match <0..3>     SourceMatch refinement passes (0=off, 1=basic, 2=refined, 3=2x refined)\n"
        "  --match-enhance <float>   SourceMatch=2/3 pre-sharpen enhance (default: 0.5)\n"
        "  --match-preset <preset>   SourceMatch main-interpolation preset, Placebo..UltraFast, not slower\n"
        "                            than --preset (default: 3 steps faster than --preset)\n"
        "  --match-preset2 <preset>  SourceMatch=2/3 refined-match preset (default: 2 steps faster than\n"
        "                            --match-preset)\n"
        "  --match-edi <mode>        SourceMatch main-interpolation EDI (default: --edi mode, Yadif when\n"
        "                            the match preset is UltraFast); --edi then drives the basic match\n"
        "  --match-edi2 <mode>       SourceMatch=2/3 refined-match EDI (default: NNEDI3, Bob when\n"
        "                            --match-preset2 is UltraFast)\n"
        "  --match-tr2 <0|1|2>       SourceMatch=2/3 refined-match temporal radius (default: 1)\n"
        "  --lossless <0|1|2>        Lossless source-field injection (default: 0)\n"
        "  --border                  Pad 4 rows top & bottom during processing (prevents border flicker)\n\n"
        "GPU Noise Processing (QTGMC NoiseProcess / EZDenoise / EZKeepGrain):\n"
        "  --ez-denoise <float>      Easy denoise strength (e.g. 1.5 - 4.0, sets NoiseProcess=1)\n"
        "  --ez-keep-grain <float>   Easy grain preservation (e.g. 0.5 - 1.5, sets NoiseProcess=2)\n"
        "  --noise-process <0|1|2>   0=off, 1=denoise before deint, 2=extract & restore grain\n"
        "  --noise-preset <name>     Faster | Fast (default) | Medium | Slow | Slower\n"
        "  --denoiser <name>         fft3d (3D-FFT Wiener) | dfttest (3D-DFT) | nlmeans (3D NLM)\n"
        "  --sigma <float>           Denoiser strength (default: 2.0)\n"
        "  --noise-tr <0|1|2>        Denoiser temporal radius (T=1, 3, or 5 frames)\n"
        "  --denoise-mc              Enable motion-compensated temporal denoising\n"
        "  --no-denoise-mc           Disable motion-compensated temporal denoising\n"
        "  --chroma-noise            Also denoise & restore U/V chroma planes\n"
        "  --grain-restore <float>   Fine detail/grain restored before TR2\n"
        "  --noise-restore <float>   Remaining grain restored after TR2\n"
        "  --stabilize-noise         Motion-compensated temporal noise stabilization\n"
        "  --no-stabilize-noise      Disable it even if --noise-preset enables it\n"
        "  --show-noise <float>      Visualize extracted noise amplified around gray 128\n\n"
        "M_QTGMC Multi-Pass ME Fusion (Shared EDI & Pyramids on GPU):\n"
        "  --me-fusion <preset>      off (default) | low (2x) | medium (4x M_QTGMC) | high (8x)\n"
        "  --fusion-mode <mode>      mostdiff (smode=0, sharpest) | median (smode=1) | adaptive\n\n"
        "Auto-Tune (analyses the source, tries a few settings on it, then picks field order and settings):\n"
        "  --auto                    Analyse the input, then encode with the recommended settings. Progressive or\n"
        "                            3:2 telecined input stops with exit code 3 before the output is opened\n"
        "  --auto-dry-run            Analyse and print the settings only. Needs no -o; without a GPU the trial runs\n"
        "                            are left out. Exit code: 0 = confident, 2 = low confidence,\n"
        "                            3 = QTGMC is the wrong tool, 1 = error\n"
        "  --auto-json <path|->      Also write the full report as JSON ('-' = stdout)\n"
        "  --auto-budget <level>     fast | balanced (default) | thorough: how much is read and tried\n"
        "  --auto-grain <policy>     auto (default: never denoises, only suggests it) | keep | denoise\n"
        "  --auto-force              Continue with progressive or telecined input\n"
        "                            Every QTGMC option given explicitly (--preset, --order, ...) is kept as is\n\n"
        "GPU & Benchmark Options:\n"
        "  --device <id>             GPU device index (default: 0)\n"
        "  --profile                 Print per-stage GPU timings\n"
        "  --benchmark               Run synthetic GPU benchmark (no disk I/O)\n"
        "  --bench-size <WxH>        Benchmark resolution (default: 1920x1080)\n"
        "  --bench-frames <N>        Benchmark interlaced frame count (default: 120)\n"
        "  -h, --help                Show this help message\n";
}

static bool starts_with_space(const std::string& v) {
    return !v.empty() && std::isspace(static_cast<unsigned char>(v[0]));
}

// The whole value must be a number: std::stoi / std::stof alone accept "2abc" and " 2", and report "stoi" on "abc"
static int parse_int(const std::string& opt, const std::string& v) {
    size_t used = 0;
    int out = 0;
    try { out = std::stoi(v, &used); } catch (const std::exception&) { used = 0; }
    if (used == 0 || used != v.size() || starts_with_space(v)) {
        throw std::invalid_argument(opt + " expects an integer, got '" + v + "'");
    }
    return out;
}

static float parse_float(const std::string& opt, const std::string& v) {
    size_t used = 0;
    float out = 0.0f;
    try { out = std::stof(v, &used); } catch (const std::exception&) { used = 0; }
    if (used == 0 || used != v.size() || starts_with_space(v) || !std::isfinite(out)) {
        throw std::invalid_argument(opt + " expects a finite number, got '" + v + "'");
    }
    return out;
}

// Path of a local file as FFmpeg opens it: its file protocol drops a leading "file:" and uses the rest verbatim
static std::filesystem::path local_path(const std::string& arg) {
    return utf8_to_path(arg.rfind("file:", 0) == 0 ? arg.substr(5) : arg);
}

static bool names_same_file(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty() || a == "-" || b == "-") return false;
    return qtgmc::same_file(local_path(a), local_path(b));
}

static void check_output_is_not_input(const std::string& input, const std::string& output) {
    if (names_same_file(input, output)) {
        throw std::invalid_argument("Input and output are the same file, which would destroy the source: " + output);
    }
}

static void write_report(const std::string& path, const std::string& json) {
    const bool to_stdout = path == "-";
    std::FILE* fp = to_stdout ? stdout : fopen_utf8(path, "wb");
    if (!fp) throw std::runtime_error("Cannot open the Auto-Tune report file: " + path);
    if (to_stdout) set_binary_mode(fp);   // Windows: the same bytes as in a file, no LF -> CRLF
    bool ok = std::fwrite(json.data(), 1, json.size(), fp) == json.size();
    ok = std::fflush(fp) == 0 && ok;
    if (!to_stdout) ok = std::fclose(fp) == 0 && ok;
    if (!ok) throw std::runtime_error("Failed to write the Auto-Tune report: " + path);
}

static void print_gpu_info(int device_id) {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
#if defined(QTGMC_BACKEND_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
    const char* cu_lbl   = "SMs";
    const char* wave_lbl = "Warp";
#else
    const char* cu_lbl   = "CUs";
    const char* wave_lbl = "Wavefront";
#endif
    std::cerr << "[GPU " << device_id << "] " << prop.name
              << " (" << arch::format_gpu_arch(prop)
              << ", " << prop.multiProcessorCount
              << " " << cu_lbl << ", " << wave_lbl << " " << prop.warpSize << ", "
              << (prop.totalGlobalMem / (1024 * 1024)) << " MiB VRAM)\n";
}

static void print_profile(const PipelineStats& st, bool show_stages) {
    double fps_fields = (st.ms_total_wall > 0.0)
                            ? (static_cast<double>(st.frames_output) * 1000.0 / st.ms_total_wall)
                            : 0.0;
    std::cerr << std::fixed << std::setprecision(2);
    std::cerr << "[Done] Processed " << st.fields_processed << " fields -> "
              << st.frames_output << " output frames in "
              << (st.ms_total_wall / 1000.0) << " s (" << fps_fields << " out-fps)\n";

    if (show_stages && st.fields_processed > 0) {
        double nf = static_cast<double>(st.fields_processed);
        double gpu_sum = st.ms_h2d_unpack + st.ms_spatial_edi + st.ms_prefilter_pyr +
                         st.ms_denoise + st.ms_motion_est + st.ms_tr1_post +
                         st.ms_me_fusion + st.ms_tr2_final + st.ms_pack_d2h;
        std::cerr << "  GPU Stage Breakdown (ms total | ms/field | %):\n";
        auto row = [&](const char* name, double ms) {
            if (ms <= 0.0001) return;
            double pct = gpu_sum > 0.0 ? (100.0 * ms / gpu_sum) : 0.0;
            std::cerr << "    " << std::left << std::setw(20) << name
                      << std::right << std::setw(9) << ms << " ms | "
                      << std::setw(6) << (ms / nf) << " ms/fld | "
                      << std::setw(5) << pct << "%\n";
        };
        row("H2D + Unpack",      st.ms_h2d_unpack);
        row("Spatial Bob+EDI",   st.ms_spatial_edi);
        row("Prefilter + Pyr",   st.ms_prefilter_pyr);
        row("GPU Denoise",       st.ms_denoise);
        row("Motion Estimation", st.ms_motion_est);
        row("TR1 + Post (C)",    st.ms_tr1_post);
        row("ME Fusion Select",  st.ms_me_fusion);
        row("TR2 + Final (D)",   st.ms_tr2_final);
        row("Pack + D2H",        st.ms_pack_d2h);
    }
}

// The CLI body. argv is UTF-8 on every platform (on Windows via the wmain shim below), which is
// what FFmpeg (avformat_open_input / avio_open) and the qtgmc_platform path helpers expect.
static int qtgmc_main(int argc, char** argv) {
    try {
        std::string input_path;
        std::string output_path;
        std::string codec_name;
        int crf          = 16;
        int device_id    = 0;
        bool profile     = false;
        bool benchmark   = false;
        int bench_w      = 1920;
        int bench_h      = 1080;
        int bench_frames = 120;
        bool auto_encode  = false;
        bool auto_dry_run = false;
        std::string auto_json;
        std::string auto_option;   // an --auto-* option that needs --auto or --auto-dry-run
        AutoTuneOptions tune;

        QTGMCParams params;

        auto need_val = [&](int& i) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + argv[i]);
            return argv[++i];
        };
        auto int_val = [&](int& i) {
            const std::string opt = argv[i];
            return parse_int(opt, need_val(i));
        };
        auto float_val = [&](int& i) {
            const std::string opt = argv[i];
            return parse_float(opt, need_val(i));
        };

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "-i" || arg == "--input") {
                input_path = need_val(i);
            } else if (arg == "-o" || arg == "--output") {
                output_path = need_val(i);
            } else if (arg == "--codec") {
                codec_name = need_val(i);
            } else if (arg == "--crf") {
                crf = int_val(i);
            } else if (arg == "--order") {
                const std::string o = need_val(i);
                std::string lo = o;
                std::transform(lo.begin(), lo.end(), lo.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lo == "tff")       params.field_order = FieldOrder::TFF;
                else if (lo == "bff")  params.field_order = FieldOrder::BFF;
                else if (lo == "auto") params.field_order = FieldOrder::Auto;
                else throw std::invalid_argument("--order must be auto, tff, or bff (got '" + o + "')");
            } else if (arg == "--fps-divisor") {
                params.fps_divisor = int_val(i);
            } else if (arg == "--preset") {
                const std::string name = need_val(i);
                std::string low = name;
                std::transform(low.begin(), low.end(), low.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (low == "auto") {
                    throw std::invalid_argument("--preset auto does not exist: use --auto (or --auto-dry-run) to have "
                                                "the settings chosen for the source");
                }
                params.preset = parse_preset(name);
            } else if (arg == "--edi") {
                params.edi_mode = parse_edi_mode(need_val(i));
                params.edi_mode_override = true;
                tune.locks.edi = true;
            } else if (arg == "--nnedi3-weights") {
                params.nnedi3_weights_path = need_val(i);
            } else if (arg == "--nsize") {
                params.nn_size = int_val(i);
            } else if (arg == "--nns") {
                params.n_neurons = int_val(i);
            } else if (arg == "--qual") {
                params.edi_qual = int_val(i);
            } else if (arg == "--pscrn") {
                params.nn_pscrn = int_val(i);
            } else if (arg == "--etype") {
                params.nn_etype = int_val(i);
            } else if (arg == "--tr0") {
                params.tr0 = int_val(i);
            } else if (arg == "--tr1") {
                params.tr1 = int_val(i);
            } else if (arg == "--tr2") {
                params.tr2 = int_val(i);
            } else if (arg == "--rep0") {
                params.rep0 = int_val(i);
            } else if (arg == "--rep2") {
                params.rep2 = int_val(i);
            } else if (arg == "--sharpness") {
                params.sharpness = float_val(i);
                tune.locks.sharpness = true;
            } else if (arg == "--svthin") {
                params.sv_thin = float_val(i);
            } else if (arg == "--luma-str") {
                params.luma_str = float_val(i);
            } else if (arg == "--luma-amp") {
                params.luma_amp = float_val(i);
            } else if (arg == "--refine-motion") {
                params.refine_motion = true;
                tune.locks.refine_motion = true;
            } else if (arg == "--subpel") {
                params.subpel = int_val(i);
            } else if (arg == "--block-size") {
                params.block_size = int_val(i);
            } else if (arg == "--source-match") {
                params.source_match = int_val(i);
                tune.locks.source_match = true;
            } else if (arg == "--match-preset") {
                const Preset mp = parse_preset(need_val(i));
                if (mp == Preset::Draft) {
                    throw std::invalid_argument("--match-preset must be Placebo..UltraFast (Draft is not supported)");
                }
                params.match_preset = static_cast<int>(mp);
            } else if (arg == "--match-preset2") {
                const Preset mp = parse_preset(need_val(i));
                if (mp == Preset::Draft) {
                    throw std::invalid_argument("--match-preset2 must be Placebo..UltraFast (Draft is not supported)");
                }
                params.match_preset2 = static_cast<int>(mp);
            } else if (arg == "--match-edi") {
                params.match_edi = parse_edi_mode(need_val(i));
                params.match_edi_override = true;
            } else if (arg == "--match-edi2") {
                params.match_edi2 = parse_edi_mode(need_val(i));
                params.match_edi2_override = true;
            } else if (arg == "--match-tr2") {
                const std::string v = need_val(i);
                if (v != "0" && v != "1" && v != "2") {
                    throw std::invalid_argument("--match-tr2 must be 0, 1, or 2 (got '" + v + "')");
                }
                params.match_tr2 = std::stoi(v);
            } else if (arg == "--match-enhance") {
                params.match_enhance = float_val(i);
            } else if (arg == "--lossless") {
                params.lossless = int_val(i);
                tune.locks.lossless = true;
            } else if (arg == "--border") {
                params.border = true;
            } else if (arg == "--ez-denoise") {
                params.ez_denoise = float_val(i);
                tune.noise_pinned = true;
            } else if (arg == "--ez-keep-grain") {
                params.ez_keep_grain = float_val(i);
                tune.noise_pinned = true;
            } else if (arg == "--noise-process") {
                params.noise_process = int_val(i);
                tune.noise_pinned = true;
            } else if (arg == "--noise-preset") {
                params.noise_preset = parse_noise_preset(need_val(i));
            } else if (arg == "--denoiser") {
                params.denoiser = parse_denoiser(need_val(i));
                params.denoiser_override = true;
            } else if (arg == "--sigma") {
                params.sigma = float_val(i);
            } else if (arg == "--noise-tr") {
                params.noise_tr = int_val(i);
            } else if (arg == "--denoise-mc") {
                params.denoise_mc = true;
                params.denoise_mc_override = true;
            } else if (arg == "--no-denoise-mc") {
                params.denoise_mc = false;
                params.denoise_mc_override = true;
            } else if (arg == "--chroma-noise") {
                params.chroma_noise = true;
                tune.locks.chroma_noise = true;
            } else if (arg == "--grain-restore") {
                params.grain_restore = float_val(i);
            } else if (arg == "--noise-restore") {
                params.noise_restore = float_val(i);
            } else if (arg == "--stabilize-noise") {
                params.stabilize_noise = true;
                params.stabilize_noise_override = true;
            } else if (arg == "--no-stabilize-noise") {
                params.stabilize_noise = false;
                params.stabilize_noise_override = true;
            } else if (arg == "--show-noise") {
                params.show_noise = float_val(i);
                tune.noise_pinned = true;
            } else if (arg == "--me-fusion") {
                params.me_fusion = parse_me_fusion(need_val(i));
            } else if (arg == "--fusion-mode") {
                params.fusion_mode = parse_fusion_mode(need_val(i));
            } else if (arg == "--auto") {
                auto_encode = true;
            } else if (arg == "--auto-dry-run") {
                auto_dry_run = true;
            } else if (arg == "--auto-json") {
                auto_json = need_val(i);
                if (auto_json.empty()) throw std::invalid_argument("--auto-json needs a file name or '-'");
                auto_option = arg;
            } else if (arg == "--auto-budget") {
                tune.budget = parse_auto_budget(need_val(i));
                auto_option = arg;
            } else if (arg == "--auto-grain") {
                tune.grain = parse_grain_policy(need_val(i));
                auto_option = arg;
            } else if (arg == "--auto-challenge") {
                tune.challenge = true;   // not in the usage text: only tests/autotune/validate_autotune.py needs it
                auto_option = arg;
            } else if (arg == "--auto-force") {
                tune.force = true;
                auto_option = arg;
            } else if (arg == "--device") {
                device_id = int_val(i);
            } else if (arg == "--profile") {
                profile = true;
            } else if (arg == "--benchmark") {
                benchmark = true;
            } else if (arg == "--bench-size") {
                std::string sz = need_val(i);
                auto xpos = sz.find('x');
                if (xpos == std::string::npos) xpos = sz.find('X');
                if (xpos == std::string::npos) throw std::invalid_argument("Invalid --bench-size, use WxH");
                bench_w = parse_int(arg, sz.substr(0, xpos));
                bench_h = parse_int(arg, sz.substr(xpos + 1));
                if (bench_w < 1 || bench_h < 2) {
                    throw std::invalid_argument("--bench-size needs a width >= 1 and a height >= 2 (got '" + sz + "')");
                }
            } else if (arg == "--bench-frames") {
                bench_frames = int_val(i);
                if (bench_frames < 1 || bench_frames > INT_MAX / 2) {
                    throw std::invalid_argument("--bench-frames must be >= 1");
                }
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        // ---- Auto-Tune: checked and run before anything is written. The analysis itself needs no GPU ----
        const bool auto_tuned = auto_encode || auto_dry_run;
        if (!auto_tuned && !auto_option.empty()) {
            throw std::invalid_argument(auto_option + " needs --auto or --auto-dry-run");
        }
        std::unique_ptr<VideoReader> reader;
        if (auto_tuned) {
            if (benchmark) throw std::invalid_argument("--auto and --auto-dry-run cannot be combined with --benchmark");
            if (input_path.empty() || (output_path.empty() && !auto_dry_run)) {
                print_usage(argv[0]);
                return 1;
            }
            if (device_id < 0) throw std::invalid_argument("--device must be >= 0");
            if (tune.challenge && !auto_dry_run) {
                throw std::invalid_argument("--auto-challenge adds settings that are meant to be bad: it needs --auto-dry-run");
            }
            if (!auto_dry_run) {
                check_output_is_not_input(input_path, output_path);
                require_gpu_device(device_id);   // fail before the analysis, not after it
                if (auto_json == "-" && output_path == "-") {
                    throw std::invalid_argument("--auto-json - and -o - cannot both write to stdout");
                }
            }
            if (names_same_file(auto_json, input_path) || (!auto_dry_run && names_same_file(auto_json, output_path))) {
                throw std::invalid_argument("--auto-json must not name the input or output file: " + auto_json);
            }

            tune.params = params;   // as given by the user: params.resolve() rewrites settings in place
            {
                QTGMCParams check = params;   // contradicting options fail now, not after the analysis
                if (check.nnedi3_weights_path.empty()) check.nnedi3_weights_path = find_default_nnedi3_weights(argv[0]);
                tune.weights_path = check.nnedi3_weights_path;
                tune.device_id = device_id;
                check.resolve();
            }
            AutoInput in = AutoInput::open(input_path, tune.budget);
            AutoTuneResult tuned = auto_tune(*in.probe, tune);
            tuned.source_name = input_path;
            in.probe.reset();

            std::istringstream report(to_text(tuned));
            for (std::string line; std::getline(report, line);) std::cerr << "[Auto] " << line << "\n";
            if (!auto_json.empty()) write_report(auto_json, to_json(tuned));
            if (tuned.stop()) {
                std::cerr << "[Auto] " << (auto_dry_run ? "" : "Nothing was written. ")
                          << "Use --auto-force to deinterlace it anyway.\n";
                return tuned.exit_code();
            }
            std::string extra;
            if (!codec_name.empty()) extra += " --codec " + shell_quote(codec_name);
            if (crf != 16)           extra += " --crf " + std::to_string(crf);
            std::string vs_call = to_vs_call(tuned.params);
            if (device_id != 0) {
                extra += " --device " + std::to_string(device_id);
                vs_call.insert(vs_call.size() - 1, ", DeviceId=" + std::to_string(device_id));
            }
            std::cerr << "CLI: qtgmc-hip -i " << shell_quote(input_path) << " -o "
                      << shell_quote(output_path.empty() ? "output.mkv" : output_path) << " "
                      << to_cli(tuned.params) << extra << "\n"
                      << "VS:  clip = " << vs_call << "\n";
            if (auto_dry_run) return tuned.exit_code();

            params = tuned.params;
            reader = std::move(in.reader);
        }

        // Probe first: without a GPU driver the only runtime call made is *GetDeviceCount (Windows
        // CUDA: static cudart + no nvcuda.dll -> cudaSetDevice/cudaGetErrorString as the first call
        // ended in 0xC0000005 instead of this clean "[Error] no GPU device found (...)", exit code 1)
        if (device_id < 0) throw std::invalid_argument("--device must be >= 0");
        require_gpu_device(device_id);
        HIP_CHECK(hipSetDevice(device_id));
        print_gpu_info(device_id);
        if (params.nnedi3_weights_path.empty()) {
            params.nnedi3_weights_path = find_default_nnedi3_weights(argv[0]);
        }
        params.resolve();
        if (params.match_edi2_nnedi3_fallback) {
            std::cerr << "[Warning] nnedi3_weights.bin not found: SourceMatch MatchEdi2 falls back from "
                         "NNEDI3 to EDI (pass --nnedi3-weights <path> or --match-edi2 <mode>)\n";
        }
        // Printed once the pipeline exists: its constructor may still replace MatchEdi2 (unusable weights)
        auto print_config = [](const QtgmcPipeline& pipe) {
            std::cerr << "[Config] " << pipe.params().summary() << "\n";
        };

        if (benchmark) {
            VideoFormat fmt;
            fmt.width   = bench_w;
            fmt.height  = bench_h;
            fmt.fps_num = 30000;
            fmt.fps_den = 1001;
            fmt.fmt     = PixelFormat::YUV420P;
            fmt.order   = (params.field_order == FieldOrder::BFF) ? FieldOrder::BFF : FieldOrder::TFF;

            QtgmcPipeline pipe(fmt, params, profile, device_id);
            print_config(pipe);
            std::cerr << "[Benchmark] " << fmt.width << "x" << fmt.height
                      << " YUV420P, " << bench_frames << " interlaced frames ("
                      << (bench_frames * 2 / params.fps_divisor) << " output frames)...\n";

            PipelineStats st = pipe.run_benchmark(bench_frames);
            print_profile(st, profile);
            return 0;
        }

        if (input_path.empty() || output_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        check_output_is_not_input(input_path, output_path);

        if (!reader) reader = VideoReader::open(input_path);
        VideoFormat in_fmt  = reader->format();
        if (params.field_order != FieldOrder::Auto) in_fmt.order = params.field_order;
        VideoFormat out_fmt = in_fmt;
        {
            int64_t num = static_cast<int64_t>(in_fmt.fps_num) * 2;
            int64_t den = static_cast<int64_t>(in_fmt.fps_den) * params.fps_divisor;
            int64_t g   = std::gcd(num, den);
            if (g > 1) { num /= g; den /= g; }
            out_fmt.fps_num = static_cast<int>(num);
            out_fmt.fps_den = static_cast<int>(den);
        }

        std::cerr << "[Input]  " << in_fmt.width << "x" << in_fmt.height
                  << " @ " << in_fmt.fps_num << "/" << in_fmt.fps_den
                  << " fps (" << in_fmt.bit_depth() << "-bit, "
                  << (in_fmt.order == FieldOrder::BFF ? "BFF" : "TFF") << ")\n";

        // Pipeline and staging first: a rejected setting or failed allocation must not truncate the output file
        QtgmcPipeline pipe(in_fmt, params, profile, device_id);
        print_config(pipe);

        struct ScopedPinnedFrame {
            PinnedHostFrame frame;
            ~ScopedPinnedFrame() { frame.free(); }
        } host_in;
        host_in.frame.alloc(in_fmt);

        auto writer = VideoWriter::open(output_path, out_fmt, codec_name, crf);

        auto t0 = std::chrono::steady_clock::now();
        int64_t in_frames  = 0;
        int64_t total_hint = reader->total_frames_hint();

        auto on_out = [&](const PinnedHostFrame& out_frame, int64_t /*field_idx*/) {
            writer->write_frame(out_frame);
        };

        // A damaged input still delivers every frame read before the damage, then exits with an error
        std::string read_error;
        auto read_next = [&]() {
            try {
                return reader->read_frame(host_in.frame);
            } catch (const std::exception& e) {
                read_error = e.what();
                return false;
            }
        };

        while (read_next()) {
            pipe.push_interlaced_frame(host_in.frame, on_out);
            in_frames++;
            if ((in_frames % 50) == 0) {
                auto now = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(now - t0).count();
                double out_fps = (sec > 0.0) ? (static_cast<double>(pipe.stats().frames_output) / sec) : 0.0;
                std::cerr << "\r[Progress] " << in_frames;
                if (total_hint > 0) std::cerr << "/" << total_hint;
                std::cerr << " in-frames (" << std::fixed << std::setprecision(1)
                          << out_fps << " out-fps)   " << std::flush;
            }
        }
        pipe.flush(on_out);
        writer->finish();

        auto t1 = std::chrono::steady_clock::now();
        PipelineStats st = pipe.stats();
        st.ms_total_wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (in_frames >= 50) std::cerr << "\n";
        print_profile(st, profile);
        if (!read_error.empty()) {
            throw std::runtime_error(read_error + " (output holds the " + std::to_string(in_frames) +
                                     " input frames read before it)");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 1;
    }
}

#ifdef _WIN32
// Windows: the narrow main() argv is in the ANSI code page, so non-ASCII paths would be lost.
// Take the UTF-16 command line and hand UTF-8 to qtgmc_main (MSVC / MinGW pick wmainCRTStartup).
int wmain(int argc, wchar_t** wargv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc > 0 ? argc : 0));
    for (int i = 0; i < argc; ++i) args.push_back(qtgmc::wide_to_utf8(wargv[i]));
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    return qtgmc_main(argc, argv.data());
}
#else
int main(int argc, char** argv) {
    return qtgmc_main(argc, argv);
}
#endif
