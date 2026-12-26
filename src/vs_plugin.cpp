// ============================================================================
// qtgmc_hip.dll / libqtgmc_hip.so - VapourSynth plugin front-end for the qtgmc-hip GPU pipeline
//
//   core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True, ...)
//   core.qtgmc_hip.AutoTune(clip, ...)    analyses the clip, tries settings on it, returns arguments for QTGMC
//
// API 4.0 base (VS_USE_LATEST_API is intentionally NOT defined): binary compatible with
// VapourSynth R55+. Newer properties such as _Range are read by string key.
//
// Pull (random access getFrame) <-> push (QtgmcPipeline ring) bridge:
//   * fmParallelRequests: arInitial requests a stateless window W(n) = [start(n), end(n)]
//     (pure function of n), arAllFramesReady runs one at a time and drives the pipeline.
//   * Sequential requests fast-forward the running pipeline; seeks reset() it and pre-roll from
//     start(n). Warm-up outputs (fa < valid_from) are never published, so every returned frame
//     is bit-identical to a sequential run (R = history_fields() = Fd + 1).
//   * Outputs produced ahead of the request (double rate, early delivery) are kept in a small
//     bounded cache.
// ============================================================================

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "qtgmc_autotune.hpp"
#include "qtgmc_config.hpp"
#include "qtgmc_gpu_types.hpp"
#include "qtgmc_nnedi3.hpp"
#include "qtgmc_pipeline.hpp"
#include "qtgmc_platform.hpp"

// Plugin file name as built (CMake: $<TARGET_FILE_NAME:qtgmc_hip_vs>), used in diagnostics
#ifndef QTGMC_VS_PLUGIN_FILENAME
#  ifdef _WIN32
#    define QTGMC_VS_PLUGIN_FILENAME "qtgmc_hip.dll"
#  else
#    define QTGMC_VS_PLUGIN_FILENAME "libqtgmc_hip.so"
#  endif
#endif

// Forward declaration (address used by the module_path_of() plugin-path fallback and pin_module_of())
VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi);

namespace {

using namespace qtgmc;
namespace fs = std::filesystem;

constexpr const char* kPluginId   = "com.qtgmc_hip.qtgmc";
constexpr const char* kNamespace  = "qtgmc_hip";
constexpr const char* kPluginName = "QTGMC GPU deinterlacer (ROCm/HIP & CUDA)";
constexpr const char* kFilterName = "QTGMC";
constexpr const char* kAutoTuneName = "AutoTune";

// Output cache byte budget (frames produced ahead of the request)
constexpr size_t kCacheBudgetBytes = size_t{512} << 20;

// ----------------------------------------------------------------------------
// Small helpers
// ----------------------------------------------------------------------------
// Core diagnostics name the CLI options; rewrite them to the VapourSynth argument names
std::string vs_names(std::string msg) {
    static const std::pair<const char*, const char*> kMap[] = {
        {"--nnedi3-weights <path>", "WeightsPath=<path>"},
        {"--match-edi2 <mode>",     "MatchEdi2=<mode>"},
        {"next to qtgmc-hip",       "next to " QTGMC_VS_PLUGIN_FILENAME},
        {"--edi BWDIF+EDI",         "EdiMode=\"BWDIF+EDI\""},
        {"--edi EDI",               "EdiMode=\"EDI\""},
        {"--me-fusion off",         "MEFusion=\"off\""},
        {"--source-match 0",        "SourceMatch=0"},
        {"--preset Draft",          "Preset=\"Draft\""},
        {"--nnedi3-weights",        "WeightsPath"},
        {"--match-preset2",         "MatchPreset2"},
        {"--match-preset",          "MatchPreset"},
        {"--match-edi2",            "MatchEdi2"},
        {"--match-tr2",             "MatchTR2"},
        {"--me-fusion",             "MEFusion"},
        {"--source-match",          "SourceMatch"},
        {"--ez-keep-grain",         "EZKeepGrain"},
        {"--ez-denoise",            "EZDenoise"},
        {"--fps-divisor",           "FPSDivisor"},
        {"--block-size",            "BlockSize"},
        {"--luma-amp",              "Amp"},
        {"--luma-str",              "Str"},
        {"--subpel",                "SubPel"},
        {"--tr0",                   "TR0"},
        {"--tr1",                   "TR1"},
        {"--tr2",                   "TR2"},
        {"--rep0",                  "Rep0"},
        {"--rep2",                  "Rep2"},
        {"--nsize",                 "NNSize"},
        {"--nns",                   "NNeurons"},
        {"--qual",                  "EdiQual"},
        {"--pscrn",                 "NNPscrn"},
        {"--etype",                 "NNEtype"},
        {"--sharpness",             "Sharpness"},
        {"--svthin",                "SVThin"},
        {"--match-enhance",         "MatchEnhance"},
        {"--lossless",              "Lossless"},
        {"--noise-process",         "NoiseProcess"},
        {"--noise-tr",              "NoiseTR"},
        {"--sigma",                 "Sigma"},
        {"--grain-restore",         "GrainRestore"},
        {"--noise-restore",         "NoiseRestore"},
        {"--show-noise",            "ShowNoise"},
        {"--preset",                "Preset"},
    };
    for (const auto& [from, to] : kMap) {
        const std::string f(from);
        for (size_t pos = msg.find(f); pos != std::string::npos; pos = msg.find(f, pos + std::strlen(to))) {
            msg.replace(pos, f.size(), to);
        }
    }
    return msg;
}

std::string with_prefix(const std::string& msg) {
    std::string m = vs_names(msg);
    if (m.rfind("QTGMC", 0) == 0) return m;
    return "QTGMC: " + m;
}

std::string lower_trim(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) {
        return std::isspace(c) || c == '-' || c == '_';
    }), s.end());
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

// Plugin-visible error (thrown inside the create function, reported via mapSetError)
struct VsArgError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// "device 0 (AMD Radeon RX 9070 XT, gfx1201)" / "device 0 (NVIDIA GeForce RTX 4090, sm_89)"
std::string gpu_device_label(int id) {
    std::string label = "device " + std::to_string(id);
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, id) != hipSuccess) {
        (void)hipGetLastError();   // clear the (non-sticky) error state
        return label;
    }
    const std::string name(prop.name, strnlen(prop.name, sizeof(prop.name)));
#if defined(QTGMC_BACKEND_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
    const std::string arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#else
    // gcnArchName carries target features ("gfx90a:sramecc+:xnack-"): keep the processor only
    std::string arch(prop.gcnArchName, strnlen(prop.gcnArchName, sizeof(prop.gcnArchName)));
    arch = arch.substr(0, arch.find(':'));
#endif
    if (name.empty() && arch.empty()) return label;
    label += " (" + name;
    if (!arch.empty()) label += (name.empty() ? "" : ", ") + arch;
    return label + ")";
}

// Annotate a GPU runtime failure (HIP_CHECK: "HIP error at ...") with the device it ran on; with
// several GPUs (e.g. Ryzen iGPU + Radeon dGPU) device 0 may lack a code object in this build.
std::string with_device_hint(const std::string& msg, int device_id, int device_count) {
    if (device_id < 0 || msg.find("HIP error") == std::string::npos) return msg;
    std::string m = msg + " [on " + gpu_device_label(device_id) + "]";
    const bool no_binary = msg.find("no kernel image") != std::string::npos ||
                           msg.find("invalid device function") != std::string::npos ||
                           msg.find("NoBinaryForGpu") != std::string::npos;
    if (no_binary) m += "; this build contains no GPU code for that device";
    if (device_count > 1) {
        m += "; " + std::to_string(device_count) + " GPU devices are available: try another DeviceId=<n> (0.." +
             std::to_string(device_count - 1) + ")";
    }
    return m;
}

// Typed optional-argument reader over the create() input map
class ArgReader {
public:
    ArgReader(const VSMap* in, const VSAPI* vsapi) : in_(in), vsapi_(vsapi) {}

    bool has(const char* key) const { return vsapi_->mapNumElements(in_, key) > 0; }

    bool get_int(const char* key, int& out) const {
        int err = 0;
        const int64_t v = vsapi_->mapGetInt(in_, key, 0, &err);
        if (err) return false;
        if (v < INT_MIN || v > INT_MAX) {
            throw VsArgError(std::string("QTGMC: ") + key + " is out of range");
        }
        out = static_cast<int>(v);
        return true;
    }

    bool get_bool(const char* key, bool& out) const {
        int v = 0;
        if (!get_int(key, v)) return false;
        out = (v != 0);
        return true;
    }

    bool get_float(const char* key, float& out) const {
        int err = 0;
        const double v = vsapi_->mapGetFloat(in_, key, 0, &err);
        if (err) return false;
        out = static_cast<float>(v);
        return true;
    }

    bool get_double(const char* key, double& out) const {
        int err = 0;
        const double v = vsapi_->mapGetFloat(in_, key, 0, &err);
        if (err) return false;
        out = v;
        return true;
    }

    bool get_string(const char* key, std::string& out) const {
        int err = 0;
        const char* data = vsapi_->mapGetData(in_, key, 0, &err);
        if (err || !data) return false;
        const int size = vsapi_->mapGetDataSize(in_, key, 0, &err);
        out.assign(data, err ? std::char_traits<char>::length(data) : static_cast<size_t>(size));
        return true;
    }

    // Every function that opens a file stops at the first NUL: "clip.y4m\0.json" would name clip.y4m
    bool get_path(const char* key, std::string& out) const {
        if (!get_string(key, out)) return false;
        if (out.empty()) throw VsArgError(std::string("QTGMC: ") + key + " must not be empty");
        if (out.find('\0') != std::string::npos) {
            throw VsArgError(std::string("QTGMC: ") + key + " must not contain a NUL character");
        }
        return true;
    }

private:
    const VSMap* in_;
    const VSAPI* vsapi_;
};

// EdiMode parser with the havsfunc EEDI3 modes rejected explicitly (K4)
EdiMode parse_vs_edi_mode(const char* arg, const std::string& value) {
    const std::string k = lower_trim(value);
    if (k.find("eedi3") != std::string::npos) {
        throw VsArgError(std::string("QTGMC: ") + arg + "='" + value +
                         "' is not supported by qtgmc_hip (no EEDI3 implementation); use NNEDI3, "
                         "BWDIF+NNEDI3, BWDIF+EDI, EDI, BWDIF, Yadif, RepYadif or Bob");
    }
    try {
        return parse_edi_mode(value);
    } catch (const std::exception&) {
        throw VsArgError(std::string("QTGMC: unknown ") + arg + " '" + value +
                         "' (use NNEDI3, BWDIF+NNEDI3, BWDIF+EDI, EDI, BWDIF, Yadif, RepYadif or Bob)");
    }
}

int parse_vs_match_preset(const char* arg, const std::string& value) {
    Preset p;
    try {
        p = parse_preset(value);
    } catch (const std::exception&) {
        throw VsArgError(std::string("QTGMC: unknown ") + arg + " '" + value + "'");
    }
    if (p == Preset::Draft) {
        throw VsArgError(std::string("QTGMC: ") + arg +
                         " must be Placebo..UltraFast (Draft is not supported for SourceMatch)");
    }
    return static_cast<int>(p);
}

// ----------------------------------------------------------------------------
// Overflow-safe rational scaling by 2 (vsh::muldivRational multiplies before it reduces, which
// overflows int64_t for num or den > INT64_MAX / 2). Both expect num > 0 and den > 0, work on a
// reduced copy, and leave num / den untouched (returning false) when the result does not fit.
// ----------------------------------------------------------------------------
bool safe_scale_rational_x2(int64_t& num, int64_t& den) {
    if (num <= 0 || den <= 0) return false;
    int64_t n = num, d = den;
    vsh::reduceRational(&n, &d);
    if (d % 2 == 0) d /= 2;
    else if (n <= INT64_MAX / 2) n *= 2;
    else return false;
    num = n;
    den = d;
    return true;
}

bool safe_scale_rational_div2(int64_t& num, int64_t& den) {
    if (num <= 0 || den <= 0) return false;
    int64_t n = num, d = den;
    vsh::reduceRational(&n, &d);
    if (n % 2 == 0) n /= 2;
    else if (d <= INT64_MAX / 2) d *= 2;
    else return false;
    num = n;
    den = d;
    return true;
}

// ----------------------------------------------------------------------------
// Pinned staging frame (RAII)
// ----------------------------------------------------------------------------
struct ScopedPinnedFrame {
    PinnedHostFrame f;
    ScopedPinnedFrame() = default;
    ScopedPinnedFrame(const ScopedPinnedFrame&) = delete;
    ScopedPinnedFrame& operator=(const ScopedPinnedFrame&) = delete;
    ~ScopedPinnedFrame() { f.free(); }
};

// ----------------------------------------------------------------------------
// Filter instance
// ----------------------------------------------------------------------------
struct QtgmcVsData {
    const VSAPI* vsapi = nullptr;
    VSCore*      core  = nullptr;
    VSNode*      input = nullptr;
    VSVideoInfo  vi_in{};
    VSVideoInfo  vi_out{};

    int device_id = -1;   // set once DeviceId is validated (-1: no GPU state touched yet)
    int device_count = 0;
    int D  = 1;   // FPSDivisor (1 = double rate, 2 = same rate)
    int Fd = 0;   // pipeline depth (lookahead fields)
    int R  = 1;   // backward dependency radius (fields)
    int N  = 0;   // input frames

    VideoFormat                    fmt;
    std::unique_ptr<QtgmcPipeline> pipe;
    ScopedPinnedFrame              staging;
    size_t                         out_frame_bytes = 0;
    size_t                         cache_capacity  = 8;
    size_t                         cache_budget_bytes = kCacheBudgetBytes;

    // ---- mutable scheduling state (guarded by mtx) ----
    std::mutex  mtx;
    bool        broken = false;
    std::string broken_msg;
    bool        active = false;   // pipeline holds a usable stream since the last reset()
    int         base   = 0;       // input frame of the last reset (relative field 0 = 2 * base)
    int         next_in  = 0;     // next input frame to push
    int         next_out = 0;     // next output index the pipeline will produce
    int64_t     valid_from = 0;   // first absolute field whose output is bit-exact

    std::map<int, const VSFrame*>       cache;   // produced, not yet returned outputs
    size_t                              cache_bytes = 0;
    std::deque<std::pair<int, VSMap*>>  inflight_props;  // source frame props of pushed frames

    // Stateless request window (input frames) for output n
    int window_start(int n) const {
        const int64_t fa = static_cast<int64_t>(n) * D;
        const int64_t x  = fa - R;
        return x <= 0 ? 0 : static_cast<int>(x / 2);
    }
    int window_end(int n) const {
        const int64_t fa = static_cast<int64_t>(n) * D;
        const int64_t e  = (fa + D + Fd) / 2;   // = ceil((fa + D + Fd - 1) / 2), fa + D + Fd >= 1
        return static_cast<int>(std::min<int64_t>(N - 1, e));
    }

    void log(int type, const std::string& msg) const {
        vsapi->logMessage(type, msg.c_str(), core);
    }

    void free_props() {
        for (auto& e : inflight_props) vsapi->freeMap(e.second);
        inflight_props.clear();
    }

    void free_cache() {
        for (auto& e : cache) vsapi->freeFrame(e.second);
        cache.clear();
        cache_bytes = 0;
    }

    // Evict the lowest output index (never `keep`) until capacity and byte budget hold
    void enforce_cache_limits(int keep) {
        while (cache.size() > cache_capacity ||
               (cache_bytes > cache_budget_bytes && cache.size() > 1)) {
            auto victim = cache.begin();
            if (victim->first == keep) ++victim;
            if (victim == cache.end()) break;
            vsapi->freeFrame(victim->second);
            cache.erase(victim);
            cache_bytes -= std::min(cache_bytes, out_frame_bytes);
        }
    }

    ~QtgmcVsData() {
        // Only touch the GPU runtime when something was allocated (early qtgmcCreate errors
        // and the qtgmcFree path, which already released both, skip the device switch)
        if (device_id >= 0 && (pipe || staging.f.ptr[0])) {
            try {
                DeviceGuard guard(device_id, /*nothrow=*/true);
                pipe.reset();
                staging.f.free();
            } catch (...) {
            }
        }
        free_cache();
        free_props();
        if (input) vsapi->freeNode(input);
    }
};

// ----------------------------------------------------------------------------
// Pipeline output callback: copy the transient pinned frame into a new VSFrame
// ----------------------------------------------------------------------------
void handle_output(QtgmcVsData* d, const PinnedHostFrame& host, int64_t field_idx, int keep_n) {
    const VSAPI* vsapi = d->vsapi;
    const int64_t fa = 2 * static_cast<int64_t>(d->base) + field_idx;   // absolute field
    const int     m  = static_cast<int>(fa / d->D);                     // output frame index
    const int     s  = static_cast<int>(fa >> 1);                       // source frame index
    d->next_out = m + 1;

    if (fa >= d->valid_from && d->cache.find(m) == d->cache.end()) {
        VSFrame* out = vsapi->newVideoFrame(&d->vi_out.format, d->vi_out.width, d->vi_out.height,
                                            nullptr, d->core);
        if (!out) throw std::runtime_error("QTGMC: failed to allocate an output frame");
        const int bps = d->fmt.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            vsh::bitblt(vsapi->getWritePtr(out, p), vsapi->getStride(out, p),
                        host.ptr[p], host.stride[p],
                        static_cast<size_t>(host.width[p]) * bps, static_cast<size_t>(host.height[p]));
        }
        VSMap* props = vsapi->getFramePropertiesRW(out);
        for (const auto& e : d->inflight_props) {
            if (e.first == s) {
                vsapi->copyMap(e.second, props);
                break;
            }
        }
        vsapi->mapSetInt(props, "_FieldBased", 0, maReplace);
        vsapi->mapDeleteKey(props, "_Field");
        if (d->D == 1) {
            int e1 = 0, e2 = 0;
            int64_t dnum = vsapi->mapGetInt(props, "_DurationNum", 0, &e1);
            int64_t dden = vsapi->mapGetInt(props, "_DurationDen", 0, &e2);
            // Halve the duration; an unrepresentable result keeps the source values
            if (!e1 && !e2 && safe_scale_rational_div2(dnum, dden)) {
                vsapi->mapSetInt(props, "_DurationNum", dnum, maReplace);
                vsapi->mapSetInt(props, "_DurationDen", dden, maReplace);
            }
        }
        d->cache.emplace(m, out);
        d->cache_bytes += d->out_frame_bytes;
        d->enforce_cache_limits(keep_n);
    }

    // Release source props whose outputs are all produced (D == 1: after the odd field)
    const bool last_of_source = (d->D == 2) || (fa & 1);
    while (!d->inflight_props.empty() &&
           (d->inflight_props.front().first < s ||
            (last_of_source && d->inflight_props.front().first == s))) {
        vsapi->freeMap(d->inflight_props.front().second);
        d->inflight_props.pop_front();
    }
}

// ----------------------------------------------------------------------------
// getFrame
// ----------------------------------------------------------------------------
const VSFrame* VS_CC qtgmcGetFrame(int n, int activationReason, void* instanceData, void** /*frameData*/,
                                   VSFrameContext* frameCtx, VSCore* /*core*/, const VSAPI* vsapi) {
    QtgmcVsData* d = static_cast<QtgmcVsData*>(instanceData);
    try {
        if (activationReason == arInitial) {
            // Stateless: depends on n only (fmParallelRequests may run several arInitial at once)
            const int k0 = d->window_start(n);
            const int k1 = d->window_end(n);
            for (int k = k0; k <= k1; ++k) vsapi->requestFrameFilter(k, d->input, frameCtx);
            return nullptr;
        }
        if (activationReason != arAllFramesReady) return nullptr;

        std::lock_guard<std::mutex> lock(d->mtx);
        if (d->broken) {
            vsapi->setFilterError(d->broken_msg.c_str(), frameCtx);
            return nullptr;
        }

        auto take_cached = [&]() -> const VSFrame* {
            auto it = d->cache.find(n);
            if (it == d->cache.end()) return nullptr;
            const VSFrame* f = it->second;
            d->cache.erase(it);
            d->cache_bytes -= std::min(d->cache_bytes, d->out_frame_bytes);
            return f;
        };
        if (const VSFrame* f = take_cached()) return f;

        DeviceGuard guard(d->device_id);
        const int start_k = d->window_start(n);
        const int end_k   = d->window_end(n);

        try {
            const bool fast_forward = d->active && !d->pipe->flushed() && n >= d->next_out &&
                                      d->next_in >= start_k && d->next_in <= end_k + 1;
            if (!fast_forward) {
                d->active = false;
                d->pipe->reset();
                d->free_props();
                d->base       = start_k;
                d->next_in    = start_k;
                d->next_out   = static_cast<int>((2 * static_cast<int64_t>(start_k)) / d->D);
                d->valid_from = (start_k == 0) ? 0 : 2 * static_cast<int64_t>(start_k) + d->R;
                d->active     = true;
            }

            const QtgmcPipeline::OutputCallback on_out =
                [d, n](const PinnedHostFrame& host, int64_t field_idx) {
                    handle_output(d, host, field_idx, n);
                };

            const int bps = d->fmt.bytes_per_sample();
            while (d->cache.find(n) == d->cache.end() && d->next_in <= end_k) {
                const int k = d->next_in;
                const VSFrame* src = vsapi->getFrameFilter(k, d->input, frameCtx);
                if (!src) throw std::runtime_error("QTGMC: input frame " + std::to_string(k) + " is unavailable");
                for (int p = 0; p < 3; ++p) {
                    vsh::bitblt(d->staging.f.ptr[p], d->staging.f.stride[p],
                                vsapi->getReadPtr(src, p), vsapi->getStride(src, p),
                                static_cast<size_t>(d->staging.f.width[p]) * bps,
                                static_cast<size_t>(d->staging.f.height[p]));
                }
                VSMap* props = vsapi->createMap();
                vsapi->copyMap(vsapi->getFramePropertiesRO(src), props);
                vsapi->freeFrame(src);
                d->inflight_props.emplace_back(k, props);

                d->next_in = k + 1;
                d->pipe->push_interlaced_frame(d->staging.f, on_out);
            }
            if (d->cache.find(n) == d->cache.end() && d->next_in > d->N - 1 && !d->pipe->flushed()) {
                d->pipe->flush(on_out);
            }
        } catch (const std::exception& e) {
            // The pipeline position is unknown after a failure: a GPU error is sticky
            d->active     = false;
            d->broken     = true;
            d->broken_msg = with_prefix(with_device_hint(e.what(), d->device_id, d->device_count));
            vsapi->setFilterError(d->broken_msg.c_str(), frameCtx);
            return nullptr;
        }

        if (const VSFrame* f = take_cached()) return f;
        const std::string msg = "QTGMC: internal scheduling error: output frame " + std::to_string(n) +
                                " was not produced (window " + std::to_string(start_k) + ".." +
                                std::to_string(end_k) + ", next_in " + std::to_string(d->next_in) +
                                ", next_out " + std::to_string(d->next_out) + ")";
        d->active = false;
        vsapi->setFilterError(msg.c_str(), frameCtx);
        return nullptr;
    } catch (const std::exception& e) {
        vsapi->setFilterError(with_prefix(e.what()).c_str(), frameCtx);
        return nullptr;
    } catch (...) {
        vsapi->setFilterError("QTGMC: unknown internal error", frameCtx);
        return nullptr;
    }
}

void VS_CC qtgmcFree(void* instanceData, VSCore* /*core*/, const VSAPI* /*vsapi*/) {
    QtgmcVsData* d = static_cast<QtgmcVsData*>(instanceData);
    if (!d) return;
    try {
        {
            std::lock_guard<std::mutex> lock(d->mtx);
            if (d->device_id >= 0 && (d->pipe || d->staging.f.ptr[0])) {
                DeviceGuard guard(d->device_id, /*nothrow=*/true);
                d->pipe.reset();
                d->staging.f.free();
            }
        }
        delete d;
    } catch (...) {
    }
}

// ----------------------------------------------------------------------------
// nnedi3_weights.bin discovery
// ----------------------------------------------------------------------------
bool is_valid_weights_file(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) return false;
    const auto sz = fs::file_size(p, ec);
    return !ec && sz == NNEDI3_WEIGHTS_BYTES;
}

std::string resolve_explicit_weights(const std::string& user_path) {
    // user_path is UTF-8 (VapourSynth / Python strings): never go through the narrow fs::path
    // constructor or path::string(), which use the ANSI code page on Windows.
    fs::path p = qtgmc::utf8_to_path(user_path);
    std::error_code ec;
    if (fs::is_directory(p, ec)) p /= "nnedi3_weights.bin";
    if (!fs::exists(p, ec)) {
        throw VsArgError("QTGMC: WeightsPath '" + user_path + "': " + qtgmc::path_to_utf8(p) + " does not exist");
    }
    if (!is_valid_weights_file(p)) {
        throw VsArgError("QTGMC: WeightsPath '" + qtgmc::path_to_utf8(p) +
                         "' is not a valid nnedi3_weights.bin (expected " +
                         std::to_string(NNEDI3_WEIGHTS_BYTES) + " bytes)");
    }
    const fs::path c = fs::weakly_canonical(p, ec);
    return qtgmc::path_to_utf8(ec ? p : c);
}

fs::path plugin_directory(VSPlugin* plugin, const VSAPI* vsapi) {
    if (plugin) {
        if (const char* path = vsapi->getPluginPath(plugin); path && *path) {
            return qtgmc::utf8_to_path(path).parent_path();               // getPluginPath() is UTF-8
        }
    }
    const fs::path self = qtgmc::module_path_of(reinterpret_cast<const void*>(&VapourSynthPluginInit2));
    return self.empty() ? fs::path() : self.parent_path();
}

std::string discover_weights(VSPlugin* plugin, const VSAPI* vsapi) {
    std::vector<fs::path> extra;
    const fs::path dir = plugin_directory(plugin, vsapi);
    if (!dir.empty()) {
        extra.push_back(dir);
        extra.push_back(dir / "qtgmc_hip");
        // cmake --install layout: <prefix>/<libdir>/vapoursynth/libqtgmc_hip.so ->
        // <prefix>/share/qtgmc-hip/nnedi3_weights.bin (any prefix)
        extra.push_back((dir / ".." / ".." / "share" / "qtgmc-hip").lexically_normal());
        // Debian multiarch libdir: <prefix>/lib/<triplet>/vapoursynth/libqtgmc_hip.so
        extra.push_back((dir / ".." / ".." / ".." / "share" / "qtgmc-hip").lexically_normal());
    }
    // System directories (Linux: /usr/share/qtgmc-hip, ...; Windows: %APPDATA%\VapourSynth\plugins64, ...)
    for (fs::path& sys : qtgmc::platform_weights_dirs()) extra.push_back(std::move(sys));
    // $QTGMC_WEIGHTS_PATH is searched first, the working directory last
    return find_nnedi3_weights(extra, nullptr);
}

// ----------------------------------------------------------------------------
// Argument mapping (havsfunc PascalCase names)
// ----------------------------------------------------------------------------
struct CreateOptions {
    QTGMCParams params;
    int  device_id     = 0;
    bool tff_given     = false;
    bool tff           = true;
    bool show_settings = false;
    bool weights_given = false;
};

CreateOptions parse_args(const VSMap* in, const VSAPI* vsapi) {
    const ArgReader a(in, vsapi);
    CreateOptions o;
    QTGMCParams& p = o.params;
    std::string s;
    int  iv = 0;
    bool bv = false;

    if (a.get_string("Preset", s)) {
        if (lower_trim(s) == "auto") {
            throw VsArgError("QTGMC: Preset='" + s + "' does not exist; to have the settings chosen for a clip use "
                             "core.qtgmc_hip.QTGMC(clip, **core.qtgmc_hip.AutoTune(clip))");
        }
        try {
            p.preset = parse_preset(s);
        } catch (const std::exception&) {
            throw VsArgError("QTGMC: unknown Preset '" + s + "'");
        }
    }
    a.get_int("TR0", p.tr0);
    a.get_int("TR1", p.tr1);
    a.get_int("TR2", p.tr2);
    a.get_int("Rep0", p.rep0);
    a.get_int("Rep1", p.rep1);
    a.get_int("Rep2", p.rep2);
    a.get_bool("RepChroma", p.rep_chroma);
    if (a.get_string("EdiMode", s)) {
        p.edi_mode          = parse_vs_edi_mode("EdiMode", s);
        p.edi_mode_override = true;
    }
    a.get_int("NNSize", p.nn_size);
    a.get_int("NNeurons", p.n_neurons);
    a.get_int("EdiQual", p.edi_qual);
    a.get_int("NNPscrn", p.nn_pscrn);
    a.get_int("NNEtype", p.nn_etype);
    a.get_float("Sharpness", p.sharpness);
    a.get_int("SMode", p.smode);
    a.get_int("SLMode", p.slmode);
    a.get_int("SLRad", p.slrad);
    a.get_float("SOvs", p.sovs);
    a.get_float("SVThin", p.sv_thin);
    a.get_int("Sbb", p.sbb);
    a.get_int("SrchClipPP", p.srch_clip_pp);
    a.get_int("SubPel", p.subpel);
    a.get_int("BlockSize", p.block_size);
    a.get_int("Overlap", p.overlap);
    a.get_int("SearchParam", p.search_param);
    if (a.get_bool("ChromaMotion", bv)) {
        p.chroma_motion          = bv;
        p.chroma_motion_override = true;
    }
    a.get_bool("TrueMotion", p.true_motion);
    a.get_float("Lambda", p.lambda);
    a.get_float("ThSAD1", p.th_sad1);
    a.get_float("ThSAD2", p.th_sad2);
    a.get_float("ThSCD1", p.th_scd1);
    a.get_int("ThSCD2", p.th_scd2);
    a.get_bool("RefineMotion", p.refine_motion);
    a.get_float("Str", p.luma_str);
    a.get_float("Amp", p.luma_amp);
    a.get_int("SourceMatch", p.source_match);
    if (a.get_string("MatchPreset", s))  p.match_preset  = parse_vs_match_preset("MatchPreset", s);
    if (a.get_string("MatchPreset2", s)) p.match_preset2 = parse_vs_match_preset("MatchPreset2", s);
    if (a.get_string("MatchEdi", s)) {
        p.match_edi          = parse_vs_edi_mode("MatchEdi", s);
        p.match_edi_override = true;
    }
    if (a.get_string("MatchEdi2", s)) {
        p.match_edi2          = parse_vs_edi_mode("MatchEdi2", s);
        p.match_edi2_override = true;
    }
    if (a.get_int("MatchTR2", iv)) {
        if (iv < 0 || iv > 2) throw VsArgError("QTGMC: MatchTR2 must be 0, 1 or 2");
        p.match_tr2 = iv;
    }
    a.get_float("MatchEnhance", p.match_enhance);
    a.get_int("Lossless", p.lossless);
    a.get_bool("Border", p.border);
    if (a.get_bool("Precise", bv)) {
        p.precise          = bv;
        p.precise_override = true;
    }
    a.get_int("NoiseProcess", p.noise_process);
    a.get_float("EZDenoise", p.ez_denoise);
    a.get_float("EZKeepGrain", p.ez_keep_grain);
    if (a.get_string("NoisePreset", s)) {
        try {
            p.noise_preset = parse_noise_preset(s);
        } catch (const std::exception&) {
            throw VsArgError("QTGMC: unknown NoisePreset '" + s + "' (use Slower, Slow, Medium, Fast or Faster)");
        }
    }
    if (a.get_string("Denoiser", s)) {
        try {
            p.denoiser = parse_denoiser(s);
        } catch (const std::exception&) {
            throw VsArgError("QTGMC: unknown Denoiser '" + s + "' (use fft3df, dfttest or KNLMeansCL)");
        }
        p.denoiser_override = true;
    }
    if (a.get_bool("DenoiseMC", bv)) {
        p.denoise_mc          = bv;
        p.denoise_mc_override = true;
    }
    a.get_int("NoiseTR", p.noise_tr);
    a.get_float("Sigma", p.sigma);
    a.get_bool("ChromaNoise", p.chroma_noise);
    if (a.get_float("ShowNoise", p.show_noise) && p.show_noise == 1.0f) {
        // havsfunc: ShowNoise=True -> 10.0. Python bools reach a float argument as 1.0, so 1.0 is
        // treated as True (an amplification of exactly 1.0 is indistinguishable from it)
        p.show_noise = 10.0f;
    }
    a.get_float("GrainRestore", p.grain_restore);
    a.get_float("NoiseRestore", p.noise_restore);
    if (a.get_bool("StabilizeNoise", bv)) {
        p.stabilize_noise          = bv;
        p.stabilize_noise_override = true;
    }
    if (a.get_int("FPSDivisor", iv)) {
        if (iv != 1 && iv != 2) {
            throw VsArgError("QTGMC: FPSDivisor must be 1 (double rate) or 2 (same rate), got " +
                             std::to_string(iv));
        }
        p.fps_divisor = iv;
    }
    if (a.get_bool("TFF", bv)) {
        o.tff_given = true;
        o.tff       = bv;
    }
    if (a.get_string("MEFusion", s)) {
        try {
            p.me_fusion = parse_me_fusion(s);
        } catch (const std::exception&) {
            throw VsArgError("QTGMC: unknown MEFusion '" + s + "' (use off, low, medium or high)");
        }
    }
    if (a.get_string("FusionMode", s)) {
        try {
            p.fusion_mode = parse_fusion_mode(s);
        } catch (const std::exception&) {
            throw VsArgError("QTGMC: unknown FusionMode '" + s + "' (use mostdiff, median or adaptive)");
        }
    }
    if (a.get_path("WeightsPath", s)) {
        p.nnedi3_weights_path = resolve_explicit_weights(s);
        o.weights_given       = true;
    }

    const bool has_device_id = a.has("DeviceId");
    const bool has_device    = a.has("device");
    if (has_device_id && has_device) {
        throw VsArgError("QTGMC: DeviceId and device are aliases; pass only one of them");
    }
    if (has_device_id) a.get_int("DeviceId", o.device_id);
    if (has_device) a.get_int("device", o.device_id);
    a.get_bool("ShowSettings", o.show_settings);

    // ---- K4: havsfunc compatibility arguments ----
    // Harmless no-ops (FftThreads, opencl, GlobalNames, PrevGlobals, GlobalMotion): accepted, ignored
    if (a.get_string("Tuning", s)) {
        const std::string t = lower_trim(s);
        if (!t.empty() && t != "none") {
            throw VsArgError("QTGMC: Tuning='" + s + "' is not supported by qtgmc_hip (only \"None\")");
        }
    }
    if (a.get_int("SubPelInterp", iv) && iv != 2) {
        throw VsArgError("QTGMC: SubPelInterp=" + std::to_string(iv) +
                         " is not supported by qtgmc_hip (only the default 2)");
    }
    if (a.get_int("DCT", iv) && iv != 0) {
        throw VsArgError("QTGMC: DCT=" + std::to_string(iv) + " is not supported by qtgmc_hip (only 0)");
    }
    // Behaviour-changing features: accepted only at their disabled defaults
    if (a.get_int("InputType", iv) && iv != 0) {
        throw VsArgError("QTGMC: InputType=" + std::to_string(iv) +
                         " (progressive input repair) is not supported by qtgmc_hip (only 0)");
    }
    if (a.get_int("ShutterBlur", iv) && iv != 0) {
        throw VsArgError("QTGMC: ShutterBlur=" + std::to_string(iv) +
                         " is not supported by qtgmc_hip (only 0)");
    }
    if (a.get_int("ForceTR", iv) && iv != 0) {
        throw VsArgError("QTGMC: ForceTR=" + std::to_string(iv) + " is not supported by qtgmc_hip (only 0)");
    }
    if (a.has("EdiExt")) {
        throw VsArgError("QTGMC: EdiExt (external interpolation clip) is not supported by qtgmc_hip");
    }
    double dv = 0.0;
    if (a.get_double("ProgSADMask", dv) && dv != 0.0) {
        throw VsArgError("QTGMC: ProgSADMask is not supported by qtgmc_hip (only 0.0)");
    }
    return o;
}

// ----------------------------------------------------------------------------
// Format mapping
// ----------------------------------------------------------------------------
PixelFormat map_pixel_format(const VSVideoFormat& f) {
    const int ssw = f.subSamplingW, ssh = f.subSamplingH;
    int layout = -1;   // 0 = 420, 1 = 422, 2 = 444
    if (ssw == 1 && ssh == 1)      layout = 0;
    else if (ssw == 1 && ssh == 0) layout = 1;
    else if (ssw == 0 && ssh == 0) layout = 2;
    if (f.colorFamily != cfYUV || f.sampleType != stInteger || f.numPlanes != 3 || layout < 0) {
        throw VsArgError("QTGMC: only constant-format YUV 4:2:0 / 4:2:2 / 4:4:4 integer clips "
                         "(8, 10, 12 or 16 bit) are supported");
    }
    static constexpr PixelFormat k8[3]  = {PixelFormat::YUV420P,   PixelFormat::YUV422P,   PixelFormat::YUV444P};
    static constexpr PixelFormat k10[3] = {PixelFormat::YUV420P10, PixelFormat::YUV422P10, PixelFormat::YUV444P10};
    static constexpr PixelFormat k12[3] = {PixelFormat::YUV420P12, PixelFormat::YUV422P12, PixelFormat::YUV444P12};
    static constexpr PixelFormat k16[3] = {PixelFormat::YUV420P16, PixelFormat::YUV422P16, PixelFormat::YUV444P16};
    switch (f.bitsPerSample) {
        case 8:  return k8[layout];
        case 10: return k10[layout];
        case 12: return k12[layout];
        case 16: return k16[layout];
        default:
            throw VsArgError("QTGMC: unsupported bit depth " + std::to_string(f.bitsPerSample) +
                             " (only 8, 10, 12 or 16 bit integer YUV is supported)");
    }
}

PixelFormat check_clip(const VSVideoInfo& vi) {
    if (!vsh::isConstantVideoFormat(&vi)) {
        throw VsArgError("QTGMC: only constant-format clips (fixed format and dimensions) are supported");
    }
    const PixelFormat pix = map_pixel_format(vi.format);
    if (vi.width <= 0 || vi.height <= 0) throw VsArgError("QTGMC: clip dimensions must be positive");
    if (vi.height % 2 != 0) {
        throw VsArgError("QTGMC: clip height must be even (interlaced frames hold two fields), got " +
                         std::to_string(vi.height));
    }
    if (vi.numFrames <= 0) throw VsArgError("QTGMC: clip must have at least one frame");
    return pix;
}

// AVColorRange of a frame: 0 = unspecified (TV), 1 = limited (TV), 2 = full (PC)
int color_range_of(const VSMap* props, const VSAPI* vsapi) {
    int e = 0;
    const int64_t range = vsapi->mapGetInt(props, "_Range", 0, &e);
    if (!e) return range == 1 ? 2 : range == 0 ? 1 : 0;      // R6x+, API 4.2 semantics: 1 = full, 0 = limited
    const int64_t legacy = vsapi->mapGetInt(props, "_ColorRange", 0, &e);
    if (!e) return legacy == 0 ? 2 : legacy == 1 ? 1 : 0;    // legacy: 0 = full, 1 = limited
    return 0;
}

// ----------------------------------------------------------------------------
// create
// ----------------------------------------------------------------------------
void VS_CC qtgmcCreate(const VSMap* in, VSMap* out, void* userData, VSCore* core, const VSAPI* vsapi) {
    VSPlugin* plugin = static_cast<VSPlugin*>(userData);
    std::unique_ptr<QtgmcVsData> d;
    try {
        d = std::make_unique<QtgmcVsData>();
        d->vsapi = vsapi;
        d->core  = core;
        d->input = vsapi->mapGetNode(in, "clip", 0, nullptr);
        if (!d->input) throw VsArgError("QTGMC: clip is required");
        const VSVideoInfo* vi = vsapi->getVideoInfo(d->input);
        if (!vi) throw VsArgError("QTGMC: clip must be a video clip");
        d->vi_in = *vi;

        const PixelFormat pix = check_clip(*vi);

        // ---- arguments ----
        CreateOptions opt = parse_args(in, vsapi);
        QTGMCParams& params = opt.params;
        d->D = params.fps_divisor;
        if (d->D == 1 && vi->numFrames > INT_MAX / 2) {
            throw VsArgError("QTGMC: clip is too long for double-rate output (FPSDivisor=1)");
        }
        // Double-rate frame rate, checked before any GPU allocation (0/1 = variable stays 0/1)
        int64_t out_fps_num = vi->fpsNum, out_fps_den = vi->fpsDen;
        if (d->D == 1 && vi->fpsNum > 0 && vi->fpsDen > 0 &&
            !safe_scale_rational_x2(out_fps_num, out_fps_den)) {
            throw VsArgError("QTGMC: frame rate " + std::to_string(vi->fpsNum) + "/" +
                             std::to_string(vi->fpsDen) + " is too large to double for FPSDivisor=1 output");
        }
        if (vi->format.subSamplingH == 1 && vi->height % 4 != 0) {
            d->log(mtWarning, "QTGMC: 4:2:0 clip height " + std::to_string(vi->height) +
                                  " is not a multiple of 4: the chroma fields have unequal heights");
        }

        // ---- GPU device ----
        // qtgmc::gpu_device_count: only *GetDeviceCount runs until a device is known to exist (safe
        // without a GPU driver, e.g. static cudart + no nvcuda.dll on Windows)
        std::string no_gpu_why;
        const int device_count = qtgmc::gpu_device_count(&no_gpu_why);
        if (device_count <= 0) {
            throw VsArgError("QTGMC: no GPU device found (ROCm/HIP or CUDA runtime: " + no_gpu_why + ")");
        }
        if (opt.device_id < 0 || opt.device_id >= device_count) {
            throw VsArgError("QTGMC: DeviceId " + std::to_string(opt.device_id) + " is out of range (" +
                             std::to_string(device_count) + " GPU device" + (device_count == 1 ? "" : "s") +
                             " available: 0.." + std::to_string(device_count - 1) + ")");
        }
        d->device_id    = opt.device_id;
        d->device_count = device_count;

        // ---- frame 0 properties: field order (K1=(a)) and colour range (R81 _Range) ----
        int field_based = -1;
        int color_range = 0;   // AVColorRange: 0 = unspecified (TV), 1 = limited (TV), 2 = full (PC)
        {
            char err[1024] = {0};
            const VSFrame* f0 = vsapi->getFrame(0, d->input, err, sizeof(err));
            if (!f0) throw VsArgError(std::string("QTGMC: failed to read frame 0 of the input clip: ") + err);
            const VSMap* props = vsapi->getFramePropertiesRO(f0);
            int e = 0;
            const int64_t fb = vsapi->mapGetInt(props, "_FieldBased", 0, &e);
            if (!e) field_based = static_cast<int>(fb);
            color_range = color_range_of(props, vsapi);
            vsapi->freeFrame(f0);
        }

        FieldOrder order;
        if (opt.tff_given) {
            order = opt.tff ? FieldOrder::TFF : FieldOrder::BFF;
            if ((field_based == 2 && !opt.tff) || (field_based == 1 && opt.tff)) {
                d->log(mtWarning, std::string("QTGMC: TFF=") + (opt.tff ? "True" : "False") +
                                      " overrides the clip's _FieldBased=" + std::to_string(field_based) +
                                      " (" + (field_based == 2 ? "TFF" : "BFF") + ")");
            }
        } else if (field_based == 2) {
            order = FieldOrder::TFF;
        } else if (field_based == 1) {
            order = FieldOrder::BFF;
        } else {
            throw VsArgError("QTGMC: TFF was not specified and field order could not be determined from "
                             "frame properties");
        }
        params.field_order = order;

        // ---- nnedi3 weights (§5.3) ----
        if (!opt.weights_given) {
            params.nnedi3_weights_path = discover_weights(plugin, vsapi);
        }
        if (!params.nnedi3_weights_path.empty()) {
            d->log(mtDebug, "QTGMC: using nnedi3 weights " + params.nnedi3_weights_path);
        } else {
#ifdef _WIN32
            d->log(mtDebug, "QTGMC: nnedi3_weights.bin not found (WeightsPath, %QTGMC_WEIGHTS_PATH%, "
                            "plugin directory, %APPDATA%\\VapourSynth\\plugins64, "
                            "%ProgramFiles%\\VapourSynth\\plugins)");
#else
            d->log(mtDebug, "QTGMC: nnedi3_weights.bin not found (WeightsPath, $QTGMC_WEIGHTS_PATH, "
                            "plugin directory, system paths)");
#endif
        }

        // ---- resolve (validation + fallback diagnostics before any GPU allocation) ----
        try {
            params.resolve();
        } catch (const std::exception& e) {
            throw VsArgError(with_prefix(e.what()));
        }
        if (params.nnedi3_weights_path.empty()) {
            const int pnum = static_cast<int>(params.preset);
            const bool sm  = params.source_match > 0;
            // The user's / preset's EdiMode moves to MatchEdi with SourceMatch
            const EdiMode main_edi = sm ? params.match_edi : params.edi_mode;
            if (!params.edi_mode_override && pnum <= static_cast<int>(Preset::SuperFast) &&
                main_edi == EdiMode::EDI) {
#ifdef _WIN32
                d->log(mtWarning, "QTGMC: nnedi3_weights.bin not found: the preset default EdiMode NNEDI3 "
                                  "falls back to EDI (set WeightsPath=..., %QTGMC_WEIGHTS_PATH%, place "
                                  "nnedi3_weights.bin next to " QTGMC_VS_PLUGIN_FILENAME ", or pass EdiMode explicitly)");
#else
                d->log(mtWarning, "QTGMC: nnedi3_weights.bin not found: the preset default EdiMode NNEDI3 "
                                  "falls back to EDI (set WeightsPath=..., $QTGMC_WEIGHTS_PATH, place "
                                  "nnedi3_weights.bin next to " QTGMC_VS_PLUGIN_FILENAME ", or pass EdiMode explicitly)");
#endif
            }
            if (params.match_edi2_nnedi3_fallback) {
                d->log(mtWarning, "QTGMC: nnedi3_weights.bin not found: SourceMatch MatchEdi2 falls back "
                                  "from NNEDI3 to EDI (set WeightsPath=... or MatchEdi2=...)");
            }
        }
        if (opt.show_settings) {
            d->log(mtInformation, "QTGMC: GPU " + gpu_device_label(d->device_id) + " of " +
                                      std::to_string(device_count) + " | " + params.summary());
        }

        // ---- pipeline ----
        VideoFormat& fmt = d->fmt;
        fmt.width       = vi->width;
        fmt.height      = vi->height;
        const bool has_fps = vi->fpsNum > 0 && vi->fpsDen > 0;
        fmt.fps_num     = has_fps ? static_cast<int>(std::min<int64_t>(vi->fpsNum, INT_MAX)) : 25;
        fmt.fps_den     = has_fps ? static_cast<int>(std::min<int64_t>(vi->fpsDen, INT_MAX)) : 1;
        fmt.color_range = color_range;
        fmt.fmt         = pix;
        fmt.order       = order;
        for (int p = 0; p < 3; ++p) {
            const int pw = (p == 0) ? vi->width : (vi->width >> vi->format.subSamplingW);
            const int ph = (p == 0) ? vi->height : (vi->height >> vi->format.subSamplingH);
            if (pw != fmt.plane_width(p) || ph != fmt.plane_height(p)) {
                throw VsArgError("QTGMC: internal error: plane " + std::to_string(p) + " size mismatch");
            }
        }

        const VSAPI* api = vsapi;
        const QtgmcPipeline::LogCallback log_cb = [api, core](int level, const std::string& msg) {
            int type = mtDebug;
            if (level == QtgmcPipeline::LOG_INFO) type = mtInformation;
            else if (level == QtgmcPipeline::LOG_WARNING) type = mtWarning;
            else if (level >= QtgmcPipeline::LOG_ERROR) type = mtCritical;
            api->logMessage(type, with_prefix(msg).c_str(), core);
        };
        try {
            DeviceGuard guard(d->device_id);
            d->pipe = std::make_unique<QtgmcPipeline>(fmt, params, /*enable_profiling=*/false,
                                                      d->device_id, log_cb);
            d->staging.f.alloc(fmt);
        } catch (const std::exception& e) {
            throw std::runtime_error(with_device_hint(e.what(), d->device_id, device_count));
        }
        d->Fd = d->pipe->lookahead_fields();
        d->R  = d->pipe->history_fields();
        d->N  = vi->numFrames;

        // ---- output clip ----
        d->vi_out = *vi;
        if (d->D == 1) {
            d->vi_out.numFrames = vi->numFrames * 2;
            d->vi_out.fpsNum = out_fps_num;
            d->vi_out.fpsDen = out_fps_den;
        }
        {
            const int bps = fmt.bytes_per_sample();
            size_t bytes = 0;
            for (int p = 0; p < 3; ++p) {
                bytes += static_cast<size_t>(fmt.plane_width(p)) * bps * static_cast<size_t>(fmt.plane_height(p));
            }
            d->out_frame_bytes = bytes;
            VSCoreInfo ci{};
            vsapi->getCoreInfo(core, &ci);
            d->cache_capacity = static_cast<size_t>(std::max(8, 2 * std::max(1, ci.numThreads) + 4));
            constexpr size_t kMaxCacheBudgetBytes = size_t{1536} << 20;
            const size_t min_burst_frames = std::min<size_t>(d->cache_capacity, 24);
            const size_t burst_bytes =
                (d->out_frame_bytes > 0 && min_burst_frames > kMaxCacheBudgetBytes / d->out_frame_bytes)
                    ? kMaxCacheBudgetBytes
                    : d->out_frame_bytes * min_burst_frames;
            d->cache_budget_bytes = std::clamp(burst_bytes, kCacheBudgetBytes, kMaxCacheBudgetBytes);
        }

        const VSFilterDependency deps[] = {{d->input, rpGeneral}};
        QtgmcVsData* raw = d.release();
        VSNode* node = vsapi->createVideoFilter2(kFilterName, &raw->vi_out, qtgmcGetFrame, qtgmcFree,
                                                 fmParallelRequests, deps, 1, raw, core);
        if (!node) {
            // Ownership of raw is unspecified on this (practically unreachable) path: leak it
            // rather than risk a double free through qtgmcFree
            throw std::runtime_error("QTGMC: createVideoFilter2 failed");
        }
        vsapi->mapConsumeNode(out, "clip", node, maReplace);
    } catch (const std::exception& e) {
        d.reset();
        vsapi->mapSetError(out, with_prefix(e.what()).c_str());
    } catch (...) {
        d.reset();
        vsapi->mapSetError(out, "QTGMC: unknown internal error");
    }
}

// ----------------------------------------------------------------------------
// AutoTune: source analysis on the CPU and trial runs on the GPU. It must work without a GPU or driver:
// only qtgmc::auto_tune() touches the GPU, after asking for the device count
// ----------------------------------------------------------------------------
class VsFrameProvider final : public qtgmc::FrameProvider {
public:
    VsFrameProvider(VSNode* node, const VSVideoInfo& vi, PixelFormat pix, const VSAPI* vsapi)
        : node_(node), vsapi_(vsapi), frames_(vi.numFrames) {
        const bool has_fps = vi.fpsNum > 0 && vi.fpsDen > 0;
        fmt_.width   = vi.width;
        fmt_.height  = vi.height;
        fmt_.fps_num = has_fps ? static_cast<int>(std::min<int64_t>(vi.fpsNum, INT_MAX)) : 25;
        fmt_.fps_den = has_fps ? static_cast<int>(std::min<int64_t>(vi.fpsDen, INT_MAX)) : 1;
        fmt_.fmt     = pix;
        const FramePtr f0 = get(0);
        fmt_.color_range = color_range_of(vsapi_->getFramePropertiesRO(f0.get()), vsapi_);
    }

    const VideoFormat& format() const override { return fmt_; }
    int64_t frame_count() const override { return frames_; }
    bool seekable() const override { return true; }

    std::shared_ptr<const qtgmc::HostFrame> read(int64_t n, qtgmc::FieldTag& tag) override {
        if (n < 0 || n >= frames_) return nullptr;
        const FramePtr f = get(static_cast<int>(n));
        int e = 0;
        const int64_t fb = vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(f.get()), "_FieldBased", 0, &e);
        tag = e       ? qtgmc::FieldTag::Unknown
            : fb == 0 ? qtgmc::FieldTag::Progressive
            : fb == 1 ? qtgmc::FieldTag::BFF
            : fb == 2 ? qtgmc::FieldTag::TFF
                      : qtgmc::FieldTag::Unknown;
        auto out = std::make_shared<qtgmc::HostFrame>();
        out->alloc(fmt_);
        for (int p = 0; p < 3; ++p) {
            vsh::bitblt(out->span.ptr[p], out->span.stride[p], vsapi_->getReadPtr(f.get(), p),
                        vsapi_->getStride(f.get(), p),
                        static_cast<size_t>(fmt_.plane_width(p)) * static_cast<size_t>(fmt_.bytes_per_sample()),
                        static_cast<size_t>(fmt_.plane_height(p)));
        }
        return out;
    }

    // Of every key frame the field flag and a few lines, other ones in each: a call that is answered by the cache
    // spends nearly all of its time here
    uint64_t fingerprint(qtgmc::AutoBudget budget) const {
        qtgmc::FrameHash h;
        int k = 0;
        for (const int64_t n : qtgmc::auto_key_frames(budget, fmt_, frames_)) {
            // An unreadable frame is not an error here: the analysis may well do without it
            char err[256] = {0};
            const FramePtr f(vsapi_->getFrame(static_cast<int>(n), node_, err, sizeof(err)), Free{vsapi_});
            if (!f) {
                h.add("unreadable", 10);
                ++k;
                continue;
            }
            int e = 0;
            const int64_t fb = vsapi_->mapGetInt(vsapi_->getFramePropertiesRO(f.get()), "_FieldBased", 0, &e);
            const int64_t flag = e ? -1 : fb;
            h.add(&flag, sizeof(flag));
            for (int p = 0; p < 3; ++p) {
                const uint8_t* s = vsapi_->getReadPtr(f.get(), p);
                const ptrdiff_t stride = vsapi_->getStride(f.get(), p);
                const size_t row = static_cast<size_t>(fmt_.plane_width(p)) * static_cast<size_t>(fmt_.bytes_per_sample());
                // About 24 lines of any plane; an odd step, so that they come from both fields
                const int height = fmt_.plane_height(p), step = height / 24 | 1;
                for (int y = k * 5 % step; y < height; y += step) h.add(s + y * stride, row);
            }
            ++k;
        }
        return h.value();
    }

private:
    struct Free {
        const VSAPI* vsapi;
        void operator()(const VSFrame* f) const { vsapi->freeFrame(f); }
    };
    using FramePtr = std::unique_ptr<const VSFrame, Free>;

    FramePtr get(int n) const {
        char err[1024] = {0};
        const VSFrame* f = vsapi_->getFrame(n, node_, err, sizeof(err));
        if (!f) {
            throw VsArgError("QTGMC.AutoTune: failed to read frame " + std::to_string(n) + " of the input clip: " + err);
        }
        return FramePtr(f, Free{vsapi_});
    }

    VSNode* node_;
    const VSAPI* vsapi_;
    int64_t frames_;
    VideoFormat fmt_;
};

void write_report(const std::string& path, const std::string& json) {
    std::FILE* fp = qtgmc::fopen_utf8(path, "wb");
    if (!fp) throw VsArgError("QTGMC.AutoTune: cannot open ReportPath '" + path + "' for writing");
    const bool written = std::fwrite(json.data(), 1, json.size(), fp) == json.size();
    if (std::fclose(fp) != 0 || !written) {
        throw VsArgError("QTGMC.AutoTune: failed to write ReportPath '" + path + "'");
    }
}

void VS_CC autoTuneCreate(const VSMap* in, VSMap* out, void* userData, VSCore* core, const VSAPI* vsapi) {
    struct NodeGuard {
        VSNode* node;
        const VSAPI* vsapi;
        ~NodeGuard() { if (node) vsapi->freeNode(node); }
    };
    try {
        const NodeGuard clip{vsapi->mapGetNode(in, "clip", 0, nullptr), vsapi};
        if (!clip.node) throw VsArgError("QTGMC.AutoTune: clip is required");
        const VSVideoInfo* vi = vsapi->getVideoInfo(clip.node);
        if (!vi) throw VsArgError("QTGMC.AutoTune: clip must be a video clip");
        const PixelFormat pix = check_clip(*vi);

        const CreateOptions given = parse_args(in, vsapi);
        if (given.device_id < 0) {
            throw VsArgError("QTGMC.AutoTune: DeviceId must be >= 0, got " + std::to_string(given.device_id));
        }
        qtgmc::AutoTuneOptions opt;
        opt.device_id = given.device_id;
        opt.params = given.params;   // as given: never resolved here, resolve() rewrites settings in place
        if (given.tff_given) opt.params.field_order = given.tff ? FieldOrder::TFF : FieldOrder::BFF;
        const ArgReader a(in, vsapi);
        opt.noise_pinned = a.has("NoiseProcess") || a.has("EZDenoise") || a.has("EZKeepGrain") || a.has("ShowNoise");
        std::string s;
        try {
            if (a.get_string("Budget", s)) opt.budget = qtgmc::parse_auto_budget(s);
            if (a.get_string("Grain", s)) opt.grain = qtgmc::parse_grain_policy(s);
        } catch (const std::exception& e) {
            throw VsArgError(std::string("QTGMC.AutoTune: ") + e.what());
        }
        a.get_bool("Force", opt.force);
        std::string report_path;
        const bool report = a.get_path("ReportPath", report_path);
        std::string cache_path;
        const bool cache = a.get_path("CachePath", cache_path);
        if (cache && report && qtgmc::same_file(qtgmc::utf8_to_path(cache_path), qtgmc::utf8_to_path(report_path))) {
            throw VsArgError("QTGMC.AutoTune: CachePath and ReportPath must not name the same file");
        }
        opt.locks.source_match  = a.has("SourceMatch");
        opt.locks.edi           = a.has("EdiMode");
        opt.locks.refine_motion = a.has("RefineMotion");
        opt.locks.lossless      = a.has("Lossless");
        opt.locks.sharpness     = a.has("Sharpness");
        opt.locks.chroma_noise  = a.has("ChromaNoise");
        opt.weights_path = given.weights_given ? opt.params.nnedi3_weights_path
                                               : discover_weights(static_cast<VSPlugin*>(userData), vsapi);
        {
            // Contradicting arguments are reported here, not by the later QTGMC call
            QTGMCParams check = opt.params;
            check.nnedi3_weights_path = opt.weights_path;
            check.resolve();
        }

        VsFrameProvider frames(clip.node, *vi, pix, vsapi);
        qtgmc::AutoTuneCacheEntry result;
        std::string key;
        if (cache) key = qtgmc::auto_cache_key(frames.format(), frames.frame_count(), opt, frames.fingerprint(opt.budget));
        const bool hit = cache && qtgmc::load_auto_cache(cache_path, key, result);
        if (!hit) {
            qtgmc::AutoTuneResult r = qtgmc::auto_tune(frames, opt);
            r.source_name = "VapourSynth clip";
            result.key  = key;
            result.json = qtgmc::to_json(r);
            result.text = qtgmc::to_text(r);
            if (r.stop()) {
                result.error = r.guidance;
            } else {
                std::string call = qtgmc::to_vs_call(r.params);
                result.params = qtgmc::export_params(r.params);
                if (opt.device_id != 0) {   // the GPU of the trial runs is the one that QTGMC should use
                    result.params.push_back({"--device", "DeviceId", qtgmc::ExportedParam::Type::Int, opt.device_id, 0.0, ""});
                    call.insert(call.size() - 1, ", DeviceId=" + std::to_string(opt.device_id));
                }
                result.text += "clip = " + call;
            }
            if (cache && (r.trials.no_gpu || r.trials.status == qtgmc::TrialReport::Status::Failed)) {
                vsapi->logMessage(mtInformation, "QTGMC.AutoTune: not cached, a run with a working GPU and an intact "
                                                 "source may give a better result", core);
            } else if (cache) {
                try {
                    qtgmc::save_auto_cache(cache_path, result);
                } catch (const std::exception& e) {   // the result itself is fine
                    vsapi->logMessage(mtWarning, (std::string("QTGMC.AutoTune: CachePath: ") + e.what()).c_str(), core);
                }
            }
        }
        if (report) write_report(report_path, result.json);
        vsapi->logMessage(mtInformation, ((hit ? "QTGMC.AutoTune (from the cache)\n" : "QTGMC.AutoTune\n") + result.text).c_str(), core);
        if (!result.error.empty()) {
            throw VsArgError("QTGMC.AutoTune: " + result.error + " Pass Force=True to deinterlace it anyway.");
        }

        for (const qtgmc::ExportedParam& p : result.params) {
            const char* key = p.vs.c_str();
            switch (p.type) {
                case qtgmc::ExportedParam::Type::Flag:
                case qtgmc::ExportedParam::Type::Int:
                    vsapi->mapSetInt(out, key, p.i, maReplace);
                    break;
                case qtgmc::ExportedParam::Type::Float:
                    vsapi->mapSetFloat(out, key, p.f, maReplace);
                    break;
                case qtgmc::ExportedParam::Type::Text:
                    vsapi->mapSetData(out, key, p.s.data(), static_cast<int>(p.s.size()), dtUtf8, maReplace);
                    break;
            }
        }
    } catch (const std::exception& e) {
        vsapi->mapSetError(out, with_prefix(e.what()).c_str());
    } catch (...) {
        vsapi->mapSetError(out, "QTGMC.AutoTune: unknown internal error");
    }
}

// The QTGMC arguments that the command line has too (see qtgmc::export_params): each one given is kept as is
constexpr const char* kAutoTuneArgs =
    "clip:vnode;"
    "Budget:data:opt;Grain:data:opt;ReportPath:data:opt;CachePath:data:opt;Force:int:opt;"
    "TFF:int:opt;Preset:data:opt;FPSDivisor:int:opt;"
    "TR0:int:opt;TR1:int:opt;TR2:int:opt;Rep0:int:opt;Rep2:int:opt;"
    "EdiMode:data:opt;NNSize:int:opt;NNeurons:int:opt;EdiQual:int:opt;NNPscrn:int:opt;NNEtype:int:opt;"
    "Sharpness:float:opt;SVThin:float:opt;Str:float:opt;Amp:float:opt;"
    "RefineMotion:int:opt;SubPel:int:opt;BlockSize:int:opt;"
    "SourceMatch:int:opt;MatchPreset:data:opt;MatchPreset2:data:opt;MatchEdi:data:opt;MatchEdi2:data:opt;"
    "MatchTR2:int:opt;MatchEnhance:float:opt;Lossless:int:opt;Border:int:opt;"
    "NoiseProcess:int:opt;EZDenoise:float:opt;EZKeepGrain:float:opt;NoisePreset:data:opt;"
    "Denoiser:data:opt;DenoiseMC:int:opt;NoiseTR:int:opt;Sigma:float:opt;ChromaNoise:int:opt;"
    "ShowNoise:float:opt;GrainRestore:float:opt;NoiseRestore:float:opt;StabilizeNoise:int:opt;"
    "MEFusion:data:opt;FusionMode:data:opt;WeightsPath:data:opt;DeviceId:int:opt;device:int:opt;";

constexpr const char* kArgs =
    "clip:vnode;"
    "Preset:data:opt;"
    "TR0:int:opt;TR1:int:opt;TR2:int:opt;"
    "Rep0:int:opt;Rep1:int:opt;Rep2:int:opt;RepChroma:int:opt;"
    "EdiMode:data:opt;NNSize:int:opt;NNeurons:int:opt;EdiQual:int:opt;NNPscrn:int:opt;NNEtype:int:opt;"
    "Sharpness:float:opt;SMode:int:opt;SLMode:int:opt;SLRad:int:opt;SOvs:float:opt;SVThin:float:opt;"
    "Sbb:int:opt;"
    "SrchClipPP:int:opt;SubPel:int:opt;BlockSize:int:opt;Overlap:int:opt;SearchParam:int:opt;"
    "ChromaMotion:int:opt;TrueMotion:int:opt;Lambda:float:opt;"
    "ThSAD1:float:opt;ThSAD2:float:opt;ThSCD1:float:opt;ThSCD2:int:opt;"
    "RefineMotion:int:opt;Str:float:opt;Amp:float:opt;"
    "SourceMatch:int:opt;MatchPreset:data:opt;MatchPreset2:data:opt;MatchEdi:data:opt;MatchEdi2:data:opt;"
    "MatchTR2:int:opt;MatchEnhance:float:opt;Lossless:int:opt;Border:int:opt;Precise:int:opt;"
    "NoiseProcess:int:opt;EZDenoise:float:opt;EZKeepGrain:float:opt;NoisePreset:data:opt;"
    "Denoiser:data:opt;DenoiseMC:int:opt;NoiseTR:int:opt;Sigma:float:opt;ChromaNoise:int:opt;"
    "ShowNoise:float:opt;GrainRestore:float:opt;NoiseRestore:float:opt;StabilizeNoise:int:opt;"
    "FPSDivisor:int:opt;TFF:int:opt;"
    "MEFusion:data:opt;FusionMode:data:opt;"
    "WeightsPath:data:opt;DeviceId:int:opt;device:int:opt;ShowSettings:int:opt;"
    // havsfunc compatibility (K4): harmless no-ops
    "FftThreads:int:opt;opencl:int:opt;GlobalNames:data:opt;PrevGlobals:data:opt;GlobalMotion:int:opt;"
    "Tuning:data:opt;SubPelInterp:int:opt;DCT:int:opt;"
    // havsfunc compatibility (K4): accepted only at their disabled defaults
    "InputType:int:opt;ShutterBlur:int:opt;ForceTR:int:opt;EdiExt:vnode:opt;ProgSADMask:float:opt;";

} // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
    // Windows: pin the DLL (counterpart of the Linux -z nodelete link flag) so FreeLibrary on core
    // teardown never unloads it and its GPU runtime mid-process. No-op on POSIX.
    qtgmc::pin_module_of(reinterpret_cast<const void*>(&VapourSynthPluginInit2));
    vspapi->configPlugin(kPluginId, kNamespace, kPluginName, VS_MAKE_VERSION(1, 0),
                         VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction(kFilterName, kArgs, "clip:vnode;", qtgmcCreate, plugin, plugin);
    // Returns a map of QTGMC arguments: core.qtgmc_hip.QTGMC(clip, **core.qtgmc_hip.AutoTune(clip))
    vspapi->registerFunction(kAutoTuneName, kAutoTuneArgs, "any", autoTuneCreate, plugin, plugin);
}
