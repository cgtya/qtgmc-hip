#pragma once
// Auto-Tune, stage 1: source analysis (field order, content type, noise) and a rule-based QTGMC
// recommendation. Plain CPU code on plain host frames: no GPU, driver or device context is needed.
//
// The CLI (--auto, --auto-dry-run) and the VapourSynth plugin (core.qtgmc_hip.AutoTune) run the same code
// on a FrameProvider, so identical frames give an identical result.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qtgmc_config.hpp"
#include "qtgmc_gpu_types.hpp"

namespace qtgmc {

// ----------------------------------------------------------------------------
// Input
// ----------------------------------------------------------------------------
// Field structure a frame or stream declares about itself (which may be wrong)
enum class FieldTag : int { Unknown = 0, Progressive = 1, TFF = 2, BFF = 3 };

class FrameProvider {
public:
    virtual ~FrameProvider() = default;
    virtual const VideoFormat& format() const = 0;
    // Frames that can be read; may be an estimate (container duration), so read() may end earlier
    virtual int64_t frame_count() const = 0;
    // false: only the opening frames of the input are available (pipe), so the result is less certain
    virtual bool seekable() const = 0;
    // Stream-level declaration, used when the frames carry none
    virtual FieldTag stream_tag() const { return FieldTag::Unknown; }
    // Frame n, or null when there is no such frame. Reading consecutive frames is cheap, other jumps may seek.
    virtual std::shared_ptr<const HostFrame> read(int64_t n, FieldTag& tag) = 0;
};

// ----------------------------------------------------------------------------
// Options
// ----------------------------------------------------------------------------
enum class AutoBudget : int { Fast = 0, Balanced = 1, Thorough = 2 };

// Auto never enables noise processing, it only reports a suggestion
enum class GrainPolicy : int { Auto = 0, Keep = 1, Denoise = 2 };

AutoBudget  parse_auto_budget(const std::string& name);
GrainPolicy parse_grain_policy(const std::string& name);

// RAM limit of all frames held for the analysis (window cache, buffered pipe input)
constexpr size_t kAutoTuneMaxBytes = size_t{512} << 20;
// Opening frames buffered from an input that cannot seek, limited by kAutoTuneMaxBytes
int auto_prefix_frames(AutoBudget budget, const VideoFormat& fmt);

struct AutoTuneOptions {
    AutoBudget  budget = AutoBudget::Balanced;
    GrainPolicy grain  = GrainPolicy::Auto;
    bool        force  = false;        // recommend settings for progressive / telecined input too
    // The user's settings as given, before resolve(). field_order != Auto pins the field order.
    QTGMCParams params;
    bool        noise_pinned = false;  // the user set the noise processing mode: leave it alone
};

// ----------------------------------------------------------------------------
// Result
// ----------------------------------------------------------------------------
enum class Confidence : int { Low = 0, Medium = 1, High = 2 };

enum class ContentType : int {
    Unknown      = 0,  // nothing moves (or too few frames)
    Interlaced   = 1,
    Progressive  = 2,  // including PsF: both fields of a frame show the same instant
    PhaseShifted = 3,  // progressive, but every frame pairs fields of two neighbouring pictures
    Telecine32   = 4,  // hard 3:2 pulldown
    Hybrid       = 5   // interlaced and progressive sections
};

enum class OrderOrigin : int { Default = 0, Metadata = 1, Content = 2, User = 3 };

enum class WindowStatus : int { Active = 0, Black = 1, Static = 2, Fade = 3, SceneCut = 4 };

struct WindowReport {
    int64_t      start  = 0;
    int          frames = 0;
    WindowStatus status = WindowStatus::Static;
    ContentType  type   = ContentType::Unknown;
    bool         mixed  = false;         // interlaced and progressive frames inside this window
    int          moving_pairs  = 0;      // frame pairs with enough motion to be judged
    int          interlaced_pairs  = 0;
    int          progressive_pairs = 0;
    int          shifted_pairs     = 0;
    int          likely_frame_pairs = 0; // look progressive, but with too little motion to be sure
    int64_t      moving_blocks = 0;
    double       order_e  = 0.0;         // median (B - A) / (B + A): > 0 TFF, < 0 BFF
    double       cadence  = 0.0;         // correlation with the best 3:2 cadence
    double       activity = 0.0;         // share of moving 16x16 blocks
    double       detail   = 0.0;         // mean vertical detail within a field
    double       sigma    = 0.0;         // quick luma noise estimate
    bool         selected = false;       // representative window: used for the noise and texture figures
};

struct NoiseReport {
    double sigma   = 0.0;     // estimate used for the recommendation (8-bit code values)
    double sigma_v = 0.0;     // vertical 2nd difference of the same-parity temporal difference
    double sigma_s = 0.0;     // vertical 2nd difference within one field (no temporal difference)
    double sigma_t = 0.0;     // plain same-parity temporal difference (inflated by motion)
    double sigma_c = 0.0;     // the larger of U and V
    double spread = 1.0;      // median / 20th percentile of the block estimates: noise alone is uniform
    double spread_c = 1.0;    // the same for sigma_c
    double skip_share = 0.0;  // smooth blocks repeated exactly by the codec (excluded from sigma_v)
    bool   spatial_fallback = false;  // skip blocks dominate: sigma = sigma_s
    bool   measured = false;          // false: no usable blocks (one frame, clipped, tiny), the figures mean nothing
    Confidence confidence = Confidence::Low;
};

struct AutoTuneResult {
    // Source
    std::string source_name;             // set by the caller; only printed
    VideoFormat format;
    int64_t     frame_count = 0;
    bool        prefix_only = false;     // the input cannot seek: only its opening frames were seen
    int         frames_read = 0;
    std::vector<WindowReport> windows;

    // Content
    ContentType content = ContentType::Unknown;
    Confidence  content_confidence = Confidence::Low;

    // Field order
    FieldOrder  order = FieldOrder::TFF;
    Confidence  order_confidence = Confidence::Low;
    OrderOrigin order_origin = OrderOrigin::Default;
    FieldTag    metadata = FieldTag::Unknown;     // majority of the frame tags, else the stream's
    FieldOrder  content_order = FieldOrder::Auto; // order seen in the content; Auto = no clear evidence
    double      order_e = 0.0;                    // median over all judged frame pairs
    double      order_agreement = 0.0;            // share of those pairs with the sign of order_e
    int         order_pairs = 0;
    int64_t     order_blocks = 0;

    // Noise and texture (representative windows)
    NoiseReport noise;
    double motion = 0.0;        // mean share of moving blocks
    double shimmer_risk = 0.0;  // field-to-field mismatch of static detail, in 8-bit code values
    double blockiness = 1.0;    // horizontal gradient at the 8-pixel block edges / elsewhere (1 = none)

    // Recommendation
    QTGMCParams params;                  // raw (never resolved) settings: the user's plus the tuned ones
    Confidence  confidence = Confidence::Low;
    bool        wrong_tool = false;      // progressive or telecined with high confidence
    bool        forced     = false;      // ... but AutoTuneOptions::force was given
    double      suggested_ez_denoise = 0.0;     // > 0: noisy source, denoising was not enabled
    bool        suggested_chroma_noise = false;
    std::string guidance;                // what to do instead when wrong_tool
    std::vector<std::string> warnings;
    std::vector<std::string> rationale;

    bool stop() const { return wrong_tool && !forced; }
    // 0 = confident recommendation, 2 = low-confidence fallback, 3 = QTGMC is the wrong tool
    int exit_code() const { return stop() ? 3 : (confidence == Confidence::Low ? 2 : 0); }
};

AutoTuneResult auto_tune(FrameProvider& src, const AutoTuneOptions& opt);

// ----------------------------------------------------------------------------
// Export
// ----------------------------------------------------------------------------
// One setting that both the CLI and the VapourSynth plugin accept
struct ExportedParam {
    enum class Type { Flag, Int, Float, Text };
    std::string cli;            // "--preset"
    std::string vs;             // "Preset"
    Type        type = Type::Int;
    int64_t     i = 0;          // Int, and Flag for VapourSynth (0 / 1)
    double      f = 0.0;
    std::string s;              // Text for VapourSynth, or the CLI value when it is spelled differently
};

// Preset and the field order (unless Auto), then every setting that differs from its default.
// raw must not have been resolved: resolve() rewrites settings in place.
std::vector<ExportedParam> export_params(const QTGMCParams& raw);

std::string to_cli(const QTGMCParams& raw);                 // "--preset Slower --order tff"
std::string to_vs_call(const QTGMCParams& raw);             // "core.qtgmc_hip.QTGMC(clip, Preset=...)"
std::string to_json(const AutoTuneResult& r);               // ends with a newline
std::string to_text(const AutoTuneResult& r);               // profile, warnings, rationale (multi-line)
std::string shell_quote(const std::string& s);              // for the shell of this platform

const char* confidence_name(Confidence c);
const char* content_name(ContentType t);

} // namespace qtgmc
