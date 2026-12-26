#include "qtgmc_autotune.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

#include "qtgmc_pipeline.hpp"
#include "qtgmc_platform.hpp"

namespace qtgmc {

namespace {

// ============================================================================
// Sampling plan
// ============================================================================
struct BudgetPlan {
    int windows;    // positions scanned in a seekable input
    int frames;     // frames read per window
    int prefix;     // opening frames of an input that cannot seek
};

BudgetPlan plan_for(AutoBudget b) {
    switch (b) {
        case AutoBudget::Fast:     return {4, 12, 48};
        case AutoBudget::Balanced: return {8, 12, 72};
        case AutoBudget::Thorough: return {8, 24, 96};
    }
    return {8, 12, 72};
}

// Four or more 3:2 cycles; windows without a clear verdict are extended to this length
constexpr int kLongWindow = 24;
constexpr int kShortClip = 12;   // fewer frames than this never give a high-confidence result

int frames_in_budget(const VideoFormat& fmt) {
    const size_t n = kAutoTuneMaxBytes / std::max<size_t>(1, HostFrame::bytes(fmt));
    return static_cast<int>(std::clamp<size_t>(n, 2, 4096));
}

// Clips up to this length are read as a whole
int64_t whole_clip_frames(const BudgetPlan& plan, int window) { return static_cast<int64_t>(plan.windows) * window * 5 / 4; }

// Window i of a longer clip. Spread over 6-94 % of the duration; the second pass lies between the positions of the first
int64_t window_start(const BudgetPlan& plan, int window, int64_t frames, int pass, int i) {
    const double step = (0.88 * static_cast<double>(frames) - window) / plan.windows;
    return static_cast<int64_t>(0.06 * static_cast<double>(frames) + step * (i + (pass ? 0.5 : 0.0)));
}

// ============================================================================
// Fields of one plane as integers in units of 1/16 of an 8-bit code value
// ============================================================================
constexpr double kUnit = 1.0 / 16.0;

struct Fields {
    int w = 0;
    int h = 0;                    // lines per field
    std::vector<int16_t> f[2];    // top, bottom
    std::vector<int16_t> bot_on_top;   // bottom field resampled to the line positions of the top field

    const int16_t* row(int parity, int y) const { return f[parity].data() + static_cast<size_t>(y) * w; }
    const int16_t* aligned(int y) const { return bot_on_top.data() + static_cast<size_t>(y) * w; }
};

Fields load_fields(const HostFrame& src, const VideoFormat& fmt, int plane, bool align) {
    Fields out;
    out.w = src.span.width[plane];
    out.h = src.span.height[plane] / 2;
    const size_t n = static_cast<size_t>(out.w) * static_cast<size_t>(out.h);
    const int bits = fmt.bit_depth();
    for (int par = 0; par < 2; ++par) {
        out.f[par].resize(n);
        for (int y = 0; y < out.h; ++y) {
            const uint8_t* s = src.span.ptr[plane] + (2 * static_cast<ptrdiff_t>(y) + par) * src.span.stride[plane];
            int16_t* d = out.f[par].data() + static_cast<size_t>(y) * out.w;
            if (bits == 8) {
                for (int x = 0; x < out.w; ++x) d[x] = static_cast<int16_t>(s[x] << 4);
            } else {
                // Little-endian 16-bit samples; a VapourSynth or Y4M plane is always 2-byte aligned here
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
                const int up = bits < 12 ? 12 - bits : 0;
                const int down = bits > 12 ? bits - 12 : 0;
                for (int x = 0; x < out.w; ++x) d[x] = static_cast<int16_t>(((s16[x] << up) >> down) & 0xFFF);
            }
        }
    }
    if (align) {
        // Top line y lies halfway between bottom lines y-1 and y: Catmull-Rom at 0.5
        out.bot_on_top.resize(n);
        for (int y = 0; y < out.h; ++y) {
            const auto line = [&](int k) { return out.row(1, std::clamp(k, 0, out.h - 1)); };
            const int16_t* a = line(y - 2);
            const int16_t* b = line(y - 1);
            const int16_t* c = line(y);
            const int16_t* e = line(y + 1);
            int16_t* d = out.bot_on_top.data() + static_cast<size_t>(y) * out.w;
            for (int x = 0; x < out.w; ++x) {
                d[x] = static_cast<int16_t>((9 * (b[x] + c[x]) - a[x] - e[x] + 8) >> 4);
            }
        }
    }
    return out;
}

int sad_row(const int16_t* a, const int16_t* b, int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) s += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    return s;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    const size_t k = static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(k), v.end());
    return v[k];
}
double median(std::vector<double> v) { return percentile(std::move(v), 0.5); }

// ============================================================================
// Noise
// ============================================================================
// Statistics of one 8x6 block of one field over a same-parity frame pair. With the lines above and below that
// the 2nd difference needs, it fills an 8x8 block of the codec grid: no block mixes repeated and new samples.
struct NoiseBlock {
    float structure;   // range of the four quadrant means: low = smooth content
    float v2;          // RMS vertical 2nd difference of the temporal difference
    float s2;          // RMS vertical 2nd difference within the field
    float t;           // mean absolute temporal difference
};

// For Gaussian noise the 20th percentile of the block statistics lies below their mean by a fixed factor
// (measured on synthetic noise by tests/autotune/validate_autotune.py --calibrate)
constexpr double kP20 = 0.20;
constexpr double kBiasV2 = 0.878;
constexpr double kBiasS2 = 0.874;
constexpr double kBiasT  = 0.898;
constexpr double kUniform = 1.20;   // largest spread of block statistics that noise alone explains

void collect_noise_blocks(const Fields& a, const Fields& b, bool full_range, std::vector<NoiseBlock>& out) {
    constexpr int N = 8, L = 6, kSamples = N * L;
    // Clipping piles samples up at one value: the end of the format, or of the nominal video range
    const int lo = full_range ? 0 : 16 * 16;
    const int hi = full_range ? 255 * 16 : 235 * 16;
    const auto pinned = [&](int s) { return s == lo || s == hi || s < 16 || s >= 255 * 16; };
    for (int par = 0; par < 2; ++par) {
        for (int y0 = 1; y0 + L < a.h; y0 += N) {
            for (int x0 = 0; x0 + N <= a.w; x0 += N) {
                int clipped = 0, sum_abs = 0;
                int quad[4] = {0, 0, 0, 0};
                double v2 = 0.0, s2 = 0.0;
                for (int j = 0; j < L; ++j) {
                    const int16_t* am = a.row(par, y0 + j - 1) + x0;
                    const int16_t* a0 = a.row(par, y0 + j) + x0;
                    const int16_t* ap = a.row(par, y0 + j + 1) + x0;
                    const int16_t* bm = b.row(par, y0 + j - 1) + x0;
                    const int16_t* b0 = b.row(par, y0 + j) + x0;
                    const int16_t* bp = b.row(par, y0 + j + 1) + x0;
                    for (int i = 0; i < N; ++i) {
                        clipped += pinned(a0[i]) + pinned(b0[i]);
                        const int sa = am[i] - 2 * a0[i] + ap[i];
                        const int sb = bm[i] - 2 * b0[i] + bp[i];
                        const double dv = sb - sa;
                        v2 += dv * dv;
                        s2 += static_cast<double>(sa) * sa;
                        sum_abs += std::abs(b0[i] - a0[i]);
                        quad[(j >= L / 2) * 2 + (i >= N / 2)] += a0[i];
                    }
                }
                if (clipped > kSamples * 2 / 20) continue;
                const auto [qlo, qhi] = std::minmax_element(quad, quad + 4);
                NoiseBlock nb;
                nb.structure = static_cast<float>((*qhi - *qlo) * kUnit / (kSamples / 4));
                nb.v2 = static_cast<float>(std::sqrt(v2 / kSamples) * kUnit);
                nb.s2 = static_cast<float>(std::sqrt(s2 / kSamples) * kUnit);
                nb.t  = static_cast<float>(sum_abs * kUnit / kSamples);
                out.push_back(nb);
            }
        }
    }
}

struct NoiseEstimate {
    double v = 0.0, s = 0.0, t = 0.0, skip = 0.0;
    double spread = 1.0;     // median / 20th percentile over the blocks: noise alone is uniform (about 1.1)
    bool   fallback = false;
    size_t blocks = 0;
    // Motion inflates v and detail inflates s, so the smaller one is closer to the noise. Where the codec has
    // repeated most blocks, the few new ones may carry only part of the noise: then v counts if s confirms it.
    bool unconfirmed() const { return fallback && v < 0.6 * s; }
    double sigma() const { return unconfirmed() ? s : std::min(v, s); }
};

// drop_constant: leave out areas without any signal (the chroma of black bars) unless they are the majority
NoiseEstimate estimate_noise(const std::vector<NoiseBlock>& blocks, bool drop_constant = false) {
    NoiseEstimate e;
    const auto constant = [](const NoiseBlock& b) { return b.t == 0.0f && b.s2 == 0.0f; };
    if (drop_constant) {
        const auto n = static_cast<size_t>(std::count_if(blocks.begin(), blocks.end(), constant));
        drop_constant = 2 * n < blocks.size();
    }
    std::vector<double> st;
    st.reserve(blocks.size());
    for (const auto& b : blocks) if (!drop_constant || !constant(b)) st.push_back(b.structure);
    if (st.size() < 16) return e;
    const double smooth = percentile(st, 0.4);
    std::vector<double> v, s, t;
    size_t skipped = 0;
    for (const auto& b : blocks) {
        if (b.structure > smooth || (drop_constant && constant(b))) continue;
        ++e.blocks;
        s.push_back(b.s2);
        if (b.t == 0.0f) { ++skipped; continue; }   // exact repeat: a codec skip block, not a clean one
        v.push_back(b.v2);
        t.push_back(b.t);
    }
    e.skip = static_cast<double>(skipped) / static_cast<double>(e.blocks);
    e.v = percentile(v, kP20) / std::sqrt(12.0) / kBiasV2;
    e.s = percentile(s, kP20) / std::sqrt(6.0) / kBiasS2;
    e.t = percentile(t, kP20) * 0.886227 / kBiasT;    // E|a - b| = 2 sigma / sqrt(pi)
    if (v.size() < 64) e.v = 0.0;                     // too few new blocks to say anything
    e.fallback = e.skip > 0.5 || v.size() < 64;
    const std::vector<double>& used = e.sigma() == e.s ? s : v;
    const double low = percentile(used, kP20);
    e.spread = low > 0.0 ? median(used) / low : 1.0;
    return e;
}

// ============================================================================
// Window scan: field differences of consecutive frames on 16x16 blocks
// ============================================================================
constexpr int kBlockW = 16;
constexpr int kBlockH = 8;    // field lines
constexpr int kEdgeRows = 2;  // support of the vertical resampling

// Mean absolute differences per block, frame t and t+1 (T = top, B = bottom resampled to the top lines)
struct PairData {
    std::vector<float> tt;   // T(t)   - T(t+1)
    std::vector<float> bb;   // B(t)   - B(t+1), on the original lines
    std::vector<float> d0;   // T(t)   - B(t)
    std::vector<float> a;    // B(t)   - T(t+1): 1 field apart if TFF, 3 if BFF
    std::vector<float> b;    // T(t)   - B(t+1): 3 fields apart if TFF, 1 if BFF
};

enum class PairClass {
    None,
    Interlaced,
    Progressive,
    Shifted,
    Inconsistent,
    Leaning,        // more alike within the frame than interlaced motion should be, but not progressive either
    LikelyFrame     // looks progressive, but the motion is too small to rule out codec loss
};

struct PairJudgement {
    PairClass cls = PairClass::None;
    double e = 0.0;
    int blocks = 0;
};

struct Window {
    WindowReport report;
    std::vector<std::shared_ptr<const HostFrame>> frames;
    std::vector<FieldTag> tags;
    std::vector<PairData> pairs;
    std::vector<double> luma;          // mean of each frame
    std::vector<double> lit;           // share of blocks above black
    std::vector<NoiseBlock> noise_blocks;
    std::vector<PairJudgement> judged;
    Fields last;
    int single_parity_repeats = 0;
    int bx = 0, by = 0;
};

class Scanner {
public:
    Scanner(const VideoFormat& fmt) : fmt_(fmt), full_range_(fmt.color_range == 2) {}

    void append(Window& w, std::shared_ptr<const HostFrame> frame, FieldTag tag) const {
        Fields cur = load_fields(*frame, fmt_, 0, true);
        w.bx = cur.w / kBlockW;
        w.by = std::max(0, (cur.h - 2 * kEdgeRows) / kBlockH);
        measure_luma(w, cur);
        if (!w.frames.empty()) {
            w.pairs.push_back(compare(w.last, cur, w.bx, w.by));
            if (w.pairs.size() % 5 == 1) collect_noise_blocks(w.last, cur, full_range_, w.noise_blocks);
        }
        w.last = std::move(cur);
        w.frames.push_back(std::move(frame));
        w.tags.push_back(tag);
    }

    void judge(Window& w) const;

private:
    void measure_luma(Window& w, const Fields& f) const {
        double sum = 0.0;
        int lit = 0;
        const int black = full_range_ ? 12 * 16 : 28 * 16;
        for (int by = 0; by < w.by; ++by) {
            for (int bx = 0; bx < w.bx; ++bx) {
                int s = 0;
                for (int y = 0; y < kBlockH; ++y) {
                    const int16_t* r = f.row(0, kEdgeRows + by * kBlockH + y) + bx * kBlockW;
                    for (int x = 0; x < kBlockW; ++x) s += r[x];
                }
                sum += s;
                lit += s > black * kBlockW * kBlockH;
            }
        }
        const double n = std::max(1, w.bx * w.by);
        w.luma.push_back(sum * kUnit / (n * kBlockW * kBlockH));
        w.lit.push_back(lit / n);
        if (w.luma.size() == 1) {
            double grad = 0.0;
            for (int y = 0; y + 1 < f.h; ++y) grad += sad_row(f.row(0, y), f.row(0, y + 1), f.w);
            w.report.detail = f.h > 1 ? grad * kUnit / (static_cast<double>(f.w) * (f.h - 1)) : 0.0;
        }
    }

    static PairData compare(const Fields& p, const Fields& c, int nbx, int nby) {
        PairData d;
        const size_t n = static_cast<size_t>(nbx) * static_cast<size_t>(nby);
        for (auto* v : {&d.tt, &d.bb, &d.d0, &d.a, &d.b}) v->resize(n);
        const float norm = static_cast<float>(kUnit / (kBlockW * kBlockH));
        for (int by = 0; by < nby; ++by) {
            const int y0 = kEdgeRows + by * kBlockH;
            for (int bx = 0; bx < nbx; ++bx) {
                const int x0 = bx * kBlockW;
                int tt = 0, bb = 0, d0 = 0, a = 0, b = 0;
                for (int y = y0; y < y0 + kBlockH; ++y) {
                    tt += sad_row(p.row(0, y) + x0, c.row(0, y) + x0, kBlockW);
                    bb += sad_row(p.row(1, y) + x0, c.row(1, y) + x0, kBlockW);
                    d0 += sad_row(p.row(0, y) + x0, p.aligned(y) + x0, kBlockW);
                    a  += sad_row(p.aligned(y) + x0, c.row(0, y) + x0, kBlockW);
                    b  += sad_row(p.row(0, y) + x0, c.aligned(y) + x0, kBlockW);
                }
                const size_t i = static_cast<size_t>(by) * static_cast<size_t>(nbx) + static_cast<size_t>(bx);
                d.tt[i] = static_cast<float>(tt) * norm;
                d.bb[i] = static_cast<float>(bb) * norm;
                d.d0[i] = static_cast<float>(d0) * norm;
                d.a[i]  = static_cast<float>(a) * norm;
                d.b[i]  = static_cast<float>(b) * norm;
            }
        }
        return d;
    }

    static PairClass classify(double d0, double a, double b, double motion, double& e);
    static void find_cadence(Window& w, double motion_floor, double noise, const std::vector<bool>& cut);

    VideoFormat fmt_;
    bool full_range_;
};

// Sums over the moving blocks of a frame pair, in units of field distance for linear motion:
//   interlaced TFF: d0 = 1, a = 1, b = 3    progressive:              d0 = 0, a = 2, b = 2
//   interlaced BFF: d0 = 1, a = 3, b = 1    shifted (fields of        d0 = 2, a = 0, b = 4
//                                           neighbouring pictures):   or a = 4, b = 0
// Static vertical detail adds the same offset to all three, so only their differences are used.
//
// A lossy codec works on whole frames and discards small differences between their fields, which pulls d0
// down. The order asymmetry e survives longest, and real progressive video has none; and only motion well
// above the size of such losses proves that the two fields really are one picture. (Thresholds: see the
// interlaced and codec suites of tests/autotune/validate_autotune.py.)
constexpr double kFrameMotion = 8.0;    // mean same-parity difference of the moving blocks, code values
constexpr double kFrameCertain = 0.44;  // of at most 0.5: nothing but a progressive picture gets this close

PairClass Scanner::classify(double d0, double a, double b, double motion, double& e) {
    const double sum = a + b;
    if (sum <= 0.0) return PairClass::None;
    e = (b - a) / sum;
    const double lo = std::min(a, b), hi = std::max(a, b);
    const double u = std::fabs(e);
    const double v = (lo - d0) / sum;
    if (u < 0.05 && std::fabs(v) < 0.05) return PairClass::None;
    if (v > 0.05 && v > 0.7 * u) {
        if (u >= 0.05 || v <= 0.15) return PairClass::Leaning;
        return motion >= kFrameMotion || v > kFrameCertain ? PairClass::Progressive : PairClass::LikelyFrame;
    }
    if (v < -0.10 && v < -0.25 * u) {
        // The intra-frame distance must lie between the other two; when it is as large as the larger one
        // the motion is ambiguous (e.g. a periodic pattern moving by more than a quarter period per field)
        if (d0 >= 0.85 * hi) return PairClass::Inconsistent;
        // Fields a whole frame time apart differ as much as two frames do; interlaced fields are half as far
        // apart, but hard one-line edges can raise that to 0.8
        return d0 > 0.85 * motion ? PairClass::Shifted : PairClass::Leaning;
    }
    return u >= 0.05 ? PairClass::Interlaced : PairClass::None;
}

// 3:2 pulldown repeats one top field and one bottom field per five frames, two frames apart. A single field
// that repeats while the other parity moves does not occur in interlaced video, nor in held animation
// cels (both fields repeat together).
void Scanner::find_cadence(Window& w, double motion_floor, double noise, const std::vector<bool>& cut) {
    const size_t np = w.pairs.size();
    std::vector<double> asym(np, 0.0);
    std::vector<bool> valid(np, false);
    w.single_parity_repeats = 0;
    w.report.cadence = 0.0;
    for (size_t t = 0; t < np; ++t) {
        if (cut[t]) continue;
        const PairData& p = w.pairs[t];
        double tt = 0.0, bb = 0.0;
        int n = 0;
        for (size_t i = 0; i < p.tt.size(); ++i) {
            if (std::max(p.tt[i], p.bb[i]) <= motion_floor) continue;   // changes in neither field
            ++n;
            tt += std::max(0.0, p.tt[i] - noise);
            bb += std::max(0.0, p.bb[i] - noise);
        }
        if (n < 4 || tt + bb <= 0.0) continue;
        valid[t] = true;
        asym[t] = (tt - bb) / (tt + bb);
        w.single_parity_repeats += std::fabs(asym[t]) > 0.6;
    }
    if (np + 1 < 20) return;   // fewer than four cycles
    for (int phase = 0; phase < 5; ++phase) {
        for (int gap : {2, 3}) {   // 2: TFF pulldown, 3: BFF
            double num = 0.0, za = 0.0, zz = 0.0;
            int expected[2] = {0, 0}, hits[2] = {0, 0}, stray = 0, others = 0;
            for (size_t t = 0; t < np; ++t) {
                if (!valid[t]) continue;
                const int k = static_cast<int>(t % 5);
                const double z = k == phase ? -1.0 : (k == (phase + gap) % 5 ? 1.0 : 0.0);
                num += asym[t] * z;
                za += asym[t] * asym[t];
                zz += z * z;
                if (z != 0.0) {
                    ++expected[z > 0.0];
                    hits[z > 0.0] += asym[t] * z > 0.5;
                } else {
                    ++others;
                    stray += std::fabs(asym[t]) > 0.5;
                }
            }
            if (za <= 0.0 || zz <= 0.0) continue;
            const double corr = num / std::sqrt(za * zz);
            const bool ok = std::min(hits[0], hits[1]) >= 3 && hits[0] + hits[1] >= 7 &&
                            hits[0] + hits[1] >= 0.8 * (expected[0] + expected[1]) &&
                            stray <= 0.15 * others;
            if (ok && corr > w.report.cadence) w.report.cadence = corr;
        }
    }
}

void Scanner::judge(Window& w) const {
    WindowReport& r = w.report;
    const size_t np = w.pairs.size();
    r.frames = static_cast<int>(w.frames.size());
    r.moving_pairs = r.interlaced_pairs = r.progressive_pairs = r.shifted_pairs = 0;
    r.moving_blocks = 0;
    r.type = ContentType::Unknown;
    r.mixed = false;
    r.activity = 0.0;
    w.judged.assign(np, {});

    const NoiseEstimate ne = estimate_noise(w.noise_blocks);
    r.sigma = ne.sigma();
    if (percentile(w.lit, 0.75) < 0.01) { r.status = WindowStatus::Black; return; }
    if (np == 0 || w.bx * w.by == 0) { r.status = WindowStatus::Static; return; }

    // A block moves when its same-parity difference exceeds what noise alone gives (1.13 sigma). Noise that
    // slips through adds the same amount to all field distances, so it weakens a verdict but cannot turn it.
    const double floor = 1.0 + 1.5 * 1.128 * ne.sigma();

    // Scene cuts
    std::vector<double> mean_diff(np), moving_share(np);
    const double nb = static_cast<double>(w.bx * w.by);
    for (size_t t = 0; t < np; ++t) {
        double s = 0.0;
        int m = 0;
        for (size_t i = 0; i < w.pairs[t].tt.size(); ++i) {
            const double d = 0.5 * (w.pairs[t].tt[i] + w.pairs[t].bb[i]);
            s += d;
            m += d > floor;
        }
        mean_diff[t] = s / nb;
        moving_share[t] = m / nb;
    }
    const double typical = median(mean_diff);
    std::vector<bool> cut(np, false);
    int cuts = 0;
    for (size_t t = 0; t < np; ++t) {
        cut[t] = moving_share[t] > 0.6 && mean_diff[t] > 8.0 && mean_diff[t] > 3.0 * typical + 4.0;
        cuts += cut[t];
    }

    // Judge the pairs
    const int need = std::max(4, static_cast<int>(0.002 * nb));
    std::vector<double> es;
    double activity = 0.0;
    int n_ok = 0, leaning = 0;
    r.likely_frame_pairs = 0;
    for (size_t t = 0; t < np; ++t) {
        if (cut[t]) continue;
        ++n_ok;
        activity += moving_share[t];
        const PairData& p = w.pairs[t];
        double d0 = 0.0, a = 0.0, b = 0.0, motion = 0.0;
        int m = 0;
        for (size_t i = 0; i < p.tt.size(); ++i) {
            const double d = 0.5 * (p.tt[i] + p.bb[i]);
            if (d <= floor) continue;
            ++m;
            motion += d;
            d0 += p.d0[i];
            a += p.a[i];
            b += p.b[i];
        }
        if (m < need) continue;
        PairJudgement& j = w.judged[t];
        j.blocks = m;
        j.cls = classify(d0 / m, a / m, b / m, motion / m, j.e);
        ++r.moving_pairs;
        r.moving_blocks += m;
        r.interlaced_pairs  += j.cls == PairClass::Interlaced;
        r.progressive_pairs += j.cls == PairClass::Progressive;
        r.shifted_pairs     += j.cls == PairClass::Shifted;
        leaning             += j.cls == PairClass::Leaning;
        r.likely_frame_pairs += j.cls == PairClass::LikelyFrame;
        if (j.cls == PairClass::Interlaced) es.push_back(j.e);
    }
    r.activity = n_ok ? activity / n_ok : 0.0;
    r.order_e = median(es);
    find_cadence(w, floor, 1.128 * r.sigma, cut);

    // Window status
    int rising = 0, falling = 0;
    for (size_t t = 0; t < np; ++t) {
        rising  += w.luma[t + 1] > w.luma[t] + 0.25;
        falling += w.luma[t + 1] < w.luma[t] - 0.25;
    }
    const bool fade = np >= 6 && std::max(rising, falling) >= 0.9 * static_cast<double>(np) &&
                      std::fabs(w.luma.back() - w.luma.front()) > 1.0 * static_cast<double>(np);
    r.status = cuts > static_cast<int>(np) / 5 ? WindowStatus::SceneCut
             : fade                            ? WindowStatus::Fade
             : r.moving_pairs == 0             ? WindowStatus::Static
                                               : WindowStatus::Active;

    // Content type
    const int judged = r.interlaced_pairs + r.progressive_pairs + r.shifted_pairs;
    if (r.cadence > 0.75) {
        r.type = ContentType::Telecine32;
    } else if (judged >= 3) {
        const int unsure = leaning + r.likely_frame_pairs;
        const int top = std::max({r.interlaced_pairs, r.progressive_pairs, r.shifted_pairs});
        if (top < 0.8 * judged) {
            r.mixed = judged >= unsure;
        } else if (top == r.interlaced_pairs) {
            if (top >= unsure) r.type = ContentType::Interlaced;
        } else if (top >= 0.8 * (judged + unsure)) {
            // A verdict that stops the conversion has to hold for nearly every pair
            r.type = top == r.progressive_pairs ? ContentType::Progressive : ContentType::PhaseShifted;
        }
    }
}

// The verdict could change with a longer look at the same place
bool wants_extension(const Window& w) {
    const WindowReport& r = w.report;
    if (r.status == WindowStatus::Black || r.status == WindowStatus::Static) return false;
    return r.mixed || r.type == ContentType::Unknown || w.single_parity_repeats > 0;
}

// ============================================================================
// Texture of the representative windows
// ============================================================================
// Mismatch of static, detailed blocks between the two fields: what a bob deinterlacer turns into flicker
double shimmer_of(const Window& w) {
    std::vector<double> v;
    const double noise = 1.128 * w.report.sigma;
    for (const PairData& p : w.pairs) {
        for (size_t i = 0; i < p.tt.size(); ++i) {
            if (0.5 * (p.tt[i] + p.bb[i]) <= 0.5 + 1.3 * noise) v.push_back(std::max(0.0, p.d0[i] - noise));
        }
    }
    return percentile(std::move(v), 0.95);
}

// Horizontal gradient at the strongest of the 8 column phases against the median phase, within one field
double blockiness_of(const Fields& f) {
    std::array<double, 8> sum{};
    std::array<int64_t, 8> n{};
    for (int y = 0; y < f.h; ++y) {
        const int16_t* r = f.row(0, y);
        for (int x = 2; x + 1 < f.w; ++x) {
            // Step across the edge beyond the gradients next to it, so texture does not count
            const int step = std::abs(r[x] - r[x - 1]);
            const int side = (std::abs(r[x - 1] - r[x - 2]) + std::abs(r[x + 1] - r[x])) / 2;
            sum[static_cast<size_t>(x & 7)] += std::min(std::max(0, step - side), 16 * 16);
            ++n[static_cast<size_t>(x & 7)];
        }
    }
    std::vector<double> phase;
    for (size_t i = 0; i < 8; ++i) phase.push_back(n[i] ? sum[i] / static_cast<double>(n[i]) : 0.0);
    const double mid = median(phase);
    return mid > 0.05 ? *std::max_element(phase.begin(), phase.end()) / mid : 1.0;
}

// ============================================================================
// Sampling: which frames are read
// ============================================================================
class Sampler {
public:
    Sampler(FrameProvider& src, AutoBudget budget)
        : src_(src), plan_(plan_for(budget)), scan_(src.format()),
          max_frames_(frames_in_budget(src.format())),
          frame_bytes_(HostFrame::bytes(src.format())) {}

    void run() {
        const int64_t n = src_.frame_count();
        const int len = std::min(plan_.frames, max_frames_);
        if (!src_.seekable() || n <= whole_clip_frames(plan_, len)) {
            // The whole clip, or everything a pipe has buffered
            const int64_t total = std::min(n, std::max<int64_t>(plan_.prefix, whole_clip_frames(plan_, len)));
            const int step = std::min(kLongWindow, max_frames_);
            for (int64_t s = 0; s < total;) {
                int64_t e = std::min<int64_t>(total, s + step);
                if (total - e < step / 2 && total - s <= max_frames_) e = total;   // no short last window
                add_window(s, static_cast<int>(e - s), false);
                s = e;
            }
            whole_ = src_.seekable();
            return;
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < plan_.windows; ++i) add_window(window_start(plan_, len, n, pass, i), len, true);
            if (active() >= 3) break;   // the second pass is for clips in which little moves
        }
    }

    std::vector<Window>& windows() { return windows_; }
    int  frames_read() const { return frames_read_; }
    bool whole() const { return whole_; }
    const std::array<int, 4>& tags() const { return tags_; }

    int active() const {
        return static_cast<int>(std::count_if(windows_.begin(), windows_.end(), [](const Window& w) {
            return w.report.status == WindowStatus::Active;
        }));
    }

private:
    void add_window(int64_t start, int len, bool extend) {
        Window w;
        w.report.start = start;
        extend_to(w, len);
        if (w.frames.empty()) return;
        scan_.judge(w);
        if (extend && len < kLongWindow && wants_extension(w)) {
            extend_to(w, std::min(kLongWindow, max_frames_));
            scan_.judge(w);
        }
        w.last = Fields{};
        if (w.report.status == WindowStatus::Black) w.frames.clear();
        windows_.push_back(std::move(w));
    }

    void extend_to(Window& w, int len) {
        while (static_cast<int>(w.frames.size()) < len) {
            make_room(w);
            FieldTag tag = FieldTag::Unknown;
            auto f = src_.read(w.report.start + static_cast<int64_t>(w.frames.size()), tag);
            if (!f) break;
            ++frames_read_;
            ++tags_[static_cast<size_t>(tag)];
            scan_.append(w, std::move(f), tag);
        }
    }

    // Keeps the cached frames of all windows within kAutoTuneMaxBytes: the least active window goes first
    void make_room(const Window& current) {
        while (true) {
            size_t held = current.frames.size() + 1;
            Window* least = nullptr;
            for (Window& w : windows_) {
                if (w.frames.empty()) continue;
                held += w.frames.size();
                if (!least || w.report.activity < least->report.activity) least = &w;
            }
            if (!least || held * frame_bytes_ <= kAutoTuneMaxBytes) return;
            least->frames.clear();
        }
    }

    FrameProvider& src_;
    BudgetPlan plan_;
    Scanner scan_;
    int max_frames_;
    size_t frame_bytes_;
    std::vector<Window> windows_;
    std::array<int, 4> tags_{};
    int frames_read_ = 0;
    bool whole_ = false;   // every frame of the clip was read
};

// ============================================================================
// Verdicts
// ============================================================================
Confidence lower(Confidence c) { return c == Confidence::High ? Confidence::Medium : Confidence::Low; }

struct Verdict {
    AutoTuneResult& r;
    std::vector<Window>& ws;
    bool whole;

    // Windows with a fade or several cuts count only when there is nothing better
    bool usable(const Window& w) const {
        const auto good = [](const Window& x) { return x.report.status == WindowStatus::Active; };
        if (good(w)) return true;
        return (w.report.status == WindowStatus::Fade || w.report.status == WindowStatus::SceneCut) &&
               std::none_of(ws.begin(), ws.end(), good);
    }

    // Too little seen for high confidence. The frame count may be a container's claim about a damaged file
    bool brief() const { return r.prefix_only || r.frame_count < kShortClip || r.frames_read < kShortClip; }

    void content() {
        int ni = 0, np = 0, ns = 0, nt = 0, nm = 0, judged = 0, moving = 0, likely_frame = 0;
        for (const Window& w : ws) {
            if (!usable(w)) continue;
            const WindowReport& p = w.report;
            judged += p.interlaced_pairs + p.progressive_pairs + p.shifted_pairs;
            ni += p.type == ContentType::Interlaced;
            np += p.type == ContentType::Progressive;
            ns += p.type == ContentType::PhaseShifted;
            nt += p.type == ContentType::Telecine32;
            nm += p.mixed;
            moving += p.moving_pairs;
            likely_frame += p.likely_frame_pairs + p.progressive_pairs;
        }
        const int known = ni + np + ns + nt + nm;
        const bool enough = judged >= 10 && (known >= 2 || whole);
        Confidence c = enough ? Confidence::High : (judged >= 5 ? Confidence::Medium : Confidence::Low);
        if (known == 0) {
            r.content = ContentType::Unknown;
            c = Confidence::Low;
            if (likely_frame >= 5 && likely_frame >= 0.8 * moving) {
                r.warnings.push_back("this clip may be progressive, but it moves too little to be sure: if moving "
                                     "edges show no comb lines, it does not need deinterlacing");
            }
        } else if (nt > 0 && ni == 0 && nt >= np + ns + nm) {
            r.content = ContentType::Telecine32;
            if (nt < 0.75 * known) c = std::min(c, Confidence::Medium);
        } else if (std::max({ni, np, ns}) + nm == known && 4 * nm <= known) {
            // At most a quarter of the windows undecided, and all others agree
            r.content = ni ? ContentType::Interlaced : np ? ContentType::Progressive : ContentType::PhaseShifted;
            if (nm) c = std::min(c, Confidence::Medium);
        } else {
            r.content = ContentType::Hybrid;
            c = Confidence::Low;
        }
        if (brief()) c = std::min(c, Confidence::Medium);
        r.content_confidence = c;
    }

    void order(const std::array<int, 4>& tags, FieldTag stream_tag, FieldOrder user) {
        // What the source says about itself
        const int tff = tags[static_cast<size_t>(FieldTag::TFF)], bff = tags[static_cast<size_t>(FieldTag::BFF)];
        if (tff + bff > 0) r.metadata = tff >= bff ? FieldTag::TFF : FieldTag::BFF;
        else if (stream_tag != FieldTag::Unknown) r.metadata = stream_tag;
        else if (tags[static_cast<size_t>(FieldTag::Progressive)] > 0) r.metadata = FieldTag::Progressive;

        // What the motion says
        std::vector<double> es;
        int inconsistent = 0;
        for (const Window& w : ws) {
            if (!usable(w)) continue;
            for (const PairJudgement& j : w.judged) {
                inconsistent += j.cls == PairClass::Inconsistent;
                if (j.cls != PairClass::Interlaced && (j.cls != PairClass::Leaning || std::fabs(j.e) < 0.05)) continue;
                es.push_back(j.e);
                r.order_blocks += j.blocks;
            }
        }
        r.order_pairs = static_cast<int>(es.size());
        r.order_e = median(es);
        const auto agree = std::count_if(es.begin(), es.end(), [&](double e) { return e * r.order_e > 0.0; });
        r.order_agreement = es.empty() ? 0.0 : static_cast<double>(agree) / static_cast<double>(es.size() + inconsistent);
        const double strength = std::fabs(r.order_e);
        const bool strong = strength >= 0.15 && r.order_agreement >= 0.90 && r.order_pairs >= 8 &&
                            r.order_blocks >= 100;
        const bool fair = strength >= 0.08 && r.order_agreement >= 0.75 && r.order_pairs >= 4;
        const FieldOrder seen = r.order_e > 0.0 ? FieldOrder::TFF : FieldOrder::BFF;
        if (strong) r.content_order = seen;

        const bool tagged = r.metadata == FieldTag::TFF || r.metadata == FieldTag::BFF;
        const FieldOrder meta = r.metadata == FieldTag::BFF ? FieldOrder::BFF : FieldOrder::TFF;
        const auto name = [](FieldOrder o) { return std::string(o == FieldOrder::BFF ? "BFF" : "TFF"); };
        const Confidence top = brief() ? Confidence::Medium : Confidence::High;

        if (user != FieldOrder::Auto) {
            r.order = user;
            r.order_origin = OrderOrigin::User;
            r.order_confidence = Confidence::High;
            if (strong && seen != user) {
                r.warnings.push_back("the field order was set to " + name(user) + ", but the motion in this clip is " +
                                     name(seen) + " (wrong order makes motion judder back and forth)");
            }
        } else if (strong) {
            r.order = seen;
            r.order_origin = OrderOrigin::Content;
            r.order_confidence = top;
            if (tagged && seen != meta) {
                r.warnings.push_back("the source is flagged " + name(meta) + ", but its motion is " + name(seen) +
                                     ": using " + name(seen));
            }
        } else if (tagged) {
            r.order = meta;
            r.order_origin = OrderOrigin::Metadata;
            r.order_confidence = fair && seen == meta ? Confidence::Medium : Confidence::Low;
            if (fair && seen != meta) {
                r.warnings.push_back("the source is flagged " + name(meta) + ", but its motion hints at " + name(seen) +
                                     "; keeping " + name(meta) + ", please check the result");
            }
        } else if (fair) {
            r.order = seen;
            r.order_origin = OrderOrigin::Content;
            r.order_confidence = Confidence::Medium;
        } else {
            r.order = FieldOrder::TFF;
            r.order_origin = OrderOrigin::Default;
            r.order_confidence = Confidence::Low;
        }
    }

    // Up to four windows of the content that will be deinterlaced: most motion, most detail, most noise,
    // and the one with typical motion
    std::vector<Window*> select() {
        std::vector<Window*> pool;
        const auto fill = [&](auto accept) {
            if (!pool.empty()) return;
            for (Window& w : ws) if (!w.frames.empty() && accept(w.report)) pool.push_back(&w);
        };
        if (r.content == ContentType::Hybrid) {
            fill([](const WindowReport& p) { return p.type == ContentType::Interlaced || p.mixed; });
        }
        fill([](const WindowReport& p) { return p.status == WindowStatus::Active; });
        fill([](const WindowReport&) { return true; });
        std::vector<Window*> out;
        const auto take = [&](auto key) {
            Window* best = nullptr;
            for (Window* w : pool) {
                if (w->report.selected) continue;
                if (!best || key(w->report) > key(best->report)) best = w;
            }
            if (best) { best->report.selected = true; out.push_back(best); }
        };
        std::vector<double> act;
        for (Window* w : pool) act.push_back(w->report.activity);
        const double typical = median(act);
        take([](const WindowReport& p) { return p.activity; });
        take([](const WindowReport& p) { return p.detail; });
        take([](const WindowReport& p) { return p.sigma; });
        take([&](const WindowReport& p) { return -std::fabs(p.activity - typical); });
        return out;
    }

    void texture() {
        const std::vector<Window*> sel = select();
        const bool full = r.format.color_range == 2;
        std::vector<double> sv, ss, st, sc, skip, sig, spread, spread_c, shimmer, block, motion;
        int fallback = 0, unconfirmed = 0;
        for (Window* w : sel) {
            std::vector<NoiseBlock> blocks[3];
            for (size_t t = 0; t + 1 < w->frames.size(); t += 3) {
                for (int p = 0; p < 3; ++p) {
                    const Fields a = load_fields(*w->frames[t], r.format, p, false);
                    const Fields b = load_fields(*w->frames[t + 1], r.format, p, false);
                    collect_noise_blocks(a, b, full, blocks[p]);
                    if (p == 0 && t % 6 == 0) block.push_back(blockiness_of(a));
                }
            }
            // A window without usable blocks says nothing about the noise: it is no reading of 0
            const NoiseEstimate y = estimate_noise(blocks[0]);
            if (y.blocks > 0) {
                sv.push_back(y.v);
                ss.push_back(y.s);
                st.push_back(y.t);
                skip.push_back(y.skip);
                sig.push_back(y.sigma());
                spread.push_back(y.spread);
                fallback += y.fallback;
                unconfirmed += y.unconfirmed();
            }
            const NoiseEstimate u = estimate_noise(blocks[1], true), v = estimate_noise(blocks[2], true);
            const NoiseEstimate& c = v.blocks == 0 || u.sigma() > v.sigma() ? u : v;
            if (c.blocks > 0) {
                sc.push_back(c.sigma());
                spread_c.push_back(c.spread);
            }
            shimmer.push_back(shimmer_of(*w));
        }
        for (const Window& w : ws) if (usable(w)) motion.push_back(w.report.activity);
        NoiseReport& n = r.noise;
        n.sigma = median(sig);
        n.sigma_v = median(sv);
        n.sigma_s = median(ss);
        n.sigma_t = median(st);
        n.sigma_c = median(sc);
        n.skip_share = median(skip);
        if (!spread.empty()) n.spread = median(spread);
        if (!spread_c.empty()) n.spread_c = median(spread_c);
        const int measured = static_cast<int>(sig.size());
        n.measured = measured > 0;
        n.spatial_fallback = 2 * fallback > measured;
        n.confidence = !n.measured ? Confidence::Low
                     : (r.prefix_only || measured < 2) ? Confidence::Medium : Confidence::High;
        if (n.spatial_fallback) n.confidence = lower(n.confidence);
        // Nothing but repeated blocks: frozen noise and fine detail look the same within a field
        if (2 * unconfirmed > measured) n.confidence = Confidence::Low;
        // Moving texture looks like noise to both estimates, but not equally in every block
        if (n.sigma_t > 1.35 * n.sigma_v && n.sigma_t > 1.5) n.confidence = lower(n.confidence);
        if (n.spread > kUniform) n.confidence = lower(n.confidence);
        r.shimmer_risk = median(shimmer);
        r.blockiness = block.empty() ? 1.0 : median(block);
        double m = 0.0;
        for (double v : motion) m += v;
        r.motion = motion.empty() ? 0.0 : m / static_cast<double>(motion.size());
    }
};

// ============================================================================
// Text helpers (std::to_chars: the host application may have set a locale with a decimal comma)
// ============================================================================
std::string num(double v, int digits) {
    char buf[64];
    if (!std::isfinite(v)) v = 0.0;
    const auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, digits);
    return res.ec == std::errc() ? std::string(buf, res.ptr) : std::string("0");
}

// Shortest text that reads back as the same float
std::string float_text(float v) {
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return res.ec == std::errc() ? std::string(buf, res.ptr) : std::string("0");
}

std::string compact(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

std::string lower_text(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Text from outside (paths) may be invalid UTF-8 on POSIX: such bytes become U+FFFD
std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7F) {
                        static constexpr char kHex[] = "0123456789abcdef";
                        out += "\\u00";
                        out += kHex[c >> 4];
                        out += kHex[c & 15];
                    } else {
                        out += static_cast<char>(c);
                    }
            }
            ++i;
            continue;
        }
        const size_t len = c >= 0xC2 && c <= 0xDF ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
        bool ok = len != 0 && i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
        if (ok && len > 2) {   // overlong forms, surrogates, above U+10FFFF
            const unsigned char d = static_cast<unsigned char>(s[i + 1]);
            ok = !((c == 0xE0 && d < 0xA0) || (c == 0xED && d > 0x9F) || (c == 0xF0 && d < 0x90) ||
                   (c == 0xF4 && d > 0x8F));
        }
        if (ok) {
            out.append(s, i, len);
            i += len;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out + "\"";
}

std::string python_quote(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (c == '\n') { out += "\\n"; continue; }
        if (c == '\r') { out += "\\r"; continue; }
        out += c;
    }
    return out + "\"";
}

const char* order_name(FieldOrder o) {
    return o == FieldOrder::TFF ? "TFF" : (o == FieldOrder::BFF ? "BFF" : "unknown");
}

const char* tag_name(FieldTag t) {
    switch (t) {
        case FieldTag::Unknown:     return "none";
        case FieldTag::Progressive: return "progressive";
        case FieldTag::TFF:         return "TFF";
        case FieldTag::BFF:         return "BFF";
    }
    return "none";
}

const char* origin_name(OrderOrigin o) {
    switch (o) {
        case OrderOrigin::Default:  return "default";
        case OrderOrigin::Metadata: return "metadata";
        case OrderOrigin::Content:  return "content";
        case OrderOrigin::User:     return "user";
    }
    return "default";
}

const char* status_name(WindowStatus s) {
    switch (s) {
        case WindowStatus::Active:   return "active";
        case WindowStatus::Black:    return "black";
        case WindowStatus::Static:   return "static";
        case WindowStatus::Fade:     return "fade";
        case WindowStatus::SceneCut: return "scene-cut";
    }
    return "active";
}

// ============================================================================
// Recommendation (rules only: nothing is rendered or scored)
// ============================================================================
constexpr double kNoisySigma  = 2.0;    // denoising is suggested from here on
constexpr double kGrainSigma  = 1.0;    // below this there is no grain worth keeping or removing
constexpr double kChromaSigma = 1.5;
// PSNR against the clean picture peaks at 0.4 to 0.8 sigma for white noise and grain of sigma 2 to 7 (textured
// and flat titles); 0.5 is within 0.7 dB of the best everywhere and never worse than no denoising
constexpr double kEzDenoisePerSigma = 0.5;
constexpr double kEzDenoiseCautious = 0.4;   // medium confidence: motion and detail only ever raise the reading
constexpr float  kEzDenoiseMax = 4.0f;  // sigma 8: a higher reading is more likely fine texture in fast motion
// The two strengths tried in trial runs, together with SourceMatch 1
constexpr double kLightDenoise  = 0.25;
constexpr double kMediumDenoise = 0.5;

float round1(double v) { return static_cast<float>(std::round(v * 10.0) / 10.0); }

bool noisy_chroma(const NoiseReport& n) { return n.sigma_c >= kChromaSigma && n.spread_c <= kUniform; }

// Noise settings and the line about them, for a noise level of sigma: the reading of stage 1, or the better one of the
// trial runs
std::string noise_advice(AutoTuneResult& r, const AutoTuneOptions& opt, double sigma) {
    r.suggested_ez_denoise = 0.0;
    r.suggested_chroma_noise = false;
    const bool chroma = noisy_chroma(r.noise) && !opt.locks.chroma_noise;
    // Fine detail, or texture that moves everywhere, can pass for noise: then only the weakest setting is safe
    const bool unsure = r.noise.confidence == Confidence::Low;
    const float ez = unsure ? 0.5f : std::clamp(
        round1((r.noise.confidence == Confidence::High ? kEzDenoisePerSigma : kEzDenoiseCautious) * sigma),
        0.5f, kEzDenoiseMax);
    const std::string level = !r.noise.measured ? "the noise could not be measured in this clip"
                            : "noise sigma " + std::string(unsure ? "at most " : "") + num(sigma, 1) +
                              (unsure ? ", hard to tell from picture detail here" : "");
    const std::string clean = r.noise.measured ? "the source is clean (" + level + ")." : level + ".";
    if (opt.noise_pinned) return "Noise processing: left as set by the user (" + level + ").";
    if (opt.grain == GrainPolicy::Denoise) {
        if (sigma < kGrainSigma) return "No denoising although it was requested: " + clean;
        r.params.ez_denoise = ez;
        if (chroma) r.params.chroma_noise = true;
        return "EZDenoise " + float_text(ez) + ": denoising was requested, " + level + ".";
    }
    if (opt.grain == GrainPolicy::Keep) {
        if (sigma < kGrainSigma) return "No grain processing although it was requested: " + clean;
        r.params.ez_keep_grain = unsure ? 0.4f : std::clamp(round1(sigma / 4.0), 0.4f, 1.2f);
        if (chroma) r.params.chroma_noise = true;
        return "EZKeepGrain " + float_text(r.params.ez_keep_grain) + ": keeping the grain was requested, " + level + ".";
    }
    if (sigma < kNoisySigma) return "";
    if (unsure) return "Noise is left alone (" + level + ").";
    r.suggested_ez_denoise = ez;
    r.suggested_chroma_noise = chroma;
    return "Noise is left alone (" + level + "). To reduce it, use EZDenoise=" + float_text(ez) +
           (chroma ? ", ChromaNoise=True" : "") + " (--ez-denoise " + float_text(ez) + (chroma ? " --chroma-noise" : "") + ").";
}

// Returns the index of the first line about noise in r.rationale
size_t recommend(AutoTuneResult& r, const AutoTuneOptions& opt) {
    r.params = opt.params;
    r.params.field_order = r.order;

    const bool progressive = r.content == ContentType::Progressive;
    const bool shifted     = r.content == ContentType::PhaseShifted;
    const bool telecine    = r.content == ContentType::Telecine32;
    if (progressive) {
        r.guidance = "The source is progressive: both fields of every frame show the same instant, so QTGMC has "
                     "nothing to deinterlace and would only soften the picture. Skip QTGMC; if the file is flagged "
                     "interlaced, correct the flag (ffmpeg -vf setfield=prog, VapourSynth std.SetFieldBased(0)).";
    } else if (shifted) {
        r.guidance = "The source is progressive, but every frame pairs fields of two neighbouring pictures. Skip "
                     "QTGMC and match the fields instead (ffmpeg -vf fieldmatch, VapourSynth vivtc.VFM).";
    } else if (telecine) {
        r.guidance = "The source is 3:2 telecined film. Skip QTGMC and restore the original film frames with "
                     "inverse telecine (ffmpeg -vf fieldmatch,decimate, VapourSynth vivtc.VFM + vivtc.VDecimate).";
    }
    const bool unsuitable = progressive || shifted || telecine;
    r.wrong_tool = unsuitable && r.content_confidence == Confidence::High;
    r.forced = r.wrong_tool && opt.force;
    if (unsuitable && !r.stop()) {
        r.warnings.push_back(std::string("the source looks ") +
                             (telecine ? "3:2 telecined" : "progressive") + " (" +
                             confidence_name(r.content_confidence) + " confidence). " + r.guidance);
    }

    // Confidence in "deinterlace this, with this field order"
    r.confidence = std::min(r.order_confidence, r.content_confidence);
    if (r.content == ContentType::Unknown || r.content == ContentType::Hybrid || (unsuitable && !r.wrong_tool)) {
        r.confidence = Confidence::Low;
    }
    if (r.stop()) r.confidence = r.content_confidence;   // the advice is then to leave QTGMC out
    else if (opt.grain != GrainPolicy::Auto && !opt.noise_pinned) {
        r.confidence = std::min(r.confidence, std::max(r.noise.confidence, Confidence::Medium));
    }

    r.rationale.push_back("Preset " + compact(preset_name(r.params.preset)) +
                          ": the default quality level, or the one given; it is not changed by the analysis.");
    std::string why;
    switch (r.order_origin) {
        case OrderOrigin::User:     why = "set by the user"; break;
        case OrderOrigin::Content:  why = "measured from motion"; break;
        case OrderOrigin::Metadata: why = "taken from the source's own flags, the motion gives no clear answer"; break;
        case OrderOrigin::Default:  why = "the default: neither the motion nor the source's flags give an answer"; break;
    }
    r.rationale.push_back(std::string("Field order ") + order_name(r.order) + ": " + why + ".");
    if (r.content == ContentType::Hybrid) {
        r.warnings.push_back("the clip mixes interlaced and progressive or telecined sections; the settings are "
                             "chosen for the interlaced ones, consider processing the sections separately");
    }

    const size_t noise_lines = r.rationale.size();
    if (std::string line = noise_advice(r, opt, r.noise.sigma); !line.empty()) r.rationale.push_back(std::move(line));
    return noise_lines;
}

// ============================================================================
// Stage 2: trial runs on the GPU
// ============================================================================
// Every candidate deinterlaces the same few short clips. The output O shows the instant of one source field, and
// that field's own lines y are known, but noisy. Stein's unbiased risk estimate gives the squared error against
// the clean picture all the same:
//     J = mean (O - y)^2 - s^2 + 2 s^2 mean p (O' - O) / b      over the known lines
// s is the noise level and O' the output for the source y + b p, with p random signs. Real noise is often
// correlated between neighbouring samples (tape, film grain, codecs); p is then filtered to the same correlation,
// because signs that are independent would miss most of the noise a denoiser leaves behind.
//
// J says nothing about the interpolated lines: settings that copy the known lines and fail in between look
// perfect. Three measures of what is seen then - shimmer, combing, halos - can veto a candidate, never favour it.
// The trials run at 16 bits over the full range, where 65535 is 255: the pipeline then computes with the very numbers
// it gets from the source itself
constexpr double kDeep = 65535.0 / 255.0;   // 16-bit steps per 8-bit code value
constexpr double kQ = kDeep / 4.0;    // outputs are compared in units of 4 of these steps
constexpr double kProbeStep = 2.0;    // b, in 8-bit code values
constexpr double kQuietSigma = 0.7;   // below: scored as noise-free, without the second run
// Noise that differs from block to block (spread above kUniform) is typical of compressed sources: their errors sit in
// the texture, and what is left in smooth places tells little about them. The error of common MPEG-2 / H.264 rates may
// then come on top of the measured level, or not, so the score averages both cases. Below kQuietSigma it does not: in
// a compressed clip that reads so low the candidates hardly differ, but in a clean one the wrong case costs a lot.
constexpr double kCodecSigma = 2.7;
constexpr int kTrialFields = 16;      // scored output fields per clip
constexpr int kProbeFields = 8;       // of them, with the perturbed source
constexpr int kMinTrialFields = 6;
constexpr int kB = 16;                // block size, frame lines
constexpr int kTile = 4;              // blocks per side of a bootstrap tile

// Calibrated on the training titles of tests/autotune/validate_autotune.py
constexpr double kJFloor = 0.10;      // squared code values: differences below it cannot be seen
constexpr double kMinGain = 0.05;     // ln(J) that a candidate must win on average, and may lose on no clip
constexpr double kTie = 0.023026;     // 0.1 dB
constexpr double kMinSupport = 0.95;
constexpr int    kBootstrap = 200;
constexpr double kShimmerRatio = 1.02, kShimmerBase = 0.85, kShimmerNoise = 0.25;
// Grain that is kept on purpose alternates by about 1.26 sigma. On the training titles, candidates that are truly better
// add at most kShimmerBase + 0.64 sigma and the harmful ones at least kShimmerBase + 1.63 sigma
constexpr double kShimmerKeep = 1.25;
constexpr double kCombRatio = 1.25, kCombBase = 0.25, kCombNoise = 0.15;
constexpr double kHaloRatio = 1.85, kHaloBase = 0.005;
constexpr double kCopyRatio = 0.02;

struct TrialPlan { int screen; int clips; };   // clips for all candidates, clips for the finalists

TrialPlan trial_plan(AutoBudget b) {
    switch (b) {
        case AutoBudget::Fast:     return {1, 1};
        case AutoBudget::Balanced: return {1, 3};
        case AutoBudget::Thorough: return {4, 4};
    }
    return {1, 3};
}

// Runs fn(0 .. n-1) on a few threads. fn must not throw, and its results must not depend on the order
template <class F>
void parallel_for(int n, const F& fn) {
    const int threads = std::min(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u)));
    std::atomic<int> next{0};
    const auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); };
    struct Pool {
        std::vector<std::thread> t;
        ~Pool() { for (std::thread& x : t) x.join(); }
    } pool;
    pool.t.reserve(static_cast<size_t>(std::max(1, threads)));
    try {
        for (int i = 1; i < threads; ++i) pool.t.emplace_back(work);
    } catch (const std::system_error&) {
        // no more threads: the ones there do the work
    }
    work();
}

// xorshift64*, the same sequence everywhere (the distributions of <random> differ between libraries)
struct Random {
    uint64_t s;
    explicit Random(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull | 1u) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(((next() >> 32) * n) >> 32); }
};

// ---- Candidates ----
// What c changes in the settings of the anchor: taken from the settings themselves, so it leaves out what a lock kept
std::string changes(const QTGMCParams& anchor, const QTGMCParams& c) {
    const auto value = [](const ExportedParam& p) {
        switch (p.type) {
            case ExportedParam::Type::Flag:  return std::string(p.i ? "" : " off");
            case ExportedParam::Type::Int:   return ' ' + std::to_string(p.i);
            case ExportedParam::Type::Float: return ' ' + float_text(static_cast<float>(p.f));
            case ExportedParam::Type::Text:  return ' ' + p.s;
        }
        return std::string();
    };
    const std::vector<ExportedParam> before = export_params(anchor), after = export_params(c);
    const auto find = [](const std::vector<ExportedParam>& v, const std::string& name) {
        return std::find_if(v.begin(), v.end(), [&](const ExportedParam& p) { return p.vs == name; });
    };
    std::string out;
    for (const ExportedParam& p : after) {
        const auto old = find(before, p.vs);
        if (old == before.end() || value(*old) != value(p)) out += (out.empty() ? "" : ", ") + p.vs + value(p);
    }
    for (const ExportedParam& p : before) {
        if (find(after, p.vs) == after.end()) out += (out.empty() ? "" : ", ") + p.vs + " as by default";
    }
    return out;
}

bool processes_noise(const TrialCandidate& c) { return c.id[0] == 'D' || c.id[0] == 'K'; }

std::vector<TrialCandidate> candidate_grid(const AutoTuneResult& r, const AutoTuneOptions& opt, double sigma) {
    QTGMCParams base = opt.params;
    base.field_order = r.order;
    const AutoTuneLocks& lock = opt.locks;
    const bool weights = !base.nnedi3_weights_path.empty() || !opt.weights_path.empty();

    std::vector<TrialCandidate> out;
    std::vector<std::string> seen;
    // false: the change contradicts something the user set (SourceMatch with MEFusion or Draft, ...)
    const auto add = [&](const char* id, int cost, const auto& change, const char* label = nullptr) {
        TrialCandidate c;
        c.id = id;
        c.cost = cost;
        c.params = base;
        change(c.params);
        QTGMCParams full = c.params;
        if (full.nnedi3_weights_path.empty()) full.nnedi3_weights_path = opt.weights_path;
        try {
            full.resolve();
        } catch (const std::exception&) {
            return false;
        }
        std::string key = full.summary();
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) return true;   // locked settings leave no difference
        seen.push_back(std::move(key));
        c.label = label ? label : changes(base, c.params);
        out.push_back(std::move(c));
        return true;
    };
    // The cost is that of the preset Slower on an RX 9070 XT; only the order matters
    const auto sm = [&](QTGMCParams& p, int level) { if (!lock.source_match) p.source_match = level; };
    add("C0", 100, [](QTGMCParams&) {}, "anchor");
    add("C1", 120, [&](QTGMCParams& p) { sm(p, 1); });
    add("C2", 140, [&](QTGMCParams& p) { sm(p, 2); });
    add("C3", 160, [&](QTGMCParams& p) {
        sm(p, 2);
        if (!lock.edi) {
            p.edi_mode = weights ? EdiMode::BwdifNnedi3 : EdiMode::BwdifEdi;
            p.edi_mode_override = true;
        }
        if (!lock.refine_motion) p.refine_motion = true;
        if (!lock.lossless) p.lossless = 2;
    });
    add("C4", 100, [&](QTGMCParams& p) { if (!lock.sharpness) p.sharpness = 0.2f; });

    if (!opt.noise_pinned && sigma >= kGrainSigma) {
        const bool chroma = !lock.chroma_noise && noisy_chroma(r.noise);
        // Together with SourceMatch, or without it where the user's settings do not allow it
        const auto add_noise = [&](const char* id, int cost, int level, float QTGMCParams::*strength, float value) {
            const auto alone = [&](QTGMCParams& p) {
                p.*strength = value;
                if (chroma) p.chroma_noise = true;
            };
            if (!add(id, cost, [&](QTGMCParams& p) { alone(p); sm(p, level); })) add(id, cost - 20 * level, alone);
        };
        const auto denoise = [&](double per_sigma) { return std::clamp(round1(per_sigma * sigma), 0.3f, kEzDenoiseMax); };
        if (opt.grain == GrainPolicy::Denoise) {
            add_noise("D1", 135, 1, &QTGMCParams::ez_denoise, denoise(kLightDenoise));
            add_noise("D2", 136, 1, &QTGMCParams::ez_denoise, denoise(kMediumDenoise));
        } else if (opt.grain == GrainPolicy::Keep) {
            add_noise("K1", 155, 2, &QTGMCParams::ez_keep_grain, std::clamp(round1(sigma / 4.0), 0.4f, 1.2f));
        }
    }
    if (opt.challenge) {
        add("X1", 1, [](QTGMCParams& p) { p.sharpness = 3.0f; }, "over-sharpened");
        add("X2", 1, [](QTGMCParams& p) {
            p.edi_mode = EdiMode::Bob;
            p.edi_mode_override = true;
            p.source_match = p.tr1 = p.tr2 = p.rep0 = p.rep2 = 0;
            p.sharpness = 0.0f;
        }, "plain bob");
        add("X3", 1, [](QTGMCParams& p) { p.lossless = 1; p.sharpness = 3.0f; }, "over-sharpened, known lines copied");
    }
    return out;
}

// Fields a pushed field needs ahead of it: QtgmcPipeline::lookahead_fields() of resolved settings, needed before any
// pipeline exists because all candidates are scored on the same fields. Checked against the pipeline later.
int lookahead_of(const QTGMCParams& p) {
    const bool temporal_edi = p.edi_mode == EdiMode::BWDIF || p.edi_mode == EdiMode::Yadif ||
                              p.edi_mode == EdiMode::RepYadif || p.edi_mode == EdiMode::BwdifNnedi3 ||
                              p.edi_mode == EdiMode::BwdifEdi;
    const int before = std::max({p.tr0, temporal_edi ? 2 : 0, p.noise_process > 0 && !p.denoise_mc ? p.noise_tr : 0});
    const int match = p.source_match == 0 ? 0 : p.tr1 + (p.source_match - 1) * p.match_tr2;
    return before + (p.noise_process == 1 && p.denoise_mc ? 2 : 1) * p.max_tr + p.tr2 + match;
}

QTGMCParams trial_params(const TrialCandidate& c, const AutoTuneOptions& opt) {
    QTGMCParams p = c.params;
    if (p.nnedi3_weights_path.empty()) p.nnedi3_weights_path = opt.weights_path;
    p.fps_divisor = 1;   // field-to-field flicker only shows at double rate
    return p;
}

// ---- Clips ----
struct Shift { int8_t dx = 0, dy = 0; bool good = false; };   // motion over two fields: samples, field lines

struct Clip {
    TrialClip info;
    std::vector<std::shared_ptr<const HostFrame>> frames;
    int bw = 0, bh = 0;                          // blocks per row and column
    enum Kind : uint8_t { Other, Moving, Empty };
    std::vector<std::vector<uint8_t>> kind;      // [scored field][block]
    std::vector<std::vector<Shift>> shift;       // [scored field, but the last two][block]
};

// Which blocks move, and where the content of each block is two fields later
void analyse_clip(Clip& c, const VideoFormat& fmt, bool bff, double sigma) {
    const int w = fmt.width;
    const size_t nb = static_cast<size_t>(c.bw) * static_cast<size_t>(c.bh);
    c.kind.assign(static_cast<size_t>(c.info.fields), std::vector<uint8_t>(nb, Clip::Other));
    c.shift.assign(static_cast<size_t>(std::max(0, c.info.fields - 2)), std::vector<Shift>(nb));
    constexpr int kLines = kB / 2;
    const int rx = w >= 1280 ? 16 : 12, ry = 4;
    const int limit = static_cast<int>((1.0 + 1.5 * 1.128 * sigma) * 16 * kB * kLines);   // as in Scanner::judge

    std::map<int, Fields> cache;
    const auto fields = [&](int k) -> const Fields& {
        auto it = cache.find(k);
        if (it == cache.end()) it = cache.emplace(k, load_fields(*c.frames[static_cast<size_t>(k)], fmt, 0, false)).first;
        return it->second;
    };
    for (int i = 0; i < c.info.fields; ++i) {
        const int n = c.info.first_field + i, k = n / 2, par = (n + (bff ? 1 : 0)) & 1;
        cache.erase(cache.begin(), cache.lower_bound(k - 1));
        const Fields& prev = fields(k - 1);
        const Fields& cur = fields(k);
        const Fields& next = fields(k + 1);
        parallel_for(c.bh, [&](int by) {
            for (int bx = 0; bx < c.bw; ++bx) {
                const int x = bx * kB, y = by * kLines;
                int before = 0, after = 0, lo = INT16_MAX, hi = INT16_MIN;
                for (int j = 0; j < kLines; ++j) {
                    const int16_t* s = cur.row(par, y + j) + x;
                    before += sad_row(s, prev.row(par, y + j) + x, kB);
                    after  += sad_row(s, next.row(par, y + j) + x, kB);
                    for (int q = 0; q < kB; ++q) {
                        lo = std::min<int>(lo, s[q]);
                        hi = std::max<int>(hi, s[q]);
                    }
                }
                const size_t b = static_cast<size_t>(by) * static_cast<size_t>(c.bw) + static_cast<size_t>(bx);
                auto& kind = c.kind[static_cast<size_t>(i)][b];
                if (before + after == 0 && hi - lo <= 16) kind = Clip::Empty;   // letterbox: nothing to judge
                else if (std::max(before, after) > limit) kind = Clip::Moving;

                // The search is the slow part, and a quarter of the blocks is plenty
                if (i + 2 >= c.info.fields || ((bx + i) & 1) || ((by + i / 2) & 1) || kind == Clip::Empty) continue;
                Shift best;
                int best_cost = after;
                if (after > limit / 2) {
                    for (int dy = std::max(-ry, -y); dy <= std::min(ry, cur.h - kLines - y); ++dy) {
                        for (int dx = std::max(-rx, -x); dx <= std::min(rx, w - kB - x); ++dx) {
                            int cost = 40 * (std::abs(dx) + std::abs(dy));   // among equals, the shortest
                            for (int j = 0; j < kLines && cost < best_cost; ++j) {
                                cost += sad_row(cur.row(par, y + j) + x, next.row(par, y + dy + j) + x + dx, kB);
                            }
                            if (cost < best_cost) {
                                best_cost = cost;
                                best.dx = static_cast<int8_t>(dx);
                                best.dy = static_cast<int8_t>(dy);
                            }
                        }
                    }
                }
                best.good = best_cost <= limit;
                c.shift[static_cast<size_t>(i)][b] = best;
            }
        });
    }
}

// Noise level from blocks that are followed along their motion. The estimates of stage 1 compare the same place in
// neighbouring frames, so a picture that moves everywhere leaves them nothing but texture to read; and for the
// score an overestimate is as bad as a wrong field order. Blocks are followed over several frames because their
// shift is rarely a whole number of samples: over some distance it nearly is, and only the noise remains.
// The 20th percentile of pure noise is 0.90 sigma at one distance, and the lowest of several distances reads another
// tenth lower. That tenth is only corrected where the noise is so uniform that nothing but noise can be in it;
// elsewhere it makes up for the remains of texture.
constexpr double kBiasAligned = 0.90, kBiasLowest = 0.90, kPureNoise = 1.15;

struct AlignedNoise { double sigma = -1.0, corr_h = 0.0, corr_v = 0.0; };   // sigma < 0: nothing to measure on

AlignedNoise aligned_noise(const std::vector<Clip>& clips, const VideoFormat& fmt) {
    constexpr int kLines = kB / 2, kGaps = 8;
    const int w = fmt.width, rx = w >= 1280 ? 16 : 12, ry = 4;
    std::vector<double> levels;
    AlignedNoise out;
    struct Sums { double e = 0.0, p = 0.0; } along, across;   // energy and product of neighbours
    for (const Clip& c : clips) {
        const int gaps = std::min(kGaps, static_cast<int>(c.frames.size()) - 1);
        std::vector<Fields> f;
        for (int k = 0; k <= gaps; ++k) f.push_back(load_fields(*c.frames[static_cast<size_t>(k)], fmt, 0, false));
        int step = 1;
        while ((c.bw / step) * (c.bh / step) > 900) ++step;
        struct Track {
            double structure;
            std::array<double, kGaps> level;   // < 0: left the picture
            std::array<int, kGaps> dx, dy;
        };
        const int nx = c.bw / step, ny = c.bh / step;
        std::vector<Track> tracks(static_cast<size_t>(nx) * static_cast<size_t>(ny));
        parallel_for(ny, [&](int row) {
            for (int col = 0; col < nx; ++col) {
                Track& t = tracks[static_cast<size_t>(row) * static_cast<size_t>(nx) + static_cast<size_t>(col)];
                t.level.fill(-1.0);
                const int x = col * step * kB, y = row * step * kLines;
                int quad[4] = {0, 0, 0, 0};
                for (int j = 0; j < kLines; ++j) {
                    for (int q = 0; q < kB; ++q) quad[(j >= kLines / 2) * 2 + (q >= kB / 2)] += f[0].row(0, y + j)[x + q];
                }
                t.structure = *std::max_element(quad, quad + 4) - *std::min_element(quad, quad + 4);
                int dx = 0, dy = 0;
                for (int g = 1; g <= gaps; ++g) {
                    // The full range between neighbouring frames, from there on close to where the motion leads
                    const Fields& to = f[static_cast<size_t>(g)];
                    const int cx = g > 1 ? static_cast<int>(std::lround(dx * g / (g - 1.0))) : 0;
                    const int cy = g > 1 ? static_cast<int>(std::lround(dy * g / (g - 1.0))) : 0;
                    const int sx = g > 1 ? 2 : rx, sy = g > 1 ? 1 : ry;
                    int best = INT32_MAX;
                    for (int v = cy - sy; v <= cy + sy; ++v) {
                        for (int u = cx - sx; u <= cx + sx; ++u) {
                            if (x + u < 0 || x + u + kB > w || y + v < 0 || y + v + kLines > to.h) continue;
                            int cost = std::abs(u - cx) + std::abs(v - cy);
                            for (int j = 0; j < kLines && cost < best; ++j) {
                                cost += sad_row(f[0].row(0, y + j) + x, to.row(0, y + v + j) + x + u, kB);
                            }
                            if (cost < best) { best = cost; dx = u; dy = v; }
                        }
                    }
                    if (best == INT32_MAX) break;
                    double sum = 0.0;
                    int line[kLines][kB];
                    for (int j = 0; j < kLines; ++j) {
                        const int16_t* a = f[0].row(0, y + j) + x;
                        const int16_t* b = to.row(0, y + dy + j) + x + dx;
                        for (int q = 0; q < kB; ++q) line[j][q] = b[q] - a[q];
                    }
                    for (int j = 1; j + 1 < kLines; ++j) {
                        for (int q = 0; q < kB; ++q) {
                            const double v = line[j - 1][q] - 2 * line[j][q] + line[j + 1][q];
                            sum += v * v;
                        }
                    }
                    t.dx[static_cast<size_t>(g - 1)] = dx;
                    t.dy[static_cast<size_t>(g - 1)] = dy;
                    t.level[static_cast<size_t>(g - 1)] = std::sqrt(sum / ((kLines - 2) * kB) / 12.0) * kUnit;
                }
            }
        });
        std::vector<double> structure;
        for (const Track& t : tracks) structure.push_back(t.structure);
        const double smooth = percentile(structure, 0.4);
        double lowest = -1.0, limit = 0.0;
        int at = 0;
        for (int g = 0; g < gaps; ++g) {
            std::vector<double> v;
            size_t repeated = 0;
            for (const Track& t : tracks) {
                const double l = t.level[static_cast<size_t>(g)];
                if (t.structure > smooth || l < 0.0) continue;
                if (l == 0.0) ++repeated;   // clean, or repeated by the codec: noise that does not change
                else v.push_back(l);
            }
            if (repeated + v.size() < 48) continue;
            const double p20 = repeated > v.size() ? 0.0 : percentile(std::move(v), kP20);
            if (lowest < 0.0 || p20 < lowest) { lowest = limit = p20; at = g; }
        }
        if (lowest < 0.0) continue;
        levels.push_back(lowest / kBiasAligned);

        // Correlation between neighbours and between frame lines: both fields follow the same motion. Each is taken
        // after a second difference in the other direction, which removes what is left of the picture and does not
        // change the correlation of noise.
        const size_t gap = static_cast<size_t>(at);
        const Fields& to = f[gap + 1];
        for (int row = 0; row < ny; ++row) {
            for (int col = 0; col < nx; ++col) {
                const Track& t = tracks[static_cast<size_t>(row) * static_cast<size_t>(nx) + static_cast<size_t>(col)];
                if (t.structure > smooth || t.level[gap] <= 0.0 || t.level[gap] > 1.1 * limit) continue;
                const int x = col * step * kB, y = row * step * kLines;
                int d[kB][kB];
                for (int j = 0; j < kB; ++j) {
                    const int16_t* a = f[0].row(j & 1, y + j / 2) + x;
                    const int16_t* b = to.row(j & 1, y + t.dy[gap] + j / 2) + x + t.dx[gap];
                    for (int q = 0; q < kB; ++q) d[j][q] = b[q] - a[q];
                }
                for (int j = 2; j + 2 < kB; ++j) {      // within the field: lines 2 apart
                    const auto v = [&](int q) { return static_cast<double>(d[j - 2][q] - 2 * d[j][q] + d[j + 2][q]); };
                    for (int q = 0; q + 1 < kB; ++q) {
                        along.e += 0.5 * (v(q) * v(q) + v(q + 1) * v(q + 1));
                        along.p += v(q) * v(q + 1);
                    }
                }
                for (int q = 2; q + 2 < kB; ++q) {      // 2 samples apart as well, so that both filters are alike
                    const auto v = [&](int j) { return static_cast<double>(d[j][q - 2] - 2 * d[j][q] + d[j][q + 2]); };
                    for (int j = 0; j + 1 < kB; ++j) {
                        across.e += 0.5 * (v(j) * v(j) + v(j + 1) * v(j + 1));
                        across.p += v(j) * v(j + 1);
                    }
                }
            }
        }
    }
    if (!levels.empty()) out.sigma = median(levels);
    if (along.e > 0.0) out.corr_h = std::clamp(along.p / along.e, 0.0, 0.70);
    if (across.e > 0.0) out.corr_v = std::clamp(across.p / across.e, 0.0, 0.70);
    return out;
}

// The perturbation b p in 16-bit steps. One plane serves all frames, each at an offset of its own
class ProbeNoise {
public:
    static constexpr int kOffsets = 128;

    void make(int w, int h, double corr_h, double corr_v) {
        w_ = w + kOffsets;
        h_ = h + kOffsets;
        Random rnd(20260101);
        std::vector<float> a(static_cast<size_t>(w_) * static_cast<size_t>(h_));
        for (size_t i = 0; i < a.size();) {
            uint64_t bits = rnd.next();
            for (int k = 0; k < 64 && i < a.size(); ++k, bits >>= 1) a[i++] = bits & 1 ? 1.0f : -1.0f;
        }
        // [k 1 k] gives neighbours the correlation 2k / (1 + 2k^2)
        const auto weight = [](double r) { return r < 0.1 ? 0.0f : static_cast<float>((1 - std::sqrt(1 - 2 * r * r)) / (2 * r)); };
        const float kh = weight(corr_h), kv = weight(corr_v);
        const float gain = static_cast<float>(kProbeStep * kDeep / std::sqrt((1.0 + 2.0 * kh * kh) * (1.0 + 2.0 * kv * kv)));
        q_.resize(a.size());
        parallel_for(h_, [&](int y) {
            const auto line = [&](int k) { return a.data() + static_cast<size_t>((k + h_) % h_) * static_cast<size_t>(w_); };
            const float* up = line(y - 1);
            const float* at = line(y);
            const float* dn = line(y + 1);
            int16_t* d = q_.data() + static_cast<size_t>(y) * static_cast<size_t>(w_);
            const auto column = [&](int x) { return at[x] + kv * (up[x] + dn[x]); };
            for (int x = 0; x < w_; ++x) {
                const float v = column(x) + kh * (column(x ? x - 1 : w_ - 1) + column(x + 1 < w_ ? x + 1 : 0));
                d[x] = static_cast<int16_t>(std::lrint(v * gain));
            }
        });
        peak_ = 0;
        for (const int16_t v : q_) peak_ = std::max(peak_, std::abs(static_cast<int>(v)));
    }
    int peak() const { return peak_; }
    const int16_t* row(int frame, int y) const {
        const int ox = frame * 37 % kOffsets, oy = frame * 53 % kOffsets;
        return q_.data() + static_cast<size_t>(y + oy) * static_cast<size_t>(w_) + ox;
    }

private:
    int w_ = 0, h_ = 0, peak_ = 0;
    std::vector<int16_t> q_;
};

// ---- Scoring ----
struct Tile {
    int64_t fit = 0, fit_n = 0;     // squared difference to the source on the known lines
    int64_t div = 0, div_n = 0;     // response to the perturbation, and its energy
};

struct ClipSums {
    std::vector<Tile> tiles;
    double shimmer = 0.0, comb = 0.0, halo = 0.0;
};

// Luma of a 16-bit output frame
struct Luma {
    int w = 0;
    std::vector<int16_t> v;
    const int16_t* row(int y) const { return v.data() + static_cast<size_t>(y) * static_cast<size_t>(w); }

    void load(const PinnedHostFrame& f) {
        w = f.width[0];
        const int h = f.height[0];
        v.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
        parallel_for((h + 63) / 64, [&](int part) {
            for (int y = part * 64; y < std::min(h, part * 64 + 64); ++y) {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(f.ptr[0] + static_cast<ptrdiff_t>(y) * f.stride[0]);
                int16_t* d = v.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                for (int x = 0; x < w; ++x) d[x] = static_cast<int16_t>((s[x] + 2) >> 2);
            }
        });
    }
};

class TrialRunner {
public:
    // sigma: the measured noise level, also when the score takes the source for noise-free
    TrialRunner(const VideoFormat& fmt, FieldOrder order, double sigma, int device_id, const ProbeNoise* noise)
        : src_(fmt), fmt_(fmt), bff_(order == FieldOrder::BFF), sigma_(sigma), device_(device_id), noise_(noise),
          deep_(static_cast<float>(65535.0 / ((1 << fmt.bit_depth()) - 1))) {
        if (noise) {
            // Next to either end of the range noise and perturbation are cut off, so what comes through says nothing
            low_ = noise->peak() / 4 + 1;
            high_ = (65535 - noise->peak()) / 4;
        }
        // 16-bit input and output, so that no rounding hides the response to the perturbation
        fmt_.fmt = fmt.chroma_shift_y() ? PixelFormat::YUV420P16
                 : fmt.chroma_shift_x() ? PixelFormat::YUV422P16 : PixelFormat::YUV444P16;
        fmt_.order = order;
        staging_.alloc(fmt_);
    }

    std::vector<ClipSums> run(const QTGMCParams& params, const std::vector<const Clip*>& clips) {
        std::string warning;
        QtgmcPipeline pipe(fmt_, params, false, device_, [&](int level, const std::string& text) {
            if (level >= QtgmcPipeline::LOG_WARNING && warning.empty()) warning = text;
        });
        // Without memory for the NNEDI3 weights of MatchEdi2 the pipeline takes EDI: that is not the candidate
        QTGMCParams meant = params;
        meant.resolve();
        if (pipe.params().match_edi2 != meant.match_edi2 && !meant.match_edi2_nnedi3_fallback) {
            throw std::runtime_error(warning.substr(0, warning.find(": SourceMatch")));
        }
        std::vector<ClipSums> out;
        bool used = false;
        for (const Clip* c : clips) {
            if (pipe.history_fields() > c->info.first_field) {
                throw std::logic_error("the trial clip is shorter than the warm-up of the pipeline");
            }
            out.push_back(run_clip(pipe, *c, used));
        }
        return out;
    }

private:
    ClipSums run_clip(QtgmcPipeline& pipe, const Clip& c, bool& used) {
        ClipSums s;
        tw_ = std::max(1, (c.bw + kTile - 1) / kTile);
        th_ = std::max(1, (c.bh + kTile - 1) / kTile);
        s.tiles.assign(static_cast<size_t>(tw_) * static_cast<size_t>(th_), Tile{});
        rows_.assign(static_cast<size_t>(th_), RowSums{});
        scratch_.resize(static_cast<size_t>(th_) * static_cast<size_t>(fmt_.width) * kScratchRows);
        const bool probe = noise_ != nullptr;
        const int first = c.info.first_field;

        play(pipe, c, c.info.fields, false, used, [&](const PinnedHostFrame& f, int i) {
            Luma& o = ring_[static_cast<size_t>(i % 3)];
            o.load(f);
            score_field(c, i, o, s);
            if (i >= 2) shimmer(c, i - 2);
            if (probe && i < kProbeFields) {
                if (kept_.size() <= static_cast<size_t>(i)) kept_.resize(static_cast<size_t>(i) + 1);
                kept_[static_cast<size_t>(i)] = o;
            }
        });
        if (probe) {
            Luma& o = ring_[0];
            play(pipe, c, std::min(kProbeFields, c.info.fields), true, used, [&](const PinnedHostFrame& f, int i) {
                o.load(f);
                respond(c, i, first + i, o, s);
            });
        }
        RowSums t;
        for (const RowSums& r : rows_) {
            t.shimmer += r.shimmer; t.shimmer_n += r.shimmer_n;
            t.comb += r.comb;       t.comb_n += r.comb_n;
            t.halo += r.halo;       t.halo_n += r.halo_n;
        }
        s.shimmer = t.shimmer_n >= kMinSamples ? std::sqrt(t.shimmer / t.shimmer_n) / (8.0 * kQ) : 0.0;
        s.comb    = t.comb_n >= kMinSamples ? std::sqrt(t.comb / t.comb_n) / (16.0 * 4.0 * kQ) : 0.0;
        s.halo    = t.halo_n > 0.0 ? t.halo / t.halo_n / kQ : 0.0;
        return s;
    }

    // Pushes the clip until `count` scored fields have come out; what is still in the pipeline is dropped
    template <class F>
    void play(QtgmcPipeline& pipe, const Clip& c, int count, bool perturbed, bool& used, const F& scored) {
        if (used) pipe.reset();
        used = true;
        int done = 0;
        const QtgmcPipeline::OutputCallback on_output = [&](const PinnedHostFrame& f, int64_t field) {
            const int64_t i = field - c.info.first_field;
            if (i < 0 || i >= count) return;
            scored(f, static_cast<int>(i));
            ++done;
        };
        for (size_t k = 0; k < c.frames.size() && done < count; ++k) {
            fill(*c.frames[k], perturbed ? static_cast<int>(k) : -1);
            HostFrameView v;
            for (int p = 0; p < 3; ++p) {
                v.ptr[p] = staging_.span.ptr[p];
                v.stride[p] = staging_.span.stride[p];
                v.width[p] = staging_.span.width[p];
                v.height[p] = staging_.span.height[p];
            }
            pipe.push_interlaced_frame(v, on_output);
        }
        if (done < count) throw std::logic_error("a trial delivered fewer fields than expected");
    }

    // Source samples at 16 bits; frame >= 0: luma with the perturbation of that frame added
    void fill(const HostFrame& f, int frame) {
        for (int p = 0; p < 3; ++p) {
            const int w = f.span.width[p], h = f.span.height[p];
            parallel_for((h + 63) / 64, [&](int part) {
                for (int y = part * 64; y < std::min(h, part * 64 + 64); ++y) {
                    const uint8_t* s = f.span.ptr[p] + y * f.span.stride[p];
                    uint16_t* d = reinterpret_cast<uint16_t*>(staging_.span.ptr[p] + y * staging_.span.stride[p]);
                    if (src_.bit_depth() == 8) {
                        for (int x = 0; x < w; ++x) d[x] = static_cast<uint16_t>(s[x] * 257);
                    } else {
                        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
                        for (int x = 0; x < w; ++x) d[x] = deepen(s16[x]);
                    }
                    if (p == 0 && frame >= 0) {
                        const int16_t* q = noise_->row(frame, y);
                        for (int x = 0; x < w; ++x) d[x] = static_cast<uint16_t>(std::clamp(d[x] + q[x], 0, 65535));
                    }
                }
            });
        }
    }

    uint16_t deepen(uint16_t v) const { return static_cast<uint16_t>(static_cast<float>(v) * deep_ + 0.5f); }

    // Luma samples of one source line in the units of Luma
    void source_row(const HostFrame& f, int y, int16_t* d) const {
        const uint8_t* s = f.span.ptr[0] + y * f.span.stride[0];
        const int w = src_.width;
        if (src_.bit_depth() == 8) {
            for (int x = 0; x < w; ++x) d[x] = static_cast<int16_t>((s[x] * 257 + 2) >> 2);
        } else {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
            for (int x = 0; x < w; ++x) d[x] = static_cast<int16_t>((deepen(s16[x]) + 2) >> 2);
        }
    }

    size_t tile_of(const Clip&, int by, int bx) const {
        return static_cast<size_t>(by / kTile) * static_cast<size_t>(tw_) + static_cast<size_t>(bx / kTile);
    }
    // The outermost blocks are left out: the picture border behaves differently, and is rarely looked at
    template <class F>
    void each_block(const Clip& c, int part, const F& fn) const {
        for (int by = std::max(1, part * kTile); by < std::min(c.bh - 1, (part + 1) * kTile); ++by) {
            for (int bx = 1; bx + 1 < c.bw; ++bx) fn(by, bx);
        }
    }

    // Fit, combing and halos of scored field i
    void score_field(const Clip& c, int i, const Luma& o, ClipSums& s) {
        const int n = c.info.first_field + i, par = (n + (bff_ ? 1 : 0)) & 1;
        const HostFrame& src = *c.frames[static_cast<size_t>(n / 2)];
        const std::vector<uint8_t>& kinds = c.kind[static_cast<size_t>(i)];
        const int tol = static_cast<int>((2.0 + 2.0 * sigma_) * kQ);
        const int w = fmt_.width;
        parallel_for(th_, [&](int part) {
            RowSums& r = rows_[static_cast<size_t>(part)];
            int16_t* buf = scratch_.data() + static_cast<size_t>(part) * static_cast<size_t>(w) * kScratchRows;
            int loaded = -1;
            each_block(c, part, [&](int by, int bx) {
                if (by != loaded) {
                    // The 8 lines of the field in this block row, with one more above and below
                    for (int j = -1; j <= kB / 2; ++j) source_row(src, by * kB + 2 * j + par, buf + (j + 1) * w);
                    loaded = by;
                }
                const uint8_t kind = kinds[static_cast<size_t>(by) * static_cast<size_t>(c.bw) + static_cast<size_t>(bx)];
                if (kind == Clip::Empty) return;
                const int x0 = bx * kB, y0 = by * kB;
                // Fit: differences beyond 127 code values count as 127
                int64_t fit = 0, fit_n = 0;
                for (int j = 0; j < kB / 2; ++j) {
                    const int16_t* a = o.row(y0 + 2 * j + par) + x0;
                    const int16_t* b = buf + (j + 1) * w + x0;
                    int line = 0, n = 0;
                    for (int x = 0; x < kB; ++x) {
                        const int in = (b[x] >= low_) & (b[x] <= high_);
                        const int d = std::clamp(a[x] - b[x], -8191, 8191) * in;
                        line += d * d;
                        n += in;
                    }
                    fit += line;
                    fit_n += n;
                }
                Tile& t = s.tiles[tile_of(c, by, bx)];
                t.fit += fit;
                t.fit_n += fit_n;

                // Halos: beyond everything the field shows within one sample and one of its lines
                int16_t lo[kB / 2 + 2][kB], hi[kB / 2 + 2][kB];
                for (int j = 0; j < kB / 2 + 2; ++j) {
                    const int16_t* b = buf + j * w + x0;
                    for (int x = 0; x < kB; ++x) {
                        lo[j][x] = std::min({b[x - 1], b[x], b[x + 1]});
                        hi[j][x] = std::max({b[x - 1], b[x], b[x + 1]});
                    }
                }
                int64_t over = 0;
                for (int y = 0; y < kB; ++y) {
                    const bool known = (y & 1) == par;
                    const int from = known ? y / 2 : (y - par + 1) / 2;     // first line of the envelope
                    const int count = known ? 3 : 2;
                    const int16_t* a = o.row(y0 + y) + x0;
                    int line = 0;
                    for (int x = 0; x < kB; ++x) {
                        int l = std::min(lo[from][x], lo[from + 1][x]), u = std::max(hi[from][x], hi[from + 1][x]);
                        if (count == 3) { l = std::min<int>(l, lo[from + 2][x]); u = std::max<int>(u, hi[from + 2][x]); }
                        line += std::max({0, a[x] - u - tol, l - tol - a[x]});
                    }
                    over += line;
                }
                r.halo += static_cast<double>(over);
                r.halo_n += kB * kB;

                if (kind != Clip::Moving) return;
                double comb = 0.0;
                for (int y = y0; y < y0 + kB; ++y) {
                    const int16_t* m2 = o.row(y - 2) + x0;
                    const int16_t* m1 = o.row(y - 1) + x0;
                    const int16_t* z  = o.row(y) + x0;
                    const int16_t* p1 = o.row(y + 1) + x0;
                    const int16_t* p2 = o.row(y + 2) + x0;
                    for (int x = 0; x < kB; x += 4) {
                        int v = 0;
                        for (int q = x; q < x + 4; ++q) v += m2[q] + p2[q] - 4 * (m1[q] + p1[q]) + 6 * z[q];
                        comb += static_cast<double>(v) * v;
                    }
                }
                r.comb += comb;
                r.comb_n += kB * kB / 4;
            });
        });
    }

    // O(n) - 2 O(n+1) + O(n+2) along the motion, averaged over 8 samples: what alternates from field to field
    void shimmer(const Clip& c, int i) {
        const std::vector<Shift>& shifts = c.shift[static_cast<size_t>(i)];
        const Luma& a = ring_[static_cast<size_t>(i % 3)];
        const Luma& b = ring_[static_cast<size_t>((i + 1) % 3)];
        const Luma& d = ring_[static_cast<size_t>((i + 2) % 3)];
        parallel_for(th_, [&](int part) {
            RowSums& r = rows_[static_cast<size_t>(part)];
            each_block(c, part, [&](int by, int bx) {
                const Shift m = shifts[static_cast<size_t>(by) * static_cast<size_t>(c.bw) + static_cast<size_t>(bx)];
                if (!m.good) return;
                const int x0 = bx * kB, half = (m.dx + 64) / 2 - 32, rest = m.dx - half;
                double sum = 0.0;
                for (int y = by * kB; y < by * kB + kB; ++y) {
                    const int16_t* p = a.row(y) + x0;
                    const int16_t* q0 = b.row(y + m.dy) + x0 + half;
                    const int16_t* q1 = b.row(y + m.dy) + x0 + rest;
                    const int16_t* s = d.row(y + 2 * m.dy) + x0 + m.dx;
                    for (int x = 0; x < kB; x += 8) {
                        int v = 0;
                        for (int k = x; k < x + 8; ++k) v += p[k] - q0[k] - q1[k] + s[k];
                        sum += static_cast<double>(v) * v;
                    }
                }
                r.shimmer += sum;
                r.shimmer_n += kB * kB / 8;
            });
        });
    }

    // Response of scored field i to the perturbation of its own lines
    void respond(const Clip& c, int i, int n, const Luma& o, ClipSums& s) {
        const int par = (n + (bff_ ? 1 : 0)) & 1;
        const std::vector<uint8_t>& kinds = c.kind[static_cast<size_t>(i)];
        const Luma& ref = kept_[static_cast<size_t>(i)];
        const HostFrame& src = *c.frames[static_cast<size_t>(n / 2)];
        const int w = fmt_.width;
        parallel_for(th_, [&](int part) {
            int16_t* buf = scratch_.data() + static_cast<size_t>(part) * static_cast<size_t>(w) * kScratchRows;
            int loaded = -1;
            each_block(c, part, [&](int by, int bx) {
                if (by != loaded) {
                    for (int j = 0; j < kB / 2; ++j) source_row(src, by * kB + 2 * j + par, buf + j * w);
                    loaded = by;
                }
                if (kinds[static_cast<size_t>(by) * static_cast<size_t>(c.bw) + static_cast<size_t>(bx)] == Clip::Empty) return;
                int64_t div = 0, energy = 0;
                for (int y = by * kB + par; y < by * kB + kB; y += 2) {
                    const int16_t* a = o.row(y) + bx * kB;
                    const int16_t* b = ref.row(y) + bx * kB;
                    const int16_t* q = noise_->row(n / 2, y) + bx * kB;
                    const int16_t* v = buf + (y - by * kB) / 2 * w + bx * kB;
                    for (int x = 0; x < kB; ++x) {
                        const int64_t p = v[x] >= low_ && v[x] <= high_ ? q[x] : 0;
                        div += p * (a[x] - b[x]);
                        energy += p * p;
                    }
                }
                Tile& t = s.tiles[tile_of(c, by, bx)];
                t.div += div;
                t.div_n += energy;
            });
        });
    }

    struct RowSums {
        double shimmer = 0.0, shimmer_n = 0.0, comb = 0.0, comb_n = 0.0, halo = 0.0, halo_n = 0.0;
    };
    static constexpr int kScratchRows = kB / 2 + 2;
    static constexpr double kMinSamples = 1024.0;   // fewer say nothing: 0 = not measured

    VideoFormat src_, fmt_;
    bool bff_;
    double sigma_;
    int device_;
    const ProbeNoise* noise_;      // null: noise-free, no second run
    float deep_;                   // 16-bit steps per step of the source
    int low_ = 0, high_ = INT16_MAX;   // source samples that count for the error, in the units of Luma
    HostFrame staging_;
    int tw_ = 0, th_ = 0;
    std::vector<RowSums> rows_;
    std::vector<int16_t> scratch_;
    std::array<Luma, 3> ring_;
    std::vector<Luma> kept_;
};

struct NoiseLevels { double low = 0.0, high = 0.0; };   // what the score assumes: equal unless the reading is doubtful

double risk(int64_t fit, int64_t fit_n, int64_t div, int64_t div_n, double s) {
    if (fit_n == 0) return kJFloor;
    double j = static_cast<double>(fit) / static_cast<double>(fit_n) / (kQ * kQ);
    if (s > 0.0 && div_n > 0) {
        // q (O' - O) / q^2, with q and the outputs in code values
        j += s * s * (2.0 * kDeep / kQ * static_cast<double>(div) / static_cast<double>(div_n) - 1.0);
    }
    return std::max(0.0, j) + kJFloor;
}

double risk(const std::vector<Tile>& tiles, NoiseLevels s, const std::vector<uint32_t>* pick = nullptr) {
    Tile t;
    const size_t n = pick ? pick->size() : tiles.size();
    for (size_t i = 0; i < n; ++i) {
        const Tile& x = tiles[pick ? (*pick)[i] : i];
        t.fit += x.fit; t.fit_n += x.fit_n;
        t.div += x.div; t.div_n += x.div_n;
    }
    const double low = risk(t.fit, t.fit_n, t.div, t.div_n, s.low);
    return s.high > s.low ? std::sqrt(low * risk(t.fit, t.fit_n, t.div, t.div_n, s.high)) : low;
}

// Share of resampled pictures (tiles drawn with replacement, the same ones for both) in which c beats the anchor
double bootstrap_support(const std::vector<const ClipSums*>& c, const std::vector<const ClipSums*>& anchor, NoiseLevels s) {
    Random rnd(4711);
    int wins = 0;
    std::vector<uint32_t> pick;
    for (int round = 0; round < kBootstrap; ++round) {
        double l = 0.0;
        for (size_t k = 0; k < c.size(); ++k) {
            const uint32_t n = static_cast<uint32_t>(c[k]->tiles.size());
            pick.resize(n);
            for (uint32_t& p : pick) p = rnd.below(n);
            l += std::log(risk(c[k]->tiles, s, &pick) / risk(anchor[k]->tiles, s, &pick));
        }
        wins += l < 0.0;
    }
    return static_cast<double>(wins) / kBootstrap;
}

// What a candidate may add to the artifacts of the anchor. Noise that is kept, or kept sharper, also alternates
// from line to line and from field to field, so the limits rise with the noise level.
void check_vetoes(TrialCandidate& c, const TrialScore& x, const TrialScore& anchor, double sigma, bool keep_grain) {
    const auto veto = [&](const char* name) {
        if (std::find(c.vetoes.begin(), c.vetoes.end(), name) == c.vetoes.end()) c.vetoes.push_back(name);
    };
    // Uncorrelated alternations add up as squares: a ratio would allow any amount of new ones on top of old ones
    const double added = std::sqrt(std::max(0.0, x.shimmer * x.shimmer - anchor.shimmer * anchor.shimmer));
    // ... and next to a large old one, which is motion that the blocks do not follow, a tiny increase is no artifact
    if (added > kShimmerBase + (keep_grain ? kShimmerKeep : kShimmerNoise) * sigma
        && x.shimmer > kShimmerRatio * anchor.shimmer) veto("shimmer");
    if (x.comb > kCombRatio * anchor.comb + kCombBase + kCombNoise * sigma) veto("comb");
    if (x.halo > kHaloRatio * anchor.halo + kHaloBase) veto("halo");
    // Whoever returns the known lines as they are has no error on them, and the score says nothing about the rest
    if (x.fit < kCopyRatio * anchor.fit) veto("copy");
}

double gain_db(double l) { return -10.0 / std::log(10.0) * l; }

// The clips of the trials: the busiest detailed one first, then the other representative windows
std::vector<Clip> trial_clips(std::vector<Window>& windows, FrameProvider& src, int count, int lookahead) {
    std::vector<Window*> pool;
    for (Window& w : windows) {
        if (w.report.selected && w.report.status == WindowStatus::Active && w.report.moving_pairs >= 2) pool.push_back(&w);
    }
    std::stable_sort(pool.begin(), pool.end(), [](const Window* a, const Window* b) {
        const auto signal = [](const WindowReport& r) { return std::sqrt(r.activity) * r.detail; };
        return signal(a->report) > signal(b->report);
    });
    // The first scored field has the whole pipeline depth behind it, the last one ahead of it, and an output is
    // only delivered with the next one
    const int history = lookahead + 1;
    const int need = (history + kTrialFields + lookahead + 2) / 2;

    // Frames of stage 1 are used again, but all that is held stays within kAutoTuneMaxBytes: the windows that no clip
    // comes from go at once, the last ones in line when a clip needs the room
    for (Window& w : windows) if (std::find(pool.begin(), pool.end(), &w) == pool.end()) w.frames.clear();
    const size_t room = kAutoTuneMaxBytes / std::max<size_t>(1, HostFrame::bytes(src.format()));
    std::vector<Clip> out;
    const auto make_room = [&](const Clip& current) {
        while (true) {
            size_t held = 1 + static_cast<size_t>(std::count_if(current.frames.begin(), current.frames.end(),
                                                                [](const auto& f) { return f != nullptr; }));
            Window* last = nullptr;
            for (const Clip& c : out) held += c.frames.size();
            for (Window* w : pool) if (!w->frames.empty()) { held += w->frames.size(); last = w; }
            if (!last || held <= room) return;
            last->frames.clear();
        }
    };
    for (Window* w : pool) {
        if (static_cast<int>(out.size()) == count) break;
        auto seen = std::exchange(w->frames, {});
        const int64_t start = std::clamp<int64_t>(src.frame_count() - need, 0, w->report.start);
        if (std::any_of(out.begin(), out.end(), [&](const Clip& c) { return std::abs(c.info.start - start) < need / 2; })) continue;
        Clip c;
        c.frames.resize(static_cast<size_t>(need));
        for (size_t i = 0; i < seen.size(); ++i) {
            const int64_t k = w->report.start + static_cast<int64_t>(i) - start;
            if (k >= 0 && k < need) c.frames[static_cast<size_t>(k)] = std::move(seen[i]);
        }
        seen.clear();
        for (size_t k = 0; k < c.frames.size(); ++k) {
            if (c.frames[k]) continue;
            make_room(c);
            FieldTag tag = FieldTag::Unknown;
            c.frames[k] = src.read(start + static_cast<int64_t>(k), tag);
            if (!c.frames[k]) { c.frames.resize(k); break; }   // the source ends early
        }
        c.info.start = start;
        c.info.frames = static_cast<int>(c.frames.size());
        c.info.first_field = history;
        c.info.fields = std::min(kTrialFields, 2 * c.info.frames - lookahead - 1 - history);
        if (c.info.fields >= kMinTrialFields) out.push_back(std::move(c));
    }
    for (Window& w : windows) w.frames.clear();
    return out;
}

class Trials {
public:
    Trials(AutoTuneResult& r, const AutoTuneOptions& opt) : r_(r), t_(r.trials), opt_(opt) {
        keep_grain_ = opt.noise_pinned ? opt.params.ez_keep_grain > 0.0f || opt.params.noise_process == 2
                                       : opt.grain == GrainPolicy::Keep;
    }

    void run(std::vector<Window>& windows, FrameProvider& src) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string why = unsuitable();
        try {
            if (why.empty()) why = prepare(windows, src);
            if (why.empty()) {
                score();
                choose();
            }
        } catch (const std::exception& e) {
            // Every pipeline is gone by now. A result from half of the trials would depend on where they failed
            t_.status = TrialReport::Status::Failed;
            t_.no_gpu = dynamic_cast<const std::bad_alloc*>(&e) || std::string_view(e.what()).find("HIP error") != std::string_view::npos;
            why = std::string("a trial run failed: ") + e.what();
        }
        for (Window& w : windows) w.frames.clear();   // also when it did not get as far as the clips
        if (t_.status != TrialReport::Status::Scored) {
            t_.reason = std::move(why);
            t_.winner.clear();
            t_.candidates.clear();
            t_.clips.clear();
            const bool failed = t_.status == TrialReport::Status::Failed;
            if (failed || t_.no_gpu) {
                r_.warnings.push_back(std::string(failed ? "the trial runs were given up" : "no trial runs") +
                                      ", the settings follow from the source analysis alone: " + t_.reason);
            }
        }
        t_.ms = since(t0);
    }

private:
    static double since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string unsuitable() const {
        if (r_.content == ContentType::Progressive || r_.content == ContentType::PhaseShifted ||
            r_.content == ContentType::Telecine32) {
            return "the source does not look interlaced";
        }
        if (r_.format.width / kB < 6 || r_.format.height / kB < 6) return "the picture is too small";
        if (r_.frame_count < kShortClip || r_.frames_read < kShortClip) return "the clip is too short";
        if (opt_.params.show_noise > 0.0f) return "ShowNoise replaces the picture";
        if (std::none_of(r_.windows.begin(), r_.windows.end(), [](const WindowReport& w) {
                return w.selected && w.status == WindowStatus::Active && w.moving_pairs >= 2;
            })) {
            return "too little moves in this clip";
        }
        if (r_.order_confidence == Confidence::Low) return "the field order is not certain";
        return "";
    }

    std::string prepare(std::vector<Window>& windows, FrameProvider& src) {
        t_.candidates = candidate_grid(r_, opt_, r_.noise.sigma);
        if (t_.candidates.size() < 2) return "the given options leave nothing to choose";
        std::string gpu;
        const int devices = gpu_device_count(&gpu);
        if (devices <= 0 || opt_.device_id < 0 || opt_.device_id >= devices) {
            t_.no_gpu = true;
            return devices <= 0 ? "no usable GPU (" + gpu + ")" : "there is no GPU " + std::to_string(opt_.device_id);
        }
        int lookahead = 0;
        for (const TrialCandidate& c : t_.candidates) {
            QTGMCParams p = trial_params(c, opt_);
            p.resolve();
            lookahead = std::max(lookahead, lookahead_of(p));
        }
        const TrialPlan plan = trial_plan(opt_.budget);
        const size_t clip_bytes = HostFrame::bytes(r_.format) * static_cast<size_t>(lookahead + kTrialFields / 2 + 2);
        const int fit = static_cast<int>(std::min<size_t>(kAutoTuneMaxBytes / clip_bytes, 16));
        clips_ = trial_clips(windows, src, std::min(plan.clips, fit), lookahead);
        if (clips_.empty()) return fit == 0 ? "the frames are too large" : "the clip is too short for the warm-up of the filters";
        screen_ = std::min(static_cast<int>(clips_.size()), plan.screen);
        for (Clip& c : clips_) {
            c.bw = r_.format.width / kB;
            c.bh = r_.format.height / kB;
            t_.clips.push_back(c.info);
        }
        noise_ = r_.noise.measured ? r_.noise.sigma : 0.0;
        aligned_ = aligned_noise(clips_, r_.format);
        // A reading of high confidence comes from places without texture, and is the more exact one
        if (aligned_.sigma >= 0.0 && r_.noise.confidence != Confidence::High) {
            noise_ = std::min(noise_, aligned_.sigma / (r_.noise.spread <= kPureNoise ? kBiasLowest : 1.0));
        }
        t_.noise = noise_;
        t_.candidates = candidate_grid(r_, opt_, noise_);   // with the better figure
        if (t_.candidates.size() < 2) return "the given options leave nothing to choose";
        return "";
    }

    void score() {
        // Grain that is to be kept is no error: every deviation from the source counts
        if (!keep_grain_) {
            levels_.low = noise_ >= kQuietSigma ? noise_ : 0.0;
            levels_.high = noise_ >= kQuietSigma && r_.noise.spread > kUniform ? std::hypot(noise_, kCodecSigma) : levels_.low;
        }
        t_.sigma = levels_.low;
        t_.sigma_max = levels_.high;
        for (Clip& c : clips_) analyse_clip(c, r_.format, r_.order == FieldOrder::BFF, noise_);
        ProbeNoise noise;
        if (levels_.high > 0.0) {
            t_.corr_h = aligned_.corr_h;
            t_.corr_v = aligned_.corr_v;
            noise.make(r_.format.width, r_.format.height, t_.corr_h, t_.corr_v);
        }
        // The runtime keeps a failed call as the last error of this thread, where the next kernel launch would find it:
        // that of the encode after --auto, or of QTGMC() in the same script
        struct ClearGpuError { ~ClearGpuError() { (void)hipGetLastError(); } } clear;
        DeviceGuard device(opt_.device_id);
        TrialRunner runner(r_.format, r_.order, noise_, opt_.device_id, levels_.high > 0.0 ? &noise : nullptr);
        sums_.resize(t_.candidates.size());
        for (size_t i = 0; i < t_.candidates.size(); ++i) run_candidate(runner, i, 0, screen_);
        const int all = static_cast<int>(clips_.size());
        if (screen_ == all) return;

        std::vector<size_t> best;
        for (size_t i = 1; i < t_.candidates.size(); ++i) {
            const TrialCandidate& c = t_.candidates[i];
            if (c.vetoes.empty() && c.l < 0.0) best.push_back(i);
        }
        std::stable_sort(best.begin(), best.end(), [&](size_t a, size_t b) { return t_.candidates[a].l < t_.candidates[b].l; });
        if (best.size() > 2) best.resize(2);
        if (best.empty()) return;
        run_candidate(runner, 0, screen_, all);
        for (const size_t i : best) run_candidate(runner, i, screen_, all);
    }

    void run_candidate(TrialRunner& runner, size_t i, int from, int to) {
        TrialCandidate& c = t_.candidates[i];
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<const Clip*> clips;
        for (int k = from; k < to; ++k) clips.push_back(&clips_[static_cast<size_t>(k)]);
        for (ClipSums& s : runner.run(trial_params(c, opt_), clips)) sums_[i].push_back(std::move(s));
        c.ms += since(t0);

        c.scores.clear();
        c.vetoes.clear();
        double lj = 0.0, l = 0.0;
        std::vector<const ClipSums*> mine, anchor;
        for (size_t k = 0; k < sums_[i].size(); ++k) {
            const ClipSums& s = sums_[i][k];
            TrialScore x;
            x.clip = static_cast<int>(k);
            x.j = risk(s.tiles, levels_);
            x.l = std::log(x.j / risk(sums_[0][k].tiles, levels_));
            Tile sum;
            for (const Tile& t : s.tiles) { sum.fit += t.fit; sum.fit_n += t.fit_n; sum.div += t.div; sum.div_n += t.div_n; }
            x.fit = sum.fit_n ? static_cast<double>(sum.fit) / static_cast<double>(sum.fit_n) / (kQ * kQ) : 0.0;
            x.response = sum.div_n ? kDeep / kQ * static_cast<double>(sum.div) / static_cast<double>(sum.div_n) : 0.0;
            x.shimmer = s.shimmer;
            x.comb = s.comb;
            x.halo = s.halo;
            lj += std::log(x.j);
            l += x.l;
            c.scores.push_back(x);
            if (i > 0) check_vetoes(c, x, t_.candidates[0].scores[k], noise_, keep_grain_);
            mine.push_back(&s);
            anchor.push_back(&sums_[0][k]);
        }
        const double n = static_cast<double>(c.scores.size());
        c.j = std::exp(lj / n);
        c.l = l / n;
        if (i > 0) c.support = bootstrap_support(mine, anchor, levels_);
    }

    void choose() {
        std::vector<TrialCandidate>& cs = t_.candidates;
        const size_t clips = cs[0].scores.size();
        std::vector<size_t> good;
        for (size_t i = 1; i < cs.size(); ++i) {
            TrialCandidate& c = cs[i];
            const bool regress = std::any_of(c.scores.begin(), c.scores.end(), [](const TrialScore& x) { return x.l > kMinGain; });
            if (!c.vetoes.empty()) {
                c.verdict = "vetoed";
            } else if (c.l >= -kMinGain) {
                c.verdict = c.l > kMinGain ? "worse" : "no clear gain";
            } else if (regress) {
                c.verdict = "worse on one clip";
            } else if (c.support < kMinSupport) {
                c.verdict = "gain not certain";
            } else if (c.scores.size() < clips) {
                c.verdict = "not a finalist";
            } else {
                good.push_back(i);
            }
        }
        size_t win = 0;
        if (!good.empty()) {
            const size_t best = *std::min_element(good.begin(), good.end(), [&](size_t a, size_t b) { return cs[a].l < cs[b].l; });
            win = best;
            for (const size_t i : good) {
                if (cs[i].l <= cs[best].l + kTie && cs[i].cost < cs[win].cost) win = i;
            }
            for (const size_t i : good) cs[i].verdict = i == win ? "selected" : i == best ? "as good, but slower" : "good, but not the best";
        }
        cs[0].verdict = win == 0 ? "kept" : "anchor";
        t_.status = TrialReport::Status::Scored;
        t_.winner = cs[win].id;
        const std::string where = std::to_string(clips) + (clips == 1 ? " clip" : " clips");
        t_.reason = win ? cs[win].label + " lowers the estimated error by " + num(gain_db(cs[win].l), 1) + " dB in trial runs on " + where
                        : "no candidate was clearly better than the given settings in trial runs on " + where;
        r_.params = cs[win].params;
    }

    AutoTuneResult& r_;
    TrialReport& t_;
    const AutoTuneOptions& opt_;
    bool keep_grain_ = false;
    double noise_ = 0.0;       // noise level in the clips
    AlignedNoise aligned_;
    NoiseLevels levels_;
    std::vector<Clip> clips_;
    int screen_ = 0;
    std::vector<std::vector<ClipSums>> sums_;   // [candidate][clip]
};

} // namespace

// ============================================================================
// Public API
// ============================================================================
AutoBudget parse_auto_budget(const std::string& name) {
    const std::string k = lower_text(name);
    if (k == "fast")     return AutoBudget::Fast;
    if (k == "balanced") return AutoBudget::Balanced;
    if (k == "thorough") return AutoBudget::Thorough;
    throw std::invalid_argument("unknown Auto-Tune budget '" + name + "' (use fast, balanced or thorough)");
}

GrainPolicy parse_grain_policy(const std::string& name) {
    const std::string k = lower_text(name);
    if (k == "auto")    return GrainPolicy::Auto;
    if (k == "keep")    return GrainPolicy::Keep;
    if (k == "denoise") return GrainPolicy::Denoise;
    throw std::invalid_argument("unknown Auto-Tune grain policy '" + name + "' (use auto, keep or denoise)");
}

int auto_prefix_frames(AutoBudget budget, const VideoFormat& fmt) {
    return std::min(plan_for(budget).prefix, frames_in_budget(fmt));
}

const char* confidence_name(Confidence c) {
    switch (c) {
        case Confidence::Low:    return "low";
        case Confidence::Medium: return "medium";
        case Confidence::High:   return "high";
    }
    return "low";
}

const char* content_name(ContentType t) {
    switch (t) {
        case ContentType::Unknown:      return "unknown";
        case ContentType::Interlaced:   return "interlaced";
        case ContentType::Progressive:  return "progressive";
        case ContentType::PhaseShifted: return "phase-shifted";
        case ContentType::Telecine32:   return "telecine-3:2";
        case ContentType::Hybrid:       return "hybrid";
    }
    return "unknown";
}

// After the trial runs: the line about noise, "" if there is nothing to say. Sets the noise settings if no trial could
static std::string noise_result(AutoTuneResult& r, const AutoTuneOptions& opt) {
    const TrialReport& t = r.trials;
    const TrialCandidate* tried = nullptr;      // the best one that is not vetoed, else any
    const TrialCandidate* winner = nullptr;
    for (const TrialCandidate& c : t.candidates) {
        if (c.id == t.winner) winner = &c;
        if (!processes_noise(c)) continue;
        if (!tried || (c.vetoes.empty() ? !tried->vetoes.empty() || c.l < tried->l : false)) tried = &c;
    }
    // Not tried: not wanted, nothing to remove, or no such candidate was possible - then the rules of stage 1 stand
    if (!tried || !winner) return noise_advice(r, opt, t.noise);
    if (processes_noise(*winner)) return "";    // the line about the trial runs says it all
    std::string why;
    if (!tried->vetoes.empty()) {
        for (const std::string& v : tried->vetoes) why += (why.empty() ? "" : ", ") + v;
        why = "vetoed in the trial runs, it adds artifacts (" + why + ")";
    } else if (tried->l >= -kMinGain) {
        why = "it did not lower the estimated error";
    } else if (winner->id != "C0") {
        why = "other settings did at least as well in the trial runs";
    } else {
        why = "it was not a clear gain in the trial runs (" + tried->verdict + ")";
    }
    return std::string(opt.grain == GrainPolicy::Denoise ? "No denoising" : "No grain processing") +
           " although it was requested: " + why + "; noise sigma " + num(t.noise, 1) + ".";
}

AutoTuneResult auto_tune(FrameProvider& src, const AutoTuneOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    AutoTuneResult r;
    r.format = src.format();
    r.frame_count = src.frame_count();
    r.prefix_only = !src.seekable();

    Sampler sampler(src, opt.budget);
    sampler.run();
    r.frames_read = sampler.frames_read();
    if (r.frames_read == 0) throw std::runtime_error("Auto-Tune: no frame could be read from the source");

    Verdict v{r, sampler.windows(), sampler.whole()};
    v.content();
    v.order(sampler.tags(), src.stream_tag(), opt.params.field_order);
    v.texture();
    for (const Window& w : sampler.windows()) r.windows.push_back(w.report);

    if (r.prefix_only) r.warnings.push_back("prefix only: the input cannot seek, so only its first " +
                                            std::to_string(r.frames_read) + " frames were analysed");
    const size_t noise_lines = recommend(r, opt);
    QTGMCParams check = r.params;   // reject impossible combinations here; r.params must stay raw
    check.resolve();
    r.analysis_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    Trials(r, opt).run(sampler.windows(), src);
    if (r.trials.status == TrialReport::Status::Scored) {
        // The trials have a better reading of the noise, and they have decided about the settings for it
        r.rationale.resize(noise_lines);
        std::string line = noise_result(r, opt);
        if (!line.empty()) r.rationale.push_back(std::move(line));
        r.rationale.push_back("Trial runs: " + r.trials.reason + ".");
    }
    return r;
}

std::vector<ExportedParam> export_params(const QTGMCParams& raw) {
    using Type = ExportedParam::Type;
    const QTGMCParams def;
    std::vector<ExportedParam> out;
    const auto text = [&](const char* cli, const char* vs, std::string value) {
        out.push_back({cli, vs, Type::Text, 0, 0.0, std::move(value)});
    };
    const auto flag = [&](const char* cli, const char* vs, bool value) {
        out.push_back({cli, vs, Type::Flag, value ? 1 : 0, 0.0, ""});
    };
    const auto integer = [&](const char* cli, const char* vs, int value, int dflt) {
        if (value != dflt) out.push_back({cli, vs, Type::Int, value, 0.0, ""});
    };
    const auto real = [&](const char* cli, const char* vs, float value, float dflt) {
        if (value != dflt) out.push_back({cli, vs, Type::Float, 0, static_cast<double>(value), ""});
    };
    const auto preset = [](int p) { return compact(preset_name(static_cast<Preset>(p))); };

    text("--preset", "Preset", preset(static_cast<int>(raw.preset)));
    if (raw.field_order != FieldOrder::Auto) {
        const bool tff = raw.field_order == FieldOrder::TFF;
        out.push_back({"--order", "TFF", Type::Flag, tff ? 1 : 0, 0.0, tff ? "tff" : "bff"});
    }
    integer("--fps-divisor", "FPSDivisor", raw.fps_divisor, def.fps_divisor);
    if (raw.edi_mode_override) text("--edi", "EdiMode", edi_mode_name(raw.edi_mode));
    integer("--nsize", "NNSize", raw.nn_size, def.nn_size);
    integer("--nns", "NNeurons", raw.n_neurons, def.n_neurons);
    integer("--qual", "EdiQual", raw.edi_qual, def.edi_qual);
    integer("--pscrn", "NNPscrn", raw.nn_pscrn, def.nn_pscrn);
    integer("--etype", "NNEtype", raw.nn_etype, def.nn_etype);
    integer("--tr0", "TR0", raw.tr0, def.tr0);
    integer("--tr1", "TR1", raw.tr1, def.tr1);
    integer("--tr2", "TR2", raw.tr2, def.tr2);
    integer("--rep0", "Rep0", raw.rep0, def.rep0);
    integer("--rep2", "Rep2", raw.rep2, def.rep2);
    real("--sharpness", "Sharpness", raw.sharpness, def.sharpness);
    real("--svthin", "SVThin", raw.sv_thin, def.sv_thin);
    real("--luma-str", "Str", raw.luma_str, def.luma_str);
    real("--luma-amp", "Amp", raw.luma_amp, def.luma_amp);
    if (raw.refine_motion) flag("--refine-motion", "RefineMotion", true);
    integer("--subpel", "SubPel", raw.subpel, def.subpel);
    integer("--block-size", "BlockSize", raw.block_size, def.block_size);
    integer("--source-match", "SourceMatch", raw.source_match, def.source_match);
    if (raw.match_preset >= 0)  text("--match-preset", "MatchPreset", preset(raw.match_preset));
    if (raw.match_preset2 >= 0) text("--match-preset2", "MatchPreset2", preset(raw.match_preset2));
    if (raw.match_edi_override)  text("--match-edi", "MatchEdi", edi_mode_name(raw.match_edi));
    if (raw.match_edi2_override) text("--match-edi2", "MatchEdi2", edi_mode_name(raw.match_edi2));
    integer("--match-tr2", "MatchTR2", raw.match_tr2, def.match_tr2);
    real("--match-enhance", "MatchEnhance", raw.match_enhance, def.match_enhance);
    integer("--lossless", "Lossless", raw.lossless, def.lossless);
    if (raw.border) flag("--border", "Border", true);
    integer("--noise-process", "NoiseProcess", raw.noise_process, def.noise_process);
    real("--ez-denoise", "EZDenoise", raw.ez_denoise, def.ez_denoise);
    real("--ez-keep-grain", "EZKeepGrain", raw.ez_keep_grain, def.ez_keep_grain);
    if (raw.noise_preset != def.noise_preset) text("--noise-preset", "NoisePreset", noise_preset_name(raw.noise_preset));
    if (raw.denoiser_override) text("--denoiser", "Denoiser", denoiser_name(raw.denoiser));
    if (raw.denoise_mc_override) {
        flag(raw.denoise_mc ? "--denoise-mc" : "--no-denoise-mc", "DenoiseMC", raw.denoise_mc);
    }
    integer("--noise-tr", "NoiseTR", raw.noise_tr, def.noise_tr);
    real("--sigma", "Sigma", raw.sigma, def.sigma);
    if (raw.chroma_noise) flag("--chroma-noise", "ChromaNoise", true);
    real("--grain-restore", "GrainRestore", raw.grain_restore, def.grain_restore);
    real("--noise-restore", "NoiseRestore", raw.noise_restore, def.noise_restore);
    if (raw.stabilize_noise_override) {
        flag(raw.stabilize_noise ? "--stabilize-noise" : "--no-stabilize-noise", "StabilizeNoise", raw.stabilize_noise);
    }
    real("--show-noise", "ShowNoise", raw.show_noise, def.show_noise);
    if (raw.me_fusion != def.me_fusion) {
        static constexpr const char* kNames[] = {"off", "low", "medium", "high"};
        text("--me-fusion", "MEFusion", kNames[std::clamp(static_cast<int>(raw.me_fusion), 0, 3)]);
    }
    if (raw.fusion_mode != def.fusion_mode) text("--fusion-mode", "FusionMode", lower_text(fusion_mode_name(raw.fusion_mode)));
    if (!raw.nnedi3_weights_path.empty()) text("--nnedi3-weights", "WeightsPath", raw.nnedi3_weights_path);
    return out;
}

std::string shell_quote(const std::string& s) {
    const bool plain = !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isalnum(c) || c >= 0x80 || std::string("_-+=:,./@%\\").find(static_cast<char>(c)) != std::string::npos;
    });
#ifdef _WIN32
    return plain ? s : "\"" + s + "\"";   // a Windows path cannot contain a double quote
#else
    if (plain && s.find('\\') == std::string::npos) return s;
    std::string out = "'";
    for (const char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
#endif
}

std::string to_cli(const QTGMCParams& raw) {
    std::string out;
    for (const ExportedParam& p : export_params(raw)) {
        if (!out.empty()) out += ' ';
        out += p.cli;
        switch (p.type) {
            case ExportedParam::Type::Flag:  if (!p.s.empty()) out += ' ' + p.s; break;
            case ExportedParam::Type::Int:   out += ' ' + std::to_string(p.i); break;
            case ExportedParam::Type::Float: out += ' ' + float_text(static_cast<float>(p.f)); break;
            case ExportedParam::Type::Text:  out += ' ' + shell_quote(p.s); break;
        }
    }
    return out;
}

std::string to_vs_call(const QTGMCParams& raw) {
    std::string out = "core.qtgmc_hip.QTGMC(clip";
    for (const ExportedParam& p : export_params(raw)) {
        out += ", " + p.vs + "=";
        switch (p.type) {
            case ExportedParam::Type::Flag:  out += p.i ? "True" : "False"; break;
            case ExportedParam::Type::Int:   out += std::to_string(p.i); break;
            case ExportedParam::Type::Float: out += float_text(static_cast<float>(p.f)); break;
            case ExportedParam::Type::Text:  out += python_quote(p.s); break;
        }
    }
    return out + ")";
}

static std::string params_json(const QTGMCParams& raw) {
    std::string o = "{";
    for (const ExportedParam& p : export_params(raw)) {
        o += std::string(o.size() > 1 ? ", " : "") + json_quote(p.vs) + ": ";
        switch (p.type) {
            case ExportedParam::Type::Flag:  o += p.i != 0 ? "true" : "false"; break;
            case ExportedParam::Type::Int:   o += std::to_string(p.i); break;
            case ExportedParam::Type::Float: o += float_text(static_cast<float>(p.f)); break;
            case ExportedParam::Type::Text:  o += json_quote(p.s); break;
        }
    }
    return o + "}";
}

static std::string trials_json(const TrialReport& t) {
    static constexpr const char* kStatus[] = {"skipped", "failed", "scored"};
    std::string o = "{\"status\": " + json_quote(kStatus[static_cast<int>(t.status)]) + ", \"winner\": " +
                    (t.winner.empty() ? "null" : json_quote(t.winner)) + ", \"reason\": " + json_quote(t.reason) +
                    ",\n    \"noise\": " + num(t.noise, 3) + ", \"sigma\": " + num(t.sigma, 3) + ", \"sigma_max\": " +
                    num(t.sigma_max, 3) + ", \"corr_h\": " + num(t.corr_h, 3) + ", \"corr_v\": " +
                    num(t.corr_v, 3) + ", \"clips\": [";
    for (size_t i = 0; i < t.clips.size(); ++i) {
        const TrialClip& c = t.clips[i];
        o += std::string(i ? ", " : "") + "{\"start\": " + std::to_string(c.start) + ", \"frames\": " +
             std::to_string(c.frames) + ", \"first_field\": " + std::to_string(c.first_field) + ", \"fields\": " +
             std::to_string(c.fields) + "}";
    }
    o += "],\n    \"candidates\": [";
    for (size_t i = 0; i < t.candidates.size(); ++i) {
        const TrialCandidate& c = t.candidates[i];
        o += std::string(i ? "," : "") + "\n      {\"id\": " + json_quote(c.id) + ", \"label\": " + json_quote(c.label) +
             ", \"verdict\": " + json_quote(c.verdict) + ", \"j\": " + num(c.j, 4) + ", \"l\": " + num(c.l, 4) +
             ", \"gain_db\": " + num(gain_db(c.l), 2) + ", \"support\": " + num(c.support, 3) + ", \"cost\": " +
             std::to_string(c.cost) + ", \"vetoes\": [";
        for (size_t k = 0; k < c.vetoes.size(); ++k) o += (k ? ", " : "") + json_quote(c.vetoes[k]);
        o += "],\n       \"params\": " + params_json(c.params) + ", \"cli\": " + json_quote(to_cli(c.params)) +
             ",\n       \"scores\": [";
        for (size_t k = 0; k < c.scores.size(); ++k) {
            const TrialScore& x = c.scores[k];
            o += std::string(k ? ", " : "") + "{\"clip\": " + std::to_string(x.clip) + ", \"j\": " + num(x.j, 4) +
                 ", \"l\": " + num(x.l, 4) + ", \"fit\": " + num(x.fit, 4) + ", \"response\": " + num(x.response, 4) +
                 ", \"shimmer\": " + num(x.shimmer, 4) + ", \"comb\": " + num(x.comb, 4) +
                 ", \"halo\": " + num(x.halo, 5) + "}";
        }
        o += "]}";
    }
    return o + (t.candidates.empty() ? "]}" : "\n    ]}");
}

std::string to_json(const AutoTuneResult& r) {
    const auto b = [](bool v) { return std::string(v ? "true" : "false"); };
    const auto q = [](const std::string& v) { return json_quote(v); };
    const auto list = [&](const std::vector<std::string>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + q(v[i]);
        return s + "]";
    };
    std::string o = "{\n  \"schema\": " + std::to_string(kAutoTuneSchema) + ",\n  \"source\": {";
    o += "\"name\": " + q(r.source_name) + ", \"width\": " + std::to_string(r.format.width) +
         ", \"height\": " + std::to_string(r.format.height) + ", \"format\": " + q(pixel_format_name(r.format.fmt)) +
         ", \"fps_num\": " + std::to_string(r.format.fps_num) + ", \"fps_den\": " + std::to_string(r.format.fps_den) +
         ", \"frames\": " + std::to_string(r.frame_count) + ", \"frames_read\": " + std::to_string(r.frames_read) +
         ", \"prefix_only\": " + b(r.prefix_only) + "},\n";
    o += "  \"content\": {\"type\": " + q(content_name(r.content)) + ", \"confidence\": " +
         q(confidence_name(r.content_confidence)) + "},\n";
    o += "  \"field_order\": {\"order\": " + q(order_name(r.order)) + ", \"confidence\": " +
         q(confidence_name(r.order_confidence)) + ", \"origin\": " + q(origin_name(r.order_origin)) +
         ", \"metadata\": " + q(tag_name(r.metadata)) + ", \"measured\": " + q(order_name(r.content_order)) +
         ", \"e\": " + num(r.order_e, 4) + ", \"agreement\": " + num(r.order_agreement, 4) +
         ", \"frame_pairs\": " + std::to_string(r.order_pairs) + ", \"moving_blocks\": " +
         std::to_string(r.order_blocks) + "},\n";
    o += "  \"noise\": {\"sigma\": " + num(r.noise.sigma, 3) + ", \"sigma_v\": " + num(r.noise.sigma_v, 3) +
         ", \"sigma_s\": " + num(r.noise.sigma_s, 3) + ", \"sigma_t\": " + num(r.noise.sigma_t, 3) +
         ", \"sigma_c\": " + num(r.noise.sigma_c, 3) + ", \"spread\": " + num(r.noise.spread, 3) +
         ", \"spread_c\": " + num(r.noise.spread_c, 3) +
         ", \"skip_share\": " + num(r.noise.skip_share, 3) +
         ", \"spatial_fallback\": " + b(r.noise.spatial_fallback) + ", \"confidence\": " +
         q(confidence_name(r.noise.confidence)) + "},\n";
    o += "  \"texture\": {\"motion\": " + num(r.motion, 4) + ", \"shimmer_risk\": " + num(r.shimmer_risk, 3) +
         ", \"blockiness\": " + num(r.blockiness, 3) + "},\n";
    o += "  \"recommendation\": {\"exit_code\": " + std::to_string(r.exit_code()) + ", \"confidence\": " +
         q(confidence_name(r.confidence)) + ", \"wrong_tool\": " + b(r.wrong_tool) + ", \"forced\": " + b(r.forced) +
         ",\n    \"params\": ";
    o += params_json(r.params) + ",\n    \"cli\": " + q(to_cli(r.params)) + ",\n    \"vs\": " + q(to_vs_call(r.params)) + ",\n    \"guidance\": " +
         q(r.guidance) + "},\n";
    o += "  \"denoise_suggestion\": ";
    o += r.suggested_ez_denoise > 0.0
             ? "{\"EZDenoise\": " + num(r.suggested_ez_denoise, 1) + ", \"ChromaNoise\": " + b(r.suggested_chroma_noise) + "}"
             : std::string("null");
    o += ",\n  \"trials\": " + trials_json(r.trials);
    o += ",\n  \"timing\": {\"analysis_ms\": " + num(r.analysis_ms, 1) + ", \"trials_ms\": " + num(r.trials.ms, 1);
    for (const TrialCandidate& c : r.trials.candidates) o += ", " + q(c.id) + ": " + num(c.ms, 1);
    o += "}";
    o += ",\n  \"warnings\": " + list(r.warnings) + ",\n  \"rationale\": " + list(r.rationale) + ",\n  \"windows\": [";
    for (size_t i = 0; i < r.windows.size(); ++i) {
        const WindowReport& w = r.windows[i];
        o += std::string(i ? "," : "") + "\n    {\"start\": " + std::to_string(w.start) + ", \"frames\": " +
             std::to_string(w.frames) + ", \"status\": " + q(status_name(w.status)) + ", \"type\": " +
             q(w.mixed ? "mixed" : content_name(w.type)) + ", \"moving_pairs\": " + std::to_string(w.moving_pairs) +
             ", \"interlaced\": " + std::to_string(w.interlaced_pairs) + ", \"progressive\": " +
             std::to_string(w.progressive_pairs) + ", \"shifted\": " + std::to_string(w.shifted_pairs) +
             ", \"e\": " + num(w.order_e, 4) + ", \"cadence\": " + num(w.cadence, 3) + ", \"activity\": " +
             num(w.activity, 4) + ", \"detail\": " + num(w.detail, 3) + ", \"sigma\": " + num(w.sigma, 3) +
             ", \"selected\": " + b(w.selected) + "}";
    }
    return o + "\n  ]\n}\n";
}

std::string to_text(const AutoTuneResult& r) {
    std::string o = "Source: " + std::to_string(r.format.width) + "x" + std::to_string(r.format.height) + " " +
                    pixel_format_name(r.format.fmt) + ", " + std::to_string(r.frames_read) + " frames read in " +
                    std::to_string(r.windows.size()) + " windows" + (r.prefix_only ? " (prefix only)" : "") + "\n";
    o += std::string("Content: ") + content_name(r.content) + " (" + confidence_name(r.content_confidence) +
         " confidence)\n";
    if (r.content == ContentType::Hybrid) {
        o += "  by position:";
        for (const WindowReport& w : r.windows) {
            if (w.status != WindowStatus::Active) continue;
            o += " " + std::to_string(w.start) + "=" + (w.mixed ? "mixed" : content_name(w.type));
        }
        o += "\n";
    }
    o += std::string("Field order: ") + order_name(r.order) + " (" + confidence_name(r.order_confidence) +
         " confidence, from " + origin_name(r.order_origin) + "; " +
         (r.order_pairs ? "e = " + num(r.order_e, 2) + ", " + num(100.0 * r.order_agreement, 0) + "% of " +
                              std::to_string(r.order_pairs) + " frame pairs agree"
                        : std::string("no interlaced motion seen")) +
         "; flagged " + tag_name(r.metadata) + ")\n";
    o += !r.noise.measured ? std::string("Noise: could not be measured\n") :
         "Noise: luma sigma " + num(r.noise.sigma, 1) + ", chroma sigma " + num(r.noise.sigma_c, 1) + " (" +
         confidence_name(r.noise.confidence) + " confidence" +
         (r.noise.spatial_fallback ? ", measured within single fields: most blocks repeat exactly" : "") + ")\n";
    o += "Texture: motion in " + num(100.0 * r.motion, 0) + "% of blocks, shimmer risk " + num(r.shimmer_risk, 1) +
         ", blockiness " + num(r.blockiness, 2) + "\n";
    if (r.trials.status == TrialReport::Status::Scored) {
        const TrialReport& t = r.trials;
        o += "Trial runs: " + std::to_string(t.candidates.size()) + " settings on up to " + std::to_string(t.clips.size()) +
             (t.clips.size() == 1 ? " clip, " : " clips, ") + "noise sigma " + num(t.noise, 1) + ", " + num(t.ms / 1000.0, 1) +
             " s (estimated error against the anchor)\n";
        for (const TrialCandidate& c : t.candidates) {
            o += "  " + c.id + " " + c.label + ": ";
            if (c.id != "C0") o += (c.l <= 0.0 ? "-" : "+") + num(std::fabs(gain_db(c.l)), 1) + " dB, ";
            o += c.verdict;
            for (size_t k = 0; k < c.vetoes.size(); ++k) o += (k ? ", " : ": ") + c.vetoes[k];
            o += "\n";
        }
    } else if (!r.stop() && !r.trials.no_gpu && r.trials.status == TrialReport::Status::Skipped) {
        o += "Trial runs: none, " + r.trials.reason + "\n";
    }
    for (const std::string& s : r.warnings) o += "Warning: " + s + "\n";
    if (r.stop()) {
        o += r.guidance + "\n";
    } else {
        for (const std::string& s : r.rationale) o += "- " + s + "\n";
    }
    o += std::string("Confidence: ") + confidence_name(r.confidence) + (r.stop() ? " (QTGMC is the wrong tool)" : "") +
         "\n";
    return o;
}

// ============================================================================
// Cache file
// ============================================================================
void FrameHash::add(const void* data, size_t bytes) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    bytes_ += bytes;
    uint64_t block[4];
    uint64_t lane[4] = {lane_[0], lane_[1], lane_[2], lane_[3]};
    const auto mix = [&] { for (int i = 0; i < 4; ++i) lane[i] = std::rotl((lane[i] ^ block[i]) * kMul, 29); };
    for (; bytes >= sizeof(block); p += sizeof(block), bytes -= sizeof(block)) {
        std::memcpy(block, p, sizeof(block));
        mix();
    }
    if (bytes > 0) {
        std::memset(block, 0, sizeof(block));
        std::memcpy(block, p, bytes);
        mix();
    }
    std::copy(lane, lane + 4, lane_);
}

uint64_t FrameHash::value() const {
    uint64_t v = bytes_;
    for (const uint64_t l : lane_) {
        v = (v ^ l) * 0xBF58476D1CE4E5B9ull;
        v ^= v >> 31;
    }
    return v;
}

static std::string hex64(uint64_t v) {
    std::string s(16, '0');
    for (size_t i = 0; i < 16; ++i) s[15 - i] = "0123456789abcdef"[(v >> (4 * i)) & 15];
    return s;
}

std::vector<int64_t> auto_key_frames(AutoBudget budget, const VideoFormat& fmt, int64_t frames) {
    const BudgetPlan plan = plan_for(budget);
    const int len = std::min(plan.frames, frames_in_budget(fmt));
    std::vector<int64_t> out;
    if (frames <= whole_clip_frames(plan, len)) {
        for (int64_t n = 0; n < frames; n += frames / 121 + 1) out.push_back(n);
        return out;
    }
    // A window may be extended, and the trial clips begin where the windows do. The second pass is rarely read
    for (int i = 0; i < plan.windows; ++i) {
        const int64_t start = window_start(plan, len, frames, 0, i);
        for (const int k : {0, 4, 8, 12, 18}) out.push_back(std::min(start + k, frames - 1));
        out.push_back(window_start(plan, len, frames, 1, i));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string auto_cache_key(const VideoFormat& fmt, int64_t frames, const AutoTuneOptions& opt, uint64_t fingerprint) {
    const auto n = [](int64_t v) { return std::to_string(v); };
    const AutoTuneLocks& l = opt.locks;
    std::string locks;
    for (const bool b : {l.source_match, l.edi, l.refine_motion, l.lossless, l.sharpness, l.chroma_noise,
                         opt.noise_pinned, opt.challenge}) {
        locks += b ? '1' : '0';
    }
    // The file may be replaced under the same name. Reading all of it would take longer than everything else here
    std::string weights = opt.weights_path;
    if (!weights.empty()) {
        std::error_code ec, ec2;
        const std::filesystem::path p = utf8_to_path(weights);
        const auto size = std::filesystem::file_size(p, ec);
        const auto time = std::filesystem::last_write_time(p, ec2);
        weights += ec || ec2 ? std::string(" unknown") : " " + std::to_string(size) + " " + n(static_cast<int64_t>(time.time_since_epoch().count()));
    }
    return "schema " + n(kAutoTuneSchema) + "|" + n(fmt.width) + "x" + n(fmt.height) + " " + pixel_format_name(fmt.fmt) +
           " range " + n(fmt.color_range) + "|frames " + n(frames) + "|fps " + n(fmt.fps_num) + "/" + n(fmt.fps_den) +
           "|budget " + n(static_cast<int>(opt.budget)) + "|grain " + n(static_cast<int>(opt.grain)) + "|force " +
           n(opt.force) + "|locks " + locks + "|device " + n(opt.device_id) + "|" + to_vs_call(opt.params) + "|weights " +
           weights + "|source " + hex64(fingerprint);
}

// The file: a title line, fields as "<bytes>\n<data>\n", and the hash of all that
static constexpr char kCacheTitle[] = "qtgmc-hip AutoTune cache\n";

static uint64_t text_hash(std::string_view s) {
    FrameHash h;
    h.add(s.data(), s.size());
    return h.value();
}

// There is something at that path, but no file: a directory, a FIFO, a device. Links are followed
static bool no_regular_file(const std::string& path) {
    std::error_code ec;
    const std::filesystem::file_status s = std::filesystem::status(utf8_to_path(path), ec);
    return std::filesystem::exists(s) && !std::filesystem::is_regular_file(s);
}

bool load_auto_cache(const std::string& path, const std::string& key, AutoTuneCacheEntry& entry) {
    constexpr size_t kMaxFile = size_t{16} << 20;
    std::string data, why;
    if (no_regular_file(path) || read_file_shared(path, kMaxFile, data, why) != FileRead::Ok) return false;
    const std::string_view title(kCacheTitle);
    if (data.size() < title.size() + 16 || data.compare(0, title.size(), title) != 0) return false;
    const std::string_view body(data.data(), data.size() - 16);
    if (std::string_view(data).substr(body.size()) != hex64(text_hash(body))) return false;

    size_t at = title.size();
    bool ok = true;
    const auto text = [&]() -> std::string {
        size_t n = 0;
        const char* end = body.data() + body.size();
        const auto [p, ec] = std::from_chars(body.data() + at, end, n);
        if (!ok || ec != std::errc() || p == end || *p != '\n' || n >= static_cast<size_t>(end - p) - 1) {
            ok = false;
            return {};
        }
        at = static_cast<size_t>(p - body.data()) + 1 + n + 1;
        return std::string(p + 1, n);
    };
    const auto integer = [&]() -> int64_t {
        const std::string t = text();
        int64_t v = 0;
        const auto [p, ec] = std::from_chars(t.data(), t.data() + t.size(), v);
        ok = ok && ec == std::errc() && p == t.data() + t.size();
        return v;
    };
    AutoTuneCacheEntry e;
    e.key = text();
    if (!ok || e.key != key) return false;
    e.error = text();
    e.text = text();
    e.json = text();
    const int64_t count = integer();
    for (int64_t i = 0; ok && i < count; ++i) {
        ExportedParam p;
        p.cli = text();
        p.vs = text();
        const int64_t type = integer();
        ok = ok && type >= 0 && type <= static_cast<int64_t>(ExportedParam::Type::Text);
        p.type = static_cast<ExportedParam::Type>(type);
        p.i = integer();
        p.f = std::bit_cast<double>(integer());
        p.s = text();
        e.params.push_back(std::move(p));
    }
    if (!ok || at != body.size()) return false;
    entry = std::move(e);
    return true;
}

void save_auto_cache(const std::string& path, const AutoTuneCacheEntry& entry) {
    if (no_regular_file(path)) throw std::runtime_error("'" + path + "' is not a regular file; it is left alone");
    std::string target = path;   // the file itself, where path is a link to it: the link must stay one
    std::error_code link_ec;
    if (const std::filesystem::path p = utf8_to_path(path);
        std::filesystem::is_symlink(std::filesystem::symlink_status(p, link_ec))) {
        target = path_to_utf8(resolved_name(p));
    }
    {
        // A mistyped path must not cost the user a script or a clip. Only a cache or an empty file is replaced
        std::string head, why;
        const FileRead old = read_file_shared(target, sizeof(kCacheTitle) - 1, head, why);
        if (old == FileRead::Failed) {
            throw std::runtime_error("'" + path + "' cannot be read (" + why + "); it is left alone");
        }
        if (old == FileRead::Ok && !head.empty() && head != kCacheTitle) {
            throw std::runtime_error("'" + path + "' exists and is not a cache of AutoTune; it is left alone");
        }
    }
    std::string data = kCacheTitle;
    const auto text = [&](const std::string& s) { data += std::to_string(s.size()) + "\n" + s + "\n"; };
    const auto integer = [&](int64_t v) { text(std::to_string(v)); };
    text(entry.key);
    text(entry.error);
    text(entry.text);
    text(entry.json);
    integer(static_cast<int64_t>(entry.params.size()));
    for (const ExportedParam& p : entry.params) {
        text(p.cli);
        text(p.vs);
        integer(static_cast<int64_t>(p.type));
        integer(p.i);
        integer(std::bit_cast<int64_t>(p.f));
        text(p.s);
    }
    data += hex64(text_hash(data));

    std::random_device random;
    const std::string temp = target + "." + hex64((static_cast<uint64_t>(random()) << 32) | random()) + ".tmp";
    std::FILE* fp = fopen_utf8(temp, "wb");
    if (!fp) throw std::runtime_error("cannot write '" + temp + "'");
    const bool written = std::fwrite(data.data(), 1, data.size(), fp) == data.size();
    std::error_code ec;
    if (std::fclose(fp) == 0 && written) {
        ec = replace_file(temp, target);
        if (!ec) return;
    }
    std::error_code ignored;
    std::filesystem::remove(utf8_to_path(temp), ignored);
    throw std::runtime_error("cannot write '" + path + "'" + (ec ? ": " + ec.message() : std::string()));
}

} // namespace qtgmc
