#include "qtgmc_autotune.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <utility>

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
constexpr int kMaxSelected = 4;
constexpr int kShortClip = 12;   // fewer frames than this never give a high-confidence result

int frames_in_budget(const VideoFormat& fmt) {
    const size_t n = kAutoTuneMaxBytes / std::max<size_t>(1, HostFrame::bytes(fmt));
    return static_cast<int>(std::clamp<size_t>(n, 2, 4096));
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
        if (!src_.seekable() || n <= static_cast<int64_t>(plan_.windows) * len * 5 / 4) {
            // The whole clip, or everything a pipe has buffered
            const int64_t total = std::min<int64_t>(n, std::max(plan_.prefix, plan_.windows * len * 5 / 4));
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
        // Spread over 6-94 % of the duration; a second pass between those positions if little of it moves
        const double lo = 0.06 * static_cast<double>(n);
        const double span = 0.88 * static_cast<double>(n) - len;
        const double step = span / plan_.windows;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < plan_.windows; ++i) {
                add_window(static_cast<int64_t>(lo + step * (i + (pass ? 0.5 : 0.0))), len, true);
            }
            if (active() >= 3) break;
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

float round1(double v) { return static_cast<float>(std::round(v * 10.0) / 10.0); }

void recommend(AutoTuneResult& r, const AutoTuneOptions& opt) {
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

    // Noise
    const double sigma = r.noise.sigma;
    const bool chroma = r.noise.sigma_c >= kChromaSigma && r.noise.spread_c <= kUniform;
    // Fine detail, or texture that moves everywhere, can pass for noise: then only the weakest setting is safe
    const bool unsure = r.noise.confidence == Confidence::Low;
    const float ez = unsure ? 0.5f : std::clamp(
        round1((r.noise.confidence == Confidence::High ? kEzDenoisePerSigma : kEzDenoiseCautious) * sigma),
        0.5f, kEzDenoiseMax);
    const std::string level = !r.noise.measured ? "the noise could not be measured in this clip"
                            : "noise sigma " + std::string(unsure ? "at most " : "") + num(sigma, 1) +
                              (unsure ? ", hard to tell from picture detail here" : "");
    const std::string clean = r.noise.measured ? "the source is clean (" + level + ")." : level + ".";
    if (opt.noise_pinned) {
        r.rationale.push_back("Noise processing: left as set by the user (" + level + ").");
    } else if (opt.grain == GrainPolicy::Denoise) {
        if (sigma >= kGrainSigma) {
            r.params.ez_denoise = ez;
            if (chroma) r.params.chroma_noise = true;
            r.rationale.push_back("EZDenoise " + float_text(ez) + ": denoising was requested, " + level + ".");
        } else {
            r.rationale.push_back("No denoising although it was requested: " + clean);
        }
    } else if (opt.grain == GrainPolicy::Keep) {
        if (sigma >= kGrainSigma) {
            r.params.ez_keep_grain = unsure ? 0.4f : std::clamp(round1(sigma / 4.0), 0.4f, 1.2f);
            if (chroma) r.params.chroma_noise = true;
            r.rationale.push_back("EZKeepGrain " + float_text(r.params.ez_keep_grain) +
                                  ": keeping the grain was requested, " + level + ".");
        } else {
            r.rationale.push_back("No grain processing although it was requested: " + clean);
        }
    } else if (sigma >= kNoisySigma && unsure) {
        r.rationale.push_back("Noise is left alone (" + level + ").");
    } else if (sigma >= kNoisySigma) {
        r.suggested_ez_denoise = ez;
        r.suggested_chroma_noise = chroma;
        r.rationale.push_back("Noise is left alone (" + level + "). To reduce it, use EZDenoise=" + float_text(ez) +
                              (chroma ? ", ChromaNoise=True" : "") + " (--ez-denoise " + float_text(ez) +
                              (chroma ? " --chroma-noise" : "") + ").");
    }
}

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

AutoTuneResult auto_tune(FrameProvider& src, const AutoTuneOptions& opt) {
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
    recommend(r, opt);
    QTGMCParams check = r.params;   // reject impossible combinations here; r.params must stay raw
    check.resolve();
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

std::string to_json(const AutoTuneResult& r) {
    const auto b = [](bool v) { return std::string(v ? "true" : "false"); };
    const auto q = [](const std::string& v) { return json_quote(v); };
    const auto list = [&](const std::vector<std::string>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + q(v[i]);
        return s + "]";
    };
    std::string o = "{\n  \"schema\": 1,\n  \"source\": {";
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
         ",\n    \"params\": {";
    bool first = true;
    for (const ExportedParam& p : export_params(r.params)) {
        o += std::string(first ? "" : ", ") + q(p.vs) + ": ";
        first = false;
        switch (p.type) {
            case ExportedParam::Type::Flag:  o += b(p.i != 0); break;
            case ExportedParam::Type::Int:   o += std::to_string(p.i); break;
            case ExportedParam::Type::Float: o += float_text(static_cast<float>(p.f)); break;
            case ExportedParam::Type::Text:  o += q(p.s); break;
        }
    }
    o += "},\n    \"cli\": " + q(to_cli(r.params)) + ",\n    \"vs\": " + q(to_vs_call(r.params)) + ",\n    \"guidance\": " +
         q(r.guidance) + "},\n";
    o += "  \"denoise_suggestion\": ";
    o += r.suggested_ez_denoise > 0.0
             ? "{\"EZDenoise\": " + num(r.suggested_ez_denoise, 1) + ", \"ChromaNoise\": " + b(r.suggested_chroma_noise) + "}"
             : std::string("null");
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

} // namespace qtgmc
