#include "qtgmc_io.hpp"
#include "qtgmc_platform.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

// QTGMC_HAVE_FFMPEG=0 (-DQTGMC_CLI_FFMPEG=OFF, or AUTO without FFmpeg): Y4M-only CLI
#ifndef QTGMC_HAVE_FFMPEG
#define QTGMC_HAVE_FFMPEG 1
#endif

#if QTGMC_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libavutil/time.h>
}
#endif

namespace qtgmc {

namespace {

bool is_y4m_path(const std::string& path) {
    if (path == "-") return true;
    // Case-insensitive ".y4m" (".Y4M" is common on Windows)
    static constexpr char kExt[] = ".y4m";
    constexpr size_t n = sizeof(kExt) - 1;
    if (path.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(path[path.size() - n + i]);
        if (std::tolower(c) != kExt[i]) return false;
    }
    return true;
}

// Large stdio buffer for Y4M pipes (Windows anonymous pipes are slow with the default 4 KiB CRT buffer)
constexpr size_t kPipeBufferBytes = size_t{1} << 20;

#if QTGMC_HAVE_FFMPEG
PixelFormat av_to_pixel_format(AVPixelFormat avfmt) {
    switch (avfmt) {
        case AV_PIX_FMT_YUV420P:
        case AV_PIX_FMT_YUVJ420P:  return PixelFormat::YUV420P;
        case AV_PIX_FMT_YUV422P:
        case AV_PIX_FMT_YUVJ422P:  return PixelFormat::YUV422P;
        case AV_PIX_FMT_YUV444P:
        case AV_PIX_FMT_YUVJ444P:  return PixelFormat::YUV444P;
        case AV_PIX_FMT_YUV420P10LE: return PixelFormat::YUV420P10;
        case AV_PIX_FMT_YUV422P10LE: return PixelFormat::YUV422P10;
        case AV_PIX_FMT_YUV444P10LE: return PixelFormat::YUV444P10;
        case AV_PIX_FMT_YUV420P12LE: return PixelFormat::YUV420P12;
        case AV_PIX_FMT_YUV422P12LE: return PixelFormat::YUV422P12;
        case AV_PIX_FMT_YUV444P12LE: return PixelFormat::YUV444P12;
        case AV_PIX_FMT_YUV420P16LE: return PixelFormat::YUV420P16;
        case AV_PIX_FMT_YUV422P16LE: return PixelFormat::YUV422P16;
        case AV_PIX_FMT_YUV444P16LE: return PixelFormat::YUV444P16;
        default:
            throw std::runtime_error(std::string("Unsupported input pixel format: ") +
                                     (av_get_pix_fmt_name(avfmt) ? av_get_pix_fmt_name(avfmt) : "unknown") +
                                     " (supported: yuv420p/422p/444p 8/10/12/16-bit)");
    }
}

AVPixelFormat pixel_format_to_av(PixelFormat fmt) {
    switch (fmt) {
        case PixelFormat::YUV420P:   return AV_PIX_FMT_YUV420P;
        case PixelFormat::YUV422P:   return AV_PIX_FMT_YUV422P;
        case PixelFormat::YUV444P:   return AV_PIX_FMT_YUV444P;
        case PixelFormat::YUV420P10: return AV_PIX_FMT_YUV420P10LE;
        case PixelFormat::YUV422P10: return AV_PIX_FMT_YUV422P10LE;
        case PixelFormat::YUV444P10: return AV_PIX_FMT_YUV444P10LE;
        case PixelFormat::YUV420P12: return AV_PIX_FMT_YUV420P12LE;
        case PixelFormat::YUV422P12: return AV_PIX_FMT_YUV422P12LE;
        case PixelFormat::YUV444P12: return AV_PIX_FMT_YUV444P12LE;
        case PixelFormat::YUV420P16: return AV_PIX_FMT_YUV420P16LE;
        case PixelFormat::YUV422P16: return AV_PIX_FMT_YUV422P16LE;
        case PixelFormat::YUV444P16: return AV_PIX_FMT_YUV444P16LE;
    }
    return AV_PIX_FMT_YUV420P;
}

std::string av_error(int err) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(err, buf, sizeof(buf));
    return buf;
}

// Unknown support (no list published) counts as supported: avcodec_open2 has the final say
bool encoder_supports(const AVCodec* enc, AVPixelFormat pix) {
    const AVPixelFormat* fmts = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 13, 100)
    const void* list = nullptr;
    int count = 0;
    if (avcodec_get_supported_config(nullptr, enc, AV_CODEC_CONFIG_PIX_FORMAT, 0, &list, &count) < 0) return true;
    fmts = static_cast<const AVPixelFormat*>(list);
#else
    fmts = enc->pix_fmts;
#endif
    if (!fmts) return true;
    for (; *fmts != AV_PIX_FMT_NONE; ++fmts) {
        if (*fmts == pix) return true;
    }
    return false;
}
#endif // QTGMC_HAVE_FFMPEG

// Values of AVChromaLocation / AVColorRange used by the Y4M tags (the Y4M-only build has no FFmpeg headers)
constexpr int kChromaLeft    = 1;   // AVCHROMA_LOC_LEFT:    C420mpeg2
constexpr int kChromaCenter  = 2;   // AVCHROMA_LOC_CENTER:  C420jpeg
constexpr int kChromaTopLeft = 3;   // AVCHROMA_LOC_TOPLEFT: C420paldv
constexpr int kRangeLimited  = 1;   // AVCOL_RANGE_MPEG
constexpr int kRangeFull     = 2;   // AVCOL_RANGE_JPEG

const char* y4m_colorspace_tag(PixelFormat fmt, int chroma_location) {
    switch (fmt) {
        case PixelFormat::YUV420P:
            if (chroma_location == kChromaCenter)  return "420jpeg";
            if (chroma_location == kChromaTopLeft) return "420paldv";
            return "420mpeg2";
        case PixelFormat::YUV422P:   return "422";
        case PixelFormat::YUV444P:   return "444";
        case PixelFormat::YUV420P10: return "420p10";
        case PixelFormat::YUV422P10: return "422p10";
        case PixelFormat::YUV444P10: return "444p10";
        case PixelFormat::YUV420P12: return "420p12";
        case PixelFormat::YUV422P12: return "422p12";
        case PixelFormat::YUV444P12: return "444p12";
        case PixelFormat::YUV420P16: return "420p16";
        case PixelFormat::YUV422P16: return "422p16";
        case PixelFormat::YUV444P16: return "444p16";
    }
    return "420mpeg2";
}

// ============================================================================
// Y4M Reader (file or stdin "-")
// ============================================================================
class Y4mReader : public VideoReader {
public:
    Y4mReader(const std::string& path, FieldOrder override_order) : path_(path) {
        try {
            if (path == "-") {
                fp_ = stdin;
                owns_fp_ = false;
                set_binary_mode(fp_);           // Windows: no CRLF translation / 0x1A EOF on Y4M input
                (void)std::setvbuf(fp_, nullptr, _IOFBF, kPipeBufferBytes);
            } else {
                fp_ = fopen_utf8(path, "rb");   // path is UTF-8
                if (!fp_) throw std::runtime_error("Cannot open Y4M input: " + path);
                owns_fp_ = true;
            }

            std::string hdr;
            (void)read_line(hdr);
            if (hdr.rfind("YUV4MPEG2", 0) != 0) {
                throw std::runtime_error("Invalid Y4M header in " + path);
            }
            data_start_ = static_cast<int64_t>(hdr.size()) + 1;

            fmt_.order = FieldOrder::TFF;
            fmt_.fmt   = PixelFormat::YUV420P;

            std::istringstream iss(hdr);
            std::string tok;
            iss >> tok; // YUV4MPEG2
            while (iss >> tok) {
                if (tok.size() < 2) continue;
                char tag = tok[0];
                std::string val = tok.substr(1);
                if (tag == 'W') fmt_.width = std::stoi(val);
                else if (tag == 'H') fmt_.height = std::stoi(val);
                else if (tag == 'F') {
                    auto colon = val.find(':');
                    if (colon != std::string::npos) {
                        int fn = std::stoi(val.substr(0, colon));
                        int fd = std::stoi(val.substr(colon + 1));
                        if (fn <= 0 || fd <= 0) {
                            throw std::runtime_error("Invalid Y4M framerate tag: F" + val);
                        }
                        fmt_.fps_num = fn;
                        fmt_.fps_den = fd;
                    }
                } else if (tag == 'A') {
                    auto colon = val.find(':');
                    if (colon != std::string::npos) {
                        int an = std::stoi(val.substr(0, colon));
                        int ad = std::stoi(val.substr(colon + 1));
                        if (an > 0 && ad > 0) {
                            fmt_.sar_num = an;
                            fmt_.sar_den = ad;
                        }
                    }
                } else if (tag == 'I') {
                    if (val == "b") fmt_.order = FieldOrder::BFF;
                    else            fmt_.order = FieldOrder::TFF;
                    tag_ = val == "t" ? FieldTag::TFF : val == "b" ? FieldTag::BFF
                         : val == "p" ? FieldTag::Progressive : FieldTag::Unknown;
                } else if (tag == 'C') {
                    if (val == "420p10")                            fmt_.fmt = PixelFormat::YUV420P10;
                    else if (val == "422p10")                       fmt_.fmt = PixelFormat::YUV422P10;
                    else if (val == "444p10")                       fmt_.fmt = PixelFormat::YUV444P10;
                    else if (val == "420p12")                       fmt_.fmt = PixelFormat::YUV420P12;
                    else if (val == "422p12")                       fmt_.fmt = PixelFormat::YUV422P12;
                    else if (val == "444p12")                       fmt_.fmt = PixelFormat::YUV444P12;
                    else if (val == "420p16")                       fmt_.fmt = PixelFormat::YUV420P16;
                    else if (val == "422p16")                       fmt_.fmt = PixelFormat::YUV422P16;
                    else if (val == "444p16")                       fmt_.fmt = PixelFormat::YUV444P16;
                    else if (val == "422")                          fmt_.fmt = PixelFormat::YUV422P;
                    else if (val == "444")                          fmt_.fmt = PixelFormat::YUV444P;
                    else if (val == "420" || val == "420jpeg" ||
                             val == "420mpeg2" || val == "420paldv") {
                        fmt_.fmt = PixelFormat::YUV420P;
                        if (val == "420jpeg")       fmt_.chroma_location = kChromaCenter;
                        else if (val == "420paldv") fmt_.chroma_location = kChromaTopLeft;
                        else if (val == "420mpeg2") fmt_.chroma_location = kChromaLeft;
                    } else {
                        throw std::runtime_error("Unsupported Y4M colorspace: C" + val +
                                                 " (supported: 420/422/444 8/10/12/16-bit)");
                    }
                } else if (tag == 'X') {
                    if (val == "COLORRANGE=FULL")         fmt_.color_range = kRangeFull;
                    else if (val == "COLORRANGE=LIMITED") fmt_.color_range = kRangeLimited;
                }
            }
            if (override_order != FieldOrder::Auto) fmt_.order = override_order;
            if (fmt_.width <= 0 || fmt_.height <= 0) {
                throw std::runtime_error("Y4M missing width/height");
            }
        } catch (...) {
            if (owns_fp_ && fp_) { std::fclose(fp_); fp_ = nullptr; }
            throw;
        }
    }

    ~Y4mReader() override {
        if (owns_fp_ && fp_) std::fclose(fp_);
    }

    const VideoFormat& format() const override { return fmt_; }
    int64_t total_frames_hint() const override { return -1; }
    FieldTag stream_tag() const override { return tag_; }

    // Frames have a fixed distance unless they carry parameters after "FRAME": check the first, middle and
    // last marker. A single odd one in between makes seek() fail later, which only loses that position.
    int64_t seekable_frames() override {
        std::error_code ec;
        if (!owns_fp_ || !std::filesystem::is_regular_file(utf8_to_path(path_), ec)) return 0;
        const auto size = std::filesystem::file_size(utf8_to_path(path_), ec);
        if (ec) return 0;
        const int64_t count = (static_cast<int64_t>(size) - data_start_) / frame_distance();
        const int64_t here = data_start_ + frames_ * frame_distance();
        const bool regular = count > 0 && marker_at(0) && marker_at(count / 2) && marker_at(count - 1);
        if (!seek64(fp_, here)) throw_read_error();
        return regular ? count : 0;
    }

    bool seek(int64_t n) override {
        if (n < 0 || !marker_at(n) || !seek64(fp_, data_start_ + n * frame_distance())) return false;
        frames_ = n;
        return true;
    }

    bool read_into(const HostFrameSpan& dst) override {
        // Read "FRAME...\n"
        std::string line;
        const bool complete = read_line(line);
        if (!complete && std::ferror(fp_)) throw_read_error();
        if (!complete && line.empty()) return false;   // clean end of stream
        if (line.rfind("FRAME", 0) != 0) {
            throw std::runtime_error("Y4M input is corrupt: no FRAME marker after frame " + std::to_string(frames_));
        }

        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(dst.width[p]) * bps;
            for (int y = 0; y < dst.height[p]; ++y) {
                if (std::fread(dst.ptr[p] + y * dst.stride[p], 1, row_bytes, fp_) != row_bytes) {
                    if (std::ferror(fp_)) throw_read_error();
                    throw std::runtime_error("Y4M input is truncated inside frame " + std::to_string(frames_ + 1));
                }
            }
        }
        ++frames_;
        return true;
    }

private:
    static constexpr char kMarker[] = "FRAME\n";
    static constexpr int64_t kMarkerBytes = sizeof(kMarker) - 1;

    int64_t frame_distance() const { return kMarkerBytes + static_cast<int64_t>(HostFrame::bytes(fmt_)); }

    bool marker_at(int64_t n) {
        char buf[kMarkerBytes];
        return seek64(fp_, data_start_ + n * frame_distance()) &&
               std::fread(buf, 1, sizeof(buf), fp_) == sizeof(buf) &&
               std::memcmp(buf, kMarker, sizeof(buf)) == 0;
    }

    [[noreturn]] void throw_read_error() const {
        throw std::runtime_error("Y4M read error after frame " + std::to_string(frames_));
    }

    // Reads up to '\n' (not stored); false when the stream ended first. Stream and frame headers are short,
    // so the cap keeps non-Y4M input without newlines from being buffered whole.
    bool read_line(std::string& out) {
        constexpr size_t kMaxHeaderBytes = 4096;
        int c;
        while ((c = std::fgetc(fp_)) != EOF && c != '\n') {
            if (out.size() >= kMaxHeaderBytes) {
                throw std::runtime_error("Invalid Y4M input: header line longer than " +
                                         std::to_string(kMaxHeaderBytes) + " bytes");
            }
            out.push_back(static_cast<char>(c));
        }
        return c == '\n';
    }

    std::string path_;
    int64_t data_start_ = 0;   // file offset of the first frame marker
    int64_t frames_ = 0;       // complete frames read
    FieldTag tag_ = FieldTag::Unknown;
    FILE* fp_ = nullptr;
    bool  owns_fp_ = false;
    VideoFormat fmt_;
};

// ============================================================================
// Y4M Writer (file or stdout "-")
// ============================================================================
class Y4mWriter : public VideoWriter {
public:
    Y4mWriter(const std::string& path, const VideoFormat& fmt) : fmt_(fmt) {
        if (path == "-") {
            fp_ = stdout;
            owns_fp_ = false;
            set_binary_mode(fp_);               // Windows: no LF -> CRLF expansion inside frame data
            (void)std::setvbuf(fp_, nullptr, _IOFBF, kPipeBufferBytes);
        } else {
            fp_ = fopen_utf8(path, "wb");       // path is UTF-8
            if (!fp_) throw std::runtime_error("Cannot open Y4M output: " + path);
            owns_fp_ = true;
        }

        int sar_n = (fmt_.sar_num > 0 && fmt_.sar_den > 0) ? fmt_.sar_num : 1;
        int sar_d = (fmt_.sar_num > 0 && fmt_.sar_den > 0) ? fmt_.sar_den : 1;
        const char* range = fmt_.color_range == kRangeFull      ? " XCOLORRANGE=FULL"
                            : fmt_.color_range == kRangeLimited ? " XCOLORRANGE=LIMITED"
                                                                : "";
        if (std::fprintf(fp_, "YUV4MPEG2 W%d H%d F%d:%d Ip A%d:%d C%s%s\n",
                         fmt_.width, fmt_.height, fmt_.fps_num, fmt_.fps_den, sar_n, sar_d,
                         y4m_colorspace_tag(fmt_.fmt, fmt_.chroma_location), range) < 0) {
            if (owns_fp_ && fp_) { std::fclose(fp_); fp_ = nullptr; }
            throw std::runtime_error("Failed to write Y4M header");
        }
    }

    ~Y4mWriter() override {
        try { finish(); } catch (...) {}
    }

    void write_frame(const PinnedHostFrame& src) override {
        if (std::fwrite("FRAME\n", 1, 6, fp_) != 6) {
            throw std::runtime_error("Failed to write Y4M frame header (broken pipe or disk full)");
        }
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(src.width[p]) * bps;
            for (int y = 0; y < src.height[p]; ++y) {
                if (std::fwrite(src.ptr[p] + y * src.stride[p], 1, row_bytes, fp_) != row_bytes) {
                    throw std::runtime_error("Failed to write Y4M frame data (broken pipe or disk full)");
                }
            }
        }
    }

    void finish() override {
        if (!fp_) return;
        FILE* f = fp_;
        fp_ = nullptr;
        // Buffered frame data may only fail to reach the disk here
        bool ok = !std::ferror(f);
        ok = std::fflush(f) == 0 && ok;
        if (owns_fp_) ok = std::fclose(f) == 0 && ok;
        if (!ok) throw std::runtime_error("Failed to finish Y4M output (broken pipe or disk full)");
    }

private:
    FILE* fp_ = nullptr;
    bool  owns_fp_ = false;
    VideoFormat fmt_;
};

#if QTGMC_HAVE_FFMPEG
// ============================================================================
// FFmpeg Reader (libavformat + libavcodec)
// ============================================================================
class FfmpegReader : public VideoReader {
public:
    // quiet: no warnings about damaged packets (a second reader of the same input reports them)
    FfmpegReader(const std::string& path, FieldOrder override_order, bool quiet = false) : quiet_(quiet) {
        try {
            if (avformat_open_input(&fmt_ctx_, path.c_str(), nullptr, nullptr) < 0) {
                throw std::runtime_error("FFmpeg failed to open input: " + path);
            }
            if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
                throw std::runtime_error("FFmpeg failed to read stream info: " + path);
            }

            const AVCodec* dec = nullptr;
            stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, &dec, 0);
            if (stream_idx_ < 0 || !dec) {
                throw std::runtime_error("No video stream found in: " + path);
            }

            AVStream* st = fmt_ctx_->streams[stream_idx_];
            dec_ctx_ = avcodec_alloc_context3(dec);
            if (!dec_ctx_) throw std::runtime_error("Failed to alloc decoder context");
            if (avcodec_parameters_to_context(dec_ctx_, st->codecpar) < 0) {
                throw std::runtime_error("Failed to copy codec params");
            }
            dec_ctx_->thread_count = 0; // auto multi-thread decode
            if (avcodec_open2(dec_ctx_, dec, nullptr) < 0) {
                throw std::runtime_error("Failed to open video decoder");
            }

            pkt_   = av_packet_alloc();
            frame_ = av_frame_alloc();
            if (!pkt_ || !frame_) throw std::runtime_error("Failed to alloc FFmpeg packet/frame");

            // Peek first frame so we have authoritative pix_fmt, color metadata, and
            // codec-level TFF/BFF flags even when container codecpar is AV_FIELD_UNKNOWN.
            has_pending_frame_ = decode_next_frame();

            AVPixelFormat av_pix = has_pending_frame_
                                       ? static_cast<AVPixelFormat>(frame_->format)
                                       : dec_ctx_->pix_fmt;
            fmt_.width  = has_pending_frame_ ? frame_->width  : dec_ctx_->width;
            fmt_.height = has_pending_frame_ ? frame_->height : dec_ctx_->height;
            fmt_.fmt    = av_to_pixel_format(av_pix);

            AVRational fr = av_guess_frame_rate(fmt_ctx_, st, nullptr);
            if (fr.num > 0 && fr.den > 0) {
                fmt_.fps_num = fr.num;
                fmt_.fps_den = fr.den;
            }

            AVRational sar = av_guess_sample_aspect_ratio(
                fmt_ctx_, st, has_pending_frame_ ? frame_ : nullptr);
            if (sar.num > 0 && sar.den > 0) {
                fmt_.sar_num = sar.num;
                fmt_.sar_den = sar.den;
            }

            // Preserve color metadata (prefer decoded frame, fall back to codecpar)
            auto pick_range = [&]() -> int {
                if (has_pending_frame_ && frame_->color_range != AVCOL_RANGE_UNSPECIFIED)
                    return static_cast<int>(frame_->color_range);
                if (dec_ctx_->color_range != AVCOL_RANGE_UNSPECIFIED)
                    return static_cast<int>(dec_ctx_->color_range);
                if (av_pix == AV_PIX_FMT_YUVJ420P || av_pix == AV_PIX_FMT_YUVJ422P ||
                    av_pix == AV_PIX_FMT_YUVJ444P)
                    return static_cast<int>(AVCOL_RANGE_JPEG);
                return static_cast<int>(AVCOL_RANGE_UNSPECIFIED);
            };
            fmt_.color_range = pick_range();
            fmt_.color_primaries = static_cast<int>(
                (has_pending_frame_ && frame_->color_primaries != AVCOL_PRI_UNSPECIFIED)
                    ? frame_->color_primaries : dec_ctx_->color_primaries);
            fmt_.color_trc = static_cast<int>(
                (has_pending_frame_ && frame_->color_trc != AVCOL_TRC_UNSPECIFIED)
                    ? frame_->color_trc : dec_ctx_->color_trc);
            fmt_.color_space = static_cast<int>(
                (has_pending_frame_ && frame_->colorspace != AVCOL_SPC_UNSPECIFIED)
                    ? frame_->colorspace : dec_ctx_->colorspace);
            fmt_.chroma_location = static_cast<int>(
                (has_pending_frame_ && frame_->chroma_location != AVCHROMA_LOC_UNSPECIFIED)
                    ? frame_->chroma_location : dec_ctx_->chroma_sample_location);

            // Detect field order: prefer decoded frame flags, fall back to codecpar display order
            if (override_order != FieldOrder::Auto) {
                fmt_.order = override_order;
            } else {
                bool frame_has_interlace = false;
                bool frame_tff = true;
                if (has_pending_frame_) {
#ifdef AV_FRAME_FLAG_INTERLACED
                    frame_has_interlace = (frame_->flags & AV_FRAME_FLAG_INTERLACED) != 0;
                    frame_tff           = (frame_->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) != 0;
#else
                    frame_has_interlace = (frame_->interlaced_frame != 0);
                    frame_tff           = (frame_->top_field_first != 0);
#endif
                }
                if (frame_has_interlace) {
                    fmt_.order = frame_tff ? FieldOrder::TFF : FieldOrder::BFF;
                } else {
                    AVFieldOrder fo = st->codecpar->field_order;
                    // Per libavcodec/defs.h: display order is the second letter:
                    //   TT / BT = top displayed first (TFF); BB / TB = bottom displayed first (BFF)
                    if (fo == AV_FIELD_BB || fo == AV_FIELD_TB) {
                        fmt_.order = FieldOrder::BFF;
                    } else {
                        fmt_.order = FieldOrder::TFF;
                    }
                }
            }

            total_frames_ = st->nb_frames > 0 ? st->nb_frames : -1;

            switch (st->codecpar->field_order) {   // the second letter is the field displayed first
                case AV_FIELD_PROGRESSIVE:       stream_tag_ = FieldTag::Progressive; break;
                case AV_FIELD_TT: case AV_FIELD_BT: stream_tag_ = FieldTag::TFF; break;
                case AV_FIELD_BB: case AV_FIELD_TB: stream_tag_ = FieldTag::BFF; break;
                default:                         break;
            }
            if (has_pending_frame_) first_pts_ = frame_->best_effort_timestamp;
            if (st->duration > 0) {
                duration_ = st->duration;
            } else if (fmt_ctx_->duration > 0) {
                duration_ = av_rescale_q(fmt_ctx_->duration, AVRational{1, AV_TIME_BASE}, st->time_base);
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~FfmpegReader() override { cleanup(); }

    const VideoFormat& format() const override { return fmt_; }
    int64_t total_frames_hint() const override { return total_frames_; }
    FieldTag frame_tag() const override { return frame_tag_; }
    FieldTag stream_tag() const override { return stream_tag_; }

    bool read_into(const HostFrameSpan& dst) override {
        last_pts_ = AV_NOPTS_VALUE;   // unknown again if this read fails
        if (has_pending_frame_) has_pending_frame_ = false;
        else if (!decode_next_frame()) return false;
#ifdef AV_FRAME_FLAG_INTERLACED
        const bool interlaced = (frame_->flags & AV_FRAME_FLAG_INTERLACED) != 0;
        const bool tff        = (frame_->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST) != 0;
#else
        const bool interlaced = frame_->interlaced_frame != 0;
        const bool tff        = frame_->top_field_first != 0;
#endif
        frame_tag_ = !interlaced ? FieldTag::Progressive : (tff ? FieldTag::TFF : FieldTag::BFF);
        last_pts_ = frame_->best_effort_timestamp;
        copy_avframe(frame_, dst);
        av_frame_unref(frame_);
        return true;
    }

    // Needs timestamps and a known duration, which raw elementary streams do not have
    int64_t seekable_frames() override {
        if (!fmt_ctx_->pb || !(fmt_ctx_->pb->seekable & AVIO_SEEKABLE_NORMAL)) return 0;
        if (first_pts_ == AV_NOPTS_VALUE || duration_ <= 0) return 0;
        if (total_frames_ > 0) return total_frames_;
        const AVRational tb = fmt_ctx_->streams[stream_idx_]->time_base;
        return av_rescale_q(duration_, tb, AVRational{fmt_.fps_den, fmt_.fps_num});
    }

    // Seeks to the keyframe before the frame's time and decodes up to it. A short way ahead is decoded through:
    // the next keyframe is rarely nearer than that.
    bool seek(int64_t n) override {
        const int64_t count = seekable_frames();
        if (n < 0 || n >= count) return false;
        const int64_t target = first_pts_ + av_rescale(duration_, n, count);
        const int64_t half_frame = duration_ / count / 2;
        // Whatever fails from here on leaves the decoder at an unknown position: the next seek must not decode ahead
        const int64_t from = std::exchange(last_pts_, AV_NOPTS_VALUE);
        if (from != AV_NOPTS_VALUE && target > from && target - from <= av_rescale(duration_, kDecodeAhead, count)) {
            try {
                if (decode_until(target - half_frame)) return true;
            } catch (const std::exception&) {
                // Damaged on the way there: the seek below may jump over it, and resets the decoder
            }
        }
        if (avformat_seek_file(fmt_ctx_, stream_idx_, INT64_MIN, target, target, 0) < 0) return false;
        avcodec_flush_buffers(dec_ctx_);
        av_packet_unref(pkt_);
        av_frame_unref(frame_);
        pkt_held_ = eof_sent_ = has_pending_frame_ = false;
        errors_in_a_row_ = read_error_ = 0;
        return decode_until(target - half_frame);
    }

private:
    static constexpr int64_t kDecodeAhead = 48;   // frames

    // Leaves the first frame at or after pts pending
    bool decode_until(int64_t pts) {
        while (has_pending_frame_ || decode_next_frame()) {
            const int64_t at = frame_->best_effort_timestamp;
            has_pending_frame_ = at == AV_NOPTS_VALUE || at >= pts;
            if (has_pending_frame_) return true;
            av_frame_unref(frame_);
        }
        return false;
    }

    void cleanup() {
        if (frame_)   av_frame_free(&frame_);
        if (pkt_)     av_packet_free(&pkt_);
        if (dec_ctx_) avcodec_free_context(&dec_ctx_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
    }

    bool decode_next_frame() {
        while (true) {
            const int ret = avcodec_receive_frame(dec_ctx_, frame_);
            if (ret == 0) {
                ++decoded_;
                errors_in_a_row_ = 0;
                return true;
            }
            if (ret == AVERROR_EOF) return end_of_stream();
            if (ret != AVERROR(EAGAIN)) {
                // Frame-threaded decoders report a damaged packet here, also while draining: keep going, the
                // good frames queued behind it are still to come
                note_corrupt(ret);
                if (++errors_in_a_row_ >= kMaxErrorsInARow) {
                    throw std::runtime_error("FFmpeg decoder does not recover from corrupt data: " + av_error(ret));
                }
                continue;
            }
            errors_in_a_row_ = 0;
            if (eof_sent_) return end_of_stream();

            while (true) {
                // A packet the decoder refused with EAGAIN is kept and sent again after the next receive
                const int r = pkt_held_ ? 0 : av_read_frame(fmt_ctx_, pkt_);
                if (r == AVERROR(EAGAIN)) {   // live input without data yet
                    av_usleep(10000);
                    continue;
                }
                if (r < 0) {
                    if (r != AVERROR_EOF) read_error_ = r;   // reported once the decoder is drained
                    const int sr = avcodec_send_packet(dec_ctx_, nullptr);
                    if (sr < 0 && sr != AVERROR_EOF) {
                        throw std::runtime_error("FFmpeg failed to flush decoder: " + av_error(sr));
                    }
                    eof_sent_ = true;
                    break;
                }
                if (pkt_->stream_index == stream_idx_) {
                    const int sr = avcodec_send_packet(dec_ctx_, pkt_);
                    pkt_held_ = (sr == AVERROR(EAGAIN));
                    if (pkt_held_) break;
                    av_packet_unref(pkt_);
                    if (sr < 0) note_corrupt(sr);
                    break;
                }
                av_packet_unref(pkt_);
            }
        }
    }

    // Everything decodable has been delivered: report what was skipped, fail if the input could not be read to its end
    bool end_of_stream() {
        if (corrupt_ > 0) {
            if (decoded_ == 0) {
                throw std::runtime_error("FFmpeg could not decode any video frame: " + av_error(corrupt_error_));
            }
            if (!quiet_) std::cerr << "[Warning] FFmpeg: skipped " << corrupt_ << " corrupt video packet(s) in total\n";
        }
        if (read_error_ != 0) throw std::runtime_error("FFmpeg read error: " + av_error(read_error_));
        return false;
    }

    // Skips a packet the decoder rejected, like ffmpeg does. AVERROR_INVALIDDATA is only the most common
    // code (ProRes also returns EINVAL, EPERM and AVERROR_PATCHWELCOME), so only running out of memory is fatal.
    void note_corrupt(int err) {
        if (err == AVERROR(ENOMEM)) throw std::runtime_error("FFmpeg decode error: " + av_error(err));
        corrupt_error_ = err;
        if (corrupt_++ == 0 && !quiet_) {
            std::cerr << "[Warning] FFmpeg: skipping corrupt video data (" << av_error(err)
                      << "); the output may be shorter than the input\n";
        }
    }

    void copy_avframe(const AVFrame* f, const HostFrameSpan& dst) {
        if (f->width != fmt_.width || f->height != fmt_.height ||
            av_to_pixel_format(static_cast<AVPixelFormat>(f->format)) != fmt_.fmt) {
            throw std::runtime_error("Mid-stream resolution or pixel format change is not supported");
        }
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(dst.width[p]) * bps;
            for (int y = 0; y < dst.height[p]; ++y) {
                std::memcpy(dst.ptr[p] + static_cast<size_t>(y) * dst.stride[p],
                            f->data[p] + static_cast<ptrdiff_t>(y) * f->linesize[p],
                            row_bytes);
            }
        }
    }

    // More than any decoder has frames in flight, so a run this long is a stuck decoder
    static constexpr int kMaxErrorsInARow = 1024;

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext*  dec_ctx_ = nullptr;
    AVPacket*        pkt_     = nullptr;
    AVFrame*         frame_   = nullptr;
    int              stream_idx_ = -1;
    bool             eof_sent_   = false;
    bool             pkt_held_   = false;   // pkt_ still has to be sent to the decoder
    int64_t          decoded_    = 0;
    int64_t          corrupt_    = 0;       // packets the decoder rejected
    int              corrupt_error_   = 0;  // error code of the last one
    int              errors_in_a_row_ = 0;  // receive errors since the decoder last made progress
    int              read_error_      = 0;  // av_read_frame error that ended the input
    bool             has_pending_frame_ = false;
    bool             quiet_        = false;
    FieldTag         frame_tag_    = FieldTag::Unknown;
    FieldTag         stream_tag_   = FieldTag::Unknown;
    int64_t          first_pts_    = AV_NOPTS_VALUE;   // stream time base, like duration_
    int64_t          last_pts_     = AV_NOPTS_VALUE;   // of the frame read last, none after an error or a seek
    int64_t          duration_     = 0;
    int64_t          total_frames_ = -1;
    VideoFormat      fmt_;
};

// ============================================================================
// FFmpeg Writer (libavformat + libavcodec)
// ============================================================================
class FfmpegWriter : public VideoWriter {
public:
    FfmpegWriter(const std::string& path, const VideoFormat& fmt,
                 const std::string& codec_name, int crf) : fmt_(fmt) {
        try {
            if (avformat_alloc_output_context2(&fmt_ctx_, nullptr, nullptr, path.c_str()) < 0 || !fmt_ctx_) {
                throw std::runtime_error("FFmpeg failed to allocate output context for: " + path);
            }

            const AVPixelFormat pix = pixel_format_to_av(fmt_.fmt);
            const AVCodec* enc = nullptr;
            if (!codec_name.empty()) {
                enc = avcodec_find_encoder_by_name(codec_name.c_str());
                if (!enc) throw std::runtime_error("FFmpeg encoder not found: " + codec_name);
                if (!encoder_supports(enc, pix)) {
                    throw std::runtime_error("FFmpeg encoder " + codec_name + " does not support " +
                                             av_get_pix_fmt_name(pix) + "; choose another --codec, e.g. ffv1");
                }
            } else {
                // First default that takes the clip's pixel format (libx264 stops at 10 bits) and that
                // the container can hold: libx264 -> ffv1 -> libx265 -> container default
                const AVCodec* candidates[] = {
                    avcodec_find_encoder_by_name("libx264"),
                    avcodec_find_encoder_by_name("ffv1"),
                    avcodec_find_encoder_by_name("libx265"),
                    avcodec_find_encoder(fmt_ctx_->oformat->video_codec),
                };
                for (const AVCodec* c : candidates) {
                    if (c && encoder_supports(c, pix) &&
                        avformat_query_codec(fmt_ctx_->oformat, c->id, FF_COMPLIANCE_NORMAL) != 0) {
                        enc = c;
                        break;
                    }
                }
                if (!enc) {
                    throw std::runtime_error(std::string("No default FFmpeg encoder supports ") +
                                             av_get_pix_fmt_name(pix) + " in this container; pass --codec "
                                             "or write to .mkv");
                }
                if (std::strcmp(enc->name, "libx264") != 0) {
                    std::cerr << "[Info] Default encoder for " << av_get_pix_fmt_name(pix) << ": " << enc->name << "\n";
                }
            }

            stream_ = avformat_new_stream(fmt_ctx_, nullptr);
            if (!stream_) throw std::runtime_error("Failed to create output video stream");

            enc_ctx_ = avcodec_alloc_context3(enc);
            if (!enc_ctx_) throw std::runtime_error("Failed to allocate encoder context");
            enc_ctx_->width     = fmt_.width;
            enc_ctx_->height    = fmt_.height;
            enc_ctx_->pix_fmt   = pix;
            enc_ctx_->time_base = AVRational{ fmt_.fps_den, fmt_.fps_num };
            enc_ctx_->framerate = AVRational{ fmt_.fps_num, fmt_.fps_den };
            if (fmt_.sar_num > 0 && fmt_.sar_den > 0) {
                enc_ctx_->sample_aspect_ratio = AVRational{ fmt_.sar_num, fmt_.sar_den };
                stream_->sample_aspect_ratio  = enc_ctx_->sample_aspect_ratio;
            }
            enc_ctx_->color_range     = static_cast<AVColorRange>(fmt_.color_range);
            enc_ctx_->color_primaries = static_cast<AVColorPrimaries>(fmt_.color_primaries);
            enc_ctx_->color_trc       = static_cast<AVColorTransferCharacteristic>(fmt_.color_trc);
            enc_ctx_->colorspace      = static_cast<AVColorSpace>(fmt_.color_space);
            enc_ctx_->chroma_sample_location = static_cast<AVChromaLocation>(fmt_.chroma_location);
            enc_ctx_->field_order     = AV_FIELD_PROGRESSIVE;
            enc_ctx_->thread_count    = 0;

            if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
                enc_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            }

            // Apply CRF / preset for x264/x265 if supported
            if (std::string(enc->name).find("264") != std::string::npos ||
                std::string(enc->name).find("265") != std::string::npos) {
                av_opt_set(enc_ctx_->priv_data, "crf", std::to_string(crf).c_str(), 0);
                av_opt_set(enc_ctx_->priv_data, "preset", "fast", 0);
            }

            const int open_rc = avcodec_open2(enc_ctx_, enc, nullptr);
            if (open_rc < 0) {
                throw std::runtime_error(std::string("Failed to open encoder ") + enc->name + " for " +
                                         av_get_pix_fmt_name(pix) + ": " + av_error(open_rc));
            }

            if (avcodec_parameters_from_context(stream_->codecpar, enc_ctx_) < 0) {
                throw std::runtime_error("Failed to copy encoder params to stream");
            }
            stream_->time_base = enc_ctx_->time_base;

            if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
                if (avio_open(&fmt_ctx_->pb, path.c_str(), AVIO_FLAG_WRITE) < 0) {
                    throw std::runtime_error("Failed to open output file: " + path);
                }
            }
            if (avformat_write_header(fmt_ctx_, nullptr) < 0) {
                throw std::runtime_error("Failed to write output header");
            }
            header_written_ = true;

            frame_ = av_frame_alloc();
            if (!frame_) throw std::runtime_error("Failed to allocate output AVFrame");
            frame_->format          = enc_ctx_->pix_fmt;
            frame_->width           = enc_ctx_->width;
            frame_->height          = enc_ctx_->height;
            frame_->color_range     = enc_ctx_->color_range;
            frame_->color_primaries = enc_ctx_->color_primaries;
            frame_->color_trc       = enc_ctx_->color_trc;
            frame_->colorspace      = enc_ctx_->colorspace;
            frame_->chroma_location = enc_ctx_->chroma_sample_location;
            if (av_frame_get_buffer(frame_, 32) < 0) {
                throw std::runtime_error("Failed to allocate output AVFrame buffer");
            }
            pkt_ = av_packet_alloc();
            if (!pkt_) throw std::runtime_error("Failed to allocate output AVPacket");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~FfmpegWriter() override {
        if (!finished_ && header_written_) {
            try { finish(); } catch (...) {}
        }
        cleanup();
    }

    void write_frame(const PinnedHostFrame& src) override {
        if (av_frame_make_writable(frame_) < 0) {
            throw std::runtime_error("Output AVFrame not writable");
        }
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(src.width[p]) * bps;
            for (int y = 0; y < src.height[p]; ++y) {
                std::memcpy(frame_->data[p] + static_cast<size_t>(y) * frame_->linesize[p],
                            src.ptr[p] + static_cast<size_t>(y) * src.stride[p],
                            row_bytes);
            }
        }
        frame_->pts      = pts_++;
        frame_->duration = 1;
        if (avcodec_send_frame(enc_ctx_, frame_) < 0) {
            throw std::runtime_error("Error sending frame to FFmpeg encoder");
        }
        drain_packets();
    }

    void finish() override {
        if (finished_) return;
        finished_ = true;
        if (!header_written_) return;
        if (avcodec_send_frame(enc_ctx_, nullptr) < 0) {
            throw std::runtime_error("Error flushing FFmpeg encoder");
        }
        drain_packets();
        const int tr = av_write_trailer(fmt_ctx_);
        if (tr < 0) throw std::runtime_error("Error writing FFmpeg output trailer: " + av_error(tr));
        if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
            const int cr = avio_closep(&fmt_ctx_->pb);
            if (cr < 0) throw std::runtime_error("Error closing FFmpeg output: " + av_error(cr));
        }
    }

private:
    void cleanup() {
        if (pkt_)     av_packet_free(&pkt_);
        if (frame_)   av_frame_free(&frame_);
        if (enc_ctx_) avcodec_free_context(&enc_ctx_);
        if (fmt_ctx_) {
            if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE) && fmt_ctx_->pb) {
                avio_closep(&fmt_ctx_->pb);
            }
            avformat_free_context(fmt_ctx_);
            fmt_ctx_ = nullptr;
        }
    }

    void drain_packets() {
        while (true) {
            int ret = avcodec_receive_packet(enc_ctx_, pkt_);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) throw std::runtime_error("Error receiving packet from FFmpeg encoder");
            if (pkt_->duration <= 0) pkt_->duration = 1;
            av_packet_rescale_ts(pkt_, enc_ctx_->time_base, stream_->time_base);
            pkt_->stream_index = stream_->index;
            int wr = av_interleaved_write_frame(fmt_ctx_, pkt_);
            av_packet_unref(pkt_);
            if (wr < 0) {
                throw std::runtime_error("Error muxing packet to FFmpeg output");
            }
        }
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext*  enc_ctx_ = nullptr;
    AVStream*        stream_  = nullptr;
    AVFrame*         frame_   = nullptr;
    AVPacket*        pkt_     = nullptr;
    int64_t          pts_     = 0;
    bool             finished_       = false;
    bool             header_written_ = false;
    VideoFormat      fmt_;
};
#else
[[noreturn]] void throw_no_ffmpeg() {
    throw std::runtime_error("qtgmc-hip was built without FFmpeg support: only .y4m files and '-' "
                             "(stdin/stdout) are supported");
}
#endif // QTGMC_HAVE_FFMPEG

// ============================================================================
// Auto-Tune input
// ============================================================================
// Random access through a VideoReader of its own
class SeekingProbe : public FrameProvider {
public:
    SeekingProbe(std::unique_ptr<VideoReader> reader, int64_t count) : reader_(std::move(reader)), count_(count) {}

    const VideoFormat& format() const override { return reader_->format(); }
    int64_t frame_count() const override { return count_; }
    bool seekable() const override { return true; }
    FieldTag stream_tag() const override { return reader_->stream_tag(); }

    std::shared_ptr<const HostFrame> read(int64_t n, FieldTag& tag) override {
        auto frame = std::make_shared<HostFrame>();
        frame->alloc(reader_->format());
        try {
            if (n != next_) {
                next_ = -1;
                if (!reader_->seek(n)) return nullptr;
            }
            next_ = -1;
            if (!reader_->read_into(frame->span)) return nullptr;
        } catch (const std::exception&) {
            return nullptr;   // damaged here: the encode reports it, the analysis goes on elsewhere
        }
        next_ = n + 1;
        tag = reader_->frame_tag();
        return frame;
    }

private:
    std::unique_ptr<VideoReader> reader_;
    int64_t count_ = 0;
    int64_t next_  = 0;   // frame the reader delivers next, -1 = unknown
};

struct BufferedFrame {
    std::shared_ptr<const HostFrame> frame;
    FieldTag tag = FieldTag::Unknown;
};

// The buffered opening frames of an input that cannot seek
class PrefixProbe : public FrameProvider {
public:
    PrefixProbe(const VideoReader& reader, std::vector<BufferedFrame> frames)
        : fmt_(reader.format()), stream_tag_(reader.stream_tag()), frames_(std::move(frames)) {}

    const VideoFormat& format() const override { return fmt_; }
    int64_t frame_count() const override { return static_cast<int64_t>(frames_.size()); }
    bool seekable() const override { return false; }
    FieldTag stream_tag() const override { return stream_tag_; }

    std::shared_ptr<const HostFrame> read(int64_t n, FieldTag& tag) override {
        if (n < 0 || n >= frame_count()) return nullptr;
        tag = frames_[static_cast<size_t>(n)].tag;
        return frames_[static_cast<size_t>(n)].frame;
    }

private:
    VideoFormat fmt_;
    FieldTag    stream_tag_;
    std::vector<BufferedFrame> frames_;
};

// Delivers buffered frames first, then continues with the live reader: no frame is lost or repeated
class ReplayReader : public VideoReader {
public:
    ReplayReader(std::unique_ptr<VideoReader> live, int max_frames) : live_(std::move(live)) {
        while (static_cast<int>(frames_.size()) < max_frames) {
            auto frame = std::make_shared<HostFrame>();
            frame->alloc(live_->format());
            try {
                ended_ = !live_->read_into(frame->span);
            } catch (const std::exception&) {
                error_ = std::current_exception();   // rethrown after the frames read before the damage
            }
            if (ended_ || error_) break;
            frames_.push_back({std::move(frame), live_->frame_tag()});
        }
    }

    const std::vector<BufferedFrame>& buffered() const { return frames_; }

    const VideoFormat& format() const override { return live_->format(); }
    int64_t total_frames_hint() const override { return live_->total_frames_hint(); }
    FieldTag frame_tag() const override { return tag_; }
    FieldTag stream_tag() const override { return live_->stream_tag(); }

    bool read_into(const HostFrameSpan& dst) override {
        if (pos_ < frames_.size()) {
            BufferedFrame f = std::move(frames_[pos_++]);   // frees the buffer frame by frame
            tag_ = f.tag;
            const HostFrameSpan& src = f.frame->span;
            for (int p = 0; p < 3; ++p) {
                for (int y = 0; y < src.height[p]; ++y) {
                    std::memcpy(dst.ptr[p] + y * dst.stride[p], src.ptr[p] + y * src.stride[p],
                                static_cast<size_t>(src.stride[p]));
                }
            }
            return true;
        }
        if (error_) std::rethrow_exception(error_);
        if (ended_ || !live_->read_into(dst)) return false;
        tag_ = live_->frame_tag();
        return true;
    }

private:
    std::unique_ptr<VideoReader> live_;
    std::vector<BufferedFrame> frames_;
    size_t             pos_   = 0;
    bool               ended_ = false;
    std::exception_ptr error_;
    FieldTag           tag_   = FieldTag::Unknown;
};

std::unique_ptr<VideoReader> open_probe_reader(const std::string& path) {
#if QTGMC_HAVE_FFMPEG
    if (!is_y4m_path(path)) return std::make_unique<FfmpegReader>(path, FieldOrder::Auto, /*quiet=*/true);
#endif
    return VideoReader::open(path);
}

} // namespace

AutoInput AutoInput::open(const std::string& path, AutoBudget budget) {
    AutoInput in;
    in.reader = VideoReader::open(path);
    if (in.reader->seekable_frames() > 0) {
        auto probe = open_probe_reader(path);
        const int64_t count = probe->seekable_frames();
        in.probe = std::make_unique<SeekingProbe>(std::move(probe), count);
        return in;
    }
    const int prefix = auto_prefix_frames(budget, in.reader->format());
    auto replay = std::make_unique<ReplayReader>(std::move(in.reader), prefix);
    in.probe = std::make_unique<PrefixProbe>(*replay, replay->buffered());
    in.reader = std::move(replay);
    return in;
}

std::unique_ptr<VideoReader> VideoReader::open(const std::string& path, FieldOrder override_order) {
    if (is_y4m_path(path)) {
        return std::make_unique<Y4mReader>(path, override_order);
    }
#if QTGMC_HAVE_FFMPEG
    return std::make_unique<FfmpegReader>(path, override_order);
#else
    throw_no_ffmpeg();
#endif
}

std::unique_ptr<VideoWriter> VideoWriter::open(const std::string& path, const VideoFormat& fmt,
                                               const std::string& codec_name, int crf) {
    if (is_y4m_path(path)) {
        return std::make_unique<Y4mWriter>(path, fmt);
    }
#if QTGMC_HAVE_FFMPEG
    return std::make_unique<FfmpegWriter>(path, fmt, codec_name, crf);
#else
    (void)codec_name;
    (void)crf;
    throw_no_ffmpeg();
#endif
}

} // namespace qtgmc
