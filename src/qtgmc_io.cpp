#include "qtgmc_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

namespace qtgmc {

namespace {

bool is_y4m_path(const std::string& path) {
    if (path == "-") return true;
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".y4m") return true;
    return false;
}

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
        case AV_PIX_FMT_YUV420P16LE: return PixelFormat::YUV420P16;
        case AV_PIX_FMT_YUV422P16LE: return PixelFormat::YUV422P16;
        case AV_PIX_FMT_YUV444P16LE: return PixelFormat::YUV444P16;
        default:
            throw std::runtime_error(std::string("Unsupported input pixel format: ") +
                                     (av_get_pix_fmt_name(avfmt) ? av_get_pix_fmt_name(avfmt) : "unknown") +
                                     " (supported: yuv420p/422p/444p 8/10/16-bit)");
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
        case PixelFormat::YUV420P16: return AV_PIX_FMT_YUV420P16LE;
        case PixelFormat::YUV422P16: return AV_PIX_FMT_YUV422P16LE;
        case PixelFormat::YUV444P16: return AV_PIX_FMT_YUV444P16LE;
    }
    return AV_PIX_FMT_YUV420P;
}

const char* y4m_colorspace_tag(PixelFormat fmt) {
    switch (fmt) {
        case PixelFormat::YUV420P:   return "420mpeg2";
        case PixelFormat::YUV422P:   return "422";
        case PixelFormat::YUV444P:   return "444";
        case PixelFormat::YUV420P10: return "420p10";
        case PixelFormat::YUV422P10: return "422p10";
        case PixelFormat::YUV444P10: return "444p10";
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
    Y4mReader(const std::string& path, FieldOrder override_order) {
        if (path == "-") {
            fp_ = stdin;
            owns_fp_ = false;
        } else {
            fp_ = std::fopen(path.c_str(), "rb");
            if (!fp_) throw std::runtime_error("Cannot open Y4M input: " + path);
            owns_fp_ = true;
        }

        std::string hdr;
        int c;
        while ((c = std::fgetc(fp_)) != EOF && c != '\n') {
            hdr.push_back(static_cast<char>(c));
        }
        if (hdr.rfind("YUV4MPEG2", 0) != 0) {
            throw std::runtime_error("Invalid Y4M header in " + path);
        }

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
                    fmt_.fps_num = std::stoi(val.substr(0, colon));
                    fmt_.fps_den = std::stoi(val.substr(colon + 1));
                }
            } else if (tag == 'I') {
                if (val == "b") fmt_.order = FieldOrder::BFF;
                else            fmt_.order = FieldOrder::TFF;
            } else if (tag == 'C') {
                if (val.rfind("420p10", 0) == 0)      fmt_.fmt = PixelFormat::YUV420P10;
                else if (val.rfind("422p10", 0) == 0) fmt_.fmt = PixelFormat::YUV422P10;
                else if (val.rfind("444p10", 0) == 0) fmt_.fmt = PixelFormat::YUV444P10;
                else if (val.rfind("420p16", 0) == 0) fmt_.fmt = PixelFormat::YUV420P16;
                else if (val.rfind("422p16", 0) == 0) fmt_.fmt = PixelFormat::YUV422P16;
                else if (val.rfind("444p16", 0) == 0) fmt_.fmt = PixelFormat::YUV444P16;
                else if (val.rfind("422", 0) == 0)    fmt_.fmt = PixelFormat::YUV422P;
                else if (val.rfind("444", 0) == 0)    fmt_.fmt = PixelFormat::YUV444P;
                else                                  fmt_.fmt = PixelFormat::YUV420P;
            }
        }
        if (override_order != FieldOrder::Auto) fmt_.order = override_order;
        if (fmt_.width <= 0 || fmt_.height <= 0) {
            throw std::runtime_error("Y4M missing width/height");
        }
    }

    ~Y4mReader() override {
        if (owns_fp_ && fp_) std::fclose(fp_);
    }

    const VideoFormat& format() const override { return fmt_; }
    int64_t total_frames_hint() const override { return -1; }

    bool read_frame(PinnedHostFrame& dst) override {
        // Read "FRAME...\n"
        std::string line;
        int c;
        while ((c = std::fgetc(fp_)) != EOF && c != '\n') {
            line.push_back(static_cast<char>(c));
        }
        if (c == EOF && line.empty()) return false;
        if (line.rfind("FRAME", 0) != 0) return false;

        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(dst.width[p]) * bps;
            for (int y = 0; y < dst.height[p]; ++y) {
                if (std::fread(dst.ptr[p] + y * dst.stride[p], 1, row_bytes, fp_) != row_bytes) {
                    return false;
                }
            }
        }
        return true;
    }

private:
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
        } else {
            fp_ = std::fopen(path.c_str(), "wb");
            if (!fp_) throw std::runtime_error("Cannot open Y4M output: " + path);
            owns_fp_ = true;
        }

        std::fprintf(fp_, "YUV4MPEG2 W%d H%d F%d:%d Ip A1:1 C%s\n",
                     fmt_.width, fmt_.height, fmt_.fps_num, fmt_.fps_den,
                     y4m_colorspace_tag(fmt_.fmt));
    }

    ~Y4mWriter() override { finish(); }

    void write_frame(const PinnedHostFrame& src) override {
        std::fwrite("FRAME\n", 1, 6, fp_);
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(src.width[p]) * bps;
            for (int y = 0; y < src.height[p]; ++y) {
                std::fwrite(src.ptr[p] + y * src.stride[p], 1, row_bytes, fp_);
            }
        }
    }

    void finish() override {
        if (fp_) {
            std::fflush(fp_);
            if (owns_fp_) std::fclose(fp_);
            fp_ = nullptr;
        }
    }

private:
    FILE* fp_ = nullptr;
    bool  owns_fp_ = false;
    VideoFormat fmt_;
};

// ============================================================================
// FFmpeg Reader (libavformat + libavcodec)
// ============================================================================
class FfmpegReader : public VideoReader {
public:
    FfmpegReader(const std::string& path, FieldOrder override_order) {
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

        fmt_.width  = dec_ctx_->width;
        fmt_.height = dec_ctx_->height;
        fmt_.fmt    = av_to_pixel_format(dec_ctx_->pix_fmt);

        AVRational fr = av_guess_frame_rate(fmt_ctx_, st, nullptr);
        if (fr.num > 0 && fr.den > 0) {
            fmt_.fps_num = fr.num;
            fmt_.fps_den = fr.den;
        }

        // Detect field order from stream codecpar
        if (override_order != FieldOrder::Auto) {
            fmt_.order = override_order;
        } else {
            AVFieldOrder fo = st->codecpar->field_order;
            if (fo == AV_FIELD_BB || fo == AV_FIELD_BT) {
                fmt_.order = FieldOrder::BFF;
            } else {
                fmt_.order = FieldOrder::TFF;
            }
        }

        total_frames_ = st->nb_frames > 0 ? st->nb_frames : -1;
    }

    ~FfmpegReader() override {
        if (frame_)   av_frame_free(&frame_);
        if (pkt_)     av_packet_free(&pkt_);
        if (dec_ctx_) avcodec_free_context(&dec_ctx_);
        if (fmt_ctx_) avformat_close_input(&fmt_ctx_);
    }

    const VideoFormat& format() const override { return fmt_; }
    int64_t total_frames_hint() const override { return total_frames_; }

    bool read_frame(PinnedHostFrame& dst) override {
        while (true) {
            int ret = avcodec_receive_frame(dec_ctx_, frame_);
            if (ret == 0) {
                copy_avframe_to_pinned(frame_, dst);
                av_frame_unref(frame_);
                return true;
            }
            if (ret == AVERROR_EOF) return false;
            if (ret != AVERROR(EAGAIN)) {
                throw std::runtime_error("FFmpeg decode error");
            }

            if (eof_sent_) return false;

            while (true) {
                int r = av_read_frame(fmt_ctx_, pkt_);
                if (r < 0) {
                    avcodec_send_packet(dec_ctx_, nullptr);
                    eof_sent_ = true;
                    break;
                }
                if (pkt_->stream_index == stream_idx_) {
                    avcodec_send_packet(dec_ctx_, pkt_);
                    av_packet_unref(pkt_);
                    break;
                }
                av_packet_unref(pkt_);
            }
        }
    }

private:
    void copy_avframe_to_pinned(const AVFrame* f, PinnedHostFrame& dst) {
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(dst.width[p]) * bps;
            for (int y = 0; y < dst.height[p]; ++y) {
                std::memcpy(dst.ptr[p] + y * dst.stride[p],
                            f->data[p] + y * f->linesize[p],
                            row_bytes);
            }
        }
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext*  dec_ctx_ = nullptr;
    AVPacket*        pkt_     = nullptr;
    AVFrame*         frame_   = nullptr;
    int              stream_idx_ = -1;
    bool             eof_sent_   = false;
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
        if (avformat_alloc_output_context2(&fmt_ctx_, nullptr, nullptr, path.c_str()) < 0 || !fmt_ctx_) {
            throw std::runtime_error("FFmpeg failed to allocate output context for: " + path);
        }

        const AVCodec* enc = nullptr;
        if (!codec_name.empty()) {
            enc = avcodec_find_encoder_by_name(codec_name.c_str());
            if (!enc) throw std::runtime_error("FFmpeg encoder not found: " + codec_name);
        } else {
            // Sensible default: libx264 -> ffv1 -> mpeg4
            enc = avcodec_find_encoder_by_name("libx264");
            if (!enc) enc = avcodec_find_encoder_by_name("ffv1");
            if (!enc) enc = avcodec_find_encoder(fmt_ctx_->oformat->video_codec);
            if (!enc) throw std::runtime_error("No suitable FFmpeg video encoder found");
        }

        stream_ = avformat_new_stream(fmt_ctx_, nullptr);
        if (!stream_) throw std::runtime_error("Failed to create output video stream");

        enc_ctx_ = avcodec_alloc_context3(enc);
        enc_ctx_->width     = fmt_.width;
        enc_ctx_->height    = fmt_.height;
        enc_ctx_->pix_fmt   = pixel_format_to_av(fmt_.fmt);
        enc_ctx_->time_base = AVRational{ fmt_.fps_den, fmt_.fps_num };
        enc_ctx_->framerate = AVRational{ fmt_.fps_num, fmt_.fps_den };
        enc_ctx_->thread_count = 0;

        if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
            enc_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        }

        // Apply CRF / preset for x264/x265 if supported
        if (std::string(enc->name).find("264") != std::string::npos ||
            std::string(enc->name).find("265") != std::string::npos) {
            av_opt_set(enc_ctx_->priv_data, "crf", std::to_string(crf).c_str(), 0);
            av_opt_set(enc_ctx_->priv_data, "preset", "fast", 0);
        }

        if (avcodec_open2(enc_ctx_, enc, nullptr) < 0) {
            throw std::runtime_error(std::string("Failed to open encoder: ") + enc->name);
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

        frame_ = av_frame_alloc();
        frame_->format = enc_ctx_->pix_fmt;
        frame_->width  = enc_ctx_->width;
        frame_->height = enc_ctx_->height;
        if (av_frame_get_buffer(frame_, 32) < 0) {
            throw std::runtime_error("Failed to allocate output AVFrame buffer");
        }
        pkt_ = av_packet_alloc();
    }

    ~FfmpegWriter() override {
        if (!finished_) {
            try { finish(); } catch (...) {}
        }
        if (pkt_)     av_packet_free(&pkt_);
        if (frame_)   av_frame_free(&frame_);
        if (enc_ctx_) avcodec_free_context(&enc_ctx_);
        if (fmt_ctx_) {
            if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE) && fmt_ctx_->pb) {
                avio_closep(&fmt_ctx_->pb);
            }
            avformat_free_context(fmt_ctx_);
        }
    }

    void write_frame(const PinnedHostFrame& src) override {
        if (av_frame_make_writable(frame_) < 0) {
            throw std::runtime_error("Output AVFrame not writable");
        }
        int bps = fmt_.bytes_per_sample();
        for (int p = 0; p < 3; ++p) {
            size_t row_bytes = static_cast<size_t>(src.width[p]) * bps;
            for (int y = 0; y < src.height[p]; ++y) {
                std::memcpy(frame_->data[p] + y * frame_->linesize[p],
                            src.ptr[p] + y * src.stride[p],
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
        avcodec_send_frame(enc_ctx_, nullptr);
        drain_packets();
        av_write_trailer(fmt_ctx_);
    }

private:
    void drain_packets() {
        while (true) {
            int ret = avcodec_receive_packet(enc_ctx_, pkt_);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) throw std::runtime_error("Error receiving packet from FFmpeg encoder");
            if (pkt_->duration <= 0) pkt_->duration = 1;
            av_packet_rescale_ts(pkt_, enc_ctx_->time_base, stream_->time_base);
            pkt_->stream_index = stream_->index;
            av_interleaved_write_frame(fmt_ctx_, pkt_);
            av_packet_unref(pkt_);
        }
    }

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext*  enc_ctx_ = nullptr;
    AVStream*        stream_  = nullptr;
    AVFrame*         frame_   = nullptr;
    AVPacket*        pkt_     = nullptr;
    int64_t          pts_     = 0;
    bool             finished_ = false;
    VideoFormat      fmt_;
};

} // namespace

std::unique_ptr<VideoReader> VideoReader::open(const std::string& path, FieldOrder override_order) {
    if (is_y4m_path(path)) {
        return std::make_unique<Y4mReader>(path, override_order);
    }
    return std::make_unique<FfmpegReader>(path, override_order);
}

std::unique_ptr<VideoWriter> VideoWriter::open(const std::string& path, const VideoFormat& fmt,
                                               const std::string& codec_name, int crf) {
    if (is_y4m_path(path)) {
        return std::make_unique<Y4mWriter>(path, fmt);
    }
    return std::make_unique<FfmpegWriter>(path, fmt, codec_name, crf);
}

} // namespace qtgmc
