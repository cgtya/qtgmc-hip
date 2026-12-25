#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "qtgmc_autotune.hpp"
#include "qtgmc_config.hpp"
#include "qtgmc_gpu_types.hpp"

namespace qtgmc {

// Unified video input reader: supports FFmpeg (any container/codec) and Y4M (file or stdin "-")
class VideoReader {
public:
    virtual ~VideoReader() = default;
    virtual const VideoFormat& format() const = 0;
    virtual int64_t total_frames_hint() const = 0;
    bool read_frame(PinnedHostFrame& dst) { return read_into(dst.as_span()); }
    virtual bool read_into(const HostFrameSpan& dst) = 0;

    // Random access for the source analysis: the number of frames seek() can reach, 0 = the input cannot
    // seek (pipe, no timestamps, ...). Asking does not move the read position.
    virtual int64_t seekable_frames() { return 0; }
    // The next read_into() delivers frame n (FFmpeg: found by its timestamp). false: no such frame.
    virtual bool seek(int64_t /*n*/) { return false; }
    // Field structure declared by the last frame read, and by the stream as a whole
    virtual FieldTag frame_tag() const { return stream_tag(); }
    virtual FieldTag stream_tag() const { return FieldTag::Unknown; }

    static std::unique_ptr<VideoReader> open(const std::string& path,
                                             FieldOrder override_order = FieldOrder::Auto);
};

// An input opened for Auto-Tune. The probe reads through its own VideoReader when the input can seek;
// otherwise it sees the opening frames, which `reader` has buffered and delivers again in order.
struct AutoInput {
    std::unique_ptr<VideoReader>   reader;   // the whole input from its first frame, for the encode
    std::unique_ptr<FrameProvider> probe;    // for auto_tune()

    static AutoInput open(const std::string& path, AutoBudget budget);
};

// Unified video output writer: supports Y4M (file or stdout "-") and FFmpeg encoded containers
class VideoWriter {
public:
    virtual ~VideoWriter() = default;
    virtual void write_frame(const PinnedHostFrame& src) = 0;
    virtual void finish() = 0;

    static std::unique_ptr<VideoWriter> open(const std::string& path,
                                             const VideoFormat& fmt,
                                             const std::string& codec_name = "",
                                             int crf = 16);
};

} // namespace qtgmc
