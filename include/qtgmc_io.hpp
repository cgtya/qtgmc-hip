#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "qtgmc_config.hpp"
#include "qtgmc_gpu_types.hpp"

namespace qtgmc {

// Unified video input reader: supports FFmpeg (any container/codec) and Y4M (file or stdin "-")
class VideoReader {
public:
    virtual ~VideoReader() = default;
    virtual const VideoFormat& format() const = 0;
    virtual int64_t total_frames_hint() const = 0;
    virtual bool read_frame(PinnedHostFrame& dst) = 0;

    static std::unique_ptr<VideoReader> open(const std::string& path,
                                             FieldOrder override_order = FieldOrder::Auto);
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
