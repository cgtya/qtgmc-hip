#include "qtgmc_gpu_api.hpp"
#include "qtgmc_arch.hpp"
#include "qtgmc_kernels.hpp"
#include <stdexcept>

namespace qtgmc {
namespace kernels {

// Exact VapourSynth QTGMC Border=True padding:
// Input.resize.Point(w, h + 8, src_top=-4, src_height=h + 8)
// Replicates row 0 into top padded rows (0..pad_y-1) and row (src_h-1) into bottom
// padded rows, anchoring the missing border parity (odd field at y=0, even field at
// y=h-1) so top/bottom lines do not oscillate between adjacent scanlines.
__device__ __forceinline__ int clamp_border_y(int dst_y, int pad_y, int src_h) {
    int sy = dst_y - pad_y;
    if (sy < 0) return 0;
    if (sy >= src_h) return src_h - 1;
    return sy;
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void unpack_u8_to_f32_kernel(const uint8_t* __restrict__ src, int src_stride,
                             float* __restrict__ dst, int dst_stride,
                             int width, int src_h, int dst_h, int pad_y) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= dst_h) return;

    int sy = (pad_y > 0 || dst_h != src_h) ? clamp_border_y(y, pad_y, src_h) : y;
    const uint8_t* srow = src + static_cast<size_t>(sy) * src_stride;
    float*         drow = dst + static_cast<size_t>(y)  * dst_stride;

    if (x4 + 4 <= width) {
        uchar4 v = reinterpret_cast<const uchar4*>(srow)[x4 >> 2];
        float4 f = make_float4(static_cast<float>(v.x), static_cast<float>(v.y),
                               static_cast<float>(v.z), static_cast<float>(v.w));
        reinterpret_cast<float4*>(drow)[x4 >> 2] = f;
    } else {
        for (int i = 0; i < 4 && (x4 + i) < width; ++i) {
            drow[x4 + i] = static_cast<float>(srow[x4 + i]);
        }
    }
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void unpack_u16_to_f32_kernel(const uint16_t* __restrict__ src, int src_stride_elems,
                              float* __restrict__ dst, int dst_stride,
                              int width, int src_h, int dst_h, int pad_y, float scale) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= dst_h) return;

    int sy = (pad_y > 0 || dst_h != src_h) ? clamp_border_y(y, pad_y, src_h) : y;
    const uint16_t* srow = src + static_cast<size_t>(sy) * src_stride_elems;
    float*          drow = dst + static_cast<size_t>(y)  * dst_stride;

    if (x4 + 4 <= width) {
        ushort4 v = reinterpret_cast<const ushort4*>(srow)[x4 >> 2];
        float4 f = make_float4(fminf(static_cast<float>(v.x) * scale, 255.0f),
                               fminf(static_cast<float>(v.y) * scale, 255.0f),
                               fminf(static_cast<float>(v.z) * scale, 255.0f),
                               fminf(static_cast<float>(v.w) * scale, 255.0f));
        reinterpret_cast<float4*>(drow)[x4 >> 2] = f;
    } else {
        for (int i = 0; i < 4 && (x4 + i) < width; ++i) {
            drow[x4 + i] = fminf(static_cast<float>(srow[x4 + i]) * scale, 255.0f);
        }
    }
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void pack_f32_to_u8_kernel(const float* __restrict__ src, int src_stride,
                           uint8_t* __restrict__ dst, int dst_stride,
                           int width, int dst_h, int pad_y) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= dst_h) return;

    const float* srow = src + static_cast<size_t>(y + pad_y) * src_stride;
    uint8_t*     drow = dst + static_cast<size_t>(y) * dst_stride;

    auto cvt = [](float v) -> uint8_t {
        return static_cast<uint8_t>(rintf(fminf(fmaxf(v, 0.0f), 255.0f)));
    };
    if (x4 + 4 <= width) {
        float4 f = reinterpret_cast<const float4*>(srow)[x4 >> 2];
        uchar4 u = make_uchar4(cvt(f.x), cvt(f.y), cvt(f.z), cvt(f.w));
        reinterpret_cast<uchar4*>(drow)[x4 >> 2] = u;
    } else {
        for (int i = 0; i < 4 && (x4 + i) < width; ++i) {
            drow[x4 + i] = cvt(srow[x4 + i]);
        }
    }
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void pack_f32_to_u16_kernel(const float* __restrict__ src, int src_stride,
                            uint16_t* __restrict__ dst, int dst_stride_elems,
                            int width, int dst_h, int pad_y, float scale, float max_val) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= dst_h) return;

    const float* srow = src + static_cast<size_t>(y + pad_y) * src_stride;
    uint16_t*    drow = dst + static_cast<size_t>(y) * dst_stride_elems;

    auto cvt = [&](float v) -> uint16_t {
        return static_cast<uint16_t>(rintf(fminf(fmaxf(v * scale, 0.0f), max_val)));
    };
    if (x4 + 4 <= width) {
        float4 f = reinterpret_cast<const float4*>(srow)[x4 >> 2];
        ushort4 u = make_ushort4(cvt(f.x), cvt(f.y), cvt(f.z), cvt(f.w));
        reinterpret_cast<ushort4*>(drow)[x4 >> 2] = u;
    } else {
        for (int i = 0; i < 4 && (x4 + i) < width; ++i) {
            drow[x4 + i] = cvt(srow[x4 + i]);
        }
    }
}

__global__ QTGMC_LAUNCH_BOUNDS_2D
void copy_plane_kernel(const float* __restrict__ src, int src_stride,
                       float* __restrict__ dst, int dst_stride,
                       int width, int height) {
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= height) return;

    const float* srow = src + static_cast<size_t>(y) * src_stride;
    float*       drow = dst + static_cast<size_t>(y) * dst_stride;

    if (x4 + 4 <= width) {
        reinterpret_cast<float4*>(drow)[x4 >> 2] = reinterpret_cast<const float4*>(srow)[x4 >> 2];
    } else {
        for (int i = 0; i < 4 && (x4 + i) < width; ++i) {
            drow[x4 + i] = srow[x4 + i];
        }
    }
}

void launch_unpack_to_float(const GpuRawFrame& src, GpuFrame& dst,
                            const VideoFormat& fmt, hipStream_t stream,
                            int pad_y_luma) {
    const int align_y = 2 << fmt.chroma_shift_y();
    if (pad_y_luma < 0 || (pad_y_luma % align_y) != 0) {
        throw std::invalid_argument("launch_unpack_to_float: pad_y_luma must preserve chroma field parity");
    }
    dim3 block(32, 8);
    int bd = fmt.bit_depth();
    for (int p = 0; p < 3; ++p) {
        int w     = dst.planes[p].width;
        int dst_h = dst.planes[p].height;
        int src_h = fmt.plane_height(p);
        int pad_y = (p == 0) ? pad_y_luma : (pad_y_luma >> fmt.chroma_shift_y());
        int w4    = (w + 3) / 4;
        dim3 grid((w4 + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
        if (bd == 8) {
            hipLaunchKernelGGL(unpack_u8_to_f32_kernel, grid, block, 0, stream,
                               src.ptr[p], src.stride[p],
                               dst.planes[p].ptr, dst.planes[p].stride,
                               w, src_h, dst_h, pad_y);
        } else {
            float scale = 255.0f / static_cast<float>((1 << bd) - 1);
            hipLaunchKernelGGL(unpack_u16_to_f32_kernel, grid, block, 0, stream,
                               reinterpret_cast<const uint16_t*>(src.ptr[p]),
                               src.stride[p] / 2,
                               dst.planes[p].ptr, dst.planes[p].stride,
                               w, src_h, dst_h, pad_y, scale);
        }
    }
}

void launch_pack_from_float(const GpuFrame& src, GpuRawFrame& dst,
                            const VideoFormat& fmt, hipStream_t stream,
                            int pad_y_luma) {
    const int align_y = 2 << fmt.chroma_shift_y();
    if (pad_y_luma < 0 || (pad_y_luma % align_y) != 0) {
        throw std::invalid_argument("launch_pack_from_float: pad_y_luma must preserve chroma field parity");
    }
    dim3 block(32, 8);
    int bd = fmt.bit_depth();
    for (int p = 0; p < 3; ++p) {
        int w     = fmt.plane_width(p);
        int dst_h = fmt.plane_height(p);
        int pad_y = (p == 0) ? pad_y_luma : (pad_y_luma >> fmt.chroma_shift_y());
        int w4    = (w + 3) / 4;
        dim3 grid((w4 + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
        if (bd == 8) {
            hipLaunchKernelGGL(pack_f32_to_u8_kernel, grid, block, 0, stream,
                               src.planes[p].ptr, src.planes[p].stride,
                               dst.ptr[p], dst.stride[p], w, dst_h, pad_y);
        } else {
            float max_val = static_cast<float>((1 << bd) - 1);
            float scale   = max_val / 255.0f;
            hipLaunchKernelGGL(pack_f32_to_u16_kernel, grid, block, 0, stream,
                               src.planes[p].ptr, src.planes[p].stride,
                               reinterpret_cast<uint16_t*>(dst.ptr[p]),
                               dst.stride[p] / 2, w, dst_h, pad_y, scale, max_val);
        }
    }
}

void launch_copy_plane(const GpuPlane& src, GpuPlane& dst, hipStream_t stream) {
    dim3 block(32, 8);
    int w4 = (src.width + 3) / 4;
    dim3 grid((w4 + block.x - 1) / block.x, (src.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(copy_plane_kernel, grid, block, 0, stream,
                       src.ptr, src.stride, dst.ptr, dst.stride, src.width, src.height);
}

} // namespace kernels
} // namespace qtgmc
