#include "qtgmc_gpu_api.hpp"
#include "qtgmc_kernels.hpp"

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

__global__ void unpack_u8_to_f32_kernel(const uint8_t* __restrict__ src, int src_stride,
                                        float* __restrict__ dst, int dst_stride,
                                        int width, int src_h, int dst_h, int pad_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= dst_h) return;
    int sy = (pad_y > 0) ? clamp_border_y(y, pad_y, src_h) : y;
    dst[y * dst_stride + x] = static_cast<float>(src[sy * src_stride + x]);
}

__global__ void unpack_u16_to_f32_kernel(const uint16_t* __restrict__ src, int src_stride_elems,
                                         float* __restrict__ dst, int dst_stride,
                                         int width, int src_h, int dst_h, int pad_y, float scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= dst_h) return;
    int sy = (pad_y > 0) ? clamp_border_y(y, pad_y, src_h) : y;
    dst[y * dst_stride + x] = static_cast<float>(src[sy * src_stride_elems + x]) * scale;
}

__global__ void pack_f32_to_u8_kernel(const float* __restrict__ src, int src_stride,
                                      uint8_t* __restrict__ dst, int dst_stride,
                                      int width, int dst_h, int pad_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= dst_h) return;
    float v = fminf(fmaxf(src[(y + pad_y) * src_stride + x], 0.0f), 255.0f);
    dst[y * dst_stride + x] = static_cast<uint8_t>(rintf(v));
}

__global__ void pack_f32_to_u16_kernel(const float* __restrict__ src, int src_stride,
                                       uint16_t* __restrict__ dst, int dst_stride_elems,
                                       int width, int dst_h, int pad_y, float scale, float max_val) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= dst_h) return;
    float v = fminf(fmaxf(src[(y + pad_y) * src_stride + x] * scale, 0.0f), max_val);
    dst[y * dst_stride_elems + x] = static_cast<uint16_t>(rintf(v));
}

__global__ void copy_plane_kernel(const float* __restrict__ src, int src_stride,
                                  float* __restrict__ dst, int dst_stride,
                                  int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    dst[y * dst_stride + x] = src[y * src_stride + x];
}

void launch_unpack_to_float(const GpuRawFrame& src, GpuFrame& dst,
                            const VideoFormat& fmt, hipStream_t stream,
                            int pad_y_luma) {
    dim3 block(32, 8);
    int bd = fmt.bit_depth();
    for (int p = 0; p < 3; ++p) {
        int w     = dst.planes[p].width;
        int dst_h = dst.planes[p].height;
        int src_h = fmt.plane_height(p);
        int pad_y = (p == 0) ? pad_y_luma : (pad_y_luma >> fmt.chroma_shift_y());
        dim3 grid((w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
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
    dim3 block(32, 8);
    int bd = fmt.bit_depth();
    for (int p = 0; p < 3; ++p) {
        int w     = fmt.plane_width(p);
        int dst_h = fmt.plane_height(p);
        int pad_y = (p == 0) ? pad_y_luma : (pad_y_luma >> fmt.chroma_shift_y());
        dim3 grid((w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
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
    dim3 grid((src.width + block.x - 1) / block.x, (src.height + block.y - 1) / block.y);
    hipLaunchKernelGGL(copy_plane_kernel, grid, block, 0, stream,
                       src.ptr, src.stride, dst.ptr, dst.stride, src.width, src.height);
}

} // namespace kernels
} // namespace qtgmc
