#pragma once

// ============================================================================
// Portable GPU Runtime Header (ROCm/HIP for AMD + Native CUDA for NVIDIA)
//   - ROCm backend (default): uses <hip/hip_runtime.h> & <hip/hip_fp16.h>
//   - CUDA backend (-DQTGMC_BACKEND=CUDA): uses <cuda_runtime.h> & <cuda_fp16.h>
//     directly with zero ROCm dependency on NVIDIA systems.
// ============================================================================

#if defined(QTGMC_BACKEND_CUDA)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

using hipError_t      = cudaError_t;
using hipStream_t     = cudaStream_t;
using hipEvent_t      = cudaEvent_t;
using hipDeviceProp_t = cudaDeviceProp;
using hipMemcpyKind   = cudaMemcpyKind;

constexpr hipError_t    hipSuccess              = cudaSuccess;
constexpr hipMemcpyKind hipMemcpyHostToDevice   = cudaMemcpyHostToDevice;
constexpr hipMemcpyKind hipMemcpyDeviceToHost   = cudaMemcpyDeviceToHost;
constexpr hipMemcpyKind hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;

constexpr unsigned int hipStreamNonBlocking  = cudaStreamNonBlocking;
constexpr unsigned int hipEventDisableTiming = cudaEventDisableTiming;
constexpr unsigned int hipHostMallocDefault  = cudaHostAllocDefault;

inline const char* hipGetErrorString(hipError_t err) {
    return cudaGetErrorString(err);
}
inline hipError_t hipSetDevice(int dev) {
    return cudaSetDevice(dev);
}
inline hipError_t hipGetDevice(int* dev) {
    return cudaGetDevice(dev);
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int dev) {
    return cudaGetDeviceProperties(prop, dev);
}
template <typename T>
inline hipError_t hipMalloc(T** ptr, size_t size) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), size);
}
inline hipError_t hipFree(void* ptr) {
    return cudaFree(ptr);
}
template <typename T>
inline hipError_t hipHostMalloc(T** ptr, size_t size, unsigned int flags = hipHostMallocDefault) {
    return cudaHostAlloc(reinterpret_cast<void**>(ptr), size, flags);
}
inline hipError_t hipHostFree(void* ptr) {
    return cudaFreeHost(ptr);
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind) {
    return cudaMemcpy(dst, src, count, kind);
}
inline hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                   size_t width, size_t height, hipMemcpyKind kind,
                                   hipStream_t stream = nullptr) {
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
}
inline hipError_t hipMemsetAsync(void* dst, int value, size_t count,
                                 hipStream_t stream = nullptr) {
    return cudaMemsetAsync(dst, value, count, stream);
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) {
    return cudaStreamCreateWithFlags(stream, flags);
}
inline hipError_t hipStreamDestroy(hipStream_t stream) {
    return cudaStreamDestroy(stream);
}
inline hipError_t hipStreamSynchronize(hipStream_t stream) {
    return cudaStreamSynchronize(stream);
}
inline hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int flags) {
    return cudaStreamWaitEvent(stream, event, flags);
}
inline hipError_t hipEventCreate(hipEvent_t* event) {
    return cudaEventCreate(event);
}
inline hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int flags) {
    return cudaEventCreateWithFlags(event, flags);
}
inline hipError_t hipEventDestroy(hipEvent_t event) {
    return cudaEventDestroy(event);
}
inline hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream = nullptr) {
    return cudaEventRecord(event, stream);
}
inline hipError_t hipEventSynchronize(hipEvent_t event) {
    return cudaEventSynchronize(event);
}
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    return cudaEventElapsedTime(ms, start, stop);
}
inline hipError_t hipGetLastError() {
    return cudaGetLastError();
}

#define QTGMC_MEMCPY_FROM_SYMBOL(dst, sym, sz) cudaMemcpyFromSymbol((dst), (sym), (sz))

#ifndef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)
#endif

#else // ROCm / HIP (AMD or HIP-on-NVIDIA)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define QTGMC_MEMCPY_FROM_SYMBOL(dst, sym, sz) hipMemcpyFromSymbol((dst), HIP_SYMBOL(sym), (sz))

#endif
