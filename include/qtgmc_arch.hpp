#pragma once

#include "qtgmc_gpu_api.hpp"
#include <cstdint>
#include <string>

// ============================================================================
// Architecture Detection Macros (Device Compilation)
//   Supports:
//     - All AMD RDNA generations: RDNA 1, RDNA 2, RDNA 3, and RDNA 4 (gfx12)
//     - NVIDIA CUDA GPUs (SM 6.1+ Pascal / Turing / Ampere / Ada / Hopper / Blackwell)
// ============================================================================
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || \
    defined(__gfx1250__) || defined(__gfx1251__) || defined(__gfx12_5_generic__)
    #define QTGMC_IS_RDNA4 1
#else
    #define QTGMC_IS_RDNA4 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1154__) || defined(__gfx11_generic__)
    #define QTGMC_IS_RDNA3 1
#else
    #define QTGMC_IS_RDNA3 0
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx10_3_generic__)
    #define QTGMC_IS_RDNA2 1
#else
    #define QTGMC_IS_RDNA2 0
#endif

#if defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__) || defined(__gfx1013__) || \
    defined(__gfx10_1_generic__)
    #define QTGMC_IS_RDNA1 1
#else
    #define QTGMC_IS_RDNA1 0
#endif

#if QTGMC_IS_RDNA1 || QTGMC_IS_RDNA2 || QTGMC_IS_RDNA3 || QTGMC_IS_RDNA4
    #define QTGMC_IS_RDNA 1
#else
    #define QTGMC_IS_RDNA 0
#endif

#if defined(__CUDA_ARCH__)
    #define QTGMC_IS_CUDA 1
#else
    #define QTGMC_IS_CUDA 0
#endif

// Launch bounds hints per architecture family
#if QTGMC_IS_RDNA4
    #define QTGMC_LAUNCH_BOUNDS_2D __launch_bounds__(256, 4)
    #define QTGMC_LAUNCH_BOUNDS_ME __launch_bounds__(128, 8)
#elif QTGMC_IS_RDNA3 || QTGMC_IS_RDNA2 || QTGMC_IS_RDNA1 || QTGMC_IS_CUDA
    #define QTGMC_LAUNCH_BOUNDS_2D __launch_bounds__(256, 2)
    #define QTGMC_LAUNCH_BOUNDS_ME __launch_bounds__(128, 4)
#else
    #define QTGMC_LAUNCH_BOUNDS_2D __launch_bounds__(256)
    #define QTGMC_LAUNCH_BOUNDS_ME __launch_bounds__(128)
#endif

namespace qtgmc {
namespace arch {

#if defined(__HIPCC__) || defined(__CUDACC__)

#if QTGMC_IS_RDNA
template<int Ctrl>
__device__ __forceinline__ float dpp_f32(float x) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), Ctrl, 0xf, 0xf, true));
}
#endif

// Portable Wave32 / Warp32 XOR shuffle (uses masked __shfl_xor_sync on CUDA / HIP-NVIDIA)
template<typename T>
__device__ __forceinline__ T wave32_shfl_xor(T v, int lane_mask) {
#if defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_NVIDIA__) || defined(QTGMC_BACKEND_CUDA)
    return __shfl_xor_sync(0xFFFFFFFFu, v, lane_mask, 32);
#else
    return __shfl_xor(v, lane_mask, 32);
#endif
}

// ============================================================================
// Zero-LDS 6-Instruction Wave32 Butterfly Sum (DPP16 + v_permlanex16_b32 on RDNA 1..4)
// Uses native __shfl_xor_sync on NVIDIA CUDA and __shfl_xor on CDNA/Wave64.
// ============================================================================
__device__ __forceinline__ uint32_t wave32_sum_u32(uint32_t v) {
#if QTGMC_IS_RDNA
    v += __builtin_amdgcn_mov_dpp(v, 0xB1,  0xf, 0xf, true); // xor 1: quad_perm[1,0,3,2]
    v += __builtin_amdgcn_mov_dpp(v, 0x4E,  0xf, 0xf, true); // xor 2: quad_perm[2,3,0,1]
    v += __builtin_amdgcn_mov_dpp(v, 0x141, 0xf, 0xf, true); // xor 4: row_half_mirror
    v += __builtin_amdgcn_mov_dpp(v, 0x140, 0xf, 0xf, true); // xor 8: row_mirror
    v += __builtin_amdgcn_permlanex16(0, v, 0, 0, false, true); // xor 16: swap 0..15 <-> 16..31
    return v;
#else
    v += wave32_shfl_xor(v, 16);
    v += wave32_shfl_xor(v, 8);
    v += wave32_shfl_xor(v, 4);
    v += wave32_shfl_xor(v, 2);
    v += wave32_shfl_xor(v, 1);
    return v;
#endif
}

__device__ __forceinline__ float wave32_sum_f32(float v) {
#if QTGMC_IS_RDNA
    v += dpp_f32<0xB1>(v);
    v += dpp_f32<0x4E>(v);
    v += dpp_f32<0x141>(v);
    v += dpp_f32<0x140>(v);
    uint32_t u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_permlanex16(0, u, 0, 0, false, true));
    return v;
#else
    v += wave32_shfl_xor(v, 16);
    v += wave32_shfl_xor(v, 8);
    v += wave32_shfl_xor(v, 4);
    v += wave32_shfl_xor(v, 2);
    v += wave32_shfl_xor(v, 1);
    return v;
#endif
}

// Hardware 4x uint8 packed SAD-accumulate:
//   - AMD RDNA 1..4 : single v_sad_u8 instruction
//   - NVIDIA SM 6.1+: hardware __vabsdiffu4 + unsigned DP4A (__dp4a)
//   - Fallback      : portable scalar byte SAD
__device__ __forceinline__ uint32_t hw_sad_u8(uint32_t a, uint32_t b, uint32_t acc) {
#if QTGMC_IS_RDNA
    return __builtin_amdgcn_sad_u8(a, b, acc);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(__vabsdiffu4(a, b), 0x01010101u, acc);
#else
    uint32_t d0 = static_cast<uint32_t>(abs(static_cast<int>(a & 0xFFu) - static_cast<int>(b & 0xFFu)));
    uint32_t d1 = static_cast<uint32_t>(abs(static_cast<int>((a >> 8) & 0xFFu) - static_cast<int>((b >> 8) & 0xFFu)));
    uint32_t d2 = static_cast<uint32_t>(abs(static_cast<int>((a >> 16) & 0xFFu) - static_cast<int>((b >> 16) & 0xFFu)));
    uint32_t d3 = static_cast<uint32_t>(abs(static_cast<int>((a >> 24) & 0xFFu) - static_cast<int>((b >> 24) & 0xFFu)));
    return acc + d0 + d1 + d2 + d3;
#endif
}

// Hardware byte-shift alignment from two adjacent 32-bit words:
//   - AMD RDNA 1..4 : v_alignbyte_b32
//   - NVIDIA CUDA   : hardware funnel shift __funnelshift_r (SHF.R)
__device__ __forceinline__ uint32_t hw_alignbyte(uint32_t hi, uint32_t lo, uint32_t byte_off) {
#if QTGMC_IS_RDNA
    return __builtin_amdgcn_alignbyte(hi, lo, byte_off);
#elif defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, byte_off * 8u);
#else
    if (byte_off == 0) return lo;
    return (lo >> (byte_off * 8)) | (hi << ((4 - byte_off) * 8));
#endif
}

// Pack 4 floats [0,255] into 1 uint32_t (4x uint8)
__device__ __forceinline__ uint32_t pack_4x_f32_to_u8(float p0, float p1, float p2, float p3) {
    uint32_t b0 = static_cast<uint32_t>(fminf(fmaxf(p0, 0.0f), 255.0f) + 0.5f);
    uint32_t b1 = static_cast<uint32_t>(fminf(fmaxf(p1, 0.0f), 255.0f) + 0.5f);
    uint32_t b2 = static_cast<uint32_t>(fminf(fmaxf(p2, 0.0f), 255.0f) + 0.5f);
    uint32_t b3 = static_cast<uint32_t>(fminf(fmaxf(p3, 0.0f), 255.0f) + 0.5f);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

#endif // __HIPCC__ || __CUDACC__

// Host-side RDNA 4 check (used to size dynamic LDS cleanly across AMD & NVIDIA)
inline bool is_rdna4_device(const hipDeviceProp_t& prop) {
#if defined(QTGMC_BACKEND_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
    (void)prop;
    return false;
#else
    return (prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
            prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
            prop.gcnArchName[4] == '2');
#endif
}

// Host-side human-readable GPU architecture label
inline std::string format_gpu_arch(const hipDeviceProp_t& prop) {
#if defined(QTGMC_BACKEND_CUDA) || defined(__HIP_PLATFORM_NVIDIA__)
    const int sm = prop.major * 10 + prop.minor;
    const char* fam = "NVIDIA CUDA";
    if (sm >= 120)      fam = "NVIDIA Blackwell [DP4A + SHF.R + Warp32]";
    else if (sm >= 100) fam = "NVIDIA Blackwell [DP4A + SHF.R + Warp32]";
    else if (sm >= 90)  fam = "NVIDIA Hopper [DP4A + SHF.R + Warp32]";
    else if (sm == 89)  fam = "NVIDIA Ada Lovelace [DP4A + SHF.R + Warp32]";
    else if (sm >= 80)  fam = "NVIDIA Ampere [DP4A + SHF.R + Warp32]";
    else if (sm >= 75)  fam = "NVIDIA Turing [DP4A + SHF.R + Warp32]";
    else if (sm >= 70)  fam = "NVIDIA Volta [DP4A + SHF.R + Warp32]";
    else if (sm >= 61)  fam = "NVIDIA Pascal [DP4A + SHF.R + Warp32]";
    return "sm_" + std::to_string(sm) + " / " + fam;
#else
    const char* g = prop.gcnArchName;
    const char* fam = "Generic HIP";
    if (g && g[0] == 'g' && g[1] == 'f' && g[2] == 'x') {
        if (g[3] == '1' && g[4] == '2') fam = "RDNA 4 [native gfx12 optimized: dual-cand v_sad_u8 + FP16-LDS + DPP]";
        else if (g[3] == '1' && g[4] == '1') fam = "RDNA 3 [v_sad_u8 + DPP]";
        else if (g[3] == '1' && g[4] == '0') fam = (g[5] == '3') ? "RDNA 2 [v_sad_u8 + DPP]" : "RDNA 1 [v_sad_u8 + DPP]";
        else if (g[3] == '9') fam = "CDNA / GCN [portable Wave64]";
    }
    return std::string(g ? g : "unknown") + " / " + fam;
#endif
}

} // namespace arch
} // namespace qtgmc
