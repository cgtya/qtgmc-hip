# qtgmc-hip — Standalone ROCm/HIP GPU Deinterlacer

High-performance, standalone ROCm/HIP C++ reimplementation of the **QTGMC** motion-compensated deinterlacing pipeline, engineered for modern AMD GPUs (tested on Radeon RX 9070 XT / RDNA 4 `gfx1201`, ROCm 7.x).

## Highlights

- **100% VRAM-Resident 4-Stage Sliding-Window Ring Buffer:** Every frame stays in GPU memory across `Bob/EDI → Prefilter/Pyramid → Motion Estimation → TR1/Post → TR2/Final`; zero per-filter PCIe round-trips.
- **Overlapped Async DMA:** Dedicated HIP transfer stream (`transfer_stream_`) + double-buffered pinned host memory overlaps H2D/D2H transfers with GPU compute.
- **Wavefront-32 Hierarchical GPU Motion Estimation:** 4-level Gaussian pyramid coarse-to-fine search, register-cached reference blocks, parallel Red-Black checkerboard spatial regularization, LDS-tiled HPEL/QPEL subpixel refinement, optional chroma SAD, and zero-sync device-side scene-change detection (`ThSCD1`/`ThSCD2`).
- **Modernized 32-bit Float Internal Pipeline:** Native support for `yuv420p`, `yuv422p`, `yuv444p` in **8-bit, 10-bit, and 16-bit**.
- **All 11 Standard QTGMC Presets:** `Placebo`, `VerySlow`, `Slower` (default), `Slow`, `Medium`, `Fast`, `Faster`, `VeryFast`, `SuperFast`, `UltraFast`, `Draft`.
- **Multiple Spatial Interpolators (`--edi`):**
  - `EDI` (default): Built-in GPU Multi-Angle Edge-Directed Cubic interpolator (29 half-pixel angles, 4-row coherence, zero external weight files required).
  - `NNEDI3`: Native HIP NNEDI3 neural network kernel when `--nnedi3-weights /path/to/nnedi3_weights.bin` is provided.
  - `BWDIF`: Authentic 4-field Bob Weaver Deinterlacing Filter on GPU.
  - `Yadif`: 4-field spatial-temporal Yadif (+ `RepYadif` on `UltraFast`).
  - `Bob`: Exact field-aligned Catmull-Rom Bob (`sh_Bob(0, 0.5)`).
- **GPU Noise Processing (`--ez-denoise`, `--ez-keep-grain`, `--denoiser`):**
  - `fft3d` & `dfttest`: Zero-atomic fused LDS `16×16×T` 3D-FFT / 3D-DFT Wiener filter (`T = 1, 3, 5`) with exact raised-cosine 50% overlap partition of unity.
  - `nlmeans`: GPU 3D spatiotemporal Non-Local Means (`KNLMeansCL` equivalent).
  - Full QTGMC noise bypass/grain workflow: `--denoise-mc` (motion-compensated temporal denoising), `--chroma-noise`, `--grain-restore`, `--noise-restore`, `--stabilize-noise`, `--show-noise`.
- **M_QTGMC Shared-Pyramid Multi-Pass ME Fusion (`--me-fusion`, `--fusion-mode`):**
  - Computes `Bob`, `EDI/NNEDI3`, `TR0/Rep0`, denoising, and search pyramids (`PP` & `NoPP`) **once per field** and shares them across `2×` (`low`), `4×` (`medium` = `M_QTGMC`), or `8×` (`high` = `M_QTGMC_high`) motion-estimation branches (`bs=8`/`bs=16` × `PP`/`NoPP` × `TrueMotion`).
  - Single-pass GPU pixel fusion supporting `mostdiff` (`M_QTGMC smode=0`), `median` (`M_QTGMC smode=1`), and `adaptive` (outlier-rejected consensus).
- **Direct FFmpeg & Y4M Pipe I/O:** Reads/writes `.mkv`, `.mp4`, `.mov`, `.ts`, `.m2ts`, `.mpg`, `.y4m`, or stdin/stdout (`-`) directly.

## Build (All-RDNA Fat Binary + RDNA 4 Native)

By default, CMake builds a single fat binary supporting **all RDNA 1 / 2 / 3 / 4 GPUs** (`gfx10-1-generic`, `gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`) plus explicit `gfx1201` (RX 9070 / 9070 XT) native scheduling:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(For faster single-GPU local builds, override with `-DCMAKE_HIP_ARCHITECTURES=gfx1201` or your GPU's target ISA.)*

## Usage

```bash
# Default (Preset=Slower, double-rate 50p/59.94p output)
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p60.mkv

# High-detail archival output with SourceMatch + lossless FFV1
./build/qtgmc-hip -i input_1080i.ts -o output.mkv --preset Slow --source-match 1 --codec ffv1

# Same-rate deinterlacing (e.g. 29.97i -> 29.97p)
./build/qtgmc-hip -i input.mp4 -o output.mp4 --preset Medium --fps-divisor 2

# Pipe 10-bit Y4M directly to x265 / SVT-AV1 / ffmpeg
ffmpeg -i input.mkv -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
  | ./build/qtgmc-hip -i - -o - --preset Slower \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx265 -crf 18 output_10bit.mkv

# Use true NNEDI3 weights
./build/qtgmc-hip -i input.mkv -o output.mkv --preset Slower --nnedi3-weights /path/to/nnedi3_weights.bin

# GPU Noise Reduction (EZDenoise with 3D-FFT / DFTTest MC / 3D NLMeans)
./build/qtgmc-hip -i noisy_vhs.mkv -o clean.mkv --preset Slower --ez-denoise 3.0 --denoiser nlmeans --chroma-noise
./build/qtgmc-hip -i noisy_tv.ts  -o clean.mkv --preset Slower --ez-denoise 2.5 --noise-preset Slow
./build/qtgmc-hip -i film_1080i.mkv -o film_60p.mkv --preset Slower --ez-keep-grain 0.8 --noise-preset Slow

# M_QTGMC Multi-Pass ME Fusion (shared EDI & pyramids on GPU)
./build/qtgmc-hip -i input.mkv -o output.mkv --preset Slower --me-fusion medium --fusion-mode median
./build/qtgmc-hip -i input.mkv -o output.mkv --preset Slower --me-fusion high --fusion-mode mostdiff

# Combined M_QTGMC 4x ME Fusion + GPU 3D-FFT Denoising + Profiler
./build/qtgmc-hip --benchmark --profile --preset Slower --me-fusion medium --ez-denoise 2.5 --bench-size 1920x1080
```
