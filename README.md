# qtgmc-hip — Standalone GPU Deinterlacer (AMD ROCm/HIP & NVIDIA CUDA)

High-performance, standalone GPU C++ reimplementation of the **QTGMC** motion-compensated deinterlacing pipeline, supporting both **AMD ROCm/HIP** (RDNA 1–4, tested on Radeon RX 9070 XT / `gfx1201`) and **NVIDIA CUDA** (SM 7.5+ Turing through Blackwell).

## Highlights

- **100% VRAM-Resident Sliding-Window Ring Buffer:** Every frame stays in GPU memory across `Bob/EDI → Prefilter/Pyramid → Motion Estimation → TR1/Post → TR2/Final`; zero per-filter PCIe round-trips.
- **Overlapped Async DMA:** Dedicated transfer stream (`transfer_stream_`) + double-buffered pinned host memory overlaps H2D and D2H transfers with GPU compute.
- **Wavefront-32 / Warp-32 Hierarchical GPU Motion Estimation:** 4-level Gaussian pyramid coarse-to-fine search, register-cached reference blocks, in-place Red-Black checkerboard spatial regularization, LDS-tiled HPEL/QPEL subpixel refinement, optional `RefineMotion` (`--refine-motion`) half-block recalculation, optional chroma SAD, and zero-sync device-side scene-change detection (`ThSCD1`/`ThSCD2`).
- **Modernized 32-bit Float Internal Pipeline:** Native support for `yuv420p`, `yuv422p`, `yuv444p` in **8-bit, 10-bit, and 16-bit**, preserving color range/primaries/transfer/matrix and SAR metadata.
- **All 11 Standard QTGMC Presets:** `Placebo`, `VerySlow`, `Slower` (default), `Slow`, `Medium`, `Fast`, `Faster`, `VeryFast`, `SuperFast`, `UltraFast`, `Draft`.
- **Multiple Spatial Interpolators (`--edi`):**
  - `NNEDI3` (default when `nnedi3_weights.bin` is found): Native GPU NNEDI3 neural network kernel (`znedi3`-accurate prescreener + predictor).
  - `BWDIF+NNEDI3` / `BWDIF+EDI`: Hybrid 4-field BWDIF with GPU NNEDI3/EDI spatial fallback (`cqtgmc.py` style).
  - `EDI`: Built-in GPU Structure-Tensor Multi-Angle Edge-Directed Cubic interpolator (zero external weight files required).
  - `BWDIF`: Authentic 4-field Bob Weaver Deinterlacing Filter on GPU.
  - `Yadif`: 4-field spatial-temporal Yadif, mode 3 (no spatial interlacing check).
  - `RepYadif` (`UltraFast` default): Yadif mode 3 + luma-only `Repair(…, 2, 0)` against the Bob clip (a distinct mode, not an alias of `Yadif`; chroma is left untouched).
  - `Bob`: Exact field-aligned Catmull-Rom Bob (`sh_Bob(0, 0.5)`).
- **GPU Noise Processing (`--ez-denoise`, `--ez-keep-grain`, `--denoiser`):**
  - `fft3d` & `dfttest`: Zero-atomic fused LDS `16×16×T` 3D-FFT / 3D-DFT Wiener filter (`T = 1, 3, 5`) with precomputed twiddles and exact raised-cosine 50% overlap partition of unity.
  - `nlmeans`: LDS-tiled GPU 3D spatiotemporal Non-Local Means (`KNLMeansCL` equivalent).
  - Full QTGMC noise bypass/grain workflow: `--denoise-mc` (motion-compensated temporal denoising), `--chroma-noise`, `--grain-restore`, `--noise-restore`, `--stabilize-noise`, `--show-noise`.
- **M_QTGMC Shared-Pyramid Multi-Pass ME Fusion (`--me-fusion`, `--fusion-mode`):**
  - Computes `Bob`, `EDI/NNEDI3`, `TR0/Rep0`, denoising, and search pyramids (`PP` & `NoPP`) **once per field** and shares them across `2×` (`low`), `4×` (`medium` = `M_QTGMC`), or `8×` (`high` = `M_QTGMC_high`) motion-estimation branches (`bs=8`/`bs=16` × `PP`/`NoPP` × `TrueMotion`).
  - Single-pass GPU pixel fusion supporting `mostdiff` (`M_QTGMC smode=0`), `median` (`M_QTGMC smode=1`), and `adaptive` (outlier-rejected consensus).
- **Full QTGMC `SourceMatch` 1/2/3 Parity (`--source-match`):**
  - `SM1`: basic match — `errorAdjust1` (`match1Update`) is applied first, then `match1Edi` (`MatchEdi`, the user's / preset's EDI + NNEDI3 settings) is temporally smoothed by a `MatchTR1 = TR1` binomial MDegrain over the **neighbors' own `match1Edi`** (`O-1`). With `TR1 = 0`, `match1Update = Source` (no error adjustment).
  - `SM2`: refined match (`O-2`) — `+128`-centered `match2Diff = MakeDiff(Source, match2Clip)` → `MatchEdi2` → `MatchTR2` MDegrain (`match2`), added back onto the sharpened basic match (`AddDiff(match1Shp, …)`). `SM3` inserts `errorAdjust2` (`match3Update` extrapolation of `match2Edi` vs `match2`) + a second `MatchTR2` MDegrain (`match3`). `MatchTR2 = 0` takes the direct `match2Edi` shortcut.
  - `MatchPreset` (default: 3 steps faster than `--preset`) / `MatchPreset2` (2 steps faster than `MatchPreset`) swap NNEDI3 size/neurons, `EdiQual` and `EdiMode` as in QTGMC: the main interpolation runs at `MatchPreset`, the user's `--edi`/NNEDI3 settings drive the basic match.
  - Each stage owns a small field sub-ring (`L + L + 2` frames, allocated only when active), so `SourceMatch=0` costs **zero** extra VRAM or time (`[Ring] ... sm=0/0/0` in `--benchmark`).
  - Design decisions: **`D1`** `+128`-centered differences (exact AVS 8-bit `mt_makediff`/`mt_adddiff` equivalent); **`D2`** 4-field modes have no single-frame form, so `MatchEdi`/`MatchEdi2` use a spatial fallback (`BWDIF+NNEDI3` → `NNEDI3`, other 4-field modes → `EDI`); **`D3`** `--me-fusion` cannot be combined with `--source-match >= 1` (rejected with a clear `[Error]`).
  - Flags: `--match-preset <Placebo..UltraFast>`, `--match-preset2 <Placebo..UltraFast>`, `--match-edi <mode>`, `--match-edi2 <mode>`, `--match-tr2 <0..2>` (default `1`), `--match-enhance <float>`; the resolved values are printed in the `[Config]` line (`| SM: MatchTR2=… MatchEdi=… MatchEdi2=… MP=…/…`).
  - Rejected: `--preset Draft` + `SourceMatch`, and a `--match-preset` slower than `--preset` (as in QTGMC; `MatchPreset2` only has to be `Placebo..UltraFast`). A preset-default `MatchEdi2=NNEDI3` without `nnedi3_weights.bin` falls back to `EDI` with a `[Warning]` (a hard `[Error]` when the main `--edi` itself needs NNEDI3).
- **QTGMC-Faithful Defaults & Edge Cases:**
  - `Placebo` and `VerySlow` default to `NoiseProcess=2` (grain extract & restore, as in QTGMC); disable with `--noise-process 0`.
  - `--source-match >= 1` raises `TR2` to at least 1 only when `--tr2` is not given; an explicit `--tr2 0` is kept.
  - `NoiseProcess=1` + `--lossless` / `--source-match`: the denoised clip is used as the source-line reference, so the noise is not re-injected.
  - `DitherLumaRebuild` follows the input `color_range`: limited/unspecified → TV-range curve (+ TV→PC chroma expansion on the search clip when `ChromaMotion` is on); full/pc → full-range curve. `--luma-str 1` disables it.
  - With `ChromaMotion` on, `th_scd1` / `th_sad1` / `th_sad2` are scaled ×1.5 (MVTools chroma SAD convention).
  - `TR0` pre-filter smoothing uses frame-level scene-change detection (`28/255` mean luma difference) so hard cuts do not bleed into the motion-search clip.
- **Direct FFmpeg & Y4M Pipe I/O:** Reads/writes `.mkv`, `.mp4`, `.mov`, `.ts`, `.m2ts`, `.mpg`, `.y4m`, or stdin/stdout (`-`) directly.

## Build

### AMD ROCm / HIP (All-RDNA Fat Binary + RDNA 4 Native)

By default, CMake builds a single fat binary supporting **all RDNA 1 / 2 / 3 / 4 GPUs** (`gfx10-1-generic`, `gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`) plus explicit `gfx1201` (RX 9070 / 9070 XT) native scheduling:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(For faster single-GPU local builds, override with `-DCMAKE_HIP_ARCHITECTURES=gfx1201` or your GPU's target ISA.)*

### NVIDIA CUDA

Build natively with `nvcc` (zero ROCm dependency; covers Turing `75` through Hopper/Blackwell `90-virtual`):

```bash
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=CUDA
cmake --build build-cuda -j
```

*(Override with `-DCMAKE_CUDA_ARCHITECTURES=native` or your GPU's compute capability, e.g. `89`.)*

## Usage

```bash
# Default (Preset=Slower, double-rate 50p/59.94p output)
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p60.mkv

# High-detail archival output with SourceMatch + lossless FFV1
./build/qtgmc-hip -i input_1080i.ts -o output.mkv --preset Slow --source-match 1 --codec ffv1

# Full SourceMatch=3 with a wider refined-match radius and an explicit refined-match EDI
./build/qtgmc-hip -i input_1080i.mkv -o output.mkv --preset Slower --source-match 3 --match-tr2 2 --match-edi2 NNEDI3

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

## Tests

```bash
tests/run_tests.sh                       # ROCm build (./build/qtgmc-hip)
tests/run_tests.sh ./build-cuda/qtgmc-hip
```

Runs CLI validation, synthetic benchmarks, effective-`[Config]` regressions (EDI modes, preset noise defaults, `SourceMatch`/`TR2`, `MatchEdi2`/`MatchTR2`), `SourceMatch` rejections (`Draft`, `MatchPreset < Preset`, `--me-fusion`) and the `MatchEdi2` weight fallback, `[Ring]` sub-ring sizes (`SM0` zero cost), a synthetic scene-cut check for `TR0` SCD and, when `../testvid_outputs` is present, real-clip PSNR thresholds (incl. `SourceMatch` 1/2/3 above `SM0` with pairwise-distinct outputs), `NoiseProcess=1` + `Lossless`/`SourceMatch` 1/2/3, 1- and 3-frame clips across `SourceMatch` × `MatchTR2` × `--fps-divisor`, `RepYadif` vs `Yadif` (luma-only repair) and metadata/Y4M round-trips. All temporary files live in a `mktemp -d` directory that is removed on exit (~30 s on an RX 9070 XT).

### SourceMatch Performance (RX 9070 XT, `--benchmark --preset Slower`, GPU out-fps)

| Resolution | SM0 | SM1 | SM2 | SM3 | `[Ring]` SM0 → SM3 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 640×360   | 779 | 712 | 613 | 571 | `ring=11 src=8 sm=0/0/0` → `ring=15 src=10 sm=6/4/4` |
| 1280×720  | 331 | 291 | 262 | 242 | (same) |
| 1920×1080 | 166 | 145 | 130 | 121 | (same) |

360p Jellyfish (300 frames, PSNR vs ground truth): `Slower` SM0 `38.52`, SM1 `38.96`, SM2 `39.19`, SM3 `39.15` dB.
