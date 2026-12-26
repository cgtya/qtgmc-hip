# qtgmc-hip

`qtgmc-hip` is a standalone, GPU-accelerated C++ and HIP implementation of the **QTGMC** motion-compensated deinterlacing pipeline for **AMD ROCm/HIP** and **NVIDIA CUDA** on **Linux** and **Windows**. It executes the entire deinterlacing workflow in VRAM from input unpacking to output packing and ships in two forms that share one GPU core:

- **`qtgmc-hip` CLI** (`qtgmc-hip.exe` on Windows): Standalone deinterlacer with native FFmpeg and Y4M I/O that requires no AviSynth or VapourSynth runtime.
- **VapourSynth plugin** (`libqtgmc_hip.so` on Linux, `qtgmc_hip.dll` on Windows): API 4 plugin (VapourSynth R55+) exposing `core.qtgmc_hip.QTGMC` with `havsfunc.QTGMC`-style PascalCase arguments and output bit-exact to the CLI, plus `core.qtgmc_hip.AutoTune`.

For the complete CLI flag reference, VapourSynth parameter mapping, Auto-Tune and StaxRip guide, preset tables, tuning guidance, practical recipes, and troubleshooting, see [USAGE_GUIDE.md](USAGE_GUIDE.md).

## Features

### Spatial Interpolation (`--edi`)

- **`NNEDI3`** (default when `nnedi3_weights.bin` is found): Native GPU neural network kernel with `znedi3`-compatible prescreener (`--pscrn 0..4`), predictor windows (`--nsize 0..6`), neuron counts (`--nns 0..4`), ensemble passes (`--qual 1|2`), and ABS/MSE models (`--etype 0|1`).
- **`BWDIF+NNEDI3` and `BWDIF+EDI`:** Hybrid 4-field BWDIF temporal weaving with GPU spatial fallback on moving edges.
- **`BWDIF`, `Yadif`, and `RepYadif`:** GPU 4-field interpolators. `RepYadif` (`UltraFast` default) runs Yadif mode 3 plus luma-only Repair mode 2 against the Bob clip while leaving chroma untouched; `Yadif` runs plain Yadif mode 3.
- **`EDI` and `Bob`:** Built-in structure-tensor multi-angle cubic `EDI` (zero external weight files required) and field-aligned Catmull-Rom `Bob` (`Draft` default).

### GPU Motion Estimation and Temporal Deinterlacing

- **Hierarchical Pyramid ME:** 4-level Gaussian pyramid coarse-to-fine block matching (`--block-size 8|16|32`) with register-cached reference blocks, checkerboard spatial regularization, and full/half/quarter-pixel (`--subpel 1|2|4`) refinement.
- **`TR0` with Scene-Cut Detection:** `TR0` binomial pre-filtering uses device-side frame-level SCD (`28/255` mean luma difference) so hard cuts do not bleed into the motion-search clip.
- **`TR1`, `TR2`, `RefineMotion`, and `ChromaMotion`:** Motion-compensated temporal filtering with shimmer repair (`Rep0`/`Rep2`), optional half-block `MRecalculate` second pass (`--refine-motion`), and MVTools-parity `1.5x` threshold scaling (`ThSCD1`, `ThSAD1`, `ThSAD2`) when `ChromaMotion` is active.
- **Range-Aware `DitherLumaRebuild`:** Boosts dark-region search contrast automatically according to input `color_range` (TV-range curve plus TV-to-PC search chroma expansion for limited/unspecified streams; PC-range curve for full-range streams; `--luma-str 1.0` disables it).
- **Optional Multi-Pass ME Fusion:** Shared-pyramid `M_QTGMC`-style multi-branch motion estimation (`--me-fusion low|medium|high` across 2, 4, or 8 branches) with single-pass GPU pixel fusion (`--fusion-mode mostdiff|median|adaptive`).

### Full `SourceMatch 1/2/3` and `Lossless 1/2`

- **`SM1` (Basic Match):** Applies `errorAdjust1` (`match1Update`, skipped when `TR1=0`), interpolates via `MatchEdi`, and applies `MatchTR1` (`TR1`) binomial MDegrain over neighboring `match1Edi` frames.
- **`SM2` and `SM3` (Refined Match):** Computes `+128`-centered `MakeDiff` against source scanlines, interpolates through `MatchEdi2`, and runs `MatchTR2` MDegrain (or takes the direct `match2Edi` shortcut when `--match-tr2 0`), adding `errorAdjust2` extrapolation plus a second `MatchTR2` pass at `SM3`.
- **QTGMC Parity and Zero-Cost Off Path:** Swaps `MatchPreset` (default 3 steps faster than `--preset`) and `MatchPreset2` (2 steps faster than `MatchPreset`) just like QTGMC, applies spatial fallbacks for 4-field modes inside `MatchEdi`/`MatchEdi2`, and allocates zero extra sub-ring VRAM when `--source-match 0`.
- **`Lossless 1/2`:** Re-inserts source scanlines either bit-exactly at pipeline end (`--lossless 1`) or before resharpening (`--lossless 2`).

### Noise Processing and Grain Preservation

- **Modes and Shortcuts:** `NoiseProcess 1` (denoise the spatially interpolated clip before temporal deinterlacing) and `NoiseProcess 2` (extract noise before temporal deinterlacing, restore after), with `--ez-denoise` and `--ez-keep-grain` shortcuts.
- **GPU Denoisers:** `fft3d` (3D-FFT Wiener), `dfttest` (3D-DFT), and `nlmeans` (3D spatiotemporal Non-Local Means), supporting temporal radii `T = 1, 3, 5` (`--noise-tr 0|1|2`), `--denoise-mc`, `--chroma-noise`, `--stabilize-noise`, and `--show-noise`.
- **Clean Source References:** Under `NoiseProcess=1`, both `--source-match` and `--lossless` reference the denoised clip so removed noise is not re-injected.

### Auto-Tune

- **Source Analysis:** `--auto` and `core.qtgmc_hip.AutoTune` measure field order from motion (correcting wrong flags), detect progressive, phase-shifted, 3:2 telecined, and hybrid content, and estimate noise.
- **Short GPU Trials:** Candidate settings run on short clips of the source and are scored with a reference-free error estimate (SURE). Shimmer, combing, halo, and line-copy vetoes apply, and your settings (`Slower` by default) stay unless a candidate clearly wins.
- **Conservative by Design:** Options you pass are never changed, denoising is only suggested unless requested, and progressive or telecined sources stop with advice instead of being softened.
- **Fast:** On a true 1920x1080 source with an RX 9070 XT, `fast` takes about 3.0 to 3.4 s, `balanced` (default) 5.9 to 6.2 s, and `thorough` 9.6 to 11.5 s. A VapourSynth `CachePath` hit takes about 0.4 to 1.8 ms plus source decoding.

### Presets, Native I/O, and Dual GPU Backends

- **Full Preset Ladder:** All 11 standard QTGMC presets (`Placebo`, `VerySlow`, `Slower`, `Slow`, `Medium`, `Fast`, `Faster`, `VeryFast`, `SuperFast`, `UltraFast`, `Draft`), defaulting to `Slower` (with `Placebo` and `VerySlow` defaulting to `NoiseProcess=2`, disable via `--noise-process 0`).
- **32-bit Float Pipeline and Native I/O:** Supports `yuv420p`, `yuv422p`, and `yuv444p` at **8-bit, 10-bit, 12-bit, and 16-bit** through direct FFmpeg container I/O (video only; preserves color primaries, transfer curve, matrix, range, chroma location, and SAR; audio, subtitles, and VFR timestamps are not copied) and `.y4m` / stdin-stdout (`-`) pipes (preserving `XCOLORRANGE=FULL`/`LIMITED` and 4:2:0 chroma siting).
- **ROCm/HIP and CUDA:** Shared `src/kernels/*.hip` codebase compiles natively for **AMD ROCm/HIP** (RDNA 1 through RDNA 4 on Linux, RDNA 2 through RDNA 4 on Windows) and **NVIDIA CUDA** (Turing SM 7.5 through Hopper/Blackwell via PTX forward compatibility).
- **Linux and Windows:** One CMake project builds both backends on both platforms. Windows builds handle non-ASCII UTF-8 file and plugin paths at runtime, binary-mode Y4M pipes, and a portable install layout for VapourSynth.

### VapourSynth Plugin

- **Drop-In Filter:** `core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True)` accepts constant-format integer YUV 4:2:0, 4:2:2, and 4:4:4 clips at 8, 10, 12, or 16 bits and maps every CLI option to its `havsfunc.QTGMC` PascalCase name, plus `MEFusion`, `FusionMode`, `WeightsPath`, `DeviceId`, and `ShowSettings`.
- **Frame Properties:** Field order comes from `TFF` or frame 0 `_FieldBased`; color range comes from `_Range` (R81 semantics) with a legacy `_ColorRange` fallback. Outputs carry `_FieldBased=0`, drop `_Field`, halve `_DurationNum/_DurationDen` at double rate, and pass every other source property through.
- **Random Access:** Sequential requests stream through the GPU ring; seeks reset the ring and pre-roll automatically, so every frame is bit-identical to a sequential run regardless of request order or thread count.

## Requirements and Building

### Prerequisites

- **GPU Toolchain:** AMD ROCm/HIP (`amdclang++` on Linux, HIP SDK or ROCm for Windows `clang++.exe` on Windows) or NVIDIA CUDA Toolkit (`nvcc`)
- **Build Tools:** CMake >= 3.24, Ninja (recommended) or Make, `pkg-config` on Linux, and a C++20 host compiler (HIP and CUDA kernels compile with C++17). Windows builds run inside an `x64 Native Tools Command Prompt for VS`.
- **Optional FFmpeg:** Development libraries (`libavformat`, `libavcodec`, `libavutil`) enable container I/O in the CLI. Without them, `QTGMC_CLI_FFMPEG=AUTO` builds a Y4M-only CLI.
- **Optional VapourSynth:** VapourSynth R55+ API 4 headers (`VapourSynth4.h`, `VSHelper4.h`) for the plugin, found through `-DVS_INCLUDE_DIR=<dir>`, `pkg-config vapoursynth`, the Python `vapoursynth.get_include()` probe, or (Windows) the VapourSynth install and registry. The plugin does not link against `libvapoursynth` or FFmpeg.
- **Optional NNEDI3 Weights:** `nnedi3_weights.bin` (the exact 13,574,928-byte `znedi3` weight file). If `../znedi3/nnedi3_weights.bin` exists alongside this directory (override with `-DQTGMC_WEIGHTS_SRC=<file>`), CMake copies it next to the binaries and installs it. Without weights, default presets fall back to built-in `EDI` unless `NNEDI3` is explicitly requested.

### Build for AMD ROCm / HIP

By default, `QTGMC_BACKEND=AUTO` selects ROCm when installed and builds a fat binary covering RDNA 1 through RDNA 4 (`gfx10-1-generic`, `gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`, and `gfx1201`):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

For faster single-GPU local builds, override the target ISA (for example `-DCMAKE_HIP_ARCHITECTURES=gfx1100` or your GPU's `gfx` target), or force the backend with `-DQTGMC_BACKEND=ROCM`.

### Build for NVIDIA CUDA

Pass `-DQTGMC_BACKEND=CUDA` to compile the shared kernels natively with `nvcc` (zero ROCm dependency; default targets are `75;80;86;89;90-virtual`):

```bash
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=CUDA
cmake --build build-cuda -j
```

For faster local builds, override with `-DCMAKE_CUDA_ARCHITECTURES=native` or your GPU's compute capability (for example `-DCMAKE_CUDA_ARCHITECTURES=89`).

### Build Targets and Installation

Both backends build the CLI (`build/qtgmc-hip`) and, when the VapourSynth headers are found, the plugin (`build/libqtgmc_hip.so`, or `build\qtgmc_hip.dll` on Windows). Select targets with:

| Option | Values | Effect |
| :--- | :--- | :--- |
| `-DQTGMC_BACKEND` | `AUTO` (default), `ROCM`, `CUDA` | GPU backend. On Windows, `AUTO` stops with an error when both the HIP SDK and the CUDA Toolkit are installed. |
| `-DQTGMC_BUILD_VS_PLUGIN` | `AUTO` (default), `ON`, `OFF` | `AUTO` builds the plugin when the headers are found, `ON` fails configuration without them, `OFF` skips it. |
| `-DQTGMC_BUILD_CLI` | `ON` (default), `OFF` | `OFF` skips the CLI and its FFmpeg dependency, for plugin-only builds. |
| `-DQTGMC_CLI_FFMPEG` | `AUTO` (default), `ON`, `OFF` | `AUTO` uses FFmpeg when found, `ON` requires it, `OFF` builds a Y4M-only CLI. |
| `-DFFMPEG_ROOT` | Directory | FFmpeg root with `include/`, `lib/`, `bin/` when `pkg-config` does not find it. |
| `-DVS_INCLUDE_DIR` | Directory | VapourSynth header directory, skipping automatic discovery. |
| `-DQTGMC_WEIGHTS_SRC` | File | `nnedi3_weights.bin` copied into the build directory and installed (default `../znedi3/nnedi3_weights.bin`). |

```bash
# Plugin-only build, then install into a prefix
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BUILD_CLI=OFF -DQTGMC_BUILD_VS_PLUGIN=ON
cmake --build build -j
cmake --install build --prefix /usr/local
```

On Linux, `cmake --install` places `bin/qtgmc-hip`, `lib/vapoursynth/libqtgmc_hip.so`, and `share/qtgmc-hip/nnedi3_weights.bin` (when the weights source exists) under the prefix. The plugin finds the installed weights automatically from any prefix.

### Build on Windows

Run every command inside an `x64 Native Tools Command Prompt for VS` (vcvars64), use the Ninja generator, and select the backend explicitly.

**AMD HIP SDK / ROCm for Windows (recommended).** Use the HIP SDK `clang++.exe` as both the C++ and the HIP compiler; CMake warns when the C++ compiler is MSVC. CMake finds the SDK through `HIP_PATH` or `ROCM_PATH`; the default targets are RDNA 2 through RDNA 4 (`gfx1030` through `gfx1201`), since ROCm on Windows has no RDNA 1 runtime.

```bat
REM HIP SDK 5.x/6.x: %HIP_PATH%/bin/clang++.exe   ROCm for Windows (TheRock): %HIP_PATH%/lib/llvm/bin/clang++.exe
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=ROCM ^
  -DCMAKE_CXX_COMPILER="%HIP_PATH%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%HIP_PATH%/bin/clang++.exe"
cmake --build build -j
```

**NVIDIA CUDA.** `nvcc` uses MSVC `cl.exe` as its host compiler. The CUDA runtime is linked statically (`cudart_static`) into `qtgmc_hip.dll` and `qtgmc-hip.exe`, so no `cudart64_*.dll` has to ship with them. Keep the source and build paths ASCII-only for `nvcc`.

```bat
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=CUDA -DCMAKE_CXX_COMPILER=cl
cmake --build build-cuda -j
```

**CLI and FFmpeg.** Add `-DQTGMC_CLI_FFMPEG=OFF` for a Y4M-only CLI without FFmpeg, point `-DFFMPEG_ROOT=<dir>` at a shared FFmpeg build (or use vcpkg via `pkg-config`) for the full FFmpeg CLI, or pass `-DQTGMC_BUILD_CLI=OFF` for a plugin-only build. Multi-config generators (Visual Studio, Ninja Multi-Config) default to `Release;RelWithDebInfo` and need `cmake --build build --config Release`; their outputs land in `build\Release`.

**Portable package.** `cmake --install build --prefix dist` writes a flat layout ready to copy:

```text
dist\
├── vapoursynth\
│   ├── qtgmc_hip.dll              # copy both entries into a VapourSynth plugin folder
│   └── qtgmc_hip\nnedi3_weights.bin
└── cli\
    ├── qtgmc-hip.exe              # plus FFmpeg DLLs when built with -DFFMPEG_ROOT
    └── nnedi3_weights.bin
```

See [USAGE_GUIDE.md](USAGE_GUIDE.md#windows-plugin-setup-and-runtime-notes) for plugin folders, weights lookup, runtime DLLs, and multi-GPU notes.

## Quick Start

```bash
# 1. Default quality (Preset=Slower, auto field order, double-rate 50p/59.94p, libx264 CRF 16)
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p60.mkv

# 2. Same-rate progressive output (e.g. 29.97i -> 29.97p)
./build/qtgmc-hip -i input_2997i.mp4 -o output_2997p.mp4 --preset Medium --fps-divisor 2

# 3. High-detail archival output with SourceMatch=2, RefineMotion, Lossless=1, and FFV1
./build/qtgmc-hip -i input_1080i.ts -o output_1080p60.mkv \
  --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --refine-motion --lossless 1 --codec ffv1

# 4. 10-bit Y4M pipe through qtgmc-hip into x265
ffmpeg -i input_1080i.mkv -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
  | ./build/qtgmc-hip -i - -o - --preset Slower \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx265 -crf 18 output_10bit.mkv

# 5. Auto-Tune: print the recommended settings, or encode with them directly
./build/qtgmc-hip -i input_1080i.mkv --auto-dry-run
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p60.mkv --auto

# 6. Synthetic in-memory GPU benchmark with per-stage timing breakdown
./build/qtgmc-hip --benchmark --profile --preset Slower --bench-size 1920x1080
```

### VapourSynth

```python
# script.vpy
import vapoursynth as vs
core = vs.core
# Not needed when autoloaded. Linux:
core.std.LoadPlugin("/path/to/qtgmc-hip/build/libqtgmc_hip.so")
# Windows: core.std.LoadPlugin(r"C:\qtgmc-hip\dist\vapoursynth\qtgmc_hip.dll")

clip = core.ffms2.Source("input_1080i.mkv")
clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True)
clip.set_output()
```

Let Auto-Tune choose the field order and settings; `CachePath` keeps the result for the next script reload:

```python
args = core.qtgmc_hip.AutoTune(clip, CachePath="input_1080i.autotune")
clip = core.qtgmc_hip.QTGMC(clip, **args)
```

```bash
vspipe -c y4m script.vpy - | ffmpeg -i - -c:v libx265 -crf 18 output_1080p60.mkv
```

Instead of `LoadPlugin`, autoload the plugin: on Linux, install it with `cmake --install` into VapourSynth's plugin directory or set `VAPOURSYNTH_EXTRA_PLUGIN_PATH=/path/to/qtgmc-hip/build`; on Windows, copy `qtgmc_hip.dll` and the `qtgmc_hip` weights folder from `dist\vapoursynth` into the folder printed by `python -m vapoursynth get-plugin-dir` or into `%APPDATA%\VapourSynth\plugins64`.

> **Note:** `--source-match >= 1` cannot be combined with `--me-fusion` or `--preset Draft` (rejected with `[Error]`). See [USAGE_GUIDE.md](USAGE_GUIDE.md) for the complete CLI flag reference, [Auto-Tune details](USAGE_GUIDE.md#5-auto-tune), denoiser and grain recipes, preset tables, and troubleshooting.

## Pipeline Overview

Frames stay resident in VRAM inside a sliding-window ring buffer across all stages, while double-buffered raw VRAM staging buffers, pinned host output buffers, and a dedicated transfer stream (`transfer_stream_`) overlap async D2H transfers with GPU compute (`compute_stream_`):

```text
Host Input (FFmpeg / Y4M)
  -> [Async H2D + Unpack]
  -> Stage A: Bob + single-field EDI (NNEDI3 / EDI)
  -> Stage B: 4-field EDI (BWDIF / Yadif / RepYadif) + TR0 (SCD) + Rep0 + SrchClipPP + Pyramids [+ Non-MC Denoise]
  -> Stage C1 (optional): Primary ME + MC Denoise (when NoiseProcess=1 and DenoiseMC is on)
  -> Stage C / SourceMatch S1-S3: ME (single-pass or ME Fusion) + TR1 + Rep1 [+ S1-S3 sub-rings] + Resharpen / SL / GrainRestore
  -> Stage D: TR2 MDegrain + Rep2 + SLMode(3/4) + Lossless=1 + NoiseRestore / ShowNoise
  -> [Pack + Async D2H]
  -> Host Output (FFmpeg / Y4M)
```

- **Shared Source Frame Pool:** Interlaced input frames are stored once per frame pair rather than duplicated per field.
- **On-Demand Feature Buffers:** Denoise scratch buffers, ME Fusion branch buffers, and `SourceMatch` sub-rings (`SmRing`) are allocated only when enabled.

## Project Structure

```text
qtgmc-hip/
├── CMakeLists.txt           # Dual ROCm/HIP and CUDA build for Linux and Windows, targets, install layout
├── USAGE_GUIDE.md           # Full CLI reference, preset tables, recipes, and troubleshooting
├── .github/workflows/
│   └── windows-build.yml    # Windows HIP and CUDA CI: build, DLL export/import checks, smoke test, dist package
├── include/                 # Pipeline, config, I/O, NNEDI3, Auto-Tune, kernel, and GPU API headers
│   └── qtgmc_platform.hpp   # OS abstraction: UTF-8 paths, module paths, weights dirs, binary stdio
├── src/
│   ├── main.cpp             # CLI entry point, startup summary, benchmark runner, and profiler
│   ├── qtgmc_autotune.cpp   # Auto-Tune: source analysis, SURE trial runs, report, and cache file
│   ├── qtgmc_config.cpp     # Preset tables, parameter resolution, and validation rules
│   ├── qtgmc_io.cpp         # Native FFmpeg (libavformat/libavcodec) and Y4M I/O
│   ├── qtgmc_nnedi3.cpp     # znedi3 weight loader, search paths, and GPU weight upload
│   ├── qtgmc_pipeline.cpp   # Ring-buffered stage scheduler (Stages A, B, C1, C, S1-S3, D)
│   ├── qtgmc_platform.cpp   # The only TU with OS headers (Win32 or POSIX implementations)
│   ├── vs_plugin.cpp        # VapourSynth API 4 plugin: argument mapping, frame props, seek/pre-roll bridge
│   ├── vs_plugin.map        # Linux linker version script (exports only VapourSynthPluginInit2)
│   └── kernels/             # Shared GPU kernels compiled natively for HIP and CUDA:
│       ├── io_convert.hip       # 8/10/12/16-bit unpack/pack and border padding
│       ├── spatial_interp.hip   # Bob, EDI, NNEDI3, BWDIF, Yadif, RepYadif
│       ├── prefilter_morph.hip  # TR0 + frame SCD, Rep0, SrchClipPP, DitherLumaRebuild, pyramids
│       ├── motion_est.hip       # Hierarchical ME, subpel refinement, RefineMotion, SCD
│       ├── motion_comp.hip      # MDegrain (TR1/TR2/MatchTR1/MatchTR2) and temporal min/max
│       ├── postprocess.hip      # Resharpening, SVThin, back-blend, SL, SourceMatch, Lossless
│       ├── denoise.hip          # 3D-FFT Wiener, 3D-DFT, 3D NLMeans, grain/noise stabilization
│       └── me_fusion.hip        # Multi-branch pixel fusion (mostdiff, median, adaptive)
└── tests/
    ├── run_tests.sh         # 52-check CLI regression test suite
    ├── autotune/
    │   ├── validate_autotune.py # Auto-Tune accuracy, selection, and latency gates
    │   └── corpus.py            # Synthetic clips with known field order, content, and noise
    └── vs/
        ├── test_vs_plugin.py    # 210-check VapourSynth plugin suite (cross-platform entry point)
        ├── run_vs_tests.sh      # Linux runner
        ├── run_vs_tests.ps1     # Windows PowerShell runner
        ├── ci_smoke.py          # Smoke test for GPU-less CI: load, arguments, UTF-8 paths, teardown
        └── y4m_source.py        # Y4M reader helper for the suite
```

## Performance

Representative GPU throughput measured with `--benchmark --preset Slower` on an AMD Radeon RX 9070 XT, alongside `[Ring]` VRAM allocations and 360p Jellyfish (300-frame) PSNR against progressive ground truth:

| SourceMatch | 640x360 (out-fps) | 1280x720 (out-fps) | 1920x1080 (out-fps) | `[Ring]` Allocation | 360p Reference PSNR |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `SM0` | 779 | 331 | 166 | `ring=11 src=8 sm=0/0/0` | 38.52 dB |
| `SM1` | 712 | 291 | 145 | `ring=13 src=9 sm=6/0/0` | 38.96 dB |
| `SM2` | 613 | 262 | 130 | `ring=14 src=9 sm=6/4/0` | 39.19 dB |
| `SM3` | 571 | 242 | 121 | `ring=15 src=10 sm=6/4/4` | 39.15 dB |

## Testing

Run the automated regression suite (52 checks total) against either build:

```bash
tests/run_tests.sh                         # Default ROCm build (./build/qtgmc-hip)
tests/run_tests.sh ./build-cuda/qtgmc-hip  # CUDA build
```

- **Standalone and FFmpeg checks (33):** CLI validation, rejection of out-of-range, NaN and malformed values, same-file input/output protection, Y4M `XCOLORRANGE` and 4:2:0 chroma siting round-trip, frame sizes from 1x2 up, odd dimensions with `--border`, `RefineMotion` + QPEL, `ME Fusion`, GPU denoisers (`DenoiseMC`, `EZKeepGrain` + `StabilizeNoise`, 3D `NLMeans`), `[Config]` and `[Ring]` regressions, `SourceMatch` rejections and missing-weights fallback, synthetic `TR0` scene-cut detection, damaged Y4M and FFmpeg inputs (including ProRes and Ut Video packets damaged near the end of the file), default encoder selection by pixel format, and Auto-Tune (dry run without a GPU, JSON report, wrong-tool stop, bit-identical stdin replay, rejected option combinations).
- **Real-clip checks (19, run automatically when `../testvid_outputs` is present):** PSNR thresholds (including `SourceMatch` 1/2/3 pairwise-distinct outputs above `SM0`), `Lossless=1` bit-exact source scanlines, `NoiseProcess=1` + `Lossless`/`SourceMatch`, `RepYadif` vs `Yadif` luma-only repair, 1- and 3-frame short-clip matrices, metadata preservation, and 10-bit Y4M pipe round-trips.

Run the VapourSynth plugin suite (210 checks; needs `python3` with `numpy` and the `vapoursynth` module, plus `vspipe`):

```bash
tests/vs/run_vs_tests.sh                                                  # ./build/libqtgmc_hip.so vs ./build/qtgmc-hip
tests/vs/run_vs_tests.sh ./build-cuda/libqtgmc_hip.so ./build-cuda/qtgmc-hip  # CUDA build
```

- **Coverage:** CLI-vs-VS bit-exact output, argument range and NaN rejection, `ShowNoise` neutral chroma at every bit depth, random seeks and concurrent async requests matching sequential output, 1- to 3-frame short clips with EOF flush, 8/10/12/16-bit 4:2:0/4:2:2/4:4:4 formats and non-trivial strides, frame properties (`_FieldBased`, `_Range`/`_ColorRange`, durations, color and SAR passthrough), multi-instance concurrency, lifecycle with VRAM and RSS stability over 20 core cycles, `vspipe` exit codes and throughput, and `AutoTune` (same report as the CLI, locked arguments, `Force`, `DeviceId`, and `CachePath` invalidation, damage, symbolic links, and non-regular files).

Run the Auto-Tune validation harness after changes to the analysis or the trial scoring. It checks field order, content type, noise, selection quality, and latency on synthetic clips with a known answer; `--only` selects suites and `--help` lists them:

```bash
python3 tests/autotune/validate_autotune.py --cli build/qtgmc-hip --plugin build/libqtgmc_hip.so
python3 tests/autotune/validate_autotune.py --only interlaced,content,codec,noise,edge  # source analysis, no GPU needed
```

On Windows, run the plugin suite through the PowerShell runner (it finds `build\qtgmc_hip.dll` or `build\Release\qtgmc_hip.dll` and the matching `qtgmc-hip.exe`) or call the Python entry point directly:

```powershell
powershell -ExecutionPolicy Bypass -File tests\vs\run_vs_tests.ps1
powershell -ExecutionPolicy Bypass -File tests\vs\run_vs_tests.ps1 -Plugin dist\vapoursynth\qtgmc_hip.dll -Cli dist\cli\qtgmc-hip.exe
python tests/vs/test_vs_plugin.py --plugin build\qtgmc_hip.dll --cli build\qtgmc-hip.exe
python tests/vs/ci_smoke.py --plugin build\qtgmc_hip.dll --cli build\qtgmc-hip.exe --expect-gpu
```

Run the CLI suite under Git Bash with the `.exe` path, for example `tests/run_tests.sh ./build/qtgmc-hip.exe`. `tests/vs/ci_smoke.py` needs only the `vapoursynth` module. Pass `--expect-gpu` on GPU machines; without it, the script expects a clean `no GPU device found` error, which is how `.github/workflows/windows-build.yml` runs it on GPU-less hosted runners after building both Windows backends.

All temporary test files live in a scratch directory removed automatically on exit.

## Credits

`qtgmc-hip` builds on the algorithms and conventions of:

- **QTGMC** (AviSynth / VapourSynth motion-compensated deinterlacer)
- **znedi3** (`nnedi3_weights.bin` format and prescreener/predictor architecture)
- **MVTools** (block-matching motion estimation, `MRecalculate`, `MDegrain`, and `ChromaMotion` threshold conventions)
- **FFmpeg** (`libavformat`, `libavcodec`, `libavutil`, and BWDIF/Yadif reference behavior)
