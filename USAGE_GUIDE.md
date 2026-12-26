# qtgmc-hip Usage Guide

`qtgmc-hip` is a standalone GPU video deinterlacer for AMD ROCm/HIP and NVIDIA CUDA on Linux and Windows that runs the QTGMC pipeline natively in VRAM from input unpacking to output packing. The same pipeline also ships as a VapourSynth plugin: `libqtgmc_hip.so` on Linux and `qtgmc_hip.dll` on Windows. On Windows the CLI is `qtgmc-hip.exe`. This guide covers build setup, preset selection, every CLI flag, the VapourSynth plugin, Auto-Tune, key tuning knobs, recipes, benchmarks, and troubleshooting.

---

## 1. Quick Start

### Build Requirements and Commands

Requirements: AMD RDNA 1 to RDNA 4 with ROCm/HIP on Linux or RDNA 2 to RDNA 4 with the HIP SDK or ROCm for Windows, or NVIDIA Turing SM 7.5 to Blackwell with CUDA, plus CMake 3.24 or newer, Ninja, and a C++20 compiler. Optional: FFmpeg development libraries `libavformat`, `libavcodec`, and `libavutil` for container I/O, without which the CLI is Y4M-only; `nnedi3_weights.bin` for neural `NNEDI3` interpolation; the VapourSynth R55 or newer API 4 headers for the plugin.

```bash
# AMD ROCm/HIP
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# NVIDIA CUDA
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=CUDA
cmake --build build-cuda -j
```

On Windows, run CMake inside an `x64 Native Tools Command Prompt for VS` with Ninja. The AMD backend uses the HIP SDK `clang++.exe` for both C++ and HIP; on ROCm for Windows layouts it lives in `%HIP_PATH%\lib\llvm\bin`. The NVIDIA backend uses `cl.exe` and `nvcc` with an ASCII-only build path:

```bat
REM AMD HIP SDK / ROCm for Windows
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=ROCM ^
  -DCMAKE_CXX_COMPILER="%HIP_PATH%/bin/clang++.exe" -DCMAKE_HIP_COMPILER="%HIP_PATH%/bin/clang++.exe"
cmake --build build -j

REM NVIDIA CUDA, cudart linked statically
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BACKEND=CUDA -DCMAKE_CXX_COMPILER=cl
cmake --build build-cuda -j
```

For faster local builds, add `-DCMAKE_HIP_ARCHITECTURES=gfx1201` on ROCm or `-DCMAKE_CUDA_ARCHITECTURES=native` on CUDA. Multi-config generators such as Visual Studio need `cmake --build build --config Release` and write to `build\Release`. When the VapourSynth headers are found, both backends also build `libqtgmc_hip.so` or `qtgmc_hip.dll`; see section 4 for plugin and CLI build options.

### Basic Command and Startup Check

```bash
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p.mkv
```

With no extra flags, `qtgmc-hip` runs `--preset Slower`, auto-detects field order, outputs double-rate progressive frames, and encodes with `libx264` at `--crf 16`. Check stderr at startup to verify GPU detection, resolved settings, and detected input metadata:

```text
[GPU 0] AMD Radeon RX 9070 XT (gfx1201, 64 CUs, Wavefront 32, 16304 MiB VRAM)
[Config] Preset=Slower | EdiMode=NNEDI3(16x6,nns=32,q=1,pscrn=2) | TR0/1/2=2/2/1 | Rep0/1/2=4/0/4 | BS=16 OV=8 SubPel=2 | SrchPP=3 LumaStr=2 CM=1 | SMode=2 SLMode=2 SLRad=1 Sbb=1 Sharp=1 | SrcMatch=0 Lossless=0 | FPSDiv=1
[Input]  1920x1080 @ 30000/1001 fps (8-bit, TFF)
[Done] Processed 600 fields -> 600 output frames in 4.12 s (145.63 out-fps)
```

### Runtime Defaults and Auto-Detection

- Field order: `--order auto` reads decoded FFmpeg frame flags first, then falls back to container display-order metadata treating `BB` and `TB` as BFF and everything else as TFF. For Y4M inputs, `Ib` selects BFF and `It` or any other tag selects TFF. Override wrong tags with `--order tff` or `--order bff`.
- Frame rate: `--fps-divisor 1` outputs double-rate progressive video such as 50p or 59.94p. `--fps-divisor 2` keeps every second frame for same-rate 25p or 29.97p output.
- Formats and color metadata: supports FFmpeg containers and raw `.y4m` files or `-` pipes in `yuv420p`, `yuv422p`, and `yuv444p` at 8-bit, 10-bit, 12-bit, and 16-bit, processed internally in 32-bit float on a 0 to 255 scale. The CLI outputs video only; audio tracks, subtitles, chapters, and variable-framerate timestamps are not copied, so remux audio with `ffmpeg` when needed. FFmpeg outputs preserve color primaries, transfer curve, matrix, chroma location, color range, and SAR. Y4M outputs write `Ip`, preserve `420jpeg`, `420mpeg2`, and `420paldv` chroma siting, and read and write `XCOLORRANGE=FULL` and `XCOLORRANGE=LIMITED`. Y4M inputs without `XCOLORRANGE` are treated as limited TV range.
- Default encoder: without `--codec`, FFmpeg output uses the first of `libx264`, `ffv1`, `libx265`, and the container default that supports both the pixel format and the container. 12-bit and 16-bit clips therefore use `ffv1` where the container allows it, and an `[Info]` line names any encoder other than `libx264`. Encoders whose names contain `264` or `265` receive `--crf` and encoder preset `fast`.
- `nnedi3_weights.bin` lookup: expects the exact 13,574,928-byte `znedi3` weight file. Without `--nnedi3-weights`, `qtgmc-hip` first checks the `QTGMC_WEIGHTS_PATH` environment variable as a file or directory, then searches next to the binary `<exe_dir>/nnedi3_weights.bin`, `<exe_dir>/../nnedi3_weights.bin`, `<exe_dir>/../znedi3/nnedi3_weights.bin`, and `<exe_dir>/../../znedi3/nnedi3_weights.bin`; then working directory paths `nnedi3_weights.bin`, `znedi3/nnedi3_weights.bin`, and `../znedi3/nnedi3_weights.bin`; then the system directories. On Linux these are `/usr/share/qtgmc-hip`, `/usr/local/share/qtgmc-hip`, `/usr/lib/vapoursynth`, and `/usr/lib/x86_64-linux-gnu/vapoursynth`. On Windows they are `%APPDATA%\VapourSynth\plugins64`, `%APPDATA%\VapourSynth\plugins64\qtgmc_hip`, and `%ProgramFiles%\VapourSynth\plugins`. The Windows `cmake --install` package already places `cli\nnedi3_weights.bin` next to `qtgmc-hip.exe`. If missing and `--edi` is not set, presets `Placebo` through `SuperFast` fall back to built-in `EDI`.

---

## 2. Presets

Named values across CLI options ignore case, spaces, hyphens, and underscores.

| Preset | `TR0` | `TR1` | `TR2` | `Rep0` | `Rep2` | NNEDI3 Window / Neurons | `SubPel` | `BS` / `OV` | `CM` | `Precise` | Default `EdiMode` | Default `NoiseProcess` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| `Placebo` | 2 | 2 | 3 | 4 | 4 | `16x6` / 64 | 2 | 16 / 8 | On | On | `NNEDI3` or `EDI` | 2 |
| `VerySlow` | 2 | 2 | 2 | 4 | 4 | `16x6` / 64 | 2 | 16 / 8 | On | On | `NNEDI3` or `EDI` | 2 |
| `Slower` | 2 | 2 | 1 | 4 | 4 | `16x6` / 32 | 2 | 16 / 8 | On | Off | `NNEDI3` or `EDI` | 0 |
| `Slow` | 2 | 1 | 1 | 4 | 4 | `16x6` / 32 | 2 | 16 / 8 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `Medium` | 2 | 1 | 1 | 3 | 4 | `16x4` / 32 | 1 | 16 / 8 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `Fast` | 2 | 1 | 0 | 3 | 4 | `16x4` / 16 | 1 | 16 / 8 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `Faster` | 1 | 1 | 0 | 0 | 4 | `8x4` / 16 | 1 | 32 / 16 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `VeryFast` | 1 | 1 | 0 | 0 | 4 | `8x4` / 16 | 1 | 32 / 8 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `SuperFast` | 1 | 1 | 0 | 0 | 3 | `8x4` / 16 | 1 | 32 / 8 | Off | Off | `NNEDI3` or `EDI` | 0 |
| `UltraFast` | 1 | 1 | 0 | 0 | 3 | `8x4` / 16 | 1 | 32 / 8 | Off | Off | `RepYadif` | 0 |
| `Draft` | 0 | 1 | 0 | 0 | 0 | `8x4` / 16 | 1 | 32 / 8 | Off | Off | `Bob` | 0 |

Preset guidance:

- `Slower` is the default and best starting point for SD and HD footage, enabling `TR1=2`, half-pixel ME, and `ChromaMotion`.
- `Fast` skips final `TR2` smoothing and works well for fast batch runs or 4K UHD when paired with `--edi BWDIF+NNEDI3`.
- `Placebo` and `VerySlow` enable `NoiseProcess=2` by default to extract and restore grain; pass `--noise-process 0` to disable automatic grain processing on those presets. `Placebo` also raises `SLRad=3` and `Sbb=3`.
- `SuperFast`, `UltraFast`, and `Draft` disable sharpness limiting `SLMode=0`. `Draft` also sets `SMode=0` and `SrchClipPP=0`, uses `Bob`, and cannot be combined with `--source-match`.

---

## 3. Complete CLI Flag Reference

### Input, Output, and Field Handling

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `-i`, `--input` | Path or `-` | Input video in any FFmpeg container, `.y4m`, or `-` for Y4M stdin. Required unless `--benchmark` is set. |
| `-o`, `--output` | Path or `-` | Output video container, `.y4m`, or `-` for Y4M stdout. Required unless `--benchmark` is set. |
| `--codec` | FFmpeg encoder, default `libx264` | Selects output encoder for non-Y4M files, such as `libx264`, `libx265`, or `ffv1`. An encoder that does not support the pixel format is rejected with `[Error]`. |
| `--crf` | Integer, default `16` | Constant Rate Factor applied to `264` and `265` encoders. Lower values raise quality and bitrate. |
| `--order` | `auto`, `tff`, `bff`, default `auto` | Sets input field order. `auto` inspects frame flags or container/Y4M metadata and defaults to TFF. |
| `--fps-divisor` | Integer `>= 1`, default `1` | Divides double-rate progressive output fps: `1` gives 50p/59.94p, `2` gives 25p/29.97p. |

### Presets and Spatial Interpolation

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--preset` | `Placebo` to `Draft`, default `Slower` | Sets the overall quality and speed profile. |
| `--edi` | `NNEDI3`, `BWDIF+NNEDI3`, `BWDIF+EDI`, `EDI`, `BWDIF`, `Yadif`, `RepYadif`, `Bob` | Selects the spatial interpolator. Defaults to `NNEDI3` with weights, `EDI` without weights, `RepYadif` on `UltraFast`, and `Bob` on `Draft`. |
| `--nnedi3-weights` | File path | Explicit path to `nnedi3_weights.bin`, overriding automatic lookup. |
| `--nsize` | `0` to `6`, preset default | NNEDI3 sampling window: `0`=`8x6`, `1`=`16x6`, `2`=`32x6`, `3`=`48x6`, `4`=`8x4`, `5`=`16x4`, `6`=`32x4`. |
| `--nns` | `0` to `4`, preset default | NNEDI3 neuron count: `0`=16, `1`=32, `2`=64, `3`=128, `4`=256. |
| `--qual` | `1` or `2`, default `1` | NNEDI3 predictor ensemble passes. `2` averages two networks for smoother diagonals at roughly 2x NNEDI3 cost. |
| `--pscrn` | `0` to `4`, default `2` | NNEDI3 prescreener: `0`=none, `1`=old, `2`=new L0, `3`=new L1, `4`=new L2. |
| `--etype` | `0` or `1`, default `0` | NNEDI3 weight training error model: `0`=ABS, `1`=MSE. |

### Temporal Radii, Repair, Sharpness, and Edges

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--tr0` | `0` to `2`, preset default | Temporal binomial radius for pre-filtering the bobbed motion-search clip. |
| `--tr1` | `0` to `2`, preset default | Temporal radius of main motion-compensated binomial smoothing; also sets `MatchTR1` in SourceMatch. |
| `--tr2` | `0` to `3`, preset default | Temporal radius of the final MDegrain stage. Rises from `0` to `1` under `--source-match >= 1` unless `--tr2 0` is passed explicitly. |
| `--rep0` | `0` to `7`, or `10` to `79` as `ED * 10 + OD`, preset default | Shimmer repair strength after `TR0` to stop moving objects from ghosting in the search clip. Clamped to `0` when `TR0=0`. |
| `--rep2` | `0` to `7`, or `10` to `79` as `ED * 10 + OD`, preset default | Shimmer repair strength after `TR2` to bound final MDegrain changes in moving areas. |
| `--sharpness` | Float, default `1.0`, or `0.2` with SourceMatch | Resharpening strength. `0.0` disables resharpening and back-blending. |
| `--svthin` | Float, default `0.0` | Thins 1-pixel vertically thickened horizontal lines. Typical range `0.5` to `1.0`. |
| `--border` | Flag, off by default | Pads 4 rows at top and bottom during processing to prevent top/bottom scanline flicker without changing output dimensions. |

### Motion Estimation, Luma Rebuild, and ME Fusion

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--luma-str` | Finite float, default `2.0` | `DitherLumaRebuild` shadow contrast boost on the internal motion-search clip. `1.0` disables luma rebuild and TV-to-PC search chroma expansion. |
| `--luma-amp` | Finite float `> 0`, default `0.0625` | Curve amplitude for `DitherLumaRebuild`. |
| `--refine-motion` | Flag, off by default | Adds an `MRecalculate` second ME pass at half block size for sharper moving edges. Ignored when `--me-fusion` is active. |
| `--subpel` | `1`, `2`, or `4`, preset default | Motion vector subpixel accuracy: `1`=full-pixel, `2`=half-pixel, `4`=quarter-pixel. |
| `--block-size` | `8`, `16`, or `32`, preset default | Motion estimation block size in pixels. Use `16` for SD/HD and `32` for 4K UHD. |
| `--me-fusion` | `off`, `low`, `medium`, `high`, default `off` | Runs shared-pyramid multi-pass ME across 2, 4, or 8 branches and fuses per pixel. Incompatible with `--source-match >= 1`. |
| `--fusion-mode` | `mostdiff`, `median`, `adaptive`, default `mostdiff` | Per-pixel branch selector for `--me-fusion`: sharpest deviation, median with Bob tie-break, or outlier-rejected adaptive blend. |

### SourceMatch and Lossless

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--source-match` | `0` to `3`, default `0` | SourceMatch detail recovery: `0`=off, `1`=basic, `2`=refined, `3`=twice-refined. Incompatible with `Draft` and `--me-fusion`. |
| `--match-preset` | `Placebo` to `UltraFast`, default 3 steps faster than `--preset` | Sets main interpolation NNEDI3 preset during SourceMatch. Cannot be slower than `--preset`; rejects `Draft`. |
| `--match-preset2` | `Placebo` to `UltraFast`, default 2 steps faster than `--match-preset` | Sets refined-match NNEDI3 preset for `--source-match 2` and `3`. Rejects `Draft`. |
| `--match-edi` | Any `--edi` mode | Sets the main interpolation EDI pass during SourceMatch while `--edi` drives the base match. Defaults to `--edi`, or `Yadif` when `--match-preset` is `UltraFast`. |
| `--match-edi2` | Any `--edi` mode | Sets the refined difference interpolator for `--source-match 2` and `3`. Defaults to `NNEDI3`, or `Bob` when `--match-preset2` is `UltraFast`. |
| `--match-tr2` | `0`, `1`, or `2`, default `1` | Temporal MDegrain radius for refined SourceMatch passes. `0` takes the direct `match2Edi` shortcut. |
| `--match-enhance` | Float, default `0.5` | Pre-sharpening strength applied to `match1` before computing the refined difference in levels 2 and 3. |
| `--lossless` | `0`, `1`, or `2`, default `0` | Re-inserts original source scanlines: `0`=off, `1`=exact injection at pipeline end, `2`=injection before resharpening. |

### Noise Processing and Grain Restoration

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--ez-denoise` | Float `> 0`, default `0.0` | Sets `NoiseProcess=1`, `--sigma` to this value, and restore weights to `0.0`. Typical range `1.5` to `4.0`. Mutually exclusive with `--ez-keep-grain`. |
| `--ez-keep-grain` | Float `> 0`, default `0.0` | Sets `NoiseProcess=2`, `--sigma` to 4x this value, and proportional restore weights. Typical range `0.5` to `1.5`. Mutually exclusive with `--ez-denoise`. |
| `--noise-process` | `0`, `1`, or `2`, preset default | Manual noise mode: `0`=off, `1`=denoise spatially interpolated clip before temporal deinterlacing, `2`=extract noise before temporal deinterlacing and restore after. `Placebo` and `VerySlow` default to `2`. |
| `--noise-preset` | `Faster`, `Fast`, `Medium`, `Slow`, `Slower`, default `Fast` | Sets default `--denoiser`, `DenoiseMC`, `--noise-tr`, and `--stabilize-noise`. |
| `--denoiser` | `fft3d`, `dfttest`, `nlmeans`, from `--noise-preset` | Overrides the GPU denoiser algorithm. |
| `--sigma` | Float, default `2.0` or from EZ flags | Denoiser strength. Higher values strip more noise at greater risk of softening texture. |
| `--noise-tr` | `0`, `1`, or `2`, from `--noise-preset` | Temporal denoiser radius: `0`=1 frame, `1`=3 frames, `2`=5 frames. |
| `--denoise-mc` | Flag, from `--noise-preset` | Enables motion-compensated temporal denoising to avoid smearing moving detail. |
| `--no-denoise-mc` | Flag | Forces motion-compensated temporal denoising off even if `--noise-preset` enables it. |
| `--chroma-noise` | Flag, off by default | Extends denoising and restoration to U and V chroma planes. Useful for VHS and analog captures. |
| `--grain-restore` | Float, mode default | Fraction of extracted grain restored before `TR2`. Defaults: `0.7` manual NP1, `0.3` manual NP2, `0.0` `--ez-denoise`, `0.3 * sqrt` of `--ez-keep-grain`. |
| `--noise-restore` | Float, mode default | Fraction of extracted noise restored after `TR2`. Defaults: `0.3` manual NP1, `0.1` manual NP2, `0.0` `--ez-denoise`, `0.1 * sqrt` of `--ez-keep-grain`. |
| `--stabilize-noise` | Flag, from `--noise-preset` | Motion-compensated temporal stabilization of restored grain. Active only when `NoiseProcess > 0` and `grain_restore + noise_restore > 0`. |
| `--no-stabilize-noise` | Flag | Forces grain stabilization off even if `--noise-preset` enables it. |
| `--show-noise` | Float `> 0`, default `0.0` | Diagnostic view forcing `NoiseProcess=2` and `noise_restore=1.0`, displaying amplified extracted noise around gray 128. |

### Auto-Tune

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--auto` | Flag | Analyses the input, then encodes with the recommended settings. Needs a GPU. |
| `--auto-dry-run` | Flag | Prints the recommended settings and exits. Needs neither `--output` nor a GPU. Wins over `--auto`. |
| `--auto-json` | Path or `-` | Writes the full report as JSON, with `-` to stdout. |
| `--auto-budget` | `fast`, `balanced`, `thorough`, default `balanced` | Sets how many frames are read and how many trial clips are run. |
| `--auto-grain` | `auto`, `keep`, `denoise`, default `auto` | Noise policy: `auto` only suggests denoising, `keep` tries `--ez-keep-grain`, `denoise` tries `--ez-denoise`. |
| `--auto-force` | Flag | Continues with progressive or telecined input instead of stopping. |

The last four need `--auto` or `--auto-dry-run`, and neither mode can be combined with `--benchmark`. See section 5 for exit codes and behavior.

### GPU Selection, Profiling, Benchmarking, and Help

| Flag | Values and Default | What It Does |
| :--- | :--- | :--- |
| `--device` | Integer GPU index, default `0` | Selects the HIP or CUDA GPU device index. |
| `--profile` | Flag, off by default | Prints per-stage GPU timings in milliseconds and percentages on exit. |
| `--benchmark` | Flag, off by default | Runs a synthetic in-memory GPU benchmark with zero disk I/O and prints `[Ring]` sizes and throughput. |
| `--bench-size` | `WxH`, minimum `1x2`, default `1920x1080` | Resolution used for `--benchmark`. |
| `--bench-frames` | Integer, default `120` | Number of synthetic interlaced input frames processed by `--benchmark`. |
| `-h`, `--help` | Flag | Prints CLI usage and exits. |

---

## 4. VapourSynth Plugin

`libqtgmc_hip.so` on Linux and `qtgmc_hip.dll` on Windows is a VapourSynth API 4 plugin for VapourSynth R55 or newer. It registers `core.qtgmc_hip.QTGMC`, which runs the same GPU pipeline as the CLI with bit-exact output for the same input and settings, and `core.qtgmc_hip.AutoTune`, described in section 5.

### Building and Installation

| CMake Option | Values and Default | What It Does |
| :--- | :--- | :--- |
| `-DQTGMC_BUILD_VS_PLUGIN` | `AUTO`, `ON`, `OFF`, default `AUTO` | `AUTO` builds the plugin when `VapourSynth4.h` and `VSHelper4.h` are found. `ON` stops configuration if they are missing. `OFF` skips the plugin. |
| `-DQTGMC_BUILD_CLI` | `ON`, `OFF`, default `ON` | `OFF` skips the CLI and its FFmpeg dependency for plugin-only builds. |
| `-DQTGMC_CLI_FFMPEG` | `AUTO`, `ON`, `OFF`, default `AUTO` | `AUTO` links FFmpeg when `pkg-config` or `FFMPEG_ROOT` finds it and otherwise builds a Y4M-only CLI. `ON` stops configuration without FFmpeg. `OFF` always builds a Y4M-only CLI. |
| `-DFFMPEG_ROOT` | Directory | FFmpeg root with `include`, `lib`, and `bin` when `pkg-config` cannot find it, such as a shared Windows FFmpeg build or a vcpkg installed tree. |
| `-DQTGMC_WEIGHTS_SRC` | File, default `../znedi3/nnedi3_weights.bin` | Weights file copied next to the built binaries and installed with them. |
| `-DVS_INCLUDE_DIR` | Directory | Header location when automatic discovery fails. |

Without `-DVS_INCLUDE_DIR`, CMake looks for `VapourSynth4.h` and `VSHelper4.h` through `pkg-config vapoursynth`, then asks Python for `vapoursynth.get_include`, which covers pip and wheel installs on every OS, then on Windows checks `VAPOURSYNTH_SDK`, the VapourSynth install folders, and the registry. Pass `-DPython3_EXECUTABLE=<python>` to probe a specific Python. On Windows a skipped plugin prints a CMake warning.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQTGMC_BUILD_VS_PLUGIN=ON
cmake --build build -j
cmake --install build --prefix /usr
```

On Linux, `cmake --install` writes `<prefix>/lib/vapoursynth/libqtgmc_hip.so` and `<prefix>/share/qtgmc-hip/nnedi3_weights.bin`, plus `<prefix>/bin/qtgmc-hip` when the CLI is built. On Windows it writes a flat portable package: `<prefix>\vapoursynth\qtgmc_hip.dll`, `<prefix>\vapoursynth\qtgmc_hip\nnedi3_weights.bin`, `<prefix>\cli\qtgmc-hip.exe`, and `<prefix>\cli\nnedi3_weights.bin`, plus the FFmpeg DLLs when the CLI links a shared FFmpeg from `FFMPEG_ROOT`. The weights file is installed only when `QTGMC_WEIGHTS_SRC` exists. When present, the build also copies it next to the plugin and the CLI in the build directory.

### Loading the Plugin

- Explicit load: call `core.std.LoadPlugin` with the path to `libqtgmc_hip.so` or `qtgmc_hip.dll` at the top of the script.
- Extra plugin path: set `VAPOURSYNTH_EXTRA_PLUGIN_PATH` to the build or install directory and VapourSynth autoloads the plugin.
- System install on Linux: install with `--prefix /usr` or the prefix of your VapourSynth install so the plugin lands in a directory VapourSynth autoloads.
- Plugin folder on Windows: copy the portable package as described below.

### Windows Plugin Setup and Runtime Notes

Portable layout. Copy `qtgmc_hip.dll` and the `qtgmc_hip` folder holding `nnedi3_weights.bin` from `dist\vapoursynth` into one VapourSynth plugin folder, keeping them side by side. Use the folder printed by `python -m vapoursynth get-plugin-dir` or the per-user `%APPDATA%\VapourSynth\plugins64`. Autoloading is not recursive, so the weights subfolder is never loaded as a plugin. Alternatively, load the DLL from any folder:

```python
core.std.LoadPlugin(r"C:\tools\qtgmc-hip\vapoursynth\qtgmc_hip.dll")
```

Weights lookup order on Windows, first match wins:

1. `WeightsPath`, as a file or directory.
2. `%QTGMC_WEIGHTS_PATH%`, as a file or directory.
3. The folder of `qtgmc_hip.dll`, then its `qtgmc_hip` subfolder.
4. `..\..\share\qtgmc-hip` and `..\..\..\share\qtgmc-hip` relative to the plugin folder, kept for prefix-style installs.
5. `%APPDATA%\VapourSynth\plugins64`, `%APPDATA%\VapourSynth\plugins64\qtgmc_hip`, and `%ProgramFiles%\VapourSynth\plugins`.
6. Paths next to the host executable such as `vspipe.exe` or `python.exe`, then the current directory.

Runtime DLLs. VapourSynth does not search `PATH` when it loads a plugin, so every dependency must come from `System32` or the plugin folder.

- AMD builds import one `amdhip64_<N>.dll`. The AMD Adrenalin driver installs it in `System32`. If the driver ships a different runtime version than the HIP SDK or ROCm for Windows release used for the build, copy the matching `amdhip64_<N>.dll` and its non-system dependencies from the SDK next to `qtgmc_hip.dll`.
- NVIDIA builds link `cudart` statically. They need only the NVIDIA driver, which provides `nvcuda.dll`, and the Microsoft Visual C++ 2015-2026 x64 redistributable.
- `qtgmc-hip.exe` resolves DLLs through the normal executable search order, including `PATH`. The install step copies FFmpeg DLLs next to it when `FFMPEG_ROOT` points at a shared build.

Multi-GPU and APU systems. On a machine with an integrated GPU and a discrete GPU, device 0 is often the integrated one. Pass `DeviceId=1`, or `--device 1` on the CLI, to select the discrete GPU. `ShowSettings=True` logs the active device name and architecture, and the CLI prints the same in its `[GPU N]` startup line:

```text
QTGMC: GPU device 1 (AMD Radeon RX 7900 XTX, gfx1100) of 2 | Preset=Slower ...
```

When a GPU call fails, the plugin error names the device and, with several GPUs, suggests another `DeviceId`. The note `this build contains no GPU code for that device` means the binary has no kernels for that architecture, which is typical for an older integrated GPU outside the default target list.

TDR timeouts. Windows WDDM resets the GPU when one submission runs longer than `TdrDelay`, 2 seconds by default. Very slow GPUs at 4K with heavy presets can hit this limit and stop with a driver reset. Use a lighter preset or a lower resolution, or raise the `TdrDelay` DWORD value under `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` and reboot.

Y4M on Windows. The CLI switches stdin and stdout to binary mode automatically for `-i -` and `-o -`, so Y4M pipes are never corrupted by CRLF translation. The `.y4m` extension is matched case-insensitively, so `.Y4M` files are treated as Y4M.

### Basic Usage

```python
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin("/path/to/qtgmc-hip/build/libqtgmc_hip.so")

clip = core.lsmas.LWLibavSource("input_1080i.mkv")
clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True)
clip.set_output()
```

More examples:

```python
# Archival: SourceMatch 2, Lossless 1, grain kept
clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=False, SourceMatch=2, Lossless=1, EZKeepGrain=0.8)

# Same-rate output on the second GPU with BWDIF+NNEDI3
clip = core.qtgmc_hip.QTGMC(clip, Preset="Fast", EdiMode="BWDIF+NNEDI3", FPSDivisor=2, DeviceId=1)

# Explicit weights and a log line with the resolved settings
clip = core.qtgmc_hip.QTGMC(clip, TFF=True, WeightsPath="/opt/weights/nnedi3_weights.bin", ShowSettings=True)
```

Pipe the script into an encoder with `vspipe`:

```bash
vspipe -c y4m script.vpy - | ffmpeg -i - -c:v libx265 -crf 18 output_1080p60.mkv
```

### Parameter Mapping

Parameter names follow `havsfunc.QTGMC` and are case-sensitive. String values ignore case, spaces, hyphens, and underscores. Boolean parameters accept `True`, `False`, `1`, or `0`. Defaults match the CLI.

| VapourSynth Parameter | CLI Flag |
| :--- | :--- |
| `Preset` | `--preset` |
| `TR0`, `TR1`, `TR2` | `--tr0`, `--tr1`, `--tr2` |
| `Rep0`, `Rep2` | `--rep0`, `--rep2` |
| `EdiMode` | `--edi` |
| `NNSize`, `NNeurons`, `EdiQual`, `NNPscrn`, `NNEtype` | `--nsize`, `--nns`, `--qual`, `--pscrn`, `--etype` |
| `Sharpness`, `SVThin`, `Border` | `--sharpness`, `--svthin`, `--border` |
| `SubPel`, `BlockSize`, `RefineMotion` | `--subpel`, `--block-size`, `--refine-motion` |
| `Str`, `Amp` | `--luma-str`, `--luma-amp` |
| `SourceMatch`, `Lossless` | `--source-match`, `--lossless` |
| `MatchPreset`, `MatchPreset2` | `--match-preset`, `--match-preset2` |
| `MatchEdi`, `MatchEdi2` | `--match-edi`, `--match-edi2` |
| `MatchTR2`, `MatchEnhance` | `--match-tr2`, `--match-enhance` |
| `NoiseProcess`, `NoisePreset`, `Denoiser` | `--noise-process`, `--noise-preset`, `--denoiser` |
| `EZDenoise`, `EZKeepGrain` | `--ez-denoise`, `--ez-keep-grain` |
| `DenoiseMC` | `--denoise-mc` or `--no-denoise-mc` |
| `NoiseTR`, `Sigma`, `ChromaNoise` | `--noise-tr`, `--sigma`, `--chroma-noise` |
| `GrainRestore`, `NoiseRestore`, `ShowNoise` | `--grain-restore`, `--noise-restore`, `--show-noise` |
| `StabilizeNoise` | `--stabilize-noise` or `--no-stabilize-noise` |
| `FPSDivisor` | `--fps-divisor`, limited to `1` or `2` |
| `TFF` | `--order` |
| `MEFusion`, `FusionMode` | `--me-fusion`, `--fusion-mode` |
| `WeightsPath` | `--nnedi3-weights` |
| `DeviceId` or its alias `device` | `--device` |
| `ShowSettings` | No CLI flag. Logs the resolved settings summary as an information message. |

Parameters available only in the plugin, with `havsfunc` meaning and preset defaults: `Rep1`, `RepChroma`, `SMode`, `SLMode`, `SLRad`, `SOvs`, `Sbb`, `SrchClipPP`, `Overlap`, `SearchParam`, `ChromaMotion`, `TrueMotion`, `Lambda`, `ThSAD1`, `ThSAD2`, `ThSCD1`, `ThSCD2`, and `Precise`.

Value notes:

- `Denoiser` accepts the `havsfunc` names `fft3df`, `dfttest`, and `KNLMeansCL`, which map to the GPU `fft3d`, `dfttest`, and `nlmeans` denoisers.
- `ShowNoise=True` equals `ShowNoise=10.0`, as in `havsfunc`.
- `MEFusion` accepts `off`, `low`, `medium`, or `high`. `FusionMode` accepts `mostdiff`, `median`, or `adaptive`.
- Passing both `DeviceId` and `device` raises an error.

### Key Behaviors and Differences from havsfunc

- Field order: an explicit `TFF` always wins and logs a warning if it conflicts with frame 0 `_FieldBased`. Without `TFF`, `_FieldBased=2` selects TFF and `_FieldBased=1` selects BFF. If `TFF` is missing and `_FieldBased` is absent or `0`, the filter raises an error.
- Color range: frame 0 `_Range` is read first, where `1` is full and `0` is limited. Without it, legacy `_ColorRange` is used, where `0` is full and `1` is limited. With neither, the clip is treated as limited range. The range selects the `DitherLumaRebuild` curve exactly like the CLI.
- Supported formats: constant-format integer YUV 4:2:0, 4:2:2, and 4:4:4 at 8, 10, 12, or 16 bits, such as `YUV420P8`, `YUV422P10`, `YUV420P12`, `YUV422P12`, `YUV444P12`, or `YUV444P16`. Height must be even. RGB, Gray, float, and variable-format clips are rejected. `FPSDivisor` accepts only `1` or `2`.
- Output clip: `FPSDivisor=1` doubles the frame count and frame rate and halves `_DurationNum` over `_DurationDen`. Every output frame gets `_FieldBased=0`, loses `_Field`, and keeps all other properties of its source frame.
- Unsupported `havsfunc` parameters: `FftThreads`, `opencl`, `GlobalNames`, `PrevGlobals`, and `GlobalMotion` are accepted and ignored. `Tuning="None"`, `SubPelInterp=2`, `DCT=0`, `InputType=0`, `ShutterBlur=0`, `ForceTR=0`, and `ProgSADMask=0.0` are accepted only at these defaults; any other value raises an error. `EdiExt` always raises an error, and any `EEDI3` mode in `EdiMode`, `MatchEdi`, or `MatchEdi2` raises an error. Parameters not listed in this section are unknown to VapourSynth and rejected.
- Weights lookup order: `WeightsPath` as a file or directory, then the `QTGMC_WEIGHTS_PATH` environment variable as a file or directory, then the plugin directory and its `qtgmc_hip` subdirectory, then the installed `share/qtgmc-hip` two levels above the plugin and three levels above it for a Debian multiarch `lib/<triplet>/vapoursynth` layout, then the system directories, then paths next to the host executable and the current directory. The system directories are `/usr/share/qtgmc-hip`, `/usr/local/share/qtgmc-hip`, `/usr/lib/vapoursynth`, and `/usr/lib/x86_64-linux-gnu/vapoursynth` on Linux and the `%APPDATA%` and `%ProgramFiles%` VapourSynth plugin folders listed above on Windows. An invalid `WeightsPath` raises an error. Missing weights fall back to `EDI` exactly as in the CLI. The plugin logs a warning for both fallbacks, the preset default `EdiMode` and the `SourceMatch` default `MatchEdi2`, while the CLI warns only for the `MatchEdi2` fallback.
- Seeking: sequential encoding streams frames continuously through the GPU ring. Backward seeks and large forward jumps reset the ring and pre-roll automatically, so every frame is bit-exact with a sequential run in any request order and at any thread count.
- Memory: each filter instance allocates its own GPU ring buffer, so several concurrent instances in one script multiply VRAM use. Plan VRAM for every `QTGMC` call in the script.

---

## 5. Auto-Tune

Auto-Tune analyses the source, tries a few settings on short parts of it, and returns the field order and settings to use. The CLI flags and `core.qtgmc_hip.AutoTune` run the same code and give the same result for the same frames.

```bash
# Print the recommended settings, encode nothing
./build/qtgmc-hip -i input_1080i.mkv --auto-dry-run

# Analyse, then encode with those settings
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p.mkv --auto

# Keep your own choices and save the full report
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p.mkv --auto --preset Medium --order bff --auto-json report.json
```

The report goes to stderr as `[Auto]` lines, followed by a ready-to-use command line and VapourSynth call:

```text
[Auto] Content: interlaced (high confidence)
[Auto] Field order: TFF (high confidence, from content; e = 0.35, 100% of 77 frame pairs agree; flagged TFF)
[Auto] Trial runs: 5 settings on up to 3 clips, noise sigma 0.5, 3.8 s (estimated error against the anchor)
[Auto]   C0 anchor: anchor
[Auto]   C1 SourceMatch 1: -1.6 dB, not a finalist
[Auto]   C2 SourceMatch 2: -3.1 dB, good, but not the best
[Auto]   C3 EdiMode BWDIF+NNEDI3, RefineMotion, SourceMatch 2, Lossless 2: -5.5 dB, selected
[Auto]   C4 Sharpness 0.2: +1.2 dB, worse
[Auto] Confidence: high
CLI: qtgmc-hip -i input_1080i.mkv -o output.mkv --preset Slower --order tff --edi BWDIF+NNEDI3 --refine-motion --source-match 2 --lossless 2
VS:  clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True, EdiMode="BWDIF+NNEDI3", RefineMotion=True, SourceMatch=2, Lossless=2)
```

### CLI Behavior

The flags are listed in section 3. Exit codes:

| Code | `--auto-dry-run` | `--auto` |
| ---: | :--- | :--- |
| `0` | Confident recommendation, `MEDIUM` or `HIGH`. | The encode finished. Check the `[Auto] Confidence` line, since a low-confidence result is encoded too. |
| `1` | Error, such as an unreadable input or contradicting options. | The same, including a missing GPU. |
| `2` | Low confidence. The printed settings are a safe fallback. | Not used. |
| `3` | QTGMC is the wrong tool for this source. | The same. Stops before the output file is opened. |

- Explicit options win. Every QTGMC option you pass is kept, even when its value equals the default, and Auto-Tune only chooses among the rest. With `--order` it keeps your field order and warns when the motion contradicts it.
- `--preset auto` is rejected. A preset is the quality level Auto-Tune builds on, not something it picks, so `--preset Fast --auto` is a valid combination and `--preset auto` would be ambiguous.
- Stdin and other inputs that cannot seek: with `-i -`, Auto-Tune buffers the opening 48, 72, or 96 frames for `fast`, `balanced`, or `thorough`, never more than 512 MiB, then replays them into the encode without losing a frame. Since the rest of the input is unknown, confidence never exceeds `MEDIUM`. Exit code `3` needs high confidence, so a piped progressive or telecined source only prints a warning and `--auto` continues.
- `--auto` needs a GPU and fails before the analysis without one. `--auto-dry-run` works without a GPU and skips the trial runs.

### How the Settings Are Chosen

Stage 1 reads windows spread across the source on the CPU:

- Field order is measured from motion. Clear motion evidence overrides a wrong flag and logs a warning; otherwise the flags decide, then TFF.
- Content is classified as interlaced, progressive, phase-shifted progressive, 3:2 telecine, or hybrid. Phase-shifted means each frame pairs fields of two neighbouring pictures.
- Luma noise is measured as `sigma_V` from the vertical second difference of same-parity fields, in 8-bit code values.

Stage 2 deinterlaces a few short clips on the GPU with your settings as the anchor and up to four alternatives built from `SourceMatch`, `EdiMode`, `RefineMotion`, `Lossless`, and `Sharpness`. Denoising or grain candidates join only on request.

- Score: Stein's unbiased risk estimate, SURE, approximates the error against the clean picture from the known source lines and the measured noise. No reference clip is needed.
- Vetoes: a candidate that adds shimmer, combing, or halos, or that merely copies the source lines, is rejected whatever its score.
- Selection: a candidate must win clearly and consistently across the clips. Otherwise your settings stay.

Without a usable GPU, after a failed trial, or when the clip is too short, too still, or uncertain in field order, the stage 1 result stands: your preset, `Slower` by default, with the detected field order. Selected settings can cost more GPU time than the plain preset, up to about 1.6 times.

Noise. The default grain policy `auto` never denoises. Fine detail can pass for noise, removed grain cannot be restored, and keeping it is a matter of taste. From a noise sigma of about 2 it prints a suggestion calibrated to the measured level, such as `EZDenoise=1.8`, and leaves the decision to you. `denoise` and `keep` add `EZDenoise` or `EZKeepGrain` candidates. When trial runs take place, these must win like any other candidate; without them, the value follows from the measured noise.

Wrong tool. Progressive, phase-shifted, or 3:2 telecined sources detected with high confidence stop with advice instead of an encode. QTGMC would soften progressive frames for no benefit, and telecined film needs field matching and decimation to recover its original frames. Pass `--auto-force` or `Force=True` to continue anyway. Hybrid sources continue at low confidence with settings for the interlaced sections.

Time for a 1920x1080 source on an RX 9070 XT:

| Budget | Windows and Trial Clips | Time |
| :--- | :--- | ---: |
| `fast` | 4 windows of 12 frames, all candidates on 1 clip | 3.0 to 3.4 s |
| `balanced` | 8 windows of 12 frames, all candidates on 1 clip, finalists on up to 3 | 5.9 to 6.2 s |
| `thorough` | 8 windows of 24 frames, all candidates on up to 4 clips | 9.6 to 11.5 s |

### VapourSynth `core.qtgmc_hip.AutoTune`

```python
clip = core.lsmas.LWLibavSource("input_1080i.mkv")
args = core.qtgmc_hip.AutoTune(clip)
clip = core.qtgmc_hip.QTGMC(clip, **args)
clip.set_output()
```

| Parameter | Values and Default | What It Does |
| :--- | :--- | :--- |
| `clip` | Video clip, required | The interlaced source, in any format `QTGMC` accepts. |
| `Budget` | `fast`, `balanced`, `thorough`, default `balanced` | Same as `--auto-budget`. |
| `Grain` | `auto`, `keep`, `denoise`, default `auto` | Same as `--auto-grain`. |
| `ReportPath` | File path | Writes the JSON report, as `--auto-json` does. Also written on a cache hit. |
| `CachePath` | File path | Stores the result and reuses it while nothing relevant changes. Must differ from `ReportPath`. |
| `Force` | Bool, default `False` | Same as `--auto-force`. |
| `DeviceId` or its alias `device` | Integer GPU index, default `0` | GPU for the trial runs. A value other than `0` is also returned, so `QTGMC` uses the same GPU. |
| `TFF`, `Preset`, `SourceMatch`, and the others | As in `QTGMC` | Locked settings. Accepts every parameter that the mapping table in section 4 pairs with a CLI flag. |

- Return value: a dict for `**args` that always holds `Preset` and `TFF`, plus only those settings that differ from their defaults. Pass your own settings to `AutoTune`, not to `QTGMC` next to `**args`, where Python rejects duplicate keywords.
- Plugin-only parameters such as `Rep1` or `SLMode`, and `ShowSettings`, are not accepted by `AutoTune`. Add them to the `QTGMC` call.
- Log: the report and a `clip = core.qtgmc_hip.QTGMC(...)` line to paste are logged as an information message, which `vspipe` prints to stderr. Low confidence does not raise an error.
- Wrong-tool sources raise a `vs.Error` with advice unless `Force=True`.
- Analysis runs while the script is evaluated, so every script reload repeats it unless `CachePath` is set.

`CachePath` notes:

- The key covers frame size, format, color range, length, frame rate, budget, grain policy, `Force`, all locked settings, the device, the path, size, and modification time of the weights file, and a sparse fingerprint of source frames. Any change measures again and replaces the entry.
- One file holds one result. Use a separate file per source.
- A hit takes about 0.4 to 1.8 ms at 1920x1080 plus the time the source filter needs to decode the fingerprint frames.
- Results without a GPU or from failed trial runs are not cached, so a later run with a working GPU can improve on them.
- Only an Auto-Tune cache, an empty file, or a missing file is written. Other files, directories, and devices are left alone with a warning. A symbolic link stays in place and its target is updated.

### StaxRip on Windows with Auto-Tune

Keep the plugin in its own folder, such as `C:\tools\qtgmc-hip\vapoursynth`, with `qtgmc_hip.dll`, its `qtgmc_hip` weights folder, and any HIP runtime DLLs side by side, and load it with `LoadPlugin`. Portable StaxRip loads every DLL in `Settings\Plugins\VapourSynth` as a plugin, so runtime DLLs such as `amdhip64_<N>.dll` placed there break every script.

One-shot workflow, recommended. Settings are measured once and stay fixed for the project:

1. Save this as `tune.vpy` with your source:

```python
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin(r"C:\tools\qtgmc-hip\vapoursynth\qtgmc_hip.dll")
clip = core.lsmas.LWLibavSource(r"D:\video\input_1080i.mkv")
core.qtgmc_hip.AutoTune(clip)
clip.set_output()
```

2. Run `vspipe --info tune.vpy -` in a terminal and copy the printed `clip = core.qtgmc_hip.QTGMC(...)` line. A CLI built with FFmpeg prints the same line with `--auto-dry-run`.
3. In StaxRip, switch the project to VapourSynth, right-click the filter list, open `Profiles...`, and add an entry with that line under the existing `[Field]` section. Indent the code by four spaces:

```text
Deinterlace | QTGMC HIP =
    core.std.LoadPlugin(r"C:\tools\qtgmc-hip\vapoursynth\qtgmc_hip.dll")
    clip = core.qtgmc_hip.QTGMC(clip, Preset="Slower", TFF=True, SourceMatch=2)
```

Cached workflow. One profile tunes every source by itself. StaxRip evaluates the script again when filters change, for the preview, and for the encode; without `CachePath` each evaluation would repeat the probe of about 6 seconds:

```text
Deinterlace | QTGMC HIP Auto =
    core.std.LoadPlugin(r"C:\tools\qtgmc-hip\vapoursynth\qtgmc_hip.dll")
    args = core.qtgmc_hip.AutoTune(clip, CachePath=r"%source_temp_file%_autotune.cache", ReportPath=r"%source_temp_file%_autotune.json")
    clip = core.qtgmc_hip.QTGMC(clip, **args)
```

- StaxRip replaces `%source_temp_file%` with a path in the temp folder of the source, so each source gets its own cache.
- StaxRip shows script errors but not information messages. Read the chosen settings and warnings in the `ReportPath` file.
- Changing a filter ahead of this one, such as the crop, changes the clip and triggers one new analysis.
- Do not resize vertically or change the frame rate before `AutoTune`, since both destroy the field structure.

Dual-GPU systems: device 0 is often the integrated GPU. Pass `DeviceId=1` to `AutoTune`; it comes back in `**args`, so `QTGMC` runs on the same GPU. In the one-shot workflow the printed line already contains it.

Input formats: the Windows CI package ships a Y4M-only CLI, so its `--auto-dry-run` cannot open MKV, TS, or DVD files. `core.qtgmc_hip.AutoTune` works on any clip a VapourSynth source filter can open, so StaxRip needs no FFmpeg build of the CLI.

---

## 6. How Key Setting Groups Work

### Spatial Interpolation and `--edi`

- `BWDIF+NNEDI3`: best general-purpose choice for clean real-world SD, HD, and 4K footage. Weaves static regions across four fields for full vertical detail and switches to GPU `NNEDI3` on moving edges.
- `NNEDI3`: pure neural spatial interpolator matching `znedi3`. Default for `Placebo` through `SuperFast` when `nnedi3_weights.bin` is found. Best for anime, crisp 2D graphics, and noisy VHS where temporal weaving can mistake noise for static detail.
- `BWDIF+EDI` and `EDI`: use the built-in structure-tensor cubic `EDI` interpolator when `nnedi3_weights.bin` is absent.
- `BWDIF`: standalone GPU four-field BWDIF. Fast and sharp on static detail, softer on moving diagonals than `BWDIF+NNEDI3`.
- `RepYadif` vs `Yadif`: `Yadif` runs raw four-field Yadif mode 3 untouched on both luma and chroma. `RepYadif`, the `UltraFast` default, runs Yadif mode 3 plus luma-only Repair mode 2 against the Bob clip while leaving U and V untouched, suppressing stray luma artifacts.
- `Bob`: Catmull-Rom field bobbing, default for `Draft`.
- Tuning `NNEDI3`: raise `--nns 2` or `--qual 2` for cleaner anime diagonals; keep `--pscrn 2` for speed/quality balance or set `--pscrn 0` to run the network on every pixel; `--etype 1` selects MSE-trained weights over default ABS `0`.

### SourceMatch 1-3 and Lossless 1-2

SourceMatch compares the motion-compensated deinterlaced frame against original source scanlines and recovers softened detail without reintroducing combing.

- Exact pipeline order:
  - Level 1: `errorAdjust1` computes `match1Update` from `Source` and the `TR1` output, or passes `Source` directly when `--tr1 0` -> `MatchEdi` interpolates `match1Update` -> `MatchTR1` binomial MDegrain produces `match1`.
  - Level 2: `match1Shp` pre-sharpens `match1` via `--match-enhance` -> `MakeDiff` against `Source` at `+128` -> `MatchEdi2` -> `MatchTR2` MDegrain produces `match2`, or skips MDegrain directly to `match2Edi` when `--match-tr2 0` -> `AddDiff` merges detail back.
  - Level 3: when `--match-tr2 > 0`, `errorAdjust2` extrapolates `match2Edi` vs `match2` -> second `MatchTR2` MDegrain -> `AddDiff`.
- Parameter swap: with `--source-match >= 1`, your `--edi`, `--nsize`, `--nns`, and `--qual` move to the base `MatchEdi` stage, while `--match-preset` and `--match-edi` drive the initial main interpolation pass.
- Defaults and fallbacks: `--match-preset` defaults 3 steps faster than `--preset` and cannot be slower than `--preset`; `--match-preset2` defaults 2 steps faster than `--match-preset`. `--match-edi` defaults to `--edi` or `Yadif` at `UltraFast`. `--match-edi2` defaults to `NNEDI3` or `Bob` at `UltraFast`; if `nnedi3_weights.bin` is missing and nothing else strictly requires `NNEDI3`, default `MatchEdi2` falls back to `EDI` with a `[Warning]`. Inside `MatchEdi` and `MatchEdi2`, four-field modes fall back spatially: `BWDIF+NNEDI3` uses `NNEDI3`, and `BWDIF`, `BWDIF+EDI`, `Yadif`, and `RepYadif` use `EDI`.
- Interactions and limits: enabling `--source-match >= 1` raises a preset `TR2=0` to `1` unless you explicitly pass `--tr2 0`, lowers default `--sharpness` from `1.0` to `0.2`, and disables `SLMode`. `--source-match >= 1` is incompatible with `--preset Draft` and `--me-fusion`; either combination exits with `[Error]`.
- Lossless modes: `--lossless 0` smooths all scanlines for minimum shimmer. `--lossless 1` injects exact original scanlines at the very end for maximum contrast on small text and highlights. `--lossless 2` injects source scanlines before resharpening for a softer blend.

### Noise Processing, Grain Restoration, and `--stabilize-noise`

- Shortcuts: `--ez-denoise` runs `NoiseProcess=1` with `sigma` equal to the given value and zero restore weights. `--ez-keep-grain` runs `NoiseProcess=2` with `sigma` equal to 4x the given value, `grain_restore = 0.3 * sqrt` of strength, and `noise_restore = 0.1 * sqrt` of strength. Do not pass both together.
- Manual mode: `--noise-process 0` turns noise handling off, which is required on `Placebo` and `VerySlow` if you want to skip their default `NoiseProcess=2`. Manual restore defaults are `0.7` / `0.3` for `NoiseProcess=1` and `0.3` / `0.1` for `NoiseProcess=2`.
- Denoisers: `fft3d` for fast light digital noise, `dfttest` for clean moderate-to-heavy TV/DVD/VHS noise, `nlmeans` for heavy analog or low-light noise preserving texture. Add `--chroma-noise` for colored analog speckling. Use `--show-noise 8.0` to check whether real edges leak into the extracted noise before encoding.
- `--stabilize-noise` rule: active only when `NoiseProcess > 0` and `grain_restore + noise_restore > 0`. Bare `--ez-denoise` leaves both restore weights at `0.0`, so stabilization stays off and `[Config]` prints `Stab=0`.
- `NoiseProcess=1` source-line rule: when `NoiseProcess=1` is active, both `--source-match` and `--lossless` take their source scanlines from the denoised clip rather than raw noisy input so stripped noise is not re-injected.

| `--noise-preset` | Default `--denoiser` | Default `DenoiseMC` | Default `--noise-tr` | Default `--stabilize-noise` |
| :--- | :--- | :--- | ---: | :--- |
| `Faster` | `fft3d` | Off | 0 | Off |
| `Fast` | `fft3d` | Off | 1 | Off |
| `Medium` | `dfttest` | Off | 1 | On |
| `Slow` | `dfttest` | On | 1 | On |
| `Slower` | `dfttest` | On | 2 | On |

### Motion Estimation, `DitherLumaRebuild`, `TR0`, and ME Fusion

- Block size and refinement: use `--block-size 16` for SD/HD and `32` for 4K UHD. `--subpel 2` fits most footage; `4` helps slow smooth pans. `--refine-motion` runs a half-block `MRecalculate` pass for cleaner moving boundaries and is automatically disabled when `--me-fusion` is active.
- `DitherLumaRebuild`: boosts dark-region contrast on the internal motion-search clip only, using `--luma-str 2.0` and `--luma-amp 0.0625` by default. Limited or unspecified FFmpeg inputs and Y4M inputs without `XCOLORRANGE=FULL` use the TV-range curve plus TV-to-PC search chroma expansion when `ChromaMotion` is on; full-range PC inputs including Y4M with `XCOLORRANGE=FULL` use the PC-range curve without chroma expansion. Pass `--luma-str 1.0` to disable it.
- `TR0` scene-cut detection: GPU frame-level mean luma difference against threshold `28/255` excludes cross-cut neighbors from the `TR0` binomial pre-filter.
- `ChromaMotion`: enabled on `Slower`, `VerySlow`, and `Placebo` as `CM=1`. Includes U/V planes in block matching and scales internal `th_scd1`, `th_sad1`, and `th_sad2` thresholds by `1.5x` per MVTools conventions.
- Multi-pass ME Fusion: `--me-fusion` shares spatial EDI and pyramids across parallel ME branches: `low` runs 2 branches `bs=8,16` with `PP`; `medium` runs 4 branches across `bs=8,16` and `PP`/`NoPP`; `high` runs 8 branches adding `TrueMotion` on/off. `--fusion-mode` chooses `mostdiff`, `median`, or outlier-rejected `adaptive`. Cannot be combined with `--source-match >= 1`; pair with `--lossless 1` instead.

---

## 7. Practical Recipes

Settings chosen from the source itself, see section 5:

```bash
./build/qtgmc-hip -i input_1080i.mkv -o output_1080p.mkv --auto
```

Clean broadcast or DVD:

```bash
./build/qtgmc-hip -i broadcast_1080i.mkv -o broadcast_1080p60.mkv \
  --preset Slower --edi BWDIF+NNEDI3 --crf 16
```

Archival high-detail with SourceMatch 2 and Lossless FFV1, or swap `--codec ffv1` for `--crf 14`:

```bash
./build/qtgmc-hip -i master_1080i.ts -o master_1080p60.mkv \
  --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --refine-motion --lossless 1 --codec ffv1
```

Maximum SourceMatch 3 with wider refined temporal radius:

```bash
./build/qtgmc-hip -i master_1080i.mkv -o master_sm3.mkv \
  --preset Slower --source-match 3 --match-tr2 2 --match-edi2 NNEDI3 --crf 14
```

Noisy VHS, Hi8, or MiniDV capture, swapping `--order bff` to `tff` if needed or `nlmeans --ez-denoise 3.5` for heavy static:

```bash
./build/qtgmc-hip -i vhs_capture.mkv -o vhs_clean.mkv \
  --order bff --preset Slower --edi NNEDI3 --nns 2 \
  --ez-denoise 2.5 --denoiser dfttest --noise-preset Slow --chroma-noise \
  --source-match 1 --border --svthin 0.5 --crf 14
```

Film grain preservation with stabilized grain restoration:

```bash
./build/qtgmc-hip -i film_1080i.mkv -o film_1080p60.mkv \
  --preset Slower --edi BWDIF+NNEDI3 --source-match 2 --refine-motion --lossless 1 \
  --ez-keep-grain 0.8 --noise-preset Medium --stabilize-noise --crf 14
```

Fast sports and complex cross-motion using 4-branch ME Fusion and Lossless:

```bash
./build/qtgmc-hip -i sports_1080i.mkv -o sports_1080p60.mkv \
  --preset Slower --edi BWDIF+NNEDI3 --me-fusion medium --fusion-mode adaptive --lossless 1 --crf 14
```

Anime and sharp 2D animation with 64-neuron dual-pass `NNEDI3`:

```bash
./build/qtgmc-hip -i anime_dvd.mkv -o anime_clean.mkv \
  --preset Slower --edi NNEDI3 --nsize 1 --nns 2 --qual 2 \
  --source-match 2 --sharpness 0.5 --svthin 0.5 --crf 14
```

Fast 4K UHD conversion with 32x32 motion blocks:

```bash
./build/qtgmc-hip -i input_4k.mkv -o output_4k.mkv \
  --preset Fast --edi BWDIF+NNEDI3 --block-size 32 --crf 16
```

Same-rate 25p or 29.97p output:

```bash
./build/qtgmc-hip -i input_2997i.mp4 -o output_2997p.mp4 --preset Medium --fps-divisor 2 --crf 16
```

Pipe 10-bit Y4M to `libx265`, or pipe 4K Y4M to Linux VAAPI HEVC:

```bash
ffmpeg -i input_1080i.mkv -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
  | ./build/qtgmc-hip -i - -o - --preset Slower \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx265 -crf 18 output_10bit.mkv

./build/qtgmc-hip -i input_4k.mkv -o - --preset Fast --edi BWDIF+NNEDI3 --block-size 32 \
  | ffmpeg -f yuv4mpegpipe -i - -vaapi_device /dev/dri/renderD128 \
    -vf 'format=nv12,hwupload' -c:v hevc_vaapi -qp 18 output_4k_hevc.mp4
```

Synthetic GPU benchmark with stage profiling:

```bash
./build/qtgmc-hip --benchmark --profile --preset Slower --bench-size 1920x1080 --bench-frames 120
```

---

## 8. RX 9070 XT Performance and Ring Reference

Measured with `--benchmark --preset Slower` on an AMD Radeon RX 9070 XT. Reference PSNR is measured on the 360p Jellyfish 300-frame clip against progressive ground truth. When `--source-match 0` is used, SourceMatch allocates zero sub-ring VRAM `sm=0/0/0`.

| SourceMatch | 640x360 Out-FPS | 1280x720 Out-FPS | 1920x1080 Out-FPS | `[Ring]` Allocation | 360p Reference PSNR |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `SM0` | 779 | 331 | 166 | `ring=11 src=8 sm=0/0/0` | 38.52 dB |
| `SM1` | 712 | 291 | 145 | `ring=13 src=9 sm=6/0/0` | 38.96 dB |
| `SM2` | 613 | 262 | 130 | `ring=14 src=9 sm=6/4/0` | 39.19 dB |
| `SM3` | 571 | 242 | 121 | `ring=15 src=10 sm=6/4/4` | 39.15 dB |

---

## 9. Troubleshooting

- Missing `nnedi3_weights.bin`: omitted `--edi` silently falls back to `EDI`; `--edi EDI --source-match 2` falls back default `MatchEdi2` to `EDI` with a `[Warning]`; explicit `NNEDI3` requests exit with `[Error]` until weights are placed in a searched path or passed via `--nnedi3-weights`.
- Back-and-forth jerky motion: field order is inverted. Check `[Input]` and rerun with `--order bff` or `--order tff`.
- Auto-Tune stops with exit code `3` or a `vs.Error`: the source is progressive or telecined. Follow the printed advice, or pass `--auto-force` or `Force=True` if the detection is wrong.
- Auto-Tune reports low confidence: too little moves, or the evidence is mixed. Check the result for judder and set `--order` yourself, or try `--auto-budget thorough`.
- Rejected flag combinations: `--source-match >= 1` rejects `--preset Draft`, `--match-preset` slower than `--preset`, and `--me-fusion`. Use `--preset UltraFast` or better for SourceMatch, or pair `--me-fusion` with `--lossless 1`.
- Rejected values: out-of-range numbers, `nan`, `inf`, and malformed values such as `2abc` exit with `[Error]` instead of being clamped. The VapourSynth plugin raises an error naming the matching argument.
- Damaged input: corrupt FFmpeg packets are skipped with a `[Warning]` and a total at the end. Each skipped packet shortens the output, so audio remuxed from the source drifts out of sync after the damage. A truncated or corrupt Y4M stream, or an FFmpeg read error, writes every complete frame before the damage, then exits with `[Error]`.
- Same input and output file: rejected with `[Error]` to protect the source, including symlinks, hard links, and `file:` paths. Shell redirection cannot be checked: `-i - -o clip.y4m < clip.y4m` still truncates `clip.y4m`.
- Y4M range and tags: verify `It`/`Ib` or pass `--order` explicitly. `XCOLORRANGE=FULL` in the header selects PC range automatically; for untagged full-range Y4M streams, pass `--luma-str 1.0` to disable TV-range luma rebuild.
- Verifying resolved settings: inspect `[Config]` at startup. Under SourceMatch, `EdiMode` reflects the swapped `MatchPreset` while `SM: MatchEdi` holds your base `--edi` settings; active noise processing prints `Noise=` with `Stab=1` when stabilization is active.
- Dimmed 1-pixel highlights or tiny text: add `--lossless 1`, or use `--preset Fast --edi BWDIF+NNEDI3`.
- Shimmering thin horizontal lines: keep `--lossless 0` with `--preset Slower --source-match 2 --svthin 0.5`.
- Flickering top or bottom scanlines: add `--border`.
- Ringing halos on sharp edges: lower `--sharpness` to `0.2` or `0.0`.
- Over-smoothed faces after denoising: lower `--ez-denoise`, add `--grain-restore 0.3`, or switch to `--ez-keep-grain 0.7`.
- VapourSynth error about missing field order: the clip has no `_FieldBased` tag. Pass `TFF=True` or `TFF=False`, or tag the clip with `core.std.SetFieldBased`.
- Windows plugin fails to load or reports `no GPU device found`: check that `amdhip64_<N>.dll` is in `System32` or next to `qtgmc_hip.dll` for AMD builds, that the NVIDIA driver is installed for CUDA builds, and that the Visual C++ x64 redistributable is present. Copying DLLs into a `PATH` folder does not help the plugin.
- Windows driver reset during long frames: see the `TdrDelay` note in section 4.
- VapourSynth runs out of VRAM: reduce the number of `QTGMC` calls in the script, since each instance holds its own GPU ring, or pick a lighter preset.
- Slow real encode despite fast `--benchmark`: run `--profile` to check whether CPU encoding is the bottleneck, then pipe `-o -` to a faster or hardware encoder.
