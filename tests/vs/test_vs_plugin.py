#!/usr/bin/env python3
"""qtgmc_hip VapourSynth plugin validation suite (VS-3).

Functional groups (gates 1-7) run by default; gate 8 (throughput benchmark) runs a short smoke
measurement unless --bench is given.

  G1  CLI vs VS bit-exact plane md5 (same Y4M input, same explicit WeightsPath)
  G2  random seek on fresh cores == sequential md5
  G3  short clips (1/2/3 frames) + EOF flush, CLI bit-exact
  G4  8/10/12/16-bit x 4:2:0/4:2:2/4:4:4 (CLI bit-exact) + non-trivial strides (Crop/AddBorders)
  G5  frame properties: _FieldBased, _Range/_ColorRange, _Duration*, colour/SAR passthrough, _Field
  G6  multi-instance concurrency (std.Interleave, prefetching frames())
  G7  lifecycle: 20x fresh core / LoadPlugin / 30 frames / destroy (VRAM stable), vspipe exit code
  G8  vspipe -p throughput (num_threads 1/4/12) vs CLI (--benchmark and Y4M pipe)
  G9  argument / format validation: K4 rejections, WeightsPath, DeviceId+device, unsupported
      formats, overflow-safe double-rate _Duration / fps rationals
  G10 AutoTune: QTGMC(clip, **AutoTune(clip)), same report and trial runs as the CLI, UTF-8 ReportPath, Force, CachePath,
      progressive / telecined clips rejected (accuracy: tests/autotune/validate_autotune.py)

Every test prints one [PASS]/[FAIL] line; the exit code is non-zero when anything failed.

Cross-platform entry point (Linux and Windows):  python tests/vs/test_vs_plugin.py [options]
  --plugin/--cli/--weights default to the build tree (build/ or build/Release/; qtgmc_hip.dll and
  qtgmc-hip.exe on Windows), --workdir defaults to a temporary directory removed on exit.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import ctypes
import gc
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import vapoursynth as vs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from y4m_source import (Y4MFile, load_plugin, planes_clip, synthetic_frames,  # noqa: E402
                        vsframe_md5, write_y4m, y4m_clip, y4m_md5s)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
IS_WINDOWS = sys.platform == "win32"
# Text output of vspipe / the CLI / ffmpeg is UTF-8; never decode it with the locale code page (cp1252)
UTF8 = {"encoding": "utf-8", "errors": "replace"}
# --altsearchpath (Windows dev builds only): LoadPlugin(..., altsearchpath=True), also in .vpy scripts
ALTSEARCHPATH = False


def _default_artifact(repo_root: str, unix_name: str, win_name: str) -> str:
    """Build artifact path: build/<name>, else build/Release/<name> (multi-config generators)."""
    name = win_name if IS_WINDOWS else unix_name
    candidates = [os.path.join(repo_root, "build", name), os.path.join(repo_root, "build", "Release", name)]
    return next((c for c in candidates if os.path.exists(c)), candidates[0])

# ----------------------------------------------------------------------------
# Result bookkeeping
# ----------------------------------------------------------------------------
RESULTS = {"pass": 0, "fail": 0}
FAILED: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> bool:
    if cond:
        RESULTS["pass"] += 1
        print(f"[PASS] {label}" + (f" :: {detail}" if detail else ""), flush=True)
    else:
        RESULTS["fail"] += 1
        FAILED.append(label)
        print(f"[FAIL] {label}" + (f" :: {detail}" if detail else ""), flush=True)
    return cond


def info(msg: str) -> None:
    print(f"       {msg}", flush=True)


def md5_cmp(a: list[str], b: list[str]) -> tuple[bool, str]:
    """Compare two md5 lists: (equal, 'k/n bit-exact[, first mismatch i]')."""
    n = max(len(a), len(b))
    same = sum(1 for x, y in zip(a, b) if x == y)
    ok = len(a) == len(b) and same == n and n > 0
    detail = f"{same}/{n} frames bit-exact"
    if len(a) != len(b):
        detail += f" (frame count {len(a)} vs {len(b)})"
    if not ok:
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        detail += f", first mismatch at {first}"
    return ok, detail


# ----------------------------------------------------------------------------
# Fresh VapourSynth cores (one environment per test, destroyed afterwards)
# ----------------------------------------------------------------------------
class _FreshPolicy(vs.EnvironmentPolicy):
    def __init__(self) -> None:
        self.api = None
        self.current = None

    def on_policy_registered(self, special_api) -> None:
        self.api = special_api

    def on_policy_cleared(self) -> None:
        self.api = None

    def get_current_environment(self):
        return self.current

    def set_environment(self, environment):
        previous = self.current
        self.current = environment
        return previous

    def is_alive(self, environment) -> bool:
        return environment is not None


_POLICY: _FreshPolicy | None = None


class CoreCtx:
    """A new VSCore with the plugin loaded and a log collector."""

    def __init__(self, core: vs.Core, plugin: str) -> None:
        self.core = core
        self.logs: list[tuple[int, str]] = []
        self._h = core.add_log_handler(lambda mt, msg: self.logs.append((int(mt), msg)))
        load_plugin(core, plugin, altsearchpath=ALTSEARCHPATH)   # tolerates an autoloaded copy

    def messages(self, min_level: int = vs.MESSAGE_TYPE_WARNING) -> list[str]:
        return [m for t, m in self.logs if t >= min_level]


@contextlib.contextmanager
def fresh_core(plugin: str, threads: int | None = None):
    global _POLICY
    if _POLICY is None:
        _POLICY = _FreshPolicy()
        vs.register_policy(_POLICY)
    data = _POLICY.api.create_environment()
    previous = _POLICY.current
    _POLICY.current = data
    ctx = None
    try:
        core = vs.core.core
        if threads:
            core.num_threads = threads
        ctx = CoreCtx(core, plugin)
        del core
        yield ctx
    finally:
        if ctx is not None:
            with contextlib.suppress(Exception):
                ctx.core.remove_log_handler(ctx._h)
            ctx.core = None
        ctx = None
        _POLICY.current = previous
        gc.collect()
        _POLICY.api.destroy_environment(data)
        del data
        gc.collect()


# ----------------------------------------------------------------------------
# Suite configuration
# ----------------------------------------------------------------------------
class Suite:
    def __init__(self, args: argparse.Namespace) -> None:
        self.plugin = os.path.abspath(args.plugin)
        self.cli = os.path.abspath(args.cli)
        self.weights = os.path.abspath(args.weights)
        self.work = os.path.abspath(args.workdir)
        self.vspipe = args.vspipe
        self.jobs = args.jobs
        self.clip_y4m = os.path.join(self.work, "clip60.y4m")
        self.args = args
        self._cli_cache: dict[tuple, list[str]] = {}
        self._vs_cache: dict[tuple, list[str]] = {}

    # ---- input clip ----
    def prepare_clip(self) -> None:
        src = self.args.clip
        if src and os.path.exists(src) and shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-frames:v", "60",
                   "-f", "yuv4mpegpipe", "-strict", "-1", self.clip_y4m]
            subprocess.run(cmd, check=True)
            try:
                rel = os.path.relpath(src, REPO)
            except ValueError:   # Windows: clip on another drive than the repository
                rel = src
            info(f"test clip: first 60 frames of {rel}")
        else:
            info(f"test clip {src!r} or ffmpeg unavailable: using a synthetic 640x360 interlaced clip")
            frames = synthetic_frames(640, 360, 8, "420", 60)
            write_y4m(self.clip_y4m, frames, 640, 360, 8, "420", 30000, 1001, "t")
        with Y4MFile(self.clip_y4m) as y:
            info(f"Y4M: {y.width}x{y.height} {y.layout} {y.bits}-bit I{y.interlace} "
                 f"F{y.fps_num}:{y.fps_den}, {y.num_frames} frames")

    # ---- CLI ----
    def cli_md5s(self, y4m: str, cli_args: list[str]) -> list[str]:
        key = (y4m, tuple(cli_args))
        if key not in self._cli_cache:
            out = os.path.join(self.work, f"cli_{abs(hash(key)):x}.y4m")
            cmd = [self.cli, "-i", y4m, "-o", out, "--nnedi3-weights", self.weights, *cli_args]
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, **UTF8)
            if r.returncode != 0:
                raise RuntimeError(f"CLI failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
            md5s = y4m_md5s(out)
            os.unlink(out)
            self._cli_cache[key] = md5s
        return self._cli_cache[key]

    def cli_batch(self, jobs: list[tuple[str, list[str]]]) -> dict[tuple, list[str] | Exception]:
        """Run CLI jobs in parallel (separate processes): {(y4m, tuple(args)): md5s | error}."""
        res: dict[tuple, list[str] | Exception] = {}
        with cf.ThreadPoolExecutor(max_workers=self.jobs) as ex:
            futs = {ex.submit(self.cli_md5s, y, a): (y, tuple(a)) for y, a in jobs}
            for f, key in futs.items():
                try:
                    res[key] = f.result()
                except Exception as e:  # noqa: BLE001
                    res[key] = e
        return res

    # ---- VS ----
    def qtgmc(self, ctx: CoreCtx, clip: vs.VideoNode, **kw) -> vs.VideoNode:
        kw.setdefault("WeightsPath", self.weights)
        return ctx.core.qtgmc_hip.QTGMC(clip, **kw)

    def src(self, ctx: CoreCtx, y4m: str | None = None, **kw) -> vs.VideoNode:
        return y4m_clip(ctx.core, y4m or self.clip_y4m, **kw)


def seq_md5s(node: vs.VideoNode) -> list[str]:
    return [vsframe_md5(f) for f in node.frames(close=True)]


def kwstr(kw: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in kw.items()) or "(defaults)"


# ============================================================================
# G1  CLI vs VS bit-exact
# ============================================================================
G1_MATRIX: list[tuple[dict, list[str]]] = [
    ({"Preset": "Slower"},                                     ["--preset", "Slower"]),
    ({"Preset": "Fast"},                                       ["--preset", "Fast"]),
    ({"Preset": "UltraFast"},                                  ["--preset", "UltraFast"]),
    ({"Preset": "Draft"},                                      ["--preset", "Draft"]),
    ({"Preset": "Slower", "SourceMatch": 0},                   ["--preset", "Slower", "--source-match", "0"]),
    ({"Preset": "Slower", "SourceMatch": 1},                   ["--preset", "Slower", "--source-match", "1"]),
    ({"Preset": "Slower", "SourceMatch": 2, "MatchTR2": 0},    ["--preset", "Slower", "--source-match", "2", "--match-tr2", "0"]),
    ({"Preset": "Slower", "SourceMatch": 2, "MatchTR2": 1},    ["--preset", "Slower", "--source-match", "2", "--match-tr2", "1"]),
    ({"Preset": "Slower", "SourceMatch": 2, "MatchTR2": 2},    ["--preset", "Slower", "--source-match", "2", "--match-tr2", "2"]),
    ({"Preset": "Slower", "SourceMatch": 3, "MatchTR2": 0},    ["--preset", "Slower", "--source-match", "3", "--match-tr2", "0"]),
    ({"Preset": "Slower", "SourceMatch": 3, "MatchTR2": 1},    ["--preset", "Slower", "--source-match", "3", "--match-tr2", "1"]),
    ({"Preset": "Slower", "SourceMatch": 3, "MatchTR2": 2},    ["--preset", "Slower", "--source-match", "3", "--match-tr2", "2"]),
    ({"Preset": "Slower", "EZDenoise": 2.0, "NoisePreset": "Slow"},
     ["--preset", "Slower", "--ez-denoise", "2.0", "--noise-preset", "Slow"]),
    ({"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True},
     ["--preset", "Slower", "--ez-keep-grain", "1.0", "--noise-preset", "Slow", "--stabilize-noise"]),
    ({"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": False},
     ["--preset", "Slower", "--ez-keep-grain", "1.0", "--noise-preset", "Slow", "--no-stabilize-noise"]),
    ({"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True, "FPSDivisor": 2},
     ["--preset", "Slower", "--ez-keep-grain", "1.0", "--noise-preset", "Slow", "--stabilize-noise",
      "--fps-divisor", "2"]),
    ({"Preset": "Slower", "MEFusion": "medium"},               ["--preset", "Slower", "--me-fusion", "medium"]),
    ({"Preset": "Slower", "Border": True},                     ["--preset", "Slower", "--border"]),
    ({"Preset": "Slower", "Lossless": 1},                      ["--preset", "Slower", "--lossless", "1"]),
    ({"Preset": "Slower", "Lossless": 2},                      ["--preset", "Slower", "--lossless", "2"]),
    ({"Preset": "Slower", "FPSDivisor": 1},                    ["--preset", "Slower", "--fps-divisor", "1"]),
    ({"Preset": "Slower", "FPSDivisor": 2},                    ["--preset", "Slower", "--fps-divisor", "2"]),
    ({"Preset": "Fast", "FPSDivisor": 2},                      ["--preset", "Fast", "--fps-divisor", "2"]),
    ({"Preset": "Slower", "SVThin": 0.7},                      ["--preset", "Slower", "--svthin", "0.7"]),
    ({"Preset": "Slower", "Rep0": 14, "Rep2": 21},             ["--preset", "Slower", "--rep0", "14", "--rep2", "21"]),
    ({"Preset": "Slower", "EZDenoise": 2.0, "ShowNoise": 8.0},
     ["--preset", "Slower", "--ez-denoise", "2.0", "--show-noise", "8"]),
    *(({"Preset": "Slower", "EdiMode": m}, ["--preset", "Slower", "--edi", m])
      for m in ("BWDIF+NNEDI3", "BWDIF+EDI", "EDI", "BWDIF", "Yadif", "RepYadif", "Bob")),
]

# Plugin-only sharpness limiting modes (no CLI flag): distinct outputs, right length
G1_VS_ONLY: list[dict] = [
    {"Preset": "Slower", "SLMode": 1}, {"Preset": "Slower", "SLMode": 1, "SLRad": 2},
    {"Preset": "Slower", "SLMode": 3}, {"Preset": "Slower", "SLMode": 3, "SLRad": 2},
    {"Preset": "Slower", "SLMode": 4}, {"Preset": "Slower", "SLMode": 2, "SLRad": 3},
]


def g1_cli_vs(s: Suite) -> None:
    print("\n=== G1: CLI vs VS bit-exact plane md5 ===", flush=True)
    cli = s.cli_batch([(s.clip_y4m, a) for _, a in G1_MATRIX])
    with fresh_core(s.plugin) as ctx:
        src = s.src(ctx)
        for kw, a in G1_MATRIX:
            label = f"G1 {kwstr(kw)}"
            ref = cli[(s.clip_y4m, tuple(a))]
            if isinstance(ref, Exception):
                check(False, label, f"CLI error: {ref}")
                continue
            try:
                got = seq_md5s(s.qtgmc(ctx, src, **kw))
            except vs.Error as e:
                check(False, label, f"VS error: {e}")
                continue
            ok, detail = md5_cmp(got, ref)
            check(ok, label, detail)
            s._vs_cache[tuple(sorted(kw.items()))] = got
    # sanity: the parameters reach the pipeline (only the explicit defaults may repeat Slower)
    slower = s._vs_cache.get((("Preset", "Slower"),))
    same = [kwstr(kw) for kw, _ in G1_MATRIX[1:] if s._vs_cache.get(tuple(sorted(kw.items()))) == slower]
    check(sorted(same) == sorted(["Preset=Slower SourceMatch=0", "Preset=Slower FPSDivisor=1"]),
          "G1 sanity: every non-default configuration changes the output",
          f"identical to Slower: {same}")
    with fresh_core(s.plugin) as ctx:
        src = s.src(ctx)
        outs = [slower] + [seq_md5s(s.qtgmc(ctx, src, **kw)) for kw in G1_VS_ONLY]
        distinct = len({tuple(o) for o in outs})
        check(distinct == len(outs) and all(len(o) == 2 * src.num_frames for o in outs),
              "G1 SLMode 1/2/3/4 x SLRad: complete, pairwise distinct outputs", f"{distinct}/{len(outs)} distinct")


# ============================================================================
# G2  random seek
# ============================================================================
def measure_window(s: Suite, kw: dict, n: int) -> tuple[int, int]:
    """Input frames requested by a fresh instance for output n: (min, max)."""
    seen: list[int] = []
    with Y4MFile(s.clip_y4m) as y, fresh_core(s.plugin) as ctx:
        def planes(k: int):
            seen.append(k)
            return y.planes(k)
        src = planes_clip(ctx.core, planes, y.num_frames, y.width, y.height, y.vs_format,
                          y.fps_num, y.fps_den, {"_FieldBased": 2})
        node = s.qtgmc(ctx, src, **kw)   # create() reads frame 0 itself (field order / range)
        seen.clear()
        node.get_frame(n)
        del node, src
    return min(seen), max(seen)


def seek_order(total: int, p_out: int, seed: int) -> list[int]:
    """50 requests mixing every access pattern the scheduler distinguishes."""
    rng = np.random.default_rng(seed)
    order: list[int] = []
    n = total // 3
    steps = [1, 2, p_out, p_out + 1, 2 * p_out, 2 * p_out + 1, -1, -3, -(p_out + 2), 17, 31, -25]
    order += [n]
    while len(order) < 44:
        st = steps[len(order) % len(steps)] if len(order) % 3 else int(rng.integers(-total, total))
        n = int(np.clip(order[-1] + st, 0, total - 1))
        order.append(n)
    order += [total - 1, 0, 1, total - 2, total // 2, total - 1]
    return order[:50]


def g2_random_seek(s: Suite) -> None:
    print("\n=== G2: random seek on fresh cores == sequential ===", flush=True)
    cases = [
        {"Preset": "Slower"},
        {"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True},
        {"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True, "FPSDivisor": 2},
        {"Preset": "Slower", "SourceMatch": 3, "MatchTR2": 2},
    ]
    for kw in cases:
        label = f"G2 {kwstr(kw)}"
        key = tuple(sorted(kw.items()))
        ref = s._vs_cache.get(key)
        if ref is None:   # --only G2: compute (and cache) the sequential reference here
            with fresh_core(s.plugin) as ctx:
                ref = seq_md5s(s.qtgmc(ctx, s.src(ctx), **kw))
            s._vs_cache[key] = ref
        D = kw.get("FPSDivisor", 1)
        total = len(ref)
        n_probe = total // 2
        k0, k1 = measure_window(s, kw, n_probe)
        p_in = (n_probe * D) // 2 - k0          # s - start(n), input frames of history
        p_out = max(1, (2 * p_in) // D)          # the same distance in output frames
        order = seek_order(total, p_out, seed=7 + D)
        with fresh_core(s.plugin) as ctx:
            node = s.qtgmc(ctx, s.src(ctx), **kw)
            got = [vsframe_md5(node.get_frame(n)) for n in order]
        bad = [n for n, m in zip(order, got) if m != ref[n]]
        check(not bad and len(order) == 50, label,
              f"{len(order) - len(bad)}/{len(order)} seeks bit-exact (P_in={p_in}, window of out {n_probe}: "
              f"in {k0}..{k1}, last={total - 1})" + (f", mismatches {bad[:8]}" if bad else ""))
    # concurrent random access (async requests in flight together)
    kw = {"Preset": "Slower", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True}
    ref = s._vs_cache.get(tuple(sorted(kw.items())))
    if ref is None:
        check(False, "G2 concurrent get_frame_async (random permutation, NP2+Stabilize)",
              "no sequential reference")
    else:
        order = list(np.random.default_rng(3).permutation(len(ref)))
        with fresh_core(s.plugin) as ctx:
            node = s.qtgmc(ctx, s.src(ctx), **kw)
            futs = [(int(n), node.get_frame_async(int(n))) for n in order]
            got = {n: vsframe_md5(f.result()) for n, f in futs}
        bad = [n for n in got if got[n] != ref[n]]
        check(not bad, "G2 concurrent get_frame_async (random permutation, NP2+Stabilize)",
              f"{len(got) - len(bad)}/{len(got)} bit-exact")


# ============================================================================
# G3  short clips & EOF flush
# ============================================================================
def g3_short_clips(s: Suite) -> None:
    print("\n=== G3: short clips (1/2/3 frames) & EOF flush ===", flush=True)
    files = {}
    with Y4MFile(s.clip_y4m) as y:
        for length in (1, 2, 3):
            p = os.path.join(s.work, f"short{length}.y4m")
            write_y4m(p, (y.planes(k) for k in range(length)), y.width, y.height, y.bits, y.layout,
                      y.fps_num, y.fps_den, y.interlace)
            files[length] = p
    combos = []
    for length in (1, 2, 3):
        for sm in (1, 2, 3):
            for mtr2 in (0, 1, 2):
                for d in (1, 2):
                    kw = {"Preset": "Slower", "SourceMatch": sm, "MatchTR2": mtr2, "FPSDivisor": d}
                    a = ["--preset", "Slower", "--source-match", str(sm), "--match-tr2", str(mtr2),
                         "--fps-divisor", str(d)]
                    combos.append((length, kw, a))
    # plain presets too (no SourceMatch)
    for length in (1, 2, 3):
        for preset in ("Slower", "Fast", "Draft"):
            for d in (1, 2):
                combos.append((length, {"Preset": preset, "FPSDivisor": d},
                               ["--preset", preset, "--fps-divisor", str(d)]))
    cli = s.cli_batch([(files[length], a) for length, _, a in combos])
    ok_all, n_ok, fails = True, 0, []
    with fresh_core(s.plugin) as ctx:
        srcs = {length: s.src(ctx, files[length]) for length in files}
        for length, kw, a in combos:
            ref = cli[(files[length], tuple(a))]
            try:
                node = s.qtgmc(ctx, srcs[length], **kw)
                want_frames = length * (2 if kw["FPSDivisor"] == 1 else 1)
                got = seq_md5s(node)
                # reverse order on a new instance (EOF flush requested first)
                node2 = s.qtgmc(ctx, srcs[length], **kw)
                rev = [vsframe_md5(node2.get_frame(n)) for n in reversed(range(node2.num_frames))][::-1]
                good = (not isinstance(ref, Exception) and node.num_frames == want_frames and
                        got == ref and rev == got)
            except vs.Error as e:
                good, ref = False, e
            if good:
                n_ok += 1
            else:
                ok_all = False
                fails.append(f"len={length} {kwstr(kw)}: {ref if isinstance(ref, Exception) else 'md5/count'}")
    check(ok_all, f"G3 short clips x SM 1-3 x MatchTR2 0-2 x FPSDivisor 1-2 (+presets)",
          f"{n_ok}/{len(combos)} combos: exact frame count, CLI bit-exact, reverse-order == sequential"
          + (f"; failures: {fails[:4]}" if fails else ""))


# ============================================================================
# G4  formats & strides
# ============================================================================
def g4_formats(s: Suite) -> None:
    print("\n=== G4: formats (8/10/12/16-bit x 420/422/444) & non-trivial strides ===", flush=True)
    W, H, NF = 320, 240, 8
    jobs, files = [], {}
    for bits in (8, 10, 12, 16):
        for layout in ("420", "422", "444"):
            p = os.path.join(s.work, f"fmt_{layout}p{bits}.y4m")
            write_y4m(p, synthetic_frames(W, H, bits, layout, NF, seed=bits * 7 + int(layout)), W, H,
                      bits, layout, 30000, 1001, "t")
            files[(bits, layout)] = p
            jobs.append((p, ["--preset", "Slower"]))
    cli = s.cli_batch(jobs)
    with fresh_core(s.plugin) as ctx:
        for (bits, layout), p in files.items():
            label = f"G4 YUV{layout}P{bits} Slower"
            ref = cli[(p, ("--preset", "Slower"))]
            try:
                node = s.qtgmc(ctx, s.src(ctx, p), Preset="Slower")
                got = seq_md5s(node)
                fmt_ok = node.format.bits_per_sample == bits and node.num_frames == 2 * NF
            except vs.Error as e:
                check(False, label, f"VS error: {e}")
                continue
            if isinstance(ref, Exception):
                check(False, label, f"CLI error: {ref}")
                continue
            ok, detail = md5_cmp(got, ref)
            check(ok and fmt_ok, label, detail + ("" if fmt_ok else ", wrong output format/length"))

    # ShowNoise without ChromaNoise paints neutral chroma: exactly the mid code at every bit depth
    with fresh_core(s.plugin) as ctx:
        for bits in (8, 10, 12, 16):
            f = s.qtgmc(ctx, s.src(ctx, files[(bits, "420")]), Preset="Fast", ShowNoise=8.0).get_frame(3)
            uv = np.concatenate([np.asarray(f[p]).ravel() for p in (1, 2)])
            check(int(uv.min()) == int(uv.max()) == 1 << (bits - 1),
                  f"G4 ShowNoise neutral chroma {bits}-bit", f"U/V {uv.min()}..{uv.max()}, mid code {1 << (bits - 1)}")

    # non-trivial strides: Crop (padded frames) and AddBorders (odd-ish width)
    stride_cases = [
        ("Crop 360x240->328x240 8-bit 420", 8, "420", 360, 240, dict(left=16, right=16)),
        ("Crop 360x240->326x232 16-bit 444", 16, "444", 360, 240, dict(left=14, right=20, top=4, bottom=4)),
        ("AddBorders 320x240->330x244 10-bit 422", 10, "422", 320, 240, None),
    ]
    with fresh_core(s.plugin) as ctx:
        for label, bits, layout, w, h, crop in stride_cases:
            label = "G4 stride " + label
            base = os.path.join(s.work, f"stride_{bits}_{layout}.y4m")
            write_y4m(base, synthetic_frames(w, h, bits, layout, NF, seed=99 + bits), w, h, bits, layout,
                      25, 1, "t")
            src = s.src(ctx, base)
            if crop:
                clip = ctx.core.std.Crop(src, **crop)
            else:
                clip = ctx.core.std.AddBorders(src, left=4, right=6, top=2, bottom=2,
                                               color=[16 << (bits - 8), 128 << (bits - 8), 128 << (bits - 8)])
            f0 = clip.get_frame(0)
            bps = 1 if bits == 8 else 2
            strides = [f0.get_stride(p) for p in range(3)]
            widths = [f0.width >> (0 if p == 0 else clip.format.subsampling_w) for p in range(3)]
            nontrivial = any(st > wd * bps for st, wd in zip(strides, widths))
            # CLI reference: the same (cropped/bordered) pixels written contiguously
            ref_y4m = os.path.join(s.work, f"stride_ref_{bits}_{layout}.y4m")
            write_y4m(ref_y4m, ([np.asarray(f[p]).copy() for p in range(3)] for f in clip.frames()),
                      clip.width, clip.height, bits, layout, 25, 1, "t")
            try:
                got = seq_md5s(s.qtgmc(ctx, clip, Preset="Slower"))
                ref = s.cli_md5s(ref_y4m, ["--preset", "Slower"])
            except (vs.Error, RuntimeError) as e:
                check(False, label, f"error: {e}")
                continue
            ok, detail = md5_cmp(got, ref)
            check(ok and nontrivial, label,
                  f"{clip.width}x{clip.height}, strides {strides} vs row bytes {[x * bps for x in widths]}; "
                  + detail)


# ============================================================================
# G5  frame properties
# ============================================================================
def g5_props(s: Suite) -> None:
    print("\n=== G5: frame properties ===", flush=True)
    W = vs.MESSAGE_TYPE_WARNING
    bff_y4m = os.path.join(s.work, "clip_bff.y4m")
    tff20 = os.path.join(s.work, "clip_tff20.y4m")
    with Y4MFile(s.clip_y4m) as y:   # header fields (y.fps_num, ...) stay readable after close()
        write_y4m(bff_y4m, (y.planes(k) for k in range(20)), y.width, y.height, y.bits, y.layout,
                  y.fps_num, y.fps_den, "b")
        write_y4m(tff20, (y.planes(k) for k in range(20)), y.width, y.height, y.bits, y.layout,
                  y.fps_num, y.fps_den, "t")
    cli_tff = s.cli_md5s(tff20, ["--preset", "Fast"])
    cli_bff = s.cli_md5s(bff_y4m, ["--preset", "Fast"])
    check(cli_tff != cli_bff, "G5 CLI TFF/BFF references differ (sanity)")

    with fresh_core(s.plugin) as ctx:
        def run(fb, **kw):
            return seq_md5s(s.qtgmc(ctx, s.src(ctx, tff20, field_based=fb), Preset="Fast", **kw))

        ok, d = md5_cmp(run(2), cli_tff)
        check(ok, "G5 _FieldBased=2 -> TFF == CLI (It)", d)
        ok, d = md5_cmp(run(1), cli_bff)
        check(ok, "G5 _FieldBased=1 -> BFF == CLI (Ib)", d)
        for fb in (0, None):
            try:
                run(fb)
                check(False, f"G5 _FieldBased={fb} without TFF -> error", "no error raised")
            except vs.Error as e:
                check("field order could not be determined" in str(e),
                      f"G5 _FieldBased={'missing' if fb is None else fb} without TFF -> vs.Error", str(e)[:90])
        ok, d = md5_cmp(run(0, TFF=True), cli_tff)
        check(ok, "G5 _FieldBased=0 + TFF=True -> TFF", d)
        n0 = len(ctx.messages(W))
        got = run(1, TFF=True)
        warn = [m for m in ctx.messages(W)[n0:] if "TFF=True overrides" in m]
        ok, d = md5_cmp(got, cli_tff)
        check(ok and len(warn) >= 1, "G5 TFF=True vs _FieldBased=1 conflict: warning + TFF wins",
              d + f", warning: {warn[0][:70] if warn else 'MISSING'}")
        n0 = len(ctx.messages(W))
        got = run(2, TFF=False)
        warn = [m for m in ctx.messages(W)[n0:] if "TFF=False overrides" in m]
        ok, d = md5_cmp(got, cli_bff)
        check(ok and len(warn) >= 1, "G5 TFF=False vs _FieldBased=2 conflict: warning + BFF wins", d)

        # ---- _Range / _ColorRange (Slower: ChromaMotion=True -> DitherLumaRebuild tv_range_) ----
        def rng_run(**src_kw):
            node = s.qtgmc(ctx, s.src(ctx, tff20, **src_kw), Preset="Slower")
            return seq_md5s(node), node.get_frame(0).props

        cli_slower = s.cli_md5s(tff20, ["--preset", "Slower"])
        lim, lim_props = rng_run(color_range=0)
        full, full_props = rng_run(color_range=1)
        none, _ = rng_run()
        check(sum(a != b for a, b in zip(lim, full)) == len(lim),
              "G5 _Range=0 (limited) vs _Range=1 (full): every Slower frame differs",
              f"{sum(a != b for a, b in zip(lim, full))}/{len(lim)} frames differ")
        ok, d = md5_cmp(lim, cli_slower)
        check(ok and lim == none, "G5 _Range=0 == no _Range == CLI (Y4M: unspecified -> TV)", d)
        check(int(lim_props.get("_Range", -1)) == 0 and int(full_props.get("_Range", -1)) == 1,
              "G5 _Range preserved on output", f"{int(lim_props['_Range'])}/{int(full_props['_Range'])}")
        # full-range reference from the CLI (FFmpeg reader, color_range=pc) when ffmpeg is available
        if shutil.which("ffmpeg"):
            mkv = os.path.join(s.work, "clip_pc.mkv")
            # setparams tags the frames full range so the encoder does not convert the samples
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tff20, "-vf", "setparams=range=pc",
                            "-c:v", "ffv1", "-color_range", "pc", mkv], check=True)
            fm = subprocess.run(["ffmpeg", "-v", "error", "-i", mkv, "-f", "framemd5", "-"],
                                capture_output=True, text=True, check=True, **UTF8).stdout
            mkv_md5 = [ln.split(",")[-1].strip() for ln in fm.splitlines() if ln and not ln.startswith("#")]
            check(mkv_md5 == y4m_md5s(tff20), "G5 full-range ffv1 mkv holds the unmodified Y4M samples",
                  f"{len(mkv_md5)} frames")
            try:
                ref_full = s.cli_md5s(mkv, ["--preset", "Slower", "--order", "tff"])
                ok, d = md5_cmp(full, ref_full)
                check(ok, "G5 _Range=1 == CLI full-range input (ffv1 mkv, color_range=pc)", d)
            except RuntimeError as e:
                if "built without FFmpeg support" in str(e):
                    info("G5: skipped full-range CLI .mkv check (CLI built without FFmpeg support)")
                else:
                    check(False, "G5 _Range=1 == CLI full-range input", str(e)[:200])
        # R81 translates the deprecated _ColorRange into _Range (0 = full, 1 = limited)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cr_full, cr_full_props = rng_run(props={"_ColorRange": 0})
            cr_lim, cr_lim_props = rng_run(props={"_ColorRange": 1})
        check(cr_full == full and cr_lim == lim,
              "G5 _ColorRange=0/1 (translated by the core to _Range=1/0) == _Range=1/0 output",
              f"_ColorRange=0 -> _Range={int(cr_full_props.get('_Range', -1))}, "
              f"_ColorRange=1 -> _Range={int(cr_lim_props.get('_Range', -1))}")

        # ---- durations, colour, SAR, _Field ----
        extra = {"_Matrix": 1, "_Transfer": 1, "_Primaries": 1, "_SARNum": 10, "_SARDen": 11,
                 "_ChromaLocation": 0, "_Field": 1, "_DurationNum": 1001, "_DurationDen": 30000,
                 "QtgmcTestTag": 4242}
        src = s.src(ctx, tff20, props=extra, color_range=0)
        for d in (1, 2):
            node = s.qtgmc(ctx, src, Preset="Fast", FPSDivisor=d)
            props_all = [dict(f.props) for f in node.frames(close=True)]
            want_dur = (1001, 60000) if d == 1 else (1001, 30000)
            durs = {(int(p["_DurationNum"]), int(p["_DurationDen"])) for p in props_all}
            check(durs == {want_dur}, f"G5 FPSDivisor={d}: _DurationNum/_DurationDen = {want_dur[0]}/{want_dur[1]}",
                  f"got {sorted(durs)}")
            from fractions import Fraction
            fps_ok = node.fps == Fraction(y.fps_num, y.fps_den) * 2 / d
            check(node.num_frames == 20 * (2 if d == 1 else 1) and fps_ok,
                  f"G5 FPSDivisor={d}: frame count / fps", f"{node.num_frames} frames @ {node.fps}")
            keep_keys = ["_Matrix", "_Transfer", "_Primaries", "_SARNum", "_SARDen", "_ChromaLocation",
                         "_Range", "QtgmcTestTag"]
            bad = [(i, k) for i, p in enumerate(props_all) for k in keep_keys
                   if k not in p or int(p[k]) != int({**extra, "_Range": 0}[k])]
            check(not bad, f"G5 FPSDivisor={d}: _Matrix/_Transfer/_Primaries/_SARNum/_SARDen/_ChromaLocation/"
                           f"_Range/user props preserved", f"{len(props_all)} frames" + (f", bad {bad[:4]}" if bad else ""))
            check(all("_Field" not in p for p in props_all) and all(int(p["_FieldBased"]) == 0 for p in props_all),
                  f"G5 FPSDivisor={d}: _Field removed, _FieldBased=0")


# ============================================================================
# G6  multi-instance concurrency
# ============================================================================
def g6_multi_instance(s: Suite) -> None:
    print("\n=== G6: multi-instance concurrency ===", flush=True)
    A = {"Preset": "Slower"}
    B = {"Preset": "Fast", "EZKeepGrain": 1.0, "NoisePreset": "Slow", "StabilizeNoise": True}
    C = {"Preset": "Slower", "SourceMatch": 3, "MatchTR2": 2}
    refs = {}
    for name, kw in (("A", A), ("B", B), ("C", C)):
        key = tuple(sorted(kw.items()))
        if key not in s._vs_cache:
            with fresh_core(s.plugin) as ctx:
                s._vs_cache[key] = seq_md5s(s.qtgmc(ctx, s.src(ctx), **kw))
        refs[name] = s._vs_cache[key]
    for threads in (12, 4):
        with fresh_core(s.plugin, threads=threads) as ctx:
            src = s.src(ctx)
            a, b, c = (s.qtgmc(ctx, src, **kw) for kw in (A, B, C))
            inter = ctx.core.std.Interleave([a, b, c])
            got = [vsframe_md5(f) for f in inter.frames(prefetch=2 * threads, close=True)]
        ok = all(got[3 * i + j] == refs[nm][i] for i in range(len(refs["A"])) for j, nm in enumerate("ABC"))
        bad = sum(got[3 * i + j] != refs[nm][i] for i in range(len(refs["A"])) for j, nm in enumerate("ABC"))
        check(ok, f"G6 3 instances (Slower | Fast+NP2+Stabilize | Slower SM3) via std.Interleave, "
                  f"num_threads={threads}", f"{len(got) - bad}/{len(got)} frames == standalone md5")
    # two instances with identical parameters + random order, simultaneous async requests
    with fresh_core(s.plugin) as ctx:
        src = s.src(ctx)
        a1, a2 = s.qtgmc(ctx, src, **A), s.qtgmc(ctx, src, **A)
        order = list(np.random.default_rng(11).permutation(a1.num_frames))
        futs = [(int(n), a1.get_frame_async(int(n)), a2.get_frame_async(int(n))) for n in order]
        bad = sum(vsframe_md5(f1.result()) != refs["A"][n] or vsframe_md5(f2.result()) != refs["A"][n]
                  for n, f1, f2 in futs)
    check(bad == 0, "G6 2 identical instances, interleaved random async requests", f"{2 * len(order) - bad}/"
          f"{2 * len(order)} bit-exact")


# ============================================================================
# G7  lifecycle & VRAM
# ============================================================================
def _proc_drm_vram() -> int | None:
    """VRAM held by this process (amdgpu/xe/i915 fdinfo drm-total-vram, one entry per DRM client)."""
    clients: dict[str, int] = {}
    try:
        fds = os.listdir("/proc/self/fdinfo")
    except OSError:
        return None
    for fd in fds:
        try:
            with open(f"/proc/self/fdinfo/{fd}") as fp:
                text = fp.read()
        except OSError:
            continue
        cid = re.search(r"^drm-client-id:\s*(\d+)", text, re.M)
        mem = re.search(r"^drm-(?:total|memory)-vram:\s*(\d+)\s*KiB", text, re.M)
        if cid and mem:
            clients[cid.group(1)] = int(mem.group(1)) * 1024
    return sum(clients.values()) if clients else None


def _vram_reader():
    """(description, fn() -> used bytes or None); per-process accounting preferred."""
    if IS_WINDOWS:
        return _vram_reader_windows()

    def per_process() -> int | None:
        v = _proc_drm_vram()
        if v is None and paths:
            return 0   # amdgpu present but no DRM client opened by this process yet
        return v if v is not None else global_used()

    paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))

    def global_used() -> int | None:
        if paths:
            with open(paths[0]) as fp:
                return int(fp.read().strip())
        for lib, fn in (("libamdhip64.so", "hipMemGetInfo"), ("libcudart.so", "cudaMemGetInfo")):
            try:
                f = getattr(ctypes.CDLL(lib), fn)
            except (OSError, AttributeError):
                continue
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            if f(ctypes.byref(free), ctypes.byref(total)) == 0:
                return total.value - free.value
        return None

    return ("per-process /proc/self/fdinfo drm-total-vram (fallback: device-global sysfs / *MemGetInfo)",
            per_process)


def _rss() -> int:
    if IS_WINDOWS:
        return _rss_windows()
    with open("/proc/self/statm") as fp:
        return int(fp.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


# ---- Windows counterparts (ctypes only; no psutil / pywin32 dependency) ----
_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_LARGE = 0x00000400
_PDH_CSTATUS_OK = (0x0, 0x1)   # PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA


class _PdhFmtValue(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                    ("largeValue", ctypes.c_longlong), ("WideStringValue", ctypes.c_wchar_p)]
    _anonymous_ = ("u",)
    _fields_ = [("CStatus", ctypes.c_uint32), ("u", _U)]


class _PdhFmtItemW(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PdhFmtValue)]


def _pdh_gpu_process_memory(counter: str = "Dedicated Usage") -> int | None:
    """Bytes of GPU memory held by this process: sum of the \\GPU Process Memory(pid_<PID>_*)\\<counter>
    instances (one per adapter / physical segment group). The wildcard is expanded by PDH and the
    instances are filtered on the pid_<PID>_ prefix here (exact match, independent of PDH's partial
    wildcard support). None if PDH or the counter set is unavailable; 0 if this process has no GPU
    allocation yet."""
    try:
        pdh = ctypes.WinDLL("pdh")
    except OSError:
        return None
    u32, vp = ctypes.c_uint32, ctypes.c_void_p
    pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(vp)]
    pdh.PdhAddEnglishCounterW.argtypes = [vp, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(vp)]
    pdh.PdhCollectQueryData.argtypes = [vp]
    pdh.PdhGetFormattedCounterArrayW.argtypes = [vp, u32, ctypes.POINTER(u32), ctypes.POINTER(u32), vp]
    pdh.PdhCloseQuery.argtypes = [vp]
    for fn in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData",
               "PdhGetFormattedCounterArrayW", "PdhCloseQuery"):
        getattr(pdh, fn).restype = u32
    query, hcounter = vp(), vp()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return None
    try:
        # a fresh query per sample: wildcard instances are enumerated when the counter is added
        if pdh.PdhAddEnglishCounterW(query, f"\\GPU Process Memory(*)\\{counter}", 0,
                                     ctypes.byref(hcounter)) != 0:
            return None
        if pdh.PdhCollectQueryData(query) != 0:
            return 0   # no instance at all yet (PDH_NO_DATA): nothing allocated on any GPU
        size, count = u32(0), u32(0)
        st = pdh.PdhGetFormattedCounterArrayW(hcounter, _PDH_FMT_LARGE, ctypes.byref(size),
                                              ctypes.byref(count), None)
        if st != _PDH_MORE_DATA:
            return 0 if st == 0 else None
        # the instance list can grow between the size query and the fetch (a concurrent GPU
        # allocation in any process): PDH_MORE_DATA again -> grow the buffer and retry (bounded)
        for _ in range(4):
            buf = ctypes.create_string_buffer(max(size.value, 1))
            st = pdh.PdhGetFormattedCounterArrayW(hcounter, _PDH_FMT_LARGE, ctypes.byref(size),
                                                  ctypes.byref(count), buf)
            if st == 0:
                break
            if st != _PDH_MORE_DATA:
                return None
            size = u32(max(size.value, len(buf) * 2))
        else:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(_PdhFmtItemW))
        prefix = f"pid_{os.getpid()}_"
        return sum(int(items[i].FmtValue.largeValue) for i in range(count.value)
                   if (items[i].szName or "").startswith(prefix) and items[i].FmtValue.CStatus in _PDH_CSTATUS_OK)
    finally:
        pdh.PdhCloseQuery(query)


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _windows_device_vram() -> int | None:
    """Device-global used VRAM of GPU 0: NVML (nvml.dll ships with the NVIDIA driver; with the
    static cudart there is no cudart64_*.dll to ask) or the AMD HIP runtime (amdhip64*.dll)."""
    nvml_dirs = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
                 os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI")]
    for path in [os.path.join(d, "nvml.dll") for d in nvml_dirs] + ["nvml.dll"]:
        try:
            nvml = ctypes.CDLL(path)
        except OSError:
            continue
        try:
            nvml.nvmlInit_v2.argtypes = []
            nvml.nvmlInit_v2.restype = ctypes.c_int
            nvml.nvmlShutdown.argtypes = []
            nvml.nvmlShutdown.restype = ctypes.c_int
            nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            nvml.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            nvml.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            nvml.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        except AttributeError:
            break
        if nvml.nvmlInit_v2() == 0:
            try:   # every successful nvmlInit_v2 takes a reference: release it on every path
                handle, mem = ctypes.c_void_p(), _NvmlMemory()
                if (nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0
                        and nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0):
                    return int(mem.used)
            finally:
                nvml.nvmlShutdown()
        break
    hip_dirs = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")]
    hip_dirs += [os.path.join(os.environ[v], "bin") for v in ("HIP_PATH", "ROCM_PATH") if os.environ.get(v)]
    for path in sorted({p for d in hip_dirs for p in glob.glob(os.path.join(d, "amdhip64*.dll"))}, reverse=True):
        try:
            f = ctypes.CDLL(path).hipMemGetInfo
        except (OSError, AttributeError):
            continue
        f.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        f.restype = ctypes.c_int
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if f(ctypes.byref(free), ctypes.byref(total)) == 0:
            return total.value - free.value
    return None


def _vram_reader_windows():
    # the source is chosen once: per-process PDH and device-global readings are not comparable, so a
    # series never mixes them (a PDH sample that still fails after its retries is None -> G7 reports it)
    if _pdh_gpu_process_memory() is not None:
        return (r"per-process PDH \GPU Process Memory(pid_<PID>_*)\Dedicated Usage",
                _pdh_gpu_process_memory)
    return "device-global NVML / hipMemGetInfo (PDH GPU counters unavailable)", _windows_device_vram


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def _rss_windows() -> int:
    """Private commit (PROCESS_MEMORY_COUNTERS_EX.PrivateUsage; leak-sensitive and not affected by
    working-set trimming), else WorkingSetSize, via psapi.GetProcessMemoryInfo."""
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCountersEx),
                                           ctypes.c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    c = _ProcessMemoryCountersEx()
    c.cb = ctypes.sizeof(c)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(c.PrivateUsage or c.WorkingSetSize)


def g7_lifecycle(s: Suite) -> None:
    print("\n=== G7: lifecycle (20x fresh core) & vspipe ===", flush=True)
    what, vram = _vram_reader()
    MiB = 1 << 20
    ref = s._vs_cache.get((("Preset", "Slower"),))
    if ref is None:   # --only G7: sequential reference of the first 30 frames, computed once
        with fresh_core(s.plugin) as ctx:
            node = s.qtgmc(ctx, s.src(ctx), Preset="Slower")
            ref = [vsframe_md5(node.get_frame(n)) for n in range(30)]
            del node
    alive, after, rss = [], [], []
    errors = []
    t0 = time.time()
    base_vram = vram()
    for i in range(20):
        try:
            with fresh_core(s.plugin) as ctx:
                node = s.qtgmc(ctx, s.src(ctx), Preset="Slower")
                got = [vsframe_md5(node.get_frame(n)) for n in range(30)]
                if got != ref[:30]:
                    errors.append(f"cycle {i}: md5 mismatch")
                alive.append(vram())
                del node
        except Exception as e:  # noqa: BLE001
            errors.append(f"cycle {i}: {e}")
        gc.collect()
        after.append(vram())
        rss.append(_rss())
    dt = time.time() - t0
    check(not errors, "G7 20x (new core -> LoadPlugin -> QTGMC Slower -> 30 frames -> destroy)",
          f"{20 - len(errors)}/20 cycles OK, {dt:.1f} s" + (f"; {errors[:3]}" if errors else ""))
    if after[0] is None:
        check(False, "G7 VRAM measurement",
              "no VRAM source (" + ("PDH / NVML / hipMemGetInfo" if IS_WINDOWS
                                    else "sysfs / hipMemGetInfo / cudaMemGetInfo") + ")")
    elif not alive or any(v is None for v in (base_vram, *alive, *after)):
        n_none = sum(v is None for v in (base_vram, *alive, *after))
        check(False, "G7 VRAM measurement",
              f"{what}: {n_none} of {1 + len(alive) + len(after)} samples unavailable"
              + ("" if alive else " (no cycle completed)"))
    else:
        footprint = [(a - b) / MiB for a, b in zip(alive, after)]
        drift = (after[-1] - after[0]) / MiB
        peak = (max(after) - after[0]) / MiB
        info(f"VRAM ({what}): before {base_vram / MiB:.0f} MiB, after cycle 1 {after[0] / MiB:.0f} MiB, "
             f"after cycle 20 {after[-1] / MiB:.0f} MiB; alive-vs-released per cycle "
             f"{min(footprint):.0f}..{max(footprint):.0f} MiB")
        check(drift < 32 and peak < 64 and np.median(footprint) > 4,
              "G7 VRAM stable and released after every destroy",
              f"drift {drift:+.1f} MiB over 19 cycles (max {peak:+.1f}), instance footprint ~"
              f"{np.median(footprint):.0f} MiB returned each cycle")
        info("VRAM after each cycle (MiB): " + " ".join(str(int(v // MiB)) for v in after))
    rss_drift = (rss[-1] - rss[1]) / MiB
    check(rss_drift < 96, "G7 host RSS stable (cycles 2..20)", f"{rss_drift:+.1f} MiB")

    # vspipe: exit code 0 and y4m output == CLI
    vpy = os.path.join(s.work, "g7.vpy")
    with open(vpy, "w", encoding="utf-8") as fp:
        fp.write(VPY_TEMPLATE)
    out = os.path.join(s.work, "vspipe_out.y4m")
    common = ["-a", f"tests={HERE}", "-a", f"plugin={s.plugin}", "-a", f"weights={s.weights}",
              "-a", f"y4m={s.clip_y4m}", "-a", "preset=Slower"] + _vpy_alt_args()
    base = [s.vspipe] + common + ["-c", "y4m", vpy]
    # os.devnull: /dev/null on Linux (label unchanged), nul on Windows
    r = subprocess.run(base + [os.devnull], capture_output=True, text=True, **UTF8)
    check(r.returncode == 0, f"G7 vspipe -c y4m script.vpy {os.devnull} exit code 0",
          f"rc={r.returncode} {r.stderr.strip()[-200:]}")
    r = subprocess.run(base + [out], capture_output=True, text=True, **UTF8)
    if r.returncode == 0:
        ok, d = md5_cmp(y4m_md5s(out), s.cli_md5s(s.clip_y4m, ["--preset", "Slower"]))
        os.unlink(out)
        check(ok, "G7 vspipe y4m output == CLI output (Slower)", d)
    else:
        check(False, "G7 vspipe y4m output == CLI output", r.stderr[-300:])
    r = subprocess.run([s.vspipe] + common + ["-a", "fieldbased=0", vpy, "--"],
                       capture_output=True, text=True, **UTF8)
    check(r.returncode != 0 and "field order could not be determined" in r.stderr,
          "G7 vspipe script error (no field order) -> non-zero exit, message shown", f"rc={r.returncode}")


VPY_TEMPLATE = r'''
import sys
import vapoursynth as vs
sys.dont_write_bytecode = True   # keep tests/vs free of __pycache__
sys.path.insert(0, tests)
from y4m_source import load_plugin, y4m_clip
core = vs.core
load_plugin(core, plugin, altsearchpath=globals().get("altsearchpath") == "1")
fb = int(globals().get("fieldbased", "2"))
clip = y4m_clip(core, y4m, field_based=fb)
core.qtgmc_hip.QTGMC(clip, Preset=preset, WeightsPath=weights).set_output()
'''

BENCH_VPY = r'''
import sys
import numpy as np
import vapoursynth as vs
sys.dont_write_bytecode = True   # keep tests/vs free of __pycache__
sys.path.insert(0, tests)
from y4m_source import load_plugin, planes_clip, synthetic_frames
core = vs.core
core.num_threads = int(threads)
w, h, n = int(width), int(height), int(frames)
K = 16
pool = synthetic_frames(w, h, 8, "420", K, seed=5)
clip = planes_clip(core, lambda k: pool[k % K], n, w, h, vs.YUV420P8, 30000, 1001, {"_FieldBased": 2})
if mode == "qtgmc":
    load_plugin(core, plugin, altsearchpath=globals().get("altsearchpath") == "1")
    clip = core.qtgmc_hip.QTGMC(clip, Preset=preset, WeightsPath=weights)
clip.set_output()
'''


# ============================================================================
# G8  throughput
# ============================================================================
_VSPIPE_FPS = re.compile(r"Output (\d+) frames in ([\d.]+) seconds \(([\d.]+) fps\)")
_CLI_FPS = re.compile(r"\[Done\].*?\(([\d.]+) out-fps\)")


def _vpy_alt_args() -> list[str]:
    """vspipe -a arguments forwarding --altsearchpath to the .vpy templates (none by default)."""
    return ["-a", "altsearchpath=1"] if ALTSEARCHPATH else []


def _vspipe_fps(s: Suite, vpy: str, args: dict) -> tuple[float, float]:
    cmd = [s.vspipe, "-p"] + _vpy_alt_args()
    for k, v in args.items():
        cmd += ["-a", f"{k}={v}"]
    t0 = time.time()
    r = subprocess.run(cmd + [vpy, "--"], capture_output=True, text=True, **UTF8)
    wall = time.time() - t0
    m = _VSPIPE_FPS.search(r.stderr)
    if r.returncode != 0 or not m:
        raise RuntimeError(f"vspipe failed rc={r.returncode}: {r.stderr[-300:]}")
    return float(m.group(3)), wall


def g8_bench(s: Suite, full: bool) -> None:
    print(f"\n=== G8: throughput {'(full benchmark)' if full else '(smoke; --bench for the full table)'} ===",
          flush=True)
    vpy = os.path.join(s.work, "bench.vpy")
    with open(vpy, "w", encoding="utf-8") as fp:
        fp.write(BENCH_VPY)
    if full:
        sizes = [(640, 360), (1280, 720), (1920, 1080)]
        presets, threads_list, nframes = ["Slower", "Fast"], [1, 4, 12], 240
    else:
        sizes, presets, threads_list, nframes = [(640, 360)], ["Fast"], [12], 60
    rows = []
    for (w, h) in sizes:
        common = {"tests": HERE, "plugin": s.plugin, "weights": s.weights, "width": w, "height": h,
                  "frames": nframes}
        src_fps, _ = _vspipe_fps(s, vpy, {**common, "threads": 12, "mode": "src", "preset": "-"})
        for preset in presets:
            row = {"res": f"{w}x{h}", "preset": preset, "src": src_fps}
            try:
                for t in threads_list:
                    row[f"vs{t}"], _ = _vspipe_fps(s, vpy, {**common, "threads": t, "mode": "qtgmc",
                                                             "preset": preset})
                r = subprocess.run([s.cli, "--benchmark", "--bench-size", f"{w}x{h}", "--bench-frames",
                                    str(nframes), "--preset", preset, "--nnedi3-weights", s.weights],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, **UTF8)
                m = _CLI_FPS.search(r.stderr)
                row["cli_bench"] = float(m.group(1)) if m else float("nan")
                # CLI fed by the same synthetic source through a Y4M pipe (file-mode path)
                vsp = subprocess.Popen([s.vspipe, "-c", "y4m"] + _vpy_alt_args() + sum((["-a", f"{k}={v}"] for k, v in
                                       {**common, "threads": 12, "mode": "src", "preset": "-"}.items()), [])
                                       + [vpy, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                r = subprocess.run([s.cli, "-i", "-", "-o", "-", "--preset", preset, "--nnedi3-weights",
                                    s.weights], stdin=vsp.stdout, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, text=True, **UTF8)
                vsp.stdout.close()
                vsp.wait()
                m = _CLI_FPS.search(r.stderr)
                row["cli_pipe"] = float(m.group(1)) if m else float("nan")
                rows.append(row)
            except Exception as e:  # noqa: BLE001
                check(False, f"G8 {w}x{h} {preset}", str(e)[:300])
    if rows:
        hdr = (f"{'res':>9} {'preset':>6} | " + " ".join(f"{'vspipe t=' + str(t):>12}" for t in threads_list)
               + f" | {'CLI bench':>9} {'CLI pipe':>9} | {'src in-fps':>10}   (QTGMC columns: output fps)")
        print("       " + hdr)
        for r in rows:
            print("       " + f"{r['res']:>9} {r['preset']:>6} | " +
                  " ".join(f"{r[f'vs{t}']:>12.1f}" for t in threads_list) +
                  f" | {r['cli_bench']:>9.1f} {r['cli_pipe']:>9.1f} | {r['src']:>10.0f}")
        check(all(r[f"vs{t}"] > 0 for r in rows for t in threads_list),
              f"G8 vspipe -p throughput measured ({len(rows)} configs x num_threads {threads_list})")


# ============================================================================
# ============================================================================
# G9  argument / format validation (fast: errors are raised before any GPU allocation,
#     except for the two small double-rate rational cases)
# ============================================================================
INT64_MAX = (1 << 63) - 1


def _expect_error(ctx: CoreCtx, label: str, needle: str, make) -> None:
    try:
        make()
        check(False, label, "no error raised")
    except vs.Error as e:
        check(needle in str(e), label, str(e)[:100])


def g9_validation(s: Suite) -> None:
    print("\n=== G9: argument / format validation ===", flush=True)
    with fresh_core(s.plugin) as ctx:
        c = ctx.core
        blank = c.std.BlankClip(width=64, height=48, format=vs.YUV420P8, length=4)
        tff = c.std.SetFrameProps(blank, _FieldBased=2)
        # K4: havsfunc arguments accepted only at their disabled defaults
        k4 = [({"EdiMode": "EEDI3"}, "no EEDI3 implementation"),
              ({"Tuning": "film"}, "Tuning='film' is not supported"),
              ({"InputType": 1}, "InputType=1"),
              ({"EdiExt": tff}, "EdiExt"),
              ({"ProgSADMask": 5.0}, "ProgSADMask is not supported")]
        for kw, needle in k4:
            _expect_error(ctx, f"G9 K4 {kwstr({k: ('clip' if k == 'EdiExt' else v) for k, v in kw.items()})}"
                               " -> vs.Error", needle, lambda kw=kw: s.qtgmc(ctx, tff, **kw))
        # Values that used to be clamped or replaced by the preset default without notice
        for name, val in [("TR0", 3), ("TR2", 4), ("TR1", -2), ("Rep0", 8), ("Rep1", 80), ("NNSize", 7), ("EdiQual", 0),
                          ("SMode", 3), ("SLMode", 5), ("SLRad", 4), ("Sbb", -2), ("SrchClipPP", 4),
                          ("SourceMatch", 4), ("SourceMatch", -1), ("Lossless", 3), ("NoiseProcess", 3), ("NoiseTR", 3),
                          *((n, float("nan")) for n in ("Sharpness", "SVThin", "SOvs", "Str", "Amp", "ThSAD1", "ThSCD1",
                                                        "Lambda", "Sigma", "EZDenoise", "ShowNoise", "MatchEnhance")),
                          ("Sigma", float("inf")), ("GrainRestore", -0.5)]:
            _expect_error(ctx, f"G9 {name}={val} -> vs.Error", name, lambda name=name, val=val:
                          s.qtgmc(ctx, tff, **{name: val}))
        missing = os.path.join(s.work, "does_not_exist", "nnedi3_weights.bin")
        _expect_error(ctx, "G9 WeightsPath=<missing file> -> vs.Error", "does not exist",
                      lambda: s.qtgmc(ctx, tff, WeightsPath=missing))
        _expect_error(ctx, "G9 DeviceId + device together -> vs.Error", "device",
                      lambda: s.qtgmc(ctx, tff, DeviceId=0, device=0))
        fmts = [("RGB24", c.std.BlankClip(width=64, height=48, format=vs.RGB24, length=2), "only constant-format YUV"),
                ("GRAY8", c.std.BlankClip(width=64, height=48, format=vs.GRAY8, length=2), "only constant-format YUV"),
                ("YUV420PS", c.std.BlankClip(width=64, height=48, format=vs.YUV420PS, length=2),
                 "only constant-format YUV"),
                ("YUV444P8 64x47", c.std.BlankClip(width=64, height=47, format=vs.YUV444P8, length=2),
                 "height must be even")]
        for name, clip, needle in fmts:
            _expect_error(ctx, f"G9 unsupported format {name} -> vs.Error", needle,
                          lambda clip=clip: s.qtgmc(ctx, c.std.SetFrameProps(clip, _FieldBased=2)))
        # double-rate rationals: no int64 overflow (vsh::muldivRational multiplied before reducing)
        _expect_error(ctx, f"G9 FPSDivisor=1 fps {INT64_MAX}/1 (not doublable) -> clean vs.Error",
                      "too large to double",
                      lambda: s.qtgmc(ctx, c.std.AssumeFPS(tff, fpsnum=INT64_MAX, fpsden=1), FPSDivisor=1))
        src = s.src(ctx, length=6)
        big = c.std.AssumeFPS(src, fpsnum=INT64_MAX // 2 + 1, fpsden=2)
        try:
            node = s.qtgmc(ctx, big, Preset="UltraFast", FPSDivisor=1)
            f = node.get_frame(0)
            dur = (int(f.props["_DurationNum"]), int(f.props["_DurationDen"]))
            del f
            want_fps = (INT64_MAX // 2 + 1) // 2 * 2   # (2^62 / 2) * 2 -> 2^62 / 1
            check(node.fps_num == want_fps and node.fps_den == 1 and dur == (1, want_fps),
                  f"G9 FPSDivisor=1 fps {INT64_MAX // 2 + 1}/2 doubles without overflow",
                  f"out fps {node.fps_num}/{node.fps_den}, _Duration {dur[0]}/{dur[1]}")
            del node
        except vs.Error as e:
            check(False, f"G9 FPSDivisor=1 fps {INT64_MAX // 2 + 1}/2 doubles without overflow", str(e)[:100])
        odd = c.std.SetFrameProps(src, _DurationNum=1, _DurationDen=INT64_MAX)
        try:
            f = s.qtgmc(ctx, odd, Preset="UltraFast", FPSDivisor=1).get_frame(0)
            dur = (int(f.props["_DurationNum"]), int(f.props["_DurationDen"]))
            del f
            check(dur == (1, INT64_MAX), "G9 FPSDivisor=1 _Duration 1/INT64_MAX (not halvable) kept, no overflow",
                  f"_Duration {dur[0]}/{dur[1]}")
        except vs.Error as e:
            check(False, "G9 FPSDivisor=1 _Duration 1/INT64_MAX kept, no overflow", str(e)[:100])
        del src, big, odd, tff, blank, c


# ============================================================================
# G10  AutoTune
# ============================================================================
def moving_frames(kind: str, num: int, width: int = 320, height: int = 192) -> list[list[np.ndarray]]:
    """Smooth random texture panning 2 pixels per field: interlaced tff / bff, prog(ressive), or film (3:2 TFF)."""
    rng = np.random.default_rng(5)
    span = width + 4 * num + 64
    tex = rng.normal(size=(height, span)).astype(np.float32)
    for axis in (0, 1):
        for _ in range(12):
            tex = (np.roll(tex, 1, axis) + 2 * tex + np.roll(tex, -1, axis)) / 4
    tex = np.clip(np.rint(125 + 40 * tex / tex.std()), 16, 235).astype(np.uint8)
    chroma = np.full((height // 2, width // 2), 128, np.uint8)
    film = [j for k in range(num) for j, reps in ((2 * k, 2), (2 * k + 1, 3)) for _ in range(reps)]
    frames = []
    for n in range(num):
        first, second = 2 * n, 2 * n + 1
        if kind == "prog":
            second = first
        elif kind == "film":                     # one film picture lasts 2.5 fields
            first, second = (int(round(2.5 * film[t])) for t in (first, second))
        top, bottom = (second, first) if kind == "bff" else (first, second)
        luma = np.empty((height, width), np.uint8)
        luma[0::2] = tex[0::2, 2 * top:2 * top + width]
        luma[1::2] = tex[1::2, 2 * bottom:2 * bottom + width]
        frames.append([luma, chroma, chroma])
    return frames


def g10_cache_links(s: Suite, ctx, clip, want: dict) -> None:
    """CachePath that is a link, or no regular file: a link stays a link, and nothing but a cache file is replaced."""
    tune = ctx.core.qtgmc_hip.AutoTune

    def call(path: str) -> tuple[dict, bool, list[str]]:
        """(arguments, from the cache?, warnings about CachePath)"""
        ctx.logs.clear()
        got = dict(tune(clip, CachePath=path))
        return (got, any("(from the cache)" in m for _, m in ctx.logs),
                [m for t, m in ctx.logs if t == vs.MESSAGE_TYPE_WARNING and "CachePath" in m])

    folder = os.path.join(s.work, "cache_links")
    store = os.path.join(folder, "store")            # the target lies in another directory than the link
    os.makedirs(store)
    real, link = os.path.join(store, "real_cache"), os.path.join(folder, "link_cache")
    try:
        os.symlink(os.path.join("store", "real_cache"), link)
    except OSError as e:                             # Windows: needs the developer mode or an elevated process
        info(f"G10: skipped the symbolic link checks ({e})")
    else:
        for label in ("a link to a missing file", "a link to an empty file"):
            miss, hit = call(link), call(link)
            check(miss[0] == hit[0] == want and not miss[1] and hit[1] and not miss[2] and os.path.islink(link) and
                  os.path.isfile(real) and not os.path.islink(real), f"G10 CachePath: {label}: the target is written, the link stays",
                  "; ".join(miss[2]))
            open(real, "wb").close()
        with open(real, "w") as fp:
            fp.write("import vapoursynth as vs\n")
        r = call(link)
        check(r[0] == want and r[2] and os.path.islink(link) and open(real).read() == "import vapoursynth as vs\n",
              "G10 CachePath: a link to a file that is no cache: both are left alone", "; ".join(r[2]))
        loop = os.path.join(folder, "loop")
        os.symlink("loop", loop)
        r = call(loop)
        check(r[0] == want and r[2] and os.path.islink(loop), "G10 CachePath: a link to itself is left alone", "; ".join(r[2]))

    if hasattr(os, "mkfifo"):
        fifo = os.path.join(folder, "fifo")
        os.mkfifo(fifo)                              # opening it would wait for the other end forever
        null = os.path.join(folder, "null")
        os.symlink(os.devnull, null)                 # a link: a faulty version must not get to replace the device
        for label, path in (("a FIFO", fifo), ("a link to a character device", null)):
            before = os.stat(path)
            r = call(path)
            after = os.stat(path)
            check(r[0] == want and any("not a regular file" in m for m in r[2]) and
                  (after.st_mode, after.st_ino, after.st_dev) == (before.st_mode, before.st_ino, before.st_dev),
                  f"G10 CachePath: {label} is left alone", "; ".join(r[2]))
    check(not [f for d in (folder, store) for f in os.listdir(d) if f.endswith(".tmp")],
          "G10 CachePath, links and devices: no temporary file is left behind")


def g10_cache(s: Suite, ctx) -> None:
    """CachePath: a second call returns the stored result; any change of clip or arguments measures anew."""
    tune = ctx.core.qtgmc_hip.AutoTune
    path = os.path.join(s.work, "Önbellek_Ω.qtgmc")
    report = os.path.join(s.work, "cache_report.json")
    w, h = 192, 128
    frames = moving_frames("tff", 40, w, h)

    def clip_of(fr, prop=2, flipped=()):
        return planes_clip(ctx.core, lambda n: fr[n], len(fr), w, h, vs.YUV420P8, props={"_FieldBased": prop},
                           per_frame_props=lambda n: {"_FieldBased": 3 - prop} if n in flipped else {})
    clip = clip_of(frames)

    def call(c=clip, **kw) -> tuple[bool, dict, dict]:
        """(from the cache?, arguments, report)"""
        ctx.logs.clear()
        args = dict(tune(c, CachePath=path, ReportPath=report, **kw))
        with open(report, encoding="utf-8") as fp:
            return any("(from the cache)" in m for _, m in ctx.logs), args, json.load(fp)

    first, again = call(), call()
    check(not first[0] and again[0] and first[1:] == again[1:] and os.path.isfile(path),
          "G10 CachePath (non-ASCII): the second call returns the same arguments and report from the file", str(again[1]))
    check(not [f for f in os.listdir(s.work) if f.endswith(".tmp")], "G10 CachePath: no temporary file is left behind")
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        tune(clip, CachePath=path)
        times.append(1000 * (time.perf_counter() - t0))
    # Measured: under 2 ms. The limit leaves room for a machine that is busy with the other groups
    check(sorted(times)[10] < 5, "G10 CachePath: a hit takes under 5 ms, with the source frames that identify the clip",
          f"{min(times):.2f} ms at best, {sorted(times)[10]:.2f} ms median")

    good = open(path, "rb").read()
    other = [list(p) for p in frames]
    other[0] = [other[0][0].copy(), *other[0][1:]]
    other[0][0][0, 0] ^= 1
    late = [list(p) for p in frames]                 # one frame in the middle of the clip
    late[17] = [late[17][0] ^ 3, *late[17][1:]]
    weights = os.path.join(s.work, "cache_weights.bin")
    shutil.copy2(s.weights, weights)
    for label, c, kw in (("Budget", clip, {"Budget": "fast"}), ("Grain", clip, {"Grain": "denoise"}),
                         ("an explicit argument", clip, {"SourceMatch": 1}), ("Preset", clip, {"Preset": "Fast"}),
                         ("one changed source sample", clip_of(other), {}), ("the number of frames", clip_of(frames[:36]), {}),
                         ("a changed frame 17", clip_of(late), {}), ("_FieldBased", clip_of(frames, 1), {}),
                         ("_FieldBased of frames 20 to 24 alone", clip_of(frames, 2, range(20, 25)), {}),
                         ("WeightsPath", clip, {"WeightsPath": weights})):
        with open(path, "wb") as fp:
            fp.write(good)                           # the file of the plain call
        miss, hit = call(c, **kw), call(c, **kw)
        check(not miss[0] and hit[0] and miss[1:] == hit[1:], f"G10 CachePath: {label} invalidates the entry")
    for label, data in (("cut off", good[:len(good) // 2]), ("one flipped bit", good[:300] + bytes([good[300] ^ 1]) + good[301:]),
                        ("empty", b"")):
        with open(path, "wb") as fp:
            fp.write(data)
        r = call(clip_of(frames, 1))
        check(not r[0] and call(clip_of(frames, 1))[0], f"G10 CachePath: a damaged file ({label}) is measured again and replaced")
    call(WeightsPath=weights)
    os.utime(weights, (1, 1))
    check(not call(WeightsPath=weights)[0], "G10 CachePath: another weights file under the same name invalidates the entry")

    # Long clips are sampled. Nothing of the windows that the analysis looks at may change unnoticed
    n = 400
    many = moving_frames("tff", n, w, h)
    base = call(clip_of(many), Budget="fast")
    cut = [p if k < n // 2 else [p[0][::-1].copy(), *p[1:]] for k, p in enumerate(many)]
    for label, c in (("the second half of a long clip", clip_of(cut)),
                     ("_FieldBased of the second half of a long clip", clip_of(many, 2, range(n // 2, n)))):
        call(clip_of(many), Budget="fast")
        check(not base[0] and call(clip_of(many), Budget="fast")[0] and not call(c, Budget="fast")[0],
              f"G10 CachePath: {label} invalidates the entry")
    del many, cut, c

    # A file that is there but cannot be read is not ours to replace
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        locked = os.path.join(s.work, "locked_cache")
        shutil.copy2(path, locked)
        before = open(locked, "rb").read()
        os.chmod(locked, 0)
        ctx.logs.clear()
        got = dict(tune(clip, CachePath=locked))
        os.chmod(locked, 0o600)
        check(got == first[1] and open(locked, "rb").read() == before and
              any(t == vs.MESSAGE_TYPE_WARNING and "CachePath" in m for t, m in ctx.logs),
              "G10 CachePath: an existing file that cannot be read is not overwritten",
              "; ".join(m for t, m in ctx.logs if t == vs.MESSAGE_TYPE_WARNING))
    folder = os.path.join(s.work, "cache_folder")
    os.makedirs(folder)
    ctx.logs.clear()
    check(dict(tune(clip, CachePath=folder)) == first[1] and os.path.isdir(folder) and
          any(t == vs.MESSAGE_TYPE_WARNING and "CachePath" in m for t, m in ctx.logs), "G10 CachePath: a directory is left alone")
    g10_cache_links(s, ctx, clip, first[1])
    cwd = os.getcwd()
    os.chdir(s.work)
    try:
        alias = [("r.json", "./r.json"), (os.path.join(s.work, "r.json"), "r.json"),
                 (os.path.join("cache_folder", "..", "r.json"), "r.json")]
        if IS_WINDOWS:
            alias.append(("R.JSON", "r.json"))
        for a, b in alias:                           # neither file exists
            _expect_error(ctx, f"G10 CachePath={a}, ReportPath={b} -> vs.Error", "must not name the same file",
                          lambda a=a, b=b: tune(clip, CachePath=a, ReportPath=b))
        check(not os.path.exists("r.json"), "G10 CachePath = ReportPath: nothing is written")
    finally:
        os.chdir(cwd)
    keep = open(path, "rb").read()
    for key in ("CachePath", "ReportPath", "WeightsPath"):
        _expect_error(ctx, f"G10 {key} with an embedded NUL -> vs.Error", "NUL",
                      lambda key=key: tune(clip, **{key: os.fsencode(path) + b"\0.txt"}))
    check(open(path, "rb").read() == keep, "G10 an embedded NUL does not cut the path short")

    # DeviceId: that GPU runs the trials, and QTGMC is told to use it
    same = call(DeviceId=0)
    check(same[1] == first[1] and dict(tune(clip, device=0)) == first[1], "G10 DeviceId=0 is the default, and not returned")
    _expect_error(ctx, "G10 DeviceId=-1 -> vs.Error", "DeviceId must be >= 0", lambda: tune(clip, DeviceId=-1))
    _expect_error(ctx, "G10 DeviceId and device -> vs.Error", "aliases", lambda: tune(clip, DeviceId=0, device=0))
    call()
    keep = open(path, "rb").read()
    for _ in range(2):
        far = call(DeviceId=63)
        check(not far[0] and far[1].get("DeviceId") == 63 and far[2]["trials"]["status"] == "skipped" and
              any("DeviceId=63)" in m for _, m in ctx.logs) and open(path, "rb").read() == keep,
              "G10 DeviceId=63 (no such GPU): stage 1 settings, not cached", far[2]["trials"]["reason"])

    # The source fails after the source analysis, while the trial runs read their clips
    reads = [0, 0]

    def flaky(k):
        reads[0] += 1
        if reads[0] == reads[1]:
            raise RuntimeError("the disc is scratched here")
        return long[k]
    long = moving_frames("tff", 400, w, h)
    for turn in range(2):
        reads[:] = [0, reads[0]]                     # the second time, the last read of the first one fails
        ctx.logs.clear()
        got = dict(tune(planes_clip(ctx.core, flaky, 400, w, h, vs.YUV420P8, props={"_FieldBased": 2}), ReportPath=report,
                        CachePath=os.path.join(s.work, f"flaky_cache{turn}")))
        with open(report, encoding="utf-8") as fp:
            t = json.load(fp)["trials"]
        if turn == 0:
            check(t["status"] == "scored", "G10 long clip: settled by trial runs", t["reason"])
        else:
            check(t["status"] == "failed" and "scratched" in t["reason"] and not t["candidates"] and not t["clips"] and
                  set(got) == {"Preset", "TFF"} and not os.path.exists(os.path.join(s.work, "flaky_cache1")),
                  "G10 a read error of the trial runs: stage 1 settings, not cached", f"{got}, {t['reason']}")
    del long

    foreign = os.path.join(s.work, "script.vpy")
    with open(foreign, "w") as fp:
        fp.write("import vapoursynth as vs\n")
    ctx.logs.clear()
    got = dict(tune(clip, CachePath=foreign))
    check(got == first[1] and open(foreign).read() == "import vapoursynth as vs\n" and
          any("left alone" in m for t, m in ctx.logs if t == vs.MESSAGE_TYPE_WARNING),
          "G10 CachePath: a file that is no cache is not overwritten")
    got = dict(tune(clip, CachePath=os.path.join(s.work, "missing_dir", "c")))
    check(got == first[1], "G10 CachePath in a missing directory: a warning, the result is returned")
    prog = clip_of(moving_frames("prog", 40, w, h), 0)
    for _ in range(2):
        _expect_error(ctx, "G10 CachePath: the wrong-tool stop is cached as a stop", "progressive",
                      lambda: tune(prog, CachePath=path))
    check(any("(from the cache)" in m for _, m in ctx.logs), "G10 CachePath: the second stop comes from the file")
    del clip, prog, tune


def g10_autotune(s: Suite) -> None:
    print("\n=== G10: AutoTune ===", flush=True)
    clips = {}
    for kind, tag in (("tff", "t"), ("bff", "t"), ("prog", "t"), ("film", "t")):   # bff: wrong flag on purpose
        clips[kind] = os.path.join(s.work, f"auto_{kind}.y4m")
        write_y4m(clips[kind], moving_frames(kind, 90), 320, 192, 8, "420", 25, 1, tag)
    report = os.path.join(s.work, "Rapor_Öçşğü_Ω.json")

    def cli_report(y4m: str, *flags: str) -> tuple[int, dict]:
        r = subprocess.run([s.cli, "-i", y4m, "--auto-dry-run", "--auto-json", "-", *flags], capture_output=True)
        return r.returncode, json.loads(r.stdout.decode("utf-8"))

    def comparable(rep: dict) -> dict:
        return {k: v for k, v in rep.items() if k not in ("source", "timing")}

    with fresh_core(s.plugin) as ctx:
        tune = ctx.core.qtgmc_hip.AutoTune
        cases = [("test clip", s.clip_y4m, {}, []),
                 ("TFF", clips["tff"], {"Preset": "Fast", "FPSDivisor": 2}, ["--preset", "Fast", "--fps-divisor", "2"]),
                 ("BFF flagged TFF", clips["bff"], {"Preset": "Fast", "Grain": "keep", "Budget": "thorough"},
                  ["--preset", "Fast", "--auto-grain", "keep", "--auto-budget", "thorough"])]
        for name, y4m, kw, flags in cases:
            clip = s.src(ctx, y4m)
            args = dict(tune(clip, ReportPath=report, **kw))
            with open(report, encoding="utf-8") as fp:
                rep = json.load(fp)
            rc, rep_cli = cli_report(y4m, *flags)
            check(comparable(rep) == comparable(rep_cli) and rc == 0,
                  f"G10 {name}: AutoTune and --auto-dry-run give the same report", f"rc {rc}, {args}")
            check(rep["trials"]["status"] == "scored" and len(rep["trials"]["candidates"]) > 3,
                  f"G10 {name}: settled by trial runs", f"{rep['trials']['winner']}, {rep['trials']['reason']}")
            want = "BFF" if "BFF" in name else "TFF"
            check(args["TFF"] == (want == "TFF") and rep["field_order"]["order"] == want, f"G10 {name}: field order {want}",
                  f"e {rep['field_order']['e']}, {rep['field_order']['confidence']}")
            got = seq_md5s(s.qtgmc(ctx, clip, **args))
            ref = s.cli_md5s(y4m, shlex.split(rep_cli["recommendation"]["cli"]))
            same, detail = md5_cmp(got, ref)
            check(same, f"G10 {name}: QTGMC(clip, **AutoTune(clip)) == CLI", detail)
        paste = [m for t, m in ctx.logs if "core.qtgmc_hip.QTGMC(clip, Preset=" in m and "Field order" in m]
        check(len(paste) == len(cases) and all(t == vs.MESSAGE_TYPE_INFORMATION for t, m in ctx.logs if m in paste),
              "G10 summary and paste line are logged as information")
        check(any("flagged TFF, but its motion is BFF" in m for m in paste), "G10 the wrong flag is reported")

        user = dict(tune(s.src(ctx, clips["tff"]), TFF=False, SourceMatch=1, Lossless=2))
        check(user["TFF"] == 0 and user["SourceMatch"] == 1 and user["Lossless"] == 2,
              "G10 explicit arguments are kept", str(user))
        for kind, needle in (("prog", "progressive"), ("film", "telecined")):
            clip = s.src(ctx, clips[kind])
            _expect_error(ctx, f"G10 {kind}: vs.Error with guidance", needle, lambda clip=clip: tune(clip))
            _expect_error(ctx, f"G10 {kind}: the error names Force=True", "Force=True", lambda clip=clip: tune(clip))
            check(cli_report(clips[kind])[0] == 3, f"G10 {kind}: the CLI exits with code 3")
            forced = dict(tune(clip, Force=True))
            f = s.qtgmc(ctx, clip, **forced).get_frame(0)
            check({"Preset", "TFF"} <= set(forced) and f.width == 320, f"G10 {kind}: Force=True returns usable arguments",
                  str(forced))
            del f, clip
        noisy = [[np.clip(np.rint(p + np.random.default_rng(n).normal(0, 5, p.shape)), 16, 235).astype(np.uint8)
                  for p in planes] for n, planes in enumerate(moving_frames("tff", 40))]
        clip = planes_clip(ctx.core, lambda n: noisy[n], 40, 320, 192, vs.YUV420P8, props={"_FieldBased": 2})
        quiet, loud = dict(tune(clip)), dict(tune(clip, Grain="denoise"))
        pinned = dict(tune(clip, Grain="denoise", EZDenoise=0.7))
        check("EZDenoise" not in quiet and 0.8 <= loud.get("EZDenoise", 0) <= 3.0 and
              abs(pinned["EZDenoise"] - 0.7) < 1e-6 and "ChromaNoise" not in pinned,
              "G10 noise: only Grain='denoise' denoises, an explicit EZDenoise wins", f"{quiet} | {loud} | {pinned}")
        g10_cache(s, ctx)
        _expect_error(ctx, "G10 Preset='Auto' -> points to AutoTune", "AutoTune",
                      lambda: s.qtgmc(ctx, clip, Preset="Auto"))
        del clip, tune


def main() -> int:
    global ALTSEARCHPATH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin", default=_default_artifact(REPO, "libqtgmc_hip.so", "qtgmc_hip.dll"),
                    help="plugin file (default: build/ or build/Release/ libqtgmc_hip.so | qtgmc_hip.dll)")
    ap.add_argument("--cli", default=_default_artifact(REPO, "qtgmc-hip", "qtgmc-hip.exe"),
                    help="CLI binary (default: build/ or build/Release/ qtgmc-hip | qtgmc-hip.exe)")
    ap.add_argument("--weights", default=None, help="nnedi3_weights.bin (default: next to the plugin)")
    ap.add_argument("--vspipe", default=shutil.which("vspipe") or ("vspipe.exe" if IS_WINDOWS else "vspipe"),
                    help="vspipe executable (default: vspipe from PATH)")
    ap.add_argument("--clip", default=os.path.join(REPO, "..", "testvid_outputs", "interlaced_inputs",
                                                   "360p_Jellyfish_interlaced_tff.mkv"))
    ap.add_argument("--workdir", default=None,
                    help="scratch directory, kept (caller cleans it up); default: a temporary directory "
                         "removed on exit")
    ap.add_argument("--only", default="", help="comma separated groups, e.g. G1,G5")
    ap.add_argument("--bench", action="store_true", help="full gate-8 benchmark table")
    ap.add_argument("--jobs", type=int, default=4, help="parallel CLI reference runs")
    ap.add_argument("--altsearchpath", action="store_true",
                    help="LoadPlugin(..., altsearchpath=True): let Windows search PATH for the plugin's "
                         "DLL dependencies (dev builds only; masks packaging bugs)")
    args = ap.parse_args()
    ALTSEARCHPATH = args.altsearchpath
    if args.weights is None:
        # build tree: next to the plugin; portable dist/: <plugin dir>/qtgmc_hip/; else next to the CLI
        pdir = os.path.dirname(os.path.abspath(args.plugin))
        cdir = os.path.dirname(os.path.abspath(args.cli))
        cands = [os.path.join(pdir, "nnedi3_weights.bin"),
                 os.path.join(pdir, "qtgmc_hip", "nnedi3_weights.bin"),
                 os.path.join(cdir, "nnedi3_weights.bin")]
        args.weights = next((c for c in cands if os.path.exists(c)), cands[0])
    for p in (args.plugin, args.cli, args.weights):
        if not os.path.exists(p):
            print(f"[FAIL] missing {p}")
            return 2

    own_workdir = args.workdir is None
    if own_workdir:
        args.workdir = tempfile.mkdtemp(prefix="qtgmc_vs_tests.")
    try:
        return run_suite(args)
    finally:
        if own_workdir:
            gc.collect()   # drop memory maps of scratch files first (Windows cannot delete mapped files)
            shutil.rmtree(args.workdir, ignore_errors=True)


def run_suite(args: argparse.Namespace) -> int:
    s = Suite(args)
    print(f"=== qtgmc_hip VapourSynth suite: plugin {s.plugin} | CLI {s.cli} ===", flush=True)
    s.prepare_clip()
    groups = [("G1", g1_cli_vs), ("G2", g2_random_seek), ("G3", g3_short_clips), ("G4", g4_formats),
              ("G5", g5_props), ("G6", g6_multi_instance), ("G7", g7_lifecycle),
              ("G8", lambda s_: g8_bench(s_, args.bench)), ("G9", g9_validation), ("G10", g10_autotune)]
    only = {g.strip().upper() for g in args.only.split(",") if g.strip()}
    t_all = time.time()
    for name, fn in groups:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            fn(s)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            check(False, f"{name} crashed", f"{type(e).__name__}: {e}")
        info(f"({name}: {time.time() - t0:.1f} s)")
    total = RESULTS["pass"] + RESULTS["fail"]
    print(f"\n=== {RESULTS['pass']}/{total} checks passed in {time.time() - t_all:.1f} s ===")
    if FAILED:
        print("FAILED:\n  " + "\n  ".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
