#!/usr/bin/env python3
"""qtgmc_hip smoke test for CI runners without a GPU (and a quick sanity check on GPU machines).

  python tests/vs/ci_smoke.py --plugin <qtgmc_hip.dll | libqtgmc_hip.so> --cli <qtgmc-hip[.exe]>
                              [--weights nnedi3_weights.bin] [--vspipe vspipe] [--expect-gpu]

Checks (one [PASS]/[FAIL]/[SKIP] line each; exit code 1 if anything failed):
  1  LoadPlugin, core.qtgmc_hip namespace, QTGMC registered with the expected key parameters
  2  QTGMC(BlankClip 640x480 YUV420P8, TFF=True): no GPU -> clean vs.Error "no GPU device found";
     --expect-gpu -> a frame is rendered
  3  non-ASCII UTF-8 WeightsPath: an existing directory passes argument parsing (no GPU: the error is
     "no GPU device found", not "does not exist"); a missing one reports the intact UTF-8 path
  4  plugin copied into a non-ASCII directory loads in a fresh process (plugin_path round-trips)
  5  20x fresh core -> LoadPlugin -> teardown in a child process that exits with code 0
     (Windows: GET_MODULE_HANDLE_EX_FLAG_PIN, Linux: -z nodelete)
  6  vspipe runs a script that loads the plugin and outputs a BlankClip (exit code 0)
  7  CLI: --help prints the usage (also from a non-ASCII working directory); --benchmark fails
     cleanly with "[Error]" without a GPU, or completes with --expect-gpu
  8  AutoTune: registered, needs no GPU, returns valid QTGMC arguments, rejects bad arguments, writes a
     UTF-8 ReportPath, reuses and replaces its CachePath; the CLI --auto-dry-run runs without a GPU

Needs only Python 3.10+ and the vapoursynth module (no numpy). Every child process has a timeout,
so a hang at plugin load / core teardown / process exit fails the check instead of the CI job.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

import vapoursynth as vs

IS_WINDOWS = sys.platform == "win32"
NON_ASCII_DIR = "Ünïcødé_Öçşğü_Ω"
NO_GPU = "no GPU device found"
EXPECTED_ARGS = {           # name -> type in the registered QTGMC signature (src/vs_plugin.cpp kArgs)
    "clip": "vnode", "Preset": "data", "TFF": "int", "WeightsPath": "data", "DeviceId": "int",
    "ShowSettings": "int", "SourceMatch": "int", "ProgSADMask": "float",
}
AUTOTUNE_ARGS = {
    "clip": "vnode", "Budget": "data", "Grain": "data", "ReportPath": "data", "CachePath": "data",
    "Force": "int", "TFF": "int", "Preset": "data", "DeviceId": "int", "device": "int",
}
UTF8 = {"encoding": "utf-8", "errors": "replace"}
TIMEOUT = 180
RESULTS = {"pass": 0, "fail": 0, "skip": 0}
FAILED: list[str] = []


def check(cond: bool, label: str, detail: str = "") -> bool:
    RESULTS["pass" if cond else "fail"] += 1
    if not cond:
        FAILED.append(label)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}" + (f" :: {detail}" if detail else ""), flush=True)
    return cond


def skip(label: str, why: str) -> None:
    RESULTS["skip"] += 1
    print(f"[SKIP] {label} :: {why}", flush=True)


def short(text: str, n: int = 240) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else "..." + text[-n:]


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    return env


def run(cmd: list[str], timeout: int = TIMEOUT, **kw) -> subprocess.CompletedProcess:
    """subprocess.run with UTF-8 decoding and a timeout (a hang becomes rc=-999)."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=child_env(), **UTF8, **kw)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return subprocess.CompletedProcess(cmd, -999, out, err + f"\n[timeout after {timeout} s]")
    except OSError as e:
        return subprocess.CompletedProcess(cmd, -998, "", f"cannot start {cmd[0]}: {e}")


def no_mojibake(text: str) -> bool:
    """UTF-8 decoded as cp1252/latin-1 shows up as 'Ã'/'Â' pairs; a failed decode as U+FFFD."""
    return "�" not in text and "Ã" not in text and "Â" not in text


def path_parts(path: str) -> list[str]:
    """Path components split on '/' and '\\' alike: VapourSynth reports plugin_path with '/' on
    Windows too, while os.path.join (and so the expected path) uses '\\'."""
    return [p for p in re.split(r"[\\/]+", path) if p]


def rc_text(rc: int) -> str:
    """'rc=3221225477 (0xC0000005)': Windows NTSTATUS crash codes are unreadable in decimal."""
    return f"rc={rc}" + (f" (0x{rc & 0xFFFFFFFF:08X})" if rc > 255 else "")


# ----------------------------------------------------------------------------
# Fresh VapourSynth cores (one environment per use, destroyed afterwards)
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
        previous, self.current = self.current, environment
        return previous

    def is_alive(self, environment) -> bool:
        return environment is not None


_POLICY: _FreshPolicy | None = None


@contextlib.contextmanager
def fresh_core():
    global _POLICY
    if _POLICY is None:
        _POLICY = _FreshPolicy()
        vs.register_policy(_POLICY)
    data = _POLICY.api.create_environment()
    previous, _POLICY.current = _POLICY.current, data
    try:
        yield vs.core.core
    finally:
        _POLICY.current = previous
        gc.collect()
        _POLICY.api.destroy_environment(data)
        del data
        gc.collect()


def same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def load_plugin(core: vs.Core, path: str) -> None:
    """LoadPlugin, tolerating an autoloaded copy of the same file (a different one is an error)."""
    try:
        loaded = core.qtgmc_hip
    except AttributeError:
        core.std.LoadPlugin(path)
        return
    if not same_file(loaded.plugin_path, path):
        raise vs.Error(f"qtgmc_hip is already loaded from {loaded.plugin_path} (autoload?), not {path}")


def qtgmc_blank(core: vs.Core, **kw) -> vs.VideoNode:
    clip = core.std.BlankClip(format=vs.YUV420P8, width=640, height=480, length=8)
    return core.qtgmc_hip.QTGMC(clip, TFF=True, **kw)


def expect_qtgmc(core: vs.Core, label: str, expect_gpu: bool, want_error: str | None = None,
                 forbid: str | None = None, **kw) -> str:
    """Run QTGMC on a BlankClip. want_error: required substring of the vs.Error (None: no GPU ->
    'no GPU device found', GPU -> success with one rendered frame). Returns the error text."""
    try:
        node = qtgmc_blank(core, **kw)
        frame = node.get_frame(0)
        detail = f"rendered frame 0 ({frame.width}x{frame.height}, {node.num_frames} frames)"
        del frame, node
        ok = want_error is None and expect_gpu
        check(ok, label, detail if ok else f"expected vs.Error ({want_error or NO_GPU}), got {detail}")
        return ""
    except vs.Error as e:
        msg = str(e)
        needle = want_error or (None if expect_gpu else NO_GPU)
        ok = needle is not None and needle in msg and (forbid is None or forbid not in msg)
        check(ok, label, short(msg))
        return msg


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def check1_registration(a: argparse.Namespace) -> bool:
    print("\n=== 1: LoadPlugin + QTGMC registration ===", flush=True)
    try:
        with fresh_core() as core:
            load_plugin(core, a.plugin)
            ns = core.qtgmc_hip
            check(same_file(ns.plugin_path, a.plugin), "1 LoadPlugin -> core.qtgmc_hip",
                  f"{ns.identifier} from {ns.plugin_path}")
            fn = ns.QTGMC
            sig = {}
            for part in fn.signature.split(";"):
                if part:
                    name, typ, *_ = part.split(":")
                    sig[name] = typ
            bad = {k: sig.get(k) for k, t in EXPECTED_ARGS.items() if sig.get(k) != t}
            check(not bad, "1 QTGMC signature has the expected key parameters",
                  f"{len(sig)} arguments" + (f"; missing/wrong: {bad}" if bad else ""))
            check(fn.return_signature.startswith("clip:vnode"), "1 QTGMC returns a clip", fn.return_signature)
            return True
    except Exception as e:  # noqa: BLE001
        check(False, "1 LoadPlugin -> core.qtgmc_hip", f"{type(e).__name__}: {short(e, 400)}")
        return False


def check2_no_gpu_error(a: argparse.Namespace) -> None:
    print("\n=== 2: QTGMC on a BlankClip ===", flush=True)
    label = ("2 QTGMC(BlankClip 640x480 YUV420P8, TFF=True) renders" if a.expect_gpu else
             f"2 QTGMC(BlankClip 640x480 YUV420P8, TFF=True) -> clean vs.Error '{NO_GPU}'")
    kw = {"WeightsPath": a.weights} if a.weights else {}
    with fresh_core() as core:
        load_plugin(core, a.plugin)
        expect_qtgmc(core, label, a.expect_gpu, **kw)


def check3_utf8_weights(a: argparse.Namespace, tmp: str) -> None:
    print("\n=== 3: non-ASCII UTF-8 WeightsPath ===", flush=True)
    wdir = os.path.join(tmp, NON_ASCII_DIR)
    missing = os.path.join(wdir, "missing_Ω", "nnedi3_weights.bin")
    with fresh_core() as core:
        load_plugin(core, a.plugin)
        if a.weights:
            os.makedirs(wdir, exist_ok=True)
            shutil.copy2(a.weights, os.path.join(wdir, "nnedi3_weights.bin"))
            what = "renders" if a.expect_gpu else f"passes parse_args -> '{NO_GPU}'"
            expect_qtgmc(core, f"3 WeightsPath=<{NON_ASCII_DIR}/> (existing) {what}", a.expect_gpu,
                         forbid="does not exist", WeightsPath=wdir)
        else:
            skip("3 WeightsPath=<non-ASCII dir> (existing)", "no --weights given")
        msg = expect_qtgmc(core, "3 WeightsPath=<missing non-ASCII path> -> 'does not exist'", a.expect_gpu,
                           want_error="does not exist", WeightsPath=missing)
        check(missing in msg and no_mojibake(msg), "3 missing-path error carries the intact UTF-8 path",
              short(msg))


def check4_non_ascii_plugin_dir(a: argparse.Namespace, tmp: str) -> None:
    print("\n=== 4: plugin in a non-ASCII directory (fresh process) ===", flush=True)
    pdir = os.path.join(tmp, NON_ASCII_DIR, "plugin_Ω")
    os.makedirs(pdir, exist_ok=True)
    dst = os.path.join(pdir, os.path.basename(a.plugin))
    shutil.copy2(a.plugin, dst)
    deps = []
    if IS_WINDOWS:
        # private runtime DLLs placed next to the plugin (e.g. amdhip64_*.dll on a CI runner): the
        # Windows plugin loader searches only the DLL's own directory and System32, never PATH
        src_dir = os.path.dirname(a.plugin)
        for dll in glob.glob(os.path.join(src_dir, "*.dll")):
            if not same_file(dll, a.plugin):
                shutil.copy2(dll, pdir)
                deps.append(os.path.basename(dll))
    r = run([sys.executable, "-B", os.path.abspath(__file__), "--child", "load", "--plugin", dst,
             "--cli", a.cli] + (["--expect-gpu"] if a.expect_gpu else []))
    out = r.stdout + r.stderr
    ok = r.returncode == 0 and "CHILD-LOAD-OK" in out
    check(ok, f"4 LoadPlugin from <{NON_ASCII_DIR}/plugin_Ω/> in a fresh process",
          (f"+{len(deps)} sibling DLLs; " if deps else "") + f"rc={r.returncode} " + short(out, 400 if not ok else 200))
    # plugin_path must name the very same file (samefile: immune to the 8.3 short %TEMP% prefix such as
    # C:/Users/RUNNER~1, to '/' vs '\\' and to drive-letter case) AND carry the non-ASCII components
    # verbatim: a lossy ANSI round-trip turns 'Ω' into '?' (samefile would fail on the mangled path
    # anyway, but the component check says why), a cp1252 mis-decode yields 'Ã'/'Â', a bad decode U+FFFD.
    # Only the components created here are compared literally; the prefix belongs to the runner.
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("plugin_path=")), "")
    reported = line[len("plugin_path="):].strip()
    want_tail = [NON_ASCII_DIR, "plugin_Ω", os.path.basename(dst)]
    got_tail = path_parts(reported)[-3:]
    if IS_WINDOWS and got_tail:   # case-insensitive NTFS: the file name's case may legally differ
        got_tail[-1], want_tail[-1] = got_tail[-1].lower(), want_tail[-1].lower()
    same = bool(reported) and os.path.isfile(dst) and same_file(reported, dst)
    tail_ok = got_tail == want_tail
    check(ok and same and tail_ok and no_mojibake(reported),
          "4 plugin_path round-trips as UTF-8 (no mojibake)",
          f"samefile={same} components={'ok' if tail_ok else got_tail} :: " + short(line or r.stdout, 200))


def check5_lifecycle(a: argparse.Namespace) -> None:
    print("\n=== 5: 20x fresh core -> LoadPlugin -> teardown (child process) ===", flush=True)
    r = run([sys.executable, "-B", os.path.abspath(__file__), "--child", "lifecycle", "--plugin", a.plugin,
             "--cli", a.cli] + (["--expect-gpu"] if a.expect_gpu else []) +
            (["--weights", a.weights] if a.weights else []), timeout=600)
    out = r.stdout + r.stderr
    check(r.returncode == 0 and "CHILD-LIFECYCLE-OK 20/20" in out,
          "5 20x core lifecycle" + (" (+ QTGMC frame)" if a.expect_gpu else "") + ", process exit code 0",
          f"rc={r.returncode} " + short(out))


VPY = r'''
import vapoursynth as vs
core = vs.core
try:
    core.qtgmc_hip                      # autoloaded copy (same file is fine)
except AttributeError:
    core.std.LoadPlugin(plugin)
clip = core.std.BlankClip(format=vs.YUV420P8, width=640, height=480, length=10)
if globals().get("qtgmc") == "1":
    clip = core.qtgmc_hip.QTGMC(clip, TFF=True, Preset="Fast")
clip.set_output()
'''


def check6_vspipe(a: argparse.Namespace, tmp: str) -> None:
    print("\n=== 6: vspipe ===", flush=True)
    if not (shutil.which(a.vspipe) or os.path.isfile(a.vspipe)):
        check(False, "6 vspipe available", f"not found: {a.vspipe}")
        return
    vpy = os.path.join(tmp, "smoke.vpy")
    with open(vpy, "w", encoding="utf-8") as fp:
        fp.write(VPY)
    r = run([a.vspipe, "-a", f"plugin={a.plugin}", "-c", "y4m", vpy, os.devnull])
    check(r.returncode == 0, f"6 vspipe -c y4m (LoadPlugin + BlankClip) -> {os.devnull} exit code 0",
          f"rc={r.returncode} " + short(r.stderr))
    if a.expect_gpu:
        r = run([a.vspipe, "-a", f"plugin={a.plugin}", "-a", "qtgmc=1", vpy, "--"])
        check(r.returncode == 0, "6 vspipe QTGMC(BlankClip) exit code 0", f"rc={r.returncode} " + short(r.stderr))


def check7_cli(a: argparse.Namespace, tmp: str) -> None:
    print("\n=== 7: CLI ===", flush=True)
    r = run([a.cli, "--help"])
    out = r.stdout + r.stderr
    check(r.returncode == 0 and "Usage:" in out, "7 CLI --help prints the usage, exit code 0",
          f"rc={r.returncode}, {len(out.splitlines())} lines")
    cwd = os.path.join(tmp, NON_ASCII_DIR, "cwd_Ω")
    os.makedirs(cwd, exist_ok=True)
    r = run([a.cli, "--help"], cwd=cwd)
    check(r.returncode == 0 and "Usage:" in r.stdout + r.stderr, f"7 CLI --help from <{NON_ASCII_DIR}/cwd_Ω/>",
          f"rc={r.returncode}")
    cmd = [a.cli, "--benchmark", "--bench-size", "320x240", "--bench-frames", "8"]
    if a.weights:
        cmd += ["--nnedi3-weights", a.weights]
    r = run(cmd)
    if a.expect_gpu:
        check(r.returncode == 0 and "[Done]" in r.stderr, "7 CLI --benchmark 320x240 completes",
              f"rc={r.returncode} " + short(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""))
    else:
        # 0 < rc < 256: a normal error exit, not a signal (rc < 0) or an NTSTATUS crash code (0xC0000005)
        check(0 < r.returncode < 256 and "[Error]" in r.stderr,
              "7 CLI --benchmark without a GPU -> clean [Error], non-zero exit",
              rc_text(r.returncode) + " " + short(r.stderr))


def moving_clip(core, width: int = 192, height: int = 128, num: int = 40):
    """A smooth texture panning 2 pixels per field, TFF"""
    span = width + 4 * num + 8
    tex = [bytes(int(125 + 40 * math.sin(x / 3.1 + y / 5.3) + 30 * math.sin(x / 7.7 - y / 4.1)) for x in range(span))
           for y in range(height)]
    blank = core.std.SetFrameProps(core.std.BlankClip(format=vs.YUV420P8, width=width, height=height, length=num,
                                                      color=[0, 128, 128], keep=False), _FieldBased=2)

    def fill(n, f):
        out = f.copy()
        ptr, stride = out.get_write_ptr(0), out.get_stride(0)
        base = ptr if isinstance(ptr, int) else ctypes.cast(ptr, ctypes.c_void_p).value
        for y in range(height):
            x = 2 * (2 * n + (y & 1))
            ctypes.memmove(base + y * stride, tex[y][x:x + width], width)
        return out
    return core.std.ModifyFrame(blank, blank, fill)


def check8_autotune(a: argparse.Namespace, tmp: str) -> None:
    print("\n=== 8: AutoTune ===", flush=True)
    with fresh_core() as core:
        load_plugin(core, a.plugin)
        fn = core.qtgmc_hip.AutoTune

        def names(f) -> dict[str, str]:
            return dict(p.split(":")[:2] for p in f.signature.split(";") if p)
        sig, qtgmc = names(fn), names(core.qtgmc_hip.QTGMC)
        bad = {k: sig.get(k) for k, t in AUTOTUNE_ARGS.items() if sig.get(k) != t}
        own = {"Budget", "Grain", "ReportPath", "CachePath", "Force"}
        strange = {k for k in sig if k not in own and qtgmc.get(k) != sig[k]}
        check(not bad and not strange, "8 AutoTune signature: expected parameters, the rest as in QTGMC",
              f"{len(sig)} arguments" + (f"; missing/wrong: {bad} {strange}" if bad or strange else ""))
        clip = core.std.SetFrameProps(core.std.BlankClip(format=vs.YUV420P8, width=640, height=480, length=30),
                                      _FieldBased=1)
        report = os.path.join(tmp, NON_ASCII_DIR, "report_Ω.json")
        os.makedirs(os.path.dirname(report), exist_ok=True)
        got = dict(fn(clip, Preset="Fast", ReportPath=report))
        preset = got.get("Preset")
        preset = preset.decode() if isinstance(preset, bytes) else preset
        check(set(got) == {"Preset", "TFF"} and preset == "Fast" and got["TFF"] == 0,
              "8 AutoTune(BlankClip flagged BFF) -> Preset and TFF, without a GPU" if not a.expect_gpu else
              "8 AutoTune(BlankClip flagged BFF) -> Preset and TFF", str(got))
        try:
            with open(report, encoding="utf-8") as fp:
                rep = json.load(fp)
            check(rep["recommendation"]["params"] == {"Preset": "Fast", "TFF": False},
                  "8 ReportPath=<non-ASCII path> holds the report as UTF-8 JSON")
        except (OSError, ValueError, KeyError) as e:
            check(False, "8 ReportPath=<non-ASCII path> holds the report as UTF-8 JSON", f"{type(e).__name__}: {e}")
        kept = {v: dict(fn(clip, StabilizeNoise=v)).get("StabilizeNoise") for v in (0, 1)}
        check(kept == {0: 0, 1: 1}, "8 AutoTune(StabilizeNoise=0 / 1) is kept", str(kept))
        for label, needle, kw in (("Budget='huge'", "budget", {"Budget": "huge"}),
                                  ("Grain='some'", "grain", {"Grain": "some"}),
                                  ("Preset='Auto'", "AutoTune", {"Preset": "Auto"}),
                                  ("Preset='Nope'", "unknown Preset", {"Preset": "Nope"}),
                                  ("TR2=9", "TR2", {"TR2": 9}),
                                  ("ReportPath=''", "ReportPath must not be empty", {"ReportPath": ""}),
                                  ("CachePath=''", "CachePath must not be empty", {"CachePath": ""}),
                                  ("CachePath=ReportPath", "must not name the same file",
                                   {"CachePath": report, "ReportPath": report}),
                                  ("CachePath=ReportPath by another name", "must not name the same file",
                                   {"CachePath": os.path.join(tmp, "new.json"),
                                    "ReportPath": os.path.join(tmp, NON_ASCII_DIR, "..", "new.json")}),
                                  ("CachePath with a NUL", "NUL", {"CachePath": os.fsencode(report) + b"\0x"}),
                                  ("ReportPath with a NUL", "NUL", {"ReportPath": os.fsencode(report) + b"\0x"}),
                                  ("WeightsPath with a NUL", "NUL", {"WeightsPath": os.fsencode(report) + b"\0x"}),
                                  ("DeviceId=-1", "DeviceId must be >= 0", {"DeviceId": -1}),
                                  ("ReportPath=<missing directory>", "cannot open ReportPath",
                                   {"ReportPath": os.path.join(tmp, "missing_dir", "r.json")})):
            try:
                check(False, f"8 AutoTune({label}) -> vs.Error", f"returned {fn(clip, **kw)}")
            except vs.Error as e:
                check(needle in str(e), f"8 AutoTune({label}) -> vs.Error", short(e))
        try:
            core.qtgmc_hip.QTGMC(clip, Preset="Auto")
            check(False, "8 QTGMC(Preset='Auto') -> vs.Error pointing to AutoTune", "accepted")
        except vs.Error as e:
            check("AutoTune" in str(e), "8 QTGMC(Preset='Auto') -> vs.Error pointing to AutoTune", short(e))
        rgb = core.std.BlankClip(format=vs.RGB24, width=64, height=48, length=2)
        try:
            fn(rgb)
            check(False, "8 AutoTune(RGB24) -> vs.Error", "accepted")
        except vs.Error as e:
            check("only constant-format YUV" in str(e), "8 AutoTune(RGB24) -> vs.Error", short(e))
        del rgb
        # A still clip needs no trial runs, so its result is cached with and without a GPU
        still = os.path.join(tmp, NON_ASCII_DIR, "still_Ω.cache")

        def cached(**kw) -> bool:
            logs: list[str] = []
            handle = core.add_log_handler(lambda _t, m: logs.append(m))
            try:
                fn(clip, CachePath=still, **kw)
            finally:
                core.remove_log_handler(handle)
            return any("(from the cache)" in m for m in logs)
        seen = [cached(), cached()]
        old = open(still, "rb").read() if os.path.isfile(still) else b""
        seen += [cached(Budget="fast"), cached(Budget="fast")]
        new = open(still, "rb").read() if os.path.isfile(still) else b""
        check(seen == [False, True, False, True] and old and new and old != new and
              not [f for f in os.listdir(os.path.dirname(still)) if f.endswith(".tmp")],
              "8 CachePath: the second call is a hit, another Budget replaces the existing file", str(seen))
        with open(still, "wb") as fp:
            fp.write(b"not a cache")
        check(not cached() and open(still, "rb").read() == b"not a cache", "8 CachePath: a file that is no cache is left alone")
        # A clip on which trial runs make sense: with a GPU they are run, without one the source analysis has to do
        moving = moving_clip(core)
        cache = os.path.join(tmp, NON_ASCII_DIR, "cache_Ω.txt")
        logs: list[str] = []
        handle = core.add_log_handler(lambda _t, m: logs.append(m))
        runs = [dict(fn(moving, Preset="Fast", ReportPath=report, CachePath=cache)) for _ in range(2)]
        core.remove_log_handler(handle)
        with open(report, encoding="utf-8") as fp:
            trials = json.load(fp)["trials"]
        hit = "(from the cache)" in logs[-1]
        if a.expect_gpu:
            check(trials["status"] == "scored" and len(trials["candidates"]) > 3 and runs[0] == runs[1] and hit,
                  "8 AutoTune(moving clip) -> settled by trial runs, the second call comes from CachePath",
                  f"{runs[0]} | {trials['reason']}")
        else:
            check(trials["status"] == "skipped" and "no usable GPU" in trials["reason"] and runs[0] == runs[1] and
                  set(runs[0]) == {"Preset", "TFF"} and runs[0]["TFF"] == 1,
                  "8 AutoTune(moving clip) without a GPU -> source analysis alone, with a note",
                  f"{runs[0]} | {trials['reason']}")
            check(not hit and not os.path.exists(cache), "8 a result without trial runs is not cached")
        del clip, moving, fn
    y4m = os.path.join(tmp, "still.y4m")
    with open(y4m, "wb") as fp:
        fp.write(b"YUV4MPEG2 W64 H48 F25:1 Ib A1:1 C420mpeg2\n")
        for _ in range(20):
            fp.write(b"FRAME\n" + bytes([90]) * (64 * 48) + bytes([128]) * (64 * 48 // 2))
    r = run([a.cli, "-i", y4m, "--auto-dry-run"])
    check(r.returncode == 2 and "CLI: " in r.stderr and "--order bff" in r.stderr,
          "8 CLI --auto-dry-run of a still picture: exit code 2 (low confidence), order from the flag",
          f"rc={r.returncode} " + short(r.stderr))


# ----------------------------------------------------------------------------
# Child processes
# ----------------------------------------------------------------------------
def child_load(a: argparse.Namespace) -> int:
    with fresh_core() as core:
        load_plugin(core, a.plugin)
        ns = core.qtgmc_hip
        print(f"plugin_path={ns.plugin_path}", flush=True)
        if not same_file(ns.plugin_path, a.plugin):
            print("plugin_path does not match the loaded file", flush=True)
            return 1
        try:
            qtgmc_blank(core).get_frame(0)
            if not a.expect_gpu:
                print("QTGMC unexpectedly succeeded without a GPU", flush=True)
                return 1
        except vs.Error as e:
            print(f"QTGMC error: {e}", flush=True)
            if a.expect_gpu or NO_GPU not in str(e):
                return 1
    print("CHILD-LOAD-OK", flush=True)
    return 0


def child_lifecycle(a: argparse.Namespace) -> int:
    done = 0
    for i in range(20):
        with fresh_core() as core:
            load_plugin(core, a.plugin)
            if a.expect_gpu:
                kw = {"WeightsPath": a.weights} if a.weights else {}
                f = qtgmc_blank(core, Preset="Fast", **kw).get_frame(i % 8)
                del f
            done += 1
    print(f"CHILD-LIFECYCLE-OK {done}/20", flush=True)
    return 0   # the interesting part is what happens after this: core/module teardown at exit


# ----------------------------------------------------------------------------
def main() -> int:
    for stream in (sys.stdout, sys.stderr):   # non-ASCII paths on a cp1252 CI console
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")
    exe = ".exe" if IS_WINDOWS else ""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin", required=True, help="qtgmc_hip.dll / libqtgmc_hip.so")
    ap.add_argument("--cli", required=True, help=f"qtgmc-hip{exe}")
    ap.add_argument("--weights", default=None, help="nnedi3_weights.bin (enables the existing-WeightsPath check)")
    ap.add_argument("--vspipe", default=shutil.which("vspipe") or f"vspipe{exe}")
    ap.add_argument("--expect-gpu", action="store_true",
                    help="a GPU is present: QTGMC / --benchmark must succeed instead of failing cleanly")
    ap.add_argument("--mode", choices=("no-gpu", "gpu-present"), default=None,
                    help="alias: gpu-present == --expect-gpu")
    ap.add_argument("--child", choices=("load", "lifecycle"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.mode is not None:
        a.expect_gpu = a.mode == "gpu-present"
    a.plugin = os.path.abspath(a.plugin)
    a.cli = os.path.abspath(a.cli)
    a.weights = os.path.abspath(a.weights) if a.weights else None

    if a.child == "load":
        return child_load(a)
    if a.child == "lifecycle":
        return child_lifecycle(a)

    print(f"=== qtgmc_hip CI smoke ({'GPU present' if a.expect_gpu else 'no GPU expected'}) ===\n"
          f"    plugin {a.plugin}\n    CLI    {a.cli}\n    vspipe {a.vspipe}\n"
          f"    VapourSynth {vs.__version__}, Python {sys.version.split()[0]}, {sys.platform}", flush=True)
    for p in [a.plugin, a.cli] + ([a.weights] if a.weights else []):
        if not os.path.isfile(p):
            print(f"[FAIL] missing {p}", flush=True)
            return 2
    tmp = tempfile.mkdtemp(prefix="qtgmc_ci_smoke.")
    try:
        loaded = check1_registration(a)
        steps = [lambda: check2_no_gpu_error(a), lambda: check3_utf8_weights(a, tmp)] if loaded else []
        steps += [lambda: check8_autotune(a, tmp)] if loaded else []
        steps += [lambda: check4_non_ascii_plugin_dir(a, tmp), lambda: check5_lifecycle(a),
                  lambda: check6_vspipe(a, tmp), lambda: check7_cli(a, tmp)]
        for step in steps:
            try:
                step()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                check(False, "check crashed", f"{type(e).__name__}: {short(e, 400)}")
    finally:
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    total = RESULTS["pass"] + RESULTS["fail"]
    print(f"\n=== {RESULTS['pass']}/{total} smoke checks passed"
          + (f", {RESULTS['skip']} skipped" if RESULTS["skip"] else "") + " ===", flush=True)
    if FAILED:
        print("FAILED:\n  " + "\n  ".join(FAILED), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
