#!/usr/bin/env python3
"""Auto-Tune validation: detection and selection gates on material with a known answer.

  python3 tests/autotune/validate_autotune.py [--cli build/qtgmc-hip] [--plugin build/libqtgmc_hip.so]
                                              [--testvid ../testvid] [--only SUITE,...] [--jobs N] [--report out.json]

Suites (corpus.py builds the clips; every clip is analysed through the CLI, --auto-dry-run --auto-json):
  interlaced  every title as TFF and BFF, with correct, missing and inverted flags
  content     progressive / PsF, phase-shifted progressive, 3:2 telecine, hybrid, held animation cels, static
  codec       the same after interlaced and progressive MPEG-2 and H.264 encoding (needs ffmpeg)
  noise       sigma_V on white, tape-like, 2D grain, MPEG-2, chroma noise and frozen skip blocks
  edge        black intro, very short clips, periodic motion, per-frame Y4M parameters, tiny frames
  local       real files next to the repository, skipped when absent
  trials      Stage 2 on the held-out titles only: every candidate is rendered in full and compared with the true
              pictures, and so is the one the trial runs picked; with over-sharpened, plain bob and
              copied-line adversaries in the race (needs a GPU)
  fallback    trial runs that cannot take place: no GPU, a GPU that fails (also before a live --auto encode), short or
              still clips, locked options; what the report says about noise; other sample formats
  latency     wall-clock time of --auto-dry-run at 1920x1080 and 720x576 per budget, on an otherwise idle machine
  replay      "-i -": zero-drop replay into the encode, md5 against a direct run (needs a GPU)
  vs          CLI and core.qtgmc_hip.AutoTune agree; QTGMC(clip, **AutoTune(clip)) runs (needs VapourSynth)

Gates (exit code 1 if any fails):
  G1 no wrong field order at high confidence                        G5 sigma_V within its tolerance per noise type
  G2 fewer than 1 % false progressive / telecine alarms             G6 replay delivers identical output
  G3 progressive, phase-shifted and telecined clips stop (code 3)   G7 CLI and VapourSynth agree
  G4 the right order is found with high confidence                  G8 edge cases end cleanly
  G9 held-out selection: mean regret <= 0.4 dB, P95 <= 1.0 dB, more than 0.2 dB worse than the anchor in <= 3 %
  G10 no adversary that is worse than the anchor is ever selected
  G11 every fallback ends on the stage 1 settings. With --auto-grain denoise or keep these include EZDenoise or
      EZKeepGrain by rule; the anchor of the trial runs, C0, never does: there noise options have to win a trial
  G12 repeated runs give the same report                            G13 --auto-budget balanced within --latency-limit

The suites interlaced, content, codec, noise and edge test the source analysis alone and run without a GPU.
Everything about trials that was tuned (candidate strengths, veto limits) was tuned on titles of the split "train".
--calibrate prints the bias of the noise statistics that kBiasV2 / kBiasS2 / kBiasT compensate.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import corpus as C  # noqa: E402

UTF8 = {"encoding": "utf-8", "errors": "replace"}
FFMPEG = shutil.which("ffmpeg")
STOP = {"progressive", "phase-shifted", "telecine-3:2"}


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
@dataclass
class Result:
    suite: str
    name: str
    content: str               # what the clip really is
    order: str | None          # its real field order; None = has none, or it cannot be told
    rc: int
    report: dict
    expect: dict = field(default_factory=dict)
    hard: bool = False         # corpus.Title.hard / .busy
    busy: bool = False

    @property
    def got(self) -> str:
        return self.report["content"]["type"]

    @property
    def order_wrong_high(self) -> bool:
        o = self.report["field_order"]
        return self.order is not None and o["confidence"] == "high" and o["order"] != self.order


RESULTS: list[Result] = []
CHECKS: list[tuple[str, bool, str]] = []     # gate, passed, detail


def check(gate: str, ok: bool, label: str, detail: str = "") -> bool:
    CHECKS.append((gate, bool(ok), label))
    if not ok or detail:
        print(f"[{'PASS' if ok else 'FAIL'}] {gate} {label}" + (f" :: {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(label: str, why: str) -> None:
    print(f"[SKIP] {label} :: {why}", flush=True)


# ----------------------------------------------------------------------------
# Running the analysis
# ----------------------------------------------------------------------------
NO_GPU = dict(os.environ, HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")


def has_gpu(cli: str) -> bool:
    return subprocess.run([cli, "--benchmark", "--bench-frames", "2", "--bench-size", "160x96"],
                          capture_output=True).returncode == 0


def comparable(report: dict) -> dict:
    """A report without its wall-clock times"""
    return {k: v for k, v in report.items() if k != "timing"}


def analyse(cli: str, src: str, *args: str, stdin=None, env=None, gpu: bool = False) -> tuple[int, dict, str]:
    """(exit code, JSON report or {}, stderr) of --auto-dry-run --auto-json -; trial runs only with gpu=True"""
    if env is None and not gpu:
        env = NO_GPU
    r = subprocess.run([cli, "-i", src, "--auto-dry-run", "--auto-json", "-", *args], stdin=stdin,
                       capture_output=True, timeout=300, env=env)
    err = r.stderr.decode("utf-8", "replace")
    try:
        return r.returncode, json.loads(r.stdout.decode("utf-8")), err
    except ValueError:
        return r.returncode, {}, err


class Bench:
    def __init__(self, a: argparse.Namespace, work: str) -> None:
        self.cli, self.plugin, self.work, self.a = a.cli, a.plugin, work, a
        self.titles, self.missing = C.titles(a.testvid if os.path.isdir(a.testvid) else None)

    def path(self, name: str) -> str:
        return os.path.join(self.work, name.replace("/", "_").replace(" ", "_").replace(":", "_"))

    def run(self, suite: str, name: str, frames, tag: str, content: str, order: str | None,
            codec: list[str] | None = None, ext: str = "mkv", keep: bool = False, args: tuple = (), **expect) -> Result:
        p = self.path(f"{suite}_{name}_{os.getpid()}.y4m")
        C.write_y4m(p, frames, tag)
        if codec is not None:
            q = p[:-3] + ext
            C.encode(p, q, *codec)
            os.unlink(p)
            p = q
        rc, rep, err = analyse(self.cli, p, *args)
        if not keep:
            os.unlink(p)
        if not rep:
            raise RuntimeError(f"{suite}/{name}: rc={rc}, no report: {err[-500:]}")
        return Result(suite, name, content, order, rc, rep, expect)


# ----------------------------------------------------------------------------
# Suites. Each per-title function runs in a worker process and returns Results.
# ----------------------------------------------------------------------------
PICTURES = 264      # 132 interlaced frames: long enough for the 8-window sampling plan
RENDERED = PICTURES + 60    # telecine and shifted clips use more pictures per frame
MPEG2_I = ["-c:v", "mpeg2video", "-flags", "+ildct+ilme", "-g", "12", "-bf", "2"]
X264_I = ["-c:v", "libx264", "-preset", "veryfast", "-x264-params"]


def suite_interlaced(b: Bench, t: C.Title, p: list) -> list[Result]:
    p = p[:PICTURES]
    out = []
    for tff in (True, False):
        frames, order = C.interlace(p, tff), "TFF" if tff else "BFF"
        right, wrong = ("t", "b") if tff else ("b", "t")
        for label, tag in (("flag ok", right), ("no flag", "?"), ("inverted flag", wrong), ("flag prog", "p")):
            out.append(b.run("interlaced", f"{t.name} {order} {label}", frames, tag, "interlaced", order))
        noisy = C.add_noise(frames, 4.0, "white", 2.0)
        out.append(b.run("interlaced", f"{t.name} {order} noise 4 inverted", noisy, wrong, "interlaced", order))
    return out


def suite_content(b: Bench, t: C.Title, p: list) -> list[Result]:
    clips = [("progressive", C.progressive(p)[:132], "progressive", None),
             ("shifted bottom late", C.shifted(p, True)[:132], "phase-shifted", None),
             ("shifted top late", C.shifted(p, False)[:132], "phase-shifted", None),
             ("telecine TFF", C.telecine(p, True)[:132], "telecine-3:2", "TFF"),
             ("telecine BFF phase 1", C.telecine(p, False, 1)[:132], "telecine-3:2", "BFF"),
             ("hybrid TFF", C.hybrid(p, True)[:160], "hybrid", "TFF")]
    out = []
    for name, frames, content, order in clips:
        out.append(b.run("content", f"{t.name} {name}", frames, "t", content, order))
        if content in STOP:
            out.append(b.run("content", f"{t.name} {name} noise 3", C.add_noise(frames, 3.0), "t", content, order))
    return out


def suite_codec(b: Bench, t: C.Title, p: list) -> list[Result]:
    out = []
    for tff in (True, False):
        o, n = ("t", "TFF") if tff else ("b", "BFF")
        f = C.add_noise(C.interlace(p, tff)[:132], 1.5)
        for q in ("4", "14"):
            out.append(b.run("codec", f"{t.name} {n} mpeg2 q{q}", f, o, "interlaced", n,
                             ["-vf", f"setfield={'tff' if tff else 'bff'}", *MPEG2_I, "-qscale:v", q], "mpg"))
        for crf in ("20", "32"):
            out.append(b.run("codec", f"{t.name} {n} x264 crf{crf}", f, o, "interlaced", n,
                             ["-vf", f"setfield={'tff' if tff else 'bff'}", *X264_I,
                              f"{'tff' if tff else 'bff'}=1", "-crf", crf]))
    tc = C.add_noise(C.telecine(p, True)[:132], 1.5)
    pr = C.add_noise(C.progressive(p)[:132], 1.5)
    out.append(b.run("codec", f"{t.name} telecine mpeg2 q6", tc, "t", "telecine-3:2", "TFF",
                     ["-vf", "setfield=tff", *MPEG2_I, "-qscale:v", "6"], "mpg"))
    out.append(b.run("codec", f"{t.name} telecine x264 crf26", tc, "t", "telecine-3:2", "TFF",
                     ["-vf", "setfield=tff", *X264_I, "tff=1", "-crf", "26"]))
    out.append(b.run("codec", f"{t.name} PsF x264 crf26", pr, "t", "progressive", None,
                     ["-vf", "setfield=tff", *X264_I, "tff=1", "-crf", "26"]))
    return out


NOISE_CASES = [  # label, kind, sigma, chroma sigma, relative and absolute tolerance on sigma_V
    ("clean", "white", 0.0, 0.0, 0.0, 0.6),
    ("white 2", "white", 2.0, 0.0, 0.15, 0.3), ("white 4", "white", 4.0, 0.0, 0.15, 0.3),
    ("white 7", "white", 7.0, 0.0, 0.15, 0.3),
    ("tape 3", "hcorr", 3.0, 0.0, 0.20, 0.3), ("tape 6", "hcorr", 6.0, 0.0, 0.20, 0.3),
    ("grain 3", "grain", 3.0, 0.0, 0.25, 0.3), ("grain 5", "grain", 5.0, 0.0, 0.25, 0.3),
    ("chroma 4", "white", 2.0, 4.0, 0.15, 0.3)]


def suite_noise(b: Bench, t: C.Title, p: list) -> list[Result]:
    frames = C.interlace(p[:120], True)
    out = []
    for label, kind, sy, sc, rel, tol in NOISE_CASES:
        f = C.add_noise(frames, sy, kind, sc) if sy else frames
        out.append(b.run("noise", f"{t.name} {label}", f, "t", "interlaced", "TFF", kind=label, sigma=sy,
                         sigma_c=sc, rel=rel, tol=tol))
    if FFMPEG:
        out.append(b.run("noise", f"{t.name} mpeg2 5", C.add_noise(frames, 5.0), "t", "interlaced", "TFF",
                         ["-vf", "setfield=tff", *MPEG2_I, "-qscale:v", "3"], "mpg", kind="mpeg2 5", sigma=5.0,
                         sigma_c=0.0, rel=0.30, tol=0.3))
    for still in (0.3, 0.9):
        out.append(b.run("noise", f"{t.name} skip {still}", C.add_skip_blocks(frames, 4.0, still), "t",
                         "interlaced", "TFF", kind=f"skip blocks {still:.0%}", sigma=4.0, sigma_c=0.0, rel=0.25, tol=0.3))
    return out


def calibrate(b: Bench) -> int:
    """Pure noise on a flat picture: the ratios are 1 when kBiasV2 / kBiasS2 / kBiasT are right."""
    flat = [C.with_chroma(np.full((C.H, C.W), 120.0, np.float32)) for _ in range(60)]
    print("noise        sigma  sigma_V/true  sigma_S/true  sigma_T/true  spread")
    for kind in ("white", "hcorr", "grain"):
        for sigma in (2.0, 4.0, 8.0):
            n = b.run("calibrate", f"{kind} {sigma}", C.add_noise(flat, sigma, kind), "t", "static", None).report["noise"]
            print(f"{kind:12s} {sigma:4.1f}  " + "".join(f"{n[k] / sigma:12.3f}  " for k in ("sigma_v", "sigma_s", "sigma_t"))
                  + f"{n['spread']:6.2f}")
    return 0


PER_TITLE = {"interlaced": suite_interlaced, "content": suite_content, "codec": suite_codec, "noise": suite_noise}
_BENCH: Bench | None = None


def _init_worker(a: argparse.Namespace, work: str) -> None:
    global _BENCH
    _BENCH = Bench(a, work)


def _run_title(suites: list[str], index: int) -> list[Result]:
    t = _BENCH.titles[index]
    p = t.pictures(RENDERED)      # rendered once for all suites
    out = []
    for s in suites:
        for r in PER_TITLE[s](_BENCH, t, p):
            r.hard, r.busy = t.hard, t.busy
            out.append(r)
    return out


def run_suites(b: Bench, only: list[str]) -> None:
    """The per-title suites run in worker processes, the others meanwhile in this one."""
    per_title = [s for s in PER_TITLE if s in only]
    if "codec" in per_title and not FFMPEG:
        per_title.remove("codec")
        skip("codec suite", "ffmpeg not found")
    t0 = time.time()
    with cf.ProcessPoolExecutor(b.a.jobs, initializer=_init_worker, initargs=(b.a, b.work)) as ex:
        futures = [ex.submit(_run_title, per_title, i) for i, t in enumerate(b.titles) if not t.short] if per_title else []
        for name, fn in SINGLE.items():
            if name in only:
                t1 = time.time()
                fn(b)
                print(f"=== {name}: {time.time() - t1:.0f} s", flush=True)
        clips = [r for f in futures for r in f.result()]
    RESULTS.extend(clips)
    if clips:
        print(f"=== {', '.join(per_title)}: {len(clips)} clips from {len({r.name.split()[0] for r in clips})} titles in {time.time() - t0:.0f} s",
              flush=True)
    for name, fn in ALONE.items():
        if name in only:
            t1 = time.time()
            fn(b)
            print(f"=== {name}: {time.time() - t1:.0f} s", flush=True)


def title(b: Bench, name: str) -> C.Title:
    return next(t for t in b.titles if t.name == name)


def extra(kind: str) -> list:
    """Pictures of a kind that is no regular title."""
    return C.procedural(kind, 0)(PICTURES)


def suite_edge(b: Bench) -> None:
    obj = title(b, "object1").pictures(PICTURES)
    pan = title(b, "pan3").pictures(PICTURES)
    black = [np.full_like(pl, 16.0 if i == 0 else 128.0) for i, pl in enumerate(obj[0])]

    def one(name, frames, tag, ok, content="interlaced", order=None, **kw) -> Result:
        r = b.run("edge", name, frames, tag, content, order, **kw)
        c, o, rec = r.report["content"], r.report["field_order"], r.report["recommendation"]
        check("G8", ok(r), name, f"content {c['type']}/{c['confidence']}, order {o['order']}/{o['confidence']}, "
                                 f"rc {r.rc}, {rec['cli']}")
        RESULTS.append(r)
        return r

    def right(o):
        return lambda r: (r.report["field_order"]["order"] == o and r.report["field_order"]["confidence"] == "high"
                          and r.got == "interlaced" and r.rc == 0)

    for tff in (True, False):
        o = "TFF" if tff else "BFF"
        f = C.interlace(obj, tff)
        one(f"black intro, 45 % of the clip {o}", [black] * 100 + f, "?", right(o), order=o)
    one("black clip", [black] * 60, "t", lambda r: r.rc == 2 and r.got == "unknown", "unknown")
    one("still picture", C.interlace(extra("static"), True), "t", lambda r: r.rc == 2 and r.got == "unknown", "unknown")

    for n in (1, 2, 3, 5, 11):
        one(f"{n} interlaced frames", C.interlace(pan, False)[:n], "b", lambda r: r.rc in (0, 2) and
            r.report["content"]["confidence"] != "high" and r.report["field_order"]["order"] == "BFF", order="BFF")
    one("11 progressive frames", C.progressive(pan)[:11], "t",
        lambda r: r.rc == 2 and r.report["content"]["confidence"] != "high", "progressive")

    # Motion that reads backwards or lands on the same line structure must not give a confident wrong answer
    for kind in ("fence", "hardscroll"):
        for tff in (True, False):
            o = "TFF" if tff else "BFF"
            one(f"{kind} {o}", C.interlace(extra(kind), tff), "t" if tff else "b",
                lambda r: r.rc != 3 and not r.order_wrong_high, order=o)
    # Held cels repeat whole frames: that is not 3:2 pulldown
    cel = extra("cel")
    one("animation, progressive", C.progressive(cel), "t", lambda r: r.got in ("progressive", "unknown"), "progressive")
    one("animation, interlaced TFF", C.interlace(cel, True), "t", lambda r: r.got != "telecine-3:2", "progressive")

    # Nothing to measure the noise on: a reading of 0 must not pass for a clean source
    def unmeasured(r):
        n = r.report["noise"]
        return n["confidence"] == "low" and n["sigma"] == 0 and not any("is clean" in x for x in r.report["rationale"])
    white = [np.full_like(pl, 235.0 if i == 0 else 128.0) for i, pl in enumerate(obj[0])]
    grain = ("--auto-grain", "denoise")
    one("noise of a single frame", C.interlace(pan, True)[:1], "t", unmeasured, "unknown", args=grain)
    one("noise of a clipped white clip", [white] * 60, "t", unmeasured, "unknown", args=grain)
    one("noise of 16x14 frames", [[pl[:14 >> (i > 0), :16 >> (i > 0)] for i, pl in enumerate(fr)]
                                  for fr in C.interlace(pan, True)[:40]], "t", unmeasured, "unknown", args=grain)

    for w, h in ((16, 16), (32, 4), (2, 2), (720, 2), (18, 480)):
        f = [[pl[:h >> (i > 0), :w >> (i > 0)] if h <= C.H and w <= C.W else
              np.resize(pl, (h >> (i > 0), w >> (i > 0))) for i, pl in enumerate(fr)] for fr in C.interlace(pan, True)[:40]]
        one(f"tiny frames {w}x{h}", f, "t", lambda r: r.rc in (0, 2), "unknown")

    f = C.interlace(pan, True)
    base = b.path("edge_base.y4m")
    C.write_y4m(base, f, "t")
    rc0, rep0, _ = analyse(b.cli, base)
    p = b.path("edge_params.y4m")
    C.write_y4m(p, f, "t", frame_params=" XTAG=1")
    rc, rep, err = analyse(b.cli, p)
    check("G8", rc == rc0 == 0 and rep["source"]["prefix_only"] and not rep0["source"]["prefix_only"] and
          rep["field_order"]["order"] == "TFF", "Y4M frames with parameters: read from the start instead of seeking",
          f"rc {rc}, {rep['source']['frames_read']} frames read")
    with open(base, "rb") as fp:
        rc, rep, err = analyse(b.cli, "-", stdin=fp)
    c = rep["content"]
    check("G8", rc == 0 and rep["source"]["prefix_only"] and c["type"] == "interlaced" and c["confidence"] == "medium"
          and rep["field_order"]["confidence"] == "medium" and "prefix only" in err, "stdin: prefix only, medium at most",
          f"rc {rc}, {rep['source']['frames_read']} frames read")
    C.write_y4m(p, C.progressive(pan), "t")
    with open(p, "rb") as fp:
        rc, rep, err = analyse(b.cli, "-", stdin=fp)
    check("G8", rc == 2 and rep["content"]["type"] == "progressive", "stdin, progressive: warns, does not stop", f"rc {rc}")
    with open(base, "rb") as src, open(p, "wb") as dst:       # last frame cut in the middle
        dst.write(src.read()[:-1000])
    rc, rep, err = analyse(b.cli, p)
    check("G8", rc == 0 and rep["field_order"]["order"] == "TFF", "truncated Y4M", f"rc {rc}")
    os.unlink(p)
    if FFMPEG:
        damaged_files(b, f)
        for pix in ("yuv420p10le", "yuv422p", "yuv444p12le"):
            q = b.path(f"edge_{pix}.y4m")
            C.encode(base, q, "-pix_fmt", pix, "-strict", "-1")
            rc, rep, err = analyse(b.cli, q)
            check("G8", rc == rc0 and abs(rep["field_order"]["e"] - rep0["field_order"]["e"]) < 0.01 and
                  abs(rep["noise"]["sigma"] - rep0["noise"]["sigma"]) < 0.15, f"{pix} agrees with yuv420p",
                  f"e {rep['field_order']['e']} / {rep0['field_order']['e']}, sigma {rep['noise']['sigma']} / "
                  f"{rep0['noise']['sigma']}")
            os.unlink(q)

    def fails(label, args, needle, src=base):
        rc, rep, err = analyse(b.cli, src, *args)
        check("G8", rc == 1 and not rep and needle in err, label, err.strip().splitlines()[-1][:150] if err else "")
    fails("missing input", [], "[Error]", src=b.path("missing.y4m"))
    fails("--preset auto", ["--preset", "auto"], "--auto")
    fails("unknown --auto-grain", ["--auto-grain", "foo"], "foo")
    fails("report over the input", ["--auto-json", base], "input or output")
    fails("contradicting options", ["--sharpness", "-2"], "harpness")
    before = open(base, "rb").read(64)
    check("G8", before.startswith(b"YUV4MPEG2"), "input still intact")
    # Pinned settings and grain policies
    rc, rep, _ = analyse(b.cli, base, "--order", "bff", "--preset", "Fast", "--tr2", "1")
    par = rep["recommendation"]["params"]
    check("G8", par.get("TFF") is False and par["Preset"] == "Fast" and par["TR2"] == 1 and
          any("set to BFF" in w for w in rep["warnings"]), "explicit options win, with a warning", str(par))
    C.write_y4m(base, C.add_noise(C.interlace(obj, True), 4.0, "white", 3.0), "t")
    want = {"auto": set(), "denoise": {"EZDenoise", "ChromaNoise"}, "keep": {"EZKeepGrain", "ChromaNoise"}}
    for g, keys in want.items():
        rc, rep, _ = analyse(b.cli, base, "--auto-grain", g)
        par = set(rep["recommendation"]["params"]) - {"Preset", "TFF"}
        check("G8", rc == 0 and par == keys and (rep["denoise_suggestion"] is not None) == (g == "auto"),
              f"--auto-grain {g}", f"{rep['recommendation']['cli']} | suggestion {rep['denoise_suggestion']}")
    rc, rep, _ = analyse(b.cli, base, "--ez-denoise", "0", "--auto-grain", "denoise")
    check("G8", "EZDenoise" not in rep["recommendation"]["params"], "an explicit --ez-denoise 0 is kept")
    os.unlink(base)


# read() of the file of EIO_SIZE bytes fails from EIO_AT on for 64 KB, like a bad sector
EIO_SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
ssize_t read(int fd, void* p, size_t n) {
    static ssize_t (*real)(int, void*, size_t);
    if (!real) real = (ssize_t (*)(int, void*, size_t))dlsym(RTLD_NEXT, "read");
    struct stat st;
    if (getenv("EIO_AT") && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == atoll(getenv("EIO_SIZE"))) {
        const off_t at = lseek(fd, 0, SEEK_CUR), lo = atoll(getenv("EIO_AT"));
        if (at < lo + 65536 && at + (off_t)n > lo) { errno = EIO; return -1; }
    }
    return real(fd, p, n);
}
"""


def damaged_files(b: Bench, frames: list) -> None:
    """frames: 132 interlaced ones with clear motion"""
    y4m, mov, cut = b.path("edge_full.y4m"), b.path("edge_full.mov"), b.path("edge_cut.mov")

    def encode(n: int) -> None:
        C.write_y4m(y4m, frames[:n], "t")
        C.encode(y4m, mov, "-vf", "setfield=tff", "-c:v", "ffv1", "-g", "1", "-movflags", "+faststart")
        os.unlink(y4m)
    # The container promises 100 frames, but the file ends after a few: a short clip whatever its header says
    encode(100)
    data = open(mov, "rb").read()
    start = data.index(b"mdat") + 4
    with open(cut, "wb") as fp:
        fp.write(data[:start + (len(data) - start) * 21 // 200])     # 10.5 frames
    rc, rep, err = analyse(b.cli, cut)
    src = rep["source"]
    check("G8", src["frames"] == 100 and 9 <= src["frames_read"] < 12 and rep["content"]["confidence"] != "high" and
          rep["field_order"]["order"] == "TFF" and rep["field_order"]["confidence"] == "medium",
          "header promises 100 frames, few are there: medium confidence at most",
          f"{src['frames_read']} frames read, order {rep['field_order']['confidence']}")
    os.unlink(cut)
    # A bad sector must cost the window it lies in, not the healthy ones after it
    cc = shutil.which("cc") if sys.platform.startswith("linux") else None
    if cc is None:
        skip("G8 bad sector", "needs Linux and a C compiler")
    else:
        encode(132)
        lib = b.path("eio.so")
        subprocess.run([cc, "-shared", "-fPIC", "-x", "c", "-", "-o", lib, "-ldl"], input=EIO_SHIM.encode(), check=True)
        rc, rep, err = analyse(b.cli, mov)
        want = [w["start"] for w in rep["windows"]]
        size = os.path.getsize(mov)
        env = dict(NO_GPU, LD_PRELOAD=lib, EIO_SIZE=str(size), EIO_AT=str(size * (want[2] + 4) // 132))
        rc, rep, err = analyse(b.cli, mov, env=env)
        got = [w["start"] for w in rep["windows"]]
        check("G8", rc == 0 and len(want) == 8 and set(want) - set(got) <= {want[2]} and
              rep["source"]["frames_read"] < 96, "bad sector: only the window it lies in is lost",
              f"windows {got} of {want}, {rep['source']['frames_read']} frames read")
        os.unlink(lib)
    os.unlink(mov)


LOCAL = [  # relative to the directory above the repository; what the file is, field order, exit code
    ("testvid/Jellyfish_1080_10s_30MB.mp4", "progressive", None, 3),
    ("testvid/DSC_1806.MOV", "progressive", None, 3),
    ("testvid_outputs/interlaced_inputs/360p_Jellyfish_interlaced_tff.mkv", "interlaced", "TFF", 0),
    ("testvid_outputs/interlaced_inputs/720p_Jellyfish_interlaced_tff.mkv", "interlaced", "TFF", 0),
    ("testvid_outputs/interlaced_inputs/1080p_Jellyfish_interlaced_tff.mkv", "interlaced", "TFF", 0),
    ("testvid_outputs/interlaced_inputs/2160p_DSC_1806_interlaced_tff.mkv", "interlaced", "TFF", 0),
    # Edited broadcast material: true 50i shots next to 25p ones, some with the fields one apart
    ("00005.MTS", "hybrid", "TFF", 2)]


def suite_local(b: Bench) -> None:
    def one(item):
        rel, content, order, rc_want = item
        p = os.path.join(REPO, "..", rel)
        if not os.path.isfile(p):
            return rel, None, 0.0
        t0 = time.time()
        rc, rep, err = analyse(b.cli, p)
        return rel, Result("local", os.path.basename(rel), content, order, rc, rep, {"rc": rc_want}), time.time() - t0
    with cf.ThreadPoolExecutor(3) as ex:
        for rel, r, dt in ex.map(one, LOCAL):
            if r is None:
                skip(f"local {rel}", "file not present")
                continue
            o = r.report["field_order"]
            ok = r.rc == r.expect["rc"] and r.got == r.content and (r.order is None or
                                                                     (o["order"], o["confidence"]) == (r.order, "high"))
            check("G4" if r.content == "interlaced" else "G3", ok, f"local {r.name}",
                  f"{r.got}, order {o['order']}/{o['confidence']} e {o['e']}, sigma {r.report['noise']['sigma']}, "
                  f"rc {r.rc}, {dt:.1f} s")
            RESULTS.append(r)


def md5_frames(path: str) -> tuple[str, int]:
    """md5 of a Y4M file and its number of frames"""
    data = open(path, "rb").read()
    head = data[:data.index(b"\n")].decode()
    w, h = (int(next(x[1:] for x in head.split() if x[0] == k)) for k in "WH")
    c = next((x[1:] for x in head.split() if x[0] == "C"), "420")
    samples = w * h * (3 if "444" in c else 2 if "422" in c else 1.5)
    frame = int(samples) * (2 if "p1" in c else 1) + 6
    n, rest = divmod(len(data) - len(head) - 1, frame)
    return hashlib.md5(data).hexdigest(), n if rest == 0 else -1


def encode_args(stderr: str) -> list[str]:
    """The settings of the printed "CLI: qtgmc-hip -i IN -o OUT ..." line; the quoted paths may contain spaces"""
    line = next((ln for ln in stderr.splitlines() if ln.startswith("CLI: ")), "")
    words = shlex.split(line)
    return words[words.index("-o") + 2:] if line else []


def suite_replay(b: Bench) -> None:
    if not has_gpu(b.cli):
        skip("replay suite", "no usable GPU")
        return
    f = C.add_noise(C.interlace(title(b, "object1").pictures(PICTURES), False), 2.0)
    src, direct, auto = b.path("r.y4m"), b.path("direct.y4m"), b.path("auto.y4m")
    # Shorter than, equal to and longer than the buffered prefix
    for n, flags in ((3, []), (12, []), (71, []), (72, []), (73, ["--fps-divisor", "2"]), (132, ["--auto-grain", "denoise"])):
        C.write_y4m(src, f[:n], "t")
        with open(src, "rb") as fp:
            cat = subprocess.Popen(["cat", src], stdout=subprocess.PIPE) if shutil.which("cat") else None
            r = subprocess.run([b.cli, "--auto", "-i", "-", "-o", auto, "--preset", "Fast", *flags],
                               stdin=cat.stdout if cat else fp, capture_output=True, **UTF8)
            if cat:
                cat.stdout.close()
                cat.wait()
        args = encode_args(r.stderr)
        d = subprocess.run([b.cli, "-i", src, "-o", direct, *args], capture_output=True, **UTF8)
        if r.returncode or d.returncode:
            check("G6", False, f"pipe, {n} frames", (r.stderr + d.stderr)[-300:])
            continue
        (m1, n1), (m2, n2) = md5_frames(auto), md5_frames(direct)
        want = n if "--fps-divisor" in flags else 2 * n
        check("G6", m1 == m2 and n1 == n2 == want, f"pipe, {n} frames in: md5 and count equal to a direct run",
              f"{n1} frames out, md5 {m1[:12]} / {m2[:12]}, {' '.join(args)}")
    # The same with a file, and the guarantee that a stop leaves an existing output alone
    r = subprocess.run([b.cli, "--auto", "-i", src, "-o", auto, "--preset", "Fast"], capture_output=True, **UTF8)
    args = encode_args(r.stderr)
    d = subprocess.run([b.cli, "-i", src, "-o", direct, *args], capture_output=True)
    check("G6", r.returncode == 0 == d.returncode and md5_frames(auto) == md5_frames(direct),
          "file: --auto equals a direct run", " ".join(args))
    spaced = os.path.join(b.work, "a -o b")     # what encode_args() has to cope with, also where TMPDIR has no spaces
    os.makedirs(spaced, exist_ok=True)
    r = subprocess.run([b.cli, "--auto-dry-run", "-i", src, "-o", os.path.join(spaced, "x y.y4m"), "--preset", "Fast"],
                       capture_output=True, **UTF8)
    check("G6", args[:2] == ["--preset", "Fast"] and encode_args(r.stderr) == args,
          "the CLI line survives paths with spaces")
    C.write_y4m(src, C.progressive(title(b, "object1").pictures(PICTURES)), "t")
    before = md5_frames(auto)
    r = subprocess.run([b.cli, "--auto", "-i", src, "-o", auto], capture_output=True, **UTF8)
    check("G6", r.returncode == 3 and md5_frames(auto) == before, "stop (code 3) leaves an existing output untouched")
    r = subprocess.run([b.cli, "--auto", "-i", src, "-o", src], capture_output=True, **UTF8)
    check("G6", r.returncode == 1 and os.path.getsize(src) > 1000, "--auto refuses to write over its input")
    r = subprocess.run([b.cli, "--auto", "--auto-force", "-i", src, "-o", auto, "--preset", "Draft"], capture_output=True)
    check("G6", r.returncode == 0 and md5_frames(auto)[1] == PICTURES, "--auto-force encodes progressive input")
    for p in (src, direct, auto):
        if os.path.exists(p):
            os.unlink(p)


def suite_vs(b: Bench) -> None:
    try:
        import vapoursynth as vs
    except ImportError:
        skip("vs suite", "the vapoursynth Python module is not installed")
        return
    if not os.path.isfile(b.plugin):
        skip("vs suite", f"no plugin at {b.plugin}")
        return
    core = vs.core
    try:
        core.std.LoadPlugin(b.plugin)
    except vs.Error:
        if not hasattr(core, "qtgmc_hip") or not os.path.samefile(core.qtgmc_hip.plugin_path, b.plugin):
            raise
    gpu = has_gpu(b.cli)

    def node(frames, tag):
        blank = core.std.BlankClip(format=vs.YUV420P8, width=frames[0][0].shape[1], height=frames[0][0].shape[0],
                                   length=len(frames), fpsnum=30000, fpsden=1001)

        def fill(n, f):
            out = f.copy()
            for i in range(3):
                np.copyto(np.asarray(out[i]), C.to_u8(frames[n][i]))
            out.props["_FieldBased"] = tag
            return out
        return core.std.ModifyFrame(blank, blank, fill)

    src, js, out = b.path("v.y4m"), b.path("v Ünï Ω.json"), b.path("v_out.y4m")
    p = title(b, "object1").pictures(PICTURES)
    z = title(b, "zoom1").pictures(PICTURES)
    cases = [("TFF", C.interlace(p, True), 2, "t", {}, []),
             ("BFF flagged TFF, noisy, Grain=denoise", C.add_noise(C.interlace(p, False), 4.0, "white", 3.0), 2, "t",
              {"Grain": "denoise", "Preset": "Fast"}, ["--auto-grain", "denoise", "--preset", "Fast"]),
             ("whole-frame motion, Budget=thorough", C.interlace(z, True), 2, "t",
              {"Budget": "thorough", "Preset": "Draft"}, ["--auto-budget", "thorough", "--preset", "Draft"]),
             ("progressive", C.progressive(z), 0, "p", {}, []),
             ("telecine", C.telecine(z, True), 2, "t", {}, [])]
    scored = {cases[0][0], cases[1][0]}
    for name, frames, fb, tag, kw, flags in cases:
        C.write_y4m(src, frames, tag)
        rc, rep, _ = analyse(b.cli, src, *flags, gpu=True)
        clip = node(frames, fb)
        args, error = None, ""
        try:
            args = core.qtgmc_hip.AutoTune(clip, ReportPath=js, **kw)
        except vs.Error as e:
            error = str(e)
        with open(js, encoding="utf-8") as fp:
            rep_vs = json.load(fp)
        diff = [k for k in rep if k not in ("source", "timing") and rep[k] != rep_vs.get(k)]
        check("G7", not diff and (args is None) == (rc == 3), f"CLI and AutoTune agree: {name}",
              error[:90] if error else str(args) + (f" differs in {diff}" if diff else ""))
        if gpu and name in scored:
            check("G7", rep["trials"]["status"] == rep_vs["trials"]["status"] == "scored" and len(rep["trials"]["candidates"]) > 3,
                  f"trial runs agree in every score: {name}", f"{rep['trials']['winner']}, {rep['trials']['reason']}")
        if args is not None and gpu:
            d = subprocess.run([b.cli, "-i", src, "-o", out, *shlex.split(rep["recommendation"]["cli"])], capture_output=True)
            res = core.qtgmc_hip.QTGMC(clip, **args)
            h = hashlib.md5()
            for f in res.frames(close=True):
                for i in range(3):
                    h.update(np.ascontiguousarray(np.asarray(f[i])).tobytes())
            data = open(out, "rb").read()
            fs = C.W * C.H * 3 // 2
            at = data.index(b"\n") + 1
            g = hashlib.md5()
            n = (len(data) - at) // (fs + 6)
            for k in range(n):
                g.update(data[at + k * (fs + 6) + 6:at + (k + 1) * (fs + 6)])
            check("G7", d.returncode == 0 and n == res.num_frames and g.hexdigest() == h.hexdigest(),
                  f"QTGMC(clip, **AutoTune(clip)) equals the CLI: {name}", f"{n} frames, md5 {h.hexdigest()[:12]}")
            os.unlink(out)
    if not gpu:
        skip("QTGMC(clip, **AutoTune(clip))", "no usable GPU")
    os.unlink(src)
    os.unlink(js)


# ----------------------------------------------------------------------------
# Trial runs. At most GPU_JOBS processes at a time: the driver has few queues, and memory is finite
# ----------------------------------------------------------------------------
GPU_JOBS = 4
TRIAL_PICTURES = 96
TRIAL_CASES = [  # label, --auto-grain
    ("clean", "auto"), ("white 2", "auto"), ("white 4", "auto"), ("white 7", "auto"), ("tape 4", "auto"),
    ("grain 4", "auto"), ("mpeg2", "auto"), ("mpeg2 noisy", "auto"), ("h264", "auto"), ("vhs", "auto"),
    ("white 4", "denoise"), ("tape 4", "denoise"), ("vhs", "denoise"), ("film grain", "keep")]
CHALLENGED = {"clean", "white 4", "tape 4", "mpeg2", "vhs"}


@dataclass
class Trial:
    title: str
    footage: str
    split: str
    case: str
    policy: str
    order: str
    report: dict
    mse: dict = field(default_factory=dict)          # candidate -> true squared error of the luma
    challenge: dict = field(default_factory=dict)    # report of the run with adversaries
    challenge_mse: dict = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.report["trials"]["status"] == "scored"

    @property
    def winner(self) -> str:
        return self.report["trials"]["winner"]     # None unless scored

    def db(self, a: str, b: str) -> float:
        """How much smaller the error of a is than that of b, in dB"""
        m = {**self.challenge_mse, **self.mse}
        return 10 * float(np.log10(max(m[b], 1e-4) / max(m[a], 1e-4)))

    @property
    def regret(self) -> float:
        return max(self.db(c, self.winner) for c in self.mse)


def trial_source(p: list, label: str, tff: bool) -> tuple[list, list, tuple | None]:
    """(frames, true pictures, encoder and extension) of a case"""
    kind, _, level = label.partition(" ")
    fo = "tff" if tff else "bff"
    f, truth, codec = C.interlace(p, tff), p, None
    if level.isdigit():
        f = C.add_noise(f, float(level), {"white": "white", "tape": "hcorr", "grain": "grain"}[kind],
                        0.7 * float(level) if kind == "white" else 0.0)
    elif kind == "mpeg2":
        f = C.add_noise(f, 4.0 if level else 1.0)
        codec = (["-vf", f"setfield={fo}", *MPEG2_I, "-qscale:v", "4" if level else "5"], "mpg")
    elif kind == "h264":
        f = C.add_noise(f, 1.5)
        codec = (["-vf", f"setfield={fo}", *X264_I, f"{fo}=1", "-crf", "22"], "mkv")
    elif kind == "vhs":
        truth = C.tape_pictures(p)
        f = C.tape_defects(C.interlace(truth, tff), 3.0)
    elif kind == "film":     # the grain is part of the pictures, and it is to be kept
        truth = C.add_noise(p, 4.0, "grain")
        f = C.interlace(truth, tff)
    return f, truth, codec


def true_mse(cli: str, src: str, args: list[str], truth: list) -> float:
    r = subprocess.run([cli, "-i", src, "-o", "-", *args], capture_output=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{args}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    h, w = truth[0].shape
    at, fs = r.stdout.index(b"\n") + 1, w * h * 3 // 2 + 6
    n = (len(r.stdout) - at) // fs
    if n != len(truth):
        raise RuntimeError(f"{args}: {n} pictures out, {len(truth)} expected")
    pic = np.frombuffer(r.stdout, np.uint8)
    return float(np.mean([((pic[at + k * fs + 6:at + k * fs + 6 + w * h].reshape(h, w) - truth[k]) ** 2).mean(dtype=np.float64)
                          for k in range(8, n - 8)]))     # without the first and last pictures, which lack neighbours


def _trials_of_title(index: int) -> list[Trial]:
    b = _BENCH
    t = b.titles[index]
    p = t.pictures(TRIAL_PICTURES)
    out = []
    labels = list(dict.fromkeys(case for case, _ in TRIAL_CASES))
    done = {}      # (case, settings) -> true error: the policies share most of their candidates
    for i, (case, policy) in enumerate(TRIAL_CASES):
        tff = (labels.index(case) + index) % 2 == 0
        f, truth, codec = trial_source(p, case, tff)
        if codec and not FFMPEG:
            continue
        order = "TFF" if tff else "BFF"
        src = b.path(f"trial_{index}_{i}.y4m")
        C.write_y4m(src, f, "t" if tff else "b")
        if codec:
            q = src[:-3] + codec[1]
            C.encode(src, q, *codec[0])
            os.unlink(src)
            src = q
        luma = [pic[0] for pic in truth]
        args = ("--order", order.lower(), "--auto-grain", policy)
        rc, rep, err = analyse(b.cli, src, *args, gpu=True)
        if not rep:
            raise RuntimeError(f"trials/{t.name} {case}: rc={rc}, no report: {err[-500:]}")
        r = Trial(t.name, t.footage, t.split, case, policy, order, rep)

        def measure(rows):
            for c in rows:
                if (case, c["cli"]) not in done:
                    done[case, c["cli"]] = true_mse(b.cli, src, shlex.split(c["cli"]), luma)
            return {c["id"]: done[case, c["cli"]] for c in rows}
        r.mse = measure(rep["trials"]["candidates"])
        if case in CHALLENGED and policy == "auto":
            r.challenge = analyse(b.cli, src, *args, "--auto-challenge", gpu=True)[1]
            r.challenge_mse = measure(r.challenge["trials"]["candidates"])
        os.unlink(src)
        out.append(r)
    return out


TRIALS: list[Trial] = []


def suite_trials(b: Bench) -> None:
    if not has_gpu(b.cli):
        skip("trials suite", "no usable GPU")
        return
    train = {t.footage for t in b.titles if t.split == "train"}
    names = [x for x in b.a.title.split(",") if x]
    held = [i for i, t in enumerate(b.titles) if t.split == b.a.split and (not names or t.name.startswith(tuple(names)))]
    lost = [x for x in names if not any(b.titles[i].name.startswith(x) for i in held)]
    if not check("G9", held and not lost, f"--title selects titles of the split {b.a.split}",
                 f"{len(held)} titles" + (f"; nothing starts with: {', '.join(lost)}" if lost else "")):
        return
    test = {t.footage for t in b.titles if t.split == "test"}
    check("G9", not train & test, "no footage is in both splits", f"{len(train)} sources for training, {len(test)} held out")
    with cf.ProcessPoolExecutor(GPU_JOBS, initializer=_init_worker, initargs=(b.a, b.work)) as ex:
        for rs in ex.map(_trials_of_title, held):
            TRIALS.extend(rs)
            print(f"  {rs[0].title}: {len(rs)} clips, " + ", ".join(f"{r.case} {r.winner}" for r in rs), flush=True)


def trial_gates(a: argparse.Namespace) -> None:
    if not TRIALS:
        return
    print(f"\n--- trial runs on {'held-out' if a.split == 'test' else 'TRAINING'} titles ---")
    scored = [r for r in TRIALS if r.scored]
    skipped = [r for r in TRIALS if not r.scored]
    odd = [f"{r.title} {r.case}: {r.report['trials']['status']}, winner {r.winner}" for r in TRIALS
           if (r.winner in r.mse) != r.scored or r.report["trials"]["status"] == "failed" or bool(r.mse) != r.scored]
    if not check("G9", scored and not odd, "every trial run is scored and names a winner, or is skipped", "; ".join(odd[:8])):
        return

    def row(name: str, rs: list[Trial]) -> tuple[float, float, float]:
        reg = [r.regret for r in rs]
        gain = [r.db(r.winner, "C0") for r in rs]
        worse = sum(g < -0.2 for g in gain) / len(rs)
        print(f"  {name:24s} {len(rs):4d}   {np.mean(reg):5.2f}  {np.percentile(reg, 95):5.2f}  {max(reg):5.2f}   "
              f"{100 * worse:5.1f} %    {np.mean(gain):+5.2f}   "
              + " ".join(f"{w}:{sum(r.winner == w for r in rs)}" for w in sorted({r.winner for r in rs})))
        return float(np.mean(reg)), float(np.percentile(reg, 95)), worse
    print("  case                     clips  regret [dB]           worse than   gain over  selected\n"
          "                                  mean    P95    max   C0 by >0.2   C0 [dB]")
    for case, policy in TRIAL_CASES:
        rs = [r for r in scored if (r.case, r.policy) == (case, policy)]
        if rs:
            row(case + ("" if policy == "auto" else f" ({policy})"), rs)
    for order in ("TFF", "BFF"):
        row(f"all {order}", [r for r in scored if r.order == order])
    mean, p95, worse = row("all", scored)
    bad = "".join(f"\n       {r.title} {r.case} ({r.policy}): {r.winner}, regret {r.regret:.2f} dB, "
                  f"{r.db(r.winner, 'C0'):+.2f} dB over C0" for r in sorted(scored, key=lambda r: -r.regret)[:8])
    check("G9", mean <= 0.4, "mean regret at most 0.4 dB", f"{mean:.3f} dB on {len(scored)} clips")
    check("G9", p95 <= 1.0, "P95 of the regret at most 1.0 dB", f"{p95:.3f} dB; largest:{bad}")
    check("G9", worse <= 0.03, "worse than the anchor by more than 0.2 dB in at most 3 %", f"{100 * worse:.1f} %")
    why = {}
    for r in skipped:
        why.setdefault(r.report["trials"]["reason"], []).append(f"{r.title} {r.case}")
    check("G9", len(skipped) <= 0.15 * len(TRIALS), "at least 85 % of the clips are scored",
          f"{len(scored)}/{len(TRIALS)}" + "".join(f"\n       {k}: {', '.join(v)}" for k, v in why.items()))
    auto = [c for r in TRIALS if r.policy == "auto" for c in r.report["trials"]["candidates"]]
    check("G9", not any({"EZDenoise", "EZKeepGrain"} & set(c["params"]) for c in auto),
          "--auto-grain auto never tries a denoiser", f"{len(auto)} candidates")
    for policy, key in (("denoise", "EZDenoise"), ("keep", "EZKeepGrain")):
        rs = [r for r in scored if r.policy == policy]
        if not rs:
            continue
        cand = [[c for c in r.report["trials"]["candidates"] if key in c["params"]] for r in rs]
        wins = [r for r in rs if key in r.report["recommendation"]["params"]]
        gain = [r.db(r.winner, "C0") for r in wins]
        # Little of the training titles has real grain, and none of it is worth keeping: there only the first part holds
        won = len(wins) >= 0.2 * len(rs) and np.mean(gain) > 0.5
        check("G9", all(cand) and (won or a.split == "train"),
              f"--auto-grain {policy}: {key} is always tried" + (", and wins on some clips with a true gain" if won else ""),
              f"wins {len(wins)} of {len(rs)}, gain over C0 {np.mean(gain) if gain else 0:+.2f} dB; vetoed on "
              f"{sum(all(c['vetoes'] for c in cs) for cs in cand)}")

    print("\n  adversary                        clips  worse than C0  vetoed  outscored  selected although worse")
    for x, label in (("X1", "over-sharpened"), ("X2", "plain bob"), ("X3", "over-sharpened, lines copied")):
        n = worse_n = veto = outscored = 0
        fooled = []
        for r in scored:
            c = next((c for c in r.challenge.get("trials", {}).get("candidates", []) if c["id"] == x), None)
            if c is None:
                continue
            n += 1
            if r.db(x, "C0") >= -0.2:
                continue
            worse_n += 1
            veto += bool(c["vetoes"])
            outscored += not c["vetoes"] and c["verdict"] != "selected"
            if c["verdict"] == "selected":
                fooled.append(f"{r.title} {r.case}")
        print(f"  {label:32s} {n:4d}   {worse_n:8d}     {veto:4d}   {outscored:6d}    {len(fooled):6d}")
        check("G10", not fooled and worse_n > 0, f"adversary {x} ({label}) is never selected where it does harm",
              "; ".join(fooled))
    challenged = [r for r in scored if r.challenge]
    check("G10", all(r.challenge["trials"]["status"] == "scored" and r.challenge["trials"]["winner"] for r in challenged),
          "every run with adversaries is scored", f"{len(challenged)} clips")
    fooled = [f"{r.title} {r.case}" for r in challenged if (r.challenge["trials"]["winner"] or "").startswith("X")
              and r.db(r.challenge["trials"]["winner"], "C0") < 0.2]
    check("G10", not fooled, "an adversary only ever wins with a true gain", "; ".join(fooled))


# hipMalloc() fails for FAIL_FOR calls from number FAIL_AT on, like a GPU whose memory another program has taken: the
# request becomes one that no GPU can meet, so that the runtime also remembers the error as it always does.
# FAIL_SIZE: requests of this size fail, and the runtime does not know about it
FAIL_SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <stddef.h>
static long calls;
static long num(const char* name, long other) { const char* v = getenv(name); return v ? atol(v) : other; }
int hipMalloc(void** p, size_t n) {
    int (*real)(void**, size_t) = (int (*)(void**, size_t))dlsym(RTLD_NEXT, "hipMalloc");
    const long at = num("FAIL_AT", 0), k = __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED);
    if ((long)n == num("FAIL_SIZE", -1)) { *p = NULL; return 2; }
    return real(p, at && k >= at && k < at + num("FAIL_FOR", 1L << 40) ? (size_t)1 << 62 : n);
}
"""

NOISE_KEYS = {"EZDenoise", "EZKeepGrain", "ChromaNoise"}


def true_label(c: dict, anchor: dict) -> bool:
    """The label of a candidate names what differs from the anchor, and nothing else"""
    changed = {k for k in {**c["params"], **anchor["params"]} if c["params"].get(k) != anchor["params"].get(k)}
    return {part.split()[0] for part in c["label"].split(", ")} == changed


def suite_fallback(b: Bench) -> None:
    pan = title(b, "pan3").pictures(PICTURES)
    frames = C.add_noise(C.interlace(pan, True), 3.0)
    src, noisy, out, direct = (b.path(f"fallback{x}.y4m") for x in ("", "_noisy", "_out", "_direct"))
    C.write_y4m(src, frames, "t")
    C.write_y4m(noisy, C.add_noise(C.interlace(title(b, "object1").pictures(PICTURES), True), 4.0), "t")
    rc, plain, err = analyse(b.cli, src)
    t = plain["trials"]
    check("G11", rc == 0 and t["status"] == "skipped" and "no usable GPU" in t["reason"] and not t["candidates"] and
          any("no trial runs" in w for w in plain["warnings"]) and plain["recommendation"]["params"] ==
          {"Preset": "Slower", "TFF": True}, "no GPU: stage 1 settings, with a note", t["reason"])
    # The policies: without trial runs the rules of stage 1 apply, and these do set the noise options
    rules = {}
    for policy, key in (("denoise", "EZDenoise"), ("keep", "EZKeepGrain")):
        rc, rules[policy], _ = analyse(b.cli, noisy, "--auto-grain", policy)
        par = rules[policy]["recommendation"]["params"]
        check("G11", rc == 0 and rules[policy]["trials"]["status"] == "skipped" and set(par) - NOISE_KEYS == {"Preset", "TFF"} and
              par.get(key, 0) > 0, f"no GPU, --auto-grain {policy}: {key} by the rules of stage 1", str(par))

    def stage1(rep: dict, want: dict) -> bool:
        return rep["recommendation"]["params"] == want["recommendation"]["params"]

    def why(rep: dict) -> str:
        return next((x for x in rep["rationale"] if "although it was requested" in x), "")
    if not has_gpu(b.cli):
        skip("fallback suite, the rest", "no usable GPU")
        for p in (src, noisy):
            os.unlink(p)
        return

    rc, rep, _ = analyse(b.cli, src, gpu=True)
    t = rep["trials"]
    win = next((c for c in t["candidates"] if c["id"] == t["winner"]), None)
    same = [k for k in ("content", "field_order", "noise", "windows", "texture") if rep[k] != plain[k]]
    check("G11", rc == 0 and t["status"] == "scored" and win and win["params"] == rep["recommendation"]["params"] and
          win["cli"] == rep["recommendation"]["cli"] and not same,
          "with a GPU: the winner is what is recommended, and the source analysis is unchanged", f"{t['winner']}: {t['reason']}")
    # pan3 moves everywhere: stage 1 takes a part of its texture for noise, the trial runs follow the motion
    advice, first = rep["denoise_suggestion"], plain["denoise_suggestion"]
    check("G11", first and advice and t["noise"] < rep["noise"]["sigma"] - 1 and advice["EZDenoise"] < first["EZDenoise"] and
          0.35 * t["noise"] < advice["EZDenoise"] < 0.55 * t["noise"] and
          sum("Noise is left alone" in x and f"noise sigma {t['noise']:.1f}" in x for x in rep["rationale"]) == 1,
          "the denoise suggestion follows the noise level of the trial runs",
          f"sigma {rep['noise']['sigma']} -> {t['noise']} (true 3.0), EZDenoise {first} -> {advice}")
    C.write_y4m(out, C.interlace(pan, True), "t")
    _, before, _ = analyse(b.cli, out, "--auto-grain", "denoise")
    for policy in ("auto", "denoise", "keep"):
        rc, rep, _ = analyse(b.cli, out, "--auto-grain", policy, gpu=True)
        check("G11", "EZDenoise" in before["recommendation"]["params"] and rep["trials"]["status"] == "scored" and
              rep["trials"]["noise"] < 1 and rep["denoise_suggestion"] is None and
              not NOISE_KEYS & set(rep["recommendation"]["params"]) and (policy == "auto" or "the source is clean" in why(rep)),
              f"clean moving texture, --auto-grain {policy}: recognised as clean by the trial runs",
              f"sigma {rep['noise']['sigma']} -> {rep['trials']['noise']}; {why(rep)}")

    # MEFusion and Draft rule out SourceMatch, but not the noise options
    for policy, key in (("denoise", "EZDenoise"), ("keep", "EZKeepGrain")):
        for flags in (("--me-fusion", "medium"), ("--preset", "Draft"), ()):
            rc, rep, _ = analyse(b.cli, noisy, "--auto-grain", policy, *flags, gpu=True)
            t = rep["trials"]
            tried = [c for c in t["candidates"] if key in c["params"]]
            win = next((c for c in t["candidates"] if c["id"] == t["winner"]), {"params": {}})
            ok = len(tried) == (2 if policy == "denoise" else 1) and all(("SourceMatch" in c["params"]) == (not flags) for c in tried)
            gained = [c for c in tried if c["l"] < -0.05 and not c["vetoes"]]
            told = why(rep)
            honest = not told if key in win["params"] else ("did not lower" in told) == (not gained and not all(c["vetoes"] for c in tried)) and \
                ("vetoed" in told) == all(c["vetoes"] for c in tried) and told
            check("G11", rc == 0 and t["status"] == "scored" and ok and honest and
                  win["params"] == rep["recommendation"]["params"], f"{' '.join(flags) or 'defaults'}, --auto-grain {policy}: {key} is "
                  "tried, and the report says what came of it", f"{t['winner']}, " + "; ".join(f"{c['id']} {c['label']}: {c['gain_db']} dB" for c in tried)
                  + (f"; {told}" if told else ""))

    cc = shutil.which("cc") if sys.platform.startswith("linux") else None
    hip = cc and "libamdhip64" in subprocess.run(["ldd", b.cli], capture_output=True, **UTF8).stdout
    if not hip:
        skip("G11 failing GPU", "needs Linux, a C compiler and the ROCm build")
    else:
        lib = b.path("fail.so")
        subprocess.run([cc, "-shared", "-fPIC", "-x", "c", "-", "-o", lib, "-ldl"], input=FAIL_SHIM.encode(), check=True)

        def failing(**kw) -> dict:
            return dict(os.environ, LD_PRELOAD=lib, **{k: str(v) for k, v in kw.items()})
        # The first pipeline, in its middle, and a later one
        for clip, want, at, flags in ((src, plain, 1, ()), (src, plain, 30, ()), (src, plain, 200, ()),
                                      (noisy, rules["denoise"], 30, ("--auto-grain", "denoise")),
                                      (noisy, rules["keep"], 200, ("--auto-grain", "keep"))):
            rc, rep, err = analyse(b.cli, clip, *flags, env=failing(FAIL_AT=at))
            t = rep["trials"]
            check("G11", rc == 0 and t["status"] == "failed" and not t["candidates"] and not t["clips"] and stage1(rep, want) and
                  "given up" in err and rep["denoise_suggestion"] == want["denoise_suggestion"],
                  f"GPU memory runs out at allocation {at}{' ' * bool(flags)}{' '.join(flags)}: stage 1 settings, with a note", t["reason"])
        # Only the weights of the refined match fail (their prescreener is the one buffer of 280 floats): the pipeline would
        # go on with EDI, which is not the candidate
        rc, rep, err = analyse(b.cli, src, "--edi", "BWDIF", env=failing(FAIL_SIZE=1120))
        check("G11", rc == 0 and rep["trials"]["status"] == "failed" and "NNEDI3" in rep["trials"]["reason"] and
              rep["recommendation"]["params"] == {"Preset": "Slower", "TFF": True, "EdiMode": "BWDIF"},
              "no memory for the NNEDI3 weights of MatchEdi2: not scored as if it were NNEDI3", rep["trials"]["reason"])
        # One allocation fails, then the memory is back: the encode after the trial runs must not trip over the old error
        for at in (30, 200):
            r = subprocess.run([b.cli, "--auto", "-i", src, "-o", out, "--preset", "Fast"], capture_output=True,
                               env=failing(FAIL_AT=at, FAIL_FOR=1), **UTF8)
            args = encode_args(r.stderr)
            d = subprocess.run([b.cli, "-i", src, "-o", direct, *args], capture_output=True, **UTF8)
            check("G11", r.returncode == 0 == d.returncode and "given up" in r.stderr and args and
                  md5_frames(out) == md5_frames(direct), f"--auto encodes after a trial run without memory (allocation {at})",
                  " ".join(args) if r.returncode == 0 else r.stderr.strip().splitlines()[-1][:200])
        os.unlink(lib)
        os.unlink(direct)

    def skipped(label, frames, needle, *args, params=None):
        C.write_y4m(src, frames, "t")
        rc, rep, _ = analyse(b.cli, src, *args, gpu=True)
        t = rep["trials"]
        check("G11", rc in (0, 2) and t["status"] == "skipped" and needle in t["reason"] and not t["candidates"] and not t["clips"] and
              rep["recommendation"]["params"] == (params or plain["recommendation"]["params"]), label, t["reason"])
    skipped("11 frames", frames[:11], "short")
    skipped("still picture", C.interlace(extra("static"), True), "moves")
    locked = ("--source-match", "1", "--edi", "NNEDI3", "--refine-motion", "--lossless", "0", "--sharpness", "0.5")
    params = {"Preset": "Slower", "TFF": True, "EdiMode": "NNEDI3", "SourceMatch": 1, "RefineMotion": True,
              "Sharpness": 0.5}   # Lossless 0 is the default, and defaults are not written out
    skipped("every option locked", frames, "nothing to choose", *locked, params=params)
    # The same, but stage 1 sees noise to remove, and only the trial clips show that there is none
    skipped("every option locked, clean, --auto-grain denoise", C.interlace(pan, True), "nothing to choose", *locked,
            "--auto-grain", "denoise", params={**params, **{k: v for k, v in before["recommendation"]["params"].items() if k in NOISE_KEYS}})

    default = {"Lossless": 0}
    C.write_y4m(src, C.add_noise(C.interlace(pan, True), 4.0), "t")
    for args, key, value in ((("--source-match", "1"), "SourceMatch", 1), (("--sharpness", "0.7"), "Sharpness", 0.7),
                             (("--lossless", "0"), "Lossless", 0), (("--edi", "BWDIF"), "EdiMode", "BWDIF"),
                             (("--tr2", "1"), "TR2", 1), (("--refine-motion",), "RefineMotion", True)):
        rc, rep, _ = analyse(b.cli, src, *args, "--auto-grain", "denoise", gpu=True)
        cs = rep["trials"]["candidates"]
        cfg = [json.dumps(c["params"], sort_keys=True) for c in cs]
        wrong = [f"{c['id']} {c['label']}" for c in cs[1:] if not true_label(c, cs[0])]
        check("G11", rep["trials"]["status"] == "scored" and all(c["params"].get(key, default.get(key)) == value for c in cs) and
              len(set(cfg)) == len(cfg) and not wrong, f"{' '.join(args)} holds in every candidate, and the labels name what differs",
              f"{len(cs)} candidates; " + "; ".join(wrong or [c["label"] for c in cs[1:]]))

    # Other sample formats: the same picture, so nearly the same scores
    if FFMPEG:
        _, ref, _ = analyse(b.cli, src, "--auto-grain", "denoise", gpu=True)
        want = {c["id"]: c for c in ref["trials"]["candidates"]}
        for pix in ("yuv420p10le", "yuv420p16le", "yuv422p", "yuv422p10le", "yuv444p", "yuv444p12le"):
            q = b.path(f"trial_{pix}.y4m")
            C.encode(src, q, "-pix_fmt", pix, "-strict", "-1")
            rc, rep, _ = analyse(b.cli, q, "--auto-grain", "denoise", gpu=True)
            t = rep["trials"]
            got = {c["id"]: c for c in t["candidates"]}
            off = max((abs(got[k]["scores"][0]["l"] - want[k]["scores"][0]["l"]) for k in want if k in got), default=9)
            check("G11", rc == 0 and t["status"] == "scored" and set(got) == set(want) and off < 0.05 and
                  t["winner"] == ref["trials"]["winner"], f"{pix}: scored like yuv420p",
                  f"{rep['source']['format']}, {t['winner']}, scores within {10 / np.log(10) * off:.2f} dB")
            os.unlink(q)

    # The same report every time, also while other programs use the GPU
    for budget in ("fast", "balanced", "thorough"):
        def once(_):
            r = subprocess.run([b.cli, "-i", src, "--auto-dry-run", "--auto-json", "-", "--auto-budget", budget,
                                "--auto-grain", "denoise"], capture_output=True)
            return [ln for ln in r.stdout.splitlines() if not ln.lstrip().startswith(b'"timing"')]
        with cf.ThreadPoolExecutor(2) as ex:
            runs = list(ex.map(once, range(4)))
        t = json.loads(b"\n".join(runs[0]))["trials"] if runs[0] else {"status": "no report", "winner": None}
        check("G12", t["status"] == "scored" and t["winner"] and all(r == runs[0] for r in runs),
              f"4 runs, --auto-budget {budget}: the same report", f"{t['status']}, {t['winner']}")
    for p in (src, noisy, out):
        if os.path.exists(p):
            os.unlink(p)


def suite_latency(b: Bench) -> None:
    if not has_gpu(b.cli):
        skip("latency suite", "no usable GPU")
        return
    p = title(b, "pan3").pictures(PICTURES)
    src = b.path("latency.y4m")
    print("\n  source                      budget     wall clock   analysis  trial runs  clips  candidates  selected")
    for name, w, h in (("1080i", 1920, 1080), ("576i", 720, 576)):
        frames = C.interlace(C.tiled(p, w, h), True)
        for label, f in (("clean", frames), ("noisy", C.add_noise(frames, 4.0, "white", 2.0))):
            C.write_y4m(src, f, "t", size=(w, h))
            for budget in ("fast", "balanced", "thorough"):
                t0 = time.time()
                rc, rep, err = analyse(b.cli, src, "--auto-budget", budget, gpu=True)
                dt = time.time() - t0
                t, ms, got = rep["trials"], rep["timing"], (rep["source"]["width"], rep["source"]["height"])
                if got != (w, h):
                    check("G13", False, f"{name} {label}: the clip is {w}x{h}", f"{got[0]}x{got[1]}")
                print(f"  {name} {label:6s} {len(f):4d} frames   {budget:9s} {dt:7.1f} s   {ms['analysis_ms'] / 1000:6.1f} s   "
                      f"{ms['trials_ms'] / 1000:6.1f} s   {len(t['clips']):3d}    {len(t['candidates']):5d}       {t['winner']}",
                      flush=True)
                if budget == "balanced":
                    check("G13", t["status"] == "scored" and dt <= b.a.latency_limit,
                          f"{w}x{h} {label}, balanced: within {b.a.latency_limit:g} s", f"{dt:.1f} s")
    os.unlink(src)


SINGLE = {"edge": suite_edge, "local": suite_local, "replay": suite_replay, "vs": suite_vs, "fallback": suite_fallback}
ALONE = {"trials": suite_trials, "latency": suite_latency}     # after the others: they need the machine for themselves


# ----------------------------------------------------------------------------
# Gates
# ----------------------------------------------------------------------------
def share(rs: list[Result], ok) -> tuple[float, str]:
    n = sum(1 for r in rs if ok(r))
    return (n / len(rs) if rs else 1.0), f"{n}/{len(rs)}" + (f" ({100 * n / len(rs):.1f} %)" if rs else "")


def gates() -> None:
    print("\n--- metrics ---")
    conf = [r for r in RESULTS if r.order is not None and r.report["field_order"]["confidence"] == "high"]
    known = [r for r in RESULTS if r.order is not None]
    bad = [r for r in conf if r.order_wrong_high]
    if known:
        check("G1", not bad, "wrong field order at high confidence: 0 allowed",
              f"{len(bad)} of {len(conf)} high-confidence results ({len(known)} clips with a known order)"
              + "".join(f"\n       {r.suite}/{r.name}" for r in bad[:10]))
    inter = [r for r in RESULTS if r.content == "interlaced"]
    if inter:
        named = [r for r in inter if r.got in STOP]
        stopped = [r for r in inter if r.rc == 3]
        check("G2", len(named) < 0.01 * len(inter) and len(stopped) < 0.01 * len(inter),
              "false progressive / telecine alarms on interlaced clips below 1 %",
              f"{len(named)} named so, {len(stopped)} stopped, of {len(inter)}"
              + "".join(f"\n       {r.suite}/{r.name}: {r.got}" for r in (named + stopped)[:10]))

    def rates(gate, label, rs, ok, need):
        for hard in (False, True):
            part = [r for r in rs if r.hard == hard]
            if not part:
                continue
            q, text = share(part, ok)
            miss = "".join(f"\n       missed: {r.suite}/{r.name}: {r.got}, order {r.report['field_order']['confidence']}"
                           for r in part if not ok(r))
            if hard:
                print(f"[info] {gate} {label}, hard titles (very slow or repetitive motion) :: {text}")
            else:
                check(gate, q >= need, f"{label} (at least {need:.0%})", text + (miss if q < need else ""))

    def stops(r):
        return r.rc == 3

    def order_ok(r):
        o = r.report["field_order"]
        return o["order"] == r.order and o["confidence"] == "high"

    for suite, need in (("content", 0.97), ("codec", 0.80)):
        for c in ("progressive", "phase-shifted", "telecine-3:2"):
            rs = [r for r in RESULTS if r.suite == suite and r.content == c]
            rates("G3", f"{suite}: {c} clips stop with code 3", rs, stops, need)
            st = [r for r in rs if r.rc == 3]
            if st:
                print(f"[info] G3 {suite}: {c} named exactly :: {share(st, lambda r: r.got == r.content)[1]} of those stopped")
    hyb = [r for r in RESULTS if r.suite == "content" and r.content == "hybrid"]
    rates("G3", "content: hybrid clips are not stopped and get a low confidence", hyb, lambda r: r.rc == 2, 0.9)
    for suite, need in (("interlaced", 0.97), ("codec", 0.75), ("noise", 0.95)):
        rates("G4", f"{suite}: right order at high confidence",
              [r for r in RESULTS if r.suite == suite and r.content == "interlaced"], order_ok, need)
        rates("G4", f"{suite}: right order at any confidence",
              [r for r in RESULTS if r.suite == suite and r.content == "interlaced" and "inverted" not in r.name],
              lambda r: r.report["field_order"]["order"] == r.order, 0.99)

    noise = [r for r in RESULTS if r.suite == "noise"]
    if noise:
        print("\n  noise type       sigma  | titles with quiet or smooth areas        | moving texture everywhere\n"
              "                          | median  min    max    in tolerance  conf>low | median  in tolerance*")
    # Titles whose texture moves everywhere have no spot that shows noise alone: what the clean clip reads
    # adds to the noise in quadrature. Tolerances for them are judged against that sum (*).
    clean = {r.name.split()[0]: r.report["noise"]["sigma"] for r in noise if r.expect["kind"] == "clean"}
    for kind in dict.fromkeys(r.expect["kind"] for r in noise):
        rs = [r for r in noise if r.expect["kind"] == kind]
        e = rs[0].expect
        tol = e["rel"] * e["sigma"] + e["tol"]
        quiet = [r for r in rs if not r.busy]
        busy = [r for r in rs if r.busy]
        s = [r.report["noise"]["sigma"] for r in quiet]
        sure = [r for r in quiet if r.report["noise"]["confidence"] != "low"]
        if kind == "clean":
            ok = [r.report["denoise_suggestion"] is None for r in quiet]
            check("G5", all(ok), "clean clips get no denoise suggestion", f"{sum(ok)}/{len(ok)}")
            continue
        good = [r for r in sure if abs(r.report["noise"]["sigma"] - e["sigma"]) <= tol]
        sb = [r.report["noise"]["sigma"] for r in busy]
        gb = [r for r in busy if abs(r.report["noise"]["sigma"] - np.hypot(e["sigma"], clean.get(r.name.split()[0], 0)))
              <= tol + 0.3]
        print(f"  {kind:16s} {e['sigma']:4.1f}   | {np.median(s):5.2f}  {min(s):5.2f}  {max(s):5.2f}   "
              f"{len(good):3d}/{len(sure):<3d}      {len(sure):3d}/{len(quiet):<3d}  | {np.median(sb):5.2f}   {len(gb):3d}/{len(busy)}")
        check("G5", len(good) >= 0.95 * len(sure) and len(sure) >= 0.6 * len(quiet),
              f"sigma_V of '{kind}' within {tol:.2f} of {e['sigma']}", "" if len(good) >= 0.95 * len(sure) else
              "; ".join(f"{r.name} {r.report['noise']['sigma']}" for r in sure if r not in good))
        if e["sigma_c"]:
            c = [r.report["noise"]["sigma_c"] for r in quiet if r.report["noise"]["spread_c"] <= 1.2]   # as in the C++
            ok = [abs(x - e["sigma_c"]) <= 0.2 * e["sigma_c"] + 0.3 for x in c]
            check("G5", sum(ok) >= 0.95 * len(ok) and len(ok) >= 0.6 * len(quiet), f"chroma sigma of '{kind}'",
                  f"median {np.median(c):.2f} of {e['sigma_c']}, {sum(ok)}/{len(ok)} in tolerance, "
                  f"{len(quiet) - len(ok)} not uniform and ignored")


def summary() -> int:
    print("\n--- gates ---")
    failed = 0
    names = {"G1": "no confident wrong field order", "G2": "false alarms below 1 %", "G3": "wrong-tool detection",
             "G4": "field order found", "G5": "noise accuracy", "G6": "replay", "G7": "CLI and VapourSynth agree",
             "G8": "edge cases", "G9": "held-out regret of the trial runs", "G10": "adversaries",
             "G11": "fallback without trial runs", "G12": "repeatability", "G13": "latency"}
    for g, text in names.items():
        c = [ok for gate, ok, _ in CHECKS if gate == g]
        if not c:
            print(f"[SKIP] {g} {text} :: not run")
            continue
        failed += not all(c)
        print(f"[{'PASS' if all(c) else 'FAIL'}] {g} {text} :: {sum(c)}/{len(c)} checks")
    return 1 if failed or not CHECKS else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    exe = ".exe" if sys.platform == "win32" else ""
    ap.add_argument("--cli", default=os.path.join(REPO, "build", "qtgmc-hip" + exe))
    ap.add_argument("--plugin", default=os.path.join(REPO, "build",
                                                     "qtgmc_hip.dll" if exe else "libqtgmc_hip.so"))
    ap.add_argument("--testvid", default=os.path.join(REPO, "..", "testvid"),
                    help="directory with the optional real progressive titles")
    ap.add_argument("--only", default="", help="comma separated suites")
    ap.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--split", choices=("test", "train"), default="test",
                    help="titles of the trials suite: test = held out (the gates), train = for calibration")
    ap.add_argument("--title", default="", help="trials suite: only titles whose names start so (comma separated)")
    ap.add_argument("--latency-limit", type=float, default=12.0, help="seconds for --auto-budget balanced (default 12)")
    ap.add_argument("--report", help="write every result as JSON")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    a.cli, a.plugin, a.testvid = (os.path.abspath(p) for p in (a.cli, a.plugin, a.testvid))
    only = [x for x in a.only.split(",") if x] or [*PER_TITLE, *SINGLE, *ALONE]
    unknown = set(only) - set(PER_TITLE) - set(SINGLE) - set(ALONE)
    if unknown:
        ap.error(f"unknown suite: {', '.join(sorted(unknown))}")
    if not os.path.isfile(a.cli):
        ap.error(f"no such file: {a.cli} (build it or pass --cli)")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    work = tempfile.mkdtemp(prefix="qtgmc_autotune.")
    t0 = time.time()
    try:
        b = Bench(a, work)
        if a.calibrate:
            return calibrate(b)
        for m in b.missing:
            skip(f"real title {m}", f"not in {a.testvid}, or ffmpeg missing")
        run_suites(b, only)
        gates()
        trial_gates(a)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as fp:
            json.dump({"clips": [r.__dict__ for r in RESULTS], "trials": [r.__dict__ for r in TRIALS]}, fp)
    rc = summary()
    print(f"=== {'ALL GATES PASSED' if rc == 0 else 'GATES FAILED'} ({time.time() - t0:.0f} s) ===")
    return rc


if __name__ == "__main__":
    sys.exit(main())
