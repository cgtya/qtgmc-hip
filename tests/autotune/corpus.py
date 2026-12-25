"""Ground truth for the Auto-Tune validation: titles, field structures and noise (numpy only).

A Title is a sequence of progressive pictures at field rate (one picture per field instant). Everything the
analysis has to recognise is derived from it with a known answer:

    title.pictures()  ->  interlace() / progressive() / shifted() / telecine() / hybrid()  ->  add_noise()

The progressive pictures stay available as the reference, so a later stage that scores deinterlaced output
(PSNR regret per title) uses the same titles. Title.split keeps calibration and hold-out titles apart.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

Picture = list[np.ndarray]   # float32 Y, U, V (4:2:0), 8-bit code values


# ----------------------------------------------------------------------------
# Titles
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Title:
    name: str
    split: str                                  # "train" (thresholds may be tuned on it) or "test"
    render: Callable[[int], list[Picture]]      # number of pictures -> at most that many pictures
    hard: bool = False      # moves less than a pixel per field, or repeats within a few pixels: "cannot tell"
                            # is an acceptable answer (a wrong one is not)

    busy: bool = False      # fine texture everywhere, all of it moving: no place where noise shows on its own

    def pictures(self, n: int) -> list[Picture]:
        return self.render(n)


def rng_for(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


def natural_texture(h: int, w: int, seed: int, slope: float = 1.2) -> np.ndarray:
    """Periodic random texture with a 1/f^slope spectrum, zero mean, unit deviation."""
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    amp = 1.0 / np.maximum(np.hypot(fy, fx), 1.0 / max(h, w)) ** slope
    # optical low-pass: a camera or a resampled film scan has little energy next to Nyquist
    amp = amp * np.exp(-((fy / 0.33) ** 2) - (fx / 0.40) ** 2)
    phase = rng_for("tex", seed).uniform(0, 2 * np.pi, amp.shape)
    t = np.fft.irfft2(amp * np.exp(1j * phase), s=(h, w))
    t -= t.mean()
    return (t / t.std()).astype(np.float32)


def sample(tex: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear lookup with wrap-around."""
    h, w = tex.shape
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    ix, iy = x0.astype(np.int64) % w, y0.astype(np.int64) % h
    ix1, iy1 = (ix + 1) % w, (iy + 1) % h
    top = tex[iy, ix] * (1 - fx) + tex[iy, ix1] * fx
    bot = tex[iy1, ix] * (1 - fx) + tex[iy1, ix1] * fx
    return top * (1 - fy) + bot * fy


def with_chroma(y: np.ndarray, tint: float = 0.25) -> Picture:
    small = 0.25 * (y[0::2, 0::2] + y[1::2, 0::2] + y[0::2, 1::2] + y[1::2, 1::2])
    return [y.astype(np.float32), 128 + tint * (small - 128), 128 - 0.6 * tint * (small - 128)]


W, H = 480, 288


def procedural(kind: str, seed: int) -> Callable[[int], list[Picture]]:
    def render(n: int) -> list[Picture]:
        r = rng_for(kind, seed)
        tex = natural_texture(512, 1024, seed)
        bg = natural_texture(512, 1024, seed + 1000)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ang = r.uniform(0, 2 * np.pi)
        out = []
        for t in range(n):
            if kind == "pan":                   # whole picture moves; vertical share up to 1 line per field
                v = 0.6 + (seed % 5) * 0.8
                img = 125 + 38 * sample(tex, xx + v * t * np.cos(ang), yy + 0.6 * v * t * np.sin(ang))
            elif kind == "object":              # textured objects over a static background
                img = 120 + 30 * bg[:H, :W]
                for k in range(3):
                    sp = 1.0 + 1.3 * k
                    cx = (60 + 150 * k + sp * t) % (W + 120) - 60
                    cy = 70 + 70 * k + 25 * np.sin(0.05 * t + k)
                    m = np.clip(38 - np.hypot(xx - cx, yy - cy), 0, 1)
                    img = img * (1 - m) + m * (140 + 45 * sample(tex, xx - cx + 97 * k, yy - cy))
            elif kind == "zoom":                # handheld: zoom, rotation and shake
                z = 1.0 + 0.25 * np.sin(0.02 * t + ang)
                a = 0.12 * np.sin(0.03 * t)
                dx, dy = xx - W / 2, yy - H / 2
                img = 125 + 36 * sample(tex, z * (dx * np.cos(a) - dy * np.sin(a)) + 3 * np.sin(0.4 * t),
                                        z * (dx * np.sin(a) + dy * np.cos(a)) + 2 * np.cos(0.33 * t))
            elif kind == "ticker":              # sharp text-like blocks scrolling below a nearly static scene
                img = 110 + 25 * bg[:H, :W]
                glyph = (rng_for("glyph", seed).random((6, 256)) > 0.5).astype(np.float32)
                bar = slice(H - 60, H - 24)
                u = (xx[bar] + (2 + seed % 3) * t) / 5.0
                row = np.clip((yy[bar] - (H - 60)) / 6.0, 0, 5.99).astype(int)
                img[bar] = 40 + 180 * glyph[row, np.floor(u).astype(int) % 256]
            elif kind == "credits":             # vertical scroll, filtered against line twitter as in broadcast
                cells = np.kron(rng_for("credits", seed).random((100, 60)) > 0.55, np.ones((4, 8), np.float32))
                cells[np.arange(400) % 20 >= 12] = 0
                page = 24 + 190 * (np.roll(cells, 1, 0) + 2 * cells + np.roll(cells, -1, 0)) / 4
                img = sample(page, xx, yy + (0.5 + 0.5 * (seed % 4)) * t)
            elif kind == "hardscroll":          # the same with unfiltered one-line edges, 2 lines per field
                cells = np.kron(rng_for("credits", seed).random((100, 60)) > 0.55, np.ones((4, 8), np.float32))
                cells[np.arange(400) % 20 >= 12] = 0
                img = sample(24 + 190 * cells, xx, yy + 2 * t)
            elif kind == "slow":                # very slow pan with fine detail
                img = 125 + 38 * sample(tex, xx + 0.18 * t, yy + 0.05 * t)
            elif kind == "small":               # one small moving object, everything else is still
                img = 120 + 30 * bg[:H, :W]
                cx, cy = (40 + 2.2 * t) % W, 120 + 40 * np.sin(0.04 * t)
                m = np.clip(18 - np.hypot(xx - cx, yy - cy), 0, 1)
                img = img * (1 - m) + m * 205
            elif kind == "fence":               # vertical bars moving by 0.3 period per field: the motion
                img = 125 + 70 * np.sin(2 * np.pi * (xx / 12.0 + 0.3 * t))   # reads backwards at 3 fields
            elif kind == "static":
                img = 120 + 35 * bg[:H, :W]
            elif kind == "cel":                 # animation: flat shapes, a new drawing every 6 fields
                d = t // 6 if (t // 60) % 2 == 0 else (t // 60) * 10     # and held cels in between
                img = 90 + 40 * (np.floor(xx / 96) % 2) + 25 * (np.floor(yy / 72) % 2)
                m = np.hypot(xx - (80 + 14 * d) % W, yy - 140 - 30 * np.sin(0.5 * d)) < 45
                img = np.where(m, 200.0, img)
            else:
                raise ValueError(kind)
            out.append(with_chroma(np.clip(img, 16, 235)))
        return out
    return render


def from_video(path: str, start: float, size: tuple[int, int]) -> Callable[[int], list[Picture]]:
    def render(n: int) -> list[Picture]:
        w, h = size
        cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", path, "-frames:v", str(n), "-an",
               "-vf", f"scale={w}:{h}:flags=area:out_range=tv,format=yuv420p", "-f", "rawvideo", "-"]
        raw = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.uint8)
        fs = w * h * 3 // 2
        out = []
        for k in range(len(raw) // fs):
            f = raw[k * fs:(k + 1) * fs].astype(np.float32)
            c = w * h // 4
            out.append([f[:w * h].reshape(h, w), f[w * h:w * h + c].reshape(h // 2, w // 2),
                        f[w * h + c:].reshape(h // 2, w // 2)])
        return out
    return render


# Progressive footage next to the repository (not part of it). Absent files are skipped.
REAL = [("jelly360", "Jellyfish_360_10s_30MB.mp4", [0.0], (640, 360), "train"),
        ("jelly720", "Jellyfish_720_10s_30MB.mp4", [0.0], (720, 480), "test"),
        ("dsc", "DSC_1806.MOV", [8.0, 24.0, 42.0, 60.0, 78.0, 96.0, 118.0], (720, 480), "test")]


def titles(testvid: str | None) -> tuple[list[Title], list[str]]:
    """All titles, and the names of real ones that are not available."""
    out = []
    for kind, seeds in (("pan", range(6)), ("object", range(3)), ("zoom", range(3)), ("ticker", range(3)),
                        ("credits", range(4)), ("slow", range(2)), ("small", range(2))):
        for s in seeds:
            hard = kind == "slow" or kind == "ticker" or (kind == "pan" and s % 5 == 0)
            out.append(Title(f"{kind}{s}", "train" if s % 2 == 0 else "test", procedural(kind, s), hard,
                             busy=kind in ("pan", "zoom", "slow")))
    missing = []
    for name, file, starts, size, split in REAL:
        path = os.path.join(testvid, file) if testvid else file
        if testvid and os.path.isfile(path) and shutil.which("ffmpeg"):
            for i, s in enumerate(starts):
                out.append(Title(f"{name}@{s:g}s", split, from_video(path, s, size)))
        else:
            missing.append(file)
    return out, missing


# ----------------------------------------------------------------------------
# Field structures: pictures at field rate -> frames
# ----------------------------------------------------------------------------
def weave(top: Picture, bottom: Picture) -> Picture:
    out = []
    for t, b in zip(top, bottom):
        f = np.empty_like(t)
        f[0::2] = t[0::2]
        f[1::2] = b[1::2]
        out.append(f)
    return out


def interlace(p: list[Picture], tff: bool) -> list[Picture]:
    return [weave(p[k], p[k + 1]) if tff else weave(p[k + 1], p[k]) for k in range(0, len(p) - 1, 2)]


def progressive(p: list[Picture]) -> list[Picture]:
    return [p[k] for k in range(0, len(p), 2)]


def shifted(p: list[Picture], bottom_late: bool) -> list[Picture]:
    f = progressive(p)
    return [weave(f[k + 1], f[k]) if bottom_late else weave(f[k], f[k + 1]) for k in range(len(f) - 1)]


def telecine(p: list[Picture], tff: bool, phase: int = 0) -> list[Picture]:
    """2:3 pulldown of the pictures sampled at 24 per 60 fields."""
    film = [p[int(round(2.5 * j))] for j in range(int((len(p) - 1) / 2.5) + 1)]
    fields = []
    for j, pic in enumerate(film):
        fields += [pic] * (2 if (j + phase) % 2 == 0 else 3)
    n = len(fields) // 2
    return [weave(fields[2 * k], fields[2 * k + 1]) if tff else weave(fields[2 * k + 1], fields[2 * k])
            for k in range(n)]


def hybrid(p: list[Picture], tff: bool) -> list[Picture]:
    """First half interlaced, second half progressive."""
    a, b = interlace(p, tff), progressive(p)
    return a[:len(a) // 2] + b[len(a) // 2:len(a)]


# ----------------------------------------------------------------------------
# Noise, added to the finished frames (each field has its own noise, like a sensor or a tape)
# ----------------------------------------------------------------------------
def noise_plane(shape: tuple[int, int], sigma: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean noise with standard deviation sigma. white | hcorr (tape: correlated along the line only) |
    grain (2D blobs of about 1.5 pixels)."""
    n = rng.standard_normal(shape, dtype=np.float32)
    if kind == "hcorr":
        n = (np.roll(n, 1, 1) + 2 * n + np.roll(n, -1, 1)) / np.sqrt(6)
    elif kind == "grain":
        k = 0.35
        n = n + k * (np.roll(n, 1, 1) + np.roll(n, -1, 1))
        n = n + k * (np.roll(n, 1, 0) + np.roll(n, -1, 0))
        n /= 1 + 2 * k * k
    elif kind != "white":
        raise ValueError(kind)
    return sigma * n


def add_noise(frames: list[Picture], sigma_y: float, kind: str = "white", sigma_c: float = 0.0,
              seed: int = 0) -> list[Picture]:
    rng = rng_for("noise", kind, sigma_y, sigma_c, seed)
    return [[pl + (noise_plane(pl.shape, s, kind, rng) if s > 0 else 0)
             for pl, s in zip(f, (sigma_y, sigma_c, sigma_c))] for f in frames]


def add_skip_blocks(frames: list[Picture], sigma: float, still: float, seed: int = 0) -> list[Picture]:
    """Noise that a codec has frozen: in a share `still` of the 16x16 blocks (those without motion) every frame
    repeats the first one exactly; the others get new noise in each frame."""
    rng = rng_for("skip", sigma, seed)
    h, w = frames[0][0].shape
    moving = np.zeros((h // 16, w // 16), bool)
    for f in frames[1::4]:
        d = np.abs(f[0] - frames[0][0])[:h // 16 * 16, :w // 16 * 16]
        moving |= d.reshape(h // 16, 16, w // 16, 16).max(axis=(1, 3)) > 2
    frozen = np.kron((rng.random(moving.shape) < still) & ~moving, np.ones((16, 16), bool))
    mask = np.zeros((h, w), bool)
    mask[:frozen.shape[0], :frozen.shape[1]] = frozen
    masks = [mask, mask[0::2, 0::2], mask[0::2, 0::2]]
    noisy = add_noise(frames, sigma, "white", 0.0, seed)
    first = noisy[0]
    return [[np.where(m, a, b) for m, a, b in zip(masks, first, f)] for f in noisy]


# ----------------------------------------------------------------------------
# Y4M and codecs
# ----------------------------------------------------------------------------
def to_u8(plane: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(plane), 0, 255).astype(np.uint8)


def write_y4m(path: str, frames: list[Picture], tag: str, fps: tuple[int, int] = (30000, 1001),
              frame_params: str = "") -> None:
    h, w = frames[0][0].shape
    with open(path, "wb") as fp:
        fp.write(f"YUV4MPEG2 W{w} H{h} F{fps[0]}:{fps[1]} I{tag} A1:1 C420mpeg2\n".encode())
        for f in frames:
            fp.write(f"FRAME{frame_params}\n".encode())
            for p in f:
                fp.write(to_u8(p).tobytes())


def encode(src: str, dst: str, *args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, *args, dst], check=True)
