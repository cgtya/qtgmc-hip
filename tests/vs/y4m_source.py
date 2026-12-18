"""Pure Python + numpy YUV4MPEG2 (Y4M) source for VapourSynth tests (no source plugin needed).

The test environment only ships the `std`, `resize` and `text` VapourSynth plugins, so this module
provides everything the qtgmc_hip test-suite needs to feed identical bytes to the CLI and to the
plugin:

  * Y4MFile           - header parser + zero-copy (numpy.memmap) plane access
  * y4m_clip()        - Y4M file -> VideoNode (std.BlankClip + std.ModifyFrame), optional props
  * synthetic_frames()- deterministic moving interlaced test pattern (any supported format)
  * write_y4m()       - planes -> Y4M file (the CLI input for the synthetic formats)
  * iter_y4m_planes() / frame_md5() / y4m_md5s() / node_md5s() - per-frame plane byte md5s
  * load_plugin()     - LoadPlugin that tolerates an autoloaded copy of the same plugin file
                        (shared by the test suite and the .vpy scripts it runs through vspipe)

Supported: 8/10/12/16-bit x 4:2:0/4:2:2/4:4:4 (samples > 8 bit are little-endian uint16).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import numpy as np
import vapoursynth as vs

# (subsampling w, subsampling h) per chroma layout
_LAYOUTS = {"420": (1, 1), "422": (1, 0), "444": (0, 0)}


def _vs_format(bits: int, layout: str) -> int:
    name = f"YUV{layout}P{bits}"
    fmt = getattr(vs, name, None)
    if fmt is None:
        raise ValueError(f"unsupported format {name}")
    return fmt


def y4m_colorspace_tag(bits: int, layout: str) -> str:
    if layout not in _LAYOUTS:
        raise ValueError(f"unsupported chroma layout {layout}")
    if bits not in (8, 10, 12, 16):
        raise ValueError(f"unsupported bit depth {bits}")
    if bits == 8:
        return "420mpeg2" if layout == "420" else layout
    return f"{layout}p{bits}"


def _parse_colorspace(tag: str) -> tuple[int, str]:
    tag = tag.lower()
    if tag in ("420", "420jpeg", "420mpeg2", "420paldv"):
        return 8, "420"
    if tag in ("422", "444"):
        return 8, tag
    for layout in _LAYOUTS:
        if tag.startswith(layout + "p"):
            bits = int(tag[len(layout) + 1:])
            if bits in (10, 12, 16):
                return bits, layout
    raise ValueError(f"unsupported Y4M colorspace C{tag}")


def plane_shapes(width: int, height: int, layout: str) -> list[tuple[int, int]]:
    """(height, width) of the Y, U, V planes."""
    ssw, ssh = _LAYOUTS[layout]
    cw, ch = width >> ssw, height >> ssh
    return [(height, width), (ch, cw), (ch, cw)]


@dataclass
class Y4MFile:
    """Parsed Y4M file with memory-mapped frame planes."""

    path: str
    width: int = 0
    height: int = 0
    fps_num: int = 25
    fps_den: int = 1
    sar_num: int = 1
    sar_den: int = 1
    interlace: str = "?"      # 't', 'b', 'p', 'm' or '?'
    bits: int = 8
    layout: str = "420"
    color_range: str | None = None   # XCOLORRANGE=LIMITED/FULL (ffmpeg extension), if present
    offsets: list[int] = field(default_factory=list)   # byte offset of each frame's plane data

    def __post_init__(self) -> None:
        with open(self.path, "rb") as fp:
            header = fp.readline()
            if not header.startswith(b"YUV4MPEG2"):
                raise ValueError(f"{self.path}: not a YUV4MPEG2 file")
            for tok in header.decode("ascii").split()[1:]:
                tag, val = tok[0], tok[1:]
                if tag == "W":
                    self.width = int(val)
                elif tag == "H":
                    self.height = int(val)
                elif tag == "F":
                    n, d = val.split(":")
                    self.fps_num, self.fps_den = int(n), int(d)
                elif tag == "A":
                    n, d = val.split(":")
                    if int(n) > 0 and int(d) > 0:
                        self.sar_num, self.sar_den = int(n), int(d)
                elif tag == "I":
                    self.interlace = val
                elif tag == "C":
                    self.bits, self.layout = _parse_colorspace(val)
                elif tag == "X" and val.startswith("COLORRANGE="):
                    self.color_range = val.split("=", 1)[1].upper()
            if self.width <= 0 or self.height <= 0:
                raise ValueError(f"{self.path}: missing W/H")
            size = os.fstat(fp.fileno()).st_size
            pos = fp.tell()
            fsize = self.frame_bytes
            while pos < size:
                fp.seek(pos)
                line = fp.readline()
                if not line.startswith(b"FRAME"):
                    raise ValueError(f"{self.path}: bad frame header at byte {pos}")
                data = pos + len(line)
                if data + fsize > size:
                    break   # truncated trailing frame: ignore (same as the CLI reader)
                self.offsets.append(data)
                pos = data + fsize
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def close(self) -> None:
        """Release the memory map. Windows cannot unlink a file that is still mapped, so short-lived
        readers (y4m_md5s, temporary outputs) close explicitly instead of relying on refcounting.
        Plane views handed out earlier keep the mapping alive until they are dropped too."""
        mm = getattr(self, "_mm", None)
        self._mm = None
        if mm is not None:
            inner = getattr(mm, "_mmap", None)   # numpy.memmap keeps the mmap.mmap object here
            del mm
            if inner is not None:
                try:
                    inner.close()
                except (BufferError, ValueError):
                    pass   # still exported to a live view: released when that view is collected

    def __enter__(self) -> "Y4MFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def bps(self) -> int:
        return 1 if self.bits == 8 else 2

    @property
    def dtype(self):
        return np.uint8 if self.bits == 8 else np.dtype("<u2")

    @property
    def shapes(self) -> list[tuple[int, int]]:
        return plane_shapes(self.width, self.height, self.layout)

    @property
    def frame_bytes(self) -> int:
        return sum(h * w for h, w in self.shapes) * self.bps

    @property
    def num_frames(self) -> int:
        return len(self.offsets)

    @property
    def vs_format(self) -> int:
        return _vs_format(self.bits, self.layout)

    @property
    def field_based(self) -> int | None:
        """_FieldBased implied by the header (2 = TFF, 1 = BFF, 0 = progressive)."""
        return {"t": 2, "b": 1, "p": 0}.get(self.interlace)

    def planes(self, n: int) -> list[np.ndarray]:
        """Read-only views of frame n's Y, U, V planes."""
        off = self.offsets[n]
        out = []
        for h, w in self.shapes:
            nbytes = h * w * self.bps
            out.append(self._mm[off:off + nbytes].view(self.dtype).reshape(h, w))
            off += nbytes
        return out


def _copy_planes(dst: vs.VideoFrame, planes: Sequence[np.ndarray]) -> None:
    for p, src in enumerate(planes):
        np.copyto(np.asarray(dst[p]), src)


def planes_clip(core: vs.Core, planes_of, num_frames: int, width: int, height: int, fmt: int,
                fps_num: int = 25, fps_den: int = 1, props: dict | None = None,
                per_frame_props=None) -> vs.VideoNode:
    """VideoNode whose frame n holds planes_of(n) (sequence of 3 numpy arrays).

    props:           constant frame properties set on every frame
    per_frame_props: optional callable n -> dict of extra properties
    """
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=num_frames,
                               fpsnum=fps_num, fpsden=fps_den, keep=True)
    static = dict(props or {})

    def select(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        fout = f.copy()
        _copy_planes(fout, planes_of(n))
        for k, v in static.items():
            fout.props[k] = v
        if per_frame_props is not None:
            for k, v in per_frame_props(n).items():
                fout.props[k] = v
        return fout

    return core.std.ModifyFrame(clip=blank, clips=blank, selector=select)


_UNSET = object()


def y4m_clip(core: vs.Core, path: str | Y4MFile, field_based=_UNSET, color_range=None,
             props: dict | None = None, length: int | None = None) -> vs.VideoNode:
    """Y4M file -> VideoNode.

    field_based: _UNSET -> from the header I tag (It=2, Ib=1, Ip=0, else not set);
                 None   -> _FieldBased is not set; int -> that value
    color_range: None -> _Range not set; 0 = limited, 1 = full (R6x+ _Range semantics)
    props:       extra constant frame properties (e.g. _Matrix, _SARNum, ...)
    length:      use only the first `length` frames
    """
    y4m = path if isinstance(path, Y4MFile) else Y4MFile(path)
    n = y4m.num_frames if length is None else min(length, y4m.num_frames)
    if n <= 0:
        raise ValueError(f"{y4m.path}: no frames")
    all_props = {}
    fb = y4m.field_based if field_based is _UNSET else field_based
    if fb is not None:
        all_props["_FieldBased"] = fb
    if color_range is not None:
        all_props["_Range"] = color_range
    all_props.update(props or {})
    return planes_clip(core, y4m.planes, n, y4m.width, y4m.height, y4m.vs_format,
                       y4m.fps_num, y4m.fps_den, all_props)


# ----------------------------------------------------------------------------
# Synthetic content
# ----------------------------------------------------------------------------
def synthetic_frames(width: int, height: int, bits: int, layout: str, num_frames: int,
                     seed: int = 1234) -> list[list[np.ndarray]]:
    """Deterministic interlaced test pattern: a textured background panning right, a bright
    box moving diagonally (fields captured at different times -> combing), mild noise and
    chroma gradients. Values stay within the nominal limited range."""
    rng = np.random.default_rng(seed)
    shapes = plane_shapes(width, height, layout)
    scale = 1 << (bits - 8)
    dtype = np.uint8 if bits == 8 else np.dtype("<u2")
    big_w, big_h = width + 4 * num_frames + 64, height
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float32)
    texture = (128 + 40 * np.sin(xx * 0.21) * np.cos(yy * 0.17) + 30 * np.sin((xx + 2 * yy) * 0.05)
               + rng.normal(0, 6, size=(big_h, big_w)).astype(np.float32))
    frames = []
    for n in range(num_frames):
        luma = np.empty((height, width), dtype=np.float32)
        for parity in (0, 1):                     # each field sampled at its own time instant
            t = 2 * n + parity
            shift = 2 * t
            luma[parity::2] = texture[parity::2, shift:shift + width]
            bx, by = (8 + 3 * t) % max(1, width - 40), (6 + 2 * t) % max(1, height - 40)
            rows = np.arange(height)[parity::2]
            sel = rows[(rows >= by) & (rows < by + 32)]
            luma[sel, bx:bx + 32] = 220.0
        luma += rng.normal(0, 2, size=luma.shape).astype(np.float32)
        y = np.clip(luma, 16, 235)
        ch, cw = shapes[1]
        cy, cx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        u = 128 + 30 * np.sin(cx * 0.07 + n * 0.3) + 0 * cy
        v = 128 + 30 * np.cos(cy * 0.09 - n * 0.2) + 0 * cx
        planes = []
        for arr in (y, np.clip(u, 16, 240), np.clip(v, 16, 240)):
            vals = np.rint(arr * scale)
            if bits > 8:
                # use the low bits too, so high-bit-depth paths see non-trivial data
                vals = vals + rng.integers(0, scale, size=vals.shape)
            planes.append(np.ascontiguousarray(vals.astype(np.int64).clip(0, (1 << bits) - 1)
                                               .astype(dtype)))
        frames.append(planes)
    return frames


def write_y4m(path: str, frames: Iterable[Sequence[np.ndarray]], width: int, height: int,
              bits: int, layout: str, fps_num: int = 25, fps_den: int = 1, interlace: str = "t",
              sar: tuple[int, int] = (1, 1)) -> None:
    dtype = np.uint8 if bits == 8 else np.dtype("<u2")
    with open(path, "wb") as fp:
        fp.write((f"YUV4MPEG2 W{width} H{height} F{fps_num}:{fps_den} I{interlace} "
                  f"A{sar[0]}:{sar[1]} C{y4m_colorspace_tag(bits, layout)}\n").encode("ascii"))
        for planes in frames:
            fp.write(b"FRAME\n")
            for p in planes:
                fp.write(np.ascontiguousarray(p, dtype=dtype).tobytes())


# ----------------------------------------------------------------------------
# Plugin loading
# ----------------------------------------------------------------------------
def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def load_plugin(core: vs.Core, path: str, altsearchpath: bool = False, namespace: str = "qtgmc_hip") -> None:
    """core.std.LoadPlugin(path), unless the same file is already loaded (e.g. autoloaded from a
    VapourSynth plugin directory, which makes LoadPlugin fail with "already loaded").

    A *different* file already registered under `namespace` raises vs.Error naming both paths, so a
    stale autoloaded build can never be tested by accident. altsearchpath=True (Windows dev builds
    only) lets the loader search PATH for the plugin's dependencies; it masks packaging bugs."""
    try:
        loaded = getattr(core, namespace)
    except AttributeError:
        loaded = None
    if loaded is not None:
        if _same_file(loaded.plugin_path, path):
            return
        raise vs.Error(f"{namespace} is already loaded from {loaded.plugin_path} (autoload?), not {path}: "
                       f"remove it from the plugin autoload directory or test that file")
    if altsearchpath:
        core.std.LoadPlugin(path, altsearchpath=True)
    else:
        core.std.LoadPlugin(path)


# ----------------------------------------------------------------------------
# md5 helpers
# ----------------------------------------------------------------------------
def frame_md5(planes: Sequence[np.ndarray]) -> str:
    """md5 over the Y, U, V plane bytes (rows only, stride padding excluded)."""
    h = hashlib.md5()
    for p in planes:
        h.update(np.ascontiguousarray(p).tobytes())
    return h.hexdigest()


def vsframe_md5(f: vs.VideoFrame) -> str:
    return frame_md5([np.asarray(f[p]) for p in range(f.format.num_planes)])


def y4m_md5s(path: str) -> list[str]:
    with Y4MFile(path) as y4m:
        return [frame_md5(y4m.planes(n)) for n in range(y4m.num_frames)]


def node_md5s(node: vs.VideoNode, order: Iterable[int] | None = None) -> dict[int, str]:
    """md5 of the requested frames (sequential by default)."""
    idx = range(node.num_frames) if order is None else order
    return {n: vsframe_md5(node.get_frame(n)) for n in idx}


def iter_y4m_planes(path: str) -> Iterator[list[np.ndarray]]:
    with Y4MFile(path) as y4m:
        for n in range(y4m.num_frames):
            yield y4m.planes(n)
