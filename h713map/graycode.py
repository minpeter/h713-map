"""Structured light: Gray-code patterns (with inverses) and optional phase-shift refinement.

Sequence (``GrayCode.frames``):
  white, black,
  for every column bit, most significant first: pattern, inverse,
  for every row bit, most significant first: pattern, inverse,
  optional: ``phase_steps`` shifted cosines along x, then along y.

Decoding is incremental (``Decoder.feed`` one captured frame at a time) so a
device with 1 GiB of RAM never holds the whole stack. Projector coordinates
follow the OpenCV convention: projector pixel ``i`` has its centre at ``i``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import cv2
import numpy as np

from .correspond import Correspondence


@dataclass(frozen=True)
class Frame:
    kind: str  # "white" | "black" | "gray" | "phase"
    axis: str = ""  # "x" | "y"
    index: int = 0  # bit number (gray) or shift step (phase)
    inverted: bool = False

    @property
    def name(self) -> str:
        if self.kind in ("white", "black"):
            return self.kind
        if self.kind == "gray":
            return f"gray-{self.axis}{self.index}{'-inv' if self.inverted else ''}"
        return f"phase-{self.axis}{self.index}"


def to_gray(img: np.ndarray) -> np.ndarray:
    """Camera frame (gray or BGR, any dtype) -> float32 gray, 8-bit scale."""
    a = np.asarray(img)
    scale = 1.0 / 257.0 if a.dtype == np.uint16 else 1.0
    a = a.astype(np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.shape[2] == 3 else a[..., 0]
    return a * scale if scale != 1.0 else a


class GrayCode:
    def __init__(self, width: int = 1920, height: int = 1080, phase_period: int = 0, phase_steps: int = 8):
        if phase_period and phase_steps < 3:
            raise ValueError("phase shifting needs at least 3 steps")
        self.width = int(width)
        self.height = int(height)
        self.nbits_x = max(1, math.ceil(math.log2(self.width)))
        self.nbits_y = max(1, math.ceil(math.log2(self.height)))
        self.phase_period = int(phase_period)
        self.phase_steps = int(phase_steps) if phase_period else 0
        fr = [Frame("white"), Frame("black")]
        for axis, n in (("x", self.nbits_x), ("y", self.nbits_y)):
            for b in range(n - 1, -1, -1):
                fr += [Frame("gray", axis, b, False), Frame("gray", axis, b, True)]
        if self.phase_period:
            for axis in ("x", "y"):
                fr += [Frame("phase", axis, k) for k in range(self.phase_steps)]
        self.frames: list[Frame] = fr
        self._gx = np.arange(self.width) ^ (np.arange(self.width) >> 1)
        self._gy = np.arange(self.height) ^ (np.arange(self.height) >> 1)

    def __len__(self) -> int:
        return len(self.frames)

    def pattern(self, i: int) -> np.ndarray:
        """Pattern ``i`` as a uint8 gray image (height x width)."""
        f = self.frames[i]
        W, H = self.width, self.height
        if f.kind == "white":
            return np.full((H, W), 255, np.uint8)
        if f.kind == "black":
            return np.zeros((H, W), np.uint8)
        if f.kind == "gray":
            g = self._gx if f.axis == "x" else self._gy
            line = (((g >> f.index) & 1) ^ int(f.inverted)).astype(np.uint8) * 255
        else:
            n = W if f.axis == "x" else H
            ph = 2 * np.pi * np.arange(n) / self.phase_period - 2 * np.pi * f.index / self.phase_steps
            line = np.clip(np.rint(127.5 + 127.5 * np.cos(ph)), 0, 255).astype(np.uint8)
        if f.axis == "x":
            return np.ascontiguousarray(np.broadcast_to(line[None, :], (H, W)))
        return np.ascontiguousarray(np.broadcast_to(line[:, None], (H, W)))

    def patterns(self) -> Iterable[np.ndarray]:
        for i in range(len(self)):
            yield self.pattern(i)

    def decoder(self, **kw) -> "Decoder":
        return Decoder(self, **kw)

    def decode(self, images: Iterable[np.ndarray], **kw) -> Correspondence:
        dec = self.decoder(**kw)
        for img in images:
            dec.feed(img)
        return dec.result()


class Decoder:
    """Incremental decoder. Thresholds are in 8-bit camera levels.

    min_contrast:  white - black below this -> pixel not lit by the projector (shadow, outside).
    bit_margin:    |pattern - inverse| below ``bit_margin * contrast`` counts as an ambiguous bit.
    max_ambiguous: more ambiguous bits than this on one axis -> invalid. A camera pixel that
                   straddles one projector-pixel boundary legitimately has one ambiguous bit
                   per axis (Gray code: neighbours differ in one bit).
    min_modulation: phase refinement is used only where the cosine amplitude exceeds this
                   fraction of the contrast, and only where it agrees with the Gray code.
    support_radius/support_tol/min_support: outlier filter, see ``support_filter``.
    """

    def __init__(self, gc: GrayCode, min_contrast: float = 10.0, bit_margin: float = 0.08,
                 max_ambiguous: int = 2, min_modulation: float = 0.15,
                 support_radius: int = 2, support_tol: float = 4.0, min_support: int = 6):
        self.gc = gc
        self.min_contrast = min_contrast
        self.bit_margin = bit_margin
        self.max_ambiguous = max_ambiguous
        self.min_modulation = min_modulation
        self.support_radius = support_radius
        self.support_tol = support_tol
        self.min_support = min_support
        self._i = 0
        self._pending: np.ndarray | None = None
        self.white = self.black = None
        self._code = {}
        self._amb = {}
        self._prev = {}
        self._S = {}
        self._C = {}

    @property
    def done(self) -> bool:
        return self._i >= len(self.gc)

    def feed(self, img: np.ndarray) -> None:
        if self.done:
            raise RuntimeError("all frames already fed")
        f = self.gc.frames[self._i]
        self._i += 1
        g = to_gray(img)
        if f.kind == "white":
            self.white = g
            return
        if f.kind == "black":
            self.black = g
            shape = g.shape
            for ax in ("x", "y"):
                self._code[ax] = np.zeros(shape, np.int32)
                self._amb[ax] = np.zeros(shape, np.uint8)
                self._prev[ax] = np.zeros(shape, np.int32)
            self._contrast = self.white - self.black
            return
        if f.kind == "gray":
            if not f.inverted:
                self._pending = g
                return
            d = self._pending - g
            self._pending = None
            gbit = (d > 0).astype(np.int32)
            bbit = gbit ^ self._prev[f.axis]  # Gray -> binary, MSB first
            self._prev[f.axis] = bbit
            self._code[f.axis] |= bbit << f.index
            self._amb[f.axis] += (np.abs(d) < self.bit_margin * self._contrast).astype(np.uint8)
            return
        # phase step
        if f.axis not in self._S:
            self._S[f.axis] = np.zeros(g.shape, np.float32)
            self._C[f.axis] = np.zeros(g.shape, np.float32)
        delta = 2 * np.pi * f.index / self.gc.phase_steps
        self._S[f.axis] += g * np.float32(np.sin(delta))
        self._C[f.axis] += g * np.float32(np.cos(delta))

    def _refine(self, ax: str, coarse: np.ndarray, valid: np.ndarray):
        T = self.gc.phase_period
        S, C = self._S[ax], self._C[ax]
        phi = np.arctan2(S, C)  # = 2*pi*x/T (mod 2*pi)
        xw = (phi * (T / (2 * np.pi))) % T
        k = np.rint((coarse - xw) / T)
        fine = (k * T + xw).astype(np.float32)
        amp = 2.0 / self.gc.phase_steps * np.sqrt(S * S + C * C)
        # a full-scale cosine (0..255) has amplitude contrast/2 in the camera
        good = valid & (amp > self.min_modulation * 0.5 * self._contrast) & (np.abs(fine - coarse) <= 1.0)
        return np.where(good, fine, coarse), good

    def result(self) -> Correspondence:
        if not self.done:
            raise RuntimeError(f"decoder got {self._i} of {len(self.gc)} frames")
        gc = self.gc
        x = self._code["x"].astype(np.float32)
        y = self._code["y"].astype(np.float32)
        mask = ((self._contrast >= self.min_contrast)
                & (self._amb["x"] <= self.max_ambiguous) & (self._amb["y"] <= self.max_ambiguous)
                & (self._code["x"] < gc.width) & (self._code["y"] < gc.height))
        refined = np.zeros(mask.shape, bool)
        if gc.phase_period:
            x, gx = self._refine("x", x, mask)
            y, gy = self._refine("y", y, mask)
            refined = gx & gy
        if self.min_support > 0:
            mask &= support_filter(x, y, mask, self.support_radius, self.support_tol, self.min_support)
        x = np.where(mask, x, np.float32(-1))
        y = np.where(mask, y, np.float32(-1))
        return Correspondence(proj_x=x.astype(np.float32), proj_y=y.astype(np.float32), mask=mask,
                              proj_size=(gc.width, gc.height),
                              white=np.clip(self.white, 0, 255).astype(np.uint8),
                              black=np.clip(self.black, 0, 255).astype(np.uint8),
                              refined=refined & mask)


def support_filter(x: np.ndarray, y: np.ndarray, mask: np.ndarray, radius: int = 2, tol: float = 4.0,
                   min_support: int = 6) -> np.ndarray:
    """Keep valid pixels that agree with at least ``min_support`` valid neighbours in a
    (2r+1)^2 window: |p - p_n| <= tol * chebyshev distance (projector px per camera px)."""
    H, W = mask.shape
    r = radius
    pad = lambda a, v: np.pad(a, r, constant_values=v)
    xp, yp, mp = pad(x, 0), pad(y, 0), pad(mask, False)
    count = np.zeros((H, W), np.int16)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            lim = tol * max(abs(dx), abs(dy))
            sl = (slice(r + dy, r + dy + H), slice(r + dx, r + dx + W))
            ok = mp[sl] & (np.abs(xp[sl] - x) <= lim) & (np.abs(yp[sl] - y) <= lim)
            count += ok
    return mask & (count >= min_support)


def scan(gc: GrayCode, show: Callable[[np.ndarray], None], capture: Callable[[], np.ndarray],
         progress: Callable[[int, int, Frame], None] | None = None, **decoder_kw) -> Correspondence:
    """Project every pattern with ``show``, grab a camera frame with ``capture`` and decode."""
    dec = gc.decoder(**decoder_kw)
    for i in range(len(gc)):
        show(gc.pattern(i))
        dec.feed(capture())
        if progress:
            progress(i + 1, len(gc), gc.frames[i])
    return dec.result()
