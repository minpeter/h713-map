"""CPU compositor: ``compose(scene, t)`` -> projector frame (H x W x 3 uint8, BGR).

Every surface is a rows x cols mesh of control points (a quad is 2 x 2). Each mesh
cell maps its rectangle of the content image to the projector quadrilateral by a
homography (``cv2.getPerspectiveTransform``), so a quad is an exact perspective
warp and a mesh is piecewise perspective. The per-surface inverse map (projector
pixel -> content pixel), its bounding box and the feathered alpha mask depend
only on geometry, so ``Renderer`` computes them once; static layers are cached as
pictures, and a frame with video costs one ``cv2.remap`` and one blend per video
surface (plus a blend per static surface drawn above a video).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .surfaces import Content, Scene, Surface, parse_color


def grid_image(width: int, height: int, cells: int = 4, color=(255, 255, 255), line: float = 0.0) -> np.ndarray:
    """Test-grid content (BGR): lines at k/cells of the width/height for k = 0..cells (the
    border lines lie inside the image, flush with its edges), a dot in the top-left cell."""
    w, h = int(width), int(height)
    lw = int(round(line)) if line > 0 else max(2, int(round(min(w, h) / 150)))
    bgr = tuple(int(c) for c in reversed(parse_color(color)))
    img = np.zeros((h, w, 3), np.uint8)
    for k in range(cells + 1):
        x = int(round(k * w / cells - lw / 2))
        x = min(max(x, 0), w - lw)
        img[:, x:x + lw] = bgr
        y = int(round(k * h / cells - lw / 2))
        y = min(max(y, 0), h - lw)
        img[y:y + lw, :] = bgr
    r = max(2, int(min(w, h) / cells / 10))
    cv2.circle(img, (int(w / cells / 2), int(h / cells / 2)), r, bgr, -1, cv2.LINE_AA)
    return img


def content_size(surface: Surface) -> tuple[int, int]:
    """Native size for generated content: the length of the surface's outer edges in projector
    pixels (top/bottom rows for the width, left/right columns for the height)."""
    m = surface.control_points()
    seg = lambda line: float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    w = max(seg(m[0]), seg(m[-1]), 16)
    h = max(seg(m[:, 0]), seg(m[:, -1]), 16)
    return int(round(w)), int(round(h))


class _Static:
    def __init__(self, img):
        self.img = img

    def frame(self, t: float):
        return self.img

    def close(self):
        pass


class _Video:
    """Looping video; frame for time t = floor(t * fps) mod length. Playing forward reads
    on; when rendering falls behind, the late frames are grabbed and dropped (cheaper than a
    seek, which decodes from the previous keyframe); a seek only for a jump or a wrap."""

    MAX_SKIP = 12

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        ok, img = self.cap.read()
        if not ok:
            raise ValueError(f"no frames in video {path}")
        self.img, self.pos = img, 0
        self.dropped = 0

    def frame(self, t: float):
        idx = int(np.floor(t * self.fps))
        if self.count > 0:
            idx %= self.count
        if idx == self.pos:
            return self.img
        ahead = idx - self.pos
        if ahead < 0 or ahead > self.MAX_SKIP:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ahead = 1
        for _ in range(ahead - 1):
            self.cap.grab()
        self.dropped += ahead - 1
        ok, img = self.cap.read(self.img)
        if not ok:  # end of a stream without a (right) frame count: start over
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read(self.img)
            idx = 0
        if ok:
            self.img, self.pos = img, idx
        return self.img

    def close(self):
        self.cap.release()


class _Warp:
    """Geometry of one surface in the frame: fixed-point remap maps for its bounding box and
    the blend plan derived from the alpha mask, all precomputed once."""

    def __init__(self, x0: int, y0: int, map1: np.ndarray, map2: np.ndarray, alpha: np.ndarray):
        self.x0, self.y0 = x0, y0
        self.map1, self.map2 = map1, map2
        a = alpha.astype(np.float32)
        self.shape = a.shape
        eps = 1.0 / 512
        full = a >= 1.0 - eps
        part = (a > eps) & ~full
        # mostly opaque or empty pixels: copy the opaque ones, blend the rim by index;
        # mostly translucent (opacity < 1, wide feather): blend the whole box at once
        self.dense = part.sum() > 0.25 * a.size
        if self.dense:
            self.w_src = a
            self.w_dst = (1.0 - a).astype(np.float32)
        else:
            self.full = full.astype(np.uint8)  # mask for cv2.copyTo (SIMD; numpy's where= is ~100x slower)
            self.ey, self.ex = np.nonzero(part)
            self.ea = a[self.ey, self.ex][:, None]
        self.buf = np.empty(a.shape + (3,), np.uint8)

    def warp(self, img: np.ndarray) -> np.ndarray:
        """Content image -> bounding-box image (into a reused buffer)."""
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR, dst=self.buf,
                         borderMode=cv2.BORDER_REPLICATE)

    def blend(self, out: np.ndarray, src: np.ndarray) -> None:
        h, w = self.shape
        roi = out[self.y0:self.y0 + h, self.x0:self.x0 + w]
        if self.dense:
            roi[:] = cv2.blendLinear(roi, src, self.w_dst, self.w_src)
            return
        cv2.copyTo(src, self.full, roi)  # in place: roi is a row-strided view, which OpenCV writes into
        if len(self.ey):
            r = roi[self.ey, self.ex].astype(np.float32)
            roi[self.ey, self.ex] = (r + (src[self.ey, self.ex] - r) * self.ea + 0.5).astype(np.uint8)


def _cell_homographies(points: np.ndarray, cw: int, ch: int) -> np.ndarray:
    """Inverse homographies (projector -> content) for every mesh cell, shape (cells, 3, 3)."""
    rows, cols = points.shape[:2]
    # content outer edges (-0.5 .. size-0.5) land on the outline: border pixels are fully inside
    xs = np.linspace(-0.5, cw - 0.5, cols)
    ys = np.linspace(-0.5, ch - 0.5, rows)
    out = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            src = np.float32([[xs[c], ys[r]], [xs[c + 1], ys[r]], [xs[c + 1], ys[r + 1]], [xs[c], ys[r + 1]]])
            dst = np.float32([points[r, c], points[r, c + 1], points[r + 1, c + 1], points[r + 1, c]])
            out.append(cv2.getPerspectiveTransform(dst, src))
    return np.array(out)


def _signed_distance(px: np.ndarray, py: np.ndarray, poly: np.ndarray, chunk: int = 16384) -> np.ndarray:
    """Distance of pixel centres to a closed polygon's edges, positive inside (even-odd rule)."""
    a = np.asarray(poly, np.float64)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    ll = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    out = np.empty(len(px), np.float32)
    for s in range(0, len(px), chunk):
        x = np.asarray(px[s:s + chunk], np.float64)[:, None]
        y = np.asarray(py[s:s + chunk], np.float64)[:, None]
        apx, apy = x - a[:, 0], y - a[:, 1]
        t = np.clip((apx * ab[:, 0] + apy * ab[:, 1]) / ll, 0, 1)
        dist = np.hypot(apx - t * ab[:, 0], apy - t * ab[:, 1]).min(axis=1)
        crosses = ((a[:, 1] > y) != (b[:, 1] > y)) & \
            (x < a[:, 0] + (y - a[:, 1]) * ab[:, 0] / np.where(ab[:, 1] == 0, 1e-12, ab[:, 1]))
        inside = crosses.sum(axis=1) % 2 == 1
        out[s:s + chunk] = np.where(inside, dist, -dist)
    return out


def build_warp(surface: Surface, content_wh: tuple[int, int], frame_wh: tuple[int, int]) -> _Warp | None:
    W, H = frame_wh
    pts = surface.control_points()
    outline = surface.outline()
    x0 = max(0, int(np.floor(outline[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(outline[:, 1].min())) - 1)
    x1 = min(W, int(np.ceil(outline[:, 0].max())) + 2)
    y1 = min(H, int(np.ceil(outline[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = x1 - x0, y1 - y0
    off = np.array([x0, y0], np.float64)
    # alpha from the signed distance d to the outline (> 0 inside): exact in a band of two
    # pixels around the edge, distance transform deeper inside. alpha = (d + 0.5) / (feather + 1),
    # clipped: one pixel of antialiasing centred on the edge, plus the feather ramp inwards.
    sub = 16
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint((outline - off) * sub).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    # replicate: where the surface runs off the frame its border pixels are 1 and stay inside
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    d = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1] - 0.5
    k3 = np.ones((3, 3), np.uint8)
    band = (cv2.dilate(padded, k3, iterations=2) > 0) & (cv2.erode(padded, k3, iterations=2) == 0)
    by, bx = np.nonzero(band[1:-1, 1:-1])
    d[by, bx] = _signed_distance(bx + x0, by + y0, outline)
    d[(mask == 0) & ~band[1:-1, 1:-1]] = -1.0
    alpha = np.clip((d + 0.5) / (max(surface.feather, 0.0) + 1.0), 0, 1).astype(np.float32)
    alpha *= float(np.clip(surface.opacity, 0, 1))
    # cell labels (1-based) for the inverse map
    labels = np.zeros((h, w), np.uint16)
    rows, cols = pts.shape[:2]
    k = 0
    for r in range(rows - 1):
        for c in range(cols - 1):
            k += 1
            q = np.array([pts[r, c], pts[r, c + 1], pts[r + 1, c + 1], pts[r + 1, c]]) - off
            cv2.fillPoly(labels, [np.rint(q * sub).astype(np.int32)], k, cv2.LINE_8, shift=4)
    if rows * cols > 4:  # pixels of the antialiased rim that no cell claimed: nearest cell
        hole = (labels == 0) & (alpha > 0)
        if hole.any():
            grown = cv2.dilate(labels, np.ones((3, 3), np.uint8), iterations=2)
            labels[hole] = grown[hole]
    labels[(labels == 0) & (alpha > 0)] = 1
    alpha[labels == 0] = 0
    Hinv = _cell_homographies(pts, *content_wh)
    mx = np.full((h, w), -1e4, np.float32)
    my = np.full((h, w), -1e4, np.float32)
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(len(Hinv) + 2))
    for k in range(1, len(Hinv) + 1):  # one cell at a time: no (h, w, 3, 3) temporary
        idx = order[bounds[k]:bounds[k + 1]]
        if len(idx) == 0:
            continue
        py, px = np.divmod(idx, w)
        px = px + float(x0)
        py = py + float(y0)
        M = Hinv[k - 1]
        den = M[2, 0] * px + M[2, 1] * py + M[2, 2]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        mx.flat[idx] = (M[0, 0] * px + M[0, 1] * py + M[0, 2]) / den
        my.flat[idx] = (M[1, 0] * px + M[1, 1] * py + M[1, 2]) / den
    map1, map2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
    return _Warp(x0, y0, map1, map2, alpha)


TEST_PATTERN = Content("grid", color="#ffffff", cells=8)


def is_dynamic(surface: Surface) -> bool:
    """True when the surface's picture changes with time (video that is not replaced by the
    test pattern)."""
    return surface.content.kind == "video" and not surface.test_pattern


class Renderer:
    """Composes scenes, caching everything that does not change between frames.

    * content sources (decoded images, generated grids, open videos) and per-surface warps
      (remap maps + blend plan) are kept while a surface with the same geometry and content
      is in the scene;
    * the layers below the first video surface are baked into one cached base frame; a frame
      then costs a copy of the base plus, per surface from the first video one up, a remap
      (video; static layers above video keep their warped picture) and a blend.

    ``compose`` returns a read-only array owned by the renderer, valid until the next call.
    """

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir) if base_dir else None
        self._sources: dict = {}
        self._warps: dict = {}
        self._warped: dict = {}  # layer key -> warped picture of a static layer above video
        self._base = None
        self._base_key = None
        self._out = None

    def _path(self, p: str) -> str:
        pp = Path(p).expanduser()
        if not pp.is_absolute() and self.base_dir is not None:
            pp = self.base_dir / pp
        return str(pp)

    def _content_key(self, surface: Surface) -> tuple:
        c: Content = TEST_PATTERN if surface.test_pattern else surface.content
        if c.kind in ("grid", "color"):
            return (c.kind, c.color, c.cells, c.line, content_size(surface))
        path = self._path(c.path)
        if c.kind == "image":  # a replaced file (same name, new upload) is read again
            try:
                st = os.stat(path)
                return ("image", path, st.st_mtime_ns, st.st_size)
            except OSError:
                return ("image", path, None, None)
        return ("video", path)

    def _source(self, ckey: tuple):
        src = self._sources.get(ckey)
        if src is None:
            kind = ckey[0]
            if kind == "grid":
                src = _Static(grid_image(*ckey[4], cells=ckey[2], color=ckey[1], line=ckey[3]))
            elif kind == "color":
                src = _Static(np.full((2, 2, 3), tuple(reversed(parse_color(ckey[1]))), np.uint8))
            elif kind == "image":
                img = cv2.imread(ckey[1], cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"cannot read image {ckey[1]}")
                src = _Static(img)
            else:
                src = _Video(ckey[1])
            self._sources[ckey] = src
        return src

    def _layer(self, s: Surface, frame_wh, t: float, used: set):
        """(layer key, source, warp) for one surface; marks what it uses."""
        ckey = self._content_key(s)
        src = self._source(ckey)
        img = src.frame(t)
        ch, cw = img.shape[:2]
        geom = (tuple(map(tuple, s.control_points().reshape(-1, 2).round(4))), s.feather, s.opacity)
        wkey = (geom, (cw, ch), tuple(frame_wh))
        if wkey not in self._warps:
            self._warps[wkey] = build_warp(s, (cw, ch), frame_wh)
        lkey = (ckey, wkey)
        used.update((ckey, wkey, lkey))
        return lkey, img, self._warps[wkey]

    def is_static(self, scene: Scene) -> bool:
        """True when the frame never changes (no video shown, or blackout)."""
        return scene.blackout or not any(s.enabled and s.opacity > 0 and is_dynamic(s) for s in scene.surfaces)

    def compose(self, scene: Scene, t: float = 0.0) -> np.ndarray:
        W, H = scene.width, scene.height
        if scene.blackout:
            layers, bg = [], (0, 0, 0)
        else:
            layers = [s for s in scene.surfaces if s.enabled and s.opacity > 0]
            bg = tuple(reversed(parse_color(scene.background)))
        k = next((i for i, s in enumerate(layers) if is_dynamic(s)), len(layers))
        used: set = set()
        below = [self._layer(s, (W, H), t, used) for s in layers[:k]]
        base_key = (W, H, bg, tuple(lk for lk, _, _ in below))
        if base_key != self._base_key:
            base = np.empty((H, W, 3), np.uint8)
            base[:] = bg
            for _, img, warp in below:
                if warp is not None:
                    warp.blend(base, warp.warp(img))
            base.flags.writeable = False
            self._base, self._base_key = base, base_key
        result = self._base
        if k < len(layers):
            if self._out is None or self._out.shape != (H, W, 3):
                self._out = np.empty((H, W, 3), np.uint8)
            out = self._out
            out.flags.writeable = True
            np.copyto(out, self._base)
            for s in layers[k:]:
                lkey, img, warp = self._layer(s, (W, H), t, used)
                if warp is None:
                    continue
                if is_dynamic(s):
                    warped = warp.warp(img)
                else:
                    warped = self._warped.get(lkey)
                    if warped is None:
                        warped = self._warped[lkey] = warp.warp(img).copy()
                warp.blend(out, warped)
            out.flags.writeable = False
            result = out
        self._gc(used)
        return result

    def _gc(self, used: set) -> None:
        """Drop what the scene no longer uses (edited surfaces, replaced content)."""
        for k in [k for k in self._sources if k not in used]:
            self._sources.pop(k).close()
        for d in (self._warps, self._warped):
            for k in [k for k in d if k not in used]:
                del d[k]

    def close(self):
        for s in self._sources.values():
            s.close()
        self._sources.clear()
        self._warps.clear()
        self._warped.clear()
        self._base = self._base_key = self._out = None


def compose(scene: Scene, t: float = 0.0, renderer: Renderer | None = None) -> np.ndarray:
    """Render ``scene`` at time ``t`` (seconds) into a projector frame (uint8 BGR). With a
    ``renderer`` the result is its read-only buffer; without, a fresh writable array."""
    if renderer is not None:
        return renderer.compose(scene, t)
    r = Renderer()
    try:
        return r.compose(scene, t).copy()
    finally:
        r.close()
