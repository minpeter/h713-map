"""Automatic surface detection from a scan (``h713-map detect-surfaces``).

Two cues split the lit camera image into planar pieces:

* shading: faces at different angles to the projector reflect its white frame
  differently, so the log of (white - black) steps at a fold or a depth edge
  (works with any rig, also the camera right above the lens);
* parallax: with a baseline, the decoded projector coordinate jumps at a depth
  edge.

Pieces large enough become quads: polygon approximation of the outline, then
each side is refined by a line fit and the corners are the intersections of
adjacent sides. The quads are mapped to projector space with
``surface_from_camera``.
"""
from __future__ import annotations

import cv2
import numpy as np

from .correspond import Correspondence
from .surfaces import Content, Surface, order_quad, surface_from_camera


def edge_map(corr: Correspondence, shade_low: float = 0.06, shade_high: float = 0.15, jump: float = 6.0) -> np.ndarray:
    """Boolean camera-sized map of surface boundaries."""
    if corr.white is None or corr.black is None:
        raise ValueError("the scan carries no white/black frames")
    mask = corr.mask
    contrast = np.maximum(corr.white.astype(np.float32) - corr.black.astype(np.float32), 1.0)
    logc = cv2.GaussianBlur(np.log(contrast), (0, 0), 1.0)
    scale = 1000.0  # Canny wants integer gradients: log units * 1000 / 8 (Sobel 3x3 weight)
    dx = cv2.Sobel(logc * scale, cv2.CV_32F, 1, 0, ksize=3).round().clip(-32767, 32767).astype(np.int16)
    dy = cv2.Sobel(logc * scale, cv2.CV_32F, 0, 1, ksize=3).round().clip(-32767, 32767).astype(np.int16)
    shade = cv2.Canny(dx, dy, shade_low * scale * 8, shade_high * scale * 8, L2gradient=True) > 0
    # parallax: neighbouring valid pixels whose projector coordinates differ by more than `jump`
    px, py = corr.proj_x, corr.proj_y
    jumps = np.zeros_like(mask)
    for sl_a, sl_b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                       ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        both = mask[sl_a] & mask[sl_b]
        j = both & ((np.abs(px[sl_a] - px[sl_b]) > jump) | (np.abs(py[sl_a] - py[sl_b]) > jump))
        jumps[sl_a] |= j
        jumps[sl_b] |= j
    return shade | jumps


def _line_corners(contour: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Refine 4 approximate corners: fit a line to the contour points of each side (the
    middle 70 %) and intersect neighbouring lines."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    # walk the contour in the quad's direction (TL, TR, BR, BL)
    if np.sign(cv2.contourArea(pts.astype(np.float32), oriented=True)) != \
            np.sign(cv2.contourArea(quad.astype(np.float32), oriented=True)):
        pts = pts[::-1]
    idx = [int(np.argmin(np.linalg.norm(pts - q, axis=1))) for q in quad]
    lines = []
    n = len(pts)
    for k in range(4):
        a, b = idx[k], idx[(k + 1) % 4]
        seg = pts[np.arange(a, a + ((b - a) % n) + 1) % n]
        m = len(seg)
        seg = seg[int(m * 0.15):max(int(m * 0.85), int(m * 0.15) + 2)]
        if len(seg) < 2:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(seg.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for k in range(4):
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        s = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s[0] * d1)
    out = np.array(out)
    return out if np.all(np.linalg.norm(out - quad, axis=1) < 15) else quad


def detect_quads(corr: Correspondence, min_area: int = 1500, max_quads: int = 8, **edge_kw) -> list[np.ndarray]:
    """Camera-space quads (4x2, TL TR BR BL) of the planar pieces, largest first."""
    edges = edge_map(corr, **edge_kw)
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    free = (corr.mask & ~edges).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    quads = []
    for i in order:
        if stats[i, cv2.CC_STAT_AREA] < min_area or len(quads) >= max_quads:
            break
        comp = (lab == i).astype(np.uint8)
        comp = cv2.dilate(comp, np.ones((3, 3), np.uint8), iterations=2)  # back over the edge band
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        approx = None
        for eps in np.linspace(0.01, 0.1, 19):
            a = cv2.approxPolyDP(hull, eps * peri, True)
            if len(a) == 4:
                approx = a.reshape(4, 2).astype(np.float64)
                break
            if len(a) < 4:
                break
        if approx is None:
            continue
        # a planar piece fills its quad; an L-shaped or holed one does not
        if cv2.contourArea(c) < 0.85 * cv2.contourArea(approx.astype(np.float32)):
            continue
        quads.append(order_quad(_line_corners(c, order_quad(approx))))
    return quads


def detect_surfaces(corr: Correspondence, content: Content | None = None, prefix: str = "surface",
                    **kw) -> list[Surface]:
    out = []
    for k, q in enumerate(detect_quads(corr, **kw)):
        try:
            out.append(surface_from_camera(corr, q, f"{prefix}-{k + 1}", content or Content()))
        except ValueError:
            continue
    return out
