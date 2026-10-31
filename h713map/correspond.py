"""Camera <-> projector correspondence.

``Correspondence`` is the decoded camera->projector map (one projector (x, y) per
camera pixel plus a validity mask). From it:

* ``inverse_map`` builds the projector->camera lookup (scatter + hole filling),
* ``map_points`` / ``map_polygon`` transfer camera-space points/polygons to
  projector space robustly (valid pixels only, local robust affine fit, or
  ``median_point`` for the plain neighbourhood median).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Correspondence:
    proj_x: np.ndarray  # float32 (H, W) camera-sized; -1 where invalid
    proj_y: np.ndarray
    mask: np.ndarray  # bool (H, W)
    proj_size: tuple[int, int]  # (width, height) of the projector
    white: np.ndarray | None = None  # uint8 gray camera frame under full white
    black: np.ndarray | None = None
    refined: np.ndarray | None = None  # bool: phase-refined pixels

    @property
    def cam_size(self) -> tuple[int, int]:
        return (self.mask.shape[1], self.mask.shape[0])

    def save(self, path) -> None:
        extra = {}
        for k in ("white", "black", "refined"):
            v = getattr(self, k)
            if v is not None:
                extra[k] = v
        np.savez_compressed(path, version=1, proj_x=self.proj_x, proj_y=self.proj_y, mask=self.mask,
                            proj_size=np.asarray(self.proj_size, np.int32), **extra)

    @classmethod
    def load(cls, path) -> "Correspondence":
        with np.load(path) as z:
            return cls(z["proj_x"], z["proj_y"], z["mask"].astype(bool), tuple(int(v) for v in z["proj_size"]),
                       z["white"] if "white" in z else None, z["black"] if "black" in z else None,
                       z["refined"] if "refined" in z else None)

    def samples(self):
        """Valid pixels as arrays (cam_x, cam_y, proj_x, proj_y)."""
        vv, uu = np.nonzero(self.mask)
        return uu.astype(np.float32), vv.astype(np.float32), self.proj_x[vv, uu], self.proj_y[vv, uu]


@dataclass
class InverseMap:
    """Projector-sized lookup: camera (x, y) for every projector pixel, -1 where unknown."""

    cam_x: np.ndarray
    cam_y: np.ndarray
    mask: np.ndarray

    def lookup(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projector points (N,2) -> camera points (N,2) (bilinear on known pixels) and validity."""
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        m = self.mask.astype(np.float32)
        H, W = m.shape
        mx = pts[..., 0].reshape(-1, 1).astype(np.float32)
        my = pts[..., 1].reshape(-1, 1).astype(np.float32)
        w = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cx = cv2.remap(self.cam_x * m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cy = cv2.remap(self.cam_y * m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = (w > 0.99).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.stack([(cx / w).ravel(), (cy / w).ravel()], axis=1)
        return np.where(ok[:, None], out, -1), ok

    def warp_camera_image(self, cam_img: np.ndarray) -> np.ndarray:
        """Resample a camera image into projector space (what the camera saw, as the projector
        would draw it); unknown pixels are black."""
        out = cv2.remap(cam_img, self.cam_x, self.cam_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[~self.mask] = 0
        return out


def _normalized_fill(num_x, num_y, den, sigma):
    k = int(np.ceil(3 * sigma)) * 2 + 1
    gx = cv2.GaussianBlur(num_x, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    gy = cv2.GaussianBlur(num_y, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    gd = cv2.GaussianBlur(den, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)
    return gx, gy, gd


def inverse_map(corr: Correspondence, max_hole: float = 6.0, min_weight: float = 0.05) -> InverseMap:
    """Projector->camera lookup from the camera->projector samples.

    Every valid camera pixel is splatted (bilinear weights) into the projector grid; pixels
    that got samples take their weighted mean, empty ones are filled by normalised Gaussian
    convolution at growing scales (sigma 1, 2, 4 ...) while ``sigma <= max_hole / 2``.
    Holes wider than ``max_hole`` projector pixels (shadows, outside the camera view) stay
    unknown.
    """
    W, H = corr.proj_size
    u, v, x, y = corr.samples()
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    num_x = np.zeros(W * H, np.float64)
    num_y = np.zeros(W * H, np.float64)
    den = np.zeros(W * H, np.float64)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) & (w > 1e-6)
        idx = yi[ok] * W + xi[ok]
        den += np.bincount(idx, w[ok], W * H)
        num_x += np.bincount(idx, w[ok] * u[ok], W * H)
        num_y += np.bincount(idx, w[ok] * v[ok], W * H)
    num_x = num_x.reshape(H, W).astype(np.float32)
    num_y = num_y.reshape(H, W).astype(np.float32)
    den = den.reshape(H, W).astype(np.float32)
    known = den >= min_weight
    with np.errstate(invalid="ignore", divide="ignore"):
        cam_x = np.where(known, num_x / den, 0).astype(np.float32)
        cam_y = np.where(known, num_y / den, 0).astype(np.float32)
    sigma = 1.0
    while sigma <= max_hole / 2 + 1e-9:
        gx, gy, gd = _normalized_fill(num_x * known, num_y * known, den * known, sigma)
        # a filled pixel needs samples on more than one side: demand weight comparable to a
        # full neighbourhood, so a hole is not extrapolated far beyond the sample cloud
        fill = (~known) & (gd >= 0.25 * min(1.0, float(np.median(den[known])) if known.any() else 1.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            cam_x = np.where(fill, gx / gd, cam_x).astype(np.float32)
            cam_y = np.where(fill, gy / gd, cam_y).astype(np.float32)
        num_x = np.where(fill, cam_x * gd, num_x).astype(np.float32)
        num_y = np.where(fill, cam_y * gd, num_y).astype(np.float32)
        den = np.where(fill, gd, den).astype(np.float32)
        known |= fill
        sigma *= 2
    cam_x[~known] = -1
    cam_y[~known] = -1
    return InverseMap(cam_x, cam_y, known)


def _window(corr: Correspondence, pt, radius: int, region: np.ndarray | None):
    W, H = corr.cam_size
    cx, cy = float(pt[0]), float(pt[1])
    x0, x1 = max(0, int(np.floor(cx - radius))), min(W, int(np.ceil(cx + radius)) + 1)
    y0, y1 = max(0, int(np.floor(cy - radius))), min(H, int(np.ceil(cy + radius)) + 1)
    if x0 >= x1 or y0 >= y1:
        return [np.empty(0, np.float32)] * 4
    m = corr.mask[y0:y1, x0:x1]
    if region is not None:
        m = m & region[y0:y1, x0:x1]
    vv, uu = np.nonzero(m)
    uu = uu + x0
    vv = vv + y0
    near = (uu - cx) ** 2 + (vv - cy) ** 2 <= radius * radius
    uu, vv = uu[near], vv[near]
    return (uu.astype(np.float32), vv.astype(np.float32), corr.proj_x[vv, uu], corr.proj_y[vv, uu])


def median_point(corr: Correspondence, pt, radius: int = 3, region: np.ndarray | None = None):
    """Median projector coordinate of the valid camera pixels within ``radius`` of ``pt``
    (None if there are none). Robust, but biased where the neighbourhood is one-sided."""
    _, _, x, y = _window(corr, pt, radius, region)
    if len(x) == 0:
        return None
    return np.array([np.median(x), np.median(y)], np.float64)


def _robust_affine(u, v, x, y, iters: int = 3):
    A = np.stack([u, v, np.ones_like(u)], axis=1).astype(np.float64)
    T = np.stack([x, y], axis=1).astype(np.float64)
    keep = np.ones(len(u), bool)
    coef = None
    for _ in range(iters):
        if keep.sum() < 3:
            break
        coef, *_ = np.linalg.lstsq(A[keep], T[keep], rcond=None)
        res = np.linalg.norm(A @ coef - T, axis=1)
        mad = np.median(res[keep])
        new_keep = res <= max(1.5, 4.0 * 1.4826 * mad)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return coef


def map_points(corr: Correspondence, pts, radius: int = 6, region: np.ndarray | None = None,
               min_samples: int = 8, max_radius: int = 48):
    """Camera points (N,2) -> projector points (N,2) and ok flags.

    Fits ``proj = A * cam + b`` to the valid pixels (optionally restricted to ``region``)
    within ``radius`` of each point, rejecting outliers (pixels from another surface) by
    their residual, and evaluates it at the point. The radius doubles up to ``max_radius``
    until ``min_samples`` pixels are found.
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    out = np.full((len(pts), 2), -1.0)
    ok = np.zeros(len(pts), bool)
    for i, p in enumerate(pts):
        r = radius
        while True:
            u, v, x, y = _window(corr, p, r, region)
            if len(u) >= min_samples or r >= max_radius:
                break
            r = min(max_radius, r * 2)
        if len(u) < 3:
            continue
        coef = _robust_affine(u - p[0], v - p[1], x, y)
        if coef is None:
            continue
        out[i] = coef[2]
        ok[i] = True
    return out, ok


def polygon_mask(shape_hw, poly, inset: float = 0.0) -> np.ndarray:
    """Boolean mask of a polygon (pixel centres inside), eroded by ``inset`` pixels."""
    m = np.zeros(shape_hw, np.uint8)
    p = np.rint(np.asarray(poly, np.float64).reshape(-1, 2) * 16).astype(np.int32)
    cv2.fillPoly(m, [p], 255, lineType=cv2.LINE_8, shift=4)
    if inset > 0:
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        return dist > inset
    return m > 0


def map_polygon(corr: Correspondence, poly_cam, inset: float = 3.0, radius: int | None = None):
    """Camera-space polygon -> projector-space polygon.

    Each vertex is mapped with ``map_points`` using only valid pixels inside the polygon,
    at least ``inset`` pixels from its edges (no mixed pixels from a neighbouring surface),
    so a corner is extrapolated from its own face. Returns (N,2) projector points and ok flags.
    """
    poly_cam = np.asarray(poly_cam, np.float64).reshape(-1, 2)
    W, H = corr.cam_size
    region = polygon_mask((H, W), poly_cam, inset)
    r = radius or int(max(16, 6 * inset))
    return map_points(corr, poly_cam, radius=r, region=region, min_samples=30, max_radius=4 * r)
