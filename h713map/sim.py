"""Simulator: a virtual projector and a virtual camera looking at planes.

World frame = projector frame, OpenCV convention: x right, y down, z forward
(metres). The projector sits at the origin. Pixel centres are at integer
coordinates everywhere (OpenCV convention), so projector pixel ``i`` covers
``[i - 0.5, i + 0.5)``.

The camera image for a projector frame is rendered by ray casting: every
camera sub-sample ray hits the nearest plane; the hit point is projected into
the projector and the projector frame is sampled there (if the point is not in
the projector's shadow). Radiance = albedo * (ambient + projector light *
cos(incidence) * distance falloff); the camera averages the sub-samples, blurs
mildly, adds noise and quantises to 8 bit. Geometry does not depend on the
projected frame, so it is traced once per rig ("light transport") and each
frame then costs one ``cv2.remap``.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import cv2
import numpy as np

from .surfaces import order_quad_indices

PROJ_SIZE = (1920, 1080)
CAM_SIZE = (1280, 720)


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _undistort_normalized(xd: np.ndarray, dist: np.ndarray, iters: int = 15) -> np.ndarray:
    """Invert OpenCV's (k1, k2, p1, p2, k3) model on normalised coordinates (fixed point)."""
    k1, k2, p1, p2, k3 = (list(np.ravel(dist)) + [0.0] * 5)[:5]
    x = xd.copy()
    for _ in range(iters):
        r2 = (x ** 2).sum(axis=1)
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x[:, 0] * x[:, 1] + p2 * (r2 + 2 * x[:, 0] ** 2)
        dy = p1 * (r2 + 2 * x[:, 1] ** 2) + 2 * p2 * x[:, 0] * x[:, 1]
        x = (xd - np.stack([dx, dy], axis=1)) / rad[:, None]
    return x


@dataclass
class Pinhole:
    """Pinhole device. ``R`` rotates device axes into world axes, ``C`` is the centre."""

    size: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    C: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def make(cls, size, f, dist=None, R=None, C=None, pp=None):
        w, h = size
        cx, cy = pp if pp is not None else ((w - 1) / 2.0, (h - 1) / 2.0)
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
        return cls(tuple(size), K,
                   np.zeros(5) if dist is None else np.asarray(dist, float),
                   np.eye(3) if R is None else np.asarray(R, float),
                   np.zeros(3) if C is None else np.asarray(C, float))

    def project(self, Xw: np.ndarray) -> np.ndarray:
        """World points (N,3) -> pixels (N,2), including lens distortion."""
        Xw = np.asarray(Xw, float).reshape(-1, 3)
        Xc = (Xw - self.C) @ self.R  # == R^T (X - C)
        pts, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return pts.reshape(-1, 2)

    def depth(self, Xw: np.ndarray) -> np.ndarray:
        return ((np.asarray(Xw, float).reshape(-1, 3) - self.C) @ self.R)[:, 2]

    def rays(self, pix: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit world ray directions (N,3)."""
        pix = np.asarray(pix, np.float64).reshape(-1, 2)
        Ki = np.linalg.inv(self.K)
        n = pix @ Ki[:2, :2].T + Ki[:2, 2]
        if np.any(self.dist):
            n = _undistort_normalized(n, self.dist)
        d = np.concatenate([n, np.ones((len(n), 1))], axis=1) @ self.R.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)


@dataclass
class Rect:
    """Planar rectangle: ``origin + a*e1 + b*e2`` for a, b in [0, 1]."""

    name: str
    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    albedo: tuple[float, float, float]  # BGR, 0..1
    texture: float = 0.0  # amplitude of a mild procedural albedo texture

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.e1, self.e2)
        return n / np.linalg.norm(n)

    @property
    def corners(self) -> np.ndarray:
        o, a, b = self.origin, self.e1, self.e2
        return np.array([o, o + a, o + a + b, o + b])

    def intersect(self, orig: np.ndarray, d: np.ndarray):
        """Ray parameters t (inf where missed) and local (a, b)."""
        n = np.cross(self.e1, self.e2)
        denom = d @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((self.origin - orig) @ n) / denom
        P = orig + t[:, None] * d
        rel = P - self.origin
        a = rel @ self.e1 / (self.e1 @ self.e1)
        b = rel @ self.e2 / (self.e2 @ self.e2)
        hit = (np.abs(denom) > 1e-12) & (t > 1e-6) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
        return np.where(hit, t, np.inf), a, b


def box_faces(center, size, R, albedo, texture=0.08, prefix="box") -> list[Rect]:
    """Six outward-facing rectangles of a cuboid (size = w, h, d along box x, y, z)."""
    c = np.asarray(center, float)
    hx, hy, hz = (np.asarray(size, float) / 2)
    X, Y, Z = R[:, 0], R[:, 1], R[:, 2]
    faces = []
    # (name, face centre offset, e1 dir, e2 dir) chosen so e1 x e2 points outward
    spec = [
        ("front", -hz * Z, X * 2 * hx, Y * 2 * hy, ),   # faces -z (towards the projector)
        ("back", hz * Z, -X * 2 * hx, Y * 2 * hy),
        ("left", -hx * X, -Z * 2 * hz, Y * 2 * hy),
        ("right", hx * X, Z * 2 * hz, Y * 2 * hy),
        ("top", -hy * Y, X * 2 * hx, -Z * 2 * hz),
        ("bottom", hy * Y, X * 2 * hx, Z * 2 * hz),
    ]
    for name, off, e1, e2 in spec:
        fc = c + off
        origin = fc - e1 / 2 - e2 / 2
        r = Rect(f"{prefix}-{name}", origin, e1, e2, albedo, texture)
        # make the normal (e1 x e2) point away from the box centre
        if r.normal @ (fc - c) < 0:
            r = Rect(r.name, origin + e2, e1, -e2, albedo, texture)
        faces.append(r)
    return faces


@dataclass
class Scene3D:
    rects: list[Rect]

    @classmethod
    def default(cls) -> "Scene3D":
        """A wall 2.2 m away and a box (2-3 faces visible) in front of it."""
        wall = Rect("wall", np.array([-1.8, -1.3, 2.2]), np.array([3.6, 0, 0]), np.array([0, 2.6, 0]),
                    (0.80, 0.84, 0.86), texture=0.04)
        R = rot_y(35) @ rot_x(22)
        box = box_faces(center=(0.08, 0.06, 1.65), size=(0.42, 0.36, 0.42), R=R,
                        albedo=(0.62, 0.68, 0.74), texture=0.10)
        return cls([wall] + box)

    def trace(self, orig: np.ndarray, d: np.ndarray):
        """Nearest hit for rays: (t, rect index or -1, a, b)."""
        n = len(d)
        best_t = np.full(n, np.inf)
        best_i = np.full(n, -1, np.int32)
        best_a = np.zeros(n)
        best_b = np.zeros(n)
        for i, r in enumerate(self.rects):
            t, a, b = r.intersect(orig, d)
            closer = t < best_t
            best_t = np.where(closer, t, best_t)
            best_i = np.where(closer, i, best_i)
            best_a = np.where(closer, a, best_a)
            best_b = np.where(closer, b, best_b)
        return best_t, best_i, best_a, best_b

    def face(self, name: str) -> Rect:
        return next(r for r in self.rects if r.name == name)


@dataclass
class Transport:
    """Precomputed geometry for a set of rays (camera sub-samples)."""

    shape: tuple[int, int]  # (rows, cols) of the sampled grid
    map_u: np.ndarray  # float32 projector x (or -10 where nothing to sample)
    map_v: np.ndarray
    lit: np.ndarray  # bool: surface hit, in projector frustum, not in projector shadow
    surface: np.ndarray  # int32 rect index, -1 = nothing
    albedo: np.ndarray  # float32 (rows, cols, 3)
    shade: np.ndarray  # float32 cos(incidence) * falloff, 0 where not lit


def _texture(a: np.ndarray, b: np.ndarray, amp: float) -> np.ndarray:
    if amp == 0:
        return np.ones_like(a)
    v = (np.sin(a * 37.0 + 1.3) * np.sin(b * 29.0 + 0.4) + 0.5 * np.sin((a + 2 * b) * 61.0))
    return 1.0 + amp * v / 1.5


class Rig:
    """Projector + camera + scene. ``render(frame)`` gives the camera image."""

    def __init__(self, name: str, projector: Pinhole, camera: Pinhole, scene: Scene3D,
                 ss: int = 2, ambient: float = 0.04, black_level: float = 0.008, gamma: float = 2.2,
                 proj_blur: float = 0.5, cam_blur: float = 0.5, gain: float = 230.0, noise: float = 1.5,
                 falloff_ref: float = 2.0):
        self.name = name
        self.projector = projector
        self.camera = camera
        self.scene = scene
        self.ss = ss
        self.ambient = ambient
        self.black_level = black_level
        self.gamma = gamma
        self.proj_blur = proj_blur
        self.cam_blur = cam_blur
        self.gain = gain
        self.noise = noise
        self.falloff_ref = falloff_ref
        self._transport: Transport | None = None
        self._gt: Transport | None = None

    # -- geometry ---------------------------------------------------------
    def _trace_pixels(self, pix: np.ndarray, shape) -> Transport:
        cam, proj, scene = self.camera, self.projector, self.scene
        d = cam.rays(pix)
        t, idx, a, b = scene.trace(cam.C, d)
        hit = idx >= 0
        P = cam.C + np.where(hit, t, 0)[:, None] * d
        # projector side: frustum + shadow test along the ray projector -> P
        dist_p = np.linalg.norm(P - proj.C, axis=1)
        dp = (P - proj.C) / np.maximum(dist_p, 1e-12)[:, None]
        tp, _, _, _ = scene.trace(proj.C, dp)
        unshadowed = tp >= dist_p * (1 - 1e-6) - 1e-6
        uv = proj.project(P)
        W, H = proj.size
        in_front = proj.depth(P) > 1e-6
        in_frustum = in_front & (uv[:, 0] >= -0.5) & (uv[:, 0] < W - 0.5) & (uv[:, 1] >= -0.5) & (uv[:, 1] < H - 0.5)
        lit = hit & unshadowed & in_frustum
        alb = np.zeros((len(d), 3))
        shade = np.zeros(len(d))
        for i, r in enumerate(scene.rects):
            m = idx == i
            if not m.any():
                continue
            alb[m] = np.asarray(r.albedo) * _texture(a[m], b[m], r.texture)[:, None]
            cos_i = np.abs(dp[m] @ r.normal)
            shade[m] = cos_i * (self.falloff_ref / dist_p[m]) ** 2
        shade = np.where(lit, shade, 0.0)
        mu = np.where(lit, uv[:, 0], -10.0).astype(np.float32)
        mv = np.where(lit, uv[:, 1], -10.0).astype(np.float32)
        return Transport(shape, mu.reshape(shape), mv.reshape(shape), lit.reshape(shape),
                         idx.reshape(shape), alb.reshape(shape + (3,)).astype(np.float32),
                         shade.reshape(shape).astype(np.float32))

    @property
    def transport(self) -> Transport:
        if self._transport is None:
            W, H = self.camera.size
            s = self.ss
            off = (np.arange(s) + 0.5) / s - 0.5
            xs = (np.arange(W)[:, None] + off[None, :]).reshape(-1)
            ys = (np.arange(H)[:, None] + off[None, :]).reshape(-1)
            gx, gy = np.meshgrid(xs, ys)
            pix = np.stack([gx.ravel(), gy.ravel()], axis=1)
            self._transport = self._trace_pixels(pix, (H * s, W * s))
        return self._transport

    @property
    def ground_truth(self) -> Transport:
        """Geometry of the camera pixel centres (the truth decoding is measured against)."""
        if self._gt is None:
            W, H = self.camera.size
            gx, gy = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
            self._gt = self._trace_pixels(np.stack([gx.ravel(), gy.ravel()], axis=1), (H, W))
        return self._gt

    def gt_lit(self, margin: int = 0) -> np.ndarray:
        """Camera pixels seeing a projector-lit surface; ``margin`` erodes away pixels near any
        change of surface or lit state (mixed pixels)."""
        gt = self.ground_truth
        if margin <= 0:
            return gt.lit.copy()
        lab = np.where(gt.lit, gt.surface, -1).astype(np.int32)
        k = 2 * margin + 1
        mx = cv2.dilate(lab.astype(np.float32), np.ones((k, k), np.uint8))
        mn = cv2.erode(lab.astype(np.float32), np.ones((k, k), np.uint8))
        return gt.lit & (mx == mn)

    def shadow_mask(self) -> np.ndarray:
        """Camera pixels on a surface inside the projector frustum but in the projector's shadow."""
        cam, proj = self.camera, self.projector
        gt = self.ground_truth
        W, H = cam.size
        gx, gy = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        d = cam.rays(np.stack([gx.ravel(), gy.ravel()], axis=1))
        t, idx, _, _ = self.scene.trace(cam.C, d)
        hit = idx >= 0
        P = cam.C + np.where(hit, t, 0)[:, None] * d
        uv = proj.project(P)
        Wp, Hp = proj.size
        inside = hit & (uv[:, 0] >= 0) & (uv[:, 0] <= Wp - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= Hp - 1)
        return inside.reshape(H, W) & ~gt.lit

    def projector_to_camera(self, uv: np.ndarray):
        """Projector pixels (N,2) -> camera pixels (N,2) and visibility (seen by the camera)."""
        proj, cam = self.projector, self.camera
        d = proj.rays(uv)
        t, idx, _, _ = self.scene.trace(proj.C, d)
        hit = idx >= 0
        P = proj.C + np.where(hit, t, 0)[:, None] * d
        dc = P - cam.C
        dist_c = np.linalg.norm(dc, axis=1)
        tc, _, _, _ = self.scene.trace(cam.C, dc / np.maximum(dist_c, 1e-12)[:, None])
        seen = hit & (tc >= dist_c * (1 - 1e-6) - 1e-6)
        xy = cam.project(P)
        W, H = cam.size
        seen &= (xy[:, 0] >= 0) & (xy[:, 0] <= W - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= H - 1)
        return xy, seen

    def visible_faces(self, prefix: str = "box") -> list[tuple[str, np.ndarray]]:
        """Box faces facing both the projector and the camera: (name, 3D corners ordered
        top-left, top-right, bottom-right, bottom-left as the projector sees them)."""
        out = []
        for r in self.scene.rects:
            if not r.name.startswith(prefix):
                continue
            ctr = r.corners.mean(axis=0)
            if r.normal @ (self.projector.C - ctr) <= 0 or r.normal @ (self.camera.C - ctr) <= 0:
                continue
            uv = self.projector.project(r.corners)
            out.append((r.name, r.corners[order_quad_indices(uv)]))
        return out

    # -- rendering --------------------------------------------------------
    def render(self, frame: np.ndarray, rng: np.random.Generator | None = None, noise: bool = True) -> np.ndarray:
        """Camera image (uint8 BGR, camera size) while the projector shows ``frame``
        (uint8 gray or BGR, projector size)."""
        tr = self.transport
        W, H = self.projector.size
        f = np.asarray(frame)
        if f.shape[:2] != (H, W):
            raise ValueError(f"projector frame must be {W}x{H}, got {f.shape[1]}x{f.shape[0]}")
        lin = (f.astype(np.float32) / 255.0) ** self.gamma
        lin = self.black_level + (1 - self.black_level) * lin
        if self.proj_blur > 0:
            lin = cv2.GaussianBlur(lin, (0, 0), self.proj_blur)
        # a gray frame is sampled once and spread over the colour channels (3x cheaper)
        light = cv2.remap(lin, tr.map_u, tr.map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        light = light[..., None] if light.ndim == 2 else light
        rad = tr.albedo * (self.ambient + tr.shade[..., None] * light)
        s = self.ss
        h, w = tr.shape[0] // s, tr.shape[1] // s
        img = rad.reshape(h, s, w, s, 3).mean(axis=(1, 3)) * self.gain
        if self.cam_blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.cam_blur)
        if noise and self.noise > 0:
            rng = rng or np.random.default_rng()
            img = img + rng.normal(0, self.noise, img.shape).astype(np.float32)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)


RIGS = ("coaxial", "offset")


def make_rig(name: str = "coaxial", scene: Scene3D | None = None, distortion: bool = True, **kw) -> Rig:
    """``coaxial``: camera 6 cm above the lens, parallel (baseline ~0).
    ``offset``: camera 30 cm to the right of the lens, toed in 5 degrees."""
    scene = scene or Scene3D.default()
    proj = Pinhole.make(PROJ_SIZE, f=2304.0)  # throw ratio 1.2
    dist = [-0.06, 0.015, 0.0, 0.0, 0.0] if distortion else None
    if name == "coaxial":
        cam = Pinhole.make(CAM_SIZE, f=1250.0, dist=dist, C=(0.0, -0.06, 0.0))
    elif name == "offset":
        cam = Pinhole.make(CAM_SIZE, f=1250.0, dist=dist, R=rot_y(-5.0), C=(0.30, -0.03, 0.0))
    else:
        raise ValueError(f"unknown rig {name!r}; choose one of {RIGS}")
    return Rig(name, proj, cam, scene, **kw)


@functools.lru_cache(maxsize=None)
def default_rig(name: str = "coaxial") -> Rig:
    """The standard rig, shared within a process: ray tracing it takes seconds and the
    rig holds no per-frame state (``render`` takes its own random generator)."""
    return make_rig(name)
