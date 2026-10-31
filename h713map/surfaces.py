"""Scene model: surfaces (quads or NxM meshes in projector pixels) with content; JSON I/O.

Corner order everywhere: top-left, top-right, bottom-right, bottom-left of the
content (clockwise on screen). A mesh is ``rows x cols`` control points, row
major; its outer corners play the role of the quad's corners.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .correspond import Correspondence, map_points, polygon_mask

SCENE_VERSION = 1
CONTENT_KINDS = ("color", "grid", "image", "video")


def parse_color(s) -> tuple[int, int, int]:
    """'#rrggbb' / 'rrggbb' / (r, g, b) -> (r, g, b)."""
    if isinstance(s, (list, tuple)):
        r, g, b = (int(v) for v in s)
        return (r, g, b)
    h = str(s).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"bad colour {s!r}; use #rrggbb")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def format_color(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


@dataclass
class Content:
    kind: str = "grid"
    color: str = "#ffffff"  # solid colour, or the line colour of a grid
    path: str | None = None  # image/video file (relative paths: relative to the scene file)
    cells: int = 4  # grid: cells per side
    line: float = 0.0  # grid: line width in content pixels (0 = automatic)

    def __post_init__(self):
        if self.kind not in CONTENT_KINDS:
            raise ValueError(f"content kind {self.kind!r} not in {CONTENT_KINDS}")
        if self.kind in ("image", "video") and not self.path:
            raise ValueError(f"{self.kind} content needs a path")
        if self.path is not None and not isinstance(self.path, str):
            raise ValueError("content path must be a string")
        self.color = format_color(parse_color(self.color))
        self.cells = int(self.cells)
        self.line = float(self.line)
        if not 1 <= self.cells <= 256 or not 0 <= self.line <= 1000:
            raise ValueError("grid cells must be 1..256 and line 0..1000")

    @classmethod
    def parse(cls, spec: str) -> "Content":
        """CLI form: ``grid``, ``grid:8``, ``color:#ff8800``, ``image:PATH``, ``video:PATH``."""
        kind, _, arg = spec.partition(":")
        if kind == "grid":
            return cls("grid", cells=int(arg) if arg else 4)
        if kind == "color":
            return cls("color", color=arg or "#ffffff")
        if kind in ("image", "video"):
            return cls(kind, path=arg)
        raise ValueError(f"bad content {spec!r}: grid[:N] | color:#rrggbb | image:PATH | video:PATH")


@dataclass
class Surface:
    name: str
    corners: list  # 4 x [x, y], projector pixels
    content: Content = field(default_factory=Content)
    mesh: list | None = None  # rows x cols x [x, y], projector pixels; overrides corners
    opacity: float = 1.0
    feather: float = 2.0  # soft edge width in projector pixels (0 = antialiased hard edge)
    enabled: bool = True
    test_pattern: bool = False  # show an alignment grid instead of the content

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 64:
            raise ValueError(f"bad surface name {self.name!r}")
        c = np.asarray(self.corners, float)
        if c.shape != (4, 2) or not np.isfinite(c).all():
            raise ValueError(f"surface {self.name!r}: corners must be 4 x [x, y]")
        self.corners = c.tolist()
        if self.mesh is not None:
            m = np.asarray(self.mesh, float)
            if m.ndim != 3 or m.shape[2] != 2 or m.shape[0] < 2 or m.shape[1] < 2 or not np.isfinite(m).all():
                raise ValueError(f"surface {self.name!r}: mesh must be rows x cols x [x, y], rows, cols >= 2")
            if m.shape[0] * m.shape[1] > 64 * 64:
                raise ValueError(f"surface {self.name!r}: mesh larger than 64 x 64")
            self.mesh = m.tolist()
            self.corners = [m[0, 0].tolist(), m[0, -1].tolist(), m[-1, -1].tolist(), m[-1, 0].tolist()]
        if not (np.isfinite(float(self.opacity)) and np.isfinite(float(self.feather))):
            raise ValueError(f"surface {self.name!r}: opacity and feather must be numbers")
        self.opacity = float(np.clip(float(self.opacity), 0.0, 1.0))
        self.feather = float(np.clip(float(self.feather), 0.0, 500.0))
        self.enabled = bool(self.enabled)
        self.test_pattern = bool(self.test_pattern)

    def control_points(self) -> np.ndarray:
        """rows x cols x 2 control points (a quad is a 2 x 2 mesh)."""
        if self.mesh is not None:
            return np.asarray(self.mesh, np.float64)
        c = np.asarray(self.corners, np.float64)
        return np.array([[c[0], c[1]], [c[3], c[2]]])

    def to_mesh(self, rows: int, cols: int) -> "Surface":
        """Perspective-correct subdivision of the outer corners into a rows x cols mesh (a 2 x 2
        mesh is a quad again). Interior points of an existing mesh are reset."""
        if rows < 2 or cols < 2:
            raise ValueError("a mesh needs at least 2 x 2 points")
        if (rows, cols) == (2, 2):
            return replace(self, mesh=None)
        return replace(self, mesh=subdivide_quad(self.corners, rows, cols).tolist())

    def outline(self) -> np.ndarray:
        """Outer boundary polygon (projector pixels)."""
        m = self.control_points()
        return np.concatenate([m[0, :], m[1:, -1], m[-1, -2::-1], m[-2:0:-1, 0]])


def unit_square_homography(quad) -> np.ndarray:
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(np.asarray(quad).reshape(4, 2)))


def subdivide_quad(quad, rows: int, cols: int) -> np.ndarray:
    """rows x cols x 2 grid inside a quad, spaced as a plane seen in perspective."""
    H = unit_square_homography(quad)
    s, t = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    pts = cv2.perspectiveTransform(np.stack([s, t], -1).reshape(-1, 1, 2), H)
    return pts.reshape(rows, cols, 2).astype(np.float64)


def order_quad_indices(pts) -> np.ndarray:
    """Indices ordering 4 image points top-left, top-right, bottom-right, bottom-left
    (clockwise on screen, y down), starting at the point with the smallest x + y."""
    pts = np.asarray(pts, float).reshape(4, 2)
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))  # increasing = clockwise
    start = int(np.argmin(pts[order].sum(axis=1)))
    return np.roll(order, -start)


def order_quad(pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(4, 2)
    return pts[order_quad_indices(pts)]


@dataclass
class Scene:
    width: int = 1920
    height: int = 1080
    background: str = "#000000"
    surfaces: list[Surface] = field(default_factory=list)
    blackout: bool = False  # everything black (the surfaces are kept)

    def __post_init__(self):
        self.width, self.height = int(self.width), int(self.height)
        if not (16 <= self.width <= 8192 and 16 <= self.height <= 8192):
            raise ValueError(f"bad scene size {self.width}x{self.height}")
        self.background = format_color(parse_color(self.background))
        self.blackout = bool(self.blackout)
        names = [s.name for s in self.surfaces]
        if len(set(names)) != len(names):
            raise ValueError("surface names must be unique")

    def surface(self, name: str) -> Surface:
        for s in self.surfaces:
            if s.name == name:
                return s
        raise KeyError(name)

    def add(self, surface: Surface, replace: bool = True) -> None:
        for i, s in enumerate(self.surfaces):
            if s.name == surface.name:
                if not replace:
                    raise ValueError(f"surface {surface.name!r} exists")
                self.surfaces[i] = surface
                return
        self.surfaces.append(surface)

    def remove(self, name: str) -> None:
        self.surfaces = [s for s in self.surfaces if s.name != name]

    def to_dict(self) -> dict:
        d = {"version": SCENE_VERSION, "width": self.width, "height": self.height,
             "background": self.background, "blackout": self.blackout, "surfaces": []}
        for s in self.surfaces:
            sd = asdict(s)
            if sd["mesh"] is None:
                del sd["mesh"]
            sd["content"] = {k: v for k, v in sd["content"].items() if v is not None}
            d["surfaces"].append(sd)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        """Build and validate a scene; any malformed input raises ValueError."""
        if not isinstance(d, dict):
            raise ValueError("a scene is a JSON object")
        v = d.get("version", SCENE_VERSION)
        if not isinstance(v, int) or v > SCENE_VERSION:
            raise ValueError(f"scene version {v!r} is not supported (this program writes {SCENE_VERSION})")
        try:
            surfaces = []
            for sd in d.get("surfaces", []):
                sd = dict(sd)
                sd["content"] = Content(**sd.get("content", {}))
                surfaces.append(Surface(**sd))
            return cls(d.get("width", 1920), d.get("height", 1080), d.get("background", "#000000"), surfaces,
                       d.get("blackout", False))
        except (TypeError, KeyError, AttributeError) as e:
            raise ValueError(f"bad scene: {e}") from None

    def save(self, path) -> None:
        """Write atomically (temporary file in the same directory, fsync, rename): a reader
        such as ``run`` sees the old file or the new one, never a partial one."""
        p = Path(path)
        data = (json.dumps(self.to_dict(), indent=2) + "\n").encode()
        fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", dir=p.parent or ".")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
            os.replace(tmp, p)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path) -> "Scene":
        try:
            d = json.loads(Path(path).read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: {e}") from None
        return cls.from_dict(d)


def surface_from_camera(corr: Correspondence, cam_corners, name: str, content: Content | None = None,
                        mesh: tuple[int, int] | None = None, inset: float = 3.0, **kw) -> Surface:
    """Surface whose corners (and mesh points) come from a camera-space quad.

    Each point is mapped camera->projector with a local robust fit over valid pixels inside
    the camera quad (``inset`` pixels away from its edges, so neighbouring surfaces do not
    leak in). With ``mesh=(rows, cols)`` the control points are spread over the camera quad
    perspective-correctly and mapped one by one, so a curved or bent surface is followed.
    """
    cam_corners = np.asarray(cam_corners, np.float64).reshape(4, 2)
    W, H = corr.cam_size
    region = polygon_mask((H, W), cam_corners, inset)
    r = int(max(16, 6 * inset))
    rows, cols = mesh if mesh else (2, 2)
    cam_pts = subdivide_quad(cam_corners, rows, cols).reshape(-1, 2)
    proj, ok = map_points(corr, cam_pts, radius=r, region=region, min_samples=30, max_radius=4 * r)
    if not ok.all():
        bad = cam_pts[~ok].round(1).tolist()
        raise ValueError(f"surface {name!r}: no valid camera pixels near {bad} (shadow, or outside the scan)")
    proj = proj.reshape(rows, cols, 2)
    corners = [proj[0, 0], proj[0, -1], proj[-1, -1], proj[-1, 0]]
    return Surface(name, np.asarray(corners).tolist(), content or Content(),
                   proj.tolist() if mesh else None, **kw)
