"""Display backends behind one interface.

Frames are numpy uint8 arrays, H x W (gray) or H x W x 3 (BGR, OpenCV order).

* ``FileDisplay``   writes every shown frame as a PNG (tests, headless runs).
* ``PygameDisplay`` fullscreen SDL2 window; under cage on the projector SDL uses
  Wayland. pygame is imported only when this backend is created.
* ``SimDisplay``    hands frames to a ``sim.Rig`` (the virtual projector).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


class Display:
    size: tuple[int, int]  # (width, height)

    def show(self, frame: np.ndarray) -> None:
        raise NotImplementedError

    def poll(self) -> bool:
        """Handle window events; False once the user asked to quit."""
        return True

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check(frame: np.ndarray, size) -> np.ndarray:
    f = np.asarray(frame)
    if f.dtype != np.uint8 or f.ndim not in (2, 3) or (f.ndim == 3 and f.shape[2] != 3):
        raise ValueError("frame must be uint8 H x W or H x W x 3")
    if (f.shape[1], f.shape[0]) != tuple(size):
        f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA)
    return f


class FileDisplay(Display):
    def __init__(self, outdir, size=(1920, 1080), pattern: str = "frame_{:05d}.png"):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.size = tuple(size)
        self.pattern = pattern
        self.count = 0
        self.last: np.ndarray | None = None

    def show(self, frame):
        f = _check(frame, self.size)
        path = self.outdir / self.pattern.format(self.count)
        if not cv2.imwrite(str(path), f):
            raise OSError(f"cannot write {path}")
        self.count += 1
        self.last = f


class SimDisplay(Display):
    """The simulator's projector: ``rig.render`` sees the last shown frame."""

    def __init__(self, rig):
        self.rig = rig
        self.size = tuple(rig.projector.size)
        self.frame = np.zeros((self.size[1], self.size[0]), np.uint8)

    def show(self, frame):
        self.frame = _check(frame, self.size)


class PygameDisplay(Display):
    """Fullscreen window. Under cage (``WAYLAND_DISPLAY`` set) SDL is told to use Wayland;
    ``size=None`` takes the output's size. Esc or q quits (``poll`` returns False)."""

    def __init__(self, size=None, fullscreen: bool = True, display_index: int = 0, title: str = "h713-map"):
        if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("SDL_VIDEODRIVER"):
            os.environ["SDL_VIDEODRIVER"] = "wayland"
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame  # only here: the rest of the package must work without it

        self.pg = pygame
        pygame.display.init()
        flags = pygame.FULLSCREEN if fullscreen else 0
        req = (0, 0) if (fullscreen and size is None) else tuple(size or (1920, 1080))
        self.screen = pygame.display.set_mode(req, flags, display=display_index)
        pygame.display.set_caption(title)
        pygame.mouse.set_visible(False)
        self.size = self.screen.get_size()
        self._open = True

    def show(self, frame):
        f = _check(frame, self.size)
        rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB if f.ndim == 2 else cv2.COLOR_BGR2RGB)
        surf = self.pg.image.frombuffer(rgb, self.size, "RGB")
        self.screen.blit(surf, (0, 0))
        self.pg.display.flip()
        self.poll()

    def poll(self) -> bool:
        pg = self.pg
        for ev in pg.event.get():
            if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key in (pg.K_ESCAPE, pg.K_q)):
                self._open = False
        return self._open

    def close(self):
        if self._open is not None:
            self.pg.display.quit()
            self._open = None


def open_display(spec: str, size=(1920, 1080), rig=None) -> Display:
    """``pygame`` | ``window`` (pygame, not fullscreen) | ``file:DIR`` | ``sim`` (needs ``rig``)."""
    if spec == "pygame":
        return PygameDisplay(None)
    if spec == "window":
        return PygameDisplay(size, fullscreen=False)
    if spec.startswith("file:"):
        return FileDisplay(spec[5:], size)
    if spec == "sim":
        if rig is None:
            raise ValueError("display 'sim' needs a simulated rig")
        return SimDisplay(rig)
    raise ValueError(f"unknown display {spec!r}: pygame | window | file:DIR | sim")
