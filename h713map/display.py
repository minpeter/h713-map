"""Display backends behind one interface.

Frames are numpy uint8 arrays, H x W (gray) or H x W x 3 (BGR, OpenCV order).

* ``FramebufferDisplay`` writes into ``/dev/fb0`` (the projector's RGB plane).
* ``FileDisplay``   writes every shown frame as a PNG (tests, headless runs).
* ``PygameDisplay`` fullscreen SDL2 window (desktop, or a Wayland session).
  pygame is imported only when this backend is created.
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


class FramebufferDisplay(Display):
    """Linux framebuffer (``/dev/fb0``): the projector's RGB plane, no compositor needed.

    Geometry comes from sysfs (``virtual_size``, ``stride``, ``bits_per_pixel``); where the
    ``FBIOGET_VSCREENINFO`` ioctl answers (a real device), the visible size, the panning
    offset and the channel order are taken from it, else the order is B, G, R, X (the H713).
    There is no double buffering: every frame is converted straight into the mapping in one
    pass (``cv2.cvtColor`` BGR -> BGRX, alpha byte 255), so no per-frame allocation."""

    def __init__(self, device: str = "/dev/fb0", sysfs: str | os.PathLike | None = None, blank_on_close: bool = True):
        self.device = device
        sysdir = Path(sysfs) if sysfs is not None else Path("/sys/class/graphics") / Path(device).name
        vw, vh = (int(v) for v in (sysdir / "virtual_size").read_text().strip().split(","))
        self.stride = int((sysdir / "stride").read_text().strip())
        self.bpp = int((sysdir / "bits_per_pixel").read_text().strip())
        if self.bpp != 32:
            raise ValueError(f"{device}: {self.bpp} bits per pixel; only 32 is supported")
        self.fd = os.open(device, os.O_RDWR)
        w, h, xoff, yoff, rgb = vw, vh, 0, 0, False
        info = _fb_var_screeninfo(self.fd)
        if info is not None:
            w, h, xoff, yoff = info["xres"], info["yres"], info["xoffset"], info["yoffset"]
            rgb = info["red_offset"] < info["blue_offset"]  # R in the lowest byte: R, G, B, X
        if self.stride < (xoff + w) * 4 or (yoff + h) > vh:
            os.close(self.fd)
            raise ValueError(f"{device}: inconsistent geometry ({w}x{h}+{xoff}+{yoff}, virtual {vw}x{vh}, "
                             f"stride {self.stride})")
        self.size = (w, h)
        self.rgb_order = rgb
        self.blank_on_close = blank_on_close
        import mmap

        self._mm = mmap.mmap(self.fd, self.stride * vh, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        rows = np.frombuffer(self._mm, np.uint8).reshape(vh, self.stride)
        self._view = rows[yoff:yoff + h, xoff * 4:(xoff + w) * 4].reshape(h, w, 4)
        # direct conversion into the mapping when it is one contiguous block, else via a
        # preallocated buffer and one copy
        self._direct = self._view.flags.c_contiguous
        self._buf = None if self._direct else np.empty((h, w, 4), np.uint8)
        self._codes = {3: cv2.COLOR_BGR2RGBA if rgb else cv2.COLOR_BGR2BGRA, 2: cv2.COLOR_GRAY2BGRA}

    def show(self, frame):
        f = _check(frame, self.size)
        code = self._codes[f.ndim]
        if self._direct:
            out = cv2.cvtColor(f, code, dst=self._view)
            if out is not self._view and out.ctypes.data != self._view.ctypes.data:
                self._view[...] = out  # OpenCV declined the destination: copy once
        else:
            cv2.cvtColor(f, code, dst=self._buf)
            self._view[...] = self._buf

    def close(self):
        if self._mm is None:
            return
        if self.blank_on_close:
            self._view[...] = 0
        self._view = None
        try:
            self._mm.close()
        except BufferError:  # a caller still holds a view; the mapping goes with the last one
            pass
        self._mm = None
        os.close(self.fd)


def _fb_var_screeninfo(fd: int) -> dict | None:
    """``struct fb_var_screeninfo`` via ioctl, or None (not a framebuffer, e.g. a test file)."""
    import fcntl
    import struct

    FBIOGET_VSCREENINFO = 0x4600
    try:
        raw = fcntl.ioctl(fd, FBIOGET_VSCREENINFO, bytes(160))
    except OSError:
        return None
    v = struct.unpack_from("<20I", raw)
    keys = ("xres", "yres", "xres_virtual", "yres_virtual", "xoffset", "yoffset", "bits_per_pixel", "grayscale",
            "red_offset", "red_length", "red_msb", "green_offset", "green_length", "green_msb",
            "blue_offset", "blue_length", "blue_msb", "transp_offset", "transp_length", "transp_msb")
    return dict(zip(keys, v))


def set_fbcon(bind: bool, sysfs: str | os.PathLike = "/sys") -> list[str]:
    """Bind or unbind the framebuffer console (so it does not draw over the picture).
    Returns the vtcon entries changed."""
    changed = []
    for vt in sorted((Path(sysfs) / "class" / "vtconsole").glob("vtcon*")):
        try:
            if "frame buffer" not in (vt / "name").read_text():
                continue
            (vt / "bind").write_text("1\n" if bind else "0\n")
            changed.append(vt.name)
        except OSError:
            continue
    return changed


DISPLAYS = "auto | fb[:DEVICE] | pygame | window | file:DIR"


def default_display(env=os.environ, fb: str = "/dev/fb0") -> str:
    """``fb`` on the projector (a framebuffer and no Wayland session), else ``pygame``."""
    return "fb" if Path(fb).exists() and not env.get("WAYLAND_DISPLAY") else "pygame"


def open_display(spec: str, size=(1920, 1080), rig=None) -> Display:
    """``auto`` | ``fb`` / ``fb:/dev/fbN`` | ``pygame`` | ``window`` (pygame, not fullscreen) |
    ``file:DIR`` | ``sim`` (needs ``rig``)."""
    if spec == "auto":
        spec = default_display()
    if spec == "fb" or spec.startswith("fb:"):
        return FramebufferDisplay(spec[3:] or "/dev/fb0")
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
    raise ValueError(f"unknown display {spec!r}: {DISPLAYS}")
