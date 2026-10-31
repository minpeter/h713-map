"""Cameras: ``V4L2Camera`` (USB UVC through OpenCV's V4L2 backend) and ``SimCamera``.

``capture(average=n)`` returns a float32 BGR frame averaged over ``n`` grabs; the
structured-light scan wants a camera whose exposure, white balance, gain and
focus do not move between patterns, so ``V4L2Camera.lock`` switches every
automatic control off (through OpenCV and, when installed, ``v4l2-ctl``, whose
control names differ between kernel versions - the ones the device lists win).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time

import cv2
import numpy as np


class Camera:
    size: tuple[int, int]

    def grab(self) -> np.ndarray:
        """One frame, uint8 BGR."""
        raise NotImplementedError

    def capture(self, average: int = 1) -> np.ndarray:
        """Mean of ``average`` frames as float32 BGR (less noise for decoding)."""
        acc = None
        for _ in range(max(1, average)):
            f = self.grab().astype(np.float32)
            acc = f if acc is None else acc + f
        return acc / max(1, average)

    def flush(self) -> None:
        """Drop frames that were already queued (taken before the pattern changed)."""

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SimCamera(Camera):
    """Camera of a ``sim.Rig``; sees whatever the ``SimDisplay`` shows."""

    def __init__(self, rig, display, seed: int | None = 0, noise: bool = True):
        self.rig = rig
        self.display = display
        self.size = tuple(rig.camera.size)
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def grab(self):
        return self.rig.render(self.display.frame, self.rng, noise=self.noise)


# V4L2 control names: newer kernels first, older aliases after
_CTRL_ALIASES = {
    "auto_exposure": ("auto_exposure", "exposure_auto"),
    "exposure": ("exposure_time_absolute", "exposure_absolute"),
    "awb": ("white_balance_automatic", "white_balance_temperature_auto"),
    "wb": ("white_balance_temperature",),
    "autofocus": ("focus_automatic_continuous", "focus_auto"),
    "focus": ("focus_absolute",),
    "gain": ("gain",),
    "exposure_priority": ("exposure_dynamic_framerate", "exposure_auto_priority"),
    "backlight": ("backlight_compensation",),
}


def list_v4l2_controls(device: str) -> dict[str, int]:
    """Control name -> current value from ``v4l2-ctl --list-ctrls`` ({} without the tool)."""
    if not shutil.which("v4l2-ctl"):
        return {}
    try:
        out = subprocess.run(["v4l2-ctl", "-d", device, "--list-ctrls"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_v4l2_controls(out)


def parse_v4l2_controls(text: str) -> dict[str, int]:
    """Parse ``v4l2-ctl --list-ctrls`` output into control name -> value."""
    ctrls = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-f]+\s+\(\w+\)\s*:.*?\bvalue=(-?\d+)", line)
        if m:
            ctrls[m.group(1)] = int(m.group(2))
    return ctrls


class V4L2Camera(Camera):
    def __init__(self, device: int | str = 0, width: int = 1280, height: int = 720, fourcc: str = "MJPG",
                 fps: int = 30, buffers_to_flush: int = 4):
        self.device = f"/dev/video{device}" if isinstance(device, int) or str(device).isdigit() else str(device)
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise OSError(f"cannot open camera {self.device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.buffers_to_flush = buffers_to_flush
        ok, f = self.cap.read()
        if not ok:
            raise OSError(f"camera {self.device} gives no frames")
        self.size = (f.shape[1], f.shape[0])
        self.log: list[str] = []

    def grab(self):
        ok, f = self.cap.read()
        if not ok:
            raise OSError(f"camera {self.device}: read failed")
        return f

    def flush(self):
        for _ in range(self.buffers_to_flush):
            self.cap.grab()

    def _v4l2_set(self, **wanted) -> None:
        """Set controls by logical name with ``v4l2-ctl``, using the names this device has."""
        have = list_v4l2_controls(self.device)
        if not have:
            return
        sets = []
        for logical, value in wanted.items():
            for name in _CTRL_ALIASES[logical]:
                if name in have:
                    sets.append(f"{name}={int(value)}")
                    break
        if sets:
            r = subprocess.run(["v4l2-ctl", "-d", self.device, "--set-ctrl=" + ",".join(sets)],
                               capture_output=True, text=True)
            self.log.append(f"v4l2-ctl {','.join(sets)}: {'ok' if r.returncode == 0 else r.stderr.strip()}")

    def controls(self) -> dict[str, int]:
        return list_v4l2_controls(self.device)

    def lock(self, exposure: float | None = None, gain: float | None = None, wb: int | None = None,
             focus: int | None = None) -> dict:
        """Switch auto exposure / white balance / focus off. ``None`` keeps the value the
        automatic control had reached (read back first), so: point the camera at the lit
        scene, let it settle, then lock. Returns the values in force afterwards."""
        cur = self.controls()

        def current(logical, cv_prop):
            for n in _CTRL_ALIASES[logical]:
                if n in cur:
                    return cur[n]
            v = self.cap.get(cv_prop)
            return None if v in (-1, 0) and logical != "gain" else v

        exposure = exposure if exposure is not None else current("exposure", cv2.CAP_PROP_EXPOSURE)
        gain = gain if gain is not None else current("gain", cv2.CAP_PROP_GAIN)
        wb = wb if wb is not None else current("wb", cv2.CAP_PROP_WB_TEMPERATURE)
        focus = focus if focus is not None else current("focus", cv2.CAP_PROP_FOCUS)
        # OpenCV's V4L2 backend: CAP_PROP_AUTO_EXPOSURE 1 = manual, 3 = aperture priority
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        for prop, v in ((cv2.CAP_PROP_EXPOSURE, exposure), (cv2.CAP_PROP_GAIN, gain),
                        (cv2.CAP_PROP_WB_TEMPERATURE, wb), (cv2.CAP_PROP_FOCUS, focus)):
            if v is not None:
                self.cap.set(prop, float(v))
        wanted = {"auto_exposure": 1, "awb": 0, "autofocus": 0, "exposure_priority": 0, "backlight": 0}
        for k, v in (("exposure", exposure), ("gain", gain), ("wb", wb), ("focus", focus)):
            if v is not None:
                wanted[k] = v
        self._v4l2_set(**wanted)
        return {"exposure": exposure, "gain": gain, "wb": wb, "focus": focus}

    def unlock(self) -> None:
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self._v4l2_set(auto_exposure=3, awb=1, autofocus=1)

    def close(self):
        self.cap.release()


def auto_lock(camera: V4L2Camera, show, white_frame: np.ndarray, settle: float = 3.0,
              max_level: float = 235.0, steps: int = 6) -> dict:
    """Exposure lock for a scan: let the automatic exposure settle on the projected white
    frame, lock it, then lower the exposure until the brightest 0.5 % of pixels sit below
    ``max_level`` (clipped white makes white/black contrast and bit decisions meaningless)."""
    camera.unlock()
    show(white_frame)
    t_end = time.monotonic() + settle
    while time.monotonic() < t_end:
        camera.grab()
    vals = camera.lock()
    exp = vals.get("exposure")
    for _ in range(steps):
        camera.flush()
        g = cv2.cvtColor(camera.grab(), cv2.COLOR_BGR2GRAY)
        if np.percentile(g, 99.5) < max_level or not exp:
            break
        exp = max(1, exp * 0.7)
        vals = camera.lock(exposure=exp)
    return vals
