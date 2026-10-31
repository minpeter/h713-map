import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from h713map.camera import SimCamera, parse_v4l2_controls
from h713map.display import FileDisplay, SimDisplay, open_display
from h713map.graycode import GrayCode, scan


def test_core_modules_do_not_import_pygame():
    code = ("import sys, h713map.cli, h713map.display, h713map.render, h713map.camera, h713map.detect; "
            "print('pygame' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_file_display_writes_frames(tmp_path):
    d = open_display(f"file:{tmp_path}", (320, 180))
    assert isinstance(d, FileDisplay)
    d.show(np.full((180, 320, 3), (1, 2, 3), np.uint8))
    d.show(np.zeros((360, 640), np.uint8))  # other sizes are scaled to the display
    files = sorted(os.listdir(tmp_path))
    assert files == ["frame_00000.png", "frame_00001.png"]
    assert tuple(cv2.imread(str(tmp_path / files[0]))[0, 0]) == (1, 2, 3)
    assert cv2.imread(str(tmp_path / files[1])).shape == (180, 320, 3)
    with pytest.raises(ValueError):
        d.show(np.zeros((180, 320), np.float32))


def test_pygame_display_dummy_driver(monkeypatch):
    pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    d = open_display("window", (320, 180))
    try:
        assert d.size == (320, 180)
        d.show(np.full((180, 320, 3), (0, 0, 255), np.uint8))
        assert tuple(d.screen.get_at((5, 5)))[:3] == (255, 0, 0)  # BGR red shown as RGB red
        assert d.poll()
    finally:
        d.close()


def test_sim_display_and_camera_scan(offset_scan):
    rig = offset_scan.rig
    disp = SimDisplay(rig)
    cam = SimCamera(rig, disp, seed=3)
    disp.show(np.full((1080, 1920), 255, np.uint8))
    a = cam.capture(average=4)
    assert a.dtype == np.float32 and a.shape == (720, 1280, 3)
    gc = GrayCode(1920, 1080)
    corr = scan(gc, disp.show, cam.capture)
    agree = corr.mask & offset_scan.gray.mask
    assert agree.sum() > 0.97 * offset_scan.gray.mask.sum()
    assert np.abs(corr.proj_x[agree] - offset_scan.gray.proj_x[agree]).mean() < 0.1


def test_parse_v4l2_controls():
    text = """
User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=0
 white_balance_automatic 0x0098090c (bool)   : default=1 value=1
      white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=1 default=4600 value=4600 flags=inactive
Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=1 max=5000 step=1 default=157 value=157 flags=inactive
"""
    c = parse_v4l2_controls(text)
    assert c == {"brightness": 0, "white_balance_automatic": 1, "white_balance_temperature": 4600,
                 "auto_exposure": 3, "exposure_time_absolute": 157}
