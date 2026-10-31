import json

import cv2
import numpy as np

from h713map.cli import main
from h713map.detect import detect_quads
from h713map.surfaces import Scene


def test_scene_editing_and_render(tmp_path, offset_scan, capsys):
    calib = tmp_path / "calib.npz"
    offset_scan.phase.save(calib)
    scene = tmp_path / "s.json"
    assert main(["scene", "new", str(scene)]) == 0
    assert main(["scene", "new", str(scene)]) == 1  # no silent overwrite
    assert main(["scene", "add-surface", str(scene), "--name", "wall-left", "--content", "color:#3366ff",
                 "--corners", "100,900 100,100 700,120 690,880"]) == 0  # any order: sorted TL TR BR BL
    rig = offset_scan.rig
    name, c3 = rig.visible_faces()[0]
    cam = " ".join(f"{x:.2f},{y:.2f}" for x, y in rig.camera.project(c3))
    assert main(["scene", "add-surface", str(scene), "--name", name, "--cam-corners", cam,
                 "--calib", str(calib), "--mesh", "3x3", "--content", "grid:8"]) == 0
    s = Scene.load(scene)
    assert [x.name for x in s.surfaces] == ["wall-left", name]
    assert s.surfaces[0].corners == [[100.0, 100.0], [700.0, 120.0], [690.0, 880.0], [100.0, 900.0]]
    assert np.abs(np.asarray(s.surfaces[1].corners) - rig.projector.project(c3)).max() < 2
    assert len(s.surfaces[1].mesh) == 3
    assert main(["scene", "list", str(scene)]) == 0
    assert "wall-left" in capsys.readouterr().out
    out = tmp_path / "f.png"
    assert main(["render", "--scene", str(scene), "--out", str(out)]) == 0
    f = cv2.imread(str(out))
    assert f.shape == (1080, 1920, 3)
    assert tuple(f[500, 400]) == (255, 102, 51)  # #3366ff in BGR
    assert main(["scene", "remove", str(scene), "--name", "wall-left"]) == 0
    assert len(Scene.load(scene).surfaces) == 1
    assert main(["scene", "add-surface", str(scene), "--name", "x", "--cam-corners", cam]) == 2


def test_run_with_file_display(tmp_path):
    scene = tmp_path / "s.json"
    main(["scene", "new", str(scene), "--background", "#102030"])
    frames = tmp_path / "frames"
    assert main(["run", "--scene", str(scene), "--display", f"file:{frames}", "--frames", "2", "--fps", "100"]) == 0
    files = sorted(frames.iterdir())
    assert len(files) == 1  # a static scene is drawn once
    assert tuple(cv2.imread(str(files[0]))[0, 0]) == (48, 32, 16)


def test_detect_surfaces(tmp_path, scan):
    rig = scan.rig
    quads = detect_quads(scan.phase)
    faces = [(n, rig.camera.project(c)) for n, c in rig.visible_faces()]
    errs = {}
    for n, truth in faces:
        e = [np.abs(q - truth).max() for q in quads]
        errs[n] = min(e)
    print(f"\n[{rig.name}] detected {len(quads)} quads; face corner errors (cam px): "
          + ", ".join(f"{k} {v:.2f}" for k, v in errs.items()))
    assert all(v <= 4.0 for v in errs.values())
    calib = tmp_path / "c.npz"
    scan.phase.save(calib)
    scene = tmp_path / "d.json"
    assert main(["detect-surfaces", "--calib", str(calib), "--scene", str(scene)]) == 0
    assert len(Scene.load(scene).surfaces) >= len(faces)


def test_sim_demo_and_calibrate(tmp_path):
    out = tmp_path / "demo"
    assert main(["sim-demo", "--rig", "offset", "--out", str(out)]) == 0
    for f in ("before.png", "after.png", "calib.npz", "scene.json", "mapped-frame.png"):
        assert (out / f).exists(), f
    before, after = cv2.imread(str(out / "before.png")), cv2.imread(str(out / "after.png"))
    assert before.shape == after.shape == (720, 1280, 3)
    assert len(json.loads((out / "scene.json").read_text())["surfaces"]) == 3
    assert main(["calibrate", "--camera", "sim", "--rig", "coaxial", "--phase-period", "0",
                 "--out", str(tmp_path / "c.npz")]) == 0
    assert (tmp_path / "c.png").exists()


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_run_with_web_ui_updates_live(tmp_path):
    import http.client
    import threading
    import time

    scene = tmp_path / "s.json"
    main(["scene", "new", str(scene), "--background", "#102030"])
    frames = tmp_path / "frames"
    port = _free_port()
    t = threading.Thread(target=main, args=([
        "run", "--scene", str(scene), "--display", f"file:{frames}", "--fps", "50", "--duration", "4",
        "--refresh", "0", "--serve", str(port), "--bind", "127.0.0.1"],), daemon=True)
    t.start()

    def req(method, url, body=None):
        for _ in range(50):
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request(method, url, body=json.dumps(body) if body is not None else None,
                          headers={"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, json.loads(r.read())
            except ConnectionRefusedError:
                time.sleep(0.05)
        raise AssertionError("web UI did not come up")

    status, st = req("GET", "/api/scene")
    assert status == 200
    st["scene"]["background"] = "#ff0000"
    assert req("PUT", "/api/scene", {"rev": st["rev"], "scene": st["scene"]})[0] == 200
    time.sleep(0.5)
    t.join(10)
    files = sorted(frames.iterdir())
    assert len(files) == 2  # the first picture and the one after the edit
    assert tuple(cv2.imread(str(files[0]))[0, 0]) == (48, 32, 16)
    assert tuple(cv2.imread(str(files[-1]))[0, 0]) == (0, 0, 255)


def test_run_logs_timing(tmp_path, capsys):
    vid = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    for i in range(10):
        vw.write(np.full((180, 320, 3), 20 * i, np.uint8))
    vw.release()
    scene = tmp_path / "s.json"
    main(["scene", "new", str(scene)])
    main(["scene", "add-surface", str(scene), "--name", "v", "--content", f"video:{vid}",
          "--corners", "100,100 900,100 900,600 100,600"])
    assert main(["run", "--scene", str(scene), "--display", f"file:{tmp_path / 'f'}", "--duration", "1.3",
                 "--stats", "0.5", "--fps", "20"]) == 0
    err = capsys.readouterr().err
    assert "stats:" in err and "fps" in err and "compose" in err
    assert len(list((tmp_path / "f").iterdir())) >= 10
