import json

import numpy as np
import pytest

from h713map.surfaces import (Content, Scene, Surface, order_quad, subdivide_quad, surface_from_camera)


def test_content_parse():
    assert Content.parse("grid").kind == "grid"
    assert Content.parse("grid:8").cells == 8
    c = Content.parse("color:#FF8800")
    assert (c.kind, c.color) == ("color", "#ff8800")
    assert Content.parse("image:a.png").path == "a.png"
    assert Content.parse("video:/x/y.mp4").kind == "video"
    with pytest.raises(ValueError):
        Content.parse("sound:x")
    with pytest.raises(ValueError):
        Content("image")


def test_order_quad():
    q = np.array([[10, 10], [100, 12], [95, 80], [8, 90]], float)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 2, 3, 0]):
        assert np.array_equal(order_quad(q[perm]), q)


def test_scene_json_roundtrip(tmp_path):
    s = Scene(1920, 1080, "#101010")
    s.add(Surface("a", [[0, 0], [100, 0], [100, 50], [0, 50]], Content("color", color="#ff0000"), feather=0))
    s.add(Surface("b", [[200, 200], [400, 210], [390, 400], [210, 390]], Content("image", path="pic.png"))
          .to_mesh(3, 4))
    p = tmp_path / "scene.json"
    s.save(p)
    d = json.loads(p.read_text())
    assert d["version"] == 1 and len(d["surfaces"]) == 2
    assert "mesh" not in d["surfaces"][0] and np.asarray(d["surfaces"][1]["mesh"]).shape == (3, 4, 2)
    t = Scene.load(p)
    assert t == s
    s.add(Surface("a", [[1, 1], [2, 1], [2, 2], [1, 2]]))  # same name replaces
    assert len(s.surfaces) == 2 and s.surface("a").corners[0] == [1.0, 1.0]
    s.remove("a")
    assert [x.name for x in s.surfaces] == ["b"]


def test_mesh_subdivision_and_outline():
    quad = [[100, 100], [500, 120], [480, 400], [90, 380]]
    m = subdivide_quad(quad, 3, 4)
    assert m.shape == (3, 4, 2)
    assert np.allclose(m[0, 0], quad[0]) and np.allclose(m[0, -1], quad[1])
    assert np.allclose(m[-1, -1], quad[2]) and np.allclose(m[-1, 0], quad[3])
    s = Surface("m", quad).to_mesh(3, 4)
    assert s.outline().shape == (2 * (3 + 4) - 4, 2)
    assert np.allclose(s.corners, quad)
    with pytest.raises(ValueError):
        Surface("bad", [[0, 0], [1, 1]])


def test_surface_from_camera_quad_and_mesh(offset_scan):
    rig, corr = offset_scan.rig, offset_scan.phase
    name, c3 = rig.visible_faces()[0]
    cam = rig.camera.project(c3)
    truth = rig.projector.project(c3)
    s = surface_from_camera(corr, cam, name)
    assert np.abs(np.asarray(s.corners) - truth).max() <= 2.0
    # a 4x4 mesh on a plane: the points follow the plane's perspective subdivision
    sm = surface_from_camera(corr, cam, name, mesh=(4, 4))
    expect = subdivide_quad(truth, 4, 4)
    err = np.linalg.norm(np.asarray(sm.mesh) - expect, axis=2)
    print(f"\n[offset] mesh control points: max {err.max():.2f} px")
    assert err.max() <= 3.0  # camera lens distortion bends the camera-space subdivision slightly
    with pytest.raises(ValueError):  # a quad in the dark part of the camera picture
        surface_from_camera(corr, [[2, 2], [40, 2], [40, 30], [2, 30]], "dark")
