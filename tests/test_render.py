import cv2
import numpy as np
import pytest

from h713map.render import Renderer, compose, grid_image
from h713map.surfaces import Content, Scene, Surface, surface_from_camera


def _scene(*surfaces, bg="#000000"):
    s = Scene(1920, 1080, bg)
    for x in surfaces:
        s.add(x)
    return s


def test_solid_quad_fills_its_polygon():
    quad = [[300.0, 200.0], [1500.0, 260.0], [1400.0, 900.0], [350.0, 800.0]]
    f = compose(_scene(Surface("q", quad, Content("color", color="#00ff00"), feather=0), bg="#000010"))
    assert f.shape == (1080, 1920, 3) and f.dtype == np.uint8
    green = f[..., 1].astype(float) / 255
    area = cv2.contourArea(np.float32(quad))
    assert abs(green.sum() - area) / area < 0.002
    assert tuple(f[100, 100]) == (16, 0, 0)  # background (BGR)
    assert tuple(f[500, 800]) == (0, 255, 0)


def test_feather_ramps_inwards():
    quad = [[100.0, 100.0], [900.0, 100.0], [900.0, 700.0], [100.0, 700.0]]
    f = compose(_scene(Surface("q", quad, Content("color", color="#ffffff"), feather=20)))
    row = f[400, :, 0].astype(int)
    assert row[400] == 255
    assert 0 < row[105] < row[110] < row[115] < 255  # inside the 20 px soft edge
    assert row[95] == 0


def test_quad_warp_puts_content_corners_on_the_quad(tmp_path):
    """The four corner pixels of an image land at the four quad corners."""
    img = np.zeros((300, 400, 3), np.uint8)
    marks = [(0, 0), (399, 0), (399, 299), (0, 299)]
    for i, (x, y) in enumerate(marks):
        img[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = (0, 0, 60 * (i + 1))
    cv2.imwrite(str(tmp_path / "m.png"), img)
    quad = np.array([[400.0, 150.0], [1500.0, 300.0], [1300.0, 950.0], [500.0, 800.0]])
    s = Surface("q", quad.tolist(), Content("image", path="m.png"), feather=0)
    f = Renderer(tmp_path).compose(_scene(s))
    for i, q in enumerate(quad):
        ys, xs = np.nonzero(f[..., 2] == 60 * (i + 1))
        assert len(xs) > 0
        # the marked pixel block sits in the corner of the quad, within a few pixels (median:
        # a few pixels elsewhere hit the same value by interpolation between other marks)
        assert np.hypot(np.median(xs) - q[0], np.median(ys) - q[1]) < 12


def test_mesh_of_a_quad_renders_like_the_quad():
    quad = [[300.0, 150.0], [1600.0, 250.0], [1450.0, 950.0], [250.0, 850.0]]
    a = Surface("q", quad, Content("grid", cells=6), feather=0)
    b = a.to_mesh(5, 7)
    fa = compose(_scene(a)).astype(int)
    fb = compose(_scene(b)).astype(int)
    diff = np.abs(fa - fb)
    assert diff.mean() < 0.2
    assert (diff > 64).mean() < 1e-4


def test_mesh_follows_bent_control_points():
    """A 2x3 mesh bent at the middle column: the middle content line lands on that column."""
    pts = [[[200, 200], [900, 300], [1600, 200]], [[200, 800], [900, 700], [1600, 800]]]
    s = Surface("bent", pts[0][:1] * 4, Content("grid", cells=2), mesh=pts, feather=0)
    f = compose(_scene(s))
    # the grid's middle vertical line (content x = 1/2) maps to the middle column x = 900;
    # row 600 is clear of the middle horizontal line (y = 500) and of the dot in the top-left cell
    row = f[600, 600:1200, 0].astype(float)
    centre = 600 + (np.arange(len(row)) * row).sum() / row.sum()
    assert abs(centre - 900) < 2


def test_image_content_relative_to_scene_dir(tmp_path):
    img = np.full((50, 80, 3), (10, 20, 30), np.uint8)
    cv2.imwrite(str(tmp_path / "pic.png"), img)
    s = _scene(Surface("i", [[0, 0], [800, 0], [800, 500], [0, 500]], Content("image", path="pic.png"), feather=0))
    r = Renderer(tmp_path)
    f = r.compose(s)
    assert tuple(f[250, 400]) == (10, 20, 30)
    with pytest.raises(FileNotFoundError):
        Renderer(tmp_path / "nowhere").compose(s)


def test_video_content_follows_time(tmp_path):
    path = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not vw.isOpened():
        pytest.skip("OpenCV build cannot write MJPG")
    colours = [(0, 0, 250), (0, 250, 0), (250, 0, 0)]
    for c in colours:
        vw.write(np.full((48, 64, 3), c, np.uint8))
    vw.release()
    s = _scene(Surface("v", [[0, 0], [640, 0], [640, 480], [0, 480]], Content("video", path=path), feather=0))
    r = Renderer()
    assert not r.is_static(s)
    for t, c in ((0.0, colours[0]), (0.15, colours[1]), (0.25, colours[2]), (0.31, colours[0]), (0.12, colours[1])):
        px = r.compose(s, t)[240, 320].astype(int)
        assert np.abs(px - c).max() < 20, (t, px)
    r.close()


def test_grid_image_lines_flush_with_edges():
    g = grid_image(400, 200, cells=4, line=4)
    assert (g[:, :4] == 255).all() and (g[:, -4:] == 255).all()
    assert (g[:4] == 255).all() and (g[-4:] == 255).all()
    assert (g[100, 198:202] == 255).all()  # the middle vertical line at x = 200


# --- end to end on the simulator -------------------------------------------------------------
def _profile(img, p, d, half=10.0, step=0.25):
    k = np.arange(-half, half + step / 2, step)
    pts = p[None] + k[:, None] * d[None]
    v = cv2.remap(img, pts[:, 0].astype(np.float32).reshape(-1, 1), pts[:, 1].astype(np.float32).reshape(-1, 1),
                  cv2.INTER_LINEAR).ravel()
    return k, v


def _line_centre(img, p, d):
    k, v = _profile(img, p, d)
    i = int(np.argmax(v))
    thr = 0.5 * v[i]
    lo, hi = i, i
    while lo > 0 and v[lo - 1] > thr:
        lo -= 1
    while hi < len(v) - 1 and v[hi + 1] > thr:
        hi += 1
    w = v[lo:hi + 1] - thr
    return float((k[lo:hi + 1] * w).sum() / w.sum())


def _edge(img, p, d):
    """Offset along d (pointing into the face) where the border line's light starts: the
    half-maximum crossing on the rising side of the strongest peak within 6 px."""
    k, v = _profile(img, p, d, half=6.0)
    i = int(np.argmax(v))
    thr = 0.5 * v[i]
    while i > 0 and v[i - 1] > thr:
        i -= 1
    if i == 0:
        return float(k[0])
    return float(k[i - 1] + (thr - v[i - 1]) / (v[i] - v[i - 1]) * (k[i] - k[i - 1]))


def test_mapped_grid_lands_on_box_faces(scan):
    """Spec: compose() places a test grid so that, re-rendered through the simulator, the grid
    lines land on the box face edges (and on their interior fractions) within 3 camera px."""
    rig, corr = scan.rig, scan.phase
    W, H = rig.projector.size
    rng = np.random.default_rng(5)
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    black = gray(rig.render(np.zeros((H, W), np.uint8), rng))
    white = gray(rig.render(np.full((H, W), 255, np.uint8), rng))
    errors = []
    for name, c3 in rig.visible_faces():
        # 12 content px lines: the foreshortened top face still shows them a few camera px wide
        s = surface_from_camera(corr, rig.camera.project(c3), name, Content("grid", cells=4, line=12))
        img = gray(rig.render(compose(_scene(s)), rng))
        norm = (img - black) / np.maximum(white - black, 20.0)
        o, e1, e2 = c3[0], c3[1] - c3[0], c3[3] - c3[0]  # face point = o + s*e1 + t*e2

        def cam(sv, tv):
            return rig.camera.project((o + sv * e1 + tv * e2)[None])[0]

        def normal(sv, tv, axis, towards):
            """Unit camera-space normal of the face line through (sv, tv) (s = const for
            axis 0, t = const for axis 1), on the side of the face point ``towards``."""
            p = cam(sv, tv)
            run = cam(sv, tv + 0.01) - p if axis == 0 else cam(sv + 0.01, tv) - p
            n = np.array([-run[1], run[0]]) / np.linalg.norm(run)
            return p, (n if n @ (cam(*towards) - p) > 0 else -n)

        for axis in (0, 1):
            for frac in (0.25, 0.5, 0.75):
                for along in (0.125, 0.375, 0.625, 0.875):
                    sv, tv = (frac, along) if axis == 0 else (along, frac)
                    p, n = normal(sv, tv, axis, (0.5, 0.5))
                    errors.append(abs(_line_centre(norm, p, n)))
            for edge in (0.0, 1.0):
                for along in (0.125, 0.375, 0.625, 0.875):  # between grid lines that cross the edge
                    sv, tv = (edge, along) if axis == 0 else (along, edge)
                    p, n = normal(sv, tv, axis, (0.5, 0.5))  # pointing into the face
                    errors.append(abs(_edge(norm, p, n)))
    errors = np.array(errors)
    print(f"\n[{rig.name}] mapped grid vs face geometry: {len(errors)} probes, median {np.median(errors):.2f} "
          f"cam px, max {errors.max():.2f} cam px")
    assert errors.max() <= 3.0


def _video(path, colours, size=(64, 48), fps=10):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not vw.isOpened():
        pytest.skip("OpenCV build cannot write MJPG")
    for c in colours:
        vw.write(np.full((size[1], size[0], 3), c, np.uint8))
    vw.release()


def test_layer_cache_matches_plain_composition(tmp_path):
    """static below video, the video, static above (feathered, translucent): the cached
    path gives exactly the frame of a plain composition of the same pictures."""
    _video(tmp_path / "v.avi", [(0, 0, 250), (0, 250, 0), (250, 0, 0)])
    cap = cv2.VideoCapture(str(tmp_path / "v.avi"))
    frames = [cap.read()[1] for _ in range(3)]
    below = Surface("below", [[0, 0], [1200, 0], [1200, 800], [0, 800]], Content("grid", cells=5), feather=0)
    vid = Surface("vid", [[300, 200], [1500, 260], [1400, 900], [350, 820]], Content("video", path="v.avi"),
                  feather=6)
    above = Surface("above", [[900, 500], [1800, 500], [1800, 1000], [900, 1000]],
                    Content("color", color="#ffff00"), opacity=0.5, feather=10)
    scene = _scene(below, vid, above, bg="#102030")
    r = Renderer(tmp_path)
    assert not r.is_static(scene)
    for i, t in enumerate((0.0, 0.1, 0.2, 0.05)):
        got = r.compose(scene, t)
        assert not got.flags.writeable
        idx = int(np.floor(t * 10)) % 3
        cv2.imwrite(str(tmp_path / "f.png"), frames[idx])
        ref_scene = _scene(below, Surface("vid", vid.corners, Content("image", path="f.png"), feather=6), above,
                           bg="#102030")
        ref = compose(ref_scene, renderer=Renderer(tmp_path))
        assert np.array_equal(got, ref), t
    base = r._base
    r.compose(scene, 0.3)
    assert r._base is base, "static layers below the video are not redrawn"
    scene.surface("below").corners[0] = [10.0, 0.0]
    r.compose(scene, 0.3)
    assert r._base is not base
    # test pattern on the video surface: static, and drawn as a grid
    scene.surface("vid").test_pattern = True
    assert r.is_static(scene)
    scene.blackout = True
    assert r.is_static(scene) and not r.compose(scene, 0.0).any()
    r.close()


def test_renderer_releases_replaced_content(tmp_path):
    _video(tmp_path / "v.avi", [(0, 0, 250)] * 3)
    s = _scene(Surface("v", [[0, 0], [100, 0], [100, 100], [0, 100]], Content("video", path="v.avi")))
    r = Renderer(tmp_path)
    r.compose(s, 0)
    assert any(k[0] == "video" for k in r._sources)
    s.surface("v").content = Content("color", color="#00ff00")
    r.compose(s, 0)
    assert not any(k[0] == "video" for k in r._sources) and len(r._warps) == 1
