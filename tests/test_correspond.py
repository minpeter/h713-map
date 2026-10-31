import cv2
import numpy as np

from h713map.correspond import Correspondence, inverse_map, map_points, map_polygon, median_point


def test_save_load_roundtrip(tmp_path, offset_scan):
    c = offset_scan.phase
    p = tmp_path / "calib.npz"
    c.save(p)
    d = Correspondence.load(p)
    assert d.proj_size == c.proj_size and d.cam_size == c.cam_size
    assert np.array_equal(d.mask, c.mask) and np.array_equal(d.proj_x, c.proj_x)
    assert np.array_equal(d.white, c.white) and np.array_equal(d.refined, c.refined)


def test_face_corners_camera_to_projector(scan):
    """Spec: surface corners transferred camera -> projector within 2 px of the truth."""
    rig = scan.rig
    faces = rig.visible_faces()
    assert len(faces) >= 2
    for label, corr in (("gray", scan.gray), ("gray+phase", scan.phase)):
        errs = []
        for name, c3 in faces:
            proj, ok = map_polygon(corr, rig.camera.project(c3))
            assert ok.all(), name
            errs.append(np.linalg.norm(proj - rig.projector.project(c3), axis=1))
        errs = np.concatenate(errs)
        print(f"\n[{rig.name}] corner transfer ({label}): max {errs.max():.3f} px, mean {errs.mean():.3f} px")
        assert errs.max() <= 2.0


def test_median_and_affine_point_lookup(scan):
    rig, corr = scan.rig, scan.gray
    name, c3 = rig.visible_faces()[0]
    centre3 = c3.mean(axis=0)
    cam = rig.camera.project(centre3[None])[0]
    truth = rig.projector.project(centre3[None])[0]
    med = median_point(corr, cam, radius=2)
    assert np.linalg.norm(med - truth) <= 1.5
    fit, ok = map_points(corr, cam[None])
    assert ok[0] and np.linalg.norm(fit[0] - truth) <= 0.5
    assert median_point(corr, (5, 5)) is None  # dark corner of the camera picture


def test_inverse_map_accuracy(scan):
    rig = scan.rig
    inv = inverse_map(scan.phase)
    W, H = rig.projector.size
    rng = np.random.default_rng(7)
    uv = np.stack([rng.uniform(0, W - 1, 20000), rng.uniform(0, H - 1, 20000)], axis=1)
    truth, seen = rig.projector_to_camera(uv)
    # keep points away from depth/shadow edges: the truth must agree with its neighbours
    t2, s2 = rig.projector_to_camera(uv + 3)
    t3, s3 = rig.projector_to_camera(uv - 3)
    smooth = seen & s2 & s3 & (np.linalg.norm(t2 - t3, axis=1) < 8)
    got, ok = inv.lookup(uv)
    sel = smooth & ok
    err = np.linalg.norm(got[sel] - truth[sel], axis=1)
    print(f"\n[{rig.name}] inverse map: {100 * sel.sum() / smooth.sum():.2f} % known, "
          f"median {np.median(err):.3f} cam px, p95 {np.percentile(err, 95):.3f} cam px")
    assert sel.sum() / smooth.sum() >= 0.97
    assert np.median(err) <= 0.5
    assert np.percentile(err, 95) <= 1.5
    # projector pixels whose light the camera cannot see (wall behind the box, from the camera)
    hidden = ~seen & ~s2 & ~s3
    hidden &= ~rig.projector_to_camera(uv + [6, -6])[1] & ~rig.projector_to_camera(uv - [6, -6])[1]
    if hidden.sum() > 100:
        print(f"  hidden projector pixels reported known: {100 * ok[hidden].mean():.2f} %")
        assert ok[hidden].mean() <= 0.05


def test_inverse_map_warps_camera_image(offset_scan):
    rig, corr = offset_scan.rig, offset_scan.phase
    inv = inverse_map(corr)
    W, H = rig.projector.size
    img = rig.render(np.full((H, W), 255, np.uint8), np.random.default_rng(0))
    warped = inv.warp_camera_image(img)
    assert warped.shape == (H, W, 3)
    assert warped[inv.mask].mean() > 60 and (warped[~inv.mask] == 0).all()
    # projector pixels on the box are known
    name, c3 = rig.visible_faces()[0]
    q = np.rint(rig.projector.project(c3.mean(axis=0)[None])[0]).astype(int)
    assert inv.mask[q[1], q[0]]
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.rint(rig.projector.project(c3)).astype(np.int32)], 1)
    assert inv.mask[m > 0].mean() > 0.97
