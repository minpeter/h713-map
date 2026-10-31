import numpy as np
import pytest

from conftest import decode_errors
from h713map.graycode import GrayCode, support_filter


def test_pattern_set_for_the_panel():
    gc = GrayCode(1920, 1080)
    assert (gc.nbits_x, gc.nbits_y) == (11, 11)
    assert len(gc) == 2 + 2 * (11 + 11)
    assert gc.frames[0].kind == "white" and gc.frames[1].kind == "black"
    for i in range(2, len(gc), 2):
        p, q = gc.pattern(i), gc.pattern(i + 1)
        assert p.shape == (1080, 1920) and p.dtype == np.uint8
        assert set(np.unique(p)) <= {0, 255}
        assert np.array_equal(p, 255 - q), "every bit comes with its inverse"
    # Gray code: neighbouring columns differ in exactly one bit
    cols = np.stack([gc.pattern(i)[0] for i in range(2, 2 + 2 * 11, 2)]) > 0
    assert np.all((cols[:, 1:] != cols[:, :-1]).sum(axis=0) == 1)
    assert len(GrayCode(1920, 1080, phase_period=16, phase_steps=8)) == len(gc) + 16


@pytest.mark.parametrize("w,h,period", [(200, 120, 0), (333, 77, 16)])
def test_identity_decode_is_exact(w, h, period):
    """Camera == projector (each pattern seen as is): every pixel decodes to itself."""
    gc = GrayCode(w, h, phase_period=period)
    corr = gc.decode(gc.patterns(), min_support=0)
    yy, xx = np.mgrid[0:h, 0:w]
    assert corr.mask.all()
    assert np.abs(corr.proj_x - xx).max() < (0.05 if period else 1e-6)
    assert np.abs(corr.proj_y - yy).max() < (0.05 if period else 1e-6)


def test_decoder_rejects_low_contrast():
    gc = GrayCode(64, 32)
    flat = np.full((32, 64), 40, np.uint8)  # the projector does not reach these pixels
    corr = gc.decode([flat] * len(gc))
    assert not corr.mask.any()
    assert (corr.proj_x == -1).all()


def test_support_filter_drops_isolated_outlier():
    yy, xx = np.mgrid[0:20, 0:20].astype(np.float32)
    x, y = xx * 1.5, yy * 1.5
    x[10, 10] += 500  # one pixel with a wrong high bit
    keep = support_filter(x, y, np.ones((20, 20), bool))
    assert not keep[10, 10]
    assert keep[2:-2, 2:-2].sum() == 16 * 16 - 1


def test_gray_code_accuracy_on_simulated_rig(scan):
    """Spec: >= 95 % of lit camera pixels decoded, median <= 0.5 px, p95 <= 1.5 px."""
    cov, err = decode_errors(scan.rig, scan.gray)
    med, p95 = np.median(err), np.percentile(err, 95)
    print(f"\n[{scan.rig.name}] gray code: coverage {100 * cov:.2f} %, median {med:.3f} px, "
          f"p95 {p95:.3f} px, max {err.max():.1f} px")
    assert cov >= 0.95
    assert med <= 0.5
    assert p95 <= 1.5


def test_phase_refinement_accuracy_on_simulated_rig(scan):
    cov, err = decode_errors(scan.rig, scan.phase)
    med, p95 = np.median(err), np.percentile(err, 95)
    lit = scan.rig.gt_lit()
    refined = scan.phase.refined[scan.phase.mask & lit].mean()
    print(f"\n[{scan.rig.name}] gray + phase: coverage {100 * cov:.2f} %, median {med:.3f} px, "
          f"p95 {p95:.3f} px, refined {100 * refined:.2f} %")
    assert cov >= 0.95
    assert refined >= 0.95
    assert med <= 0.1
    assert p95 <= 0.3
    _, err_gray = decode_errors(scan.rig, scan.gray)
    assert med < np.median(err_gray) / 4


def test_shadow_and_unlit_pixels_are_masked(offset_scan):
    """30 cm rig: the box casts a projector shadow onto the wall that the camera sees."""
    import cv2

    rig, corr = offset_scan.rig, offset_scan.gray
    shadow = rig.shadow_mask()
    # leave out the 2-pixel band at the shadow boundary, where camera pixels are partly lit
    core = cv2.erode(shadow.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert core.sum() > 10000, "the scene must produce a visible shadow"
    frac = corr.mask[core].mean()
    gt = rig.ground_truth
    unlit = (gt.surface >= 0) & ~gt.lit
    unlit_core = cv2.erode(unlit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    print(f"\n[offset] shadow core {core.sum()} px, decoded valid there: {100 * frac:.3f} %; "
          f"unlit (shadow + outside the frame) valid: {100 * corr.mask[unlit_core].mean():.3f} %")
    assert frac <= 0.005
    assert corr.mask[unlit_core].mean() <= 0.005
    assert corr.mask[shadow].mean() <= 0.10  # boundary pixels included
