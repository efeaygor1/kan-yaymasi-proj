"""Tests of the parts that join the modules. No dataset or trained model is needed.  Run: pytest"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detection import counted_platelets, counted_rbc  # noqa: E402
from src.pipeline import WBC_CONTEXT, WBC_CONTEXT_RBC, box_iou, cell_patches, rbc_ruler, square_crop, wbc_crop_factor  # noqa: E402
from src.preprocessing import stretch_contrast  # noqa: E402
from src.rbc_segmentation import measure_cells, segment_rbc_guided  # noqa: E402
from src.report import findings, html_report  # noqa: E402

GLASS, RBC, NUCLEUS = (230, 225, 220), (205, 150, 150), (90, 40, 130)


def smear(circles, size=200):
    im = np.full((size, size, 3), GLASS, np.uint8)
    for x, y, r, col in circles:
        cv2.circle(im, (x, y), r, col, -1)
    return im


def box(x, y, r):
    return [x - r, y - r, x + r, y + r]


def test_big_dark_wbc_does_not_hide_the_rbcs():
    im = smear([(100, 100, 55, NUCLEUS), (25, 25, 19, RBC), (170, 30, 19, RBC)])
    rbc = np.array([box(25, 25, 19), box(170, 30, 19)], float)
    lab = segment_rbc_guided(im, rbc, np.array([box(100, 100, 55)], float), r=19)["labels"]
    for i in (1, 2):
        assert abs((lab == i).sum() / (np.pi * 19 ** 2) - 1) < 0.1
    assert lab[100, 100] == 0


def test_touching_cells_are_split_between_their_centres():
    im = smear([(80, 100, 19, RBC), (114, 100, 19, RBC)])
    lab = segment_rbc_guided(im, np.array([box(80, 100, 19), box(114, 100, 19)], float), np.zeros((0, 4)), r=19)["labels"]
    assert lab[100, 75] == 1 and lab[100, 120] == 2
    assert abs((lab == 1).sum() / (lab == 2).sum() - 1) < 0.1


def test_patch_shows_only_its_own_cell_and_ignores_stain_colour():
    boxes = np.array([box(80, 100, 19), box(125, 100, 19)], float)
    a = smear([(80, 100, 19, RBC), (125, 100, 19, RBC)])
    tinted = (a * np.array([1.0, 1.0, 0.6])).astype(np.uint8)        # yellow tint: green channel unchanged
    out = []
    for im in (a, tinted):
        seg = segment_rbc_guided(im, boxes, np.zeros((0, 4)), r=19)
        cells = pd.DataFrame(measure_cells(seg["labels"], seg["pallor"], im, ~seg["filled"]))
        out.append(cell_patches(im, seg, cells))
    assert out[0][0, 40, 70] == 1.0            # neighbour on the right is blanked
    assert out[0][0, 40, 40] < 0.8
    assert np.array_equal(out[0], out[1])


def test_square_crop_is_square_even_outside_the_image():
    im = np.arange(50 * 40 * 3, dtype=np.uint8).reshape(50, 40, 3)
    c = square_crop(im, (0, 0, 30, 20), 4.0)
    assert c.shape == (120, 120, 3)
    assert np.array_equal(square_crop(im, (10, 10, 20, 20), 1.0), im[10:20, 10:20])
    assert np.array_equal(square_crop(im, (0, 0, 10, 10), 2.0), im[0:20, 0:20])     # moved inwards, not mirrored


def test_wbc_crop_has_the_same_width_for_small_and_big_wbcs():
    """The network must see a small lymphocyte small: the window follows the RBC size, not the WBC size."""
    rbc = np.array([[50, 50, 90, 90], [100, 50, 140, 88], [0, 50, 12, 90]], float)     # last one is cut by the edge
    ruler = rbc_ruler(rbc, (300, 300))
    assert ruler == 40
    for side in (50, 100):
        wbc = [150, 150, 150 + side, 150 + side]
        assert np.isclose(wbc_crop_factor(wbc, ruler) * side, WBC_CONTEXT_RBC * 40)
    assert rbc_ruler(rbc[1:], (300, 300)) is None                                       # one whole RBC is not enough
    assert wbc_crop_factor([0, 0, 50, 50], None) == WBC_CONTEXT                         # old rule as fallback


def test_box_iou():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], float)
    assert np.allclose(box_iou(a, b), [1, 1 / 3])


def test_thin_slices_at_the_edge_are_not_counted():
    whole, half, slice_, small_inside = [50, 50, 90, 90], [0, 50, 22, 90], [185, 50, 200, 80], [120, 120, 130, 130]
    boxes = np.array([whole, whole, whole, half, slice_, small_inside], float)
    assert counted_rbc(boxes, (200, 200)).tolist() == [True, True, True, True, False, True]
    assert counted_rbc(np.zeros((0, 4)), (200, 200)).tolist() == []


def test_cut_platelets_are_not_counted():
    boxes = np.array([[50, 50, 70, 72], [80, 0, 110, 10], [0, 50, 18, 72], [100, 100, 130, 110]], float)
    assert counted_platelets(boxes, (200, 200)).tolist() == [True, False, True, True]
    assert counted_platelets(np.zeros((0, 4)), (200, 200)).tolist() == []


def test_contrast_stretch_widens_a_pale_image():
    pale = np.linspace(200, 240, 100 * 100 * 3).reshape(100, 100, 3).astype(np.uint8)
    out = stretch_contrast(pale)
    assert out.min() <= 62 and 228 <= out.max() <= 235
    assert stretch_contrast(np.full((10, 10, 3), 128, np.uint8)).shape == (10, 10, 3)      # flat image: no division by 0


def test_report_of_an_empty_image():
    result = {"quality": {"reliable": True, "warnings": [], "focus": 9.0, "brightness": 70.0},
              "detections": pd.DataFrame(columns=["cls", "conf", "x1", "y1", "x2", "y2"]),
              "counts": {"WBC": 0, "RBC": 0, "Platelets": 0}, "wbc": pd.DataFrame(columns=["subtype", "prob"]),
              "wbc_crops": [], "rbc": pd.DataFrame(), "times": {"total": 0.1}}
    limits = {"diameter_cv": 10, "abnormal_pct": 30}
    assert findings(result, limits)[0][0] == "uyarı"
    assert "Dijital yayma raporu" in html_report(smear([]), result, limits)
