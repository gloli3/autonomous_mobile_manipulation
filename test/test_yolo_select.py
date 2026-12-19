"""ROS-free tests for the YOLO-World box selection logic.

Run:  python3 -m pytest test/test_yolo_select.py
"""
import pytest

from block_perception.yolo_select import iou, select_detection

CLASSES = ['plush', 'chair', 'table']
W, H = 640, 480


def sel(dets, **kw):
    return select_detection(dets, CLASSES, 'plush', W, H, **kw)


def test_iou_identical_and_disjoint():
    a = (0, 0, 10, 10, 1.0, 0)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, (20, 20, 30, 30, 1.0, 0)) == 0.0


def test_iou_half_overlap():
    a = (0, 0, 10, 10, 1.0, 0)
    b = (5, 0, 15, 10, 1.0, 0)
    assert iou(a, b) == pytest.approx(50 / 150)


def test_picks_the_most_confident_target_box():
    dets = [(100, 100, 160, 160, 0.40, 0), (300, 300, 360, 360, 0.70, 0)]
    best, rejected = sel(dets)
    assert best == (300, 300, 360, 360, 0.70)
    assert rejected == []


def test_no_target_boxes_returns_none():
    best, rejected = sel([(0, 0, 100, 100, 0.9, 1)])
    assert best is None and rejected == []


def test_low_confidence_rejected():
    best, rejected = sel([(100, 100, 160, 160, 0.10, 0)], conf_min=0.25)
    assert best is None
    assert rejected[0][1] == 'conf'


def test_tiny_box_rejected():
    best, rejected = sel([(100, 100, 105, 105, 0.9, 0)], min_box_px=150)
    assert best is None and rejected[0][1] == 'small'


def test_huge_box_rejected():
    best, rejected = sel([(0, 0, 400, 400, 0.9, 0)], max_area_frac=0.25)
    assert best is None and rejected[0][1] == 'large'


def test_long_thin_box_rejected():
    best, rejected = sel([(100, 100, 300, 120, 0.9, 0)], max_aspect=2.5)
    assert best is None and rejected[0][1] == 'aspect'


def test_distractor_with_higher_confidence_vetoes_target():
    # the model thinks this region is a chair more than a plush
    dets = [(100, 100, 200, 200, 0.40, 0), (95, 95, 205, 205, 0.80, 1)]
    best, rejected = sel(dets, distractor_iou=0.5)
    assert best is None and rejected[0][1] == 'distractor'


def test_distractor_with_lower_confidence_does_not_veto():
    dets = [(100, 100, 200, 200, 0.80, 0), (95, 95, 205, 205, 0.30, 1)]
    best, rejected = sel(dets, distractor_iou=0.5)
    assert best is not None


def test_distractor_elsewhere_does_not_veto():
    dets = [(100, 100, 200, 200, 0.40, 0), (400, 300, 600, 450, 0.90, 1)]
    best, _ = sel(dets)
    assert best is not None


def test_falls_through_to_next_candidate():
    # best-scoring candidate is too thin; the second one is fine
    dets = [(100, 100, 400, 120, 0.90, 0), (300, 300, 360, 360, 0.50, 0)]
    best, rejected = sel(dets, max_aspect=2.5)
    assert best == (300, 300, 360, 360, 0.50)
    assert [r for _, r in rejected] == ['aspect']


def test_truncated_only_rejected_when_enabled():
    dets = [(0, 100, 60, 160, 0.9, 0)]
    assert sel(dets, reject_truncated=False)[0] is not None
    best, rejected = sel(dets, reject_truncated=True, margin=5)
    assert best is None and rejected[0][1] == 'truncated'


JAW = [(0.84, 0.0, 1.0, 1.0)]


def test_box_centered_in_ignore_region_is_masked():
    # the fixed jaw (right edge) scored as a plush, more confident than the real one
    jaw = (560, 0, 640, 130, 0.30, 0)
    plush = (260, 190, 280, 210, 0.12, 0)
    best, rejected = sel([jaw, plush], conf_min=0.10, min_box_px=100, ignore_regions=JAW)
    assert best[:4] == plush[:4]
    assert rejected == [(jaw, 'masked')]


def test_box_only_overlapping_ignore_region_is_kept():
    # center (520, 200) is left of the region starting at x = 0.84 * 640 = 537.6
    best, _ = sel([(480, 160, 560, 240, 0.5, 0)], ignore_regions=JAW)
    assert best is not None


def test_no_ignore_regions_by_default():
    best, _ = sel([(560, 0, 640, 130, 0.5, 0)])
    assert best is not None


def test_target_must_be_in_classes():
    with pytest.raises(ValueError):
        select_detection([], CLASSES, 'bowl', W, H)
        