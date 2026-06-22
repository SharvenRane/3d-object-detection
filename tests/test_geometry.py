import numpy as np
import pytest

from src.geometry import (
    box_volume,
    iou_3d_axis_aligned,
    iou_matrix_axis_aligned,
    box_corners_bev,
    iou_3d_rotated,
)


def test_volume_unit_box():
    box = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    assert box_volume(box)[0] == pytest.approx(1.0)


def test_identical_boxes_iou_is_one():
    box = np.array([0, 0, 0, 2, 2, 2], dtype=float)
    assert iou_3d_axis_aligned(box, box) == pytest.approx(1.0)


def test_disjoint_boxes_iou_is_zero():
    a = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    b = np.array([5, 5, 5, 6, 6, 6], dtype=float)
    assert iou_3d_axis_aligned(a, b) == 0.0


def test_touching_boxes_iou_is_zero():
    a = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    b = np.array([1, 0, 0, 2, 1, 1], dtype=float)
    assert iou_3d_axis_aligned(a, b) == 0.0


def test_half_overlap_known_value():
    # two unit boxes overlapping half along x
    a = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    b = np.array([0.5, 0, 0, 1.5, 1, 1], dtype=float)
    # intersection 0.5, union 1.5, iou = 1/3
    assert iou_3d_axis_aligned(a, b) == pytest.approx(1.0 / 3.0)


def test_contained_box_iou_is_volume_ratio():
    big = np.array([0, 0, 0, 2, 2, 2], dtype=float)  # vol 8
    small = np.array([0, 0, 0, 1, 1, 1], dtype=float)  # vol 1
    # intersection 1, union 8, iou = 1/8
    assert iou_3d_axis_aligned(big, small) == pytest.approx(1.0 / 8.0)


def test_iou_is_symmetric():
    a = np.array([0, 0, 0, 2, 3, 1], dtype=float)
    b = np.array([1, 1, 0, 3, 4, 2], dtype=float)
    assert iou_3d_axis_aligned(a, b) == pytest.approx(iou_3d_axis_aligned(b, a))


def test_iou_in_unit_interval_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        lo_a = rng.uniform(-2, 2, 3)
        lo_b = rng.uniform(-2, 2, 3)
        a = np.concatenate([lo_a, lo_a + rng.uniform(0.1, 3, 3)])
        b = np.concatenate([lo_b, lo_b + rng.uniform(0.1, 3, 3)])
        iou = iou_3d_axis_aligned(a, b)
        assert 0.0 <= iou <= 1.0 + 1e-9


def test_iou_matrix_matches_pairwise():
    rng = np.random.default_rng(1)
    a = []
    b = []
    for _ in range(4):
        lo = rng.uniform(-1, 1, 3)
        a.append(np.concatenate([lo, lo + rng.uniform(0.5, 2, 3)]))
    for _ in range(3):
        lo = rng.uniform(-1, 1, 3)
        b.append(np.concatenate([lo, lo + rng.uniform(0.5, 2, 3)]))
    a = np.array(a)
    b = np.array(b)
    mat = iou_matrix_axis_aligned(a, b)
    assert mat.shape == (4, 3)
    for i in range(4):
        for j in range(3):
            assert mat[i, j] == pytest.approx(iou_3d_axis_aligned(a[i], b[j]))


def test_rotated_identical_box_iou_one():
    box = np.array([1, 1, 0, 2, 1, 1, 0.4], dtype=float)
    assert iou_3d_rotated(box, box) == pytest.approx(1.0, abs=1e-6)


def test_rotated_disjoint_iou_zero():
    a = np.array([0, 0, 0, 1, 1, 1, 0.0], dtype=float)
    b = np.array([10, 10, 0, 1, 1, 1, 0.7], dtype=float)
    assert iou_3d_rotated(a, b) == 0.0


def test_rotated_axis_aligned_agrees_with_aabb():
    # zero yaw oriented box should match axis aligned IoU
    a_o = np.array([0.5, 0.5, 0.5, 1, 1, 1, 0.0], dtype=float)
    b_o = np.array([1.0, 0.5, 0.5, 1, 1, 1, 0.0], dtype=float)
    a_aabb = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    b_aabb = np.array([0.5, 0, 0, 1.5, 1, 1], dtype=float)
    assert iou_3d_rotated(a_o, b_o) == pytest.approx(
        iou_3d_axis_aligned(a_aabb, b_aabb), abs=1e-6
    )


def test_rotated_90_degree_square_self_overlap():
    # a square rotated by 90 degrees about its center is itself
    a = np.array([0, 0, 0, 2, 2, 1, 0.0], dtype=float)
    b = np.array([0, 0, 0, 2, 2, 1, np.pi / 2], dtype=float)
    assert iou_3d_rotated(a, b) == pytest.approx(1.0, abs=1e-6)


def test_rotated_45_degree_partial_overlap():
    # known overlap: unit square vs same square rotated 45 deg about center.
    # intersection of an axis aligned unit square and its 45 deg copy is a
    # regular octagon with area 2*(sqrt(2)-1) ~ 0.8284.
    a = np.array([0, 0, 0, 1, 1, 1, 0.0], dtype=float)
    b = np.array([0, 0, 0, 1, 1, 1, np.pi / 4], dtype=float)
    inter_area = 2.0 * (np.sqrt(2.0) - 1.0)
    union = 1.0 + 1.0 - inter_area
    expected = inter_area / union
    assert iou_3d_rotated(a, b) == pytest.approx(expected, abs=1e-4)


def test_corners_shape_and_center():
    box = np.array([3, 4, 0, 2, 1, 1, 0.0], dtype=float)
    corners = box_corners_bev(box)
    assert corners.shape == (4, 2)
    assert corners.mean(axis=0) == pytest.approx([3.0, 4.0])


def test_rotated_iou_symmetric_random():
    rng = np.random.default_rng(2)
    for _ in range(100):
        a = np.array(
            [
                *rng.uniform(-1, 1, 2),
                0.0,
                *rng.uniform(0.5, 2, 2),
                1.0,
                rng.uniform(-np.pi, np.pi),
            ]
        )
        b = np.array(
            [
                *rng.uniform(-1, 1, 2),
                0.0,
                *rng.uniform(0.5, 2, 2),
                1.0,
                rng.uniform(-np.pi, np.pi),
            ]
        )
        ab = iou_3d_rotated(a, b)
        ba = iou_3d_rotated(b, a)
        assert ab == pytest.approx(ba, abs=1e-6)
        assert 0.0 <= ab <= 1.0 + 1e-6
