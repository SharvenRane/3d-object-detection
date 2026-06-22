import numpy as np

from src.synthetic import make_scene, SceneRange
from src.geometry import box_corners_bev


def test_scene_shapes():
    scene = make_scene(n_objects=3, n_background=400, points_per_object=100, seed=0)
    assert scene.points.shape[1] == 3
    assert scene.boxes.shape == (3, 7)
    # background plus three objects of 100 points each
    assert scene.points.shape[0] == 400 + 3 * 100


def test_scene_is_reproducible():
    a = make_scene(seed=7)
    b = make_scene(seed=7)
    assert np.array_equal(a.points, b.points)
    assert np.array_equal(a.boxes, b.boxes)


def test_boxes_inside_scene_range():
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    scene = make_scene(n_objects=5, scene_range=sr, seed=3)
    for box in scene.boxes:
        corners = box_corners_bev(box)
        assert corners[:, 0].min() >= sr.x_min - 1e-4
        assert corners[:, 0].max() <= sr.x_max + 1e-4
        assert corners[:, 1].min() >= sr.y_min - 1e-4
        assert corners[:, 1].max() <= sr.y_max + 1e-4


def test_object_points_fall_near_their_box():
    # foreground points should sit inside the planted box footprints
    scene = make_scene(
        n_objects=1, n_background=0, points_per_object=200, seed=5
    )
    box = scene.boxes[0]
    cx, cy, cz, dx, dy, dz, yaw = box
    # rotate points into box local frame and check extents
    pts = scene.points
    local = pts[:, :2] - np.array([cx, cy])
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s], [s, c]])
    local = local @ rot.T
    assert np.all(np.abs(local[:, 0]) <= dx / 2 + 1e-3)
    assert np.all(np.abs(local[:, 1]) <= dy / 2 + 1e-3)
