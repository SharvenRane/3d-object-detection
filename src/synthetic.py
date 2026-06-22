"""Synthetic point clouds with planted 3D boxes.

A scene is a set of background points sampled uniformly inside the scene
range plus a few foreground objects. Each object is a filled box of points
with a known center, size and yaw. Returning the ground truth boxes lets
the rest of the pipeline learn or be evaluated against something real.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SceneRange", "Scene", "make_scene"]


@dataclass(frozen=True)
class SceneRange:
    x_min: float = 0.0
    y_min: float = 0.0
    z_min: float = 0.0
    x_max: float = 10.0
    y_max: float = 10.0
    z_max: float = 4.0

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.x_min, self.y_min, self.z_min, self.x_max, self.y_max, self.z_max],
            dtype=np.float64,
        )


@dataclass
class Scene:
    points: np.ndarray  # (N, 3)
    boxes: np.ndarray  # (M, 7) oriented [cx,cy,cz,dx,dy,dz,yaw]
    scene_range: SceneRange


def _sample_box_points(
    center: np.ndarray,
    size: np.ndarray,
    yaw: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    half = size / 2.0
    local = rng.uniform(-half, half, size=(n, 3))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world = local @ rot.T + center
    return world


def make_scene(
    n_objects: int = 3,
    n_background: int = 400,
    points_per_object: int = 120,
    scene_range: SceneRange | None = None,
    seed: int | None = None,
) -> Scene:
    """Build one synthetic scene with planted box objects."""
    rng = np.random.default_rng(seed)
    sr = scene_range or SceneRange()
    lo = sr.as_array()[0:3]
    hi = sr.as_array()[3:6]

    bg = rng.uniform(lo, hi, size=(n_background, 3))

    boxes = []
    obj_points = []
    for _ in range(n_objects):
        size = rng.uniform([0.8, 0.8, 0.8], [2.0, 2.0, 1.6])
        margin = size / 2.0
        center = rng.uniform(lo + margin, hi - margin)
        yaw = rng.uniform(-np.pi, np.pi)
        pts = _sample_box_points(center, size, yaw, points_per_object, rng)
        obj_points.append(pts)
        boxes.append(
            [center[0], center[1], center[2], size[0], size[1], size[2], yaw]
        )

    if obj_points:
        points = np.concatenate([bg] + obj_points, axis=0)
    else:
        points = bg
    points = points.astype(np.float32)
    box_arr = np.array(boxes, dtype=np.float32).reshape(-1, 7)
    return Scene(points=points, boxes=box_arr, scene_range=sr)
