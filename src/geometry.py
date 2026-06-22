"""3D box geometry: axis aligned and rotated (yaw) IoU.

Boxes are described in two formats.

Axis aligned boxes use corner coordinates::

    [x_min, y_min, z_min, x_max, y_max, z_max]

Oriented boxes use a center, size and a yaw rotation about the vertical
(z) axis::

    [cx, cy, cz, dx, dy, dz, yaw]

The oriented IoU here treats z as an axis aligned extent (boxes can have
different heights but share a common up direction) and computes the
overlap of the two rotated rectangles in the ground plane using the
Sutherland Hodgman polygon clipping algorithm. This is the same trick
PointPillars style detectors use for evaluation, written out with numpy so
that it runs anywhere without extra dependencies.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "box_volume",
    "iou_3d_axis_aligned",
    "iou_matrix_axis_aligned",
    "box_corners_bev",
    "iou_3d_rotated",
]


def _as_2d(boxes: np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] != width:
        raise ValueError(f"expected last dim {width}, got {arr.shape[-1]}")
    return arr


def box_volume(boxes: np.ndarray) -> np.ndarray:
    """Volume of axis aligned boxes given as min/max corners.

    Degenerate boxes (max < min on any axis) clamp to zero volume.
    """
    b = _as_2d(boxes, 6)
    dims = np.clip(b[:, 3:6] - b[:, 0:3], a_min=0.0, a_max=None)
    return dims[:, 0] * dims[:, 1] * dims[:, 2]


def iou_3d_axis_aligned(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """3D IoU between two axis aligned boxes (min/max corner format)."""
    a = _as_2d(box_a, 6)[0]
    b = _as_2d(box_b, 6)[0]

    lo = np.maximum(a[0:3], b[0:3])
    hi = np.minimum(a[3:6], b[3:6])
    inter_dims = np.clip(hi - lo, a_min=0.0, a_max=None)
    inter = float(inter_dims[0] * inter_dims[1] * inter_dims[2])

    vol_a = float(box_volume(a[None, :])[0])
    vol_b = float(box_volume(b[None, :])[0])
    union = vol_a + vol_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def iou_matrix_axis_aligned(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise 3D IoU between two sets of axis aligned boxes.

    Returns an array of shape (len(boxes_a), len(boxes_b)).
    """
    a = _as_2d(boxes_a, 6)
    b = _as_2d(boxes_b, 6)

    lo = np.maximum(a[:, None, 0:3], b[None, :, 0:3])
    hi = np.minimum(a[:, None, 3:6], b[None, :, 3:6])
    inter_dims = np.clip(hi - lo, a_min=0.0, a_max=None)
    inter = inter_dims[..., 0] * inter_dims[..., 1] * inter_dims[..., 2]

    vol_a = box_volume(a)[:, None]
    vol_b = box_volume(b)[None, :]
    union = vol_a + vol_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


def box_corners_bev(box: np.ndarray) -> np.ndarray:
    """Four ground plane corners of an oriented box.

    The box is [cx, cy, cz, dx, dy, dz, yaw]. Corners are returned in
    counter clockwise order as an array of shape (4, 2).
    """
    b = _as_2d(box, 7)[0]
    cx, cy = b[0], b[1]
    dx, dy = b[3], b[4]
    yaw = b[6]

    hx, hy = dx / 2.0, dy / 2.0
    # local corners, counter clockwise
    local = np.array(
        [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = local @ rot.T
    world[:, 0] += cx
    world[:, 1] += cy
    return world


def _polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland Hodgman clip of subject polygon by convex clip polygon.

    Both polygons must wind counter clockwise. Returns the clipped polygon
    vertices, possibly empty.
    """
    output = list(subject)
    n = len(clip)
    for i in range(n):
        a = clip[i]
        b = clip[(i + 1) % n]
        edge = b - a
        # inside test: point is on the left of edge a -> b
        normal = np.array([-edge[1], edge[0]])

        def inside(p):
            return np.dot(p - a, normal) >= -1e-12

        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        s_in = inside(s)
        for e in input_list:
            e_in = inside(e)
            if e_in:
                if not s_in:
                    output.append(_intersect(s, e, a, b))
                output.append(e)
            elif s_in:
                output.append(_intersect(s, e, a, b))
            s, s_in = e, e_in
    return np.array(output, dtype=np.float64) if output else np.empty((0, 2))


def _intersect(p1, p2, a, b):
    """Intersection of segment p1->p2 with the infinite line a->b."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-18:
        return p2
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])


def _convex_intersection_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    clipped = _clip_polygon(poly_a, poly_b)
    return _polygon_area(clipped)


def iou_3d_rotated(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """3D IoU between two oriented boxes [cx,cy,cz,dx,dy,dz,yaw].

    Overlap is the rotated rectangle intersection in the ground plane
    multiplied by the overlap of the vertical extents.
    """
    a = _as_2d(box_a, 7)[0]
    b = _as_2d(box_b, 7)[0]

    corners_a = box_corners_bev(a)
    corners_b = box_corners_bev(b)
    inter_area = _convex_intersection_area(corners_a, corners_b)

    area_a = a[3] * a[4]
    area_b = b[3] * b[4]

    # vertical overlap
    a_zlo, a_zhi = a[2] - a[5] / 2.0, a[2] + a[5] / 2.0
    b_zlo, b_zhi = b[2] - b[5] / 2.0, b[2] + b[5] / 2.0
    z_overlap = max(0.0, min(a_zhi, b_zhi) - max(a_zlo, b_zlo))

    inter_vol = inter_area * z_overlap
    vol_a = area_a * a[5]
    vol_b = area_b * b[5]
    union = vol_a + vol_b - inter_vol
    if union <= 0.0:
        return 0.0
    return float(inter_vol / union)
