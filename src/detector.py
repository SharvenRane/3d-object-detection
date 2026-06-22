"""Detection head and a full point cloud to 3D boxes detector.

A small 2D convolutional backbone reads the BEV feature grid produced by
the pillar encoder. Two heads sit on top: a per cell objectness logit and a
per cell box regression. The regression predicts the box center offset
inside the cell, the log sizes and the yaw as a (sin, cos) pair so the
angle stays continuous. Decoding turns the dense grid into a list of
oriented boxes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .encoder import PointPillarEncoder
from .synthetic import SceneRange

__all__ = ["DetectionHead", "PointPillarDetector", "decode_predictions"]


class DetectionHead(nn.Module):
    """Conv backbone plus objectness and box regression heads."""

    def __init__(self, in_channels: int, mid: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(),
        )
        self.obj = nn.Conv2d(mid, 1, 1)
        # regression: dx_off, dy_off, log_dx, log_dy, cz, log_dz, sin, cos
        self.reg = nn.Conv2d(mid, 8, 1)

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """grid: (B, C, H, W) -> (objectness (B,1,H,W), reg (B,8,H,W))."""
        feat = self.backbone(grid)
        return self.obj(feat), self.reg(feat)


class PointPillarDetector(nn.Module):
    """End to end: raw points -> BEV grid -> dense detection maps."""

    def __init__(
        self,
        scene_range: SceneRange | None = None,
        grid_size: tuple[int, int] = (16, 16),
        in_channels: int = 3,
        hidden: int = 32,
    ):
        super().__init__()
        self.encoder = PointPillarEncoder(
            scene_range=scene_range,
            grid_size=grid_size,
            in_channels=in_channels,
            hidden=hidden,
        )
        self.head = DetectionHead(in_channels=hidden)
        self.scene_range = self.encoder.scene_range
        self.grid_size = grid_size

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self.encoder(points)  # (C, H, W)
        obj, reg = self.head(grid.unsqueeze(0))
        return obj, reg


def decode_predictions(
    obj: torch.Tensor,
    reg: torch.Tensor,
    scene_range: SceneRange,
    grid_size: tuple[int, int],
    score_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode dense maps into oriented boxes and scores.

    Returns (boxes (K, 7), scores (K,)) for cells whose sigmoid objectness
    clears the threshold. Box center x and y come from the cell anchor
    point plus the predicted offset, sizes from the exponentiated log
    sizes, and yaw from atan2 of the predicted (sin, cos).
    """
    h, w = grid_size
    sr = scene_range.as_array()
    x_size = (sr[3] - sr[0]) / w
    y_size = (sr[4] - sr[1]) / h

    scores = torch.sigmoid(obj[0, 0]).detach().cpu().numpy()  # (H, W)
    r = reg[0].detach().cpu().numpy()  # (8, H, W)

    boxes = []
    out_scores = []
    rows, cols = np.where(scores >= score_threshold)
    for row, col in zip(rows, cols):
        anchor_x = sr[0] + (col + 0.5) * x_size
        anchor_y = sr[1] + (row + 0.5) * y_size
        dx_off, dy_off, log_dx, log_dy, cz, log_dz, sin_y, cos_y = r[:, row, col]
        cx = anchor_x + dx_off * x_size
        cy = anchor_y + dy_off * y_size
        dx = float(np.exp(log_dx))
        dy = float(np.exp(log_dy))
        dz = float(np.exp(log_dz))
        yaw = float(np.arctan2(sin_y, cos_y))
        boxes.append([cx, cy, float(cz), dx, dy, dz, yaw])
        out_scores.append(float(scores[row, col]))

    if boxes:
        return np.array(boxes, dtype=np.float64), np.array(out_scores)
    return np.empty((0, 7)), np.empty((0,))
