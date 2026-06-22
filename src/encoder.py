"""Pillar style point cloud encoder.

The encoder follows the PointPillars idea. The ground plane is divided into
a regular grid of pillars. Every point is dropped into the pillar that
contains it. A small per point feature network lifts each point into a
feature vector, points inside a pillar are pooled, and the pooled features
are scattered back onto a dense (C, H, W) grid that a 2D detection head can
consume. Everything is written in PyTorch so gradients flow end to end.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .synthetic import SceneRange

__all__ = ["voxelize_indices", "PillarFeatureNet", "PointPillarEncoder"]


def voxelize_indices(
    points: np.ndarray, scene_range: SceneRange, grid_size: tuple[int, int]
) -> np.ndarray:
    """Map each point to its (row, col) pillar index in the BEV grid.

    Points outside the scene range get index -1 on the offending axis so
    callers can filter them. grid_size is (H, W) over the (y, x) axes.
    """
    pts = np.asarray(points, dtype=np.float64)
    sr = scene_range.as_array()
    h, w = grid_size

    x = pts[:, 0]
    y = pts[:, 1]
    x_size = (sr[3] - sr[0]) / w
    y_size = (sr[4] - sr[1]) / h

    col = np.floor((x - sr[0]) / x_size).astype(np.int64)
    row = np.floor((y - sr[1]) / y_size).astype(np.int64)

    valid = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    col = np.where(valid, col, -1)
    row = np.where(valid, row, -1)
    return np.stack([row, col], axis=1)


class PillarFeatureNet(nn.Module):
    """Per point MLP that lifts raw point features to a hidden vector."""

    def __init__(self, in_channels: int = 3, hidden: int = 32):
        super().__init__()
        self.linear = nn.Linear(in_channels, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.ReLU()
        self.hidden = hidden
        self.in_channels = in_channels

    def forward(self, point_feats: torch.Tensor) -> torch.Tensor:
        # point_feats: (P, in_channels)
        x = self.linear(point_feats)
        if x.shape[0] > 1:
            x = self.bn(x)
        x = self.act(x)
        return x


class PointPillarEncoder(nn.Module):
    """Turn a raw point cloud into a fixed (C, H, W) BEV feature grid."""

    def __init__(
        self,
        scene_range: SceneRange | None = None,
        grid_size: tuple[int, int] = (16, 16),
        in_channels: int = 3,
        hidden: int = 32,
    ):
        super().__init__()
        self.scene_range = scene_range or SceneRange()
        self.grid_size = grid_size
        self.in_channels = in_channels
        self.pfn = PillarFeatureNet(in_channels=in_channels, hidden=hidden)
        self.out_channels = hidden

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Encode one point cloud of shape (N, in_channels).

        Returns a dense grid of shape (hidden, H, W). Empty pillars stay
        zero. Pillars pool their member points with a max over points,
        which is permutation invariant.
        """
        if points.ndim != 2 or points.shape[1] < self.in_channels:
            raise ValueError("points must be (N, in_channels)")

        h, w = self.grid_size
        device = points.device
        dtype = points.dtype

        idx = voxelize_indices(
            points.detach().cpu().numpy(), self.scene_range, self.grid_size
        )
        idx_t = torch.from_numpy(idx).to(device)
        valid = (idx_t[:, 0] >= 0) & (idx_t[:, 1] >= 0)

        grid = torch.zeros(
            (self.out_channels, h, w), dtype=dtype, device=device
        )
        if valid.sum() == 0:
            return grid

        feats = self.pfn(points[valid, : self.in_channels])
        rows = idx_t[valid, 0]
        cols = idx_t[valid, 1]
        flat = rows * w + cols  # (P,)

        # max pool per pillar via scatter_reduce on a flat (HW, C) buffer
        buffer = torch.full(
            (h * w, self.out_channels),
            float("-inf"),
            dtype=dtype,
            device=device,
        )
        index = flat[:, None].expand(-1, self.out_channels)
        buffer.scatter_reduce_(0, index, feats, reduce="amax", include_self=True)
        buffer = torch.where(torch.isinf(buffer), torch.zeros_like(buffer), buffer)

        grid = buffer.t().reshape(self.out_channels, h, w).contiguous()
        return grid
