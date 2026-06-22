import numpy as np
import torch

from src.encoder import voxelize_indices, PointPillarEncoder, PillarFeatureNet
from src.synthetic import SceneRange


def test_voxelize_indices_shape():
    sr = SceneRange()
    pts = np.random.default_rng(0).uniform(0, 10, size=(50, 3))
    idx = voxelize_indices(pts, sr, (16, 16))
    assert idx.shape == (50, 2)


def test_voxelize_corner_points():
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    # point at the lower corner lands in cell (0, 0)
    pts = np.array([[0.0, 0.0, 0.0]])
    idx = voxelize_indices(pts, sr, (10, 10))
    assert tuple(idx[0]) == (0, 0)
    # point near the far corner lands in the last cell
    pts = np.array([[9.99, 9.99, 0.0]])
    idx = voxelize_indices(pts, sr, (10, 10))
    assert tuple(idx[0]) == (9, 9)


def test_voxelize_out_of_range_marked_invalid():
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    pts = np.array([[-1.0, 5.0, 0.0], [5.0, 20.0, 0.0]])
    idx = voxelize_indices(pts, sr, (10, 10))
    assert idx[0, 1] == -1  # x below range -> col invalid
    assert idx[1, 0] == -1  # y above range -> row invalid


def test_voxelize_known_cell():
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    # x=2.5 with width 1.0 -> col 2 ; y=7.5 -> row 7
    pts = np.array([[2.5, 7.5, 0.0]])
    idx = voxelize_indices(pts, sr, (10, 10))
    assert tuple(idx[0]) == (7, 2)


def test_encoder_output_shape():
    enc = PointPillarEncoder(grid_size=(16, 16), hidden=32)
    pts = torch.rand(100, 3) * 10
    grid = enc(pts)
    assert grid.shape == (32, 16, 16)


def test_encoder_output_shape_varying_grid():
    enc = PointPillarEncoder(grid_size=(8, 12), hidden=16)
    pts = torch.rand(200, 3) * 10
    grid = enc(pts)
    assert grid.shape == (16, 8, 12)


def test_encoder_empty_pillars_are_zero():
    # all points concentrated in one corner; far pillars must stay zero
    enc = PointPillarEncoder(
        scene_range=SceneRange(0, 0, 0, 10, 10, 4), grid_size=(10, 10), hidden=8
    )
    pts = torch.zeros(20, 3) + 0.1  # all near corner cell (0,0)
    grid = enc(pts)
    # the far corner pillar received no points
    assert torch.all(grid[:, 9, 9] == 0)


def test_encoder_no_points_in_range_returns_zero_grid():
    enc = PointPillarEncoder(
        scene_range=SceneRange(0, 0, 0, 10, 10, 4), grid_size=(8, 8), hidden=8
    )
    pts = torch.zeros(10, 3) - 100.0  # all far outside range
    grid = enc(pts)
    assert grid.shape == (8, 8, 8)
    assert torch.all(grid == 0)


def test_encoder_permutation_invariant():
    enc = PointPillarEncoder(grid_size=(8, 8), hidden=16)
    enc.eval()
    torch.manual_seed(0)
    pts = torch.rand(80, 3) * 10
    with torch.no_grad():
        g1 = enc(pts)
        perm = torch.randperm(pts.shape[0])
        g2 = enc(pts[perm])
    assert torch.allclose(g1, g2, atol=1e-5)


def test_encoder_is_differentiable():
    enc = PointPillarEncoder(grid_size=(8, 8), hidden=8)
    pts = (torch.rand(60, 3) * 10).requires_grad_(False)
    grid = enc(pts)
    loss = grid.sum()
    loss.backward()
    # gradient should reach the per point linear layer weights
    assert enc.pfn.linear.weight.grad is not None
    assert torch.any(enc.pfn.linear.weight.grad != 0)


def test_pillar_feature_net_shape():
    pfn = PillarFeatureNet(in_channels=3, hidden=24)
    pfn.eval()
    feats = pfn(torch.rand(15, 3))
    assert feats.shape == (15, 24)
