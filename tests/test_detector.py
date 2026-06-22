import numpy as np
import torch

from src.detector import PointPillarDetector, DetectionHead, decode_predictions
from src.synthetic import make_scene, SceneRange


def test_head_output_shapes():
    head = DetectionHead(in_channels=32)
    grid = torch.rand(2, 32, 16, 16)
    obj, reg = head(grid)
    assert obj.shape == (2, 1, 16, 16)
    assert reg.shape == (2, 8, 16, 16)


def test_detector_forward_shapes():
    det = PointPillarDetector(grid_size=(16, 16), hidden=32)
    det.eval()
    pts = torch.rand(150, 3) * 10
    with torch.no_grad():
        obj, reg = det(pts)
    assert obj.shape == (1, 1, 16, 16)
    assert reg.shape == (1, 8, 16, 16)


def test_decode_returns_boxes_above_threshold():
    h, w = 8, 8
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    obj = torch.full((1, 1, h, w), -10.0)
    # turn on two cells
    obj[0, 0, 2, 3] = 10.0
    obj[0, 0, 5, 6] = 10.0
    reg = torch.zeros(1, 8, h, w)
    # set log sizes to a sane value so exp is finite and positive
    reg[0, 2:6] = 0.0  # log_dx, log_dy, cz, log_dz
    boxes, scores = decode_predictions(obj, reg, sr, (h, w), score_threshold=0.5)
    assert boxes.shape == (2, 7)
    assert scores.shape == (2,)
    assert np.all(scores > 0.5)


def test_decode_threshold_filters_all():
    h, w = 8, 8
    sr = SceneRange()
    obj = torch.full((1, 1, h, w), -10.0)
    reg = torch.zeros(1, 8, h, w)
    boxes, scores = decode_predictions(obj, reg, sr, (h, w), score_threshold=0.5)
    assert boxes.shape == (0, 7)
    assert scores.shape == (0,)


def test_decode_center_matches_anchor_when_offset_zero():
    h, w = 10, 10
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    obj = torch.full((1, 1, h, w), -10.0)
    obj[0, 0, 4, 7] = 10.0  # row 4, col 7
    reg = torch.zeros(1, 8, h, w)
    boxes, _ = decode_predictions(obj, reg, sr, (h, w), score_threshold=0.5)
    # cell size 1.0; anchor center at col+0.5, row+0.5 -> x=7.5, y=4.5
    assert boxes[0, 0] == 7.5
    assert boxes[0, 1] == 4.5


def test_decode_yaw_from_sin_cos():
    h, w = 4, 4
    sr = SceneRange()
    obj = torch.full((1, 1, h, w), 10.0)  # everything on
    reg = torch.zeros(1, 8, h, w)
    # sin=1, cos=0 -> yaw = pi/2
    reg[0, 6] = 1.0
    reg[0, 7] = 0.0
    boxes, _ = decode_predictions(obj, reg, sr, (h, w), score_threshold=0.5)
    assert np.allclose(boxes[:, 6], np.pi / 2)


def test_detector_overfits_single_scene_objectness():
    # the detector should be able to push objectness up on cells that
    # contain a planted object after a few optimisation steps. This checks
    # the whole pipeline trains end to end, not a benchmark number.
    torch.manual_seed(0)
    np.random.seed(0)
    sr = SceneRange(0, 0, 0, 10, 10, 4)
    grid_size = (16, 16)
    scene = make_scene(
        n_objects=2, n_background=200, points_per_object=150, scene_range=sr, seed=0
    )
    pts = torch.from_numpy(scene.points).float()

    det = PointPillarDetector(scene_range=sr, grid_size=grid_size, hidden=32)
    det.train()

    # build objectness target: cells that contain an object center are
    # positive
    h, w = grid_size
    x_size = (sr.x_max - sr.x_min) / w
    y_size = (sr.y_max - sr.y_min) / h
    target = torch.zeros(1, 1, h, w)
    for box in scene.boxes:
        col = int((box[0] - sr.x_min) // x_size)
        row = int((box[1] - sr.y_min) // y_size)
        target[0, 0, row, col] = 1.0

    pos_weight = torch.tensor([float((target == 0).sum() / max((target == 1).sum(), 1))])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(det.parameters(), lr=0.05)

    first_loss = None
    for step in range(60):
        opt.zero_grad()
        obj, _ = det(pts)
        loss = loss_fn(obj, target)
        loss.backward()
        opt.step()
        if step == 0:
            first_loss = loss.item()
    last_loss = loss.item()
    assert last_loss < first_loss

    # after training the positive cells should rank among the highest scores
    det.eval()
    with torch.no_grad():
        obj, _ = det(pts)
    scores = torch.sigmoid(obj[0, 0])
    pos_mask = target[0, 0] > 0.5
    assert scores[pos_mask].mean() > scores[~pos_mask].mean()
