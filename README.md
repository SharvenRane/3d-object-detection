# 3d-object-detection

A small, fully runnable 3D object detector for point clouds. It takes a raw
set of points, encodes them into a bird's eye view feature grid with a
pillar encoder in the spirit of PointPillars, and predicts oriented 3D
boxes with a light convolutional head. Everything runs on CPU and depends
only on numpy and PyTorch, so there is nothing to download and no service
to call.

The data is synthetic. Each scene is a cloud of uniform background points
with a few planted box shaped objects, and every object comes with a known
center, size and yaw. That gives clean ground truth to test the geometry
against and to train the detector on.

## What is inside

- `src/geometry.py` carries the box math. It has axis aligned 3D IoU, a
  vectorised pairwise IoU matrix, and an oriented 3D IoU for boxes that can
  rotate about the vertical axis. The rotated case clips one ground plane
  rectangle against the other with the Sutherland Hodgman algorithm and
  then multiplies by the vertical overlap, which is the usual way these
  detectors score boxes at evaluation time.
- `src/synthetic.py` builds scenes. You ask for a number of objects and a
  background size, and it returns the points together with the oriented
  ground truth boxes.
- `src/encoder.py` is the pillar encoder. The ground plane is split into a
  regular grid, each point is dropped into the pillar that contains it, a
  per point MLP lifts every point into a feature vector, and the points in
  a pillar are max pooled and scattered back onto a dense grid of shape
  `(channels, height, width)`. The pooling is permutation invariant, so the
  order of the points does not change the result.
- `src/detector.py` puts a 2D backbone and two heads on top of the grid.
  One head predicts a per cell objectness logit and the other regresses the
  box center offset, the log sizes, and the yaw as a sin and cos pair so
  the angle stays continuous. A decode function turns the dense maps back
  into a list of oriented boxes with scores.

## How the IoU is checked

The geometry tests pin the IoU down against values worked out by hand. Two
identical boxes score one. Disjoint and merely touching boxes score zero.
Two unit boxes that overlap halfway along one axis score one third. A unit
box inside a box of twice the side scores one eighth. For the rotated case
a square rotated by ninety degrees about its own center still scores one
against itself, and a unit square against a copy rotated by forty five
degrees scores the octagon overlap value that the two squares actually
form. Random boxes confirm that the IoU stays inside the unit interval and
that it is symmetric in its two arguments.

## How the encoder is checked

The encoder tests confirm that a point cloud turns into a grid of exactly
the expected shape, that empty pillars stay zero, that a cloud with no
points inside the scene range returns an all zero grid, and that shuffling
the input points leaves the grid unchanged. There is also a gradient check
so you can see the loss reaching back through the pooling into the per
point layer.

## Running the tests

```
pip install -r requirements.txt
python -m pytest tests/ -q
```

On this machine the full suite is 38 tests and they pass in a couple of
seconds on CPU.

## A note on the detector test

One test trains the whole detector on a single synthetic scene for sixty
steps and then asks two things: that the loss went down, and that the cells
holding a planted object end up scoring higher than the empty cells. It is
a behaviour check that the pipeline learns, not a benchmark, so there are
no accuracy numbers quoted anywhere in this repo beyond what a run in front
of you produces.
