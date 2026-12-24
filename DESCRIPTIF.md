# Cube Face Segmentation — PointNet on 3D Synthetic Data

## Description

A 3D deep learning project that trains a neural network to identify which face of a cube (top, bottom, left, right, front, back) each point in a point cloud belongs to. A controlled, synthetic task designed to validate segmentation architectures before applying them to more complex real-world geometry.

## What it brings

Part segmentation — identifying which component of an object a given point belongs to — is one of the most challenging tasks in 3D deep learning. Using cubes as training data provides a geometrically pure testbed with a known ground truth, making it easy to isolate model failures and compare architectural choices (standard PointNet vs KPConv) cleanly.

## How it works

A Python generator creates random cube point clouds with per-point face labels. PointNet processes these clouds and produces per-point class predictions; the model learns that proximity to a given face plane predicts membership. A KPConv (Kernel Point Convolution) variant is also implemented as an alternative with learnable local kernels. Training curves are logged and visualised automatically.

## Status

With the corrected labels, over 3 seeds and 150 test cubes per run, KPConv reaches 91.6 ± 0.7% point accuracy and PointNet 83.1 ± 9.6% (93.9% for its best seed), against 97.7% for a geometric cube fit without learning. With the original labels, both networks stay at chance (16.2%), as the symmetry argument predicts.

## Tech Stack

`Python` · `PyTorch` · `PointNet` · `KPConv` · `NumPy` · 3D Point Cloud Segmentation
