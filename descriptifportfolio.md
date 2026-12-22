# Cube Face Segmentation — 3D Deep Learning

## Tagline
PointNet and KPConv models that segment which face of a 3D cube each point belongs to.

## Description
A 3D deep learning project using PointNet and KPConv architectures to segment point clouds of cubes into their 6 faces. Serves as a controlled synthetic testbed to validate 3D segmentation architectures before applying them to complex real-world geometry.

## Motivation
A clean, controlled benchmark for evaluating 3D segmentation models — simple enough to debug architectures, complex enough to validate the pipeline before scaling to real data.

## Tech Stack
- **Language**: Python
- **AI/ML**: PyTorch, PointNet, KPConv (Kernel Point Convolution)
- **Data**: NumPy, scikit-learn
- **Visualization**: Matplotlib, tqdm

## Key Features
- Procedural cube point cloud generation with per-point face labels
- PointNet baseline segmentation model with saved checkpoints
- KPConv (Kernel Point Convolution) alternative architecture
- Automated training curves visualization
- Clean dataset/model separation

## Skills Demonstrated
- 3D point cloud segmentation
- PointNet and KPConv architectures
- Synthetic data generation for ML
- PyTorch training pipeline development
- Model comparison methodology

## Category
`AI/ML` · `3D Deep Learning` · `Computer Vision`

## Status
PointNet trained, evaluated and online (browser demo). KPConv implemented, not yet scored with the corrected labels.

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/segmentation-face-cube
