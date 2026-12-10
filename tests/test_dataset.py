import numpy as np
import torch

from cube_seg.dataset import CubeDataset, normalize


def test_normalize_centers_and_fits_unit_sphere():
    pts = np.random.default_rng(0).normal(5.0, 3.0, size=(500, 3))
    out = normalize(pts)
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1).max(), 1.0)


def test_items_have_fixed_size_and_valid_labels():
    ds = CubeDataset(3, seed=0, num_points=128, points_per_face=10)  # 60 points < 128 : tirage avec remise
    assert len(ds) == 3
    for i in range(len(ds)):
        pts, lab = ds[i]
        assert pts.shape == (128, 3) and pts.dtype == torch.float32
        assert lab.shape == (128,) and lab.dtype == torch.int64
        assert 0 <= lab.min() and lab.max() < 6
        assert torch.linalg.norm(pts, dim=1).max() <= 1.0 + 1e-6


def test_evaluation_sampling_is_deterministic():
    ds = CubeDataset(2, seed=1, num_points=64)
    a, b = ds[1], ds[1]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    other = CubeDataset(2, seed=1, num_points=64)
    assert torch.equal(other[1][0], a[0])
