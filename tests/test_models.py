import pytest
import torch

from cube_seg.models import build_model


@pytest.mark.parametrize("name", ["pointnet", "kpconv"])
def test_output_shape(name):
    torch.manual_seed(0)
    model = build_model(name).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 64, 3))
    assert out.shape == (2, 64, 6)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ["pointnet", "kpconv"])
def test_permutation_equivariance(name):
    """Un nuage de points n'a pas d'ordre : permuter l'entrée permute la sortie."""
    torch.manual_seed(0)
    model = build_model(name).eval()
    points = torch.randn(1, 96, 3)
    perm = torch.randperm(96)
    with torch.no_grad():
        out = model(points)
        out_perm = model(points[:, perm])
    torch.testing.assert_close(out_perm, out[:, perm], atol=1e-4, rtol=1e-4)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        build_model("dgcnn")
