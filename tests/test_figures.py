import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from cube_seg.figures import estimate_normals, label_ambiguity, plot_history, plot_segmentation
from cube_seg.generator import FACE_NORMALS, generate_cube

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _agg_backend():
    plt.switch_backend("Agg")


def test_plot_history_from_reference_run(tmp_path):
    result = json.loads((ROOT / "results" / "pointnet_world_so3.json").read_text())
    out = plot_history(result, tmp_path / "courbes.png")
    assert out.stat().st_size > 10_000


def test_estimated_normals_point_out_of_their_face():
    pts, lab = generate_cube(
        np.random.default_rng(0), points_per_face=150, noise=0.0, rotation="none", labels="local"
    )
    normals = estimate_normals(pts)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    # La normale estimée suit la normale sortante de la face ; près des arêtes, le
    # voisinage déborde sur la face voisine et la normale penche, sans se retourner.
    agreement = np.einsum("ni,ni->n", normals, FACE_NORMALS[lab])
    assert np.median(agreement) > 0.99
    assert np.mean(agreement > 0.7) > 0.85
    assert np.mean(agreement > 0) > 0.99


def test_label_ambiguity_schema_is_faithful():
    """Le schéma du README montre bien un même nuage avec des étiquettes local différentes
    et des étiquettes world identiques."""
    data = label_ambiguity()
    np.testing.assert_allclose(data["points"], data["points_b"], atol=1e-5)
    local_a, local_b = data["local"]
    world_a, world_b = data["world"]
    assert np.mean(local_a != local_b) > 0.5
    np.testing.assert_array_equal(world_a, world_b)


def test_plot_segmentation_writes_png(tmp_path):
    pts, lab = generate_cube(np.random.default_rng(1), points_per_face=40)
    preds = lab.copy()
    preds[:10] = (preds[:10] + 1) % 6
    out = plot_segmentation(pts / np.abs(pts).max(), lab, preds, tmp_path / "seg.png", "essai")
    assert out.stat().st_size > 10_000
