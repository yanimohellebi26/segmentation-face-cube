import json
from pathlib import Path

import numpy as np
import pytest

from cube_seg.baseline import cube_fit_labels, dominant_axis, fit_cube, main
from cube_seg.generator import generate_cube

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("seed", range(5))
def test_cube_fit_is_exact_without_noise(seed):
    pts, lab = generate_cube(np.random.default_rng(seed), points_per_face=150, noise=0.0)
    rot, _, half, rms = fit_cube(pts)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    assert rms < 1e-5
    assert 0.7 <= half <= 1.3  # intervalle des demi-côtés du générateur
    # Seul un point posé exactement sur une arête peut changer de face.
    assert (cube_fit_labels(pts) == lab).mean() > 0.998


def test_dominant_axis_is_only_right_without_rotation():
    pts, lab = generate_cube(np.random.default_rng(0), noise=0.0, rotation="none")
    assert (dominant_axis(pts) == lab).mean() > 0.95
    pts, lab = generate_cube(np.random.default_rng(0), noise=0.0)
    assert (dominant_axis(pts) == lab).mean() < 0.9


def test_command_writes_both_scores(tmp_path):
    result = main(["--test-cubes", "3", "--results-dir", str(tmp_path)])
    saved = json.loads((tmp_path / "baseline_geometrique.json").read_text())
    assert saved["test"] == result["test"]
    assert set(saved["test"]) == {"axe_dominant", "ajustement_cube"}


def test_published_scores_share_the_pointnet_test_set():
    """Même nombre de points par classe : les trois scores du README portent sur le même jeu de test."""
    pointnet = json.loads((RESULTS / "pointnet_world_so3.json").read_text())["test"]
    baselines = json.loads((RESULTS / "baseline_geometrique.json").read_text())["test"]
    expected = np.sum(pointnet["confusion"], axis=1).tolist()
    for scores in baselines.values():
        assert np.sum(scores["confusion"], axis=1).tolist() == expected
