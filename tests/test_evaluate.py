import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cube_seg.generator import NUM_CLASSES, generate_cube
from cube_seg.train import build_parser, evaluate

ROOT = Path(__file__).resolve().parents[1]


class FixedPredictor(nn.Module):
    """Renvoie des logits qui désignent la classe ``target(labels)``."""

    def __init__(self, labels: torch.Tensor, constant: int | None = None) -> None:
        super().__init__()
        self.labels = labels
        self.constant = constant

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        target = self.labels if self.constant is None else torch.full_like(self.labels, self.constant)
        return nn.functional.one_hot(target, NUM_CLASSES).float() * 10.0


def _loader(labels: torch.Tensor) -> DataLoader:
    points = torch.zeros(*labels.shape, 3)
    return DataLoader(TensorDataset(points, labels), batch_size=len(labels))


def test_perfect_predictions_give_full_scores():
    labels = torch.arange(NUM_CLASSES).repeat(2, 5)  # 2 nuages de 30 points
    res = evaluate(FixedPredictor(labels), _loader(labels), torch.device("cpu"))
    assert res["accuracy"] == pytest.approx(1.0)
    assert res["miou"] == pytest.approx(1.0)
    assert np.trace(np.array(res["confusion"])) == labels.numel()


def test_constant_prediction_scores_match_hand_computation():
    # 4 points de classe 0, 2 de classe 1, prédits tous en classe 0.
    labels = torch.tensor([[0, 0, 0, 0, 1, 1]])
    res = evaluate(FixedPredictor(labels, constant=0), _loader(labels), torch.device("cpu"))
    assert res["accuracy"] == pytest.approx(4 / 6)
    # IoU(0) = 4 / (4 + 2) ; IoU(1) = 0 ; les classes absentes du test sont ignorées.
    assert res["miou"] == pytest.approx((4 / 6 + 0.0) / 2)
    assert res["iou_per_class"]["+X"] == pytest.approx(4 / 6, abs=1e-4)
    assert res["confusion"][1][0] == 2
    assert res["majority_class_rate"] == pytest.approx(4 / 6)


def test_generator_output_is_stable_for_a_fixed_seed():
    """Non-régression : le chiffre du README dépend de ce tirage précis."""
    pts, lab = generate_cube(np.random.default_rng(0))
    assert pts.shape == (1956, 3)  # 326 points par face
    # Deux faces proches de ±45° autour d'un axe peuvent partager l'axe monde le plus proche.
    assert np.bincount(lab, minlength=NUM_CLASSES).tolist() == [326, 326, 0, 0, 652, 652]
    np.testing.assert_allclose(np.abs(pts).sum(), 4047.70, rtol=1e-4)


def test_default_cli_matches_the_reference_run():
    """Sans option, ``python -m cube_seg.train`` relance le run cité dans le README."""
    reference = json.loads((ROOT / "results" / "pointnet_world_so3.json").read_text())["config"]
    defaults = vars(build_parser().parse_args([]))
    ignored = {"name", "device", "threads", "results_dir", "runs_dir"}
    assert {k: v for k, v in defaults.items() if k not in ignored} == {
        k: v for k, v in reference.items() if k not in ignored
    }
