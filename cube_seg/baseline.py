"""Références sans apprentissage, évaluées sur le jeu de test de PointNet.

* ``axe_dominant`` : le nuage est centré, chaque point reçoit l'axe signé de sa plus
  grande coordonnée. La rotation du cube est ignorée.
* ``ajustement_cube`` : un cube (centre, demi-côté, rotation) est ajusté au nuage par
  moindres carrés, chaque point est rattaché à la face ajustée la plus proche, et
  chaque face reçoit l'étiquette ``world`` de sa normale.

Aucune des deux ne lit les étiquettes. Exemple ::

    python -m cube_seg.baseline

Écrit ``results/baseline_geometrique.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from cube_seg.dataset import CubeDataset
from cube_seg.generator import NUM_CLASSES, face_labels, random_rotation
from cube_seg.train import scores_from_confusion


def nearest_signed_axis(coords: np.ndarray) -> np.ndarray:
    """Indice (+X, -X, +Y, -Y, +Z, -Z) de l'axe signé de plus grande coordonnée."""
    axis = np.abs(coords).argmax(-1)
    value = np.take_along_axis(coords, axis[..., None], -1)[..., 0]
    return 2 * axis + (value < 0)


def dominant_axis(points: np.ndarray) -> np.ndarray:
    """Étiquettes par la règle « axe dominant de la coordonnée »."""
    return nearest_signed_axis(points - points.mean(axis=0))


def _rotation_exp(omega: np.ndarray) -> np.ndarray:
    """Exponentielle de rotation (Rodrigues) pour un lot de vecteurs ``(S, 3)``."""
    theta = np.linalg.norm(omega, axis=1)[:, None, None]
    x, y, z = omega.T
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    # np.sinc(t) = sin(πt)/(πt) : pas de division par zéro quand theta = 0.
    return np.eye(3) + np.sinc(theta / np.pi) * k + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * (k @ k)


def fit_cube(
    points: np.ndarray, n_starts: int = 24, n_iter: int = 30, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Cube ajusté au nuage : ``(rotation, centre, demi-côté, résidu quadratique moyen)``.

    Gauss-Newton sur la distance de chaque point au plan de sa face la plus proche,
    les affectations étant refaites à chaque itération. Le problème a des minima
    locaux : ``n_starts`` rotations de départ sont menées en parallèle et la solution
    de plus petit résidu est gardée. La rotation n'est définie qu'à une symétrie du
    cube près, sans effet sur les étiquettes ``world``.
    """
    pts = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    rot = np.stack([random_rotation(rng, "so3") for _ in range(n_starts)])
    center = np.repeat(pts.mean(axis=0)[None], n_starts, axis=0)
    half = np.median(np.abs((pts - center[:, None]) @ rot).max(-1), axis=1)

    def residuals():
        local = (pts - center[:, None]) @ rot
        face = nearest_signed_axis(local)
        axis, sign = face // 2, 1.0 - 2.0 * (face % 2)
        res = np.abs(local).max(-1) - half[:, None]
        return local, axis, sign, res

    for _ in range(n_iter):
        local, axis, sign, res = residuals()
        normal_local = np.eye(3)[axis] * sign[..., None]
        jac = np.concatenate(
            [
                -np.cross(local, normal_local),  # petite rotation dans le repère du cube
                -normal_local @ rot.transpose(0, 2, 1),  # centre
                -np.ones((*res.shape, 1)),  # demi-côté
            ],
            axis=-1,
        )
        jac_t = jac.transpose(0, 2, 1)
        step = np.linalg.solve(jac_t @ jac + 1e-9 * np.eye(7), -jac_t @ res[..., None])[..., 0]
        rot = rot @ _rotation_exp(step[:, :3])
        center = center + step[:, 3:6]
        half = half + step[:, 6]

    rms = np.sqrt((residuals()[3] ** 2).mean(axis=1))
    best = int(rms.argmin())
    return rot[best], center[best], float(half[best]), float(rms[best])


def cube_fit_labels(points: np.ndarray) -> np.ndarray:
    """Étiquettes ``world`` lues sur le cube ajusté au nuage."""
    rot, center, _, _ = fit_cube(points)
    return face_labels(rot, "world")[nearest_signed_axis((points - center) @ rot)]


METHODS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "axe_dominant": dominant_axis,
    "ajustement_cube": cube_fit_labels,
}


def evaluate_baseline(predict: Callable[[np.ndarray], np.ndarray], dataset: CubeDataset) -> dict:
    """Mêmes métriques que ``train.evaluate``, plus la répartition par cube."""
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    per_cube = []
    for i in range(len(dataset)):
        points, labels = (t.numpy() for t in dataset[i])
        pred = predict(points)
        np.add.at(confusion, (labels, pred), 1)
        per_cube.append(float((pred == labels).mean()))
    return {
        **scores_from_confusion(torch.from_numpy(confusion)),
        "cube_accuracy": {
            "min": min(per_cube),
            "median": float(np.median(per_cube)),
            "below_90_percent": sum(a < 0.9 for a in per_cube),
        },
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Références géométriques sans apprentissage.")
    p.add_argument("--seed", type=int, default=0, help="graine du run comparé (jeu de test : graine + 2000)")
    p.add_argument("--test-cubes", type=int, default=150)
    p.add_argument("--points-per-face", type=int, default=400)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--results-dir", default="results")
    args = p.parse_args(argv)

    # Même jeu de test que train.py avec les options par défaut.
    dataset = CubeDataset(args.test_cubes, args.seed + 2000, args.points, points_per_face=args.points_per_face,
                          rotation="so3", labels="world")
    result = {"name": "baseline_geometrique", "config": vars(args), "test": {}}
    for name, predict in METHODS.items():
        start = time.perf_counter()
        scores = evaluate_baseline(predict, dataset)
        result["test"][name] = scores
        print(f"[{name}] précision {scores['accuracy']:.4f}, mIoU {scores['miou']:.4f} "
              f"({(time.perf_counter() - start) / len(dataset) * 1000:.1f} ms par cube)")

    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_geometrique.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    main()
