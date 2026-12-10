"""Jeu de données PyTorch : cubes générés en mémoire, taille fixe, normalisés."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from cube_seg.generator import generate_cube


def normalize(points: np.ndarray) -> np.ndarray:
    """Centre le nuage et le ramène dans la sphère unité."""
    centered = points - points.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(centered, axis=1).max()
    return centered / radius if radius > 0 else centered


class CubeDataset(Dataset):
    """``n_cubes`` cubes tirés avec la graine ``seed``.

    Chaque élément est un couple ``(points (num_points, 3), labels (num_points,))``.
    En évaluation (``train=False``), le sous-échantillonnage de chaque cube est
    fixe ; en entraînement, il est retiré à chaque passage.
    """

    def __init__(
        self,
        n_cubes: int,
        seed: int,
        num_points: int = 1024,
        train: bool = False,
        **generator_kwargs,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.cubes = [generate_cube(rng, **generator_kwargs) for _ in range(n_cubes)]
        self.num_points = num_points
        self.train = train
        self.seed = seed
        self._train_rng = np.random.default_rng(seed + 1)

    def __len__(self) -> int:
        return len(self.cubes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        points, labels = self.cubes[idx]
        rng = self._train_rng if self.train else np.random.default_rng((self.seed, idx))
        replace = len(points) < self.num_points
        choice = rng.choice(len(points), self.num_points, replace=replace)
        pts = normalize(points[choice]).astype(np.float32)
        return torch.from_numpy(pts), torch.from_numpy(labels[choice])
