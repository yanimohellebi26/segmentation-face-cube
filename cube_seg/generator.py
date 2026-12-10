"""Génération procédurale de nuages de points de cubes, annotés face par face.

Chaque cube est échantillonné sur ses 6 faces, bruité, mis à l'échelle puis tourné.
Deux façons d'étiqueter les points sont proposées :

* ``labels="local"`` : l'étiquette est l'indice de la face dans le repère du cube
  (+X, -X, +Y, -Y, +Z, -Z avant rotation). C'est le schéma du code d'origine
  (``experiments/``). Après une rotation quelconque, il est mal posé : le cube a
  24 rotations qui le laissent invariant, donc deux tirages qui ne diffèrent que
  par l'une d'elles donnent le même nuage avec des étiquettes permutées.
* ``labels="world"`` : l'étiquette est l'axe du repère monde le plus proche de la
  normale sortante de la face *après* rotation. Elle ne dépend que de la géométrie
  observée, la tâche est donc bien posée.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NUM_CLASSES = 6
FACE_NAMES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
FACE_NORMALS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=np.float64,
)
# Deux vecteurs qui engendrent le plan de chaque face.
FACE_BASES = np.array(
    [
        [[0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 0]],
    ],
    dtype=np.float64,
)

LABEL_MODES = ("local", "world")
ROTATION_MODES = ("none", "z", "so3")


def random_rotation(rng: np.random.Generator, mode: str = "so3") -> np.ndarray:
    """Matrice de rotation 3×3.

    ``none`` : identité ; ``z`` : angle uniforme autour de l'axe Z ;
    ``so3`` : rotation uniforme sur SO(3) (quaternion unitaire, méthode de Shoemake).
    """
    if mode == "none":
        return np.eye(3)
    if mode == "z":
        a = rng.uniform(0.0, 2.0 * np.pi)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if mode == "so3":
        u1, u2, u3 = rng.uniform(0.0, 1.0, 3)
        w = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
        x = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
        y = np.sqrt(u1) * np.sin(2 * np.pi * u3)
        z = np.sqrt(u1) * np.cos(2 * np.pi * u3)
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
    raise ValueError(f"rotation inconnue : {mode!r} (attendu : {ROTATION_MODES})")


def face_labels(rotation: np.ndarray, mode: str = "world") -> np.ndarray:
    """Étiquette de chacune des 6 faces pour une rotation donnée.

    ``local`` renvoie toujours ``[0, 1, 2, 3, 4, 5]`` ; ``world`` renvoie, pour
    chaque face, l'indice de l'axe monde (±X, ±Y, ±Z) le plus aligné avec sa
    normale tournée.
    """
    if mode == "local":
        return np.arange(NUM_CLASSES)
    if mode == "world":
        rotated_normals = FACE_NORMALS @ rotation.T
        return np.argmax(rotated_normals @ FACE_NORMALS.T, axis=1)
    raise ValueError(f"mode d'étiquetage inconnu : {mode!r} (attendu : {LABEL_MODES})")


def generate_cube(
    rng: np.random.Generator,
    points_per_face: int = 400,
    noise: float = 0.02,
    scale_range: tuple[float, float] = (0.7, 1.3),
    density_variation: float = 0.2,
    rotation: str = "so3",
    labels: str = "world",
) -> tuple[np.ndarray, np.ndarray]:
    """Un cube bruité et tourné : points ``(N, 3)`` float32, étiquettes ``(N,)`` int64.

    Les paramètres par défaut reprennent ceux des générateurs d'origine : demi-côté
    tiré dans ``scale_range``, bruit gaussien d'écart-type ``noise × U(0,5 ; 1,5)``,
    nombre de points par face ``points_per_face × U(1 - dv ; 1 + dv)``.
    """
    scale = rng.uniform(*scale_range)
    noise_std = noise * rng.uniform(0.5, 1.5)
    n = max(1, int(points_per_face * rng.uniform(1 - density_variation, 1 + density_variation)))
    rot = random_rotation(rng, rotation)
    labels_per_face = face_labels(rot, labels)

    uv = rng.uniform(-1.0, 1.0, size=(NUM_CLASSES, n, 2)) * scale
    points = (
        FACE_NORMALS[:, None, :] * scale
        + uv[..., :1] * FACE_BASES[:, None, 0, :]
        + uv[..., 1:] * FACE_BASES[:, None, 1, :]
    ).reshape(-1, 3)
    points = points + rng.normal(0.0, noise_std, size=points.shape)
    points = points @ rot.T
    point_labels = np.repeat(labels_per_face, n)

    order = rng.permutation(len(points))
    return points[order].astype(np.float32), point_labels[order].astype(np.int64)


def save_txt(path: str | Path, points: np.ndarray, labels: np.ndarray) -> None:
    """Écrit un cube au format texte d'origine : une ligne ``x y z label`` par point."""
    data = np.column_stack([points, labels])
    np.savetxt(path, data, fmt="%.6f %.6f %.6f %d")


def load_txt(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Relit un fichier ``x y z label`` (format de ``data/`` et des scripts d'origine)."""
    data = np.loadtxt(path, ndmin=2)
    return data[:, :3].astype(np.float32), data[:, 3].astype(np.int64)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Exporte des cubes annotés au format texte.")
    parser.add_argument("--n", type=int, default=100, help="nombre de cubes")
    parser.add_argument("--out", default="data/cubes", help="dossier de sortie")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rotation", choices=ROTATION_MODES, default="so3")
    parser.add_argument("--labels", choices=LABEL_MODES, default="world")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        pts, lab = generate_cube(rng, rotation=args.rotation, labels=args.labels)
        save_txt(out / f"cube_{i:05d}.txt", pts, lab)
    print(f"{args.n} cubes écrits dans {out}/")


if __name__ == "__main__":
    main()
