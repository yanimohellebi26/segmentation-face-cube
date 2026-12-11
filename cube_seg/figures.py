"""Figures du README : courbes d'entraînement, rendu de segmentation et GIF tournant.

Exemple ::

    python -m cube_seg.figures                         # run pointnet_world_so3
    python -m cube_seg.figures --run kpconv_world_so3

Lit ``results/<run>.json`` et ``runs/<run>.pt`` (écrits par ``python -m cube_seg.train``),
réévalue le modèle sur CPU sur le jeu de test du run, puis écrit dans ``docs/`` :
``<run>_courbes.png``, ``<run>_segmentation.png`` et ``<run>_rotation.gif``.
Le cube affiché est le cube de test de précision médiane, pas le meilleur.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from cube_seg.generator import FACE_NAMES, FACE_NORMALS, NUM_CLASSES, face_labels, generate_cube

# Une teinte par axe (X bleu, Y orange, Z vert d'eau), foncée pour la face +, claire
# pour la face − : deux faces qui partagent une arête n'ont jamais la même teinte.
# Palette vérifiée (daltonismes, écart en vision normale) toutes paires confondues.
FACE_COLORS = ("#1757ac", "#519ced", "#b5430f", "#f47230", "#00806a", "#00b894")
INK, INK_2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ERROR_COLOR, CORRECT_COLOR = "#dc3c3d", "#d4d4d4"
SERIES = {"train": "#257de0", "val": "#f47230"}
VIEW = {"elev": 22, "azim": 35}


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASE)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_history(result: dict, out: str | Path) -> Path:
    """Précision et perte par époque (entraînement et validation), deux panneaux."""
    hist = result["history"]
    epochs = [h["epoch"] for h in hist]
    cfg = result["config"]
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=110)
    panels = (
        (acc_ax, "Précision point par point (%)", "acc", 100.0),
        (loss_ax, "Perte (entropie croisée)", "loss", 1.0),
    )
    for ax, title, key, factor in panels:
        _style_axes(ax)
        for split, label in (("train", "entraînement"), ("val", "validation")):
            values = [h[f"{split}_{key}"] * factor for h in hist]
            ax.plot(epochs, values, color=SERIES[split], linewidth=2, label=label)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("époque", fontsize=9, color=INK_2)
        ax.set_xlim(1, epochs[-1])
    chance = 100.0 / NUM_CLASSES
    acc_ax.axhline(chance, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    acc_ax.annotate(f"hasard ({chance:.1f} %)".replace(".", ","), (1.5, chance + 2), fontsize=8.5, color=INK_2)
    acc_ax.set_ylim(0, 100)
    loss_ax.set_ylim(bottom=0)
    handles, labels = acc_ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=2, labelcolor=INK_2)
    fig.suptitle(
        f"{result['name']} — {cfg['train_cubes']} cubes d'entraînement, {cfg['val_cubes']} de validation",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def estimate_normals(points: np.ndarray, k: int = 12) -> np.ndarray:
    """Normale de chaque point par ACP de ses k plus proches voisins, orientée vers l'extérieur."""
    d2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    neighbors = points[np.argsort(d2, axis=1)[:, :k]]  # (N, k, 3)
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))
    normals = vecs[:, :, 0]  # vecteur propre de la plus petite valeur propre
    outward = np.einsum("ni,ni->n", normals, points - points.mean(axis=0)) < 0
    normals[outward] *= -1
    return normals


def _camera(elev: float, azim: float) -> np.ndarray:
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _scatter(ax, points: np.ndarray, colors, title: str, normals: np.ndarray | None = None,
             elev: float = VIEW["elev"], azim: float = VIEW["azim"], size: float = 10) -> None:
    """Nuage vu depuis (elev, azim) ; avec ``normals``, les points des faces cachées ne sont pas dessinés."""
    colors = np.asarray(colors)
    if normals is not None:
        visible = normals @ _camera(elev, azim) > 0
        points, colors = points[visible], colors[visible]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=size, linewidths=0, depthshade=False)
    ax.set_title(title, fontsize=10, color=INK, y=1.0)
    lim = 0.8
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def _face_legend(fig, y: float = 0.02) -> None:
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=c, markeredgewidth=0, label=f"face {n}")
        for n, c in zip(FACE_NAMES, FACE_COLORS, strict=True)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=NUM_CLASSES, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, y), labelcolor=INK_2, handletextpad=0.2, columnspacing=1.2)


def plot_segmentation(points: np.ndarray, labels: np.ndarray, preds: np.ndarray, out: str | Path,
                      title: str = "") -> Path:
    """Vérité terrain, prédiction et erreurs d'un même nuage, vus sous le même angle.

    Les deux premiers panneaux ne dessinent que les faces tournées vers l'observateur ;
    le panneau des erreurs montre tous les points, erreurs au premier plan.
    """
    colors = np.asarray(FACE_COLORS)
    normals = estimate_normals(points)
    wrong = preds != labels
    fig = plt.figure(figsize=(10.5, 3.7), dpi=110)
    _scatter(fig.add_subplot(1, 3, 1, projection="3d"), points, colors[labels], "Vérité terrain", normals)
    _scatter(fig.add_subplot(1, 3, 2, projection="3d"), points, colors[preds], "Prédiction", normals)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    order = np.argsort(wrong, kind="stable")  # erreurs dessinées en dernier
    _scatter(ax, points[order], np.where(wrong, ERROR_COLOR, CORRECT_COLOR)[order],
             f"Erreurs : {wrong.sum()} points sur {len(labels)}, toutes faces", size=7)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    _face_legend(fig)
    fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0.08, wspace=0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def animate_segmentation(points: np.ndarray, labels: np.ndarray, preds: np.ndarray, out: str | Path,
                         frames: int = 48, fps: int = 12) -> Path:
    """GIF : vérité terrain et prédiction côte à côte, en rotation autour de l'axe vertical."""
    colors = np.asarray(FACE_COLORS)
    normals = estimate_normals(points)
    panels = (("Vérité terrain", colors[labels]), ("Prédiction", colors[preds]))
    fig = plt.figure(figsize=(6.4, 3.4), dpi=80)
    axes = [fig.add_subplot(1, 2, i, projection="3d") for i in (1, 2)]
    _face_legend(fig, y=0.0)
    fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.08, wspace=0)

    def update(frame: int):
        azim = VIEW["azim"] + 360.0 * frame / frames
        for ax, (name, c) in zip(axes, panels, strict=True):
            ax.cla()
            _scatter(ax, points, c, name, normals, azim=azim, size=8)
        return axes

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=frames).save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def _axis_rotation(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [a for a in range(3) if a != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def label_ambiguity(points_per_face: int = 250, seed: int = 0) -> dict:
    """Un même nuage vu comme deux tirages : rotation R, ou rotation R·S avec S un
    quart de tour autour de z (une des 24 symétries du cube).

    Renvoie les points (identiques pour les deux tirages), leurs normales et les
    étiquettes ``local`` et ``world`` de chaque tirage.
    """
    pts, lab_a = generate_cube(np.random.default_rng(seed), points_per_face=points_per_face, noise=0.0,
                               rotation="none", labels="local", scale_range=(0.5, 0.5))
    rot_a = _axis_rotation(2, -10) @ _axis_rotation(0, -8)
    sym = _axis_rotation(2, 90)
    rot_b = rot_a @ sym
    # Tirage B : points du repère local p' = S⁻¹ p, tournés par R·S, donc au même endroit que p tourné par R.
    local_b = pts @ sym
    lab_b = np.argmax(local_b @ FACE_NORMALS.T, axis=1)
    return {
        "points": pts @ rot_a.T,
        "points_b": local_b @ rot_b.T,
        "normals": FACE_NORMALS[lab_a] @ rot_a.T,
        "local": (lab_a, lab_b),
        "world": (face_labels(rot_a, "world")[lab_a], face_labels(rot_b, "world")[lab_b]),
    }


def plot_label_ambiguity(out: str | Path) -> Path:
    """Schéma 2 × 2 : étiquetage local (ligne 1) et world (ligne 2) pour les tirages R et R·S."""
    data = label_ambiguity()
    colors = np.asarray(FACE_COLORS)
    fig = plt.figure(figsize=(7.6, 6.2), dpi=110)
    columns = ("Tirage A : rotation R", "Tirage B : rotation R·S\n(S : quart de tour autour de z)")
    for row, mode in enumerate(("local", "world")):
        for col, labels in enumerate(data[mode]):
            ax = fig.add_subplot(2, 2, 2 * row + col + 1, projection="3d")
            _scatter(ax, data["points"], colors[labels], columns[col] if row == 0 else "", data["normals"])
    fig.text(0.02, 0.70, "Étiquetage local\n(code d'origine)\n\nles étiquettes\nchangent", fontsize=9.5,
             color=INK, va="center")
    fig.text(0.02, 0.29, "Étiquetage world\n(cube_seg)\n\nles étiquettes\nsont identiques", fontsize=9.5,
             color=INK, va="center")
    fig.suptitle("Même nuage de points, deux rotations qui diffèrent d'une symétrie du cube",
                 x=0.02, ha="left", fontsize=11, color=INK)
    _face_legend(fig, y=0.0)
    fig.subplots_adjust(left=0.16, right=1, top=0.9, bottom=0.06, wspace=0, hspace=0.02)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def _load_run(run: str, results_dir: Path, runs_dir: Path):
    import torch

    from cube_seg.dataset import CubeDataset
    from cube_seg.models import build_model

    result = json.loads((results_dir / f"{run}.json").read_text())
    cfg = result["config"]
    ckpt = torch.load(runs_dir / f"{run}.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # Même jeu de test que train.py : graine seed + 2000.
    test_ds = CubeDataset(
        cfg["test_cubes"], cfg["seed"] + 2000, cfg["points"],
        rotation=cfg["rotation"], labels=cfg["labels"], points_per_face=cfg["points_per_face"],
    )
    return result, model, test_ds


def main(argv: list[str] | None = None) -> None:
    import torch
    from torch.utils.data import DataLoader

    from cube_seg.train import evaluate

    parser = argparse.ArgumentParser(description="Figures du README à partir d'un run entraîné.")
    parser.add_argument("--run", default="pointnet_world_so3")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="docs")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    print(plot_label_ambiguity(out / "etiquetage_local_vs_world.png"))
    result, model, test_ds = _load_run(args.run, Path(args.results_dir), Path(args.runs_dir))
    print(plot_history(result, out / f"{args.run}_courbes.png"))

    test = evaluate(model, DataLoader(test_ds, batch_size=16), torch.device("cpu"))
    print(f"test réévalué sur CPU : précision {test['accuracy']:.4f}, mIoU {test['miou']:.4f} "
          f"(JSON : {result['test']['accuracy']:.4f}, {result['test']['miou']:.4f})")

    with torch.no_grad():
        clouds = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
        truth = torch.stack([test_ds[i][1] for i in range(len(test_ds))])
        preds = model(clouds).argmax(-1)
    per_cube = (preds == truth).float().mean(1)
    median = int(per_cube.argsort()[len(per_cube) // 2])
    pts, lab, pred = clouds[median].numpy(), truth[median].numpy(), preds[median].numpy()
    title = (f"{args.run} — cube de test n° {median}, précision médiane du test "
             f"({100 * per_cube[median]:.1f} %)")
    print(plot_segmentation(pts, lab, pred, out / f"{args.run}_segmentation.png", title))
    if not args.no_gif:
        print(animate_segmentation(pts, lab, pred, out / f"{args.run}_rotation.gif"))


if __name__ == "__main__":
    main()
