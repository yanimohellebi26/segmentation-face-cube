"""Entraînement et évaluation.

Exemple ::

    python -m cube_seg.train --model pointnet --labels world --rotation so3

Écrit ``results/<nom>.json`` (configuration, historique, métriques de test) et
``runs/<nom>.pt`` (poids du meilleur modèle sur la validation, non versionnés).
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cube_seg.dataset import CubeDataset
from cube_seg.generator import FACE_NAMES, LABEL_MODES, NUM_CLASSES, ROTATION_MODES
from cube_seg.models import MODELS, build_model


def run_name(args: argparse.Namespace) -> str:
    return args.name or f"{args.model}_{args.labels}_{args.rotation}"


def scores_from_confusion(confusion: torch.Tensor) -> dict:
    """Précision, IoU par classe et mIoU d'une matrice de confusion (lignes : vérité terrain)."""
    cm = confusion.double()
    tp = cm.diag()
    union = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = torch.where(union > 0, tp / union.clamp(min=1), torch.zeros_like(tp))
    return {
        "accuracy": (tp.sum() / cm.sum()).item(),
        "miou": iou[present].mean().item(),
        "iou_per_class": {name: round(v, 4) for name, v in zip(FACE_NAMES, iou.tolist(), strict=True)},
        "majority_class_rate": (cm.sum(1).max() / cm.sum()).item(),
        "confusion": confusion.tolist(),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Perte, précision point par point, IoU par classe, mIoU et matrice de confusion."""
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    loss_sum, n_batches = 0.0, 0
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)
        logits = model(points)
        loss_sum += nn.functional.cross_entropy(logits.reshape(-1, NUM_CLASSES), labels.reshape(-1)).item()
        n_batches += 1
        pred = logits.argmax(-1).reshape(-1).cpu()
        confusion += torch.bincount(
            labels.reshape(-1).cpu() * NUM_CLASSES + pred, minlength=NUM_CLASSES**2
        ).reshape(NUM_CLASSES, NUM_CLASSES)
    return {"loss": loss_sum / max(n_batches, 1), **scores_from_confusion(confusion)}


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    gen = {"rotation": args.rotation, "labels": args.labels, "points_per_face": args.points_per_face}
    train_ds = CubeDataset(args.train_cubes, args.seed, args.points, train=True, **gen)
    val_ds = CubeDataset(args.val_cubes, args.seed + 1000, args.points, **gen)
    test_ds = CubeDataset(args.test_cubes, args.seed + 2000, args.points, **gen)
    loader_gen = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, generator=loader_gen)
    val_dl = DataLoader(val_ds, args.batch_size)
    test_dl = DataLoader(test_ds, args.batch_size)

    model = build_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    name = run_name(args)
    print(f"[{name}] {n_params:,} paramètres, appareil : {device}")
    history = []
    best_acc, best_state, best_epoch, stale = -1.0, None, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for points, labels in train_dl:
            points, labels = points.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(points)
            loss = criterion(logits.reshape(-1, NUM_CLASSES), labels.reshape(-1))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            correct += (logits.argmax(-1) == labels).sum().item()
            total += labels.numel()
        scheduler.step()
        val = evaluate(model, val_dl, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(train_dl),
                "train_acc": correct / total,
                "val_loss": val["loss"],
                "val_acc": val["accuracy"],
                "val_miou": val["miou"],
            }
        )
        print(
            f"[{name}] époque {epoch:3d}  perte {history[-1]['train_loss']:.4f}  "
            f"préc. train {correct / total:.3f}  préc. val {val['accuracy']:.3f}  mIoU val {val['miou']:.3f}"
        )
        if val["accuracy"] > best_acc:
            best_acc, best_epoch, stale = val["accuracy"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= args.patience:
                print(f"[{name}] arrêt anticipé à l'époque {epoch}")
                break
    duration = time.time() - start

    model.load_state_dict(best_state)
    test = evaluate(model, test_dl, device)
    print(f"[{name}] test : précision {test['accuracy']:.4f}, mIoU {test['miou']:.4f} (meilleure époque {best_epoch})")

    result = {
        "name": name,
        "config": vars(args),
        "n_parameters": n_params,
        "best_epoch": best_epoch,
        "train_seconds": round(duration, 1),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "history": history,
        "test": test,
    }
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "state_dict": best_state, "config": vars(args)}, runs_dir / f"{name}.pt")
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Segmentation des faces de cubes 3D.")
    p.add_argument("--model", choices=sorted(MODELS), default="pointnet")
    p.add_argument("--labels", choices=LABEL_MODES, default="world",
                   help="local : face dans le repère du cube (mal posé après rotation) ; "
                        "world : axe monde le plus proche de la normale")
    p.add_argument("--rotation", choices=ROTATION_MODES, default="so3")
    p.add_argument("--name", default=None, help="nom du run (défaut : modèle_étiquettes_rotation)")
    p.add_argument("--train-cubes", type=int, default=600)
    p.add_argument("--val-cubes", type=int, default=150)
    p.add_argument("--test-cubes", type=int, default=150)
    p.add_argument("--points-per-face", type=int, default=400)
    p.add_argument("--points", type=int, default=1024, help="points échantillonnés par cube")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10, help="arrêt après N époques sans progrès en validation")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    p.add_argument("--threads", type=int, default=4, help="threads CPU pour PyTorch")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--runs-dir", default="runs")
    return p


def main(argv: list[str] | None = None) -> dict:
    return train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
