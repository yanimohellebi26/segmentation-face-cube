"""Export ONNX d'un modèle entraîné, pour la démo web (inférence dans le navigateur).

Exemple ::

    python -m cube_seg.export_onnx                       # runs/pointnet_world_so3.pt -> demo/model.onnx

Lit ``runs/<run>.pt`` et ``results/<run>.json`` (écrits par ``python -m cube_seg.train``),
exporte le modèle pour une entrée de forme fixe ``(1, points, 3)``, puis, si onnxruntime
est installé, compare les logits ONNX et PyTorch sur tout le jeu de test du run et
recalcule la précision obtenue avec ONNX. ``demo/model.onnx`` est versionné, pour que la démo
se déploie telle quelle sans les poids PyTorch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def export(model: nn.Module, out: str | Path, num_points: int = 1024, opset: int = 17) -> Path:
    """Écrit ``model`` au format ONNX : entrée ``points`` (1, num_points, 3), sortie ``logits``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.zeros(1, num_points, 3),),
            str(out),
            input_names=["points"],
            output_names=["logits"],
            opset_version=opset,
            dynamo=False,
        )
    return out


def onnx_logits(path: str | Path, clouds: np.ndarray) -> np.ndarray:
    """Logits ONNX Runtime (CPU) pour des nuages ``(B, N, 3)``, un nuage à la fois."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate(
        [session.run(["logits"], {"points": cloud[None].astype(np.float32)})[0] for cloud in clouds]
    )


def main(argv: list[str] | None = None) -> None:
    from cube_seg.figures import _load_run

    parser = argparse.ArgumentParser(description="Export ONNX d'un run entraîné, pour la démo web.")
    parser.add_argument("--run", default="pointnet_world_so3")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="demo/model.onnx")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    result, model, test_ds = _load_run(args.run, Path(args.results_dir), Path(args.runs_dir))
    out = export(model, args.out, num_points=result["config"]["points"])
    print(f"{out} ({out.stat().st_size / 1e6:.1f} Mo)")

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("onnxruntime absent : vérification ONNX / PyTorch sautée")
        return
    clouds = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
    truth = torch.stack([test_ds[i][1] for i in range(len(test_ds))]).numpy()
    with torch.no_grad():
        ref = model(clouds).numpy()
    got = onnx_logits(out, clouds.numpy())
    acc_torch = (ref.argmax(-1) == truth).mean()
    acc_onnx = (got.argmax(-1) == truth).mean()
    print(f"écart max des logits ONNX / PyTorch : {np.abs(got - ref).max():.2e} sur {len(clouds)} cubes de test")
    print(f"précision sur le test : PyTorch {acc_torch:.4f}, ONNX {acc_onnx:.4f}")


if __name__ == "__main__":
    main()
