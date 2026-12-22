"""Tableau Markdown moyenne ± écart-type des runs répétés sur plusieurs graines.

Lit les ``results/<modèle>_<étiquettes>_<rotation>_seed<graine>.json`` écrits par
``scripts/reproduce.sh``. La graine change l'initialisation du réseau et les cubes
d'entraînement, de validation et de test : l'écart-type couvre les deux.

    python -m cube_seg.summary
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Meilleure précision attendue pour un étiquetage « local », où des faces sont
# indiscernables : 1/6 si les 6 le sont, (2 + 4 × 1/4) / 6 si +Z et -Z restent identifiables.
LOCAL_CEILINGS = {"so3": 1 / 6, "z": 1 / 2}


def _fr(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def summarize(results_dir: Path) -> list[dict]:
    """Une ligne par configuration : graines, moyenne et écart-type (n - 1) sur le test."""
    groups = defaultdict(list)
    for path in sorted(results_dir.glob("*_seed*.json")):
        run = json.loads(path.read_text())
        cfg = run["config"]
        groups[cfg["model"], cfg["labels"], cfg["rotation"]].append((cfg["seed"], run["test"]))
    rows = []
    for (model, labels, rotation), runs in groups.items():
        row = {"model": model, "labels": labels, "rotation": rotation, "seeds": sorted(seed for seed, _ in runs)}
        for metric in ("accuracy", "miou"):
            values = [test[metric] for _, test in runs]
            row[metric] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
        rows.append(row)
    return sorted(rows, key=lambda r: -r["accuracy"])


def to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Modèle | Étiquetage | Rotation | Graines | Précision (test) | mIoU (test) | Plafond attendu |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ceiling = LOCAL_CEILINGS.get(r["rotation"]) if r["labels"] == "local" else None
        lines.append(
            f"| {r['model']} | `{r['labels']}` | {r['rotation']} | {len(r['seeds'])} "
            f"| {_fr(100 * r['accuracy'], 1)} ± {_fr(100 * r['accuracy_std'], 1)} % "
            f"| {_fr(r['miou'], 3)} ± {_fr(r['miou_std'], 3)} "
            f"| {_fr(100 * ceiling, 1) + ' %' if ceiling else '—'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Moyenne et écart-type des runs par configuration.")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args(argv)
    rows = summarize(Path(args.results_dir))
    if not rows:
        raise SystemExit(f"aucun fichier *_seed*.json dans {args.results_dir}/ : lancer scripts/reproduce.sh")
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
