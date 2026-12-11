# Segmentation des faces d'un cube 3D — PointNet et KPConv

[![CI](https://github.com/yanimohellebi26/segmentation-face-cube/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/segmentation-face-cube/actions/workflows/ci.yml)

Segmentation sémantique de nuages de points : pour chaque point d'un cube synthétique bruité et tourné au hasard, prédire la face à laquelle il appartient (6 classes). Deux architectures écrites en PyTorch, sans bibliothèque 3D : **PointNet** avec T-Net (Qi et al., 2017) et une version simplifiée de **KPConv** (Thomas et al., 2019).

## Résultat

| Modèle | Étiquetage | Rotation | Précision (test) | mIoU (test) |
|---|---|---|---|---|
| PointNet + T-Net, 40 époques | `world` | uniforme sur SO(3) | **93,9 %** | **0,885** |
| Code d'origine, 2025 (meilleurs checkpoints PointNet et KPConv) | `local` | aléatoire | 20,7 à 23,7 % *(validation)* | — |

Le hasard est à 16,7 %. Le premier chiffre vient de [`results/pointnet_world_so3.json`](results/pointnet_world_so3.json) (150 cubes de test, 1 024 points chacun, graine 0) ; il se reproduit avec la commande du run de référence ci-dessous. Les seconds sont lus dans les checkpoints de 2025, non versionnés ; voir [`experiments/`](experiments/README.md).

**Pourquoi un tel écart.** Le code d'origine étiquetait chaque point par l'indice de sa face *avant* la rotation aléatoire. Or un cube a 24 rotations qui le laissent invariant : deux tirages qui ne diffèrent que par l'une d'elles donnent le même nuage de points avec des étiquettes permutées. L'étiquette n'était donc pas une fonction de ce que le réseau voit, et aucun modèle ne pouvait dépasser le hasard de beaucoup. L'étiquetage `world` attribue à chaque face l'axe du repère monde (±X, ±Y, ±Z) le plus proche de sa normale *après* rotation : il ne dépend que de la géométrie observée, et la tâche devient apprenable. Contrepartie : quand le cube est tourné d'environ 45° autour d'un axe, deux faces peuvent partager la même étiquette, et un cube ne contient alors pas les six classes.

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/yanimohellebi26/segmentation-face-cube.git
cd segmentation-face-cube
python -m venv .venv
source .venv/bin/activate
# Facultatif, sans GPU : PyTorch CPU, bien plus léger que la version CUDA
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Utilisation

```bash
# Tests (quelques secondes sur CPU)
pip install -r requirements-dev.txt
pytest -q
ruff check .   # lint, comme la CI (.github/workflows/ci.yml)

# Essai rapide sur CPU : 2 époques sur 32 cubes, pour vérifier que tout tourne
python -m cube_seg.train --train-cubes 32 --val-cubes 8 --test-cubes 8 --epochs 2 --device cpu --name essai

# Run de référence (environ 50 s sur une RTX 4070 portable, bien plus long sur CPU)
python -m cube_seg.train --model pointnet --labels world --rotation so3

# Variantes : KPConv, étiquetage d'origine, rotation autour de Z seulement
python -m cube_seg.train --model kpconv --labels world --rotation so3
python -m cube_seg.train --model pointnet --labels local --rotation so3
python -m cube_seg.train --model pointnet --labels local --rotation z

# Exporter des cubes au format texte « x y z label » (un fichier par cube)
python -m cube_seg.generator --n 100 --out data/cubes
```

Chaque run écrit `results/<run>.json` (configuration, historique par époque, précision, IoU par face, matrice de confusion sur le test) et `runs/<run>.pt` (poids du meilleur modèle en validation, non versionnés). `python -m cube_seg.train --help` liste toutes les options. `bash scripts/reproduce.sh` enchaîne les cinq runs de comparaison.

Les données sont générées en mémoire à chaque run, avec une graine fixe : rien à télécharger.

## Structure

```
cube_seg/
  generator.py   génération des cubes (bruit, échelle, densité, rotation) et des deux étiquetages
  dataset.py     Dataset PyTorch : sous-échantillonnage à 1 024 points, normalisation
  models.py      PointNetSeg (T-Net + caractéristiques locales et globales) et KPConvSeg
  train.py       entraînement, arrêt anticipé, évaluation (précision, IoU, confusion)
tests/           tests pytest du générateur, du dataset, des modèles et d'un run complet
results/         métriques des runs cités
scripts/         reproduction des runs
experiments/     code d'origine (2025), conservé pour l'historique
```
