# Segmentation de Faces de Cube — PointNet

Projet de **segmentation de parties** (faces) sur des nuages de points 3D représentant des **cubes** en utilisant **PointNet** et **KPConv**.

## Objectif

Entraîner un réseau de neurones à segmenter chaque face d'un cube 3D à partir d'un nuage de points — tâche de segmentation sémantique sur objets synthétiques.

## Structure

```
├── cube_generator.py              # Génération de cubes 3D annotés
├── cube_generate2.py / generecube.py
├── dataset.py / CubeDataset0.py   # Dataset PyTorch
├── pointnet_cube_seg.pth          # Modèle PointNet entraîné
├── main.py                        # Point d'entrée
├── train.py / entrainement.py     # Scripts d'entraînement
├── kpconv_version1.py             # Variante KPConv
├── requirements.txt
└── training_curves*.png           # Courbes d'entraînement
```

## Installation

```bash
pip install -r requirements.txt
```

## Entraînement

```bash
python train.py
```

## Technologies

`Python` · `PyTorch` · `PointNet` · `KPConv` · Segmentation 3D
