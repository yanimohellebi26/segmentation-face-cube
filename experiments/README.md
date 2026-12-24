# Historique des expériences (juin–juillet 2025)

Code d'origine du projet, conservé pour l'historique. **Il n'est plus maintenu et ne se lance pas tel quel** ; le code à utiliser est dans [`cube_seg/`](../cube_seg).

| Dossier | Contenu | État |
|---|---|---|
| `genrecube/` | Trois générateurs de cubes (`cube_generator.py`, `generecube.py` avec densité renforcée sur les bords, `cube_generate2.py` avec rotation limitée à ±π/8 autour de Z) | fonctionnent |
| `pointnet/` | `entrainement.py` (MLP point par point), `entrainement0.py` (PointNet + T-Net, un seul batch), `entrainement2.py` (PointNet complet, validation, arrêt anticipé, menu interactif) | `entrainement0.py` importe `CubeDataset` au lieu de `CubeDataset0` ; `entrainement.py` attend `data/train`, `data/val`, `data/test` |
| `kpconv/` | Première convolution KPConv écrite à la main | `kpconvtrain.py` importe `kpconv.dataset`, qui n'existe pas |
| `kpconvversion2/` | Trois versions de KPConv, entraînement, courbes et métriques | `train.py` importe un module `kpconv` absent ; `main.py` cherche `kpconv_model.py`, absent aussi |
| `figures/` | Courbes d'entraînement et visualisation d'un cube exporté de Blender | — |

## Ce que montrent ces runs

Tous les modèles sauvegardés à l'époque plafonnent entre 21 et 24 % de précision en validation, pour un hasard à 16,7 % (6 classes) :

| Checkpoint (non versionné) | Meilleure précision en validation |
|---|---|
| `model/final_pointnet_20250626_184745.pth` (PointNet + T-Net, 109 époques) | 23,7 % |
| `model/improved_pointnet_20250626_183807.pth` | 21,5 % |
| `kpconvversion2/checkpoints/best_model_optimized.pth` | 22,4 % |
| `kpconvversion2/checkpoints/training_metrics.json` (50 époques) | 22,6 % |
| `kpconvversion2/best_working_model.pth` | 20,7 % |

La cause n'est pas l'architecture mais l'étiquetage : chaque face reçoit l'indice qu'elle avait *avant* une rotation aléatoire. Un cube possède 24 rotations qui le laissent invariant ; deux tirages qui ne diffèrent que par l'une d'elles produisent le même nuage de points avec des étiquettes permutées. L'étiquette n'est donc pas une fonction du nuage observé et aucun modèle ne peut dépasser le hasard de beaucoup (avec une rotation limitée à l'axe Z, +Z et −Z restent identifiables et le plafond monte vers 50 %). Le léger excédent au-dessus de 16,7 % vient vraisemblablement du tirage des rotations par angles d'Euler uniformes, qui n'est pas uniforme sur SO(3) et laisse filtrer un peu d'information.

`cube_seg/` garde l'étiquetage d'origine (`--labels local`) et ajoute un étiquetage bien posé (`--labels world`) : voir le [README principal](../README.md). Le test `tests/test_generator.py::test_local_labels_are_ambiguous_but_world_labels_are_not` vérifie l'ambiguïté sur les étiquettes ; les runs `--labels local` relancés avec le nouveau code confirment ces plafonds : 16,2 % sur SO(3) pour PointNet et KPConv, 48,0 % autour de Z (`scripts/reproduce.sh`, 5 configurations × 3 graines).
