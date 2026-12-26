# Segmentation des faces d'un cube 3D — PointNet et KPConv

[![CI](https://github.com/yanimohellebi26/segmentation-face-cube/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/segmentation-face-cube/actions/workflows/ci.yml)

> **In English.** Which face of a cube does each point of a 3D cloud belong to? With labels attached to the cube before its rotation, the task cannot be learned: neural networks stay at chance level, 16.2%. With labels fixed in space, KPConv reaches 91.6 ± 0.7% and PointNet 83.1 ± 9.6% over three seeds. Fitting a cube by least squares, with no learning at all, does better than both: 97.7%. The cubes are synthetic. [Compare the predictions](https://segmentation-face-cube.vercel.app/en.html).

**Démo en ligne : [segmentation-face-cube.vercel.app](https://segmentation-face-cube.vercel.app)**. Un bouton applique une des 24 rotations du cube : les points ne bougent pas, les étiquettes posées avant la rotation se permutent, celles posées après restent en place. PointNet tourne dans le navigateur (ONNX Runtime Web) et ses erreurs s'affichent face par face ; le dossier [`demo/`](demo/) contient la page et le modèle exporté.

[![Démo : le même nuage de points déplié en deux patrons, étiqueté avant puis après la rotation](docs/demo_patron.png)](https://segmentation-face-cube.vercel.app)

Segmentation sémantique de nuages de points : pour chaque point d'un cube synthétique bruité et tourné au hasard, prédire la face à laquelle il appartient (6 classes). Deux architectures écrites en PyTorch, sans bibliothèque 3D : **PointNet** avec T-Net (Qi et al., 2017) et une version simplifiée de **KPConv** (Thomas et al., 2019).

![Cube de test en rotation : vérité terrain à gauche, prédiction de PointNet à droite](docs/pointnet_world_so3_rotation.gif)

*Cube de test non vu à l'entraînement (précision médiane du jeu de test, 96,7 %), vérité terrain à gauche, prédiction de PointNet à droite ; seules les faces tournées vers l'observateur sont dessinées.*

## Résultat

| Méthode | Étiquetage | Rotation | Précision (test) | mIoU (test) |
|---|---|---|---|---|
| Ajustement géométrique d'un cube, sans apprentissage | `world` | uniforme sur SO(3) | **97,7 %** | **0,954** |
| KPConv, 3 graines | `world` | uniforme sur SO(3) | 91,6 ± 0,7 % | 0,844 ± 0,011 |
| PointNet + T-Net, 3 graines | `world` | uniforme sur SO(3) | 83,1 ± 9,6 % | 0,718 ± 0,148 |
| PointNet + T-Net, meilleure graine (modèle de la démo) | `world` | uniforme sur SO(3) | 93,9 % | 0,885 |
| Axe dominant de la coordonnée, sans apprentissage | `world` | uniforme sur SO(3) | 55,5 % | 0,384 |
| PointNet + T-Net, 3 graines | `local` | axe Z seulement | 48,0 ± 0,4 % | 0,373 ± 0,016 |
| KPConv, 3 graines | `local` | uniforme sur SO(3) | 16,2 ± 0,6 % | 0,075 ± 0,004 |
| PointNet + T-Net, 3 graines | `local` | uniforme sur SO(3) | 16,2 ± 0,3 % | 0,072 ± 0,014 |
| Code d'origine, 2025 (meilleurs checkpoints PointNet et KPConv) | `local` | aléatoire | 20,7 à 23,7 % *(validation)* | — |

Moyenne ± écart-type sur les graines 0, 1 et 2, qui changent à la fois les poids de départ et les cubes tirés (`python -m cube_seg.summary`).

**KPConv est stable, PointNet non.** Les trois runs de KPConv donnent entre 90,8 et 92,2 %. Ceux de PointNet donnent 93,9, 80,1 et 75,4 % : l'arrêt anticipé a coupé les deux derniers après 22 et 15 époques, alors que la validation oscille encore beaucoup à ce stade. Le 93,9 % est donc un bon tirage, pas la performance habituelle de ce réglage.

**La géométrie fait mieux que PointNet.** Ajuster un cube au nuage par moindres carrés (`cube_seg/baseline.py`, NumPy seul, sans étiquette ni entraînement) donne 97,7 % sur les mêmes 150 cubes, et au moins 94,4 % sur chacun d'eux. Personne n'a donc besoin d'un réseau pour segmenter un cube : le cube sert ici de banc d'essai de l'étiquetage, assez simple pour savoir ce qu'un modèle devrait trouver et donc pour repérer une étiquette mal posée. La règle de l'axe dominant, qui ignore la rotation, situe l'autre extrémité : PointNet a bien appris à tenir compte de l'orientation du cube.

Le hasard est à 16,7 %. Les deux références sont dans [`results/baseline_geometrique.json`](results/baseline_geometrique.json) (`python -m cube_seg.baseline`, moins d'une minute sur CPU). Le chiffre de PointNet vient de [`results/pointnet_world_so3.json`](results/pointnet_world_so3.json) (150 cubes de test, 1 024 points chacun, graine 0) ; il se reproduit avec la commande du run de référence ci-dessous, et la réévaluation du modèle sauvegardé sur CPU (`python -m cube_seg.figures`) redonne 93,9 % et 0,885. Les chiffres de 2025 sont lus dans les checkpoints de 2025, non versionnés ; voir [`experiments/`](experiments/README.md).

![Précision et perte par époque du run pointnet_world_so3 : la précision de validation passe de 39 % à 93 % en 40 époques](docs/pointnet_world_so3_courbes.png)

La courbe de validation oscille fortement pendant la trentaine de premières époques, puis se stabilise quand la décroissance cosinus du taux d'apprentissage arrive à son terme ; les statistiques de normalisation par lot, estimées sur des lots de 16 nuages, en sont une cause probable.

![Vérité terrain, prédiction et points mal classés pour le cube de test de précision médiane](docs/pointnet_world_so3_segmentation.png)

Cube de test de précision médiane (pas le meilleur) : les deux premiers panneaux ne montrent que les faces tournées vers l'observateur, le troisième montre les 34 points mal classés sur 1 024, toutes faces confondues. Sur l'ensemble du test, la moitié des points mal classés sont à moins de 5 % du demi-côté d'une arête, contre 10 % de l'ensemble des points : les erreurs se concentrent près des arêtes, où le bruit gaussien brouille la frontière entre deux faces. Le bruit n'explique pourtant pas tout : l'ajustement géométrique, sur les mêmes points, ne se trompe que sur 2,3 % d'entre eux, contre 6,1 % pour PointNet.

**Pourquoi un tel écart.** Le code d'origine étiquetait chaque point par l'indice de sa face *avant* la rotation aléatoire. Or un cube a 24 rotations qui le laissent invariant : deux tirages qui ne diffèrent que par l'une d'elles donnent le même nuage de points avec des étiquettes permutées. L'étiquette n'était donc pas une fonction de ce que le réseau voit, et aucun modèle ne pouvait dépasser le hasard de beaucoup. Le plafond attendu dépend de la rotation : le hasard (16,7 %) quand elle est uniforme sur SO(3), environ 50 % quand elle se limite à l'axe Z, car les faces +Z et −Z restent alors identifiables et seules les quatre faces latérales sont indiscernables. Les runs le confirment : 16,2 % sur SO(3) pour les deux architectures, et 48,0 % autour de Z. L'étiquetage `world` attribue à chaque face l'axe du repère monde (±X, ±Y, ±Z) le plus proche de sa normale *après* rotation : il ne dépend que de la géométrie observée, et la tâche devient apprenable. Contrepartie : quand le cube est tourné d'environ 45° autour d'un axe, deux faces peuvent partager la même étiquette, et un cube ne contient alors pas les six classes.

![Même nuage de points tiré avec la rotation R ou R·S : l'étiquetage local donne des couleurs différentes aux mêmes faces, l'étiquetage world des couleurs identiques](docs/etiquetage_local_vs_world.png)

Le schéma ci-dessus est calculé, pas dessiné à la main : les deux colonnes contiennent exactement les mêmes points (vérifié par `tests/test_figures.py`). Avec l'étiquetage `local`, la face de devant à gauche est « +X » dans un tirage et « −Y » dans l'autre ; le réseau ne peut pas savoir laquelle prédire.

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
node --test tests/demo_cube.test.mjs tests/demo_patron.test.mjs tests/demo_textes.test.mjs   # démo web : générateur, patron, textes
ruff check .   # lint, comme la CI (.github/workflows/ci.yml)

# Essai rapide sur CPU : 2 époques sur 32 cubes, pour vérifier que tout tourne
python -m cube_seg.train --train-cubes 32 --val-cubes 8 --test-cubes 8 --epochs 2 --device cpu --name essai

# Run de référence (environ 50 s sur une RTX 4070 portable, bien plus long sur CPU)
python -m cube_seg.train --model pointnet --labels world --rotation so3

# Variantes : KPConv, étiquetage d'origine, rotation autour de Z seulement
python -m cube_seg.train --model kpconv --labels world --rotation so3
python -m cube_seg.train --model pointnet --labels local --rotation so3
python -m cube_seg.train --model pointnet --labels local --rotation z

# Références sans apprentissage (axe dominant, ajustement d'un cube) sur le même jeu de test
python -m cube_seg.baseline

# Exporter des cubes au format texte « x y z label » (un fichier par cube)
python -m cube_seg.generator --n 100 --out data/cubes

# Figures de docs/ à partir d'un run entraîné (réévalue le modèle sur CPU, quelques secondes)
python -m cube_seg.figures --run pointnet_world_so3
```

Chaque run écrit `results/<run>.json` (configuration, historique par époque, précision, IoU par face, matrice de confusion sur le test) et `runs/<run>.pt` (poids du meilleur modèle en validation, non versionnés). `python -m cube_seg.train --help` liste toutes les options. `bash scripts/reproduce.sh` enchaîne les cinq configurations de comparaison avec trois graines (GPU conseillé), puis `python -m cube_seg.summary` en tire le tableau moyenne ± écart-type.

Les données sont générées en mémoire à chaque run, avec une graine fixe : rien à télécharger.

## Structure

```
cube_seg/
  generator.py   génération des cubes (bruit, échelle, densité, rotation) et des deux étiquetages
  dataset.py     Dataset PyTorch : sous-échantillonnage à 1 024 points, normalisation
  models.py      PointNetSeg (T-Net + caractéristiques locales et globales) et KPConvSeg
  train.py       entraînement, arrêt anticipé, évaluation (précision, IoU, confusion)
  baseline.py    références sans apprentissage : axe dominant et ajustement d'un cube
  summary.py     moyenne et écart-type des runs répétés sur plusieurs graines
  figures.py     courbes d'entraînement, rendu de segmentation, GIF et schéma de docs/
demo/            page web en français (index.html) et en anglais (en.html) : cube.js (générateur), patron.js (24 rotations, dépliage), textes.js, app.js, modèle ONNX
tests/           tests JavaScript de la démo et tests pytest du générateur, du dataset, des modèles, des références, des figures et d'un run complet
results/         métriques des runs cités
docs/            figures du README
scripts/         reproduction des runs
experiments/     code d'origine (2025), conservé pour l'historique
```

## Historique

Le projet a d'abord été écrit en juin–juillet 2025, sous forme de scripts indépendants conservés dans [`experiments/`](experiments/README.md) :

1. **Génération des données** : trois générateurs de cubes (bruit gaussien, densité variable, renforcement des bords, rotation aléatoire ou limitée à l'axe Z), un fichier texte `x y z label` par cube.
2. **PointNet** : d'abord un MLP point par point, puis PointNet avec T-Net (caractéristiques locales et globales), validation, arrêt anticipé et courbes.
3. **KPConv** : trois versions successives d'une convolution à points noyaux écrite à la main, avec checkpoints et métriques.

Tous ces modèles plafonnaient entre 21 et 24 % de précision en validation. Le diagnostic (étiquetage mal posé, pas architecture insuffisante) et sa correction ont conduit au paquet `cube_seg/` actuel, qui reprend PointNet + T-Net et KPConv dans un code unique, testé et reproductible.

## Licence

MIT, voir [`LICENSE`](LICENSE).
