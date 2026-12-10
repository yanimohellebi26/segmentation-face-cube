#!/usr/bin/env bash
# Rejoue les runs de référence (40 époques chacun, graine 0) et écrit results/<run>.json.
# À lancer sur une machine avec GPU : le run PointNet « world » prend environ 50 s
# sur une RTX 4070 portable, beaucoup plus sur CPU.
#
#   pointnet_world_so3 : tâche bien posée (chiffre cité dans le README)
#   pointnet_local_so3 : étiquetage du code d'origine, mal posé après rotation
#   pointnet_local_z   : idem, rotation limitée à l'axe Z
#   kpconv_world_so3   : KPConv simplifié sur la tâche bien posée
#   kpconv_local_so3   : KPConv simplifié sur l'étiquetage d'origine
set -euo pipefail
cd "$(dirname "$0")/.."

python -u -m cube_seg.train --model pointnet --labels world --rotation so3
python -u -m cube_seg.train --model pointnet --labels local --rotation so3
python -u -m cube_seg.train --model pointnet --labels local --rotation z
python -u -m cube_seg.train --model kpconv   --labels world --rotation so3
python -u -m cube_seg.train --model kpconv   --labels local --rotation so3
