#!/usr/bin/env bash
# Rejoue les 5 configurations de comparaison (40 époques chacune) avec 3 graines, écrit
# results/<modèle>_<étiquettes>_<rotation>_seed<graine>.json, puis affiche le tableau
# moyenne ± écart-type (cube_seg/summary.py).
# À lancer sur une machine avec GPU : le run PointNet « world » prend environ 50 s
# sur une RTX 4070 portable, beaucoup plus sur CPU.
#
#   pointnet world so3 : tâche bien posée
#   pointnet local so3 : étiquetage du code d'origine, plafond attendu au hasard (16,7 %)
#   pointnet local z   : idem, rotation limitée à l'axe Z ; +Z et -Z restent identifiables,
#                        plafond attendu vers 50 %
#   kpconv   world so3 : KPConv simplifié sur la tâche bien posée
#   kpconv   local so3 : KPConv simplifié sur l'étiquetage d'origine, plafond au hasard
#
# Variables : SEEDS (défaut "0 1 2"), RESULTS_DIR, RUNS_DIR. Les arguments sont transmis à
# cube_seg.train. Essai rapide sur CPU :
#   SEEDS="0 1" RESULTS_DIR=/tmp/essai RUNS_DIR=/tmp/essai bash scripts/reproduce.sh \
#     --epochs 1 --train-cubes 16 --val-cubes 4 --test-cubes 4 --points 128 --device cpu
set -euo pipefail
cd "$(dirname "$0")/.."

results_dir="${RESULTS_DIR:-results}"
runs_dir="${RUNS_DIR:-runs}"

run() {
  local model="$1" labels="$2" rotation="$3" seed="$4"
  shift 4
  python -u -m cube_seg.train --model "$model" --labels "$labels" --rotation "$rotation" \
    --seed "$seed" --name "${model}_${labels}_${rotation}_seed${seed}" \
    --results-dir "$results_dir" --runs-dir "$runs_dir" "$@"
}

for seed in ${SEEDS:-0 1 2}; do
  run pointnet world so3 "$seed" "$@"
  run pointnet local so3 "$seed" "$@"
  run pointnet local z "$seed" "$@"
  run kpconv world so3 "$seed" "$@"
  run kpconv local so3 "$seed" "$@"
done

python -m cube_seg.summary --results-dir "$results_dir"
