#!/usr/bin/env bash
# The showcase page with the live viewer: every animal of a runs folder (pipeline/run.sh outputs), on one GPU.
#   bash showcase/serve.sh <runs dir> <site dir (site_assets.py output)> [port, default 8770]
# then open http://127.0.0.1:<port>/ (the plain full-window viewer stays at /classic). GPU: CUDA_VISIBLE_DEVICES (default 0).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source env.sh
R=$(realpath "${1:?runs dir}"); SITE=$(realpath "${2:?site dir}"); PORT=${3:-8770}
SHOW=()
for spec in "beagle:比格犬:beagle_fb beagle" "cat:猫:cat_fb cat" "fox:狐狸:fox" "panda:熊猫:panda_fb panda" "whiteTiger:白虎:whiteTiger"; do
  id=${spec%%:*}; rest=${spec#*:}; zh=${rest%%:*}
  for d in ${rest#*:}; do
    if [[ -f $R/$d/fit/appearance.pt ]]; then SHOW+=(--show "$id:$zh:r1t:PatchLocks + 3DGS:$R/$d/fit"); break; fi
  done
done
[[ ${#SHOW[@]} -gt 0 ]] || { echo "no fits under $R"; exit 1; }
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} exec $SPLAT_PY splat/fusion/showcase.py --site "$SITE" --port "$PORT" --warm fox \
  --hero cat=0006 --hero beagle=0006 "${SHOW[@]}"
