#!/usr/bin/env bash
# One command, case -> fur: PatchLocks on the registered mesh (R1), then 3D Gaussian strand splatting colours and fine-tunes it.
#   bash pipeline/run.sh <case dir> <run dir> [GPUs in nvidia-smi order, e.g. 0 or 0,1; default all]
# Run from the PatchLocks checkout root after the overlay (README). Steps (each is skipped when its output exists):
#   0 labels   per-face body parts of the mesh (labels.npz in the case), if the case has none
#   1 pass1    PatchLocks (pipeline/groom.sh) on the case's mesh. Only its coat height is used, by step 2.
#   2 reg      register the mesh to the fit views' outlines (splat/fusion/register.py: push what sticks out in, --pull 0.2)
#   3 case     the case on the registered mesh (pipeline/make_reg_case.py; masks opened by 2 px for the silhouette step)
#   4 groom    PatchLocks again, on the registered mesh; the silhouette step uses the opened masks and also scales the face
#   5 bare     eyes and nose found in the fit photos (Grounding DINO) and marked on the mesh
#   6 fit      colour + fine-tune the strands with the 3DGS renderer, on all given GPUs (splat/launch.py); recipe r1t:
#              bounded geometry corrections, whisker-free outline, 4 segments per strand fading to opacity 0.2 at the tip
#   7 export   the fitted strands as a coloured PatchLocks groom (fit/export/groom_splat.npz); scores on the held-out views
# Run dir: pass1/ reg/ case/ groom/ (groom_final.npz = PatchLocks output) bare/ fit/ (log.txt, metrics.json, eval/, export/),
#          logs/ and timing.tsv.
# Environment: PY (PatchLocks env) and SPLAT_PY (3DGS env), see env.sh. Optional:
#   GROOM0=<groom.npz>  a groom on the case's mesh to take the coat height from (skips step 1)
#   PULL=0              registration only pushes in;  REG_EXTRA  more registration flags (case.json "register_outline":
#                       "mask" adds --outline mask: only the mask is the photo outline, e.g. photos with a grey rim)
#   FIT_EXTRA           more fit flags;  CACHE_VIEWS  fit views whose projection stays on the GPU (default 64; 16 when a
#                       card under 24 GB gets more than 400 views);  BARE=0  no eyes / nose marks (and no bare soles)
set -uo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source env.sh
C=$(realpath "${1:?case dir}"); R=$(realpath -m "${2:?run dir}")
G=${3:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
G1=${G%%,*}; NG=$(tr ',' '\n' <<< "$G" | grep -c .)
mkdir -p "$R/logs"; T=$R/timing.tsv
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
info() { $PY -c "import json,os,sys; p=os.path.join(sys.argv[1],'case.json'); d=json.load(open(p)) if os.path.exists(p) else {}; print(d.get(sys.argv[2], sys.argv[3]))" "$C" "$1" "$2"; }
step() {   # step <name> <command...>: timed, log in logs/<name>.log, stops the run on failure
  local name=$1; shift; local t0; t0=$(date +%s.%N)
  "$@" > "$R/logs/$name.log" 2>&1; local rc=$?
  printf "%s\t%.1f\t%s\n" "$name" "$(echo "$(date +%s.%N) - $t0" | bc)" "$rc" | tee -a "$T"
  [[ $rc == 0 ]] || { echo "[$name] failed, see $R/logs/$name.log"; tail -5 "$R/logs/$name.log"; exit 1; }
}
echo "case $C ($(info name "$(basename "$C")")) -> $R, GPUs $G (single-GPU steps on $G1)"

# 0 body parts
[[ -f $C/labels.npz ]] || step labels $PY pipeline/labels.py "$C"

# 1 coat height for the registration
if [[ -n ${GROOM0:-} ]]; then
  GROOM0=$(realpath "$GROOM0"); echo "coat height from $GROOM0"
else
  GROOM0=$R/pass1/groom_final.npz
  [[ -f $GROOM0 ]] || step pass1 env CASE="$C" OUT="$R/pass1" GPU="$G1" SKIP_DONE=1 bash pipeline/groom.sh
fi

# 2 registration, 3 the registered case
OUTLINE=$(info register_outline "")
REGARGS=(--pull "${PULL:-0.2}" --no-groom)
[[ -n $OUTLINE ]] && REGARGS+=(--outline "$OUTLINE")
[[ -f $R/reg/furless.obj ]] || step reg env CUDA_VISIBLE_DEVICES="$G1" $SPLAT_PY splat/fusion/register.py "$C" --groom "$GROOM0" \
  --out "$R/reg" "${REGARGS[@]}" ${REG_EXTRA:-}
grep -m1 "whole body" "$R/logs/reg.log" 2>/dev/null | sed 's/  */ /g'
[[ -f $R/case/geodesic_patchpack.npz ]] || step case $PY pipeline/make_reg_case.py --case "$C" --mesh "$R/reg/furless.obj" \
  --data "$C/fit_views_ho" --out "$R/case" --open-px 2

# 4 PatchLocks on the registered mesh (R1)
GROOM=$R/groom/groom_final.npz
[[ -f $GROOM ]] || step groom env CASE="$R/case" OUT="$R/groom" DATA_DIR="$C/fit_views_ho" SIL_DATA="$R/case/fit_views_open" \
  SIL_FACE=keep GPU="$G1" SKIP_DONE=1 bash pipeline/groom.sh
MESH=$R/case/furless.obj

# 5 eyes and nose
BARE_ARGS=()
if [[ ${BARE:-1} != 0 ]]; then
  [[ -f $R/bare/bare.npz ]] || step bare env CUDA_VISIBLE_DEVICES="$G1" $SPLAT_PY splat/fusion/bare.py "$C" --mesh "$MESH" --out "$R/bare"
  BARE_ARGS=(--bare "$R/bare/bare.npz" --bare-soles)
fi

# 6 3DGS colour + fine-tune (r1t), 7 export
GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$G1" 2>/dev/null | head -1)
NFIT=$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['fit']))" "$C/splits.json")
CACHE=${CACHE_VIEWS:-$([[ -n $GMEM && $GMEM -lt 24000 && $(( (NFIT + NG - 1) / NG )) -gt 400 ]] && echo 16 || echo 64)}
R1T=(--min-scale 1 --tangent-tips --lr-comb 0.01 --comb-smooth 0.02 --dir-weight 0.1 --res-decay 1e-4 --tip-bound 0.15 --thin-px 2
     --levels 4 --tip-opacity 0.2 --gate-px 0.2 --gate-vertex-px 2)
[[ -f $R/fit/metrics.json ]] || step fit $SPLAT_PY splat/launch.py --gpus "$G" --logdir "$R/logs/fit" splat/fusion/fit.py "$C" \
  --groom "$GROOM" --mesh "$MESH" --out "$R/fit" "${R1T[@]}" "${BARE_ARGS[@]}" --cache-views "$CACHE" ${FIT_EXTRA:-}
[[ -f $R/fit/export/groom_splat.npz ]] || step export env CUDA_VISIBLE_DEVICES="$G1" $SPLAT_PY splat/fusion/export.py --fit "$R/fit"
grep "EVAL final" "$R/fit/log.txt" | tail -1
awk -F'\t' '{s += $2} END {printf "TOTAL\t%.1f s (%.1f min)\n", s, s / 60}' "$T"
echo "RUN_DONE $R"
