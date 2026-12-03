#!/usr/bin/env bash
# PatchLocks groom of one case with its frozen configuration (no gradient optimisation):
#    1 roots on the furless mesh (by area)          2 part fields (anatomical root-to-tip prior)
#    3 image flow from the fit views (closed form)   4 sign of the flow   5 smooth directed flow
#    6 surface patch pack (patch frames follow the flow, footprint view selection)   7 view features
#    8 v18 geometry-conditioned diffusion, one sample per patch (10 Heun steps, CFG 1.5)
#    9 strand transfer: every root blends the decoded strands of the 4 nearest patches
#   10 prior length from the coat head (LS2: smoothed within each body part)
#   11 flow alignment (lateral bend x 0.2)   12 3D direction of the visible fur (>= 2 views)   13 bend middle/tip towards it
#   14 silhouette scale (S8: legs and paws only shrink, tail / tail base / ears capped at 1.6x, best input-view IoU kept)
# Run from the PatchLocks checkout root after the overlay (README).
#   CASE=<case dir> OUT=<dir> [GPU=0] bash pipeline/groom.sh
# The case holds furless.obj, geodesic_patchpack.npz, views.txt, fit_views_ho/ (photos, masks, cameras, orientation
# maps of the fit views), patch_region.npz (part of every patch), optionally patch_region_sil.npz (parts used only by
# step 14) and case.json ("strand_radius": constant strand radius in scene units).
# Optional: DATA_DIR (default <case>/fit_views_ho), SIL_DATA (data dir for step 14, default DATA_DIR), SIL_FACE=keep
# (scale the face too; default skip as in B1), MODEL_DIR (default weights/v18), SEED, NROOTS, STEPS, CHUNK, DIR3D=0.
# Output: OUT/groom_final.npz (+ every intermediate, a log per step and OUT/timing.tsv).
set -uo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONDONTWRITEBYTECODE=1
C=$(realpath "${CASE:?}"); D=$(realpath -m "${OUT:?}")
DATA=$(realpath "${DATA_DIR:-$C/fit_views_ho}"); SILDATA=$(realpath "${SIL_DATA:-$DATA}")
R=${MODEL_DIR:-$REPO/weights/v18}
VIEWS=$(tr -d '[:space:]' < "$C/views.txt")
REG=$C/patch_region.npz; SILREG=$C/patch_region_sil.npz; [[ -f $SILREG ]] || SILREG=$REG
R0=${RADIUS:-$($PY -c "import json,os; p='$C/case.json'; print(json.load(open(p)).get('strand_radius', 2e-4) if os.path.exists(p) else 2e-4)")}
SKIPFACE=face; [[ ${SIL_FACE:-skip} == keep ]] && SKIPFACE=none
# B1 samples 32 patches at a time (about 28 GB). Cards under 40 GB use 8 (peak 8.8 GB, same speed). The noise is drawn
# chunk by chunk, so another chunk size gives other, equally valid samples than the frozen B1 runs.
GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | head -1)
CHUNK=${CHUNK:-$([[ -n $GMEM && $GMEM -lt 40000 ]] && echo 8 || echo 32)}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$D"; LOG=$D/timing.tsv; : > "$LOG"
echo "groom: case $C -> $D, GPU ${GPU:-0} (${GMEM:-?} MiB, diffusion chunk $CHUNK), radius $R0, step 14 skips: $SKIPFACE"
step() { local name=$1; shift; [[ -n ${SKIP_DONE:-} && -f $D/.$name.ok ]] && return 0; local t0; t0=$(date +%s.%N)
  "$@" > "$D/$name.log" 2>&1; local rc=$?
  printf "%s\t%.1f\t%s\n" "$name" "$(echo "$(date +%s.%N) - $t0" | bc)" "$rc" | tee -a "$LOG"
  [[ $rc == 0 ]] && touch "$D/.$name.ok" || { echo "[$name] failed, see $D/$name.log"; tail -5 "$D/$name.log"; }; return $rc; }

step roots $PY pipeline/sample_roots.py --mesh "$C/furless.obj" --pack "$C/geodesic_patchpack.npz" --n "${NROOTS:-1200000}" --seed "${SEED:-0}" --out "$D/base.npz" || exit 1
step region_fields $PY pipeline/nf_fields.py --groom "$D/base.npz" --mesh "$C/furless.obj" --pack "$C/geodesic_patchpack.npz" --regions "$REG" --out "$D/fields.npz" || exit 1
step video_flow $PY pipeline/video_orient.py --nf "$DATA" --mesh "$C/furless.obj" --length "$D/fields.npz" --zb_tol "${ZB_TOL:-0.012}" --out "$D/vdir.npz" || exit 1
step flow_sign $PY pipeline/smooth_dir.py --video "$D/vdir.npz" --prior "$D/fields.npz" --mesh "$C/furless.obj" --lam 10 --out "$D/sdir.npz" || exit 1
step flow_field $PY pipeline/flow_reweight.py --vdir "$D/vdir.npz" --sign "$D/sdir.npz" --prior "$D/fields.npz" --mesh "$C/furless.obj" --lam 2 --out "$D/flow_ve.npz" || exit 1
step export_pack $PY patchlocks/deploy/neuralfur_export_surface_patch_dataset.py --pack "$C/geodesic_patchpack.npz" --data_dir "$DATA" --field_pack "$D/flow_ve.npz" \
  --views "$VIEWS" --select footprint --select_min_elev 40 --occlusion --out "$D/surfpack" || exit 1
step pose_features $PY patchlocks/deploy/add_v13_pose_features.py --pack "$D/surfpack/surface_patch_dataset.npz" --overwrite || exit 1
SP=$D/surfpack/surface_patch_dataset.npz
step diffusion $PY diag/v17/infer_v18_surfpack_proposals.py --pack "$SP" --geo_dir "$R" --model "$R/v18_best.pt" --out "$D/prop" --cfg 1.5 --crop_mode patch_bbox \
  --crop_margin 1.2 --save_maps --up 0,1,0 --no_dir_measure --steps "${STEPS:-10}" --chunk "$CHUNK" --dino_amp fp16 --seed "${SEED:-0}" || exit 1
step strand_transfer $PY groom/texel_groom_v18.py --groom "$D/base.npz" --proposals "$D/prop/v17_surfpack_proposals.npz" --surfpack "$SP" --mix 4 \
  --root_flow "$D/flow_ve.npz" --mesh "$C/furless.obj" --seed "${SEED:-0}" --out "$D/groom_mix.npz" || exit 1
step prior_length $PY pipeline/theta_length.py --groom "$D/groom_mix.npz" --proposals "$D/prop/v17_surfpack_proposals.npz" --surfpack "$SP" --radius "$R0" \
  --ls_sigma 1 --ls_k 8 --ls_iters 2 --ls_region 1 --patch_region "$REG" --out "$D/groom_tl.npz" || exit 1
step align_az $PY pipeline/reorient_groom.py --groom "$D/groom_tl.npz" --mesh "$C/furless.obj" --flow "$D/flow_ve.npz" --lateral 0.2 --out "$D/groom_az.npz" || exit 1
# 3D direction only from calibrated views; with fewer than two it cannot be solved and the strands are not bent
D3V=${DIR3D_VIEWS:-$(ls "$DATA/images_2" | sed 's/\.png$//' | paste -sd,)}
if [[ ${DIR3D:-1} == 1 ]] && (( $(tr ',' '\n' <<< "$D3V" | grep -c .) >= 2 )); then
  step dir3d $PY pipeline/dir3d.py --nf "$DATA" --mesh "$C/furless.obj" --flow "$D/flow_ve.npz" --views "$D3V" --out "$D/dir3d.npz" || exit 1
  step bend3d $PY pipeline/bend_to_dir3d.py --groom "$D/groom_az.npz" --mesh "$C/furless.obj" --fields "$D/fields.npz" --dir "$D/dir3d.npz" --out "$D/groom_d3.npz" || exit 1
else
  ln -sfn groom_az.npz "$D/groom_d3.npz"
fi
step sil_scale $PY pipeline/silscale_groom.py --groom "$D/groom_d3.npz" --data_dir "$SILDATA" --mesh "$C/furless.obj" --surfpack "$SP" --mode scale --iters 4 \
  --n0 100 --clip 0.6,1.7 --skip_regions "$SKIPFACE" --shrink_only_regions legs,paws --patch_region "$SILREG" --keep_best 1 \
  --smooth_iters 2 --total_smooth 2 --cap_regions tail,tail_base,ears --cap_total 1.6 --out "$D/groom_final.npz" || exit 1
awk -F'\t' '{s += $2} END {printf "TOTAL\t%.1f s (%.1f min)\n", s, s / 60}' "$LOG" | tee -a "$LOG"
echo "GROOM_READY $D/groom_final.npz"
