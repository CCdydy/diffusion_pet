#!/usr/bin/env bash
# One NeuralFur case (the input of pipeline/groom.sh, R1 and the 3DGS fit) from public data only:
#
#   bash pipeline/prepare/prepare_neuralfur.sh <animal> <neuralfur_release_dir> <out_case_dir>
#
#   animal                 beagle | cat | fox | panda | whiteTiger
#   neuralfur_release_dir  the extracted NeuralFur results: beagle_dog/ cat/ fox/ panda/ whiteTiger/, each with
#                          furless_reshaped.obj (panda: furless.obj) and neus.obj
#   out_case_dir           the case directory to write (see build_case.py for its contents)
#
# The panda is not taken from ARTEMIS: NeuralFur ships processed views of it (panda_processed_GH2/walk, the data
# link of the NeuralFur README). They are looked for under the release dir and its parents, or given as
# PANDA_VIEWS=<dir>. The other four animals fetch one ARTEMIS frame (HTTP ranges, 20-35 MB).
#
# Steps (each skipped when its output exists; everything below <out_case_dir>/source):
#   1 fetch the ARTEMIS frame named by the NeuralFur README           source/raw
#   2 import: images, masks (alpha >= 8), orientation maps, cameras  source/import          (import_artemis_dfa.py)
#   3 mesh -> camera-world transform: the shipped one (data/neuralfur/<animal>_furless_to_world.npz), or with
#     REGISTER=1 a new silhouette registration (register_neus.py, or _nf_register.py for cat and whiteTiger)
#                                                                      source/registration
#   4 mesh -> clip matrices with the transform baked in               source/import cameras  (_nf_rebake_matrices.py)
#   5 geodesic patch pack with the paper's parameters (animals.py)    source/geopatch        (build_geodesic_patchpack.py)
#   6 case assembly, orientation maps, splits, cameras, *_ho copies, case.json, part labels, labels.npz (build_case.py)
#
# Options (environment): PATCHLOCKS=<PatchLocks checkout> (default: this repo root, i.e. the overlay), PY,
#   REGISTER=1, SURFPACK=1 (also export the surface patch dataset of the fit views), RAW=<already fetched frame>.
# CPU only, about half a minute per animal. Disk: about 1.1 GB per case (the orientation confidence maps are
# full-resolution float32, as in the paper's cases), 0.75 GB for the panda (its views stay in the NeuralFur data);
# SURFPACK=1 adds about 1 GB.
set -euo pipefail
HERE=$(cd "$(dirname "$(realpath "$0")")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
source "$ROOT/env.sh"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
A=${1:?animal}; REL=$(realpath "${2:?neuralfur_release_dir}"); C=$(realpath -m "${3:?out_case_dir}")
PL=$(realpath "${PATCHLOCKS:-$ROOT}"); DEP=$PL/patchlocks/deploy
for t in import_artemis_dfa.py _nf_register.py _nf_rebake_matrices.py build_geodesic_patchpack.py; do
  [[ -f $DEP/$t ]] || { echo "missing $DEP/$t: run from the PatchLocks checkout after the overlay, or set PATCHLOCKS"; exit 1; }
done
CFG=$("$PY" "$HERE/animals.py" "$A") || exit 1
eval "$CFG"
MESH=$REL/$NF_RELEASE/$NF_MESH
[[ -f $MESH ]] || { echo "missing $MESH (NeuralFur results dir?)"; exit 1; }
S=$C/source; mkdir -p "$S"
echo "== $A: release $REL/$NF_RELEASE, case $C"

FLIP=()
if [[ $A == panda ]]; then
  VIEWS=${PANDA_VIEWS:-}
  if [[ -z $VIEWS ]]; then
    for d in "$REL" "$REL/.." "$REL/../.." "$REL/../../.."; do
      for sub in "$ART_VIEWS" "data/$ART_VIEWS" "data/Artemis/$ART_VIEWS" "extracted/data/Artemis/$ART_VIEWS"; do
        [[ -f $d/$sub/3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl ]] && { VIEWS=$(realpath "$d/$sub"); break 2; }
      done
    done
  fi
  [[ -n $VIEWS ]] || { echo "NeuralFur's processed panda views ($ART_VIEWS) not found; set PANDA_VIEWS=<dir>"; exit 1; }
  echo "panda views: $VIEWS (NeuralFur processing; cameras flipped to pixel y down)"
  FLIP=(--flip_y)
else
  RAWD=${RAW:-$S/raw}
  # 1 fetch
  "$PY" "$HERE/fetch_artemis_frame.py" --zip "$ART_ZIP" --motion "$ART_MOTION" --frame "$ART_FRAME" --out "$RAWD"
  FRAME=$RAWD/img/$ART_MOTION/$ART_FRAME
  # 2 import
  VIEWS=$S/import
  [[ -f $VIEWS/import_manifest.json ]] || "$PY" "$DEP/import_artemis_dfa.py" --raw "$RAWD" --motion "$ART_MOTION" \
      --frame "$ART_FRAME" --out "$VIEWS" --copy
  # 3 transform
  T=$S/registration/_furless_to_world.npz; mkdir -p "$S/registration"
  if [[ ! -f $T ]]; then
    if [[ ${REGISTER:-0} == 1 || ! -f $ROOT/data/neuralfur/${A}_furless_to_world.npz ]]; then
      if [[ $REG_TOOL == neus ]]; then
        "$PY" "$HERE/register_neus.py" --mesh "$REL/$NF_RELEASE/$REG_MESH" --mesh_label "$NF_RELEASE/$REG_MESH" \
          --raw_cams "$RAWD" --img_dir "$FRAME" --out "$S/registration" --W "$REG_W" --H "$REG_H"
      else
        "$PY" "$DEP/_nf_register.py" --furless "$REL/$NF_RELEASE/$REG_MESH" --raw_cams "$RAWD" --img_dir "$FRAME" \
          --out "$S/registration" --W "$REG_W" --H "$REG_H"
      fi
      if [[ -f $ROOT/data/neuralfur/${A}_furless_to_world.npz ]]; then
        "$PY" - "$T" "$ROOT/data/neuralfur/${A}_furless_to_world.npz" <<'EOF'
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
d = max(float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()) for k in ("scale", "R", "mesh_center", "world_center"))
print("registration vs shipped transform: max difference %.3g" % d)
EOF
      fi
    else
      cp "$ROOT/data/neuralfur/${A}_furless_to_world.npz" "$T"
      echo "transform: shipped data/neuralfur/${A}_furless_to_world.npz (REGISTER=1 recomputes it)"
    fi
  fi
  # 4 cameras with the transform baked in (overwrites the importer's world-frame matrices)
  "$PY" "$DEP/_nf_rebake_matrices.py" --furless_to_world "$T" --raw_cams "$RAWD" \
    --out_pkl "$VIEWS/3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl"
fi

# 5 patch pack
P=$S/geopatch/geodesic_patchpack.npz
if [[ ! -f $P ]]; then
  mkdir -p "$S/geopatch"
  # shellcheck disable=SC2086
  "$PY" "$DEP/build_geodesic_patchpack.py" --mesh "$MESH" --annotations "" --out "$S/geopatch" $PACK_ARGS
fi

# 6 case
SP=(); [[ ${SURFPACK:-0} == 1 ]] && SP=(--surfpack)
"$PY" "$HERE/build_case.py" --animal "$A" --release "$REL" --source "$VIEWS" --pack "$P" --out "$C" \
  --patchlocks "$PL" "${FLIP[@]}" "${SP[@]}"
