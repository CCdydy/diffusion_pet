#!/usr/bin/env bash
# Everything the project page needs, from finished runs of pipeline/run.sh: pictures of the pipeline steps (on the cat),
# the demo video with English and Chinese captions, the page's loop, the paper's figures and the page itself.
#   bash showcase/build.sh <runs dir> <cases dir> <out dir> [GPU, default 0]
# <runs dir> holds one run per animal (beagle_fb or beagle, cat_fb or cat, fox, panda_fb or panda, whiteTiger), <cases dir>
# the cases they were made from. Writes <out>/pipeline_cat/ (step pictures), <out>/video/{demo_en,demo_zh,loop}.mp4 and
# <out>/site/ (open site/index.html as a file for the recorded version, or bash showcase/serve.sh <runs> <out>/site for the
# live one). PAPER_SRC=<paper source folder with Figures/> adds the paper's figures (showcase/paper_figs.py, needs pdftoppm).
# Needs PY (PatchLocks env: trimesh, pyrender) and SPLAT_PY (3DGS env), see env.sh, and ffmpeg with libx264 (FFMPEG).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source env.sh
R=$(realpath "${1:?runs dir}"); C=$(realpath "${2:?cases dir}"); OUT=$(realpath -m "${3:?out dir}")
export CUDA_VISIBLE_DEVICES=${4:-0} PYOPENGL_PLATFORM=egl
FF=${FFMPEG:-ffmpeg}
CAT=$R/cat_fb; [[ -d $CAT ]] || CAT=$R/cat
mkdir -p "$OUT/pipeline_cat" "$OUT/video" "$OUT/site"
$PY showcase/mesh_views.py --run "$CAT" --case "$C/cat" --view 0006 --out "$OUT/pipeline_cat" --scale 1.0
$PY showcase/patch_views.py --run "$CAT" --view 0006 --out "$OUT/pipeline_cat/patches"
$SPLAT_PY showcase/strand_views.py --fit "$CAT/fit" --views 0006 --out "$OUT/pipeline_cat" --scale 1.0
for L in en zh; do
  $SPLAT_PY showcase/video.py --lang $L --runs "$R" --cases "$C" --assets "$OUT/pipeline_cat" --out "$OUT/video/demo_$L.mp4" --ffmpeg "$FF"
done
$SPLAT_PY showcase/video.py --runs "$R" --cases "$C" --assets "$OUT/pipeline_cat" --out "$OUT/video/loop.mp4" --only wind --clean --crf 22 --ffmpeg "$FF"
cp showcase/site/index.html "$OUT/site/index.html"
$SPLAT_PY showcase/site_assets.py --runs "$R" --cases "$C" --pipeline "$OUT/pipeline_cat" --out "$OUT/site" \
  --video "$OUT/video/demo_zh.mp4" --video-en "$OUT/video/demo_en.mp4" --loop "$OUT/video/loop.mp4"
for L in en zh; do
  "$FF" -loglevel error -y -ss 3.5 -i "$OUT/video/demo_$L.mp4" -frames:v 1 -q:v 3 "$OUT/site/assets/poster_$L.jpg"
done
if [[ -n ${PAPER_SRC:-} ]]; then $SPLAT_PY showcase/paper_figs.py --src "$PAPER_SRC" --out "$OUT/site"; fi
echo "done: $OUT/site/index.html"
