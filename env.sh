# Shared settings, sourced by every shell script (run from the PatchLocks checkout root after the overlay, see README).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Python of the PatchLocks steps: $PY if set, otherwise the first `python` on PATH (the PatchLocks environment).
if [ -z "${PY:-}" ] || [ ! -x "$PY" ]; then PY=$(command -v python); fi
export PY
# Python of the 3DGS steps (splat/: torch with CUDA, CuPy, transformers; requirements_splat.txt). Default: $PY.
if [ -z "${SPLAT_PY:-}" ] || [ ! -x "$SPLAT_PY" ]; then SPLAT_PY=$PY; fi
export SPLAT_PY
# Weights: v18 diffusion model (pipeline/groom.sh, MODEL_DIR) and the Grounding DINO cache (splat/fusion/bare.py).
export MODEL_DIR=${MODEL_DIR:-$REPO/weights/v18}
export WEIGHTS_DIR=${WEIGHTS_DIR:-$REPO/weights}
# Blender used for the synthetic renders of the training data generator (PatchLocks ships it under patchlocks/third_party).
export BLENDER=${BLENDER:-patchlocks/third_party/blender-4.5.10-linux-x64/blender}
# Cycles backend for those renders: optix is fastest; run_instance.sh falls back to smaller curve objects,
# the other GPU and finally cuda when OptiX fails on very long, dense fur.
export RENDER_DEVICE=${RENDER_DEVICE:-optix}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
