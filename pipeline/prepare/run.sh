#!/usr/bin/env bash
# The five NeuralFur benchmark cases, one after another (see README.md here):
#   bash pipeline/prepare/run.sh <neuralfur_release_dir> <cases dir> [animal ...]
# Default animals: beagle cat fox panda whiteTiger. Writes <cases dir>/<animal>/ with prepare_neuralfur.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$(realpath "$0")")" && pwd)
REL=${1:?neuralfur_release_dir}; OUT=${2:?cases dir}; shift 2
ANIMALS=("$@"); [[ ${#ANIMALS[@]} -gt 0 ]] || ANIMALS=(beagle cat fox panda whiteTiger)
mkdir -p "$OUT"
for a in "${ANIMALS[@]}"; do
  bash "$HERE/prepare_neuralfur.sh" "$a" "$REL" "$OUT/$a" 2>&1 | tee "$OUT/$a.prepare.log"
done
