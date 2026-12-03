# Building the NeuralFur cases

These scripts turn public data into the five case directories that `pipeline/run.sh`, `pipeline/groom.sh` and the
splatting fit read (beagle, cat, fox, panda, white tiger). Rebuilt this way, every case is file-for-file identical
to the cases behind the paper's numbers: photos, masks, cameras, orientation maps, patch packs and part labels.

## Downloads

1. **NeuralFur reconstruction results.** Get them from the
   [Reconstruction results](https://drive.google.com/drive/folders/1Gsqqr5wyE0ciJIbZ0EM87U_zkEVD1JgV) link of the
   [NeuralFur README](https://github.com/Vanessik/NeuralFur) and unzip `neuralfur.zip`. The resulting folder (the
   *release dir*) holds `beagle_dog/ cat/ fox/ panda/ whiteTiger/`, each with `furless_reshaped.obj` (panda:
   `furless.obj`) and `neus.obj`. Only these meshes are used. The released strands are not.
2. **NeuralFur's processed panda views.** These come from the
   [preprocessed data](https://drive.google.com/uc?id=1rIxvQKXVaMZ6Xzx7MAmHfucnbezLSbZt) link of the same README
   and unzip to `panda_processed_GH2/walk/`. Put the folder inside the release dir, or set `PANDA_VIEWS=<dir>`.
3. **ARTEMIS DFA frames.** No manual download is needed: `fetch_artemis_frame.py` reads one frame per animal,
   with its camera files, from the public share of the [ARTEMIS README](https://github.com/HaiminLuo/Artemis).
   It uses HTTP ranges, so each animal costs 20–35 MB instead of the 7–21 GB zip.

## Commands

Run these from the PatchLocks checkout after the overlay. If you run them elsewhere, set `PATCHLOCKS=<checkout>`.
All steps run on the CPU and take about half a minute per animal.

```bash
bash pipeline/prepare/run.sh <release dir> cases                           # all five
bash pipeline/prepare/prepare_neuralfur.sh fox <release dir> cases/fox     # one animal
```

| Step | What | Code |
|---|---|---|
| 1 | Fetch the frame NeuralFur names: beagle_dog `s1/210`, cat `walk_final/0`, fox `walk/0`, whiteTiger `roaringwalk/5`. The beagle is DFA `img/s1/210`; `img/s1_24fps/210` is s1 frame 350, a different pose. | `fetch_artemis_frame.py` |
| 2 | Import the photos. Masks are the alpha channel at ≥ 8. Cameras come from `CamPose.inf` / `Intrinsic.inf`. | PatchLocks `import_artemis_dfa.py` |
| 3 | Place the release mesh in the camera frame. By default this uses the shipped transform `data/neuralfur/<animal>_furless_to_world.npz`. `REGISTER=1` instead runs a new silhouette registration, which gives the same cameras bit for bit. | `register_neus.py` (fox, beagle), PatchLocks `_nf_register.py` (cat, whiteTiger) |
| 4 | Write mesh → clip matrices with the transform baked in. | PatchLocks `_nf_rebake_matrices.py` |
| 5 | Build the geodesic patch pack with the paper's parameters (`animals.py`). | PatchLocks `build_geodesic_patchpack.py` |
| 6 | Assemble the case: links, orientation maps (structure tensor σ = 4), splits, cameras, the `*_ho` orientation maps, `case.json`, part labels and `labels.npz`. | `build_case.py`, `../make_root.py`, `../labels.py` |

The panda skips steps 1–4. Its views and cameras come from NeuralFur's processing, with the cameras flipped to
pixel y down (right-multiplied by diag(1, −1, 1, 1)). Each step is skipped when its output exists. `SURFPACK=1` also
exports the surface patch dataset of the fit views. The pipeline itself does not need it and builds its own.
A case takes about 1.1 GB, most of it full-resolution float32 orientation confidence maps.

`compare_case.py <new case> <reference case>` compares two cases file by file.
