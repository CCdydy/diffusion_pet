# NeuralFur case data

Small derived files that `pipeline/prepare/prepare_neuralfur.sh` needs on top of the public data (the NeuralFur
results release and the ARTEMIS DFA renders).

`<animal>_patch_region.npz` (beagle, cat, fox, panda, whiteTiger) holds the body part of every patch of the paper's
geodesic patch pack (`patch_region`, strings: body, face, ears, paws, legs, tail, tail_base) and the patch centres
in furless-mesh coordinates (`patch_pos`). The labels are the ones the paper's B1 grooms used. For beagle, cat, panda and fox they are the automatic part
labels of the PatchLocks main pipeline (`build_v2_region_prior.py`, step 1b). For the whiteTiger they are the
paper's manual per-patch relabelling (`patchlocks/deploy/refine_annotations/whiteTiger_patch_region_fixed.npz`),
which fixed a tail/head confusion. They follow the order of the packs that `build_geodesic_patchpack.py` rebuilds with
the parameters in `pipeline/prepare/animals.py`; `build_case.py` copies them when the centres match and otherwise
transfers each label from the nearest shipped centre. `whiteTiger_patch_region_sil.npz` is the same file with one
bug fixed: 63 patches of a whole front leg (elbow to toes) were labelled `face` and are `paws`/`legs` here. Like
B1, only the silhouette step (step 14 of `pipeline/groom.sh`) reads it; every other step uses the original labels.
`<animal>_furless_to_world.npz` (beagle, cat, fox, whiteTiger) is the similarity transform that places the
release's furless mesh in the ARTEMIS camera frame (scale, R, mesh_center, world_center). These are the
transforms behind the paper's cameras. `REGISTER=1` recomputes them from the fetched frame: fox and beagle come out
bit-identical, cat and whiteTiger within 1e-16 (the float32 cameras are identical for all four). The beagle's transform is for DFA `img/s1/210`, the frame
NeuralFur's beagle mesh was made from. The panda needs no transform, because NeuralFur's processed panda views are
already in the mesh frame.

These files are derived from the NeuralFur release, whose code and results are distributed for research under
CC BY-NC-SA 4.0 ([Vanessik/NeuralFur](https://github.com/Vanessik/NeuralFur)), and are shared under the same terms.
