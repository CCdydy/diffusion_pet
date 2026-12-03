# pipeline: case → registered mesh → PatchLocks fur → strand splatting

```bash
bash pipeline/run.sh <case dir> <run dir> [GPUs, e.g. 0 or 0,1; default all]
```

Run it from the PatchLocks checkout root after the overlay (see `../README.md`). The steps, the outputs and the environment variables are listed at the top of `run.sh`. This page covers the parts that change between animals: the case directory and how the five benchmark cases are built. It also lists the PatchLocks settings.

## The case directory

A case is the benchmark layout of the PatchLocks repository, plus a few small files.

| Entry | Contents |
|---|---|
| `furless.obj` | Body mesh without fur. Scene units: the benchmark animals are about 1.4 long. |
| `geodesic_patchpack.npz` | Surface patches on that mesh: centres and roots as (face, barycentric) anchors, geodesic radii, adjacency (`patchlocks/deploy/build_geodesic_patchpack.py`) |
| `patch_region.npz` | Body part of every patch, in pack order (`body`, `face`, `ears`, `legs`, `paws`, `tail`, `tail_base`) |
| `patch_region_sil.npz` | Optional: other part labels used only by the silhouette step (one front leg of the white tiger is labelled `face` in the general file) |
| `views.txt` | The fit views, comma-separated |
| `splits.json` | `fit`, `development` and `reserved_diagnostic` view lists. The last two are the held-out views. |
| `fit_views_ho/` | The fit views as PatchLocks reads them: `images_2/`, `masks_2/body/`, `orientations_2/` (fur orientation maps), and the cameras in `3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl` |
| `all_views/` | All 36 views in the same layout; the splatting fit takes its fit and held-out views from here |
| `case.json` | `name`, `strand_radius` (scene units; constant per animal), optionally `register_outline` (`mask` when the photos have a rim around the animal) |
| `labels.npz` | Per-face body parts; `run.sh` makes it with `labels.py` when it is missing |

## Building the five benchmark cases

`prepare/` builds the cases of the NeuralFur benchmark from the original releases. See `prepare/README.md` for the downloads and the commands.

## PatchLocks settings (`groom.sh`)

These are PatchLocks' frozen settings. `groom.sh` reads the case and writes only under `OUT`.

| # | Step | Script | Settings |
|---|---|---|---|
| 1 | Roots | `sample_roots.py` | 1,200,000 roots by area, seed 0 |
| 2 | Part fields | `nf_fields.py` | anatomical root-to-tip prior from `patch_region.npz` |
| 3 | Image flow | `video_orient.py` | closed form from the orientation maps; depth test 0.012 |
| 4 | Sign | `smooth_dir.py` | λ = 10 |
| 5 | Directed flow | `flow_reweight.py` | iteratively reweighted, λ = 2 |
| 6 | Patch pack | `patchlocks/deploy/neuralfur_export_surface_patch_dataset.py` | footprint view selection, elevation ≥ 40°, occlusion test |
| 7 | View features | `patchlocks/deploy/add_v13_pose_features.py` | |
| 8 | v18 diffusion | `../diag/v17/infer_v18_surfpack_proposals.py` | 10 Heun steps, CFG 1.5, patch bounding-box crops × 1.2, DINOv2 in fp16; 8 patches per batch on cards under 40 GB, else 32 |
| 9 | Strand transfer | `../groom/texel_groom_v18.py` | 4 nearest patches blended, root flow |
| 10 | Prior length | `theta_length.py` | strand radius from case.json; log length smoothed within each part (σ 1, k 8, 2 rounds) |
| 11 | Flow alignment | `reorient_groom.py` | lateral bend × 0.2 |
| 12 | 3D direction | `dir3d.py` | from all fit views (needs at least 2) |
| 13 | Bend | `bend_to_dir3d.py` | middle and tip segments bend towards step 12 |
| 14 | Silhouette scale | `silscale_groom.py` | 4 rounds, ratios clipped to 0.6–1.7, legs and paws shrink only, tail / tail base / ears capped at 1.6×, best IoU round kept. Face skipped in the first PatchLocks run; scaled too on the registered mesh, against masks opened by 2 px. |

Step 8 draws its noise batch by batch, so another batch size gives other samples that are equally valid. The 48 GB cards used for the earlier results ran 32.
