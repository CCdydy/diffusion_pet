# diffusion_pet

**Strand-level 3D animal fur from calibrated photos: the PatchLocks fur diffusion prior, refined with 3D Gaussian strand splatting.**

Code, trained prior and data generator of **PatchLocks: Strand-Based Animal Fur Reconstruction with a Geometry-Conditioned
Patch Diffusion Prior** (Ziyue Zeng, Weijing Xie, Yiyan Wang, Hiroshi Watanabe). **Project page:**
https://ccdydy.github.io/diffusion_pet/ (the paper's figures, this pipeline step by step, a video). The registration and the
strand-splatting color fit below are additions of this repository and not part of the paper.

```bash
bash pipeline/run.sh <case dir> runs/<animal>        # a furless body mesh + 12 calibrated photos -> fur
```

The input is a furless body mesh and 12 calibrated photos of one animal. The output is about 1.2 million colored hair strands rooted on that mesh, in the PatchLocks groom format and fitted to the photos. It also includes a Gaussian-strand model of the same strands that renders new views.

This repository runs on the inputs of the NeuralFur benchmark: five CGI animals from the ARTEMIS DFA dataset (beagle, cat, fox, panda, white tiger). `pipeline/prepare/` builds these inputs from the original releases.

## What happens

`pipeline/run.sh` runs these steps. Each one is skipped when its output already exists.

| Step | What it does | Code |
|---|---|---|
| 0 Parts | Labels every mesh face with a body part (body, face, ears, legs, paws, tail, soles). | `pipeline/labels.py` |
| 1 Coat height | Runs PatchLocks once on the given mesh. Only the height of the resulting coat is used. | `pipeline/groom.sh` |
| 2 Registration | Moves the mesh inside the fit photos' outlines, less the coat height. An embedded deformation graph pushes in any part that sticks out and pulls in places that fall short of the visual hull (`--pull 0.2`). On the benchmark cat the mesh was 50 mm (2.7% of its body length) off the photos. Without this step, PatchLocks' silhouette step treats the offset as coat thickness. | `splat/fusion/register.py` |
| 3 Registered case | Rebuilds the patch pack on the moved mesh from each patch's (face, barycentric) anchor. Also opens the masks by 2 px, which removes whiskers and single stray hairs. | `pipeline/make_reg_case.py` |
| 4 PatchLocks | Runs the 14 steps below on the registered mesh. | `pipeline/groom.sh` |
| 5 Eyes and nose | Finds eyes and nose in the fit photos with Grounding DINO and marks them on the mesh by vote. No fur grows there. | `splat/fusion/bare.py` |
| 6 Color and fine-tune | Colors the strands and fine-tunes their geometry with a differentiable strand-splatting renderer, on every given GPU (data parallel). | `splat/fusion/fit.py`, `splat/launch.py` |
| 7 Export | Writes the fitted strands back as a colored PatchLocks groom. | `splat/fusion/export.py` |

### PatchLocks: fur from the v18 diffusion prior

PatchLocks does no per-animal gradient optimization. These are its frozen settings:

1. **Roots.** About 1.2 million roots are spread on the mesh by area.
2. **Part fields.** These give an anatomical root-to-tip prior.
3. **Image flow.** The fur flow is solved in closed form from the fit views' orientation maps.
4. **Sign.** The sign of that flow is fixed.
5. **Directed flow field.** The flow is smoothed, with iterative reweighting.
6. **Surface patch pack.** Patch frames follow the flow. Each patch gets the fit views that see it best.
7. **View features.**
8. **v18 diffusion.** Geometry-conditioned fur diffusion draws one sample per patch (10 Heun steps, CFG 1.5).
9. **Strand transfer.** Every root blends the decoded strands of the 4 nearest patches.
10. **Prior length.** Lengths come from the diffusion model's length head and are smoothed within each body part.
11. **Flow alignment.** Lateral bend is scaled by 0.2.
12. **3D direction.** The 3D direction of the visible fur is found from at least 2 views.
13. **Bend.** The middle and tip of each strand are bent towards that direction.
14. **Silhouette scale.** Legs and paws may only shrink. Tail, tail base and ears are capped at 1.6×. The round with the best input-view IoU is kept.

### Strand splatting: color and a volume-preserving fine-tune

Every strand becomes 4 straight segments. Each segment is a curvilinear Gaussian primitive in the sense of Spaghetti Splatting: a line segment convolved with a Gaussian kernel whose width is the strand radius. Opacity falls from 0.5 at the root to 0.2 at the tip. With the skin points, that is about 5 million primitives.

The fit has four stages:

1. A color field on the body surface, on the grown geometry.
2. The color field with two surface fields: a shift of the coat along the normal and a strand-length scale. These are fitted coarse to fine.
3. A per-primitive color residual.
4. Each strand's own bounded geometry residual.

The recipe keeps the groom's volume:

- the coat is never shortened;
- tips move only along the skin, by at most 0.15 strand lengths, combed as a smooth field;
- roots stay on the skin;
- the outline target ignores whiskers;
- eyes, nose and soles carry no fur.

Only the 12 fit views are used. Scores are measured on the other 24 views.

## Results

These are `pipeline/run.sh` results on the five NeuralFur cases, one RTX 5080 (16 GB) per animal. Each model is fitted to the 12 fit views and scored on the 24 held-out views. The renders are 1920 × 1080 on a white background, and the scores cover the whole image.

| Animal | PSNR ↑ | LPIPS ↓ | SSIM ↑ | Outline IoU ↑ | Time |
|---|---|---|---|---|---|
| beagle | 31.92 | 0.040 | 0.959 | 0.979 | 31 min |
| cat | 29.30 | 0.039 | 0.963 | 0.961 | 25 min |
| fox | 28.62 | 0.052 | 0.954 | 0.964 | 24 min |
| panda | 27.95 | 0.069 | 0.934 | 0.986 | 32 min |
| white tiger | 30.58 | 0.056 | 0.942 | 0.983 | 26 min |

Notes:

- **Time per animal.** The two PatchLocks runs take 8–12 min each, of which v18 sampling is 5–9 min. The fit takes 7–8 min, and everything else takes under a minute.
- **Earlier runs.** The same recipe was run earlier on 48 GB cards with a diffusion batch of 32: beagle 31.91, cat 29.37, fox 28.70, panda 27.93 and white tiger 30.61 dB. The batch size changes the sampling noise, so the samples are different but equally valid. All five animals agree within 0.1 dB.
- **Beagle frame.** The beagle is the frame NeuralFur reconstructs, DFA `img/s1/210`.
- **Panda outline.** The panda's registration uses only the mask as the photo outline (`"register_outline": "mask"` in its case.json). Its photos have a grey rim around the animal.

## v18: the fur prior

v18 is the fur prior of the [PatchLocks](https://github.com/CCdydy/PatchLocks) project. The body is split into small surface patches. For each patch, v18 samples the strand shapes that grow there: how the fur rises, droops and clumps along a given flow direction. Each sample is conditioned on two things:

- **Image features.** DINO features from the views that see the patch, fused across views (the v17 fuser).
- **Local skin geometry.** A height map, a normal map and the world up direction, sampled per texel in the patch frame.

The geometry condition is new in v18. It enters the v17 UNet through a zero-initialized input layer, so a freshly loaded v18 behaves exactly like v17. During training it learns how fur grows on curved, hard-to-model regions: legs, paws, tail, muzzle and ears.

In the patch frame, the x axis follows the fur flow. The diffusion model decides only how the strands grow along that flow on skin of that shape. Roots, flow and colors come from the rest of the pipeline.

### Training data: public bodies only

- **Bodies.** Random dogs are drawn from the SMAL 39-dog shape space (BARC/BITE `39dogs_norm` model). The sampling varies shape PCA, limb and ear scales and tail curl, with optional floppy ears. No fitted parameters of real animals are used.
- **Fur.** Synthetic grooms are grown on each body. Fur flow follows an anatomical flow field. Coats are realistic types, or mixes of two types, with per-part multipliers. Strands collide with the skin.
- **Rendering.** Each groom is rendered from 24 full-body cameras and 34 close-up cameras.
- **Patches.** The renders are cut into patch samples in the deployment format, with ground-truth strands and the local geometry maps.

| Split | Bodies | Dogs | Patches |
|---|---|---|---|
| Training | 0–89, except validation bodies | 135 | 8,640 (incl. validation) |
| Validation | `body % 10 == 7` within 0–89 | — | 576 |
| Test | 90–99 (never trained on) | 20 | 1,280 |

### Results on held-out synthetic bodies

The ground truth is the synthetic groom of each patch. Values are medians per patch.

- **Shape:** resampled point error divided by arc length (lower is better).
- **Yaw:** azimuth error in degrees.

| Test bodies 90–99 (1,280 patches) | Shape ↓ | Yaw ↓ |
|---|---|---|
| v17 (flat-patch prior) | 0.430 | 54° |
| Procedural growth, same parameters | 0.220 | 16° |
| v18 without geometry (ablation) | 0.181 | 13° |
| **v18** | **0.163** | **11°** |

A paired bootstrap over two sets of sampling noise compares v18 with the no-geometry ablation on shape. v18 minus the ablation is −0.019 [−0.021, −0.016] on all test patches and −0.021 on high-curvature patches.

## Layout

The repository is an overlay on a PatchLocks checkout. Paths are relative to the PatchLocks root.

| Path | Contents |
|---|---|
| `pipeline/run.sh` | One command from a case to the fitted, colored groom (steps 0–7 above) |
| `pipeline/groom.sh` | PatchLocks on one case (the 14 steps), with its frozen settings |
| `pipeline/prepare/` | Builds the five benchmark cases from the NeuralFur release and the ARTEMIS DFA data (see `pipeline/prepare/README.md`) |
| `data/neuralfur/` | Small derived files the cases need: part label of every patch, mesh-to-camera transforms (148 KB) |
| `pipeline/*.py` | The PatchLocks steps (roots, fields, flow, lengths, alignment, 3D direction, silhouette), part labels, the registered case |
| `splat/spaghetti/` | Differentiable strand-segment splatting: projection (PyTorch), CUDA rasterizer forward and backward (CuPy), metrics |
| `splat/fusion/` | Registration, eyes and nose, the color and fine-tune fit, export, and a web page that shows the results |
| `splat/launch.py`, `splat/dist.py` | Several GPUs as one: one process per GPU, views split between them, gradients averaged |
| `showcase/` | The project page and the demo video, built from finished runs (see `showcase/README.md`) |
| `diag/v17/` | The v18 model: UNet18, feature caches, training, ground-truth evaluation, deployment inference |
| `groom/` | Strand transfer from the v18 samples (`texel_groom_v18.py`), flow from a groom, two-layer growth |
| `asset_prior/` | The synthetic data generator: SMAL bodies, grooms, renders, patch samples |
| `patchlocks/...` | Updated versions of two PatchLocks files: footprint view selection in `deploy/neuralfur_export_surface_patch_dataset.py`, multi-view sessions in `qa/render_groom_realcam.py` |
| `scripts/train_v18.sh` | The full training recipe: bodies, data, caches, training, evaluation |
| `scripts/apply_v18.sh` | Replaces the strand shapes of an existing groom with v18 samples |

## Setup

1. **Clone PatchLocks and overlay this repository on it.**

   ```bash
   git clone https://github.com/CCdydy/PatchLocks.git && cd PatchLocks
   git clone https://github.com/CCdydy/diffusion_pet.git ../diffusion_pet
   rsync -a --exclude .git ../diffusion_pet/ ./
   ```

2. **Set up two Python environments.**

   - **The PatchLocks environment** (`PY`) runs steps 0–4. Set it up as described in the PatchLocks README: PyTorch, NumPy, trimesh, numba, OpenCV, and DINOv2 through torch hub.
   - **The splatting environment** (`SPLAT_PY`) runs steps 2 and 5–7. It needs PyTorch with CUDA, CuPy and transformers (`requirements_splat.txt`). A single environment that has both sets of packages also works.

   Then load the settings:

   ```bash
   export PY=<PatchLocks python> SPLAT_PY=<splatting python>
   source env.sh
   ```

3. **Get the weights.**

   - **v18:** `fuser.pt` and `v18_best.pt`, about 115 MB, from [zengzzy/diffusion_pet](https://huggingface.co/zengzzy/diffusion_pet). Put them in `weights/v18`.
   - **Strand codec:** `patchlocks/models/fur_strand_codec_v6upright.pt`, from the PatchLocks weights; see the PatchLocks README.
   - **Grounding DINO** (`IDEA-Research/grounding-dino-base`): downloaded into `weights/` the first time it is used.

   ```bash
   hf download zengzzy/diffusion_pet --include "v18/*" --local-dir weights
   ```

4. **Build the cases.**

   - Download the [NeuralFur reconstruction results](https://drive.google.com/drive/folders/1Gsqqr5wyE0ciJIbZ0EM87U_zkEVD1JgV) and unzip `neuralfur.zip`. This folder is the *release dir*.
   - Put NeuralFur's [processed panda views](https://drive.google.com/uc?id=1rIxvQKXVaMZ6Xzx7MAmHfucnbezLSbZt) (`panda_processed_GH2/walk`) inside it.
   - The ARTEMIS frames are fetched automatically: one frame per animal, 20–35 MB each.

   Both links are from the [NeuralFur README](https://github.com/Vanessik/NeuralFur). Then run:

   ```bash
   bash pipeline/prepare/run.sh <release dir> cases
   ```

   On the CPU this takes about half a minute and 1.1 GB per case. The cases are file-identical to the ones behind the results below: photos, masks, cameras, orientation maps, patch packs and part labels. See `pipeline/prepare/README.md`.

## Usage

```bash
bash pipeline/run.sh cases/cat runs/cat              # all GPUs; or add 0 / 0,1 to choose them
```

The run directory holds one folder per step:

| Folder | Contents |
|---|---|
| `groom/groom_final.npz` | PatchLocks fur on the registered mesh `case/furless.obj` |
| `fit/` | The strand-splatting model (`appearance.pt`), `log.txt`, `metrics.json`, and renders of the held-out views next to the photos |
| `fit/export/groom_splat.npz` | The colored and fine-tuned strands |
| `logs/`, `timing.tsv` | Logs and the time of every step |

Some environment variables change the run:

- `GROOM0=<groom.npz>` takes the coat height from an existing groom on the same mesh and skips step 1.
- `PULL=0` makes the registration only push parts in.
- `CACHE_VIEWS` sets how many views keep their projection on the GPU.

To see the results side by side in a browser, run `python splat/fusion/showcase.py --show "cat:Cat:fit:PatchLocks + splatting:runs/cat/fit"`.

**Memory and time.**

- The diffusion step samples 8 patches at a time on cards under 40 GB; this peaks at 8.8 GB.
- The fit runs on one 16 GB card. With several cards, each card holds a share of the views. On two cards the beagle fit took
  230 s instead of 430 s, at 6.4 GB per card, and scored 31.90 instead of 31.92 dB.

## Train v18

The full recipe runs on two GPUs. Most of the time goes into rendering the synthetic data (median about 5 minutes per dog) and stage C (about 3.3 hours):

```bash
R4B=<v17 r4b dir> bash scripts/train_v18.sh
```

Generating data needs the SMAL 39-dog model and its PyTorch code from BARC/BITE, which are under their own licence and not included here. Set two variables:

- `SMAL_DIR`: a directory with `code/` and the model data the code reads. `code/` holds `smal_pytorch/` and `configs/SMAL_configs.py`.
- `SMAL_PARTS`: a JSON file of vertex-index lists on the 3,889-vertex SMAL template. Keys: `eyes`, `nosetip`, `inner_earcanal`, `ears`, `face`, `neck`, `mane`, `belly`, `leg_front`, `leg_rear`, `front_paws`, `paws`, `paw_pads`, `tail`, `under_tail`.

The initialization `v17_r4b/` is on the same Hugging Face page as v18.

## Credits and licences

- **NeuralFur** (Sklyarova et al., 3DV 2026) supplies the furless body meshes, the processed panda views and the benchmark protocol. Its code and results are released for research under CC BY-NC-SA 4.0 ([Vanessik/NeuralFur](https://github.com/Vanessik/NeuralFur)).
- **ARTEMIS** (Luo et al., ACM TOG 2022) supplies the photos and cameras, from its DFA dataset ([HaiminLuo/Artemis](https://github.com/HaiminLuo/Artemis)).
- This repository does not redistribute either dataset. `data/neuralfur/` holds only small files derived from them: the part label of every patch and the transform that places each mesh in the cameras. These files are shared under NeuralFur's terms. Cite both works when you use the cases.
- **Spaghetti Splatting** (Shramko et al., arXiv 2611.12716): `splat/spaghetti/` is our own, unofficial reimplementation, written before the authors released training code. The projection, the per-pixel optical depth and the color model follow the shaders of the WebGPU viewer on the authors' project page, so that models released there render the same way. The optimization, the strand model and everything in `splat/fusion/` are ours.
- **DINOv2** (Meta) and **Grounding DINO** (IDEA Research) are downloaded from their official sources.
- **SMAL** and **BARC/BITE** are needed only to generate training data. They are not included.

The code in this repository has no licence decided yet.

## Notes and limitations

- **Colors under the body are guessed.** The belly, chest and soles are hardly seen by the 12 fit views, which are mostly from above. The held-out views do not see them either, so the scores do not show this.
- **Ears.** Floppy ears need a correct root-to-tip flow: down, away from the ear root. With a wrong flow, v18 learns that fur growing against gravity arches up, and ear fur stands up.
- **Patch seams.** Patches are sampled independently, so neighboring patches can disagree. Blending the 4 covering patches at every root softens the seams.
- **Registration needs a coat.** The registration needs a coat height, which is why PatchLocks runs twice. A first run on the unregistered mesh is good enough for that.
