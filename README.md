# PatchLocks

**Strand-Based Animal Fur Reconstruction with a Geometry-Conditioned Patch Diffusion Prior**

Ziyue Zeng¹, Weijing Xie¹, Yiyan Wang², Hiroshi Watanabe¹ · ¹Waseda University, ²The University of Tokyo

[Project page](https://ccdydy.github.io/diffusion_pet/) · arXiv (coming soon) · [Prior weights](https://huggingface.co/zengzzy/diffusion_pet) · [Video](https://ccdydy.github.io/diffusion_pet/#video)

<p align="center">
  <img src="docs/teaser.jpg" width="520" alt="The NeuralFur beagle reconstructed by PatchLocks, and the method: input views and mesh, surface patches, per-patch strands from the prior, the merged coat">
  <br><sub>The NeuralFur beagle: 1.2M strands from 12 views in 9.6 min on one GPU.</sub>
</p>

From a furless body mesh and 12 calibrated views of an animal, PatchLocks grows a coat of about 1.2 million hair strands on that mesh.

- **Minutes, not hours.** A full groom takes **6.6–10.5 min on one GPU**, with no per-animal training. A patch diffusion
  prior, trained once on synthetic fur, gives the strand shapes everywhere on the body. A light multi-view fit then sets only
  what the images show: the flow, the rise of the visible fur and the length at the silhouette. NeuralFur reports about 10 h
  per animal (A100).
- **Real strands on the mesh.** The output is a groom, not a radiance field or a cloud of Gaussians. Each of the ~1.2M
  strands is a 32-point curve with its own radius, rooted at a face of the body mesh. It opens in Blender as hair curves
  ([below](#output-a-groom-you-can-open)), and in the [video](https://ccdydy.github.io/diffusion_pet/#video) wind and a
  stroking hand move the strands themselves.
- **Accurate.** On the five NeuralFur animals, our grooms are on par with NeuralFur in silhouette IoU on 24 views our fit
  never sees (NeuralFur was fitted on all 36). They leave 14% of the visible paw skin uncovered, against 32%. On synthetic
  animals with ground-truth strands, the full method roughly halves the Chamfer distance of one fur swatch grown over the
  whole body.

## Quick start

```bash
git clone https://github.com/CCdydy/PatchLocks.git && cd PatchLocks         # the base code
git clone https://github.com/CCdydy/diffusion_pet.git ../diffusion_pet
rsync -a --exclude .git ../diffusion_pet/ ./                                # this repository on top
export PY=<PatchLocks python> SPLAT_PY=<splatting python> && source env.sh
hf download zengzzy/diffusion_pet --include "v18/*" --local-dir weights     # the prior, 115 MB
bash pipeline/prepare/run.sh <NeuralFur release dir> cases                  # the five benchmark animals
bash pipeline/run.sh cases/cat runs/cat                                     # all GPUs; add 0 or 0,1 to choose
```

- `PY` is the PatchLocks environment (see its README). `SPLAT_PY` needs PyTorch with CUDA, CuPy and transformers
  (`requirements_splat.txt`). One environment with both sets of packages also works.
- The strand codec (`patchlocks/models/fur_strand_codec_v6upright.pt`) comes with the PatchLocks weights. Grounding DINO is
  downloaded on first use.
- The *release dir* is NeuralFur's [reconstruction results](https://drive.google.com/drive/folders/1Gsqqr5wyE0ciJIbZ0EM87U_zkEVD1JgV)
  (`neuralfur.zip`, unzipped) with its [processed panda views](https://drive.google.com/uc?id=1rIxvQKXVaMZ6Xzx7MAmHfucnbezLSbZt)
  (`panda_processed_GH2/walk`) inside. The ARTEMIS frames are fetched automatically.
- One 16 GB GPU is enough. With more GPUs, the color fit splits the views between them.

All details are in [docs/DETAILS.md](docs/DETAILS.md).

## What runs

| Step | | Cat, one RTX 5080 |
|---|---|---|
| Registration † | A first PatchLocks pass gives the coat height. The mesh is then moved inside the image outlines, less that height. | 8.5 min |
| **PatchLocks** | Fur flow from the images, surface patches, the patch diffusion prior, strand transfer, silhouette fit. | 8.2 min |
| Color fit † | Differentiable strand splatting colors the strands and fine-tunes them on the 12 fit views. It changes the strands themselves, so its output is again a groom. | 8.1 min |
| Export | The colored groom and the body mesh it is rooted on. | 0.2 min |

† Added in this repository, not part of the paper. On the benchmark the meshes are offset from the images (the cat by 2.7% of
its body length); registration keeps PatchLocks from reading the offset as coat thickness. The strand splatting is our own
reimplementation of Spaghetti Splatting.

## Results of this code release

Scores on the 24 held-out views, which no step uses (1920 × 1080, whole image), with one RTX 5080 per animal. These numbers
come from this repository, not from the paper.

| Animal | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Total time |
|---|---|---|---|---|
| Beagle | 31.92 | 0.959 | 0.040 | 31 min |
| Cat | 29.30 | 0.963 | 0.039 | 25 min |
| Fox | 28.62 | 0.954 | 0.052 | 24 min |
| Panda | 27.95 | 0.934 | 0.069 | 32 min |
| White tiger | 30.58 | 0.942 | 0.056 | 26 min |

On two GPUs the beagle's color fit takes 230 s instead of 430 s (31.90 dB).

## Output: a groom you can open

| In `runs/cat/` | |
|---|---|
| `fit/export/groom_splat.npz` | The colored groom: `strands` (N × 32 × 3), `radius`, `color`, `color_tip`, and every root's `root_face` and `root_bary` on the mesh |
| `groom/groom_final.npz` | The PatchLocks groom before coloring, on the registered mesh `case/furless.obj` |
| `fit/` | Renders of the held-out views next to the images, `metrics.json`, the splatting model |
| `timing.tsv` | The time of every step |

In Blender 4.x, run from the PatchLocks root (`blender --python load_fur.py`), this loads a groom as hair curves:

```python
import bpy, numpy as np
g = np.load("runs/cat/fit/export/groom_splat.npz")
S, r = g["strands"][::4], g["radius"][::4]       # every 4th of the 1.2M strands keeps the viewport light
fur = bpy.data.hair_curves.new("fur")
fur.add_curves([S.shape[1]] * len(S))
fur.set_types(type="POLY")
fur.attributes["position"].data.foreach_set("vector", S.ravel())
fur.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", np.repeat(r, S.shape[1]))
bpy.context.scene.collection.objects.link(bpy.data.objects.new("fur", fur))
```

To turn a result in the browser: `python splat/fusion/showcase.py --show "cat:Cat:fit:PatchLocks + splatting:runs/cat/fit"`.

## Train the prior

```bash
R4B=<v17_r4b dir> bash scripts/train_v18.sh        # two GPUs
```

It generates synthetic dogs from the SMAL shape space, grows and renders their fur, cuts the renders into patches (about
5 min per dog), and trains the prior (stage C takes about 3.3 h). Data generation needs the SMAL 39-dog model and code from
BARC/BITE, which are not included; the initialization `v17_r4b/` is on the Hugging Face page. See
[docs/DETAILS.md](docs/DETAILS.md#train-the-prior).

## Credits and licences

- **NeuralFur** (Sklyarova et al., 3DV 2026) supplies the furless body meshes, the processed panda views and the benchmark protocol. Its code and results are released for research under CC BY-NC-SA 4.0 ([Vanessik/NeuralFur](https://github.com/Vanessik/NeuralFur)).
- **ARTEMIS** (Luo et al., ACM TOG 2022) supplies the multi-view renderings and cameras, from its DFA dataset ([HaiminLuo/Artemis](https://github.com/HaiminLuo/Artemis)).
- This repository does not redistribute either dataset. `data/neuralfur/` holds only small files derived from them (the part label of every patch, the transform that places each mesh in the cameras), shared under NeuralFur's terms. Cite both works when you use the cases.
- **Spaghetti Splatting** (Shramko et al., arXiv 2611.12716): `splat/spaghetti/` is our own, unofficial reimplementation, written before the authors released training code. The projection, the per-pixel optical depth and the color model follow the shaders of the WebGPU viewer on the authors' project page, so that models released there render the same way. The optimization, the strand model and everything in `splat/fusion/` are ours.
- **DINOv2** (Meta) and **Grounding DINO** (IDEA Research) are downloaded from their official sources. **SMAL** and **BARC/BITE** are needed only to generate training data and are not included.

The code in this repository has no licence decided yet.

## Citation

```bibtex
@misc{zeng2026patchlocks,
  title        = {PatchLocks: Strand-Based Animal Fur Reconstruction with a Geometry-Conditioned Patch Diffusion Prior},
  author       = {Zeng, Ziyue and Xie, Weijing and Wang, Yiyan and Watanabe, Hiroshi},
  year         = {2026},
  howpublished = {\url{https://github.com/CCdydy/diffusion_pet}}
}
```
