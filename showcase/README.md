# showcase: the project page and the demo video

The project page of the PatchLocks paper (English, with a Chinese version one click away), and a demo video of this
repository's pipeline. Everything about the code release is drawn from finished runs of `pipeline/run.sh` (nothing is
retouched):

- **the page** (`site/index.html`): title, links and the fitted coat at the top, live, to turn, stroke and blow on; the
  abstract and the method with the paper's figures; the paper's results on the NeuralFur benchmark and on synthetic animals;
  the seven steps of the released pipeline with the real intermediate results of the cat; per animal an image / render
  comparison on a held-out view and the PatchLocks groom against the colored fit; the video; BibTeX.
- **the video** (`video.py`, 104 s, 1080p, `--lang en` or `--lang zh`): the steps on the cat, the fox in wind and under a
  hand, all five animals with their scores.
- the step pictures themselves (`mesh_views.py`, `patch_views.py`, `strand_views.py`).

```bash
PAPER_SRC=<paper source folder> bash showcase/build.sh <runs dir> <cases dir> <out dir> [GPU]   # ~10 min on one RTX 5080
bash showcase/serve.sh <runs dir> <out dir>/site [port]                                     # live page at http://127.0.0.1:8770/
```

The page separates the paper from the code release: registration (step ②) and the strand-splatting color fit (step ⑤),
and every PSNR / SSIM / LPIPS score, belong to this repository and are not part of the paper or its evaluation.

Opened as a file or from a static host (`<out>/site/`), the page shows a recorded loop at the top instead of the live
viewer; everything else works the same. The live viewer is `splat/fusion/showcase.py`: the page sends the camera, the
pointer and the sliders every frame; the server moves the strands (rooted damped springs, wind, the hand) and returns a JPEG.
Set `ARXIV` at the top of the page's script once the paper has its identifier: it fills the Paper button and the BibTeX.

| Script | Environment | Writes |
|---|---|---|
| `mesh_views.py` | PatchLocks (trimesh, pyrender on EGL) | the case mesh and the registered mesh as clay, both outlines over the image (+ share outside), fur flow with comb strokes, surface patches, body parts |
| `patch_views.py` | either | for six well-seen patches: an image crop from one of the views the prior is conditioned on and the strands sampled there, from the same camera |
| `strand_views.py` | 3DGS | the PatchLocks groom before coloring (shaded as hair), the fit, the skin layer, from a case camera |
| `video.py` | 3DGS + ffmpeg | `demo_en.mp4` / `demo_zh.mp4`; with `--only wind --clean` the page's loop |
| `site_assets.py` | 3DGS | `site/assets/`: per animal fit / groom renders and a held-out pair, the step pictures, the videos, `site.js` (scores, timings, chapters) |
| `paper_figs.py` | any with OpenCV, pdftoppm | `site/assets/paper/`: the paper's figures as WebP |

The views are chosen per animal by `Coat.poses()` in `splat/fusion/showcase.py`: broadside with the head on the left,
turned towards the face. The page and the video use the cat for the steps and the fox (longest coat) for wind and stroking.
