"""Pictures and numbers for the showcase page (splatting environment).

    python showcase/site_assets.py --runs <dir with one run per animal> --cases <dir with the cases>
                                   --pipeline <folder of the picture scripts for the pipeline animal> --out <site dir>

Writes <site dir>/assets/: per animal a coloured fit and the PatchLocks groom before colouring from one camera
(<id>_fit.webp, <id>_groom.webp, transparent), a held-out image and its render (<id>_photo.jpg, <id>_render.jpg, same
crop), and pictures of the pipeline steps on the pipeline animal (pipe_*); the demo videos (demo_zh.mp4, demo_en.mp4) and
the loop if given; and site.js (window.SITE: names in both languages, scores, step timings, chapters), which the page reads
also when it is opened as a file. Reads only, writes under --out.
"""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video as V  # noqa: E402
from fusion.data import load_case  # noqa: E402
from strand_views import hair_colours, start_model, strand_tone  # noqa: E402

STEP_ZH = dict(labels="身体部位标注", pass1="PatchLocks 第一遍（估计毛层厚度）", reg="网格配准", case="配准后的数据", groom="PatchLocks（配准后的网格）",
               bare="眼睛 · 鼻子", fit="3DGS 上色 · 微调", export="导出")
STEP_EN = dict(labels="Part labels", pass1="PatchLocks, first pass (coat height)", reg="Mesh registration", case="Registered case",
               groom="PatchLocks (registered mesh)", bare="Eyes and nose", fit="Strand-splatting color fit", export="Export")


def rgba_u8(img, T):
    al = (1 - T).clamp(0, 1)
    rgb = (img / al.clamp_min(1e-4)[..., None]).clamp(0, 1)
    out = (torch.cat([rgb, al[..., None]], -1) * 255 + 0.5).byte().cpu().numpy()
    return cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)


def trim_box(alphas, margin=0.06, aspect=None, W=None, H=None):
    m = np.zeros_like(alphas[0], bool)
    for a in alphas:
        m |= a > 8
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    if aspect:
        w, h = x1 - x0, y1 - y0
        if w / h < aspect:
            c = 0.5 * (x0 + x1)
            x0, x1 = c - 0.5 * h * aspect, c + 0.5 * h * aspect
        else:
            c = 0.5 * (y0 + y1)
            y0, y1 = c - 0.5 * w / aspect, c + 0.5 * w / aspect
    return [int(round(v)) for v in (x0, y0, x1, y1)]


def crop(img, box, fill):
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    out = np.empty((y1 - y0, x1 - x0, img.shape[2]), img.dtype)
    out[:] = fill
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def webp(path, img, q=88):
    cv2.imwrite(path, img, [cv2.IMWRITE_WEBP_QUALITY, q])


def jpg(path, img, q=90):
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, q])


def timing(run):
    out = []
    for line in open(os.path.join(run, "timing.tsv")):
        if line.strip():
            k, s, _ = line.rstrip("\n").split("\t")
            out.append(dict(step=k, zh=STEP_ZH.get(k, k), en=STEP_EN.get(k, k), seconds=round(float(s), 1)))
    return out


@torch.no_grad()
def animal_assets(a, key, zh, run, hero, out):
    fit_dir = os.path.join(run, "fit")
    coat = V.Coat(key, fit_dir, V.DEV, hero=hero)
    centre = V.body_centre(coat)
    case_root = coat.args["case"]
    cams = load_case(case_root, V.DEV, views="fit")["cams"]
    sm, _ = start_model(fit_dir, V.DEV, cams)
    tone, base = strand_tone(sm)
    # one camera: a three-quarter view a little above the photos, the whole animal in the picture
    V.W, V.H = 1600, 1000
    ps = coat.poses()                                                   # three-quarter front, head on the left
    cam, scale, _ = V.coat_cam(coat, ps["side"] + 0.55 * ps["turn"], ps["pitch"] + 0.06, 0.92, centre)
    fit_i = rgba_u8(*V.draw_coat(coat, cam, scale, moved=False))
    groom_i = rgba_u8(*V.draw_model(sm, cam, scale, hair_colours(sm, sm.a, sm.b, cam, tone, base)))
    box = trim_box([fit_i[..., 3], groom_i[..., 3]], 0.05, 1.6)
    webp(os.path.join(out, "%s_fit.webp" % key), cv2.resize(crop(fit_i, box, 0), (1280, 800), interpolation=cv2.INTER_AREA))
    webp(os.path.join(out, "%s_groom.webp" % key), cv2.resize(crop(groom_i, box, 0), (1280, 800), interpolation=cv2.INTER_AREA))
    del sm
    # one held-out view: the one that shows the most of the animal
    splits = json.load(open(os.path.join(case_root, "splits.json")))
    held = [v for v in splits.get("development", []) + splits.get("reserved_diagnostic", [])
            if os.path.exists(os.path.join(fit_dir, "test_final", v + ".png"))]
    masks = {v: cv2.imread(os.path.join(case_root, "all_views", "masks_2", "body", v + ".png"), 0) > 127 for v in held}
    v = max(held, key=lambda x: masks[x].sum())
    ph = cv2.imread(os.path.join(case_root, "all_views", "images_2", v + ".png"))[..., :3]
    ph = np.where(masks[v][..., None], ph, 255).astype(np.uint8)
    rd = cv2.imread(os.path.join(fit_dir, "test_final", v + ".png"))[..., :3]
    box = trim_box([masks[v].astype(np.uint8) * 255], 0.10, 1.6)
    jpg(os.path.join(out, "%s_photo.jpg" % key), cv2.resize(crop(ph, box, 255), (1280, 800), interpolation=cv2.INTER_AREA))
    jpg(os.path.join(out, "%s_render.jpg" % key), cv2.resize(crop(rd, box, 255), (1280, 800), interpolation=cv2.INTER_AREA))
    met = json.load(open(os.path.join(fit_dir, "metrics.json")))
    h = met["history"][-1]
    tm = timing(run)
    del coat
    torch.cuda.empty_cache()
    return dict(id=key, zh=zh, en=V.NAME_EN[key], psnr=round(h["psnr"], 2), ssim=round(h["ssim"], 4), lpips=round(h["lpips"], 4), iou=round(h["iou"], 4),
                fit_minutes=round(h["fit_seconds"] / 60, 1), minutes=round(sum(t["seconds"] for t in tm) / 60, 1), timing=tm,
                strands=met["n_fur"] // 4, skin=met["n_skin"], held_view=v, fit_views=len(splits["fit"]),
                held_views=len(splits.get("development", [])) + len(splits.get("reserved_diagnostic", [])))


def pipeline_assets(a, out):
    p = a.pipeline
    rd = lambda n: cv2.imread(os.path.join(p, n), cv2.IMREAD_UNCHANGED)  # noqa: E731
    mesh = rd("mesh_case.png")
    box = trim_box([mesh[..., 3]], 0.06, 1.45)
    size = (1160, 800)
    webp(os.path.join(out, "pipe_mesh.webp"), cv2.resize(crop(mesh, box, 0), size, interpolation=cv2.INTER_AREA))
    for n in ("outline_case", "outline_reg"):
        jpg(os.path.join(out, "pipe_%s.jpg" % n), cv2.resize(crop(rd(n + ".png")[..., :3], box, 255), size, interpolation=cv2.INTER_AREA))
    for n in ("flow", "patches", "parts"):
        webp(os.path.join(out, "pipe_%s.webp" % n), cv2.resize(crop(rd(n + ".png"), box, 0), size, interpolation=cv2.INTER_AREA))
    st = json.load(open(os.path.join(p, "stats.json")))
    # strands before and after colouring, from the same photo camera
    view = st["view"]
    g, f = rd("%s_groom.png" % view), rd("%s_fit.png" % view)
    if g is not None and f is not None:
        b2 = trim_box([g[..., 3], f[..., 3]], 0.05, 1.45)
        webp(os.path.join(out, "pipe_groom.webp"), cv2.resize(crop(g, b2, 0), size, interpolation=cv2.INTER_AREA))
        webp(os.path.join(out, "pipe_fit.webp"), cv2.resize(crop(f, b2, 0), size, interpolation=cv2.INTER_AREA))
    # the fit photos as a grid of crops
    case = os.path.join(a.cases, "cat", "all_views")
    views = json.load(open(os.path.join(a.cases, "cat", "splits.json")))["fit"]
    tw, th = 300, 224
    tiles = []
    for v in views:
        ph = cv2.imread(os.path.join(case, "images_2", v + ".png"))[..., :3]
        mk = cv2.imread(os.path.join(case, "masks_2", "body", v + ".png"), 0)
        tiles.append(cv2.resize(crop(ph, trim_box([mk], 0.12, tw / th), 255), (tw, th), interpolation=cv2.INTER_AREA))
    gap = 10
    grid = np.full((3 * th + 2 * gap, 4 * tw + 3 * gap, 3), (19, 17, 14), np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 4)
        grid[r * (th + gap):r * (th + gap) + th, c * (tw + gap):c * (tw + gap) + tw] = t
    jpg(os.path.join(out, "pipe_photos.jpg"), grid, 88)
    pj = json.load(open(os.path.join(p, "patches", "patches.json")))
    for q in pj["patches"]:
        k = q["k"]
        jpg(os.path.join(out, "pipe_patch_%d_photo.jpg" % k), cv2.imread(os.path.join(p, "patches", "patch_%d_photo.png" % k)), 90)
        webp(os.path.join(out, "pipe_patch_%d_strands.webp" % k), cv2.imread(os.path.join(p, "patches", "patch_%d_strands.png" % k), cv2.IMREAD_UNCHANGED), 90)
    return dict(animal="cat", view=view, outside_before=round(100 * st["case"]["outside"], 1), outside_after=round(100 * st["reg"]["outside"], 1),
                iou_before=round(st["case"]["iou"], 3), iou_after=round(st["reg"]["iou"], 3), n_patches=pj["n_patches"], n_strands=pj["n_strands"],
                patches=[dict(k=q["k"], part=V.PART_ZH.get(q["part"], q["part"]), part_en=V.PART_EN.get(q["part"], q["part"])) for q in pj["patches"]],
                photos=len(views))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", default=None, help="demo video with Chinese captions to copy next to the page")
    ap.add_argument("--video-en", default=None, help="demo video with English captions to copy next to the page")
    ap.add_argument("--loop", default=None, help="short clean loop for the page's first screen")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = os.path.join(a.out, "assets")
    os.makedirs(out, exist_ok=True)
    V.BG = V.background()
    site_js = os.path.join(out, "site.js")
    old = {}
    if os.path.exists(site_js):
        txt = open(site_js).read()
        old = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    animals = {x["id"]: x for x in old.get("animals", [])}
    only = [s for s in a.only.split(",") if s]
    for key, zh, rdir, hero in V.ANIMALS:
        if only and key not in only:
            continue
        animals[key] = animal_assets(a, key, zh, os.path.join(a.runs, rdir), hero, out)
        print(key, animals[key]["psnr"], animals[key]["held_view"], flush=True)
    pipe = pipeline_assets(a, out) if not only or "pipeline" in only else old.get("pipeline")
    for src, name in ((a.video, "demo_zh.mp4"), (a.video_en, "demo_en.mp4"), (a.loop, "loop.mp4")):
        if src:
            shutil.copyfile(src, os.path.join(out, name))
    names = dict(title=("开场", "Title"), input=("① 输入", "① Input"), register=("② 网格配准", "② Registration"),
                 flow=("③ 毛流 · 分块", "③ Flow, patches"), diffusion=("④ 扩散先验", "④ Diffusion prior"),
                 groom=("PatchLocks 输出", "PatchLocks output"), colour=("⑤ 3DGS 上色", "⑤ Color fit"), heldout=("⑥ 留出视角", "⑥ Held-out views"),
                 wind=("⑦ 风吹", "⑦ Wind"), stroke=("抚摸", "Touch"), gallery=("五只动物", "Five animals"), end=("总结", "Summary"))
    chapters, t = [], 0.0
    for name, _, sec in V.SEGMENTS:
        chapters.append([round(t, 2), *names.get(name, (name, name))])
        t += round(sec * V.FPS) / V.FPS
    site = dict(animals=[animals[k] for k, *_ in V.ANIMALS if k in animals], pipeline=pipe, chapters=chapters,
                video=dict((lang, os.path.exists(os.path.join(out, "demo_%s.mp4" % lang))) for lang in ("zh", "en")),
                loop=os.path.exists(os.path.join(out, "loop.mp4")))
    with open(site_js, "w") as fh:
        fh.write("window.SITE = " + json.dumps(site, ensure_ascii=False, indent=1) + ";\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
