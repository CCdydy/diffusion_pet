"""Demo video: the pipeline on one animal with its real intermediate outputs, then the fitted coats in wind and under a
hand, then every animal with its scores (splatting environment; ffmpeg with libx264).

    python showcase/video.py --runs <dir with one run per animal> --cases <dir with the cases> --assets <dir> --out demo.mp4
                             [--lang zh|en] [--only title,input,...] [--every N] [--stills DIR]
                             [--ffmpeg PATH]

--assets is the folder the picture scripts wrote for the pipeline animal (cat): mesh_views.py (mesh_case, outline_*,
flow, patches, stats.json) and patch_views.py (patches/). Every picture of a coat is drawn here, by the renderer the
scores were measured with: the PatchLocks groom before colouring (strand_views.start_model, shaded as hair), the fit,
and the fit moving (fusion.showcase.Coat: rooted strands on damped springs, wind, a hand).
--every N writes every N-th frame only and --stills saves one picture per segment (checks). Reads only, writes --out.
"""
import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "splat"))
sys.path.insert(0, HERE)
from fusion.data import load_case  # noqa: E402
from fusion.showcase import Coat  # noqa: E402
from spaghetti.project import render, screen_records  # noqa: E402
from strand_views import hair_colours, start_model, strand_tone  # noqa: E402

W, H, FPS = 1920, 1080, 24
DEV = "cuda"
BG_EDGE, BG_MID = (12, 13, 16), (30, 32, 37)
FG, SUB, DIM, ACC = (238, 237, 232), (168, 173, 182), (88, 93, 102), (236, 160, 70)
RED, GREEN = (235, 85, 70), (95, 200, 110)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc"
ANIMALS = [("beagle", "比格犬", "beagle_fb", "0006"), ("cat", "猫", "cat_fb", "0006"), ("fox", "狐狸", "fox", None),
           ("panda", "熊猫", "panda_fb", None), ("whiteTiger", "白虎", "whiteTiger", None)]
NAME_EN = dict(beagle="Beagle", cat="Cat", fox="Fox", panda="Panda", whiteTiger="White tiger")
PART_ZH = dict(body="身体", face="脸", ears="耳朵", legs="腿", paws="爪子", tail="尾巴", tail_base="尾根")
PART_EN = dict(body="body", face="face", ears="ears", legs="legs", paws="paws", tail="tail", tail_base="tail base")
STAGES_ZH = ["输入", "网格配准", "毛流 · 分块", "扩散生成发丝", "3DGS 上色 · 微调", "留出视角评测", "风吹 · 抚摸"]
STAGES_EN = ["Input", "Registration", "Flow · patches", "Patch diffusion", "Color fit", "Held-out views", "Wind · touch"]
GROUPS_ZH = [("PatchLocks（论文）", 2, 3), ("3D 高斯发丝泼溅", 4, 4)]
GROUPS_EN = [("PatchLocks (paper)", 2, 3), ("Strand splatting", 4, 4)]
NUM = "①②③④⑤⑥⑦⑧⑨"
# the paper (title card and end card)
PAPER_TITLE = ("Strand-Based Animal Fur Reconstruction", "with a Geometry-Conditioned Patch Diffusion Prior")
AUTHORS = "Ziyue Zeng¹    Weijing Xie¹    Yiyan Wang²    Hiroshi Watanabe¹"
AFFIL_ZH, AFFIL_EN = "¹早稻田大学      ²东京大学", "¹Waseda University      ²The University of Tokyo"
CODE_URL = "github.com/CCdydy/diffusion_pet"
LANG = "zh"                                                                 # --lang: captions in Chinese or English


def T(zh, en):
    """The caption in the language of this video."""
    return en if LANG == "en" else zh


def name(key):
    return NAME_EN[key] if LANG == "en" else dict((k, z) for k, z, _, _ in ANIMALS)[key]


def part(p):
    return (PART_EN if LANG == "en" else PART_ZH).get(p, p)


# ---------------------------------------------------------------------------------------------- pictures on the GPU
def tens(a):
    """uint8 (h, w, 3 or 4) RGB(A) -> float (h, w, 4) on the GPU."""
    t = torch.from_numpy(np.ascontiguousarray(a)).to(DEV).float() / 255
    if t.shape[-1] == 3:
        t = torch.cat([t, torch.ones_like(t[..., :1])], -1)
    return t


def imread(path):
    """RGBA float tensor of a picture file (BGR(A) on disk)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA if im.shape[-1] == 4 else cv2.COLOR_BGR2RGB)
    return tens(im)


def resize(img, w, h):
    return F.interpolate(img.permute(2, 0, 1)[None], size=(int(h), int(w)), mode="bilinear", antialias=True, align_corners=False)[0].permute(1, 2, 0).contiguous()


def fit(img, bw, bh):
    s = min(bw / img.shape[1], bh / img.shape[0])
    return resize(img, round(img.shape[1] * s), round(img.shape[0] * s))


def blit(frame, img, x, y, alpha=1.0):
    """Straight-alpha RGBA img over frame (H, W, 3), top left at (x, y), clipped."""
    x, y = int(round(x)), int(round(y))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return frame
    src = img[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[..., 3:4] * alpha
    frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - a) + src[..., :3] * a
    return frame


def centred(frame, img, cx, cy, alpha=1.0):
    return blit(frame, img, cx - img.shape[1] / 2, cy - img.shape[0] / 2, alpha)


def rounded(img, r):
    h, w = img.shape[:2]
    yy, xx = torch.meshgrid(torch.arange(h, device=DEV).float() + 0.5, torch.arange(w, device=DEV).float() + 0.5, indexing="ij")
    dx = (r - xx).clamp_min(0) + (xx - (w - r)).clamp_min(0)
    dy = (r - yy).clamp_min(0) + (yy - (h - r)).clamp_min(0)
    a = (r + 0.5 - torch.sqrt(dx * dx + dy * dy)).clamp(0, 1)
    out = img.clone()
    out[..., 3] = out[..., 3] * a
    return out


def crop_box(alpha, margin=0.08, aspect=None):
    """Box (x0, y0, x1, y1) around alpha > 0.5, grown by margin of its size and, if given, widened to an aspect."""
    ys, xs = torch.nonzero(alpha > 0.5, as_tuple=True)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    if aspect:
        w, h = x1 - x0, y1 - y0
        if w / h < aspect:
            x0, x1 = 0.5 * (x0 + x1) - 0.5 * h * aspect, 0.5 * (x0 + x1) + 0.5 * h * aspect
        else:
            y0, y1 = 0.5 * (y0 + y1) - 0.5 * w / aspect, 0.5 * (y0 + y1) + 0.5 * w / aspect
    return [int(round(v)) for v in (x0, y0, x1, y1)]


def cut(img, box, fill=None):
    """Crop with padding outside the picture (transparent, or the given RGBA fill)."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    out = torch.zeros(y1 - y0, x1 - x0, 4, device=DEV)
    if fill is not None:
        out[:] = torch.tensor(fill, device=DEV, dtype=torch.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def background():
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=DEV), torch.linspace(-1, 1, W, device=DEV), indexing="ij")
    r = torch.sqrt((xx * 0.85) ** 2 + (yy * 1.0) ** 2).clamp(0, 1.4) / 1.4
    w = (1 - r) ** 1.6
    e, m = torch.tensor(BG_EDGE, device=DEV) / 255, torch.tensor(BG_MID, device=DEV) / 255
    return e + (m - e) * w[..., None]


def flat(rgb):
    return (torch.tensor(rgb, device=DEV).float() / 255).expand(H, W, 3).contiguous()


PAGE = (11, 13, 16)                                                         # the page colour of showcase/site (--clean: the loop sits on it)
BG = None


# ---------------------------------------------------------------------------------------------- text
_fonts = {}


def font(size, weight="Regular"):
    k = (size, weight)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT % weight, size, index=2)      # index 2: Simplified Chinese
    return _fonts[k]


def text_width(s, size, weight="Regular"):
    return font(size, weight).getlength(s)


class Layer:
    """A transparent full-width strip to draw text and shapes on with PIL; to_tensor() crops it to what was drawn."""

    def __init__(self, w=W, h=H):
        self.im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def text(self, xy, s, size, colour=FG, weight="Regular", anchor="la", alpha=255):
        self.d.text(xy, s, font=font(size, weight), fill=tuple(colour) + (alpha,), anchor=anchor)
        return self

    def to_tensor(self):
        box = self.im.getbbox()
        if box is None:
            return None, 0, 0
        return tens(np.array(self.im.crop(box))), box[0], box[1]


_cache = {}


def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def put_layer(frame, key, make, alpha=1.0):
    img, x, y = cached(key, make)
    if img is not None:
        blit(frame, img, x, y, alpha)
    return frame


def header(stage):
    """Pipeline strip at the top: the steps, the current one in the accent colour, the groups above them."""
    L = Layer()
    size, gap = 24, 46
    labels = ["%s %s" % (NUM[i], s) for i, s in enumerate(T(STAGES_ZH, STAGES_EN))]
    ws = [text_width(s, size) for s in labels]
    total = sum(ws) + gap * (len(ws) - 1)
    x = (W - total) / 2
    xs = []
    for i, (s, w) in enumerate(zip(labels, ws)):
        col = ACC if i == stage else (FG if i < stage else DIM)
        L.text((x, 62), s, size, col, "Medium" if i == stage else "Regular")
        if i == stage:
            L.d.rounded_rectangle((x, 100, x + w, 104), radius=2, fill=ACC + (255,))
        xs.append((x, x + w))
        x += w + gap
    for group, i0, i1 in T(GROUPS_ZH, GROUPS_EN):
        a, b = xs[i0][0], xs[i1][1]
        col = (FG if i0 <= stage <= i1 else SUB) + ((235 if i0 <= stage <= i1 else 150),)
        L.d.line((a, 44, a, 38, b, 38, b, 44), fill=col, width=2)
        L.text(((a + b) / 2, 30), group, 18, col[:3], "Medium", anchor="ms", alpha=col[3])
    return L.to_tensor()


def fitted(s, size, weight="Regular", width=W - 200):
    """The largest font size up to size at which s fits in width pixels."""
    while size > 16 and text_width(s, size, weight) > width:
        size -= 1
    return size


def caption(title, sub=None, sub2=None):
    L = Layer()
    L.text((96, H - 168), title, fitted(title, 46, "Bold"), FG, "Bold")
    if sub:
        L.text((98, H - 100), sub, fitted(sub, 28), SUB)
    if sub2:
        L.text((98, H - 60), sub2, fitted(sub2, 28), SUB)
    return L.to_tensor()


def shade_bottom(frame, strength=0.55, height=300):
    g = torch.linspace(0, 1, height, device=DEV) ** 1.6 * strength
    frame[H - height:] *= (1 - g)[:, None, None]
    return frame


CLEAN = False                                                               # --clean: pictures only (the page's loop)


def chrome(frame, stage, title, sub=None, sub2=None, alpha=1.0, k=None):
    """The pipeline strip and the caption of a step, fading in with alpha."""
    if CLEAN:
        return frame
    shade_bottom(frame, 0.55 * alpha)
    if stage is not None:
        put_layer(frame, ("header", stage), lambda: header(stage), alpha)
    put_layer(frame, ("caption", title, sub, sub2), lambda: caption(title, sub, sub2), alpha)
    return frame


def label(frame, s, x, y, size=26, colour=FG, weight="Medium", anchor="ma", alpha=1.0, dot=None):
    def make():
        L = Layer()
        if dot:
            w = text_width(s, size, weight)
            x0 = x - w / 2 if anchor[0] == "m" else x
            L.d.ellipse((x0 - 28, y + size * 0.62 - 7, x0 - 14, y + size * 0.62 + 7), fill=tuple(dot) + (255,))
        L.text((x, y), s, size, colour, weight, anchor=anchor)
        return L.to_tensor()
    return put_layer(frame, ("label", s, x, y, size, colour, weight, anchor, tuple(dot) if dot else None), make, alpha)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ramp(i, n, a=0, b=None):
    """0 -> 1 over frames [a, b) of n."""
    b = n if b is None else b
    return ease((i - a) / max(b - a, 1))


# ---------------------------------------------------------------------------------------------- coats
def coat_cam(coat, yaw, pitch, dist, target=None, dy=0.0):
    cam, scale, depth = coat.camera((yaw, pitch, dist), target, W, H)
    if dy:
        cam = dataclasses.replace(cam, cy=cam.cy + dy)
    return cam, scale, depth


@torch.no_grad()
def draw_coat(coat, cam, scale, sheen=0.35, moved=True, rgb=None):
    """The coat (its current lean and press) over the background: premultiplied picture + transmittance."""
    m, nf = coat.m, coat.m.n_fur
    a, b = coat.endpoints() if moved else (m.a, m.b)
    rec = screen_records(a, b, m.R, m.s, m.blur / (scale * scale), coat.rho, cam)
    if rgb is None:
        rgb = coat.rgb["color"]
        if sheen > 0 and moved:
            v = rec["view"][:nf]
            side = torch.linalg.cross(F.normalize(b[:nf] - a[:nf], dim=-1, eps=1e-12), v).norm(dim=-1) - torch.linalg.cross(coat.dir0, v).norm(dim=-1)
            rgb = torch.cat([rgb[:nf] * (1.0 + sheen * side)[:, None].clamp_min(0), rgb[nf:]])
    img, T, _ = render(None, None, None, None, None, None, rgb, cam, bg=(0.0, 0.0, 0.0), rec=rec)
    return img, T


@torch.no_grad()
def draw_model(m, cam, scale, rgb):
    rec = screen_records(m.a, m.b, m.R, m.s, m.blur / (scale * scale), m.density().detach(), cam)
    img, T, _ = render(None, None, None, None, None, None, rgb, cam, bg=(0.0, 0.0, 0.0), rec=rec)
    return img, T


def over_bg(img, T, bg=None):
    bg = BG if bg is None else bg
    return img + T[..., None] * bg


def body_centre(coat):
    V = coat.m.V
    return (0.5 * (V.max(0).values + V.min(0).values)).tolist()


def poses(coat):
    """Good orbit yaws of a coat (fusion.showcase.Coat.poses): side view with the head on the left, turn towards the face."""
    return coat.poses()


class Ctx:
    def __init__(self, a):
        self.a = a
        self.coats = {}
        self.extra = {}

    def run(self, animal):
        return os.path.join(self.a.runs, dict((k, r) for k, _, r, _ in ANIMALS)[animal])

    def coat(self, animal):
        if animal not in self.coats:
            hero = dict((k, h) for k, _, _, h in ANIMALS)[animal]
            t = time.time()
            self.coats[animal] = Coat(animal, os.path.join(self.run(animal), "fit"), DEV, hero=hero)
            print("  loaded %s in %.1f s" % (animal, time.time() - t), flush=True)
        return self.coats[animal]

    def drop(self, animal):
        self.coats.pop(animal, None)
        torch.cuda.empty_cache()

    def metrics(self, animal):
        h = json.load(open(os.path.join(self.run(animal), "fit", "metrics.json")))["history"][-1]
        tot = sum(float(l.split("\t")[1]) for l in open(os.path.join(self.run(animal), "timing.tsv")) if l.strip())
        return dict(psnr=h["psnr"], ssim=h["ssim"], lpips=h["lpips"], iou=h["iou"], minutes=tot / 60, fit_min=h["fit_seconds"] / 60)


# ---------------------------------------------------------------------------------------------- segments
def seg_title(ctx, n):
    coat = ctx.coat("fox")
    ps = poses(coat)
    coat.reset()
    for i in range(n):
        t = i / n
        for _ in range(3):
            coat.step(1 / (3 * FPS), wind=0.18)
        coat.contact.zero_()
        cam, scale, _ = coat_cam(coat, ps["side"] + ps["turn"] * (0.55 + 0.35 * t), ps["pitch"], 1.12, ps["centre"], dy=250)
        img, Tr = draw_coat(coat, cam, scale)
        f = over_bg(img, Tr) * (0.40 + 0.1 * ramp(i, n))
        a = ramp(i, n, 4, 24)
        label(f, "PatchLocks", W / 2, 118, 78, ACC, "Bold", alpha=a)
        label(f, PAPER_TITLE[0], W / 2, 232, 40, FG, "Medium", alpha=a)
        label(f, PAPER_TITLE[1], W / 2, 284, 40, FG, "Medium", alpha=a)
        label(f, AUTHORS, W / 2, 370, 28, FG, "Regular", alpha=ramp(i, n, 14, 34))
        label(f, T(AFFIL_ZH, AFFIL_EN), W / 2, 414, 24, SUB, "Regular", alpha=ramp(i, n, 14, 34))
        label(f, T("本视频：公开代码的完整流程，在 PatchLocks 之外加了网格配准与 3D 高斯发丝泼溅上色",
                   "This video: the released code, which adds mesh registration and a strand-splatting color fit to PatchLocks"),
              W / 2, 478, 24, SUB, "Regular", alpha=ramp(i, n, 34, 58))
        yield f


def thumbs(ctx, animal, views, tw, th):
    case = os.path.join(ctx.a.cases, animal, "all_views")
    out = []
    for v in views:
        ph = imread(os.path.join(case, "images_2", v + ".png"))[..., :3]
        mk = torch.from_numpy(cv2.imread(os.path.join(case, "masks_2", "body", v + ".png"), 0) > 127).to(DEV).float()
        ph = torch.cat([ph, torch.ones_like(ph[..., :1])], -1)
        box = crop_box(mk, 0.12, tw / th)
        out.append(rounded(resize(cut(ph, box, (1, 1, 1, 1)), tw, th), 10))
    return out


def seg_input(ctx, n):
    views = json.load(open(os.path.join(ctx.a.cases, "cat", "splits.json")))["fit"]
    tw, th, g = 262, 196, 14
    th_imgs = cached(("thumbs", "cat"), lambda: thumbs(ctx, "cat", views, tw, th))
    mesh = cached(("mesh_case",), lambda: imread(os.path.join(ctx.a.assets, "mesh_case.png")))
    mbox = crop_box(mesh[..., 3], 0.06)
    mesh_c = cached(("mesh_case_c",), lambda: fit(cut(mesh, mbox), 640, 560))
    x0, y0 = 110, 230
    for i in range(n):
        f = BG.clone()
        for k, im in enumerate(th_imgs):
            r, c = divmod(k, 4)
            a = ramp(i, n, 4 + 3 * k, 14 + 3 * k)
            blit(f, im, x0 + c * (tw + g), y0 + r * (th + g) + 12 * (1 - a), a)
        a = ramp(i, n, 30, 50)
        centred(f, mesh_c, 1500, 560 - 10 * (1 - a), a)
        label(f, T("12 个拟合视角的图像", "12 input views"), x0 + 2 * (tw + g) - g / 2, 170, 28, FG, alpha=ramp(i, n, 0, 12))
        label(f, T("无毛身体网格（数据集提供）", "Furless body mesh (from the dataset)"), 1500, 170, 28, FG, alpha=ramp(i, n, 26, 40))
        yield chrome(f, 0, T("① 输入：多视角图像 + 无毛身体网格", "① Input: calibrated views + a furless body mesh"),
                     T("猫（NeuralFur 基准，CG 渲染图）：12 个视角用于拟合，另外 24 个视角留作评测，全程不参与拟合",
                       "Cat (NeuralFur benchmark, CGI renderings): 12 views are fitted, the other 24 are held out for scoring"),
                     alpha=ramp(i, n, 0, 10))


def seg_register(ctx, n):
    st = json.load(open(os.path.join(ctx.a.assets, "stats.json")))
    before = cached(("ol_case",), lambda: imread(os.path.join(ctx.a.assets, "outline_case.png")))
    after = cached(("ol_reg",), lambda: imread(os.path.join(ctx.a.assets, "outline_reg.png")))
    mesh = cached(("mesh_case",), lambda: imread(os.path.join(ctx.a.assets, "mesh_case.png")))
    box = crop_box(mesh[..., 3], 0.10, 860 / 600)
    b = cached(("ol_case_c",), lambda: rounded(fit(cut(before, box, (1, 1, 1, 1)), 860, 600), 14))
    c = cached(("ol_reg_c",), lambda: rounded(fit(cut(after, box, (1, 1, 1, 1)), 860, 600), 14))
    for i in range(n):
        f = BG.clone()
        centred(f, b, W / 2 - 450, 545, ramp(i, n, 0, 12))
        centred(f, c, W / 2 + 450, 545, ramp(i, n, 22, 36))
        label(f, T("配准前：网格有 %.1f%% 在图像轮廓之外", "Before: %.1f%% of the mesh outside the image outline") % (100 * st["case"]["outside"]),
              W / 2 - 450, 190, 28, FG, dot=RED, alpha=ramp(i, n, 0, 12))
        label(f, T("配准后：%.1f%%", "After: %.1f%%") % (100 * st["reg"]["outside"]), W / 2 + 450, 190, 28, FG, dot=GREEN, alpha=ramp(i, n, 22, 36))
        yield chrome(f, 1, T("② 网格配准（代码新增，不在论文中）", "② Mesh registration (added in the code, not in the paper)"),
                     T("嵌入式变形图把网格推回各视角的轮廓内：毛发才会长在正确的皮肤上，",
                       "An embedded deformation graph moves the mesh inside the image outlines, so the fur grows on the right skin;"),
                     T("否则 PatchLocks 的轮廓步骤会把这段偏差当成毛的长度", "otherwise PatchLocks' silhouette step would read the offset as fur length"),
                     alpha=ramp(i, n, 0, 10))


def seg_flow(ctx, n):
    flow = cached(("flow",), lambda: imread(os.path.join(ctx.a.assets, "flow.png")))
    pat = cached(("patches",), lambda: imread(os.path.join(ctx.a.assets, "patches.png")))
    box = crop_box(flow[..., 3], 0.06, 860 / 600)
    fl = cached(("flow_c",), lambda: fit(cut(flow, box), 860, 600))
    pa = cached(("patches_c",), lambda: fit(cut(pat, box), 860, 600))
    meta = json.load(open(os.path.join(ctx.a.assets, "patches", "patches.json")))
    for i in range(n):
        f = BG.clone()
        centred(f, fl, W / 2 - 450, 545, ramp(i, n, 0, 12))
        centred(f, pa, W / 2 + 450, 545, ramp(i, n, 30, 44))
        label(f, T("毛流场：颜色与短线 = 毛的走向", "Fur flow: hue and strokes = direction"), W / 2 - 450, 190, 28, FG, alpha=ramp(i, n, 0, 12))
        label(f, T("%d 个互相重叠的表面小块（白点 = 块中心）", "%d overlapping surface patches (dots: centers)") % meta["n_patches"],
              W / 2 + 450, 190, 28, FG, alpha=ramp(i, n, 30, 44))
        yield chrome(f, 2, T("③ PatchLocks：毛流场与表面分块", "③ PatchLocks: fur flow and surface patches"),
                     T("毛流由 12 个视角里的毛发方向闭式求出；身体被切成互相重叠的小块，块的坐标系顺着毛流",
                       "The flow is solved in closed form from the fur orientation in the 12 views; patch frames follow it"),
                     alpha=ramp(i, n, 0, 10))


def seg_diffusion(ctx, n):
    d = os.path.join(ctx.a.assets, "patches")
    meta = json.load(open(os.path.join(d, "patches.json")))
    ps = meta["patches"]
    S, gap = 236, 44
    x0 = (W - len(ps) * S - (len(ps) - 1) * gap) / 2
    photos = cached(("pp",), lambda: [rounded(resize(imread(os.path.join(d, "patch_%d_photo.png" % p["k"])), S, S), 12) for p in ps])
    strands = cached(("ps",), lambda: [resize(imread(os.path.join(d, "patch_%d_strands.png" % p["k"])), S, S) for p in ps])
    panel = cached(("panel", S), lambda: rounded(torch.cat([torch.full((S, S, 3), 0.075, device=DEV), torch.ones(S, S, 1, device=DEV)], -1), 12))
    for i in range(n):
        f = BG.clone()
        for k, p in enumerate(ps):
            x = x0 + k * (S + gap)
            a = ramp(i, n, 2 + 3 * k, 12 + 3 * k)
            blit(f, photos[k], x, 200, a)
            label(f, part(p["part"]), x + S / 2, 200 + S + 12, 24, SUB, "Regular", alpha=a)
            b = ramp(i, n, 40 + 6 * k, 62 + 6 * k)
            blit(f, panel, x, 592, a)
            blit(f, strands[k], x, 592 + 14 * (1 - b), b)
            label(f, "↓", x + S / 2, 482, 34, ACC if b > 0 else DIM, "Bold", alpha=a)
        label(f, T("每块在一个视角里的图像（模型的条件之一）", "Each patch in one of its views (part of the condition)"), W / 2, 152, 26, FG, alpha=ramp(i, n, 0, 12))
        label(f, T("扩散先验：多视角图像特征 + 皮肤几何，10 步采样", "Diffusion prior: multi-view image features + skin geometry, 10 steps"),
              W / 2, 534, 24, ACC, "Medium", alpha=ramp(i, n, 30, 44))
        label(f, T("采样出的发丝（同一视角画出）", "Sampled strands (drawn from the same view)"), W / 2, 592 + S + 16, 26, FG, alpha=ramp(i, n, 40, 56))
        yield chrome(f, 3, T("④ PatchLocks：几何条件的分块扩散先验", "④ PatchLocks: the geometry-conditioned patch diffusion prior"),
                     T("先验给出每块发丝的形状和长度；重叠的块在每个发根处融合，再按多视角拟合的方向与轮廓长度修正：整身 %s 万根发丝"
                       % round(meta["n_strands"] / 1e4),
                       "It gives each patch its strand shape and length; patches blend at the roots, then the fit sets direction and silhouette"
                       " length: %.1fM strands" % (meta["n_strands"] / 1e6)),
                     alpha=ramp(i, n, 0, 10))


def cat_models(ctx):
    if "cat_start" not in ctx.extra:
        coat = ctx.coat("cat")
        fit_dir = os.path.join(ctx.run("cat"), "fit")
        case_root = torch.load(os.path.join(fit_dir, "appearance.pt"), map_location="cpu")["args"]["case"]
        cams = load_case(case_root, DEV, views="fit")["cams"]
        sm, _ = start_model(fit_dir, DEV, cams)
        tone, base = strand_tone(sm)
        ctx.extra["cat_start"] = (sm, tone, base)
        ctx.extra["cat_centre"] = body_centre(coat)
    return ctx.coat("cat"), ctx.extra["cat_start"], ctx.extra["cat_centre"]


def seg_groom(ctx, n):
    coat, (sm, tone, base), centre = cat_models(ctx)
    for i in range(n):
        t = i / n
        ps = poses(coat)
        cam, scale, _ = coat_cam(coat, ps["side"] + ps["turn"] * (0.05 + 0.30 * t), ps["pitch"], 1.08, centre, dy=-30)
        img, Tr = draw_model(sm, cam, scale, hair_colours(sm, sm.a, sm.b, cam, tone, base))
        f = over_bg(img, Tr)
        label(f, T("1,200,000 根发丝 · 每根 32 个点 · 尚未上色", "1,200,000 strands · 32 points each · no color yet"), W - 96, 150, 26, SUB, "Regular",
              anchor="ra", alpha=ramp(i, n, 6, 20))
        yield chrome(f, 3, T("PatchLocks 的输出：整身发丝（几何）", "PatchLocks output: the strand groom (geometry)"),
                     T("发根长在配准后的网格上；此时还没有颜色（这里按发丝方向打光显示）",
                       "Rooted on the registered mesh; it has no color yet (shaded by strand direction here)"), alpha=ramp(i, n, 0, 10))


def seg_colour(ctx, n):
    coat, (sm, tone, base), centre = cat_models(ctx)
    for i in range(n):
        t = i / n
        ps = poses(coat)
        cam, scale, _ = coat_cam(coat, ps["side"] + ps["turn"] * (0.35 - 0.45 * t), ps["pitch"], 1.08, centre, dy=-30)
        img0, T0 = draw_model(sm, cam, scale, hair_colours(sm, sm.a, sm.b, cam, tone, base))
        img1, T1 = draw_coat(coat, cam, scale, moved=False)
        g, c = over_bg(img0, T0), over_bg(img1, T1)
        xw = W * (1.15 - 1.3 * ramp(i, n, 10, int(0.75 * n)))           # wipe from right to left
        xs = torch.arange(W, device=DEV).float()
        m = ((xs - xw) / 6).clamp(0, 1)[None, :, None]                   # right of the line: colour
        f = g * (1 - m) + c * m
        if 0 < xw < W:
            f[:, int(xw):int(xw) + 2] = f[:, int(xw):int(xw) + 2] * 0.3 + torch.tensor(ACC, device=DEV) / 255 * 0.7
        label(f, T("PatchLocks 发丝", "PatchLocks strands"), 96, 150, 26, SUB, "Regular", anchor="la", alpha=1 - ramp(i, n, int(0.6 * n), int(0.8 * n)))
        label(f, T("+ 3DGS 上色与微调", "+ strand-splatting color and fine-tune"), W - 96, 150, 26, ACC, "Medium", anchor="ra", alpha=ramp(i, n, 10, 24))
        yield chrome(f, 4, T("⑤ 3D 高斯发丝泼溅：上色与微调（代码新增，不在论文中）", "⑤ Strand splatting: color and fine-tune (added in the code, not in the paper)"),
                     T("每根发丝变成 4 段高斯，用 12 个视角学颜色，并在边界内微调发丝的长度、走向和高度",
                       "Each strand becomes 4 Gaussian segments; color is learned from the 12 views, geometry is fine-tuned within bounds"),
                     T("单卡约 8 分钟；评测用的是同一个渲染器", "About 8 min on one GPU; the same renderer is used for scoring"), alpha=ramp(i, n, 0, 10))


def seg_heldout(ctx, n):
    run = ctx.run("cat")
    met = ctx.metrics("cat")
    held = sorted(h[:-4] for h in os.listdir(os.path.join(run, "fit", "test_final")) if h.endswith(".png"))
    case = os.path.join(ctx.a.cases, "cat", "all_views")
    area = {v: int((cv2.imread(os.path.join(case, "masks_2", "body", v + ".png"), 0) > 127).sum()) for v in held}
    pick = sorted(sorted(held, key=lambda v: -area[v])[:3])
    PW, PH = 1280, 720

    def pair(v):
        ph = imread(os.path.join(case, "images_2", v + ".png"))[..., :3]
        mk = torch.from_numpy(cv2.imread(os.path.join(case, "masks_2", "body", v + ".png"), 0) > 127).to(DEV).float()
        ph = torch.where(mk[..., None] > 0, ph, torch.ones_like(ph))   # the photo as it was scored: on a white page
        rd = imread(os.path.join(run, "fit", "test_final", v + ".png"))[..., :3]
        box = crop_box(mk, 0.14, PW / PH)
        one = lambda x: resize(cut(torch.cat([x, torch.ones_like(x[..., :1])], -1), box, (1, 1, 1, 1)), PW, PH)  # noqa: E731
        return one(ph), one(rd)
    pairs = cached(("held", tuple(pick)), lambda: [pair(v) for v in pick])
    per = n // len(pairs)
    xs = torch.arange(PW, device=DEV).float()
    for i in range(n):
        k = min(i // per, len(pairs) - 1)
        j = i - k * per
        ph, rd = pairs[k]
        s = 0.5 + 0.36 * math.sin(2 * math.pi * (j / per) - 0.5 * math.pi) * -1
        xw = PW * s
        m = ((xs - xw) / 2).clamp(0, 1)[None, :, None]
        pic = ph * (1 - m) + rd * m                                       # left: photo, right: render
        pic[:, int(xw):int(xw) + 3, :3] = torch.tensor(ACC, device=DEV) / 255
        pic = rounded(pic, 16)
        f = BG.clone()
        x0, y0 = (W - PW) / 2, 150
        blit(f, pic, x0, y0, ramp(j, per, 0, 6) if k > 0 else ramp(i, n, 0, 10))
        label(f, T("图像", "Image"), x0 + 24, y0 + 18, 26, (40, 40, 40), "Medium", anchor="la")
        label(f, T("渲染", "Render"), x0 + PW - 24, y0 + 18, 26, (40, 40, 40), "Medium", anchor="ra")
        label(f, T("留出视角 %s（%d / %d）", "Held-out view %s (%d / %d)") % (pick[k], k + 1, len(pairs)), W / 2, y0 + PH + 14, 24, SUB, "Regular")
        yield chrome(f, 5, T("⑥ 留出视角评测：没参与拟合的 24 个视角", "⑥ Held-out views: the 24 views the fit never sees"),
                     T("PSNR %.2f dB · SSIM %.3f · LPIPS %.3f · 轮廓 IoU %.3f", "PSNR %.2f dB · SSIM %.3f · LPIPS %.3f · outline IoU %.3f")
                     % (met["psnr"], met["ssim"], met["lpips"], met["iou"]),
                     alpha=ramp(i, n, 0, 10))


def wind_streaks(n_lines=26, seed=1):
    rng = np.random.default_rng(seed)
    return dict(y=rng.uniform(120, H - 200, n_lines), x=rng.uniform(0, W, n_lines), v=rng.uniform(700, 1300, n_lines),
                l=rng.uniform(60, 200, n_lines), a=rng.uniform(0.04, 0.10, n_lines))


def draw_streaks(f, st, t, strength, direction):
    if strength <= 0.01:
        return f
    ov = np.zeros((H, W, 4), np.uint8)
    dx, dy = direction
    for y, x, v, l, a in zip(st["y"], st["x"], st["v"], st["l"], st["a"]):
        px = (x + v * t * dx) % (W + 400) - 200
        py = y + v * t * dy * 0.2
        p0 = (int(px - l * dx), int(py - l * dy * 0.2))
        p1 = (int(px), int(py))
        cv2.line(ov, p0, p1, (235, 238, 240, int(255 * a * strength)), 2, cv2.LINE_AA)
    return blit(f, tens(ov), 0, 0)


def seg_wind(ctx, n):
    coat = ctx.coat("fox")
    ps = poses(coat)
    centre = ps["centre"]
    coat.reset()
    st = wind_streaks(26)
    y0 = ps["side"] + 0.25 * ps["turn"]
    cam0, _, _ = coat_cam(coat, y0, ps["pitch"], 0.9, centre, dy=-10)
    p0 = cam0.R @ torch.tensor(centre, device=DEV) + cam0.t
    p1 = cam0.R @ (torch.tensor(centre, device=DEV) + 0.1 * coat.wind_dir) + cam0.t
    d = np.array([float(p1[0] / p1[2] - p0[0] / p0[2]), float(p1[1] / p1[2] - p0[1] / p0[2])])
    d = d / max(np.linalg.norm(d), 1e-9)
    for i in range(n):
        t = i / FPS
        w = 0.95 * ramp(i, n, 0, int(0.25 * n)) * (1 - ramp(i, n, int(0.8 * n), n))
        for _ in range(3):
            coat.step(1 / (3 * FPS), wind=w)
        coat.contact.zero_()
        u = 0.0 if CLEAN else i / n                                       # the loop keeps its camera still
        cam, scale, _ = coat_cam(coat, y0 + 0.30 * ps["turn"] * u, ps["pitch"], 0.9 - 0.12 * u, centre, dy=-10)
        img, Tr = draw_coat(coat, cam, scale)
        f = over_bg(img, Tr)
        if not CLEAN:
            draw_streaks(f, st, t, w, d)
        yield chrome(f, 6, T("⑦ 输出是一根根真正的发丝：风吹", "⑦ The output is explicit strands: wind"),
                     T("发根固定在皮肤上，每根发丝是一根简单的阻尼弹簧（展示效果，不是毛发模拟器）",
                       "Roots stay on the skin and every strand is a simple damped spring (a display effect, not a hair simulator)"),
                     alpha=ramp(i, n, 0, 10))


def project_pt(cam, p):
    q = cam.R @ p + cam.t
    return float(cam.fx * q[0] / q[2] + cam.cx), float(cam.fy * q[1] / q[2] + cam.cy)


def seg_stroke(ctx, n):
    coat = ctx.coat("fox")
    ps = poses(coat)
    centre = ps["centre"]
    coat.reset()
    yaw, pitch, dist = ps["side"] + 0.15 * ps["turn"], ps["pitch"] + 0.22, 0.62
    cam, scale, depth = coat_cam(coat, yaw, pitch, dist, centre, dy=40)
    # the back line: top of the outline in the picture, between the shoulders and the hips
    _, Tr = draw_coat(coat, cam, scale, moved=False)
    alpha = (1 - Tr).cpu().numpy()
    cols = np.nonzero((alpha > 0.5).any(0))[0]
    head = coat.face_point()
    hx = project_pt(cam, head)[0] if head is not None else W
    xa, xb = cols.min(), cols.max()
    span = xb - xa
    if hx > (xa + xb) / 2:                                               # strokes run with the grain: head to tail
        xs = (xa + 0.68 * span, xa + 0.22 * span)
    else:
        xs = (xa + 0.32 * span, xa + 0.78 * span)

    def back_y(x):
        c = alpha[:, int(np.clip(x, 0, W - 1))]
        top = np.argmax(c > 0.5)
        bottom = H - 1 - np.argmax(c[::-1] > 0.5)
        return top + 0.22 * (bottom - top)

    # three strokes: with the grain, against it, with it again; pauses in between
    plan = [(0.10, 0.36, xs[0], xs[1]), (0.44, 0.66, xs[1], xs[0]), (0.74, 0.88, xs[0], xs[1])]
    hand = dict(contact=None)
    trail = []
    radius = 0.07 * coat.size
    for i in range(n):
        t = i / n
        samples = []
        for (a, b, x0, x1) in plan:
            if a <= t <= b:
                for s in (0.5, 1.0):
                    u = ease(((i - 1 + s) / n - a) / (b - a))
                    x = x0 + (x1 - x0) * u
                    samples.append((x, back_y(x) + 18 * math.sin(math.pi * u)))
        if samples:
            picked = coat.pick(cam, [list(s) for s in samples], depth)
            for (x, y), pt in zip(samples, picked):
                if pt is None:
                    hand["contact"] = None
                    continue
                if hand["contact"] is not None and math.dist(pt[0], hand["contact"]) < 2.5 * radius:
                    coat.stroke(hand["contact"], pt[0], radius, cam.campos, 1.0)
                else:
                    coat.touch(pt[0], radius, cam.campos)
                hand["contact"] = pt[0]
                hand["depth"] = pt[1]
            trail.append(samples[-1])
        else:
            hand["contact"] = None
            trail.append(None)
        for _ in range(3):
            coat.step(1 / (3 * FPS), memory=0.55)
        coat.contact.zero_()
        img, Tr = draw_coat(coat, cam, scale)
        f = over_bg(img, Tr)
        # the hand: a ring where it touches, with a short fading trail
        ov = np.zeros((H, W, 4), np.uint8)
        pts = [p for p in trail[-14:] if p is not None]
        for k in range(1, len(pts)):
            a = int(110 * k / len(pts))
            cv2.line(ov, tuple(int(v) for v in pts[k - 1]), tuple(int(v) for v in pts[k]), (255, 236, 210, a), 6, cv2.LINE_AA)
        if samples:
            r_px = int(min(radius * cam.fx / max(hand.get("depth", depth), 1e-3), 0.12 * H))
            c = tuple(int(v) for v in samples[-1])
            cv2.circle(ov, c, r_px, (255, 255, 255, 16), -1, cv2.LINE_AA)
            cv2.circle(ov, c, r_px, (255, 255, 255, 230), 3, cv2.LINE_AA)
        blit(f, tens(ov), 0, 0)
        yield chrome(f, 6, T("抚摸：手带动发梢、压低毛发", "Touch: the hand drags the tips and presses the coat down"),
                     T("顺毛摸会把毛抚平，逆毛摸会把毛掀起；松手后毛发慢慢回弹，留下的毛向逐渐消失",
                       "Stroking with the grain smooths the coat, against it lifts it; the coat then slowly springs back"),
                     alpha=ramp(i, n, 0, 10))


def seg_gallery(ctx, n):
    ctx.extra.pop("cat_start", None)                                     # room for the other animals
    torch.cuda.empty_cache()
    per = n // len(ANIMALS)
    for k, (key, zh, _, _) in enumerate(ANIMALS):
        coat = ctx.coat(key)
        ps = poses(coat)
        met = ctx.metrics(key)
        coat.reset()
        for j in range(per):
            t = j / per
            cam, scale, _ = coat_cam(coat, ps["side"] + ps["turn"] * (-0.25 + 1.05 * t), ps["pitch"], 1.05, ps["centre"], dy=-40)
            for _ in range(3):
                coat.step(1 / (3 * FPS), wind=0.12)
            coat.contact.zero_()
            img, Tr = draw_coat(coat, cam, scale)
            f = over_bg(img, Tr)
            a = ramp(j, per, 0, 8) * (1 - ramp(j, per, per - 6, per))
            f = BG + (f - BG) * a
            label(f, "%d / 5" % (k + 1), W - 96, 150, 24, SUB, "Regular", anchor="ra")
            yield chrome(f, None, name(key),
                         T("留出视角 PSNR %.2f dB · SSIM %.3f · LPIPS %.3f", "Held-out views: PSNR %.2f dB · SSIM %.3f · LPIPS %.3f")
                         % (met["psnr"], met["ssim"], met["lpips"]),
                         T("公开代码全流程 %.0f 分钟（单张 RTX 5080），其中上色微调 %.0f 分钟",
                           "Released code, whole run %.0f min on one RTX 5080, of which %.0f min color fit") % (met["minutes"], met["fit_min"]))
        if key not in ("cat", "fox"):
            ctx.drop(key)


def seg_end(ctx, n):
    rows = [(name(key), ctx.metrics(key)) for key, _, _, _ in ANIMALS]

    def make():
        L = Layer()
        L.text((W / 2, 130), T("公开代码的整条流程", "The released pipeline"), 44, FG, "Bold", anchor="ma")
        steps = T(["图像 + 网格", "网格配准", "PatchLocks：毛流 · 分块 · 扩散生成发丝", "3DGS：上色 · 微调", "可交互的发丝"],
                  ["Views + mesh", "Registration", "PatchLocks: flow, patches, prior", "Strand splatting: color", "Explicit strands"])
        size, gap = 28, 54
        while size > 18 and sum(text_width(s, size, "Medium") + 48 for s in steps) + gap * (len(steps) - 1) > W - 160:
            size -= 1
        widths = [text_width(s, size, "Medium") + 48 for s in steps]
        x = (W - sum(widths) - gap * (len(steps) - 1)) / 2
        for i, (s, w) in enumerate(zip(steps, widths)):
            hl = i in (2, 3)
            L.d.rounded_rectangle((x, 216, x + w, 276), radius=14, outline=(ACC if hl else SUB) + (255,), width=2, fill=(255, 255, 255, 10))
            L.text((x + w / 2, 246), s, size, ACC if hl else FG, "Medium", anchor="mm")
            if i < len(steps) - 1:
                L.text((x + w + gap / 2, 246), "→", 30, SUB, "Regular", anchor="mm")
            x += w + gap
        cols = [(T("动物", "Animal"), 520), ("PSNR (dB)", 760), ("SSIM", 960), ("LPIPS", 1150), (T("全流程用时", "Whole run"), 1390)]
        y = 360
        for head, cx in cols:
            L.text((cx, y), head, 26, SUB, "Medium", anchor="ma")
        L.d.line((420, y + 50, 1500, y + 50), fill=SUB + (120,), width=1)
        for r, (who, mt) in enumerate(rows):
            yy = y + 78 + r * 64
            vals = [who, "%.2f" % mt["psnr"], "%.3f" % mt["ssim"], "%.3f" % mt["lpips"], T("%.0f 分钟", "%.0f min") % mt["minutes"]]
            for (_, cx), v in zip(cols, vals):
                L.text((cx, yy), v, 30, FG, "Regular", anchor="ma")
        y2 = y + 78 + 5 * 64 + 26
        L.text((W / 2, y2), T("公开代码在 NeuralFur 基准上的结果（论文未报告）：每只 12 个视角拟合、24 个视角评测 · 单张 RTX 5080",
                              "Released code on the NeuralFur benchmark (not reported in the paper): 12 views fitted, 24 held out · one RTX 5080"),
               24, SUB, anchor="ma")
        L.text((W / 2, y2 + 92), T("论文：PatchLocks（arXiv）      代码与先验权重：", "Paper: PatchLocks (arXiv)      Code and prior weights: ") + CODE_URL,
               28, FG, "Medium", anchor="ma")
        return L.to_tensor()
    for i in range(n):
        f = BG.clone()
        put_layer(f, ("end",), make, ramp(i, n, 0, 14))
        yield f


SEGMENTS = [("title", seg_title, 6.5), ("input", seg_input, 6.0), ("register", seg_register, 7.0), ("flow", seg_flow, 6.5),
            ("diffusion", seg_diffusion, 8.0), ("groom", seg_groom, 6.0), ("colour", seg_colour, 8.0), ("heldout", seg_heldout, 9.0),
            ("wind", seg_wind, 10.0), ("stroke", seg_stroke, 12.0), ("gallery", seg_gallery, 17.5), ("end", seg_end, 7.5)]


def main():
    global BG, CLEAN, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("zh", "en"), default="zh", help="language of the captions")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--stills", default="")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--clean", action="store_true", help="no pipeline strip and captions, the page colour as a flat background; the wind "
                    "segment keeps its camera still")
    a = ap.parse_args()
    CLEAN, LANG = a.clean, a.lang
    BG = flat(PAGE) if CLEAN else background()
    ctx = Ctx(a)
    only = [s for s in a.only.split(",") if s]
    segs = [s for s in SEGMENTS if not only or s[0] in only]
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ff = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                           "-r", str(FPS / a.every if a.every > 1 else FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                           "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    prev, XF = None, 8
    t_all = time.time()
    total = 0
    for name, fn, sec in segs:
        n = int(round(sec * FPS))
        t0 = time.time()
        for i, f in enumerate(fn(ctx, n)):
            if prev is not None and i < XF:                                    # cross-fade from the last segment
                w = (i + 1) / (XF + 1)
                f = prev * (1 - w) + f * w
            if i == n - 1:
                prev = f.clone()
            if i % a.every == 0:
                u8 = (f.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
                ff.stdin.write(u8.tobytes())
                total += 1
            if a.stills and i == n // 2:
                cv2.imwrite(os.path.join(a.stills, "%s.jpg" % name), cv2.cvtColor((f.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy(), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("%-10s %4d frames %6.1f s" % (name, n, time.time() - t0), flush=True)
    ff.stdin.close()
    ff.wait()
    print("wrote %s: %d frames, %.1f s of video, %.0f s" % (a.out, total, total * a.every / FPS, time.time() - t_all))


if __name__ == "__main__":
    main()
