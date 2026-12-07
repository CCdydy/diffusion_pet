"""Strand pictures for the showcase, drawn by the splatting renderer from a case's own cameras (splatting
environment).

    python showcase/strand_views.py --fit <run>/fit --views 0006,0007 --out <dir> [--scale 0.5]

For every view, writes into --out (RGBA PNG, transparent page; size = photo size x --scale):
  <view>_groom.png   the PatchLocks groom as the fit starts from it (geometry as grown, one grey per strand)
  <view>_fit.png     the fitted model: colours and fine-tuned geometry, the picture the scores are measured on
  <view>_fitgrey.png the fitted geometry with the same greys as _groom (what the fine-tuning moved)
  <view>_body.png    the skin layer alone (the registered body under the coat), clay
  <view>_photo.png   the photo
Reads only.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splat"))
from fusion.data import load_case, load_groom, load_obj  # noqa: E402
from fusion.load import load_fit  # noqa: E402
from fusion.model import StrandSplat  # noqa: E402
from fusion.parts import bare_vertices  # noqa: E402
from spaghetti.project import Camera, render  # noqa: E402

CLAY = (0.80, 0.78, 0.75)


def start_model(fit_dir, device, cams):
    """The model the fit started from: the PatchLocks groom on the registered mesh, nothing learned yet."""
    a = torch.load(os.path.join(fit_dir, "appearance.pt"), map_location="cpu")["args"]
    groom = load_groom(a["groom"])
    verts, faces = load_obj(a.get("mesh") or os.path.join(a["case"], "furless.obj"))
    bare = (bare_vertices(verts, faces, a.get("bare"), a.get("bare_grow", 2), a.get("bare_soles", False), a.get("rim", 5), labels=a.get("labels"))
            if a.get("bare") or a.get("bare_soles") else (None, None))
    m = StrandSplat(groom, verts, faces, device, levels=a["levels"], n_skin=a["skin"], width=a["width"], strand_step=a["strand_step"],
                    seed=a["seed"], max_shift=a.get("max_shift", 8.0), max_scale=a.get("max_scale", 2.5), fur_opacity=a.get("fur_opacity", 0.5),
                    min_scale=a.get("min_scale"), keep_height=a.get("keep_height", False), tangent_tips=a.get("tangent_tips", False),
                    tip_bound=a.get("tip_bound", 0.5), bare=bare[0], rim=bare[1], bare_boost=a.get("bare_boost", 1.0),
                    trim=np.load(a["trim"])["scale"] if a.get("trim") else None, tip_opacity=a.get("tip_opacity"), keep_length=a.get("keep_length", False), normal_tips=a.get("normal_tips", False))
    m.bake_geometry()
    m.update_filter(cams)
    return m, a


def scaled(c, s):
    return Camera(R=c.R, t=c.t, fx=c.fx * s, fy=c.fy * s, cx=c.cx * s, cy=c.cy * s, W=int(round(c.W * s)), H=int(round(c.H * s)))


def rgba(img, T):
    """Premultiplied picture on black + transmittance -> straight-alpha RGBA uint8 (BGRA for cv2)."""
    al = (1 - T).clamp(0, 1)
    rgb = (img / al.clamp_min(1e-4)[..., None]).clamp(0, 1)
    out = torch.cat([rgb, al[..., None]], -1)
    out = (out * 255 + 0.5).byte().cpu().numpy()
    return cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)


@torch.no_grad()
def draw(m, cam, rgb, only=None):
    """The model's own cached-geometry render on black; only: 'fur' or 'skin' draws that layer alone."""
    rec1 = m.records(cam)
    K = m.density() * rec1["K"]
    if only is not None:
        keep = torch.zeros_like(K)
        keep[:m.n_fur] = float(only == "fur")
        keep[m.n_fur:] = float(only == "skin")
        K = K * keep
    img, T, _ = render(m.a, m.b, m.R, m.s, m.blur, None, rgb, cam, bg=(0.0, 0.0, 0.0), rec=dict(rec1, K=K))
    return img, T


def clay(m, cam):
    """Skin points shaded by their normal against the view direction."""
    view = torch.nn.functional.normalize(m.a[m.n_fur:] - cam.campos[None], dim=-1)
    lit = 0.30 + 0.70 * (-(m.skin_n * view).sum(-1)).clamp(0, 1)
    rgb = torch.zeros(m.N, 3, device=m.a.device)
    rgb[m.n_fur:] = lit[:, None] * torch.tensor(CLAY, device=m.a.device)
    return rgb


def grey_colours(m, seed=0):
    S, L = m.n_strands, m.levels
    g = 0.45 + 0.4 * torch.rand(S, generator=torch.Generator().manual_seed(seed))
    return torch.cat([g.repeat_interleave(L), torch.full((m.n_skin,), 0.55)])[:, None].expand(-1, 3).contiguous().to(m.a.device)


def strand_tone(m, seed=0, base=(0.80, 0.77, 0.72), spread=0.12):
    """(S,) brightness of every strand: a little scatter, so neighbouring strands can be told apart."""
    g = 1.0 + spread * (2 * torch.rand(m.n_strands, generator=torch.Generator().manual_seed(seed)) - 1)
    return g.to(m.a.device), torch.tensor(base, device=m.a.device)


@torch.no_grad()
def hair_colours(m, a, b, cam, tone, base, skin=(0.42, 0.40, 0.37), light=(-0.55, -0.75, -0.35), shine=0.35, power=60.0):
    """Uncoloured fur, shaded as hair (Kajiya-Kay: diffuse and specular from the fibre direction, not a normal), with
    the root end darker than the tip (the coat shadows itself). light: direction to the light in camera coordinates
    (x right, y down, z forward); it moves with the camera."""
    nf, L = m.n_fur, m.levels
    t = F.normalize(b[:nf] - a[:nf], dim=-1, eps=1e-12)
    lw = F.normalize(torch.tensor(light, device=a.device) @ cam.R, dim=0)
    v = F.normalize(cam.campos[None] - 0.5 * (a[:nf] + b[:nf]), dim=-1)
    h = F.normalize(lw[None] + v, dim=-1)
    tl = t @ lw
    th = (t * h).sum(-1)
    diff = torch.sqrt((1 - tl * tl).clamp_min(0))
    spec = (1 - th * th).clamp_min(0) ** (0.5 * power)
    lv = torch.arange(L, device=a.device).repeat(m.n_strands).float()
    ao = 0.42 + 0.58 * ((lv + 0.5) / L) ** 0.8
    col = base[None] * (tone.repeat_interleave(L) * ao * (0.30 + 0.70 * diff))[:, None] + (shine * spec * ao)[:, None]
    return torch.cat([col.clamp(0, 1), torch.tensor(skin, device=a.device).expand(m.n_skin, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--views", required=True, help="comma-separated view names of the case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    case_root = torch.load(os.path.join(a.fit, "appearance.pt"), map_location="cpu")["args"]["case"]
    views = a.views.split(",")
    case = load_case(case_root, dev, views=views)
    fit_case = load_case(case_root, dev, views="fit")
    fm, _ = load_fit(a.fit, dev, fit_case["cams"])
    sm, _ = start_model(a.fit, dev, fit_case["cams"])
    grey = grey_colours(sm)
    tone, base = strand_tone(sm)
    for i, v in enumerate(views):
        cam = scaled(case["cams"][i], a.scale)
        # the antialiasing filter belongs to the fit views' pixel size; at another scale it is brought along
        for m in (fm, sm):
            m.blur_backup = m.blur
            m.blur = m.blur / (a.scale * a.scale)
        cv2.imwrite(os.path.join(a.out, "%s_groom.png" % v), rgba(*draw(sm, cam, hair_colours(sm, sm.a, sm.b, cam, tone, base))))
        cv2.imwrite(os.path.join(a.out, "%s_fit.png" % v), rgba(*draw(fm, cam, fm.colors().detach())))
        cv2.imwrite(os.path.join(a.out, "%s_fitgrey.png" % v), rgba(*draw(fm, cam, hair_colours(fm, fm.a, fm.b, cam, tone, base))))
        cv2.imwrite(os.path.join(a.out, "%s_body.png" % v), rgba(*draw(fm, cam, clay(fm, cam), only="skin")))
        for m in (fm, sm):
            m.blur = m.blur_backup
        ph = case["images"][i].cpu().numpy()
        ph = cv2.resize(ph, (cam.W, cam.H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.out, "%s_photo.png" % v), cv2.cvtColor(np.concatenate([ph, np.full((*ph.shape[:2], 1), 255, np.uint8)], -1), cv2.COLOR_RGBA2BGRA))
        print(v, "done", flush=True)


if __name__ == "__main__":
    main()
