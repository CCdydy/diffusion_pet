"""Showcase page for the grooms we output: one large view of the body mesh with its fitted fur, which can be
turned, zoomed into and stroked with the mouse (on our own result).

    python splat/fusion/showcase.py --show "cat:Cat:r1t:R1 + 3DGS:runs/cat/fit" [--show ...] [--port 8769] [--site <page dir>]
    (--show ANIMAL_ID:ANIMAL_LABEL:FIT_ID:FIT_LABEL:FIT_DIR, repeatable; several fits of one animal share its ID)

What is drawn is the fit itself (the folder fit.py wrote: the PatchLocks strands with the colours and the
fine-tuned geometry, plus the skin layer on the furless mesh), by the renderer the numbers were measured with.
At rest the geometry is the fit's; the colours are the fit's except where the photos never showed them (skin and
root halves under the coat, which are noise in the fit and would show as specks when the fur parts: see
settled_colours). The strands have roots, so the coat can move: every strand keeps its root and its length and
leans about the root. The lean follows a damped spring; a hand in contact
drags the tips along, presses the coat down and leaves a set that fades (a damped-spring model, on real
strands instead of virtual ones).

The page is a thin client: every animation frame it sends the camera, the pointer samples since the last frame
and the sliders; this process advances the coat, draws and returns a JPEG. Nothing is drawn while the coat is at
rest and the view does not change. Reads the fit folders given with --show and, through them, their groom and
case (read-only); writes nothing.
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import WSMsgType, web

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.data import case_info, load_case  # noqa: E402
from fusion.load import load_fit  # noqa: E402
from spaghetti.project import Camera, render, screen_records  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ANIMALS = []             # (id, label), filled from --show in main()
FITS = {}                # animal id -> [(fit id, fit label, fit folder)]
HERO = {}                # animal id -> name of the fit view whose direction the page opens on (--hero; default: the first view of the orbit)
LOOKS = ("color", "grey", "body")
BG = {"white": (1.0, 1.0, 1.0), "grey": (0.5, 0.5, 0.5), "black": (0.0, 0.0, 0.0),
      "night": (11 / 255, 13 / 255, 16 / 255)}                       # the page colour of showcase/site
DEFAULTS = dict(radius=0.06, freq=2.0, memory=0.35, sheen=0.35, wind=0.0)
LIMITS = dict(radius=(0.015, 0.2), freq=(0.3, 8.0), memory=(0.0, 0.9), sheen=(0.0, 1.0), wind=(0.0, 1.0))
HOME_DIST = 1.15         # the page opens a little further away than the photos were taken, so the whole animal clears the panels
CLAY = (0.80, 0.78, 0.75)
MAX_W, MAX_H = 2560, 1600  # largest picture drawn; the page asks for its window's own pixels (drawing time hardly depends on the size)
QUALITY_MOVING, QUALITY_STILL = 90, 97
MAX_BRUSH = 0.14         # the hand is never drawn larger than this share of the picture's smaller side (it shrinks as you zoom in)
MAX_VIEWS = 64           # fit views used to place the page's orbit and settle hidden colours (an even sample when a case has more)
MAX_COATS = 6            # fits kept on the GPU (about 0.8 GB each); the one used longest ago goes first
FAIL_WAIT = 10.0         # seconds a fit that failed to load is answered with its error instead of being loaded again


def settled_colours(m, cams, level_px=5.0, own_px=1.0, skin_px=16.0):
    """(N, 3) the fit's colours, made safe for a coat that moves.

    What the fit views hardly show has nothing to learn a colour from, and Adam turns the tiny gradients it does
    get into noise: under the coat the skin layer is random dark and bright blotches. At rest the coat covers
    them; as soon as the fur parts they show as specks. So, with `shown` = a primitive's blending weight summed
    over the pixels of all fit views (model.visibility):
      - around a vertex, a level of the coat's colour field shown in fewer than level_px pixels takes, in
        proportion, the field of the levels that are shown (weighted by how much each shows);
      - a primitive shown in fewer than own_px pixels loses its own colour residual in proportion;
      - skin shown in fewer than skin_px pixels takes, in proportion, the colour of the coat above it; the bare
        parts (eyes, nose, soles) keep theirs.
    Measured on the fox (out/fusion/fox_strands_v3r): the picture at rest differs from the fit's own by 51 dB PSNR,
    the held-out PSNR goes from 26.09 to 26.08 dB."""
    L, nf, S = m.levels, m.n_fur, m.n_strands
    with torch.enable_grad():
        vis = m.visibility(cams).detach()
    m.cache = {}                                                            # visibility() keeps every view's records
    with torch.no_grad():
        vv = torch.zeros(len(m.V), L, device=m.device)                      # pixels shown, per vertex and coat level
        tri, fur = m.F[m.root_face].reshape(-1), vis[:nf].view(S, L)
        for lv in range(L):
            vv[:, lv].index_add_(0, tri, (fur[:, lv, None] * m.root_bary).reshape(-1))
        d = m.p["vdelta"].detach()
        coat = (vv[..., None] * d[:, :L]).sum(1) / vv.sum(1).clamp_min(1e-6)[..., None]      # the coat as the views show it
        g = (vv / level_px).clamp(0, 1)[..., None]
        vf = m.p["vbase"].detach()[:, None] + torch.cat([g * d[:, :L] + (1 - g) * coat[:, None], d[:, L:]], 1)
        gate = torch.minimum(m.gate, (vis / own_px).clamp(0, 1))[:, None] * m.p["res"].detach()
        fur_l = (vf[m.F[m.root_face]][:, :, :L] * m.root_bary[:, :, None, None]).sum(1).reshape(-1, 3) + gate[:nf]
        tri_s = m.F[m.skin_face]
        skin_l = (vf[tri_s][:, :, L] * m.skin_bary[:, :, None]).sum(1) + gate[nf:]
        under = ((m.p["vbase"].detach() + coat)[tri_s] * m.skin_bary[:, :, None]).sum(1)
        w = torch.maximum((vis[nf:] / skin_px).clamp(0, 1), 1 - m.skin_free)[:, None]
        return torch.sigmoid(torch.cat([fur_l, w * skin_l + (1 - w) * under]))


class Coat:
    """One fitted groom that can be turned and stroked. Its state is shared by every page that shows it."""
    MAX_LEAN = 0.9       # a strand's tip is pushed sideways by at most this many strand lengths
    PRESS = 0.5          # share of its height over the skin a strand loses under full contact

    @torch.no_grad()
    def __init__(self, animal, fit_dir, device, hero=None, seed=0, settle=True):
        case_root = torch.load(os.path.join(fit_dir, "appearance.pt"), map_location="cpu")["args"]["case"]
        names = json.load(open(os.path.join(case_root, "splits.json")))["fit"]
        if len(names) > MAX_VIEWS:                                          # many fit views: an even sample, with the hero view
            keep = sorted(set(np.linspace(0, len(names) - 1, MAX_VIEWS).round().astype(int).tolist()))
            names = [names[i] for i in keep] + ([hero] if hero in names and hero not in [names[i] for i in keep] else [])
        case = load_case(case_root, device, views=names)
        cams, names = case["cams"], case["names"]
        del case                                                            # only the cameras are needed
        m, self.args = load_fit(fit_dir, device, cams)
        m.cache_limit = 0                                                   # the colour settling below projects view by view, nothing kept
        self.m, self.device, self.animal, self.fit_dir = m, device, animal, fit_dir
        S, L, nf = m.n_strands, m.levels, m.n_fur

        # the ring the cameras sit on: its axis is "up", the point they look at is the centre (as viewer.py).
        # Cases with close-ups: only the farthest cameras (the orbit) make the ring; their own "up" is in case.json.
        C = torch.stack([c.campos for c in cams])
        fwd = torch.stack([c.R[2] for c in cams])
        A = torch.eye(3, device=device)[None] - fwd[:, :, None] * fwd[:, None, :]
        self.target = torch.linalg.solve(A.sum(0), (A @ C[:, :, None]).sum(0))[:, 0]
        dist = (C - self.target).norm(dim=-1)
        ring = (dist >= 0.7 * dist.max()).nonzero()[:, 0].tolist()
        info_up = case_info(case_root).get("up")
        up = torch.tensor(info_up, dtype=torch.float32, device=device) if info_up else torch.linalg.svd(C[ring] - C[ring].mean(0))[2][2]
        self.up = -up if torch.dot(up, torch.stack([-cams[i].R[1] for i in ring]).mean(0)) < 0 else up
        hi = names.index(hero) if hero in names else ring[0]
        out = cams[hi].campos - self.target
        self.pitch0 = float(torch.asin(torch.dot(F.normalize(out, dim=0), self.up)))
        self.e1 = F.normalize(out - torch.dot(out, self.up) * self.up, dim=0)
        self.e2 = torch.linalg.cross(self.up, self.e1)
        self.ref_dist = float(dist[ring].mean())                           # distance 1 on the page
        self.centre = self.target.tolist()
        self.ref_fx, self.ref_W, self.ref_H = cams[0].fx, cams[0].W, cams[0].H   # the photos' focal length and size
        self.size = float((m.V.max(0).values - m.V.min(0).values).norm())

        # rest shape: every strand as offsets of its points from its root
        pts = torch.cat([m.a[:nf].view(S, L, 3), m.b[:nf].view(S, L, 3)[:, -1:]], 1)      # (S, L + 1, 3)
        self.root = pts[:, :1].contiguous()
        self.off = (pts[:, 1:] - pts[:, :1]).contiguous()                                 # (S, L, 3)
        self.dist = self.off.norm(dim=-1, keepdim=True)                                   # every point's distance from the root
        self.reach = self.dist[:, -1:]                                                    # (S, 1, 1) root to tip
        self.tip = pts[:, -1].contiguous()
        self.n = m.root_n
        self.bend = ((torch.arange(1, L + 1, device=device) / L) ** 1.5)[None, :, None]   # the tip leans most
        self.dir0 = F.normalize(m.b[:nf] - m.a[:nf], dim=-1, eps=1e-12)                   # rest direction of every fur segment
        self.reach90 = float(torch.quantile(self.reach.flatten()[::7], 0.9))                # a long strand, for 'how far does a lean move on screen'
        # the hand moves the tips: lean per distance moved. Very short strands (around eyes, on the feet) follow less.
        self.per_move = 1.0 / self.reach[:, 0, 0].clamp_min(0.5 * float(self.reach.median()))
        self.pick_pts = torch.cat([self.tip, m.a[nf:]])                                   # what a pointer ray can meet: fur tips and skin

        # strands recover at their own pace, in clumps: a smooth random field over the body plus a little scatter of their own
        g = torch.Generator(device="cpu").manual_seed(seed)
        lo = m.V.min(0).values
        ext = (m.V.max(0).values - lo).clamp_min(1e-6)
        noise = torch.rand(1, 2, *[max(2, int(e / (0.04 * self.size))) for e in ext.tolist()], generator=g).to(device)
        u = (self.root[:, 0] - lo) / ext * 2 - 1
        smp = F.grid_sample(noise, u.flip(-1)[None, None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, 0]
        own = torch.rand(2, S, generator=g).to(device) - 0.5
        self.kmul = (0.55 + 0.9 * ((smp[0] - 0.5) * 2.2 + 0.5).clamp(0, 1) + 0.25 * own[0]).clamp_min(0.3)
        self.zmul = (0.7 + 0.6 * ((smp[1] - 0.5) * 2.2 + 0.5).clamp(0, 1) + 0.2 * own[1]).clamp_min(0.3)
        self.phase = smp[0] * 40.0
        # wind blows level, across the first view; gusts are about a third of the animal long
        self.wind_dir = self.e2
        self.wind_side = self.e1
        self.gust_k = 6.283 / (0.3 * self.size)

        # appearance: the fit's colours (hidden parts settled, see settled_colours); or uncoloured, shaded as hair (hair_rgb)
        grey = 0.42 + 0.36 * torch.rand(S, generator=torch.Generator().manual_seed(0))
        self.rgb = dict(color=settled_colours(m, cams) if settle else m.colors().detach(),
                        grey=torch.cat([grey.repeat_interleave(L), torch.full((m.n_skin,), 0.6)])[:, None].expand(-1, 3).contiguous().to(device))
        tone = 1.0 + 0.12 * (2 * torch.rand(S, generator=torch.Generator().manual_seed(1)) - 1)
        lv = torch.arange(L, dtype=torch.float32).repeat(S)
        self.hair_k = (tone.repeat_interleave(L) * (0.42 + 0.58 * ((lv + 0.5) / L) ** 0.8)).to(device)   # strand tone x roots darker than tips
        self.hair_ao = (0.42 + 0.58 * ((lv + 0.5) / L) ** 0.8).to(device)
        self.rho = m.density().detach()

        z3 = lambda: torch.zeros(S, 3, device=device)                       # noqa: E731
        self.phi, self.omega, self.set = z3(), z3(), z3()                   # lean (tangent to the skin, in strand lengths), its rate, the groomed set
        self.press, self.contact = torch.zeros(S, device=device), torch.zeros(S, device=device)
        self.time, self.last_time, self.used = 0.0, None, time.time()     # the hand's last contact is kept per page (socket), see frame()

    def info(self):
        m, ps = self.m, self.poses()
        return dict(animal=self.animal, strands=m.n_strands, levels=m.levels, skin=m.n_skin, verts=len(m.V), faces=len(m.F),
                    pitch0=self.pitch0, dist0=HOME_DIST, folder=os.path.basename(self.fit_dir),
                    body=ps["centre"], yaw0=ps["side"] + 0.5 * ps["turn"], pitch1=ps["pitch"])

    @torch.no_grad()
    def face_point(self):
        """Centre of the mesh faces labelled 'face' (labels.npz of the fit), or None."""
        lab = self.args.get("labels")
        m = self.m
        if lab and os.path.exists(lab):
            names = np.load(lab, allow_pickle=True)["face_label"]
            if len(names) == len(m.F):
                sel = torch.from_numpy(np.array([str(x) == "face" for x in names])).to(self.device)
                if bool(sel.any()):
                    return m.V[m.F[sel].reshape(-1)].mean(0)
        return None

    @torch.no_grad()
    def poses(self):
        """Orbit yaws of good views: 'side' shows the animal broadside with its head on the left of the picture; 'turn'
        (signed, radians) turns from there towards the face (a three-quarter view). Also the centre of the body's box
        and a pitch a little above the photos'. Computed once."""
        if getattr(self, "_poses", None):
            return self._poses
        V = self.m.V
        centre = 0.5 * (V.max(0).values + V.min(0).values)
        Vs, head, pitch = V[::5], self.face_point(), self.pitch0 + 0.08

        def cam_at(yaw):
            return self.camera((float(yaw), pitch, 1.0), centre.tolist(), 640, 360)[0]

        def px(cam, p):
            q = cam.R @ p + cam.t
            return float(cam.fx * q[0] / q[2] + cam.cx)

        spread = []
        for yaw in np.linspace(-math.pi, math.pi, 96, endpoint=False):
            pc = Vs @ cam_at(yaw).R.T + cam_at(yaw).t
            x = pc[:, 0] / pc[:, 2]
            spread.append((float(x.max() - x.min()), float(yaw)))
        side = max(spread)[1]
        turn = 0.6
        if head is not None:
            if px(cam_at(side), head) > px(cam_at(side), centre):
                side += math.pi                                             # the other side: head on the left
            near = [float((c.R @ head + c.t)[2]) for c in (cam_at(side + 0.6), cam_at(side - 0.6))]
            turn = 0.6 if near[0] < near[1] else -0.6
        side = (side + math.pi) % (2 * math.pi) - math.pi
        self._poses = dict(side=side, turn=turn, centre=centre.tolist(), pitch=pitch)
        return self._poses

    def reset(self):
        for t in (self.phi, self.omega, self.set, self.press, self.contact):
            t.zero_()

    # ------------------------------------------------------------------ camera and pointer
    def camera(self, cam, target, W, H, offset=None):
        """Camera on a sphere about the target (default: where the photos look); distance 1 is the photos' distance.
        Returns the camera, the scale of this view against the fit views (for the antialiasing filter) and the depth of
        the orbit centre (what the view is about: sizes on screen are judged there)."""
        yaw, pitch, dist = (float(v) for v in cam)
        if not all(math.isfinite(v) for v in (yaw, pitch, dist)):
            raise ValueError("bad camera")
        pitch, dist = max(-1.45, min(1.45, pitch)), max(0.03, min(4.0, dist))
        c = self.target
        if target is not None:
            c = torch.tensor([float(v) for v in target], device=self.device, dtype=c.dtype)
            if c.shape != (3,) or not bool(torch.isfinite(c).all()) or float((c - self.target).norm()) > 3 * self.size:
                c = self.target
        cp, sp = math.cos(pitch), math.sin(pitch)
        pos = c + dist * self.ref_dist * (cp * (math.cos(yaw) * self.e1 + math.sin(yaw) * self.e2) + sp * self.up)
        fwd = F.normalize(c - pos, dim=0)
        right = F.normalize(torch.linalg.cross(fwd, self.up), dim=0)
        R = torch.stack([right, torch.linalg.cross(fwd, right), fwd])
        fit = min(W / self.ref_W, H / self.ref_H)                           # the photos' frame fits into the picture
        f = self.ref_fx * fit
        ox, oy = (0.0, 0.0) if offset is None else offset                   # the page may put the orbit centre off the picture's centre
        return Camera(R=R, t=-R @ pos, fx=f, fy=f, cx=W * (0.5 + ox), cy=H * (0.5 + oy), W=W, H=H), fit / dist, dist * self.ref_dist

    @torch.no_grad()
    def pick(self, cam, xy, depth):
        """For every pixel (x, y) (continuous pixel coordinates): the point of the coat under it, or None. The point
        is on the pixel's ray, at the depth of the front-most fur tips (or bare skin) that project next to it; "next to"
        is a small share of the animal at `depth`, the depth of the orbit centre.
        Returns [(point as three floats, its depth along the view axis) or None, ...]. All pixels share two round trips to the GPU."""
        if not xy:
            return []
        pc = self.pick_pts @ cam.R.T + cam.t
        z = pc[:, 2]
        zc = z.clamp_min(1e-6)
        X, Y = cam.fx * pc[:, 0] / zc + cam.cx, cam.fy * pc[:, 1] / zc + cam.cy
        r = min(max(0.012 * min(cam.W, cam.H), 0.004 * self.size * cam.fx / max(depth, 1e-3)), 0.05 * min(cam.W, cam.H))
        q = torch.tensor(xy, device=self.device, dtype=X.dtype)                                  # (K, 2)
        near = (z[None] > 1e-3) & ((X[None] - q[:, :1]) ** 2 + (Y[None] - q[:, 1:]) ** 2 < r * r)
        k, i = near.nonzero(as_tuple=True)
        k, zz = k.cpu().numpy(), z[i].cpu().numpy()
        Rm, t = cam.R.cpu().numpy().astype(np.float64), cam.t.cpu().numpy().astype(np.float64)
        out = []
        for j, (x, y) in enumerate(xy):
            zj = zz[k == j]
            if len(zj) < 8:
                out.append(None)
                continue
            d = float(np.partition(zj, int(0.15 * len(zj)))[int(0.15 * len(zj))])
            ray = np.array([(x - cam.cx) / cam.fx, (y - cam.cy) / cam.fy, 1.0])
            out.append((((d * ray - t) @ Rm).tolist(), d))
        return out

    # ------------------------------------------------------------------ the hand
    @torch.no_grad()
    def touch(self, p, radius, eye):
        """Hand resting at p: presses the coat and holds it. The hand is on the viewer's side of the body."""
        p = torch.as_tensor(p, device=self.device, dtype=self.tip.dtype)
        w = torch.exp(-((self.tip - p) ** 2).sum(-1) / (radius * radius))
        w = w * (0.5 + self.n @ F.normalize(eye - p, dim=0)).clamp(0, 1)
        self.contact = torch.maximum(self.contact, w)
        return w

    @torch.no_grad()
    def stroke(self, p0, p1, radius, eye, gain=1.0):
        """Hand moving from p0 to p1 in contact: the strand tips follow it until the lean saturates, then the hand slips."""
        p0, p1 = (torch.as_tensor(p, device=self.device, dtype=self.tip.dtype) for p in (p0, p1))
        w = self.touch(0.5 * (p0 + p1), radius, eye)
        dp = p1 - p0
        tang = dp[None] - (self.n @ dp)[:, None] * self.n
        self.phi += (gain * w * self.per_move)[:, None] * tang
        self.omega *= (1.0 - w)[:, None]

    @torch.no_grad()
    def step(self, dt, freq=2.0, zeta=0.5, memory=0.35, memory_time=4.0, wind=0.0):
        self.time += dt
        k = (2 * math.pi * freq * self.kmul) ** 2
        c = 2 * zeta * self.zmul * torch.sqrt(k)
        acc = -k[:, None] * (self.phi - self.set)
        if wind > 0:
            t, x = self.time, self.root[:, 0]
            gust = 0.55 + 0.45 * torch.sin(self.gust_k * (x @ self.wind_dir) - 2.6 * t + 1.7 * torch.sin(0.6 * self.gust_k * (x @ self.wind_side) + 0.9 * t))
            gust = gust * (0.7 + 0.3 * math.sin(0.7 * t)) + 0.12 * torch.sin(9.0 * t + self.phase)
            wt = self.wind_dir[None] - (self.n @ self.wind_dir)[:, None] * self.n
            acc = acc + (wind * 60.0) * (gust * self.kmul)[:, None] * wt
        self.omega = (self.omega + acc * dt) / (1.0 + c * dt)[:, None]
        self.phi += self.omega * dt
        self.phi -= (self.phi * self.n).sum(-1, keepdim=True) * self.n      # stay tangent to the skin, respect the lean limit
        ang = self.phi.norm(dim=-1)
        over = ang > self.MAX_LEAN
        if bool(over.any()):
            self.phi[over] *= (self.MAX_LEAN / ang[over])[:, None]
            self.omega[over] = 0
        tau = torch.where(self.contact > self.press, 0.04, 0.22)             # press follows contact quickly and lets go slowly
        self.press += (self.contact - self.press) * (1 - torch.exp(-dt / tau))
        if memory > 0:                                                       # the hand grooms a set into the coat, which then fades
            self.set += (self.contact * (1 - math.exp(-dt / 0.12)))[:, None] * (memory * self.phi - self.set)
        self.set *= math.exp(-dt / memory_time)

    @torch.no_grad()
    def energy(self):
        """Largest lean, lean rate and press: decide whether a new picture is needed."""
        return tuple(torch.stack([self.phi.abs().max(), self.omega.abs().max(), self.press.max()]).tolist())

    # ------------------------------------------------------------------ drawing
    @torch.no_grad()
    def endpoints(self):
        """Segment end points now: every point of a strand keeps its distance from the root; the tip is pushed
        sideways by the lean, and a pressed strand loses height over the skin."""
        m = self.m
        new = self.off + self.bend * (self.reach * self.phi[:, None])
        new = new * (self.dist / new.norm(dim=-1, keepdim=True).clamp_min(1e-9))
        h = (new * self.n[:, None]).sum(-1, keepdim=True).clamp_min(0)
        new = new - (self.PRESS * self.press)[:, None, None] * h * self.n[:, None]
        pts = torch.cat([self.root, self.root + new], 1)
        return torch.cat([pts[:, :-1].reshape(-1, 3), m.a[m.n_fur:]]), torch.cat([pts[:, 1:].reshape(-1, 3), m.b[m.n_fur:]])

    @torch.no_grad()
    def render(self, cam, scale, look="color", sheen=0.0, bg=(1.0, 1.0, 1.0), moved=True):
        """(H, W, 3) picture. The antialiasing filter is the fit views' filter brought to this view's pixel size, so
        zooming in shows strands, not enlarged pixels. look: the fit's colours | uncoloured, shaded as hair | the body without its fur."""
        m, nf = self.m, self.m.n_fur
        a, b = self.endpoints() if moved else (m.a, m.b)
        blur = m.blur / (scale * scale)
        if look == "body":
            # the skin layer alone, as clay lit from the viewer: the shape of the body mesh under the coat. (Its fitted
            # colours are not shown: under the coat no photo constrains them.)
            rec = screen_records(a[nf:], b[nf:], m.R[nf:], m.s[nf:], blur[nf:], self.rho[nf:], cam)
            lit = 0.25 + 0.75 * (-(m.skin_n * rec["view"]).sum(-1)).clamp(0, 1)
            return render(None, None, None, None, None, None, lit[:, None] * torch.tensor(CLAY, device=self.device), cam, bg=bg, rec=rec)[0]
        rec = screen_records(a, b, m.R, m.s, blur, self.rho, cam)
        if look == "grey":
            return render(None, None, None, None, None, None, self.hair_rgb(a, b, cam, rec), cam, bg=bg, rec=rec)[0]
        rgb = self.rgb[look]
        if sheen > 0 and moved:
            # fibres seen end-on look darker than fibres seen from the side (the nap of velvet); only the change
            # against the rest pose is applied, so the picture at rest does not change
            v = rec["view"][:nf]
            side = torch.linalg.cross(F.normalize(b[:nf] - a[:nf], dim=-1, eps=1e-12), v).norm(dim=-1) - torch.linalg.cross(self.dir0, v).norm(dim=-1)
            rgb = torch.cat([rgb[:nf] * (1.0 + sheen * side)[:, None].clamp_min(0), rgb[nf:]])
        return render(None, None, None, None, None, None, rgb, cam, bg=bg, rec=rec)[0]

    @torch.no_grad()
    def hair_rgb(self, a, b, cam, rec, base=(0.80, 0.77, 0.72), skin=(0.42, 0.40, 0.37), light=(-0.55, -0.75, -0.35), shine=0.35, power=60.0):
        """Uncoloured fur shaded as hair (Kajiya-Kay: diffuse and highlight from the fibre direction), roots darker than
        tips, a little tone per strand; the light sits over the viewer's left shoulder and turns with the view."""
        nf = self.m.n_fur
        t = F.normalize(b[:nf] - a[:nf], dim=-1, eps=1e-12)
        lw = F.normalize(torch.tensor(light, device=a.device) @ cam.R, dim=0)
        h = F.normalize(lw[None] - rec["view"][:nf], dim=-1)
        tl, th = t @ lw, (t * h).sum(-1)
        diff = torch.sqrt((1 - tl * tl).clamp_min(0))
        spec = (1 - th * th).clamp_min(0) ** (0.5 * power)
        col = torch.tensor(base, device=a.device)[None] * (self.hair_k * (0.30 + 0.70 * diff))[:, None] + (shine * spec * self.hair_ao)[:, None]
        return torch.cat([col.clamp(0, 1), torch.tensor(skin, device=a.device).expand(self.m.n_skin, 3)])

    # ------------------------------------------------------------------ one request of the page
    def frame(self, msg, hand):
        """Apply the pointer samples, advance the coat. `hand` is the page's own dict(contact, radius): its last contact
        point, so that pages showing the same coat do not break each other's strokes.
        Returns (camera, scale, parameters, whether to redraw, reply)."""
        self.used = time.time()
        W = int(max(320, min(MAX_W, msg.get("w") or 1280))) // 2 * 2        # the page sends null while its canvas has no size
        H = int(max(180, min(MAX_H, msg.get("h") or 720))) // 2 * 2
        p, sent = dict(DEFAULTS), msg.get("p") if isinstance(msg.get("p"), dict) else {}
        for k, (lo, hi) in LIMITS.items():
            v = sent.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                p[k] = max(lo, min(hi, float(v)))
        p["hover"] = bool(sent.get("hover", False))
        if msg.get("reset"):
            self.reset()
            hand["contact"] = None
        off = msg.get("offset")
        off = [max(-0.3, min(0.3, float(v))) for v in off] if isinstance(off, list) and len(off) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in off) else None
        cam, scale, depth = self.camera(msg.get("cam") or (0.0, self.pitch0, HOME_DIST), msg.get("target"), W, H, off)
        samples = [s for s in (msg.get("ptr") or [])[-64:] if isinstance(s, list) and len(s) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in s)]
        if len(samples) > 6:
            step = len(samples) / 6.0
            samples = [samples[min(len(samples) - 1, int(math.ceil((i + 1) * step)) - 1)] for i in range(6)]
        f = msg.get("focus")
        f = [float(f[0]), float(f[1])] if isinstance(f, list) and len(f) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in f) else None
        picked = self.pick(cam, [[float(x), float(y)] for x, y, _ in samples] + ([f] if f else []), depth)
        focus = None
        if f:                                                               # double click: orbit about that spot
            pt = picked.pop()
            focus = self.centre if pt is None else pt[0]

        eye = cam.campos
        hit, brush_px, radius, touched = False, 0.0, p["radius"] * self.size, False
        for (x, y, down), pt in zip(samples, picked):
            hit = pt is not None
            if hit:
                # the hand has its size on the body, but never covers more than a share of the picture
                brush_px = min(p["radius"] * self.size * cam.fx / max(pt[1], 1e-3), MAX_BRUSH * min(W, H))
                radius = brush_px * pt[1] / cam.fx
            if not hit or not (down or p["hover"]):
                hand["contact"] = None
                continue
            if hand["contact"] is not None and math.dist(pt[0], hand["contact"]) < 2.5 * radius:
                self.stroke(hand["contact"], pt[0], radius, eye, 1.0 if down else 0.6)
            else:                                                           # a contact that jumps starts a new stroke
                self.touch(pt[0], radius, eye)
            hand.update(contact=pt[0], radius=radius)
            touched = True
        if not samples and msg.get("held") and hand["contact"] is not None:
            self.touch(hand["contact"], hand["radius"], eye)                # hand resting without moving
            touched = True
        if not msg.get("held") and not p["hover"]:
            hand["contact"] = None

        now = time.perf_counter()
        dt = 0.0 if self.last_time is None else min(now - self.last_time, 0.05)
        self.last_time = now
        n = max(1, int(math.ceil(dt * max(60.0, 12.0 * p["freq"]))))        # sub-steps short against the fastest strands' period
        for _ in range(n if dt > 0 else 0):
            self.step(dt / n, freq=p["freq"], memory=p["memory"], wind=p["wind"])
        self.contact.zero_()                                                # the hand held the coat for the whole frame
        lean, rate, press = self.energy()
        # Redraw while something visibly changes: a long strand's tip still moves by half a pixel, or still sits half
        # a pixel away from where it rests, at the current magnification (a groomed set fades over seconds).
        px = self.reach90 * cam.fx / max(depth, 1e-3)                       # a long strand's length on screen
        moving = touched or p["wind"] > 0 or press > 2e-3 or rate * px > 1.0 or lean * px > 0.5
        reply = dict(hit=hit, brush=brush_px, lean=lean, w=W, h=H, centre=self.centre)
        if focus is not None:
            reply["focus"] = focus
        return cam, scale, p, moving, reply

    def jpeg(self, cam, scale, p, look, bg, quality=90):
        """One picture as JPEG with full-resolution colour (4:4:4): thin coloured strands lose their colour under the usual 4:2:0."""
        t = time.perf_counter()
        img = self.render(cam, scale, look, p["sheen"], BG[bg])
        u8 = (img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        buf = cv2.imencode(".jpg", u8[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1]
        return buf.tobytes(), (time.perf_counter() - t) * 1000


class Coats:
    """The fits the page can show. Building one runs in a worker thread; the dict of loaded fits is only touched on the
    event loop, and only one fit is built at a time (bounds the GPU memory a load needs on top of the loaded ones)."""

    def __init__(self, device):
        self.device, self.loaded, self.failed = device, {}, {}
        self.lock = None                                                    # made on the event loop (get)

    def folder(self, animal, fit):
        for fid, _, d in FITS.get(animal, ()):
            if fid == fit and os.path.exists(os.path.join(d, "appearance.pt")):
                return d
        return None

    def listing(self):
        out = []
        for a, zh in ANIMALS:
            fits = [dict(id=fid, name=label) for fid, label, _ in FITS.get(a, ()) if self.folder(a, fid)]
            if fits:
                out.append(dict(id=a, name=zh, fits=fits))
        return out

    def build(self, animal, fit):
        """Read one fit and make it drawable. Touches nothing shared."""
        d = self.folder(animal, fit)
        if animal not in dict(ANIMALS) or d is None:
            raise ValueError("no fit %r of %r" % (fit, animal))
        t = time.time()
        coat = Coat(animal, d, self.device, HERO.get(animal))
        torch.cuda.empty_cache()
        print("loaded %s in %.1fs: %d strands x %d + %d skin (GPU %.1f GB)" % (
            d, time.time() - t, coat.m.n_strands, coat.m.levels, coat.m.n_skin, torch.cuda.memory_allocated() / 1e9), flush=True)
        return coat

    def make_room(self):
        """Drop the fits used longest ago until one more fits under MAX_COATS (before building, not after)."""
        while len(self.loaded) >= MAX_COATS:
            old = min(self.loaded, key=lambda k: self.loaded[k].used)
            del self.loaded[old]
        torch.cuda.empty_cache()

    def load(self, animal, fit):
        """Synchronous load, before the server runs."""
        self.make_room()
        coat = self.loaded[(animal, fit)] = self.build(animal, fit)
        return coat

    async def get(self, animal, fit, announce=None):
        key = (animal, fit)
        if key in self.loaded:
            return self.loaded[key]
        bad = self.failed.get(key)
        if bad is not None and time.time() - bad[0] < FAIL_WAIT:            # do not rebuild a failing fit on every frame
            raise RuntimeError(bad[1])
        if announce is not None:
            await announce()
        if self.lock is None:
            self.lock = asyncio.Lock()
        async with self.lock:                                               # one build at a time; two pages asking for one fit build it once
            if key not in self.loaded:
                self.make_room()
                try:
                    coat = await asyncio.get_running_loop().run_in_executor(None, self.build, animal, fit)
                except Exception as e:
                    self.failed[key] = (time.time(), "%s 载入失败:%s" % (dict(ANIMALS).get(animal, animal), e))
                    raise RuntimeError(self.failed[key][1]) from e
                self.failed.pop(key, None)
                self.loaded[key] = coat
        return self.loaded[key]


async def index(request):
    site = request.app.get("site")
    page = os.path.join(site, "index.html") if site else os.path.join(HERE, "showcase.html")
    return web.FileResponse(page, headers={"Cache-Control": "no-store"})


async def classic(request):
    return web.FileResponse(os.path.join(HERE, "showcase.html"), headers={"Cache-Control": "no-store"})


async def api_list(request):
    return web.json_response(dict(animals=request.app["coats"].listing(), defaults=DEFAULTS), headers={"Cache-Control": "no-store"})


async def fallback(request):
    """Any other path goes to the page (a link pasted next to full-width punctuation picks the punctuation up as its path)."""
    raise web.HTTPFound("/")


async def socket(request):
    coats = request.app["coats"]
    print("client connected: %s" % request.headers.get("User-Agent", "?")[:80], flush=True)
    ws = web.WebSocketResponse(max_msg_size=1 << 20, compress=False)    # JPEG does not shrink; deflating every frame only costs time
    await ws.prepare(request)
    last_key, shown, still = None, None, True                       # still: the picture on the page is the high-quality one
    hand = dict(contact=None, radius=0.0, key=None)                 # this page's hand on the coat it shows
    async for m in ws:
        if m.type != WSMsgType.TEXT:
            continue
        try:
            msg = json.loads(m.data)
            animal, fit = str(msg.get("animal")), str(msg.get("fit"))
            look = msg.get("look") if msg.get("look") in LOOKS else "color"
            bg = msg.get("bg") if msg.get("bg") in BG else "white"

            async def announce():
                await ws.send_str(json.dumps(dict(loading=dict(ANIMALS).get(animal, animal))))

            coat = await coats.get(animal, fit, announce)
            if hand["key"] != (animal, fit):
                hand.update(contact=None, key=(animal, fit))
            cam, scale, p, moving, reply = coat.frame(msg, hand)
            if shown != (animal, fit) or msg.get("cam") is None:           # until the page has it: what it needs to know about this fit
                reply["info"], last_key = coat.info(), None
            reply.update(animal=animal, fit=fit)
            key = (reply["w"], reply["h"], tuple(round(float(v), 5) for v in list(msg.get("cam") or ()) + list(msg.get("target") or ())),
                   look, bg, p["sheen"])
            changing = moving or key != last_key or bool(msg.get("reset"))
            if changing or not still:                                       # once nothing changes any more, one picture at high quality
                jpg, ms = coat.jpeg(cam, scale, p, look, bg, QUALITY_MOVING if changing else QUALITY_STILL)
                last_key, still = key, not changing
                reply.update(frame=True, ms=ms)
                await ws.send_str(json.dumps(reply))
                await ws.send_bytes(jpg)
            else:
                reply.update(frame=False)
                await ws.send_str(json.dumps(reply))
            shown = (animal, fit)
        except (ConnectionResetError, asyncio.CancelledError):
            break
        except Exception as e:                                              # keep the socket alive on a bad message
            traceback.print_exc()
            try:
                await ws.send_str(json.dumps(dict(frame=False, error=str(e))))
            except ConnectionResetError:
                break
    return ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="append", required=True, metavar="ANIMAL:LABEL:FIT:FIT_LABEL:DIR",
                    help="one fit the page can show; fits of the same animal id are offered side by side")
    ap.add_argument("--hero", action="append", default=[], metavar="ANIMAL=VIEW", help="fit view whose direction the page opens on")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--warm", default=None, help="animal loaded before the first page connects (default: the first --show)")
    ap.add_argument("--site", default=None, help="folder of the showcase page (showcase/site_assets.py output): served at /, "
                    "its assets/ at /assets/; the plain viewer stays at /classic")
    args = ap.parse_args()
    for spec in args.show:
        aid, alabel, fid, flabel, d = spec.split(":", 4)
        if aid not in dict(ANIMALS):
            ANIMALS.append((aid, alabel))
        FITS.setdefault(aid, []).append((fid, flabel, os.path.abspath(d)))
    for spec in args.hero:
        aid, view = spec.split("=", 1)
        HERO[aid] = view
    coats = Coats("cuda")
    ready = coats.listing()
    assert ready, "none of the --show folders has an appearance.pt"
    first = args.warm if args.warm in [a["id"] for a in ready] else ready[0]["id"]
    coat = coats.load(first, [a for a in ready if a["id"] == first][0]["fits"][0]["id"])
    cam, scale, _ = coat.camera((0.0, coat.pitch0, HOME_DIST), None, 1280, 720)
    for _ in range(2):
        coat.jpeg(cam, scale, DEFAULTS, "color", "white")                   # compile the CUDA kernels before the first page
    del coat, cam                                                           # only coats.loaded keeps it (it may be dropped later)
    app = web.Application()
    app["coats"] = coats
    routes = [web.get("/", index), web.get("/classic", classic), web.get("/api/list", api_list), web.get("/ws", socket)]
    if args.site:
        app["site"] = os.path.abspath(args.site)
        routes.append(web.static("/assets/", os.path.join(app["site"], "assets")))
    app.add_routes(routes + [web.get("/{tail:.+}", fallback)])
    print("open http://%s:%d/" % (args.host, args.port), flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
