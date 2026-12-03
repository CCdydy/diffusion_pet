"""Rooted strands as splatting primitives.

Geometry comes from a PatchLocks groom and is not optimised: every strand is resampled to a few
straight segments, and the furless mesh is covered with a layer of flat point primitives (skin).
Only appearance is learned. Colour is a field on the body surface plus a per-primitive residual:

    colour(strand, level) = sigmoid( base[root] + delta[root, level] + residual[strand, level] )

base and delta live on the mesh vertices and are interpolated with the root's barycentric
coordinates. A level that no training view sees (the root halves under the tips, the skin)
keeps delta = 0 and so takes the colour of the visible coat above it; a strand nobody sees takes
the colour of its neighbourhood; and the field does not depend on how many strands were grown.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from spaghetti.model import FILTER_3D, PEAK_ALPHA
from spaghetti.project import bounds, render, screen_records
from spaghetti.raster import bin_tiles, rasterize

SQRT2 = math.sqrt(2.0)


def frames(t):
    """Orthonormal frames (N, 3, 3) whose first column is the unit vector t."""
    ref = torch.zeros_like(t)
    ref[:, 0] = 1.0
    alt = torch.zeros_like(t)
    alt[:, 1] = 1.0
    ref = torch.where((t[:, :1].abs() < 0.9), ref, alt)
    n1 = F.normalize(torch.linalg.cross(t, ref), dim=-1)
    return torch.stack([t, n1, torch.linalg.cross(t, n1)], -1)


class StrandSplat:
    def __init__(self, groom, verts, faces, device, levels=2, n_skin=400000, width=1.0, strand_step=1, seed=0,
                 fur_opacity=0.5, skin_opacity=0.9, max_shift=8.0, max_scale=2.5, min_scale=None, keep_height=False,
                 tangent_tips=False, tip_bound=0.5, bare=None, bare_boost=1.0, rim=None, reach=0.8, trim=None, tip_opacity=None, keep_length=False, normal_tips=False):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.device = device
        self.levels = levels
        self.max_shift = max_shift      # normal shift is confined to +- this many mesh edge lengths
        self.max_scale = max_scale      # strand length scale is confined to [1 / max_scale, max_scale]
        self.min_scale = min_scale      # ... or to [min_scale, max_scale]: 1.0 means the coat is never shortened
        self.keep_height = keep_height  # a strand's own tip offset may not push the tip towards the skin
        self.tangent_tips = tangent_tips  # ... or may only move it sideways: the tip's height over the skin is the groom's
        self.tip_bound = tip_bound      # bound of one strand's own offset, in strand lengths (the comb field's is 0.5)
        self.keep_length = keep_length  # tip offsets turn a strand about its root instead of stretching it
        self.normal_tips = normal_tips  # tip offsets only raise the tip along the root normal: the strand's direction on the skin stays the groom's
        st = torch.from_numpy(np.ascontiguousarray(groom["strands"][::strand_step]))
        S, P = st.shape[:2]
        pick = torch.linspace(0, P - 1, levels + 1).round().long()
        pts = st[:, pick].to(device)                                   # (S, levels + 1, 3)
        self.root_face = torch.from_numpy(groom["root_face"][::strand_step].astype(np.int64)).to(device)
        self.root_bary = torch.from_numpy(groom["root_bary"][::strand_step]).to(device).float()
        Fc = torch.from_numpy(faces).to(device)
        # fur shortens towards the bare parts: a per-vertex length factor (parts.bare_vertices), applied about the root
        self.rim = torch.ones(S, device=device) if rim is None else (torch.from_numpy(np.asarray(rim)).to(device).float()[Fc[self.root_face]] * self.root_bary).sum(1)
        if bare is not None and (np.asarray(bare) == 2).any():
            # ... and no strand may be long enough to lie across an eye or the nose: its length is at most
            # `reach` times the distance from its root to the part
            from scipy.spatial import cKDTree
            d = cKDTree(verts[np.asarray(bare) == 2]).query(pts[:, 0].cpu().numpy(), workers=-1)[0]
            ln = (pts[:, -1] - pts[:, 0]).norm(dim=-1).clamp_min(1e-9)
            self.rim = torch.minimum(self.rim, (reach * torch.from_numpy(d).to(device).float() / ln).clamp(0.05, 1.0))
        if trim is not None:                                            # strands that reach outside the photos' outlines (carve.py)
            self.rim = torch.minimum(self.rim, torch.from_numpy(np.asarray(trim)[::strand_step]).to(device).float())
        pts = pts[:, :1] + self.rim[:, None, None] * (pts - pts[:, :1])
        a = pts[:, :-1].reshape(-1, 3)
        b = pts[:, 1:].reshape(-1, 3)
        rad = torch.from_numpy(groom["radius"][::strand_step]).to(device).float()
        sf = (SQRT2 * width * rad).repeat_interleave(levels)[:, None].expand(-1, 3)
        Rf = frames(F.normalize(b - a, dim=-1, eps=1e-12))
        self.n_strands, self.n_fur = S, S * levels

        # skin: points spread over the mesh, flat discs facing along the normal
        V = torch.from_numpy(verts).to(device).float()
        e1, e2 = V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]
        fn = torch.linalg.cross(e1, e2)
        area = 0.5 * fn.norm(dim=-1)
        # bare parts, marked on the vertices (parts.bare_vertices): no strand grows there; the skin of eyes
        # and nose (class 2), which is all one sees of them, is sampled (1 + bare_boost) times as densely.
        # About one point per pixel of the fit views is what they can tell apart: with many more, the points
        # inside one pixel take unrelated colours that only average to the photo's, and show as speckle up close
        bare = np.zeros(len(verts), dtype=np.int8) if bare is None else np.asarray(bare)
        vb = torch.from_numpy(bare > 0).to(device).float()
        dens = 1 + bare_boost * torch.from_numpy(bare == 2).to(device).float()[Fc].mean(1)
        wgt = area * dens
        face = torch.multinomial(wgt.cpu(), n_skin, replacement=True, generator=g).to(device)
        u = torch.rand(n_skin, 2, generator=g).to(device)
        su = torch.sqrt(u[:, 0])
        bary = torch.stack([1 - su, su * (1 - u[:, 1]), su * u[:, 1]], -1)
        sp = (V[Fc[face]] * bary[:, :, None]).sum(1)
        nrm = F.normalize(fn[face], dim=-1, eps=1e-12)
        spacing = (math.sqrt(float(wgt.sum()) / n_skin) / torch.sqrt(dens[face]))[:, None]      # distance to the next skin point, here
        Rs = frames(nrm)[:, :, [1, 2, 0]]                               # columns: tangent, tangent, normal
        ss = spacing * torch.tensor([0.9, 0.9, 0.25], device=device)[None]
        self.n_skin = n_skin
        self.skin_face, self.skin_bary = face, bary
        self.V, self.F = V, Fc
        self.area = float(area.sum())

        # what the surface geometry fields act on
        vn = torch.zeros_like(V)
        vn.index_add_(0, Fc.reshape(-1), fn.repeat_interleave(3, 0))        # area-weighted vertex normals
        self.vn = F.normalize(vn, dim=-1, eps=1e-12)
        self.root = pts[:, 0].clone()
        self.off = pts - pts[:, :1]                                         # (S, levels + 1, 3)
        self.root_n = F.normalize((self.vn[Fc[self.root_face]] * self.root_bary[:, :, None]).sum(1), dim=-1, eps=1e-12)
        self.bare = vb
        # skin points on a bare part stay on the surface: their own shift along the normal would scatter
        # them in depth, and what is in front would then change with the view
        self.skin_free = (vb[Fc[face]].sum(1) == 0).float()
        self.keep = ((vb[Fc[self.root_face]] * self.root_bary).sum(1) < 0.5).float()      # 0: the strand is rooted on a bare part
        self.skin0 = sp - 0.3 * spacing * nrm                               # skin sits just under the roots
        self.skin_n = F.normalize((self.vn[Fc[face]] * bary[:, :, None]).sum(1), dim=-1, eps=1e-12)
        e = torch.cat([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]).sort(dim=-1).values
        self.edges = torch.unique(e, dim=0)
        self.h = float((V[self.edges[:, 0]] - V[self.edges[:, 1]]).norm(dim=-1).median())     # unit of the normal displacement

        self.a = torch.cat([a, self.skin0])
        self.b = torch.cat([b, self.skin0])
        self.R = torch.cat([Rf, Rs])
        self.s = torch.cat([sf, ss]).contiguous()
        self.N = len(self.a)
        self.blur = torch.zeros(self.N, device=device)

        nv = len(V)
        z = lambda *shape: torch.zeros(*shape, device=device, requires_grad=True)
        logit = lambda p: math.log(p / (1 - p))
        self.p = dict(
            vbase=z(nv, 3),                                             # colour of the coat at this place on the body
            vdelta=z(nv, levels + 1, 3),                                # how each level differs from it; last level is the skin
            res=z(self.N, 3),                                           # what one primitive adds
            # fur opacity may fall from the root level to the tip level (a hair tapers; for strands thinner than a pixel
            # a fainter segment and a thinner one draw the same)
            opa=torch.cat([torch.logit(torch.linspace(fur_opacity, fur_opacity if tip_opacity is None else tip_opacity, levels)).repeat(S),
                           torch.full((n_skin,), logit(skin_opacity))]).to(device).requires_grad_(True),
            dn=z(nv),                                                   # coat moved along the surface normal, in units of self.h
            ll=z(nv),                                                   # log of the strand length scale
            tip=z(S, 3),                                                # one strand's own tip offset, in half strand lengths (bounded)
            comb=z(nv, 3),                                              # the same as a smooth field on the body: neighbours are combed together
            rs=z(S),                                                    # one strand's own shift along the normal, in units of self.h (bounded)
            ss=z(n_skin),                                               # the same for a skin point
        )
        self.gate = torch.ones(self.N, device=device)                   # how much of its own colour residual a primitive may use
        self.slen = self.off[:, -1].norm(dim=-1)                        # root-to-tip distance of every strand
        self.frac = torch.linspace(0, 1, levels + 1, device=device)[None, :, None]
        self.cache = {}

    # ------------------------------------------------------------------ geometry side
    @torch.no_grad()
    def update_filter(self, cams):
        mid = 0.5 * (self.a + self.b)
        best = torch.full((self.N,), float("inf"), device=self.device)
        for c in cams:
            pc = mid @ c.R.T + c.t
            z = pc[:, 2]
            u, v = c.fx * pc[:, 0] / z + c.cx, c.fy * pc[:, 1] / z + c.cy
            ok = (z > 0.2) & (u > -0.15 * c.W) & (u < 1.15 * c.W) & (v > -0.15 * c.H) & (v < 1.15 * c.H)
            best = torch.where(ok, torch.minimum(best, z / c.fx), best)
        seen = torch.isfinite(best)
        best[~seen] = best[seen].max()
        self.blur = FILTER_3D * best * best
        self.cache = {}

    def fields(self):
        """The two geometry fields on the vertices: normal shift (scene units) and strand length scale.
        Both saturate smoothly: a body that is posed differently from the photos is not something a
        coat correction should try to explain by pushing fur far out or stretching it."""
        dn = self.max_shift * self.h * torch.tanh(self.p["dn"] / self.max_shift)
        lm = math.log(self.max_scale)
        sc = torch.exp(lm * torch.tanh(self.p["ll"] / lm))
        return dn, sc if self.min_scale is None else sc.clamp_min(self.min_scale)

    def tip_offset(self):
        """Every strand's own tip offset, bounded by half its length. With keep_height the part of it that
        points into the skin (along the negative root normal) is dropped: the fit may comb a strand
        sideways or lift it, but not flatten the coat."""
        comb = (self.p["comb"][self.F[self.root_face]] * self.root_bary[:, :, None]).sum(1)
        tip = self.slen[:, None] * (0.5 * torch.tanh(comb) + self.tip_bound * torch.tanh(self.p["tip"]))
        if self.normal_tips:
            tip = (tip * self.root_n).sum(-1, keepdim=True).clamp_min(0) * self.root_n
        elif self.tangent_tips:
            tip = tip - (tip * self.root_n).sum(-1, keepdim=True) * self.root_n
        elif self.keep_height:
            tip = tip - (tip * self.root_n).sum(-1, keepdim=True).clamp_max(0) * self.root_n
        return tip

    def geometry(self):
        """Endpoints after applying the two surface fields (every strand shifted along the normal at its
        root and scaled about its root; the skin follows the shift) and the per-strand residuals."""
        dn, sc = self.fields()
        tri = self.F[self.root_face]
        dn_r = (dn[tri] * self.root_bary).sum(1) + self.h * torch.tanh(self.p["rs"])
        sc_r = (sc[tri] * self.root_bary).sum(1)
        tip = self.tip_offset()                                                 # stays rooted: the tip moves, the root does not
        body = sc_r[:, None, None] * self.off + self.frac * tip[:, None]
        if self.keep_length:                                                    # root-to-tip distance stays what the length field says
            body = body * (sc_r * self.slen / body[:, -1].norm(dim=-1).clamp_min(1e-9))[:, None, None]
        pts = self.root[:, None] + dn_r[:, None, None] * self.root_n[:, None] + body
        dn_s = (dn[self.F[self.skin_face]] * self.skin_bary).sum(1) + self.h * torch.tanh(self.p["ss"]) * self.skin_free
        sk = self.skin0 + dn_s[:, None] * self.skin_n
        return torch.cat([pts[:, :-1].reshape(-1, 3), sk]), torch.cat([pts[:, 1:].reshape(-1, 3), sk])

    def render_all(self, cam, bg=(1.0, 1.0, 1.0), detach_color=False):
        """Everything with gradients, including each strand's own geometry residual (no caching).
        Fur kernels are isotropic, so the stored frames stay valid when a segment turns.
        Also returns the screen records, whose 2D segment vectors feed the direction loss."""
        a, b = self.geometry()
        rec = screen_records(a, b, self.R, self.s, self.blur, self.density(), cam)
        rgb = self.colors(True)
        img, T, info = render(a, b, self.R, self.s, self.blur, None, rgb.detach() if detach_color else rgb, cam, bg=bg, rec=rec)
        return img, T, info, rec

    def direction_loss(self, rec, c2, s2, conf, min_px=0.5):
        """Axial disagreement between the drawn fur segments and a photo's direction map:
        mean of conf * (1 - cos 2(angle difference)) over segments that face the camera.
        c2, s2: cos / sin of twice the photo's fur angle (image coordinates, y down), conf its confidence."""
        n = self.n_fur
        d = rec["d"][:n]
        mid = rec["a2"][:n] + 0.5 * d
        H, W = conf.shape
        u, v = mid[:, 0].detach().round().long(), mid[:, 1].detach().round().long()
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & rec["ok"][:n]
        u, v = u.clamp(0, W - 1), v.clamp(0, H - 1)
        facing = (self.root_n.repeat_interleave(self.levels, 0) * rec["view"][:n]).sum(-1) < -0.2
        len2 = (d * d).sum(-1)
        w = conf[v, u] * (inside & facing & (len2 > min_px * min_px)).float()
        cos2 = (d[:, 0] ** 2 - d[:, 1] ** 2) / len2.clamp_min(1e-8)
        sin2 = 2 * d[:, 0] * d[:, 1] / len2.clamp_min(1e-8)
        return (w * (1 - (cos2 * c2[v, u] + sin2 * s2[v, u]))).sum() / w.sum().clamp_min(1.0)

    def smoothness(self):
        """Mean squared difference of the two geometry fields across mesh edges, and their mean squares."""
        i, j = self.edges[:, 0], self.edges[:, 1]
        dn, ll = self.p["dn"], self.p["ll"]
        return ((dn[i] - dn[j]) ** 2).mean(), ((ll[i] - ll[j]) ** 2).mean(), (dn ** 2).mean(), (ll ** 2).mean()

    def comb_smoothness(self):
        """Mean squared difference of the comb field across mesh edges."""
        c = self.p["comb"]
        return ((c[self.edges[:, 0]] - c[self.edges[:, 1]]) ** 2).sum(-1).mean()

    @torch.no_grad()
    def bake_geometry(self):
        """Freeze the current fields into the endpoints used by the cached (appearance-only) path."""
        self.a, self.b = [t.detach().clone() for t in self.geometry()]
        self.cache = {}

    def render_geo(self, cam, bg=(1.0, 1.0, 1.0), every=1, detach_color=False, both=False):
        """Render with gradients flowing to the surface fields (colour base / delta, normal shift, length
        scale); nothing is cached. `every` > 1 draws only every n-th strand with its density multiplied
        by n, which keeps the mean optical depth: the fields live on the mesh, so a thinned coat is
        enough to fit them and costs a fraction of the time. Residual colours are not used here."""
        L = self.levels
        sel = torch.arange(0, self.n_strands, every, device=self.device)
        seg = (sel[:, None] * L + torch.arange(L, device=self.device)[None]).reshape(-1)
        dn, sc = self.fields()
        tri, bary = self.F[self.root_face[sel]], self.root_bary[sel]
        dn_r, sc_r = (dn[tri] * bary).sum(1), (sc[tri] * bary).sum(1)
        pts = self.root[sel][:, None] + dn_r[:, None, None] * self.root_n[sel][:, None] + sc_r[:, None, None] * self.off[sel]
        tri_s = self.F[self.skin_face]
        sk = self.skin0 + (dn[tri_s] * self.skin_bary).sum(1)[:, None] * self.skin_n
        a, b = torch.cat([pts[:, :-1].reshape(-1, 3), sk]), torch.cat([pts[:, 1:].reshape(-1, 3), sk])
        vf = self.p["vbase"][:, None] + self.p["vdelta"]
        fur = (vf[tri][:, :, :L] * bary[:, :, None, None]).sum(1).reshape(-1, 3)
        skin = (vf[tri_s][:, :, L] * self.skin_bary[:, :, None]).sum(1)
        rgb = torch.sigmoid(torch.cat([fur, skin]))
        idx = torch.cat([seg, torch.arange(self.n_fur, self.N, device=self.device)])
        rho = self.density().detach()[idx]
        rho = torch.cat([rho[:len(seg)] * every, rho[len(seg):]])
        if not both:
            return render(a, b, self.R[idx], self.s[idx], self.blur[idx], rho, rgb.detach() if detach_color else rgb, cam, bg=bg)
        # one projection, two pictures: gradients to colours and geometry, and to geometry only
        rec = screen_records(a, b, self.R[idx], self.s[idx], self.blur[idx], rho, cam)
        img = render(a, b, None, None, None, None, rgb, cam, bg=bg, rec=rec)[0]
        img_d = render(a, b, None, None, None, None, rgb.detach(), cam, bg=bg, rec=rec)[0]
        return img, img_d

    @torch.no_grad()
    def records(self, cam, key=None):
        """Screen-space records for unit density. Geometry is frozen, so they can be kept per view."""
        if key is not None and key in self.cache:
            return self.cache[key]
        rec = screen_records(self.a, self.b, self.R, self.s, self.blur, torch.ones(self.N, device=self.device), cam)
        if key is not None and len(self.cache) < getattr(self, "cache_limit", 1 << 30):   # many views: keep the first ones, project the rest each time
            self.cache[key] = rec
        return rec

    # ------------------------------------------------------------------ appearance side
    def colors(self, residual=True):
        vf = self.p["vbase"][:, None] + self.p["vdelta"]
        fur = (vf[self.F[self.root_face]][:, :, :self.levels] * self.root_bary[:, :, None, None]).sum(1)      # (S, levels, 3)
        skin = (vf[self.F[self.skin_face]][:, :, self.levels] * self.skin_bary[:, :, None]).sum(1)            # (n_skin, 3)
        logit = torch.cat([fur.reshape(-1, 3), skin])
        return torch.sigmoid(logit + self.gate[:, None] * self.p["res"] if residual else logit)

    def density(self):
        rho = -torch.log1p(-PEAK_ALPHA * torch.sigmoid(self.p["opa"]))
        return torch.cat([rho[:self.n_fur] * self.keep.repeat_interleave(self.levels), rho[self.n_fur:]])

    def visibility(self, cams, masks=None):
        """How much every primitive shows in the given views: its blending weight summed over the pixels
        (of masks[i], if given: the pixels a colour is learned from) of all views. Uses the baked geometry."""
        vis = torch.zeros(self.N, device=self.device)
        for i, cam in enumerate(cams):
            rgb = torch.zeros(self.N, 3, device=self.device, requires_grad=True)
            img = self.render(cam, key=i, rgb=rgb)[0][..., 0]
            (img if masks is None else img * masks[i].float()).sum().backward()
            vis += rgb.grad[:, 0]
        return vis

    @torch.no_grad()
    def gate_unseen(self, vis, px=1.0, vertex_px=30.0, iters=300):
        """Primitives and places on the body that the fit views hardly show have nothing to learn a colour
        from (and Adam turns their tiny gradients into random colours). A primitive that shows in fewer than
        `px` pixels over all views loses its own residual in proportion; a vertex whose primitives show in
        fewer than `vertex_px` pixels takes the field colour of the seen vertices around it (the field is
        relaxed over the mesh edges with the seen vertices held)."""
        self.gate = (vis / px).clamp(0, 1)
        vv = torch.zeros(len(self.V), device=self.device)
        fur = vis[:self.n_fur].view(self.n_strands, self.levels).sum(1)
        vv.index_add_(0, self.F[self.root_face].reshape(-1), (fur[:, None] * self.root_bary).reshape(-1))
        vv.index_add_(0, self.F[self.skin_face].reshape(-1), (vis[self.n_fur:, None] * self.skin_bary).reshape(-1))
        g = (vv / vertex_px).clamp(0, 1)
        i, j = self.edges[:, 0], self.edges[:, 1]
        deg = torch.zeros(len(self.V), device=self.device).index_add_(0, i, torch.ones(len(i), device=self.device)).index_add_(0, j, torch.ones(len(i), device=self.device))
        for name in ("vbase", "vdelta"):
            x0 = self.p[name].detach().reshape(len(self.V), -1)
            x = x0.clone()
            for _ in range(iters):
                m = torch.zeros_like(x).index_add_(0, i, x[j]).index_add_(0, j, x[i]) / deg.clamp_min(1)[:, None]
                x = g[:, None] * x0 + (1 - g[:, None]) * m
            self.p[name].copy_(x.view_as(self.p[name]))
        self.cache = {}
        return g

    def render(self, cam, key=None, bg=(1.0, 1.0, 1.0), rgb=None, residual=True):
        rec1 = self.records(cam, key)
        rec = dict(rec1, K=self.density() * rec1["K"])
        rgb = self.colors(residual) if rgb is None else rgb
        return render(self.a, self.b, self.R, self.s, self.blur, None, rgb, cam, bg=bg, rec=rec)

    def state_dict(self):
        return dict({k: v.detach().cpu() for k, v in self.p.items()}, gate=self.gate.cpu())

    def load_state(self, sd):
        with torch.no_grad():
            for k, v in sd.items():
                if k == "gate":
                    self.gate = v.to(self.device).clone()
                else:
                    self.p[k].copy_(v.to(self.device))
