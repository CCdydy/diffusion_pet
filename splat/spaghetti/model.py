"""Segment primitives, their optimizer and the MCMC-style relocation with split / clone.

Parameterisation (one row per segment):
    mu (3)        segment midpoint
    quat (4)      kernel frame; its first axis is the segment direction
    half (1)      half length along that axis (0 = a plain Gaussian point primitive)
    log_s (3)     kernel scales, kernel = exp(-x^T (R S^2 R^T)^-1 x)
    opa (1)       peak alpha = 0.99 * sigmoid(opa); density rho = -log(1 - peak alpha)
    sites, colors, log_tau    Spherical Voronoi appearance with 8 sites

The first two activations and the axis alignment are read off the models released with the
official viewer (amplitude == -log(1 - 0.99 * opacity) and kernel axis 0 == segment direction
hold there to float precision). Everything about *how* these are optimised is this
repository's choice where the paper defers to its (unreleased) supplement; see README.
"""
import math

import torch

from .appearance import quat_to_rot, sv_color
from .project import K_ERF, C_ERF, render, screen_records

PEAK_ALPHA = 0.99
FILTER_3D = 0.4          # blur = FILTER_3D * (z / f)^2, measured on the released room model
GROUPS = ("mu", "quat", "half", "log_s", "opa", "sites", "colors", "log_tau")


def erf_approx(x):
    return 2.0 * torch.sigmoid(K_ERF * x * (1.0 + C_ERF * x * x)) - 1.0


class Segments:
    def __init__(self, params, device):
        self.device = device
        self.p = {k: v.to(device).float().requires_grad_(True) for k, v in params.items()}
        self.blur = torch.zeros(len(self.p["mu"]), device=device)
        self.m = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    # ------------------------------------------------------------------ construction
    @staticmethod
    def random_init(points, device, opacity=0.5, scale_mult=0.1, n_sites=8, seed=0):
        """points: (n, 3) initial positions."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        mu = points.cpu().float()
        n = len(mu)
        # kernel std = scale_mult * mean distance to the 3 nearest neighbours (3DGS-MCMC random init)
        md = mu.to(device)
        d = torch.cat([torch.cdist(md[i:i + 4096], md).topk(4, largest=False).values[:, 1:].mean(1)
                       for i in range(0, n, 4096)]).cpu()
        std = (d * scale_mult).clamp_min(1e-5)
        quat = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
        sites = torch.nn.functional.normalize(torch.randn(n, n_sites, 3, generator=g), dim=-1)
        colors = (torch.rand(n, 1, 3, generator=g) - 0.5).repeat(1, n_sites, 1)
        params = dict(mu=mu, quat=quat, half=std.clone(),                      # segment length = 2 std
                      log_s=torch.log(std * math.sqrt(2.0))[:, None].repeat(1, 3),
                      opa=torch.full((n,), math.log(opacity / (1 - opacity))),
                      sites=sites, colors=colors, log_tau=torch.zeros(n, n_sites))
        return Segments(params, device)

    def __len__(self):
        return len(self.p["mu"])

    # ------------------------------------------------------------------ derived quantities
    def opacity(self):
        return torch.sigmoid(self.p["opa"])

    def centers(self):
        return self.p["mu"]

    def geometry(self):
        R = quat_to_rot(self.p["quat"])
        off = self.p["half"][:, None] * R[:, :, 0]
        s = torch.exp(self.p["log_s"])
        rho = -torch.log1p(-PEAK_ALPHA * torch.sigmoid(self.p["opa"]))
        return self.p["mu"] - off, self.p["mu"] + off, R, s, rho

    def render(self, cam, bg=(1.0, 1.0, 1.0)):
        a, b, R, s, rho = self.geometry()
        rec = screen_records(a, b, R, s, self.blur, rho, cam)
        rgb = sv_color(self.p["sites"], self.p["colors"], self.p["log_tau"], rec["view"])
        return render(a, b, R, s, self.blur, rho, rgb, cam, bg=bg, rec=rec)

    @torch.no_grad()
    def update_filter(self, cams):
        """Mip-Splatting 3D filter: band-limit each primitive to the highest sampling rate of the
        training views that see it."""
        mu = self.centers()
        best = torch.full((len(mu),), float("inf"), device=self.device)
        for c in cams:
            pc = mu @ c.R.T + c.t
            z = pc[:, 2]
            u, v = c.fx * pc[:, 0] / z + c.cx, c.fy * pc[:, 1] / z + c.cy
            ok = (z > 0.2) & (u > -0.15 * c.W) & (u < 1.15 * c.W) & (v > -0.15 * c.H) & (v < 1.15 * c.H)
            best = torch.where(ok, torch.minimum(best, z / c.fx), best)
        seen = torch.isfinite(best)
        best[~seen] = best[seen].max() if seen.any() else 0.0
        self.blur = FILTER_3D * best * best

    # ------------------------------------------------------------------ optimizer (Adam)
    def step(self, lrs, b1=0.9, b2=0.999, eps=1e-15):
        self.t += 1
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        with torch.no_grad():
            for k, p in self.p.items():
                g = p.grad
                if g is None:
                    continue
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                self.m[k].mul_(b1).add_(g, alpha=1 - b1)
                self.v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
                p.addcdiv_(self.m[k] / c1, (self.v[k] / c2).sqrt_().add_(eps), value=-lrs[k])
                p.grad = None

    @torch.no_grad()
    def add_noise(self, lr_mu, noise_lr=5e5):
        """SGLD exploration noise of 3DGS-MCMC, shaped by the primitive's own covariance
        (kernel plus the spread of the segment) and switched off for opaque primitives."""
        R = quat_to_rot(self.p["quat"])
        var = 0.5 * torch.exp(2 * self.p["log_s"])
        var[:, 0] += self.p["half"] ** 2 / 3.0
        gate = torch.sigmoid(-100.0 * (self.opacity() - 0.005))
        gen = getattr(self, "noise_gen", None)        # several GPUs: a generator of its own, so every rank draws the same noise
        eps = torch.randn_like(self.p["mu"]) if gen is None else torch.randn(self.p["mu"].shape, device=self.device, generator=gen)
        noise = torch.einsum("nij,nj->ni", R, var * torch.einsum("nji,nj->ni", R, eps))
        self.p["mu"].add_(noise * gate[:, None] * (lr_mu * noise_lr))

    # ------------------------------------------------------------------ MCMC relocation
    @torch.no_grad()
    def _children(self, src, split_len):
        """src: (k,) sampled source indices, with repetition. Every source i drawn c_i times is
        replaced by n = c_i + 1 primitives: a long segment (length / along-axis scale > split_len)
        is cut into n equal pieces laid end to end, a short one is cloned n times in place.
        Densities are set so that the total optical depth is preserved.
        Returns rows for the k new primitives and updates the sources in place."""
        p = self.p
        N = len(self)
        n = (torch.bincount(src, minlength=N) + 1).float()
        src, _ = torch.sort(src)
        first = torch.searchsorted(src, src)
        rank = (torch.arange(len(src), device=src.device) - first + 1).float()     # 1 .. c_i
        Lm = 2 * p["half"].abs() / torch.exp(p["log_s"][:, 0])
        long = Lm > split_len
        rho = -torch.log1p(-PEAK_ALPHA * torch.sigmoid(p["opa"]))
        fac = torch.where(long, erf_approx(0.5 * Lm / n) / erf_approx(0.5 * Lm).clamp_min(1e-12), 1.0 / n)
        o_new = (-torch.expm1(-rho * fac) / PEAK_ALPHA).clamp(1e-6, 1 - 1e-6)
        opa_new = torch.log(o_new) - torch.log1p(-o_new)
        axis = quat_to_rot(p["quat"])[:, :, 0]
        h = p["half"]
        new = {k: v[src].clone() for k, v in p.items()}
        ls, ns = long[src], n[src]
        new["mu"] = p["mu"][src] + torch.where(ls, -h[src] + (2 * rank + 1) * h[src] / ns, torch.zeros_like(rank))[:, None] * axis[src]
        new["half"] = torch.where(ls, h[src] / ns, h[src])
        new["opa"] = opa_new[src]
        touched = torch.unique(src)
        lt = long[touched]
        p["mu"][touched] += torch.where(lt, -h[touched] + h[touched] / n[touched], torch.zeros_like(h[touched]))[:, None] * axis[touched]
        p["half"][touched] = torch.where(lt, h[touched] / n[touched], h[touched])
        p["opa"][touched] = opa_new[touched]
        return new, touched, int(ls.sum())

    def _reset_momentum(self, idx):
        """Relocation changes a primitive discontinuously, so its first moment is cleared.
        The second moment is kept (and inherited by clones): with a zeroed second moment and
        no bias correction this late in training, the tiny regulariser gradient alone is
        normalised to full-size steps until the primitive is next seen, and its opacity
        collapses within a few iterations."""
        for k in self.p:
            self.m[k][idx] = 0

    @torch.no_grad()
    def relocate(self, min_opacity=0.005, split_len=8.0, max_frac=0.05):
        """Move dead primitives onto live ones sampled in proportion to opacity. At most
        max_frac of all primitives move per call: every relocation divides the optical depth
        of its target, and an unbounded wave of dead primitives (common after a random
        initialisation) dilutes the few useful ones until the exploration noise takes over."""
        o = self.opacity()
        dead = (o <= min_opacity) | ~torch.isfinite(self.p["mu"]).all(-1)
        alive = (~dead).nonzero(as_tuple=True)[0]
        di = dead.nonzero(as_tuple=True)[0]
        if len(di) == 0 or len(alive) == 0:
            return 0, 0
        cap = max(1, int(max_frac * len(self)))
        if len(di) > cap:
            di = di[torch.randperm(len(di), device=self.device)[:cap]]
        src = alive[torch.multinomial(o[alive], len(di), replacement=True)]
        new, touched, n_split = self._children(src, split_len)
        src_sorted = torch.sort(src)[0]
        for k in self.p:
            self.p[k][di] = new[k]
            self.v[k][di] = self.v[k][src_sorted]
        self.blur[di] = self.blur[src_sorted]
        self._reset_momentum(di)
        self._reset_momentum(touched)
        return len(di), n_split

    @torch.no_grad()
    def grow(self, cap, rate=0.05, split_len=8.0):
        """Add primitives (5 % per call up to `cap`), sampled in proportion to opacity."""
        N = len(self)
        k = max(0, min(cap, int((1 + rate) * N)) - N)
        if k == 0:
            return 0, 0
        src = torch.multinomial(self.opacity(), k, replacement=True)
        new, touched, n_split = self._children(src, split_len)
        self._reset_momentum(touched)
        src_sorted = torch.sort(src)[0]
        for key in self.p:
            self.p[key] = torch.cat([self.p[key].detach(), new[key]]).requires_grad_(True)
            self.m[key] = torch.cat([self.m[key], torch.zeros_like(new[key])])
            self.v[key] = torch.cat([self.v[key], self.v[key][src_sorted]])
        self.blur = torch.cat([self.blur, self.blur[src_sorted]])
        return k, n_split

    # ------------------------------------------------------------------ io
    def state_dict(self):
        return dict(p={k: v.detach().cpu() for k, v in self.p.items()}, blur=self.blur.cpu(),
                    m={k: v.cpu() for k, v in self.m.items()}, v={k: v.cpu() for k, v in self.v.items()}, t=self.t)

    @staticmethod
    def from_state(sd, device):
        s = Segments(sd["p"], device)
        s.blur = sd["blur"].to(device)
        s.m = {k: v.to(device) for k, v in sd["m"].items()}
        s.v = {k: v.to(device) for k, v in sd["v"].items()}
        s.t = sd["t"]
        return s
