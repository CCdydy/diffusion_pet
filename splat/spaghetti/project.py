"""Per-segment projection (the 'preprocess' stage), written in PyTorch so autograd handles it.

Port of site/scenes/gpu2/shaders/preprocess.wgsl of the official viewer. Conventions:
  * pixel centres are at integer coordinates;
  * kernels are exp(-x^T M^-1 x): scales `s` are sqrt(2) times a standard deviation;
  * the EWA Jacobian is evaluated once at the segment midpoint, and the kernel is rescaled
    along the segment by the inverse-depth ratios ga, gb.
"""
import math
from dataclasses import dataclass

import torch

from .raster import bin_tiles, rasterize

SQRT_PI = math.sqrt(math.pi)
K_ERF, C_ERF = 2.2567583, 0.08945
TAU_CULL = 0.0009770396478266127   # peak optical depth below which a primitive is skipped
TAU_MIN = 3.929278140e-03          # optical depth at the truncation boundary (alpha = 1/255)
F2D = 0.2                          # 2D anti-aliasing filter (AA_2D_PX ** 2 in the viewer header)


@dataclass
class Camera:
    R: torch.Tensor       # (3, 3) world -> camera rotation (OpenCV: x right, y down, z forward)
    t: torch.Tensor       # (3,)
    fx: float
    fy: float
    cx: float
    cy: float
    W: int
    H: int

    @property
    def campos(self):
        return -self.R.T @ self.t


def erf_approx(x):
    return 2.0 * torch.sigmoid(K_ERF * x * (1.0 + C_ERF * x * x)) - 1.0


def amp_n(L, g):
    """N(L, g) = L g / (sqrt(pi) erf(L / 2g)), with the series / asymptote used by the viewer."""
    x = 0.5 * L / g
    gv = g * g
    n_small = gv * gv / (gv - L * L / 12.0)
    t = torch.exp(-K_ERF * x * (1.0 + C_ERF * x * x))
    n_mid = L * g * (1.0 + t) / (SQRT_PI * (1.0 - t).clamp_min(1e-12))
    return torch.where(L < 0.1 * g, n_small, torch.where(L / g < 12.0, n_mid, L * g / SQRT_PI))


def _peak(K, L, g, A, B, C, s11, s12, s22, dx, dy):
    """Optical depth on the axis at the segment midpoint, for kernel scale g."""
    e = g * g - 1.0
    M11, M12, M22 = A + e * s11, B + e * s12, C + e * s22
    det = M11 * M22 - M12 * M12
    cn = (dx * (M22 * dx - M12 * dy) + dy * (M11 * dy - M12 * dx)).clamp_min(0)
    kap = torch.sqrt(cn / det)
    ob5 = torch.where(kap < 0.1, (1.0 - cn / (12.0 * det)) * torch.rsqrt(det),
                      SQRT_PI * erf_approx(0.5 * kap) * torch.rsqrt(cn.clamp_min(1e-30)))
    return K * amp_n(L, g) * ob5


def screen_records(a, b, R, s, blur, rho, cam, f2d=F2D, near=1e-3):
    """Differentiable part: 3D segment parameters -> screen-space quantities (for all N)."""
    Rw, tw = cam.R, cam.t
    mid = 0.5 * (a + b)
    pa, pb, pm = a @ Rw.T + tw, b @ Rw.T + tw, mid @ Rw.T + tw
    with torch.no_grad():
        # Liang-Barsky against the view frustum: a primitive is drawn only if its segment (not
        # its kernel) intersects the frustum; the segment is then clipped at the near plane only.
        def planes(p):
            x, y, z = p.unbind(-1)
            return torch.stack([z - near, cam.fx * x + cam.cx * z, (cam.W - cam.cx) * z - cam.fx * x,
                                cam.fy * y + cam.cy * z, (cam.H - cam.cy) * z - cam.fy * y], -1)
        fa = planes(pa)
        df = planes(pb) - fa
        tt = -fa / torch.where(df == 0, torch.ones_like(df), df)
        t_in = torch.where(df > 0, tt, torch.zeros_like(tt))
        t_out = torch.where(df < 0, tt, torch.ones_like(tt))
        outside = ((df == 0) & (fa < 0)).any(-1)
        ok = ~outside & (t_in.amax(-1).clamp_min(0) <= t_out.amin(-1).clamp_max(1)) & (pm[:, 2] > near)
        t0, t1 = t_in[:, 0].clamp(0, 1), t_out[:, 0].clamp(0, 1)
        ok = ok & (t0 <= t1)
        t0, t1 = torch.where(ok, t0, torch.zeros_like(t0)), torch.where(ok, t1, torch.ones_like(t1))
    pa, pb = pa + t0[:, None] * (pb - pa), pa + t1[:, None] * (pb - pa)
    one = torch.ones_like(pm[:, 2])
    za, zb, zm = torch.where(ok, pa[:, 2], one), torch.where(ok, pb[:, 2], one), torch.where(ok, pm[:, 2], one)
    a2 = torch.stack([cam.fx * pa[:, 0] / za + cam.cx - 0.5, cam.fy * pa[:, 1] / za + cam.cy - 0.5], -1)
    b2 = torch.stack([cam.fx * pb[:, 0] / zb + cam.cx - 0.5, cam.fy * pb[:, 1] / zb + cam.cy - 0.5], -1)
    iz = 1.0 / zm
    Jx = cam.fx * (Rw[0][None] * iz[:, None] - (pm[:, 0] * iz * iz)[:, None] * Rw[2][None])
    Jy = cam.fy * (Rw[1][None] * iz[:, None] - (pm[:, 1] * iz * iz)[:, None] * Rw[2][None])
    G3 = torch.einsum("ni,nik->nk", Jx, R) * s
    G4 = torch.einsum("ni,nik->nk", Jy, R) * s
    s11 = (G3 * G3).sum(-1) + blur * (Jx * Jx).sum(-1)
    s12 = (G3 * G4).sum(-1) + blur * (Jx * Jy).sum(-1)
    s22 = (G4 * G4).sum(-1) + blur * (Jy * Jy).sum(-1)
    d = b2 - a2
    view = torch.nn.functional.normalize(mid - cam.campos[None], dim=-1)
    qc = 0.5 * s[:, 0] * (s[:, 1] + s[:, 2])
    hv = torch.stack([s[:, 1] * s[:, 2], s[:, 0] * s[:, 2], s[:, 0] * s[:, 1]], -1)
    l4 = (torch.einsum("ni,nik->nk", view, R) * hv).norm(dim=-1)
    h7 = torch.linalg.cross(Jx, Jy).norm(dim=-1)
    gh = ((-d[:, 1:2] * G3 + d[:, 0:1] * G4) ** 2).sum(-1)
    K = rho * qc * h7
    L = torch.sqrt(gh + 1e-20) / (h7 * l4)
    return dict(a2=a2, d=d, s11=s11, s12=s12, s22=s22, ga=zm / za, gb=zm / zb, K=K, L=L,
                depth=zm, ok=ok, view=view)


@torch.no_grad()
def bounds(rec, W, H, f2d=F2D):
    """Truncation radius, point-like flag, visibility and pixel AABB of every primitive."""
    a2, d, s11, s12, s22 = rec["a2"], rec["d"], rec["s11"], rec["s12"], rec["s22"]
    ga, gb, K, L = rec["ga"], rec["gb"], rec["K"], rec["L"]
    dx, dy = d[:, 0], d[:, 1]
    A, B, C = s11 + f2d, s12, s22 + f2d
    args = (A, B, C, s11, s12, s22, dx, dy)
    peak = torch.maximum(_peak(K, L, ga, *args), torch.maximum(_peak(K, L, torch.ones_like(ga), *args),
                                                                _peak(K, L, gb, *args)))
    det = A * C - B * B
    cl = dx * (C * dx - B * dy) + dy * (A * dy - B * dx)
    point = ~(torch.sqrt((cl / det).clamp_min(0)) > 0.1) | ~(cl > 0)
    cut = torch.log(peak.clamp_min(TAU_MIN) / TAU_MIN).clamp_min(1e-6)
    ln = torch.hypot(dx, dy)
    tiny = ln < 1e-4
    tx = torch.where(tiny, torch.ones_like(dx), dx / ln.clamp_min(1e-12))
    ty = torch.where(tiny, torch.zeros_like(dy), dy / ln.clamp_min(1e-12))
    nx, ny = -ty, tx
    e = (torch.maximum(ga, gb) ** 2 - 1.0).clamp_min(0)
    M11, M12, M22 = A + e * s11, B + e * s12, C + e * s22
    Mnn = (nx * (M11 * nx + M12 * ny) + ny * (M12 * nx + M22 * ny)).clamp_min(1e-8)
    Mtt = (tx * (M11 * tx + M12 * ty) + ty * (M12 * tx + M22 * ty)).clamp_min(1e-8)
    Mnt = nx * (M11 * tx + M12 * ty) + ny * (M12 * tx + M22 * ty)
    detM = (M11 * M22 - M12 * M12).clamp_min(0)
    sc = torch.sqrt(cut)
    diag = math.hypot(W, H)         # same clamp as the viewer
    hp = (sc * torch.sqrt(Mnn)).clamp_max(diag)
    ha = torch.where(point, sc * torch.sqrt(Mtt), sc * torch.sqrt(Mtt + 2.0 * Mnt.abs() * torch.sqrt(detM) / Mnn)).clamp_max(diag)
    b2 = a2 + d
    ex = (nx * hp).abs() + (tx * ha).abs()
    ey = (ny * hp).abs() + (ty * ha).abs()
    lo = torch.stack([torch.minimum(a2[:, 0], b2[:, 0]) - ex, torch.minimum(a2[:, 1], b2[:, 1]) - ey], -1) - 0.02
    hi = torch.stack([torch.maximum(a2[:, 0], b2[:, 0]) + ex, torch.maximum(a2[:, 1], b2[:, 1]) + ey], -1) + 0.02
    vis = rec["ok"] & (peak >= TAU_CULL) & torch.isfinite(peak) & torch.isfinite(L) \
        & (hi[:, 0] >= 0) & (lo[:, 0] <= W - 1) & (hi[:, 1] >= 0) & (lo[:, 1] <= H - 1) \
        & torch.isfinite(lo).all(-1) & torch.isfinite(hi).all(-1)
    return dict(cut=cut, point=point, vis=vis, lo=lo, hi=hi, peak=peak)


def render(a, b, R, s, blur, rho, rgb, cam, bg=(1.0, 1.0, 1.0), f2d=F2D, rec=None):
    """Render segments. rgb: (N, 3) colour per primitive for this view.
    Returns image (H, W, 3), transmittance (H, W) and an info dict."""
    if rec is None:
        rec = screen_records(a, b, R, s, blur, rho, cam, f2d)
    bd = bounds(rec, cam.W, cam.H, f2d)
    idx = bd["vis"].nonzero(as_tuple=True)[0]
    g = lambda k: rec[k][idx]
    prim = torch.cat([g("a2"), g("d"), g("s11")[:, None], g("s12")[:, None], g("s22")[:, None],
                      g("ga")[:, None], g("gb")[:, None], g("K")[:, None], g("L")[:, None],
                      bd["cut"][idx][:, None], rgb[idx], bd["point"][idx].float()[:, None]], -1)
    ids, starts = bin_tiles(bd["lo"][idx], bd["hi"][idx], rec["depth"][idx].detach(), cam.W, cam.H)
    img, T = rasterize(prim, ids, starts, cam.W, cam.H, f2d, bg)
    return img, T, dict(vis_idx=idx, n_pairs=ids.numel(), prim=prim)
