"""Write a fitted model back as a PatchLocks groom: coloured, fine-tuned strands on the shifted skin.

    python splat/fusion/export.py --fit <fit dir>

Writes into <fit dir>/export/ (the case and the input groom are only read):
  groom_splat.npz       same keys as a coloured PatchLocks groom (strands, radius, color, color_tip,
                        root_face, root_bary, mesh_path, appearance_source) plus color_levels and opacity
  furless_shifted.obj   the furless mesh with every vertex moved along its normal by the fitted shift field
  albedo_splat.npy      per-vertex sRGB colour of the coat: usable as --albedo of color_groom_from_albedo.py
                        for a groom grown with any strand count on the same mesh

All 32 points of a strand get the transform that was fitted on its 3 sampled points: the shift of its
root, the length scale about the root, and the tip offset spread linearly along the strand. Roots are
placed exactly on the shifted mesh at their stored face and barycentric coordinates.
The script then draws the held-out views from the written strands and colours and prints the scores.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.data import load_case, load_groom  # noqa: E402
from fusion.fit import evaluate  # noqa: E402
from fusion.load import load_fit  # noqa: E402


def write_obj(path, V, F):
    with open(path, "w") as fh:
        fh.write("# furless mesh shifted along vertex normals by the splat-fitted coat field\n")
        np.savetxt(fh, V, fmt="v %.7f %.7f %.7f")
        np.savetxt(fh, F + 1, fmt="f %d %d %d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="output directory of fit.py")
    args = ap.parse_args()
    dev = "cuda"
    fit_dir = args.fit
    cfg0 = torch.load(os.path.join(fit_dir, "appearance.pt"), map_location="cpu")["args"]
    a = cfg0.get("name", os.path.basename(cfg0["case"]))
    out = os.path.join(fit_dir, "export")
    os.makedirs(out, exist_ok=True)
    case = load_case(cfg0["case"], dev)
    fit = set(case["splits"]["fit"])
    pick_v = lambda keep: [i for i, n in enumerate(case["names"]) if (n in fit) == keep]
    sub = lambda idx: ([case["cams"][i] for i in idx], case["images"][torch.tensor(idx, device=dev)],
                       case["masks"][torch.tensor(idx, device=dev)], [case["names"][i] for i in idx])
    fit_cams, held = sub(pick_v(True))[0], sub(pick_v(False))
    m, cfg = load_fit(fit_dir, dev, fit_cams)
    src = cfg["groom"]
    groom = load_groom(src)
    z = np.load(src)
    with torch.no_grad():
        ref = evaluate(lambda c: m.render(c)[:2], *held)
        full = torch.from_numpy(groom["strands"]).to(dev)                    # (S, P, 3)
        S, P = full.shape[:2]
        L = m.levels
        dn, sc = m.fields()
        tri = m.F[m.root_face]
        sc_r = (sc[tri] * m.root_bary).sum(1) * m.rim                        # shorter around eyes and nose
        tip = m.tip_offset()
        idx = torch.linspace(0, P - 1, L + 1).round().numpy()
        frac = torch.from_numpy(np.interp(np.arange(P), idx, np.linspace(0, 1, L + 1))).to(dev).float()
        Vs = m.V + dn[:, None] * m.vn                                        # shifted mesh
        root_new = (Vs[tri] * m.root_bary[:, :, None]).sum(1)                # roots exactly on it
        root = full[:, :1]
        body = sc_r[:, None, None] * (full - root) + frac[None, :, None] * tip[:, None]
        if m.keep_length:                                                    # the fit turned strands about their roots without stretching them
            body = body * (sc_r * (full[:, -1] - root[:, 0]).norm(dim=-1) / body[:, -1].norm(dim=-1).clamp_min(1e-9))[:, None, None]
        new = root_new[:, None] + body
        # how far this is from what the renderer was fitted with (root on the mesh vs shift along the interpolated normal)
        pk = torch.from_numpy(idx).long().to(dev)
        fitted = torch.cat([m.a[:m.n_fur].view(S, L, 3), m.b[:m.n_fur].view(S, L, 3)[:, -1:]], 1)
        dev_max = (new[:, pk] - fitted).norm(dim=-1).max().item()
        cols = m.colors()[:m.n_fur].view(S, L, 3)
        opa = torch.sigmoid(m.p["opa"][:m.n_fur]).view(S, L)
        vcol = torch.sigmoid(m.p["vbase"] + m.p["vdelta"][:, L - 1])
        moved = (new - full).norm(dim=-1)
        print("%s: strands %d x %d; point moved by median %.5f p99 %.5f (scene units); root-on-mesh correction max %.6f" % (
            a, S, P, moved.median().item(), moved.flatten()[::97].quantile(0.99).item(), dev_max))

        mesh_path = os.path.abspath(os.path.join(out, "furless_shifted.obj"))
        write_obj(mesh_path, Vs.cpu().numpy(), m.F.cpu().numpy())
        np.save(os.path.join(out, "albedo_splat.npy"), vcol.cpu().numpy().astype(np.float32))
        # strands rooted on bare parts (eyes, nose, soles) are not part of the groom
        alive = m.keep > 0
        al = alive.cpu().numpy()
        if not al.all():
            print("  %d strands rooted on bare parts are left out; %d written" % (int((~al).sum()), int(al.sum())))
        keep = {k: (z[k][al] if z[k].shape[:1] == (S,) else z[k]) for k in z.files if k not in ("strands", "color", "color_tip", "mesh_path", "appearance_source", "source_groom")}
        np.savez(os.path.join(out, "groom_splat.npz"), strands=new[alive].cpu().numpy().astype(np.float32),
                 color=cols[alive][:, 0].cpu().numpy().astype(np.float32), color_tip=cols[alive][:, -1].cpu().numpy().astype(np.float32),
                 color_levels=cols[alive].cpu().numpy().astype(np.float32), opacity=opa[alive].cpu().numpy().astype(np.float32),
                 bare_vertices=m.bare.bool().cpu().numpy(),
                 mesh_path=np.array(mesh_path), source_groom=np.array(src),
                 appearance_source=np.array("colour and geometry fine-tuned by segment splatting on the fit views of %s (splat/fusion)" % cfg["case"]), **keep)

        # draw the held-out views from what was just written
        w = np.load(os.path.join(out, "groom_splat.npz"))
        st = torch.from_numpy(w["strands"]).to(dev)[:, pk]
        seg = alive.repeat_interleave(L).nonzero()[:, 0]                     # the segments of the written strands
        m.a[seg] = st[:, :-1].reshape(-1, 3)
        m.b[seg] = st[:, 1:].reshape(-1, 3)
        m.cache = {}
        m.update_filter(fit_cams)
        rgb = m.colors().clone()
        rgb[seg] = torch.from_numpy(w["color_levels"]).to(dev).reshape(-1, 3)
        got = evaluate(lambda c: m.render(c, rgb=rgb)[:2], *held)
    for name, r in (("fitted model", ref), ("drawn from the export", got)):
        print("  %-22s held-out PSNR %.2f  SSIM %.4f  LPIPS %.4f  IoU %.3f" % (name, r["psnr"], r["ssim"], r["lpips"], r["iou"]))
    print("  wrote", out, {f: "%.0f MB" % (os.path.getsize(os.path.join(out, f)) / 2**20) for f in sorted(os.listdir(out))})


if __name__ == "__main__":
    main()
