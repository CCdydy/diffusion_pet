"""Learn appearance (and bounded geometry corrections) on a PatchLocks groom from a case's fit views;
evaluate on its held-out views.

    python splat/fusion/fit.py <case dir> --groom <groom_final.npz> --out <fit dir> [recipe flags]

Four stages: (1) a colour field on the body surface, geometry as grown; (2) the colour field together
with two surface geometry fields (shift of the coat along the normal, strand length scale), coarse to
fine, on every n-th strand; (3) colour field plus a per-primitive colour residual; (4) every strand's
own bounded geometry residual (tip offset, shift along the normal; roots stay on the skin) with colour.
Reads the case and the groom (read-only), writes only under --out.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.data import camera_from_matrix, case_info, load_case, load_directions, load_groom, load_obj  # noqa: E402
import dist  # noqa: E402
from fusion.model import StrandSplat  # noqa: E402
from fusion.parts import bare_vertices  # noqa: E402
from spaghetti.project import Camera  # noqa: E402
from spaghetti.metrics import lpips_vgg, psnr, ssim  # noqa: E402


def save_png(img, path):
    Image.fromarray((img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()).save(path)


def fg_psnr(img, gt, mask, grow=15):
    """PSNR over the animal: pixels within `grow` px of the photo's mask (the white surround dilutes the full-frame value)."""
    m = F.max_pool2d(mask[None, None].float(), 2 * grow + 1, stride=1, padding=grow)[0, 0] > 0.5
    return -10.0 * torch.log10(((img - gt) ** 2)[m].mean())


@torch.no_grad()
def evaluate(render_fn, cams, images, masks, names, out_dir=None, with_lpips=True, save=(), lists=False):
    acc = dict(psnr=[], ssim=[], lpips=[], fg_psnr=[], iou=[])
    for i, cam in enumerate(cams):
        img, T = render_fn(cam)
        img = img.clamp(0, 1)
        gt = images[i].float() / 255
        acc["psnr"].append(psnr(img, gt).item())
        acc["ssim"].append(ssim(img, gt).item())
        acc["fg_psnr"].append(fg_psnr(img, gt, masks[i]).item())
        cov = T < 0.5
        acc["iou"].append(((cov & masks[i]).sum() / (cov | masks[i]).sum().clamp_min(1)).item())
        if with_lpips:
            acc["lpips"].append(lpips_vgg(img, gt).item())
        if out_dir and (save == "all" or i in save):
            save_png(img, os.path.join(out_dir, names[i] + ".png"))
    if lists:
        return acc
    return {k: (sum(v) / len(v) if v else None) for k, v in acc.items()}


def evaluate_all(render_fn, cams, images, masks, names, out_dir=None, with_lpips=True, save=()):
    """evaluate() over views shared out between the GPUs (each rank passes its own share; `save` holds
    indices into the full list, whose j-th item of rank r is item r + j * world): means over all views."""
    r, w = dist.rank(), dist.size()
    local_save = save if save == "all" else tuple(j for j in range(len(cams)) if r + j * w in save)
    acc = evaluate(render_fn, cams, images, masks, names, out_dir, with_lpips, local_save, lists=True)
    parts = dist.gather(acc)
    return {k: (sum(sum(p[k]) for p in parts) / sum(len(p[k]) for p in parts) if parts[0][k] else None) for k in acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case directory (see data.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groom", required=True, help="PatchLocks groom (groom_final.npz) rooted on --mesh")
    ap.add_argument("--mesh", default=None, help="body mesh the groom is rooted on (same faces as the case's furless.obj); default: the case's furless.obj")
    ap.add_argument("--labels", default=None, help="per-face body parts (labels.npz, for --bare-soles); default: the case's labels.npz")
    ap.add_argument("--iters", type=int, default=200, help="stage 1: surface colour field only, geometry as in the groom")
    ap.add_argument("--geo-iters", type=int, default=900, help="stage 2: colour field and the two surface geometry fields together (0 = keep the groom's geometry)")
    ap.add_argument("--polish-iters", type=int, default=200, help="stage 3: colour field and per-primitive residual on the final geometry")
    ap.add_argument("--geo-scales", type=float, nargs="+", default=[0.125, 0.25, 0.5], help="image scales of stage 2, coarse to fine, for photos --geo-ref-width wide")
    ap.add_argument("--geo-ref-width", type=float, default=1920, help="the photo width the --geo-scales are meant for; narrower photos are scaled less (never above 1)")
    ap.add_argument("--geo-every", type=int, default=4, help="stage 2 draws every n-th strand (the fields are on the mesh)")
    ap.add_argument("--lr-dn", type=float, default=0.05, help="normal shift, in mesh edge lengths per step")
    ap.add_argument("--lr-ll", type=float, default=0.01)
    ap.add_argument("--smooth", type=float, default=0.004, help="weight of the edge smoothness of the geometry fields")
    ap.add_argument("--geo-l2", type=float, default=1e-3)
    ap.add_argument("--strand-iters", type=int, default=600, help="stage 4: every strand's own tip offset and normal shift, with colour, at full resolution")
    ap.add_argument("--dir-weight", type=float, default=0.03, help="stage 4: weight of the agreement with the photos' fur direction maps (fit views only)")
    ap.add_argument("--root-shift", action="store_true", help="also let every strand's root leave the skin along the normal (not a valid groom; off by default)")
    ap.add_argument("--lr-tip", type=float, default=0.05)
    ap.add_argument("--lr-rs", type=float, default=0.1)
    ap.add_argument("--lr-comb", type=float, default=0.0, help="stage 4: tip offsets as a smooth field on the body (0 = off); use with --lr-tip 0 to comb strands together instead of one by one")
    ap.add_argument("--comb-smooth", type=float, default=0.1, help="weight of the edge smoothness of the comb field")
    ap.add_argument("--strand-decay", type=float, default=0.0, help="L2 pull of the per-strand geometry residuals to zero (sum of squares per pixel)")
    ap.add_argument("--max-shift", type=float, default=8.0, help="bound of the normal shift, in mesh edge lengths")
    ap.add_argument("--max-scale", type=float, default=2.5, help="bound of the strand length scale (and of its inverse)")
    ap.add_argument("--min-scale", type=float, default=None, help="lower bound of the strand length scale (default 1 / max-scale; 1.0 never shortens the coat)")
    ap.add_argument("--keep-height", action="store_true", help="a strand's own tip offset may not push its tip towards the skin")
    ap.add_argument("--tangent-tips", action="store_true", help="tip offsets only move the tip along the skin: its height over the skin stays the groom's")
    ap.add_argument("--normal-tips", action="store_true", help="tip offsets only raise the tip along the root normal (with --keep-length: the strand stands up, its direction on the skin and its length stay)")
    ap.add_argument("--keep-length", action="store_true", help="tip offsets turn a strand about its root (lift it, comb it) without changing its root-to-tip distance")
    ap.add_argument("--tip-bound", type=float, default=0.5, help="bound of one strand's own tip offset, in strand lengths")
    ap.add_argument("--levels", type=int, default=2, help="segments per strand")
    ap.add_argument("--skin", type=int, default=400000)
    ap.add_argument("--width", type=float, default=1.0, help="multiplier on the groom's strand radius")
    ap.add_argument("--strand-step", type=int, default=1, help="use every n-th strand")
    ap.add_argument("--lr-field", type=float, default=0.03)
    ap.add_argument("--lr-delta", type=float, default=0.01)
    ap.add_argument("--lr-res", type=float, default=0.02)
    ap.add_argument("--lr-opa", type=float, default=0.03)
    ap.add_argument("--res-decay", type=float, default=0.3, help="L2 pull of the per-primitive colour residual towards the surface field (sum of squares per pixel)")
    ap.add_argument("--fur-opacity", type=float, default=0.5, help="peak opacity of every fur segment (fixed)")
    ap.add_argument("--tip-opacity", type=float, default=None, help="peak opacity of the last segment of a strand; the levels in between are interpolated (default: the same as --fur-opacity)")
    ap.add_argument("--learn-opacity", action="store_true", help="let every primitive have its own opacity (a groom has none; off by default)")
    ap.add_argument("--color-erode", type=int, default=4, help="pixels by which the photo mask is shrunk for the colour loss")
    ap.add_argument("--thin-px", type=int, default=0, help="outline target without thin structures: the photo's mask is opened with a "
                    "(2k+1)-pixel square, and what the opening removes (whiskers, single flyaway hairs) counts neither as animal nor as page "
                    "in the geometry and outline steps (0 = off: the whole mask is the outline, whiskers included)")
    ap.add_argument("--full-image-loss", action="store_true", help="fit colours to the whole photo including the background (old behaviour)")
    ap.add_argument("--own-page", action="store_true", help="synthetic cases: fit and score against the photos on the grey page they were rendered on, with the model drawn on that page (default: the photos cut out by their binary mask onto white, and that mask as the outline)")
    ap.add_argument("--bare", default=None, help="npz of bare.py: eyes and nose on the mesh; no strands there, denser skin")
    ap.add_argument("--bare-grow", type=int, default=2, help="widen the marked eyes and nose by this many rings of mesh edges")
    ap.add_argument("--rim", type=int, default=5, help="fur shortens towards eyes and nose over this many rings of mesh edges")
    ap.add_argument("--bare-soles", action="store_true", help="no fur on the undersides of the feet either")
    ap.add_argument("--bare-boost", type=float, default=1.0, help="the skin of eyes and nose gets 1 + this many times the points per area")
    ap.add_argument("--trim", default=None, help="npz of carve.py: per-strand length factor for strands that reach outside the outlines of the fit photos")
    ap.add_argument("--gate-px", type=float, default=0.0, help="a primitive showing in fewer pixels than this over all fit views loses its own colour in proportion (0 = off)")
    ap.add_argument("--gate-vertex-px", type=float, default=30.0, help="places on the body showing in fewer pixels take the colour of the seen places around them")
    ap.add_argument("--cache-views", type=int, default=64, help="keep the screen projection of at most this many fit views on the GPU (the rest is projected at every step; same result, less memory)")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.case = os.path.abspath(args.case)
    args.groom = os.path.abspath(args.groom)
    args.mesh = os.path.abspath(args.mesh or os.path.join(args.case, "furless.obj"))
    args.labels = os.path.abspath(args.labels or os.path.join(args.case, "labels.npz"))
    args.bare = os.path.abspath(args.bare) if args.bare else None
    args.trim = os.path.abspath(args.trim) if args.trim else None
    args.name = case_info(args.case)["name"]
    rank, world = dist.setup()                      # launch.py --gpus 0,1: one process per GPU, views split between them
    dev = "cuda"
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.txt"), "a") if dist.main() else None

    def say(*a):
        if not dist.main():
            return
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    say("args", json.dumps(vars(args)))
    t0 = time.time()
    if world == 1:
        case = load_case(args.case, dev, keep_page=args.own_page)
    else:   # several GPUs: every rank loads only its share of the fit and held-out views (the same order as on one GPU)
        mats = pickle.load(open(os.path.join(args.case, "all_views", "3d_gaussian_splatting", "GS_", "cameras", "30000_matrices.pkl"), "rb"))
        splits = json.load(open(os.path.join(args.case, "splits.json")))
        names_all = sorted(set(splits["fit"]) | set(splits["held"])) if "held" in splits else sorted(mats)
        fit_all = [n for n in names_all if n in set(splits["fit"])]
        held_all = [n for n in names_all if n not in set(splits["fit"])]
        assert len(fit_all) >= world and len(held_all) >= world, "fewer views than GPUs"
        case = load_case(args.case, dev, views=dist.shard(fit_all) + dist.shard(held_all), keep_page=args.own_page)
        H0, W0 = case["images"].shape[1:3]
        all_fit_cams = [camera_from_matrix(mats[n], W0, H0, dev)[0] for n in fit_all]
        say("data parallel on %d GPUs: %d of %d fit views and %d of %d held-out views on each; %d views per step, lr x %.3f, Adam betas %.4f %.6f" % (
            world, len(dist.shard(fit_all)), len(fit_all), len(dist.shard(held_all)), len(held_all), world, dist.lr_scale(), *dist.betas()))
    fit = set(case["splits"]["fit"])
    tr = [i for i, n in enumerate(case["names"]) if n in fit]
    te = [i for i, n in enumerate(case["names"]) if n not in fit]
    sub = lambda idx: ([case["cams"][i] for i in idx], case["images"][torch.tensor(idx, device=dev)],
                       case["masks"][torch.tensor(idx, device=dev)], [case["names"][i] for i in idx])
    cams, images, masks, names = sub(tr)
    tcams, timages, tmasks, tnames = sub(te)
    if world == 1:
        all_fit_cams = cams                         # the blur filter is set from every fit camera, on every rank
    passed = lambda it, k: it // k > (it - world) // k    # a multiple of k (views) was reached in this step
    # the page every photo is on: white, or with --own-page the colour the synthetic photo was rendered on
    page_of = lambda ims, mks: [tuple((im[~mk].float().median(0).values / 255).tolist()) if args.own_page else (1.0, 1.0, 1.0) for im, mk in zip(ims, mks)]
    pages = page_of(images, masks)
    page = {id(c): p for c, p in zip(list(cams) + list(tcams), pages + page_of(timages, tmasks))}
    groom_path = args.groom
    groom = load_groom(groom_path)
    verts, faces = load_obj(args.mesh)
    t_load = time.time() - t0
    say("loaded %d fit / %d held-out views, groom %s %s, mesh %d faces  (%.1fs)" % (
        len(cams), len(tcams), groom_path, groom["strands"].shape, len(faces), t_load))

    t1 = time.time()
    bare = bare_vertices(verts, faces, args.bare, args.bare_grow, args.bare_soles, args.rim, labels=args.labels) if args.bare or args.bare_soles else (None, None)
    model = StrandSplat(groom, verts, faces, dev, levels=args.levels, n_skin=args.skin, width=args.width,
                        strand_step=args.strand_step, seed=args.seed, max_shift=args.max_shift, max_scale=args.max_scale,
                        fur_opacity=args.fur_opacity, min_scale=args.min_scale, keep_height=args.keep_height,
                        tangent_tips=args.tangent_tips, tip_bound=args.tip_bound,
                        bare=bare[0], rim=bare[1], bare_boost=args.bare_boost,
                        trim=np.load(args.trim)["scale"] if args.trim else None, tip_opacity=args.tip_opacity,
                        keep_length=args.keep_length, normal_tips=args.normal_tips)
    model.cache_limit = args.cache_views
    def same_everywhere(where):
        """Several GPUs: are the copies of the model still identical? (names the parameters that are not)"""
        if world == 1:
            return True
        keys = sorted(model.p) + ["gate"]
        vals = [model.p[k] if k in model.p else model.gate for k in keys]
        sums = dist.gather([float(v.detach().double().sum()) for v in vals])
        bad = [k for j, k in enumerate(keys) if any(x[j] != sums[0][j] for x in sums)]
        say("ranks hold the same model after %s: %s" % (where, "yes" if not bad else "NO, differ: %s" % bad))
        return not bad
    if args.bare or args.bare_soles:
        say("bare parts: %d vertices (%d eyes and nose), %d of %d strands removed, %d shortened around them, %d skin points on eyes and nose" % (
            int(model.bare.sum()), int((bare[0] == 2).sum()), int((model.keep == 0).sum()), model.n_strands,
            int(((model.rim < 0.999) & (model.keep > 0)).sum()), int((torch.from_numpy(bare[0] == 2).to(dev)[model.F[model.skin_face]].any(1)).sum())))
    model.update_filter(all_fit_cams)
    for i, cam in enumerate(cams):
        model.records(cam, key=i)
    torch.cuda.synchronize()
    t_build = time.time() - t1
    say("primitives: %d fur segments (%d strands x %d) + %d skin = %d   built and projected in %.1fs" % (
        model.n_fur, model.n_strands, args.levels, model.n_skin, model.N, t_build))

    def optimizer(stage):
        groups = [dict(params=[model.p["vbase"]], lr=args.lr_field), dict(params=[model.p["vdelta"]], lr=args.lr_delta)]
        if stage in ("polish", "strand"):
            groups.append(dict(params=[model.p["res"]], lr=args.lr_res))
        if stage == "strand":
            groups += [dict(params=[model.p["tip"]], lr=args.lr_tip), dict(params=[model.p["ss"]], lr=args.lr_rs)]
            if args.lr_comb > 0:
                groups.append(dict(params=[model.p["comb"]], lr=args.lr_comb))
            if args.root_shift:
                groups.append(dict(params=[model.p["rs"]], lr=args.lr_rs))
        if stage != "geo" and args.learn_opacity:
            groups.append(dict(params=[model.p["opa"]], lr=args.lr_opa))
        if stage == "geo":
            groups += [dict(params=[model.p["dn"]], lr=args.lr_dn), dict(params=[model.p["ll"]], lr=args.lr_ll)]
        for g in groups:
            g["lr"] *= dist.lr_scale()
        return torch.optim.Adam(groups, eps=1e-15, betas=dist.betas())

    def update(opt, loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        dist.average_grads([p for g in opt.param_groups for p in g["params"]])
        opt.step()

    # per-view image operations in chunks of views: the same result without a several-GB peak when there are hundreds of views
    chunked = lambda fn, x, n=64: torch.cat([fn(x[i:i + n]) for i in range(0, len(x), n)])
    pool = lambda m, k, pad: chunked(lambda c: F.max_pool2d(c.float()[:, None], k, stride=1, padding=pad)[:, 0], m)
    # colours are judged a few pixels inside the photo's outline, where no background is mixed in
    cmasks = pool(~masks, 2 * args.color_erode + 1, args.color_erode) < 0.5
    # the outline the geometry is fitted to: the coat's envelope. Thin structures in the mask (whiskers, flyaway hairs) are
    # not coat; composited over a random page they would demand fur, and the fit grows tufts into them.
    omasks, thin = masks, torch.zeros_like(masks)
    if args.thin_px > 0:
        k = 2 * args.thin_px + 1
        er = pool(~masks, k, args.thin_px) < 0.5
        omasks = pool(er, k, args.thin_px) > 0.5
        thin = masks & ~omasks
        say("thin structures left out of the outline (opening %d px): %.2f%% of the mask's pixels" % (k, 100 * float(thin.sum()) / float(masks.sum())))
    npx = cams[0].W * cams[0].H
    res_reg = lambda: args.res_decay * (model.p["res"] ** 2).sum() / npx

    hist = []
    clock = dict(fit=0.0, tic=time.time())

    def lap():
        torch.cuda.synchronize()
        clock["fit"] += time.time() - clock["tic"]

    def checkpoint(tag, final=False):
        lap()
        d = os.path.join(args.out, "test_" + tag)
        os.makedirs(d, exist_ok=True)
        rf = lambda cam: model.render(cam, bg=page[id(cam)])[:2]
        r = evaluate_all(rf, tcams, timages, tmasks, tnames, d, with_lpips=final, save="all" if final else (0, 8, 16))
        row = dict(tag=tag, fit_seconds=clock["fit"], **r)
        if final:
            row["fit_views"] = evaluate_all(rf, cams, images, masks, names, with_lpips=True)
        hist.append(row)
        say("EVAL %-12s fit time %6.1fs  held-out PSNR %.2f  fg-PSNR %.2f  SSIM %.4f  LPIPS %s  IoU %.3f" % (
            tag, clock["fit"], r["psnr"], r["fg_psnr"], r["ssim"], "%.4f" % r["lpips"] if r["lpips"] is not None else "-", r["iou"]))
        clock["tic"] = time.time()

    def appearance_stage(name, n_iter, last, residual):
        opt = optimizer("polish" if residual else "field")
        order = []
        for step in range(1, dist.steps(n_iter) + 1):
            it = min(n_iter, step * world)                  # views seen, over all GPUs
            if not order:
                order = torch.randperm(len(cams)).tolist()
            vi = order.pop()
            gt = images[vi].float() / 255
            img, T, info = model.render(cams[vi], key=vi, bg=pages[vi], residual=residual)
            if not args.full_image_loss:
                img = torch.where(cmasks[vi][..., None], img, gt)       # background pixels say nothing about fur colour
            l1 = (img - gt).abs().mean()
            loss = 0.8 * l1 + 0.2 * (1 - ssim(img, gt))
            if residual:
                loss = loss + res_reg()
            update(opt, loss)
            if passed(it, args.eval_every) or it == n_iter:
                say("%s it %5d  loss %.4f  l1 %.4f  pairs %.1fM" % (name, it, loss.item(), l1.item(), info["n_pairs"] / 1e6))
                checkpoint("%s_%05d" % (name, it), final=last and it == n_iter)

    def geometry_stage(n_iter):
        opt = optimizer("geo")
        per = max(1, n_iter // len(args.geo_scales))
        scaled = lambda cs, sc: [Camera(R=c.R, t=c.t, fx=c.fx * sc, fy=c.fy * sc, cx=c.cx * sc, cy=c.cy * sc, W=int(round(c.W * sc)), H=int(round(c.H * sc))) for c in cs]
        for sc in args.geo_scales:
            sc = min(1.0, sc * args.geo_ref_width / cams[0].W)
            lo_cams = scaled(cams, sc)
            down = lambda x: F.interpolate(x, size=(lo_cams[0].H, lo_cams[0].W), mode="area")
            lo_img = chunked(lambda c: down(c.float().permute(0, 3, 1, 2) / 255).permute(0, 2, 3, 1).contiguous(), images)
            lo_msk = chunked(lambda c: down(c.float()[:, None])[:, 0], omasks)
            lo_cmsk = chunked(lambda c: down(c.float()[:, None])[:, 0], cmasks)
            lo_thin = chunked(lambda c: down(c.float()[:, None])[:, 0], thin) > 0.02
            model.update_filter(scaled(all_fit_cams, sc))
            order = []
            for it in range(1, dist.steps(per) + 1):
                if not order:
                    order = torch.randperm(len(lo_cams)).tolist()
                vi = order.pop()
                # white fur on a white page gives no outline: composite the photo over a changing background
                if args.own_page:                                   # the photo as it is, the model on the photo's page
                    bg, gt = torch.tensor(pages[vi], device=dev), lo_img[vi]
                else:
                    bg = torch.rand(3, device=dev) if it % 3 else torch.zeros(3, device=dev)
                    m = lo_msk[vi][..., None]
                    gt = lo_img[vi] * m + bg * (1 - m)
                if args.full_image_loss:
                    img = model.render_geo(lo_cams[vi], bg=tuple(bg.tolist()), every=args.geo_every)[0]
                else:
                    # the picture is drawn twice from one projection: inside the photo's mask the colours learn,
                    # everywhere else only the geometry does, so the background never tints the fur
                    img, img_d = model.render_geo(lo_cams[vi], bg=tuple(bg.tolist()), every=args.geo_every, both=True)
                    mc = lo_cmsk[vi][..., None]
                    img = mc * img + (1 - mc) * img_d
                if args.thin_px > 0:
                    img = torch.where(lo_thin[vi][..., None], gt, img)      # whiskers and flyaways: no say
                l1 = (img - gt).abs().mean()
                s_dn, s_ll, m_dn, m_ll = model.smoothness()
                loss = 0.8 * l1 + 0.2 * (1 - ssim(img, gt)) + args.smooth * (s_dn + s_ll) + args.geo_l2 * (m_dn + m_ll)
                update(opt, loss)
            with torch.no_grad():
                dn, ls = model.fields()
                say("geo scale %.3f  %d its  loss %.4f  l1 %.4f  shift |median| %.5f p90 %.5f max %.5f (edge %.5f)   length scale p10/50/90 %.3f %.3f %.3f" % (
                    sc, per, loss.item(), l1.item(), dn.abs().median().item(), dn.abs().quantile(0.9).item(), dn.abs().max().item(), model.h,
                    *ls.quantile(torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()))
        model.bake_geometry()
        model.update_filter(all_fit_cams)
        for i, cam in enumerate(cams):
            model.records(cam, key=i)

    def strand_stage(n_iter):
        opt = optimizer("strand")
        order = []
        dirs = load_directions(case["root"], names, dev) if args.dir_weight > 0 else None
        ldir = torch.zeros((), device=dev)
        for it in range(1, dist.steps(n_iter) + 1):
            if not order:
                order = torch.randperm(len(cams)).tolist()
            vi = order.pop()
            outline = bool(it % 2)
            gt = images[vi].float() / 255
            if args.own_page:
                bg = torch.tensor(pages[vi], device=dev)
            else:
                bg = torch.rand(3, device=dev) if outline else torch.ones(3, device=dev)
                m = omasks[vi].float()[..., None]
                gt = gt * m + bg * (1 - m) if outline else gt
            if args.full_image_loss:
                img, T, info, rec = model.render_all(cams[vi], bg=tuple(bg.tolist()))
            else:
                # odd steps: the outline against a random background moves geometry only;
                # even steps: colour and registration, judged inside the photo's mask only
                img, T, info, rec = model.render_all(cams[vi], bg=tuple(bg.tolist()), detach_color=outline)
                if not outline:
                    img = torch.where(cmasks[vi][..., None], img, gt)
                elif args.thin_px > 0:
                    img = torch.where(thin[vi][..., None], gt, img)         # whiskers and flyaways: no say
            l1 = (img - gt).abs().mean()
            reg = args.strand_decay * ((model.p["tip"] ** 2).sum() + (model.p["rs"] ** 2).sum() + (model.p["ss"] ** 2).sum()) / npx
            loss = 0.8 * l1 + 0.2 * (1 - ssim(img, gt)) + res_reg() + reg
            if args.lr_comb > 0:
                loss = loss + args.comb_smooth * model.comb_smoothness()
            if dirs is not None:
                ldir = model.direction_loss(rec, dirs[0][vi], dirs[1][vi], dirs[2][vi])
                loss = loss + args.dir_weight * ldir
            update(opt, loss)
        with torch.no_grad():
            tip = model.tip_offset()
            say("strand stage: direction term %.4f (weight %g)" % (ldir.item(), args.dir_weight))
            say("strand stage %d its  loss %.4f  l1 %.4f  tip offset / strand length: median %.3f p90 %.3f   own normal shift (edges) |median| %.3f p90 %.3f" % (
                n_iter, loss.item(), l1.item(), (tip.norm(dim=-1) / model.slen).median().item(), (tip.norm(dim=-1) / model.slen).quantile(0.9).item(),
                torch.tanh(model.p["rs"]).abs().median().item(), torch.tanh(model.p["rs"]).abs().quantile(0.9).item()))
        model.bake_geometry()
        model.update_filter(all_fit_cams)
        for i, cam in enumerate(cams):
            model.records(cam, key=i)

    checkpoint("init")
    appearance_stage("field", args.iters, last=False, residual=False)
    same_everywhere("field")
    if args.geo_iters:
        geometry_stage(args.geo_iters)
        same_everywhere("geo")
        checkpoint("geo")
    def gate(fill):
        vis = dist.all_sum(model.visibility(cams, cmasks))          # only pixels that a colour is learned from count (all GPUs' views)
        if fill:
            g = model.gate_unseen(vis, args.gate_px, args.gate_vertex_px)
            say("unseen: %.1f%% of the fur segments and %.1f%% of the vertices show too little in the fit views; they take the colour around them" % (
                100 * (model.gate[:model.n_fur] < 0.5).float().mean().item(), 100 * (g < 0.5).float().mean().item()))
        else:
            model.gate = (vis / args.gate_px).clamp(0, 1)
        if world > 1:     # filling unseen colours sums with atomics, in a different order on every GPU: take rank 0's
            with torch.no_grad():
                for v in list(model.p.values()) + [model.gate]:
                    dist.broadcast(v.data)

    if args.gate_px > 0:
        gate(False)
        same_everywhere("gate")
    appearance_stage("polish", args.polish_iters, last=False, residual=True)
    same_everywhere("polish")
    if args.strand_iters:
        strand_stage(args.strand_iters)
        same_everywhere("strand")
    if args.gate_px > 0:
        gate(True)
    checkpoint("final", final=True)
    lap()
    t_fit = clock["fit"]

    same_everywhere("the fit")
    if dist.main():
        torch.save(dict(model=model.state_dict(), args=vars(args)), os.path.join(args.out, "appearance.pt"))
        json.dump(dict(args=vars(args), load_seconds=t_load, build_seconds=t_build, history=hist, gpus=world,
                       n_fur=model.n_fur, n_skin=model.n_skin), open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    say("done: appearance fit %.1fs (+ %.1fs build, %.1fs loading files)" % (t_fit, t_build, t_load))
    dist.finish()


if __name__ == "__main__":
    main()
