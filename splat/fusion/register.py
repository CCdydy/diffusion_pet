"""Bring the body mesh inside the photos' outlines before any fur is fitted (mesh registration, first version).

    python splat/fusion/register.py <case dir> --groom <groom.npz of the same mesh> --out <dir> [--pull 0.2] [--outline mask]
    -> <dir>/{furless.obj, register.json} (+ groom.npz, the input groom carried along, unless --no-groom)
    The registered mesh keeps the vertex and face order; pipeline/make_reg_case.py then builds the case PatchLocks
    runs on again (R1). The groom is only read for its coat height (a first PatchLocks run on the unregistered mesh).

A furless body that sticks out of the animal's outline in a photo is in the wrong place (prior_check.py, muzzle.py).
The mesh is moved by an embedded deformation graph: nodes spread over the surface, each with a rotation and a
translation; every vertex follows its nearest nodes, nearest along the surface, so the lower jaw does not drag the
upper one. Minimised over the 12 fit views only:
  out    how far the skin lies outside an outline (scene units). The skin has to be inside by the height of its own
         coat: the groom's tip height there, at most --margin-cap (fur that is too long is not the mesh's fault)
  rigid  neighbouring nodes move as one rigid piece (as-rigid-as-possible)
  stay   a small pull back to where the mesh was
The strands ride on their roots (rotated with the surface), so the groom keeps its shape. As it is, this only pushes
parts in. With --pull W it also pulls (for a body part that is posed differently, like the beagle's head and legs):
  pull   the fit views' outlines carve a 3D hull (a point is in if it is inside every outline); every point of the hull's
         surface should have the coat's outer surface (skin + the coat's height along the normal) nearby.
         Nearest partners are looked up again every 20 steps; far pairs count linearly, pairs beyond --pull-reach not at all.
With --hinge (for a limb in another pose, like the beagle's tail) three stages instead of one:
  1  one rigid motion of the whole mesh (push only);
  2  every limb from PatchLocks' part labels (tail, each leg, head) is turned about where it joins the body: of ~200
     rotations the one is taken that leaves least of the limb outside the hull and covers most of the hull that nothing
     else covers; it has to beat "leave it" clearly;
  3  the deformation graph as above, started from those rotations.
Reads the case and the groom, writes only under --out.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.data import load_case, load_obj  # noqa: E402
from fusion.parts import NAMES, face_parts  # noqa: E402

TOL = 2.0          # pixels, as in prior_check.py


def rodrigues(r):
    """axis-angle (n, 3) -> rotation matrices (n, 3, 3)."""
    th = r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = r / th
    K = torch.zeros(len(r), 3, 3, device=r.device, dtype=r.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[:, :, None], torch.cos(th)[:, :, None]
    return torch.eye(3, device=r.device, dtype=r.dtype)[None] + s * K + (1 - c) * (K @ K)


def signed_distance(sil):
    """outline (H, W) bool -> pixels outside (positive) or inside (negative)."""
    return cv2.distanceTransform((~sil).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(sil.astype(np.uint8), cv2.DIST_L2, 5)


def sample(D, cam, X):
    """signed pixel distance at the projections of X (n, 3), bilinear; (distance, depth, in frame)."""
    pc = X @ cam.R.T + cam.t
    z = pc[:, 2].clamp_min(1e-6)
    u, v = cam.fx * pc[:, 0] / z + cam.cx, cam.fy * pc[:, 1] / z + cam.cy
    ok = (pc[:, 2] > 1e-3) & (u >= 0) & (u <= cam.W - 1) & (v >= 0) & (v <= cam.H - 1)
    g = torch.stack([2 * u / (cam.W - 1) - 1, 2 * v / (cam.H - 1) - 1], -1)[None, None]
    return F.grid_sample(D[None, None], g, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0], z, ok


def visual_hull(Vn, cams, D, views, voxel, pad, dev, n_surface=30000, seed=0):
    """Points on the surface of the fit views' visual hull (n, 3): voxels inside every outline that have an empty neighbour."""
    lo, hi = Vn.min(0) - pad, Vn.max(0) + pad
    dims = np.ceil((hi - lo) / voxel).astype(int)
    ax = [torch.arange(d, device=dev, dtype=torch.float32) * voxel + float(l) + 0.5 * voxel for d, l in zip(dims, lo)]
    P = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    occ = torch.ones(len(P), dtype=torch.bool, device=dev)
    for i in views:
        for c in range(0, len(P), 4000000):
            d, _, ok = sample(D[i], cams[i], P[c:c + 4000000])
            occ[c:c + 4000000] &= (d <= 0) | ~ok                          # out of the frame: this photo says nothing
    occ = occ.view(*dims.tolist())
    pad_ = F.pad(occ[None, None].float(), (1, 1, 1, 1, 1, 1))[0, 0]
    full = (pad_[:-2, 1:-1, 1:-1] * pad_[2:, 1:-1, 1:-1] * pad_[1:-1, :-2, 1:-1] * pad_[1:-1, 2:, 1:-1] * pad_[1:-1, 1:-1, :-2] * pad_[1:-1, 1:-1, 2:]) > 0
    surf = P[(occ & ~full).reshape(-1)]
    if len(surf) > n_surface:
        surf = surf[torch.randperm(len(surf), generator=torch.Generator().manual_seed(seed))[:n_surface].to(dev)]
    return surf, occ, torch.from_numpy(lo.astype(np.float32)).to(dev)


def trilinear(vol, lo, voxel, X):
    """vol (X, Y, Z) given at voxel centres, read at the points X (n, 3)."""
    dims = torch.tensor(vol.shape, device=X.device, dtype=torch.float32)
    gq = 2 * ((X - lo) / voxel - 0.5) / (dims - 1) - 1
    return F.grid_sample(vol[None, None], gq.flip(-1)[None, None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0, 0]


def limbs(Vn, Fn, lab):
    """The parts that can be posed differently: [(name, vertices, the vertices where it joins the rest)].
    tail; head (face + ears); the legs (legs + paws), split into four by position when the labels join them."""
    from scipy.cluster.vq import kmeans2
    n_vert, out = len(Vn), []
    for name, labs in (("tail", ("tail",)), ("head", ("face", "ears")), ("leg", ("legs", "paws"))):
        fsel = np.isin(lab, [NAMES.index(l) for l in labs])
        inpart, other = np.zeros(n_vert, bool), np.zeros(n_vert, bool)
        inpart[Fn[fsel].reshape(-1)] = True
        other[Fn[~fsel].reshape(-1)] = True
        e = np.concatenate([Fn[fsel][:, [0, 1]], Fn[fsel][:, [1, 2]]])
        comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_vert, n_vert)), directed=False)[1]
        pieces = [np.nonzero((comp == c) & inpart)[0] for c in np.unique(comp[inpart])]
        pieces = [v for v in pieces if len(v) >= 300]
        if name == "leg" and len(pieces) < 4:
            allv = np.concatenate(pieces)
            lbl = kmeans2(Vn[allv].astype(np.float64), 4, minit="++", seed=0)[1]
            pieces = [allv[lbl == k] for k in range(4) if (lbl == k).sum() >= 300]
        for vs in pieces:
            joint = vs[other[vs]]
            if len(joint) >= 3:
                out.append((name, vs, joint))
    return out


def turns(degs, dev):
    """axis-angle vectors to try: no turn, then 13 axes x both senses x the angles."""
    ax = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)], dtype=np.float32)
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    return torch.from_numpy(np.concatenate([np.zeros((1, 3), np.float32)] + [sg * np.radians(d) * ax for d in degs for sg in (1, -1)]).astype(np.float32)).to(dev)


def axis_angle(R):
    """rotation matrix (3, 3) -> axis-angle (3,)."""
    th = torch.acos(((torch.trace(R) - 1) / 2).clamp(-1, 1))
    w = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / w.norm().clamp_min(1e-12) * th


def pose_limbs(X, vn, coat, Fn, lab, cams, sil, views, occ, lo, voxel, dev, gain=0.1, down=4):
    """Stage 2 of --hinge. X (V, 3) the rigidly placed mesh. Returns [(vertices, hinge point, axis-angle)] of the limbs that are turned.
    A turn is scored on the fit views at 1/down resolution: the pixels where the animal as drawn (skin and coat, the limb turned)
    and the photo's outline disagree, as a share of the limb's own area; plus the share of the limb that ends up inside the rest
    of the body; plus a little per radian. First 13 axes x 9 angles, then small turns on top of the best one."""
    lv = torch.linspace(0, 1, 5, device=dev)
    S = [F.avg_pool2d(torch.from_numpy(sil[i]).to(dev).float()[None, None], down)[0, 0] > 0.5 for i in views]
    Ft = torch.from_numpy(Fn).to(dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    dims = torch.tensor(occ.shape, device=dev)

    def cloud(P, N, c):
        return (P[:, None] + lv[None, :, None] * c[:, None, None] * N[:, None]).reshape(-1, 3)

    def mask(pts, cam, shape):
        pc = pts @ cam.R.T + cam.t
        z = pc[:, 2].clamp_min(1e-6)
        u, v = ((cam.fx * pc[:, 0] / z + cam.cx) / down).floor().long(), ((cam.fy * pc[:, 1] / z + cam.cy) / down).floor().long()
        ok = (pc[:, 2] > 1e-3) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        m = torch.zeros(shape[0] * shape[1], device=dev)
        m[v[ok] * shape[1] + u[ok]] = 1
        return F.max_pool2d(m.view(1, 1, *shape), 3, 1, 1)[0, 0] > 0

    Xw, Nw, found = X.clone(), vn.clone(), []
    for name, vs, joint in limbs(X.cpu().numpy(), Fn, lab):
        vt = torch.from_numpy(vs).to(dev)
        h = Xw[torch.from_numpy(joint).to(dev)].mean(0)
        rest = torch.ones(len(X), dtype=torch.bool, device=dev)
        rest[vt] = False
        # the rest of the body as a solid (points all over the triangles -> shell voxels -> filled), to keep the limb out of it
        tri = Xw[Ft[rest[Ft].all(1)]]
        area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=-1)
        pick = torch.multinomial(area, 3000000, replacement=True, generator=gen)
        bc = torch.rand(len(pick), 2, generator=gen, device=dev)
        bc = torch.where(bc.sum(1, keepdim=True) > 1, 1 - bc, bc)
        pts = tri[pick, 0] + bc[:, :1] * (tri[pick, 1] - tri[pick, 0]) + bc[:, 1:] * (tri[pick, 2] - tri[pick, 0])
        vi = torch.floor((pts - lo) / voxel).long().clamp(torch.zeros(3, dtype=torch.long, device=dev), dims - 1)
        shell = torch.zeros(tuple(occ.shape), dtype=torch.bool, device=dev)
        shell[vi[:, 0], vi[:, 1], vi[:, 2]] = True
        solid = ndimage.binary_fill_holes(ndimage.binary_closing(shell.cpu().numpy(), iterations=3))    # closing also plugs the hole the limb leaves
        solid = torch.from_numpy(ndimage.binary_erosion(solid, iterations=2).astype(np.float32)).to(dev)
        base = [mask(cloud(Xw[rest], Nw[rest], coat[rest]), cams[i], Sv.shape) for i, Sv in zip(views, S)]
        Xp, Np, cp = Xw[vt], Nw[vt], coat[vt]

        def score(R):
            err, clash = [], []
            for c in range(len(R)):
                P, N = (Xp - h) @ R[c].T + h, Np @ R[c].T
                pc = cloud(P, N, cp)
                err.append(sum(float(((b | mask(pc, cams[i], Sv.shape)) ^ Sv).sum()) for i, Sv, b in zip(views, S, base)))
                clash.append(float(trilinear(solid, lo, voxel, P).mean()))
            return torch.tensor(err, device=dev), torch.tensor(clash, device=dev)

        own = sum(float(mask(cloud(Xp, Np, cp), cams[i], Sv.shape).sum()) for i, Sv in zip(views, S))
        rv = turns([10, 20, 30, 45, 60, 75, 90, 110, 130] if name == "tail" else [10, 20, 30, 45, 60], dev)
        R1 = rodrigues(rv)
        R1[0] = torch.eye(3, device=dev)
        e1, c1 = score(R1)
        s1 = -e1 / own - c1 - 0.02 * rv.norm(dim=-1)
        b1 = int(s1.argmax())
        rv2 = turns([5, 10, 20], dev)
        R2 = rodrigues(rv2)
        R2[0] = torch.eye(3, device=dev)
        R2 = R2 @ R1[b1]
        e2, c2 = score(R2)
        ang2 = torch.stack([axis_angle(r_) for r_ in R2])
        s2 = -e2 / own - c2 - 0.02 * ang2.norm(dim=-1)
        b2 = int(s2.argmax())
        take = float(s2[b2] - s1[0]) > gain and float(ang2[b2].norm()) > 1e-3
        print("  limb %-4s %6d vertices | disagreeing pixels as a share of the limb's area, share of the limb inside the body: leave it %.2f, %.0f%% | best turn %3.0f deg: %.2f, %.0f%% | %s" % (
            name, len(vs), float(e1[0] / own), 100 * float(c1[0]), float(torch.rad2deg(ang2[b2].norm())), float(e2[b2] / own), 100 * float(c2[b2]), "turned" if take else "left"), flush=True)
        if take:
            Xw[vt], Nw[vt] = (Xp - h) @ R2[b2].T + h, Np @ R2[b2].T
            found.append((vs, h, ang2[b2]))
    return found


def graph(Vn, Fn, n_nodes, K, dev):
    """nodes (farthest points), for every vertex its K nearest nodes along the surface with weights, and the node pairs that share a vertex."""
    V = torch.from_numpy(Vn).to(dev)
    idx = [int(torch.argmin((V - V.mean(0)).norm(dim=-1)))]
    d = (V - V[idx[0]]).norm(dim=-1)
    for _ in range(n_nodes - 1):
        idx.append(int(torch.argmax(d)))
        d = torch.minimum(d, (V - V[idx[-1]]).norm(dim=-1))
    idx = np.array(idx)
    e = np.concatenate([Fn[:, [0, 1]], Fn[:, [1, 2]], Fn[:, [2, 0]]])
    w = np.linalg.norm(Vn[e[:, 0]] - Vn[e[:, 1]], axis=1)
    A = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(len(Vn), len(Vn))).tocsr()
    spacing = float(np.sqrt(0.5 * np.linalg.norm(np.cross(Vn[Fn[:, 1]] - Vn[Fn[:, 0]], Vn[Fn[:, 2]] - Vn[Fn[:, 0]]), axis=1).sum() / n_nodes))
    best_d = np.full((len(Vn), K + 1), np.inf)
    best_i = np.zeros((len(Vn), K + 1), dtype=np.int64)
    for c in range(0, n_nodes, 100):                                   # geodesic distances, a hundred nodes at a time
        dd = dijkstra(A, indices=idx[c:c + 100], limit=6 * spacing).T      # (V, <=100)
        cd = np.concatenate([best_d, dd], 1)
        ci = np.concatenate([best_i, np.broadcast_to(np.arange(c, c + dd.shape[1]), dd.shape)], 1)
        o = np.argsort(cd, 1)[:, :K + 1]
        best_d, best_i = np.take_along_axis(cd, o, 1), np.take_along_axis(ci, o, 1)
    lone = ~np.isfinite(best_d[:, 0])                                  # pieces of the mesh no node reaches along the surface: nearest in space
    if lone.any():
        dn = np.linalg.norm(Vn[lone][:, None] - Vn[idx][None], axis=2)
        o = np.argsort(dn, 1)[:, :K + 1]
        best_d[lone], best_i[lone] = np.take_along_axis(dn, o, 1), o
    far = np.where(np.isfinite(best_d[:, K]), best_d[:, K], 6 * spacing)[:, None]
    wgt = np.where(np.isfinite(best_d[:, :K]), np.clip(1 - best_d[:, :K] / np.maximum(far, 1e-9), 0, None) ** 2, 0.0)
    wgt[wgt.sum(1) < 1e-9, 0] = 1.0
    wgt /= wgt.sum(1, keepdims=True)
    nb = best_i[:, :K]
    pairs = np.concatenate([np.stack([nb[:, 0], nb[:, k]], 1)[wgt[:, k] > 0] for k in range(1, K)])
    pairs = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return idx, torch.from_numpy(nb).to(dev), torch.from_numpy(wgt.astype(np.float32)).to(dev), torch.from_numpy(pairs).to(dev), spacing, int(lone.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case directory (see data.py)")
    ap.add_argument("--groom", required=True, help="a groom on the case's mesh; only its coat height is used")
    ap.add_argument("--mesh", default=None, help="mesh to register (default: the case's furless.obj)")
    ap.add_argument("--labels", default=None, help="per-face body parts (default: the case's labels.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nodes", type=int, default=1500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--rigid", type=float, default=30.0)
    ap.add_argument("--stay", type=float, default=0.003)
    ap.add_argument("--margin-cap", type=float, default=0.003, help="scene units; the skin has to be at least its coat height, at most this, inside every outline")
    ap.add_argument("--no-groom", action="store_true", help="only the mesh (no groom.npz)")
    ap.add_argument("--pull", type=float, default=0.0, help="weight of the pull towards the visual hull's surface (0: only push parts in)")
    ap.add_argument("--pull-reach", type=float, default=0.25, help="scene units; hull points with no coat within this distance are left alone")
    ap.add_argument("--pull-soft", type=float, default=0.03, help="scene units; beyond this a pair counts linearly, not quadratically")
    ap.add_argument("--voxel", type=float, default=0.006, help="scene units; voxel size of the visual hull")
    ap.add_argument("--hinge", action="store_true", help="three stages: whole-body rigid motion, limbs turned about their joints, then the graph")
    ap.add_argument("--outline", choices=["mask+ink", "mask"], default="mask+ink",
                    help="the photo outline: the mask plus every pixel that is not white (default, as in the first R1 runs), or the mask only "
                         "(the same outline the fits use; the panda's photos have a grey ring about 6 px wide outside its mask)")
    args = ap.parse_args()
    dev = "cuda"
    a = os.path.basename(os.path.normpath(args.case))
    out = args.out
    mesh_in = args.mesh or os.path.join(args.case, "furless.obj")
    labels = args.labels or os.path.join(args.case, "labels.npz")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    case = load_case(args.case, dev)
    cams, names = case["cams"], case["names"]
    fit = set(case["splits"]["fit"])
    is_fit = [n in fit for n in names]
    sil = (case["masks"] if args.outline == "mask" else case["masks"] | (case["images"].amin(-1) < 250)).cpu().numpy()
    D = [torch.from_numpy(signed_distance(s)).to(dev) for s in sil]
    del case
    Vn, Fn = load_obj(mesh_in)
    V = torch.from_numpy(Vn).to(dev)
    Ft = torch.from_numpy(Fn).to(dev)
    src = os.path.abspath(args.groom)
    z = np.load(src, allow_pickle=True)
    S, rf, rb = z["strands"], torch.from_numpy(z["root_face"].astype(np.int64)).to(dev), torch.from_numpy(z["root_bary"]).to(dev)
    # the coat's own height at every vertex (mean over the strands rooted around it), capped: the margin the skin has to keep
    fn = F.normalize(torch.linalg.cross(V[Ft[:, 1]] - V[Ft[:, 0]], V[Ft[:, 2]] - V[Ft[:, 0]]), dim=-1)
    hs = ((torch.from_numpy(S[:, -1] - S[:, 0]).to(dev)) * fn[rf]).sum(-1).clamp_min(0)
    num, den = torch.zeros(len(V), device=dev), torch.zeros(len(V), device=dev)
    for c in range(3):
        num.index_add_(0, Ft[rf, c], hs * rb[:, c])
        den.index_add_(0, Ft[rf, c], rb[:, c])
    coat = (num / den.clamp_min(1e-9)).clamp_min(0)                           # the coat's height over every vertex
    margin = coat.clamp(0, args.margin_cap)
    vn = torch.zeros_like(V)
    fnw = torch.linalg.cross(V[Ft[:, 1]] - V[Ft[:, 0]], V[Ft[:, 2]] - V[Ft[:, 0]])
    for c in range(3):
        vn.index_add_(0, Ft[:, c], fnw)
    vn = F.normalize(vn, dim=-1, eps=1e-12)

    fit_views = [i for i, f in enumerate(is_fit) if f]
    V0 = V.clone()
    if args.hinge:                                                           # stage 1: one rigid motion of the whole mesh
        c0 = V.mean(0)
        r0 = torch.zeros(1, 3, device=dev, requires_grad=True)
        t0_ = torch.zeros(3, device=dev, requires_grad=True)
        opt0 = torch.optim.Adam([dict(params=[r0], lr=1e-3), dict(params=[t0_], lr=5e-4)])
        for it in range(400):
            X = (V - c0) @ rodrigues(r0)[0].T + c0 + t0_
            lo_ = 0.0
            for i in fit_views:
                d, zc, ok = sample(D[i], cams[i], X)
                lo_ = lo_ + ((d * zc / cams[i].fx + margin).clamp_min(0) ** 2 * ok).sum()
            opt0.zero_grad()
            (lo_ / len(V)).backward()
            opt0.step()
        with torch.no_grad():
            R0 = rodrigues(r0)[0]
            V = ((V - c0) @ R0.T + c0 + t0_).detach()
            vn = vn @ R0.T
            S = ((torch.from_numpy(S).to(dev) - c0) @ R0.T + c0 + t0_).cpu().numpy()
            Vn = V.cpu().numpy()
            print("  stage 1, whole body: turned %.2f deg, moved %.1f mm" % (float(torch.rad2deg(r0.norm())), 1000 * float((V - V0).norm(dim=-1).mean())), flush=True)

    idx, nb, wgt, pairs, spacing, lone = graph(Vn, Fn, args.nodes, args.k, dev)
    g = V[torch.from_numpy(idx).to(dev)]
    print("%s: %d vertices, %d nodes %.0f mm apart, %d node pairs, %d vertices off the surface graph  (%.0fs)" % (
        a, len(V), len(g), 1000 * spacing, len(pairs) // 2, lone, time.time() - t0), flush=True)

    def deform(r, t, X=None, n=None, w=None):
        R = rodrigues(r)
        X, n, w = (V, nb, wgt) if X is None else (X, n, w)
        return (w[:, :, None] * ((R[n] @ (X[:, None] - g[n])[..., None])[..., 0] + g[n] + t[n])).sum(1), R

    def outside(X, views, tol=TOL):
        """share of the points more than tol pixels outside an outline in any of the views, and how far (mm)."""
        px, mm = torch.zeros(len(X), device=dev), torch.zeros(len(X), device=dev)
        for i in views:
            d, zc, ok = sample(D[i], cams[i], X)
            d = d * ok
            far = d > px
            px, mm = torch.where(far, d, px), torch.where(far, d * zc / cams[i].fx * 1000, mm)
        return px, mm

    r = torch.zeros(len(g), 3, device=dev, requires_grad=True)
    t = torch.zeros(len(g), 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[r], lr=4e-3), dict(params=[t], lr=3e-4)])
    hull, partner = None, None
    if args.pull > 0 or args.hinge:
        hull, occ, hlo = visual_hull(Vn, cams, D, fit_views, args.voxel, 0.15, dev)
        print("  visual hull of the %d fit views: %s voxels of %.0f mm, %d inside, %d surface points" % (len(fit_views), list(occ.shape), 1000 * args.voxel, int(occ.sum()), len(hull)), flush=True)
    if args.hinge:                                                           # stage 2: limbs about their joints; the graph starts from there
        with torch.no_grad():
            node_v = torch.from_numpy(idx).to(dev)
            for vs, h, rv in pose_limbs(V, vn, coat, Fn, face_parts(labels, len(Fn))["label"], cams, sil, fit_views, occ, hlo, args.voxel, dev):
                inl = torch.zeros(len(V), dtype=torch.bool, device=dev)
                inl[torch.from_numpy(vs).to(dev)] = True
                k = inl[node_v]
                r[k] = rv
                t[k] = (g[k] - h) @ rodrigues(rv[None])[0].T + h - g[k]
    if args.pull <= 0:
        hull = None

    def outer(X, R):
        """the coat's outer surface: every skin vertex lifted by its coat height along its (turned) normal."""
        return X + coat[:, None] * ((wgt[:, :, None, None] * R[nb]).sum(1) @ vn[..., None])[..., 0]

    def partners(M):
        idx_, dst = [], []
        for c in range(0, len(hull), 2000):
            d = torch.cdist(hull[c:c + 2000], M)
            m = d.min(1)
            idx_.append(m.indices), dst.append(m.values)
        return torch.cat(idx_), torch.cat(dst)
    for it in range(args.iters + 1):
        X, R = deform(r, t)
        lo = 0.0
        for i in fit_views:
            d, zc, ok = sample(D[i], cams[i], X)
            lo = lo + ((d * zc / cams[i].fx + margin).clamp_min(0) ** 2 * ok).sum()
        lo = lo / len(V)
        j, k = pairs[:, 0], pairs[:, 1]
        lr_ = (((R[j] @ (g[k] - g[j])[..., None])[..., 0] + g[j] + t[j] - g[k] - t[k]) ** 2).sum(-1).mean()
        ls = ((X - V) ** 2).sum(-1).mean()
        loss = lo + args.rigid * lr_ + args.stay * ls
        lp, gap = torch.zeros((), device=dev), None
        if hull is not None:
            M = outer(X, R)
            if it % 20 == 0:
                with torch.no_grad():
                    partner, gap = partners(M)
                    reach = gap < args.pull_reach
                    if it == 0:
                        gap0 = gap.clone()
            d = (hull - M[partner]).norm(dim=-1)
            hub = torch.where(d < args.pull_soft, 0.5 * d * d, args.pull_soft * (d - 0.5 * args.pull_soft))
            lp = (hub * reach).sum() / len(hull)
            loss = loss + args.pull * lp
        if it % 100 == 0 or it == args.iters:
            with torch.no_grad():
                px, _ = outside(X, fit_views)
                print("  %4d  out %.3e  rigid %.3e  stay %.3e  pull %.3e | outside on the fit views %.1f%% | moved: median %.1f mm, most %.1f mm" % (
                    it, float(lo), float(lr_), float(ls), float(lp), 100 * float((px > TOL).float().mean()),
                    1000 * float((X - V).norm(dim=-1).median()), 1000 * float((X - V).norm(dim=-1).max()))
                    + ("" if hull is None else " | hull surface to the coat: median %.1f mm, 90%% %.1f mm, beyond reach %.1f%%" % (
                        1000 * float(d.median()), 1000 * float(torch.quantile(d, 0.9)), 100 * float((~reach).float().mean()))), flush=True)
        if it == args.iters:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        X, R = deform(r, t)
        rep = dict(animal=a, nodes=len(g), spacing_mm=1000 * spacing, args=vars(args), parts={})
        if hull is not None:
            _, gap1 = partners(outer(X, R))
            rep["hull_gap_mm"] = dict(before_median=float(1000 * gap0.median()), before_p90=float(1000 * torch.quantile(gap0, 0.9)),
                                      after_median=float(1000 * gap1.median()), after_p90=float(1000 * torch.quantile(gap1, 0.9)))
            print("  hull surface to the coat's outer surface: median %.1f -> %.1f mm, 90%% %.1f -> %.1f mm" % (
                rep["hull_gap_mm"]["before_median"], rep["hull_gap_mm"]["after_median"], rep["hull_gap_mm"]["before_p90"], rep["hull_gap_mm"]["after_p90"]))
        lab = face_parts(labels, len(Fn))["label"]
        part = np.full(len(Vn), -1)
        for p in range(len(NAMES)):
            part[Fn[lab == p].reshape(-1)] = p
        part = torch.from_numpy(part).to(dev)
        held = [i for i, f in enumerate(is_fit) if not f]
        moved = (X - V0).norm(dim=-1) * 1000
        e = torch.cat([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]])
        stretch = ((X[e[:, 0]] - X[e[:, 1]]).norm(dim=-1) / (V[e[:, 0]] - V[e[:, 1]]).norm(dim=-1).clamp_min(1e-12) - 1).abs()
        rep["edge_stretch"] = dict(median=float(stretch.median()), p99=float(torch.quantile(stretch[torch.randperm(len(stretch), device=dev)[:200000]], 0.99)))
        b_px = {k: outside(V0, v)[0] for k, v in (("fit", fit_views), ("held", held))}
        a_px = {k: outside(X, v) for k, v in (("fit", fit_views), ("held", held))}
        print("  share of the mesh vertices outside an outline, before -> after (fit views | held-out views, not used); how far the part moved")
        for p, nm in [(-2, "whole body")] + list(enumerate(NAMES)):
            sel = torch.ones(len(V), dtype=torch.bool, device=dev) if p == -2 else part == p
            if int(sel.sum()) == 0:
                continue
            row = dict(vertices=int(sel.sum()), moved_mm=float(moved[sel].median()), moved_p95=float(torch.quantile(moved[sel], 0.95)))
            for k in ("fit", "held"):
                row[k + "_before"] = float((b_px[k][sel] > TOL).float().mean())
                row[k + "_after"] = float((a_px[k][0][sel] > TOL).float().mean())
                o = sel & (a_px[k][0] > TOL)
                row[k + "_after_mm"] = float(a_px[k][1][o].median()) if bool(o.any()) else 0.0
            rep["parts"][nm] = row
            print("    %-10s %5.1f%% -> %4.1f%% | %5.1f%% -> %4.1f%% (median %.1f mm out) | moved %.1f mm (median), %.1f mm (95%%)" % (
                nm, 100 * row["fit_before"], 100 * row["fit_after"], 100 * row["held_before"], 100 * row["held_after"], row["held_after_mm"], row["moved_mm"], row["moved_p95"]))
        print("  mesh edges changed length by %.2f%% (median), %.1f%% (99th percentile)" % (100 * rep["edge_stretch"]["median"], 100 * rep["edge_stretch"]["p99"]))
        mesh_path = os.path.abspath(os.path.join(out, "furless.obj"))
        Xn = X.cpu().numpy()
        with open(mesh_path, "w") as fh:
            fh.write("# %s: the case's furless.obj moved inside the fit views' outlines by splat/fusion/register.py\n" % a)
            fh.write("".join("v %.9f %.9f %.9f\n" % tuple(p) for p in Xn))         # 6 decimals collapse tiny faces of dense meshes (panda)
            fh.write("".join("f %d %d %d\n" % tuple(f + 1) for f in Fn))
        if not args.no_groom:
            # every strand turns with the surface under its root and keeps its shape: p' = root' + A (p - root)
            Av = (wgt[:, :, None, None] * R[nb]).sum(1)                              # (V, 3, 3) blended rotation of every vertex
            As = (rb[:, :, None, None] * Av[Ft[rf]]).sum(1)                          # (S, 3, 3)
            root0 = (rb[:, :, None] * V[Ft[rf]]).sum(1)
            root1 = (rb[:, :, None] * X[Ft[rf]]).sum(1)
            new = np.empty_like(S)
            for c in range(0, len(S), 200000):
                p = torch.from_numpy(S[c:c + 200000]).to(dev)
                new[c:c + 200000] = (root1[c:c + 200000, None] + ((p - root0[c:c + 200000, None])[:, :, None, :] * As[c:c + 200000, None]).sum(-1)).cpu().numpy()
            rep["root_gap_mm"] = float(1000 * np.abs(S[:, 0] - root0.cpu().numpy()).max())
            keys = {k: z[k] for k in z.files}
            keys.update(strands=new, mesh_path=np.array(mesh_path), source_groom=np.array(src))
            np.savez(os.path.join(out, "groom.npz"), **keys)
        json.dump(rep, open(os.path.join(out, "register.json"), "w"), indent=1)
        print("%s  (%.0fs)" % (out, time.time() - t0))


if __name__ == "__main__":
    main()
