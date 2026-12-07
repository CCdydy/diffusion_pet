"""Patch pictures for the showcase: what PatchLocks' diffusion step sees and what it grows, for a few surface patches
(numpy + OpenCV only; either environment).

    python showcase/patch_views.py --run <run dir of pipeline/run.sh> --view 0006 --out <dir> [--n 6] [--size 256]

For n patches that the given fit view shows well, spread over the body, writes into --out:
  patch_<k>_photo.png    the diffusion step's input: the box around the patch in its selected fit view (x 1.2)
  patch_<k>_strands.png  the strands of the final groom rooted in that patch, from the same view and crop as _photo
                         (RGBA, transparent page; tips lighter than roots)
  patch_<k>_oblique.png  the same strands seen obliquely from above the patch
  patches.json           per patch: id, body part, centre in the view's pixels (full photo size), selected view, strands
Reads only.
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np
from scipy.linalg import rq
from scipy.spatial import cKDTree


def camera(M, W, H):
    """K, R, t (OpenCV) of a stored 4x4 world->clip matrix (row-vector convention, NDC y up)."""
    A = np.asarray(M, dtype=np.float64).T
    P = np.stack([0.5 * W * (A[0] + A[3]), 0.5 * H * (A[3] - A[1]), A[3]])
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    t = np.linalg.solve(K, P[:, 3])
    return K / K[2, 2], R, t


def project(X, K, R, t):
    pc = X @ R.T + t
    return pc[..., :2] / pc[..., 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], pc[..., 2]


def draw_strands(pts, frame, centre, half, size, tilt=0.6, ss=3):
    """Strands (n, P, 3) in an oblique view of the patch: x along T, screen up along B tilted towards N by `tilt` rad."""
    T, B, N = frame
    d = pts - centre
    x, y, z = d @ T, d @ B, d @ N
    up = y * np.cos(tilt) + z * np.sin(tilt)
    depth = -y * np.sin(tilt) + z * np.cos(tilt)                         # larger = nearer the viewer
    S = size * ss
    sc = 0.5 * S / (1.35 * half)
    u = 0.5 * S + x * sc
    v = 0.62 * S - up * sc
    img = np.zeros((S, S, 4), np.float32)
    order = np.argsort(depth.mean(1))                                   # far strands first
    P = pts.shape[1]
    for i in order:
        poly = np.stack([u[i], v[i]], -1)
        for j in range(P - 1):
            f = (j + 0.5) / (P - 1)
            g = 0.35 + 0.65 * f ** 0.8                                   # roots darker than tips
            col = (200 * g, 214 * g, 226 * g, 255)
            cv2.line(img, tuple(np.round(poly[j] * 4).astype(int)), tuple(np.round(poly[j + 1] * 4).astype(int)), col, max(1, ss // 2 + 1), cv2.LINE_AA, shift=2)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_in_view(pts, K, R, t, M, size, ss=3):
    """Strands (n, P, 3) as the selected view sees them, in the frame of the crop (affine M of the photo's pixels)."""
    q, z = project(pts, K, R, t)
    q = q * M[0, 0] + M[:, 2]
    S = size * ss
    q = q * ss
    img = np.zeros((S, S, 4), np.float32)
    P = pts.shape[1]
    for i in np.argsort(-z.mean(1)):                                    # far strands first
        for j in range(P - 1):
            f = (j + 0.5) / (P - 1)
            g = 0.35 + 0.65 * f ** 0.8                                   # roots darker than tips
            cv2.line(img, tuple(np.round(q[i, j] * 4).astype(int)), tuple(np.round(q[i, j + 1] * 4).astype(int)),
                     (200 * g, 214 * g, 226 * g, 255), max(1, ss // 2 + 1), cv2.LINE_AA, shift=2)
    return np.clip(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--view", required=True, help="fit view the patches should be well seen in")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max-strands", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sp = np.load(os.path.join(a.run, "groom", "surfpack", "surface_patch_dataset.npz"), allow_pickle=True)
    pr = np.load(os.path.join(a.run, "groom", "prop", "v17_surfpack_proposals.npz"), allow_pickle=True)
    pk = np.load(os.path.join(a.run, "case", "geodesic_patchpack.npz"), allow_pickle=True)
    data = str(sp["data_dir"])
    views = [str(v) for v in sp["view_ids"]]
    mats = pickle.load(open(os.path.join(data, "3d_gaussian_splatting", "GS_", "cameras", "30000_matrices.pkl"), "rb"))
    photos = {}

    def photo(v):
        if v not in photos:
            photos[v] = cv2.imread(os.path.join(data, "images_2", v + ".png"), cv2.IMREAD_UNCHANGED)[..., :3]
        return photos[v]

    H0, W0 = photo(a.view).shape[:2]
    K, R, t = camera(mats[a.view], W0, H0)
    centres = sp["centers"].astype(np.float64)
    Tt, Bb, Nn = sp["Tt"].astype(np.float64), sp["Bb"].astype(np.float64), sp["Nn"].astype(np.float64)
    vi = views.index(a.view)
    foot = sp["foot_px"][:, vi]
    uv, z = project(centres, K, R, t)
    cam_pos = -R.T @ t
    facing = ((cam_pos[None] - centres) * Nn).sum(-1) / np.linalg.norm(cam_pos[None] - centres, axis=-1)
    ok = (foot > 0.6 * np.percentile(foot[foot > 0], 75)) & (facing > 0.55)
    region = [str(x) for x in np.load(os.path.join(a.run, "case", "patch_region.npz"), allow_pickle=True)["patch_region"]]
    # spread: farthest-point picks among the well-seen patches, starting at the best-facing one on the body
    cand = np.nonzero(ok)[0]
    first = cand[np.argmax(facing[cand] * (np.array([region[i] for i in cand]) == "body"))]
    pick = [first]
    dmin = np.linalg.norm(centres[cand] - centres[first], axis=1)
    while len(pick) < a.n and dmin.max() > 0:
        j = cand[int(np.argmax(dmin))]
        pick.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(centres[cand] - centres[j], axis=1))
    pick.sort(key=lambda i: uv[i, 0])                                   # left to right on the picture

    g = np.load(os.path.join(a.run, "groom", "groom_final.npz"))
    strands = g["strands"]
    roots = strands[:, 0].astype(np.float64)
    tree = cKDTree(roots)
    half = 0.5 * float(sp["psize"])
    rng = np.random.default_rng(0)
    surf, valid = sp["surf"], sp["valid"]
    selv = pr["patch_selected_view"]
    meta = []
    for k, i in enumerate(pick):
        # what the diffusion step was given: the box around the patch's footprint in its selected view, x 1.2
        v = views[int(selv[i])]
        Kv, Rv, tv = camera(mats[v], W0, H0)
        q, _ = project(surf[i][valid[i] > 0.5].astype(np.float64), Kv, Rv, tv)
        lo, hi = q.min(0), q.max(0)
        c, r = 0.5 * (lo + hi), 0.6 * float((hi - lo).max())
        M = np.array([[a.size / (2 * r), 0, a.size / 2 - c[0] * a.size / (2 * r)], [0, a.size / (2 * r), a.size / 2 - c[1] * a.size / (2 * r)]])
        crop = cv2.warpAffine(photo(v), M, (a.size, a.size), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        cv2.imwrite(os.path.join(a.out, "patch_%d_photo.png" % k), crop)
        # strands rooted in the patch's square
        near = np.array(tree.query_ball_point(centres[i], half * 1.5), dtype=np.int64)
        d = roots[near] - centres[i]
        inside = (np.abs(d @ Tt[i]) < half) & (np.abs(d @ Bb[i]) < half)
        near = near[inside]
        if len(near) > a.max_strands:
            near = rng.choice(near, a.max_strands, replace=False)
        img = draw_strands(strands[near].astype(np.float64), (Tt[i], Bb[i], Nn[i]), centres[i], half, a.size)
        cv2.imwrite(os.path.join(a.out, "patch_%d_oblique.png" % k), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
        img = draw_in_view(strands[near].astype(np.float64), Kv, Rv, tv, M, a.size)
        cv2.imwrite(os.path.join(a.out, "patch_%d_strands.png" % k), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
        meta.append(dict(k=k, patch=int(i), part=region[i], xy=[float(uv[i, 0]), float(uv[i, 1])], selected_view=v,
                         strands=int(inside.sum())))
        print(meta[-1], flush=True)
    json.dump(dict(view=a.view, size=[W0, H0], patches=meta, n_patches=len(centres), n_strands=len(strands)),
              open(os.path.join(a.out, "patches.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
