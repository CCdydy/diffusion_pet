"""Per-face body parts of a case's mesh (labels.npz), as the PatchLocks paper's paw measurement made them for
the benchmark animals (identical files for those), for any case:

    python pipeline/labels.py <case dir>

Every face takes the part of the nearest patch centre (patch_region.npz, in the order of geodesic_patchpack.npz);
then the paper's fixes: (1) 'face' pieces below the head become limbs, (2) small islands of limb
labels, or of tail / face / ear labels on a limb, take their neighbours' label, (2b) tail labels running down a
hind leg become 'legs', (3) foot = the lowest third (along up) of every paw component.
Writes <case>/labels.npz (face_label, face_label_pipeline, paws, legs, foot, up, paw_leg_boundary_y, log),
labels.json and labels_overlay.jpg (four fit views).
"""
import argparse
import json
import os
import pickle
from collections import Counter

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

KEEP = {"paws": 4, "legs": 4, "ears": 2}
COL = {"body": (170, 170, 170), "paws": (0, 0, 255), "legs": (0, 140, 255), "face": (255, 80, 0), "ears": (255, 255, 0),
       "tail": (0, 200, 0), "tail_base": (0, 120, 60)}
FOOT_COL = (160, 0, 160)


def load_mesh(path):
    V, F = [], []
    for l in open(path):
        if l.startswith("v "):
            V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in l.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def face_adjacency(F):
    """Pairs of faces that share an edge."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0), 1)
    fid = np.tile(np.arange(len(F)), 3)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k, f = key[o], fid[o]
    same = k[1:] == k[:-1]
    return np.stack([f[:-1][same], f[1:][same]], 1)


def components(sel, adj):
    idx = np.flatnonzero(sel); remap = -np.ones(len(sel), np.int64); remap[idx] = np.arange(len(idx))
    e = adj[sel[adj[:, 0]] & sel[adj[:, 1]]]
    g = coo_matrix((np.ones(len(e)), (remap[e[:, 0]], remap[e[:, 1]])), shape=(len(idx), len(idx)))
    n, cc = connected_components(g, directed=False)
    return idx, cc, n


def fill_from_neighbours(lab, todo, adj):
    lab = lab.copy(); todo = todo.copy()
    nb = [[] for _ in range(len(lab))]
    for i, j in adj:
        nb[i].append(j); nb[j].append(i)
    while todo.any():
        new = {}
        for f in np.flatnonzero(todo):
            c = Counter(lab[j] for j in nb[f] if not todo[j])
            if c:
                new[f] = c.most_common(1)[0][0]
        if not new:
            break
        for f, l in new.items():
            lab[f] = l; todo[f] = False
    return lab


def make(C):
    V, F = load_mesh(os.path.join(C, "furless.obj"))
    reg = np.load(os.path.join(C, "patch_region.npz"), allow_pickle=True)["patch_region"].astype(str)
    cen = np.load(os.path.join(C, "geodesic_patchpack.npz"), allow_pickle=True)["patch_pos"]
    info = json.load(open(os.path.join(C, "case.json"))) if os.path.exists(os.path.join(C, "case.json")) else {}
    up = np.asarray(info.get("up", [0.0, 1.0, 0.0]), np.float64)
    fc = V[F].mean(1); lab0 = reg[cKDTree(cen).query(fc)[1]]
    adj = face_adjacency(F)
    y = fc @ up
    log = []
    lab = lab0.copy()
    e = adj[((lab0[adj[:, 0]] == "paws") & (lab0[adj[:, 1]] == "legs")) | ((lab0[adj[:, 0]] == "legs") & (lab0[adj[:, 1]] == "paws"))]
    yb = float(np.median(y[e.reshape(-1)])) if len(e) else float(np.quantile(y, 0.1))
    # (1) 'face' pieces below the head -> limbs
    idx, cc, n = components(lab == "face", adj)
    if n > 1:
        sz = np.bincount(cc); head = int(np.argmax(sz)); head_min = y[idx[cc == head]].min()
        for k in range(n):
            ff = idx[cc == k]
            if k != head and len(ff) > 50 and y[ff].max() < head_min:
                lab[ff] = np.where(y[ff] < yb, "paws", "legs")
                log.append("face piece of %d faces below the head -> paws %d / legs %d" % (len(ff), int((y[ff] < yb).sum()), int((y[ff] >= yb).sum())))
    # (2) islands
    todo = np.zeros(len(F), bool)
    for L in np.unique(lab):
        idx, cc, n = components(lab == L, adj)
        if n <= 1:
            continue
        sz = np.bincount(cc); order = np.argsort(-sz); keep = order[:KEEP.get(L, 1)]
        thr = 0.25 * sz[keep].min()
        for k in order[KEEP.get(L, 1):]:
            if sz[k] >= thr:
                continue
            ff = idx[cc == k]; inn = np.zeros(len(F), bool); inn[ff] = True
            nbl = Counter(lab[np.where(inn[adj[:, 0]], adj[:, 1], adj[:, 0])[inn[adj[:, 0]] ^ inn[adj[:, 1]]]].tolist())
            maj = nbl.most_common(1)[0][0] if nbl else L
            if L in ("paws", "legs") or (L in ("tail", "tail_base", "face", "ears") and maj in ("paws", "legs")):
                todo[ff] = True
                if sz[k] > 20:
                    log.append("%s island of %d faces (neighbours mostly %s) -> filled from neighbours" % (L, sz[k], maj))
    lab = fill_from_neighbours(lab, todo, adj)
    # (2b) tail labels running down a hind leg -> legs
    e = adj[((lab[adj[:, 0]] == "legs") & (lab[adj[:, 1]] == "body")) | ((lab[adj[:, 0]] == "body") & (lab[adj[:, 1]] == "legs"))]
    if len(e):
        ytop = float(np.median(y[e.reshape(-1)]))
        cand = np.isin(lab, ["tail", "tail_base"]) & (y < ytop)
        idx, cc, n = components(cand, adj)
        limb = np.isin(lab, ["paws", "legs"])
        for k in range(n):
            ff = idx[cc == k]; inn = np.zeros(len(F), bool); inn[ff] = True
            touch = (inn[adj[:, 0]] & limb[adj[:, 1]]) | (inn[adj[:, 1]] & limb[adj[:, 0]])
            if touch.sum() >= 5:
                log.append("%d tail faces on a leg -> legs" % len(ff))
                lab[ff] = "legs"
    # (3) foot: the lowest third of every paw component
    paws = lab == "paws"; foot = np.zeros(len(F), bool)
    idx, cc, n = components(paws, adj)
    comp = []
    for k in range(n):
        ff = idx[cc == k]; y0, y1 = y[ff].min(), y[ff].max()
        foot[ff[y[ff] < y0 + (y1 - y0) / 3]] = True
        comp.append(int(len(ff)))
    legs = lab == "legs"
    np.savez_compressed(os.path.join(C, "labels.npz"), face_label=lab.astype("U16"), face_label_pipeline=lab0.astype("U16"),
                        paws=paws.astype(np.uint8), legs=legs.astype(np.uint8), foot=foot.astype(np.uint8), up=up.astype(np.float32),
                        paw_leg_boundary_y=yb, log=np.array(log))
    stats = {L: int((lab == L).sum()) for L in np.unique(lab)}
    out = dict(faces=int(len(F)), changed_faces=int((lab != lab0).sum()), paw_components=sorted(comp, reverse=True), foot=int(foot.sum()), parts=stats, log=log)
    json.dump(out, open(os.path.join(C, "labels.json"), "w"), indent=1)
    overlay(C, V, F, lab, foot)
    print(json.dumps(out))


def overlay(C, V, F, lab, foot, n_views=4):
    mats = pickle.load(open(os.path.join(C, "all_views", "3d_gaussian_splatting", "GS_", "cameras", "30000_matrices.pkl"), "rb"))
    fit = json.load(open(os.path.join(C, "splits.json")))["fit"]
    views = [fit[int(i)] for i in np.linspace(0, min(len(fit), 12) - 1, n_views)]
    H, W = cv2.imread(os.path.join(C, "all_views", "images_2", views[0] + ".png")).shape[:2]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    tiles = []
    for v in views:
        M = np.asarray(mats[v], np.float64)
        c = np.c_[V, np.ones(len(V))] @ M
        uv = np.stack([(c[:, 0] / c[:, 3] + 1) * 0.5 * W, (1 - c[:, 1] / c[:, 3]) * 0.5 * H], 1)
        T = uv[F].round().astype(np.int32); dep = c[:, 3][F].mean(1)
        P = M.T; A3 = np.array([P[0], P[1], P[3]]); cam = -np.linalg.solve(A3[:, :3], A3[:, 3])
        L = cam - V[F].mean(1); L /= np.linalg.norm(L, axis=1, keepdims=True); sh = np.abs((fn * L).sum(1))
        img = np.full((H, W, 3), 255, np.uint8)
        for f in np.argsort(-dep):
            col = np.array(FOOT_COL if foot[f] else COL.get(lab[f], (0, 0, 0)), float) * (0.45 + 0.55 * sh[f])
            cv2.fillConvexPoly(img, T[f], tuple(int(x) for x in col))
        cv2.putText(img, v, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        tiles.append(img)
    cv2.imwrite(os.path.join(C, "labels_overlay.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    make(os.path.abspath(ap.parse_args().case))


if __name__ == "__main__":
    main()
