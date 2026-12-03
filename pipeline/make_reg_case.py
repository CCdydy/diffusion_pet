"""R1: a case directory on the registered body mesh, for a second PatchLocks run (pipeline/groom.sh).

    python pipeline/make_reg_case.py --case <case dir> --mesh <registered furless.obj> --out <new case dir>
                                     [--data <case>/fit_views_ho] [--open-px 2]

Writes:
  furless.obj             the registered mesh (a copy; same vertex and face order as the case's mesh)
  geodesic_patchpack.npz  the case's patch pack with every position (patch_pos, root_pos) recomputed on the new mesh
                          from its (face, barycentric) anchor; mesh_path points to the new mesh and bbox_diag is
                          recomputed. Geodesic distances, radii, adjacency and parts are kept (registration changes
                          edge lengths by about 0.2%).
  views.txt, case.json, patch_region.npz, patch_region_sil.npz, labels.npz   copied when the case has them
  fit_views_open/         data for the silhouette step: cameras, photos and orientation maps link to --data; every
                          mask is opened with a (2k+1) x (2k+1) square, which removes whiskers and single stray hairs
                          (they are not the coat, and an outline drawn around them makes the coat look too thick)
Only reads the case and --data, only writes --out.
"""
import argparse
import os
import shutil

import cv2
import numpy as np


def load_obj(path):
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    f.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--mesh", required=True, help="registered mesh (same topology as the case's furless.obj)")
    ap.add_argument("--data", default=None, help="data dir of the fit views (3d_gaussian_splatting/, images_2/, masks_2/, "
                                                 "orientations_2/); default <case>/fit_views_ho")
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-px", type=int, default=2, help="half width (pixels) of the mask opening; 0 = no fit_views_open")
    a = ap.parse_args()
    data = a.data or os.path.join(a.case, "fit_views_ho")
    os.makedirs(a.out, exist_ok=True)
    V0, F0 = load_obj(os.path.join(a.case, "furless.obj"))
    V1, F1 = load_obj(a.mesh)
    assert V0.shape == V1.shape and np.array_equal(F0, F1), "the registered mesh must have the case mesh's topology"
    mesh = os.path.abspath(os.path.join(a.out, "furless.obj"))
    shutil.copyfile(a.mesh, mesh)

    pk = dict(np.load(os.path.join(a.case, "geodesic_patchpack.npz"), allow_pickle=True))
    for pos, face, bary in (("patch_pos", "patch_face", "patch_bary"), ("root_pos", "root_face", "root_bary")):
        old = (V0[F0[pk[face]]] * pk[bary][:, :, None]).sum(1)
        gap = float(np.abs(old - pk[pos]).max())
        assert gap < 1e-5, "%s cannot be rebuilt from its anchors (off by %.2e)" % (pos, gap)
        new = (V1[F1[pk[face]]] * pk[bary][:, :, None]).sum(1)
        move = 1000 * np.linalg.norm(new - old, axis=1)
        print("%s: rebuilt from the anchors (off by %.1e); moved on the new mesh by median %.1f, max %.1f (scene units / 1000)" % (
            pos, gap, float(np.median(move)), float(move.max())))
        pk[pos] = new.astype(pk[pos].dtype)
    pk["mesh_path"] = np.array(mesh)
    pk["bbox_diag"] = np.array(np.linalg.norm(V1.max(0) - V1.min(0)), dtype=pk["bbox_diag"].dtype)
    pk["source_pack"] = np.array(os.path.abspath(os.path.join(a.case, "geodesic_patchpack.npz")))
    np.savez(os.path.join(a.out, "geodesic_patchpack.npz"), **pk)
    for name in ("views.txt", "case.json", "patch_region.npz", "patch_region_sil.npz", "labels.npz"):
        if os.path.exists(os.path.join(a.case, name)):
            shutil.copyfile(os.path.join(a.case, name), os.path.join(a.out, name))

    if a.open_px > 0:
        od = os.path.join(a.out, "fit_views_open")
        os.makedirs(os.path.join(od, "masks_2", "body"), exist_ok=True)
        for sub in ("3d_gaussian_splatting", "images_2", "orientations_2"):
            src, dst = os.path.abspath(os.path.join(data, sub)), os.path.join(od, sub)
            if os.path.exists(src) and not os.path.lexists(dst):
                os.symlink(src, dst)
        k = np.ones((2 * a.open_px + 1, 2 * a.open_px + 1), np.uint8)
        md = os.path.join(data, "masks_2", "body")
        removed = []
        for nm in sorted(f for f in os.listdir(md) if f.endswith(".png")):
            m = (cv2.imread(os.path.join(md, nm), 0) > 127).astype(np.uint8)
            o = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            removed.append((m.sum() - o.sum()) / max(int(m.sum()), 1))
            cv2.imwrite(os.path.join(od, "masks_2", "body", nm), o * 255)
        print("fit_views_open: %d masks opened with a %dx%d square, %.2f%% of the mask pixels removed on average (whiskers, stray hairs)" % (
            len(removed), 2 * a.open_px + 1, 2 * a.open_px + 1, 100 * float(np.mean(removed))))
    print("->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
