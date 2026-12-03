"""Compare a case built by prepare_neuralfur.sh with a reference case, file by file:

    python pipeline/prepare/compare_case.py <new case> <reference case> [--ref_regions <npz>] [--ref_regions_sil <npz>]
        [--ref_labels <npz>] [--json <out.json>]

Cameras (every split's .pkl): same views, max |difference|, dtype. Images and masks: same bytes, or else the max
pixel difference. Orientation maps: angle PNGs pixel by pixel, confidence .npy max |difference|. Patch pack: every
array except the two path strings. Also furless.obj, splits.json, views.txt, the tangent field, the part labels
and labels.npz (per-face parts; the reference may be a labels file of its own). Prints one line per item.
"""
import argparse
import hashlib
import json
import os
import pickle

import cv2
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def same_bytes(a, b):
    return os.path.getsize(a) == os.path.getsize(b) and sha(a) == sha(b)


def cmp_arrays(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return "shape %s vs %s" % (x.shape, y.shape)
    if x.dtype.kind in "USO" or y.dtype.kind in "USO":
        return "same" if np.array_equal(x.astype(str), y.astype(str)) else "%d of %d differ" % (int((x.astype(str) != y.astype(str)).sum()), x.size)
    if np.array_equal(x, y):
        return "same" + ("" if x.dtype == y.dtype else " values (dtype %s vs %s)" % (x.dtype, y.dtype))
    return "max |diff| %.3g (dtype %s vs %s)" % (float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()), x.dtype, y.dtype)


def cmp_views(new, ref, sub):
    out = {}
    pn, pr = [os.path.join(c, sub, "3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl") for c in (new, ref)]
    if os.path.exists(pn) and os.path.exists(pr):
        mn, mr = pickle.load(open(pn, "rb")), pickle.load(open(pr, "rb"))
        if set(mn) != set(mr):
            out["cameras"] = "views %s vs %s" % (sorted(mn), sorted(mr))
        else:
            d = max(float(np.abs(np.asarray(mn[v], np.float64) - np.asarray(mr[v], np.float64)).max()) for v in mn)
            dt = {str(np.asarray(mn[v]).dtype) for v in mn}, {str(np.asarray(mr[v]).dtype) for v in mr}
            out["cameras"] = ("same values" if d == 0 else "max |diff| %.3g" % d) + ", %d views" % len(mn) + \
                ("" if dt[0] == dt[1] else ", dtype %s vs %s" % (sorted(dt[0]), sorted(dt[1])))
    for kind in ["images_2", "masks_2/body", "masks_2/hair", "orientations_2/angles", "orientations_2/vars"]:
        dn, dr = os.path.join(new, sub, kind), os.path.join(ref, sub, kind)
        if not (os.path.isdir(dn) and os.path.isdir(dr)):
            continue
        fn, fr = sorted(os.listdir(dn)), sorted(os.listdir(dr))
        if fn != fr:
            out[kind] = "files differ: %d vs %d" % (len(fn), len(fr))
            continue
        nbytes, worst = 0, 0.0
        for f in fn:
            a, b = os.path.join(dn, f), os.path.join(dr, f)
            if same_bytes(a, b):
                nbytes += 1
                continue
            if f.endswith(".npy"):
                worst = max(worst, float(np.abs(np.load(a).astype(np.float64) - np.load(b).astype(np.float64)).max()))
            else:
                x, y = cv2.imread(a, cv2.IMREAD_UNCHANGED), cv2.imread(b, cv2.IMREAD_UNCHANGED)
                worst = max(worst, float(np.abs(x.astype(np.int32) - y.astype(np.int32)).max()) if x.shape == y.shape else np.inf)
        out[kind] = "%d files: %d same bytes" % (len(fn), nbytes) + ("" if nbytes == len(fn) else
                                                                      ", others max |diff| %g" % worst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--ref_regions")
    ap.add_argument("--ref_regions_sil")
    ap.add_argument("--ref_labels")
    ap.add_argument("--json")
    a = ap.parse_args()
    new, ref = os.path.abspath(a.new), os.path.abspath(a.ref)
    res = {}
    res["furless.obj"] = "same bytes" if same_bytes(os.path.join(new, "furless.obj"), os.path.realpath(os.path.join(ref, "furless.obj"))) else "differ"
    for f in ["splits.json", "views.txt"]:
        p, q = os.path.join(new, f), os.path.join(ref, f)
        if os.path.exists(q):
            res[f] = "same content" if (json.load(open(p)) == json.load(open(q)) if f.endswith(".json") else open(p).read() == open(q).read()) else "differ"
    for f in ["tangent_field_xaxis.npz", "geodesic_patchpack.npz"]:
        zn, zr = np.load(os.path.join(new, f)), np.load(os.path.realpath(os.path.join(ref, f)))
        keys = [k for k in zr.files if k not in ("mesh_path", "annotation_path")]
        diffs = {k: cmp_arrays(zn[k], zr[k]) for k in keys if k in zn.files}
        bad = {k: v for k, v in diffs.items() if not v.startswith("same")}
        missing = sorted(set(keys) - set(zn.files))
        res[f] = ("all %d arrays same" % len(diffs) if not bad and not missing else "differ: %s missing %s" % (bad, missing)) + \
            (", %d patches" % len(zn["patch_pos"]) if "patch_pos" in zn.files else "")
    for sub in ["all_views", "fit_views", "development_views", "reserved_diagnostic_views", "all_views_ho", "fit_views_ho"]:
        if os.path.isdir(os.path.join(ref, sub)):
            for k, v in cmp_views(new, ref, sub).items():
                res["%s/%s" % (sub, k)] = v
    for key, rp, nf in [("patch_region", a.ref_regions, "patch_region.npz"), ("patch_region_sil", a.ref_regions_sil, "patch_region_sil.npz")]:
        if rp:
            res[key] = cmp_arrays(np.load(os.path.join(new, nf))["patch_region"].astype(str), np.load(rp)["patch_region"].astype(str))
    if a.ref_labels:
        zn, zr = np.load(os.path.join(new, "labels.npz")), np.load(a.ref_labels)
        for k in ["face_label_pipeline", "face_label", "paws", "legs", "foot"]:
            r = cmp_arrays(zn[k], zr[k])
            res["labels/" + k] = r
    w = max(len(k) for k in res)
    for k, v in res.items():
        print("%-*s  %s" % (w, k, v))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
