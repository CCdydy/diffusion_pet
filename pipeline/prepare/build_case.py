"""Assemble a NeuralFur case directory: the layout pipeline/groom.sh (B1), R1 and the 3DGS fit read. Port of the
benchmark preparation used for the paper's five animals, plus the hair-orientation copies, case.json, the part
labels and labels.npz.

    python pipeline/prepare/build_case.py --animal fox --release <NeuralFur results dir> --source <views dir> \
        --pack <geodesic_patchpack.npz> --out <case dir> [--flip_y] [--surfpack] [--patchlocks <checkout>]

<views dir> holds images_2/, masks_2/{body,hair}/, orientations_2/ and 3d_gaussian_splatting/GS_/cameras/
30000_matrices.pkl (mesh -> clip row matrices, clip = [x y z 1] @ M, pixel y down), as written by
import_artemis_dfa.py + _nf_rebake_matrices.py, or NeuralFur's processed panda views (--flip_y: their matrices give
NDC y pointing down; right-multiplying by diag(1, -1, 1, 1) fixes it, as in the reference panda case).

Writes into <case dir>:
  furless.obj                      copy of the release mesh (furless_reshaped.obj; furless.obj for the panda)
  all_views/ fit_views/ development_views/ reserved_diagnostic_views/
                                   images_2, masks_2/{body,hair} (links to the views dir), orientations_2 (structure
                                   tensor, sigma 4, inside the hair mask), cameras (.pkl, .npz)
  fit_views_ho/ all_views_ho/      same, orientation maps from pipeline/hair_orient.py (pipeline/make_root.py)
  splits.json, views.txt           fit = every third view from 0000, development = from 0001, reserved = from 0002
  tangent_field_xaxis.npz          constant +x face flow (no NeuralFur flow is used)
  geodesic_patchpack.npz           the pack, mesh_path pointing at this furless.obj
  case.json                        name, source, strand_radius, register_outline, ARTEMIS frame
  patch_region.npz                 part of every patch, in pack order (data/neuralfur/<animal>_patch_region.npz)
  patch_region_sil.npz             whiteTiger only: labels used by the silhouette step (a whole front leg was 'face')
  labels.npz, labels.json, labels_overlay.jpg   per-face parts (pipeline/labels.py)
  manifest.json                    checks per view, file hashes, warnings
  surfpack/                        optional (--surfpack): surface patch dataset of the fit views (not read by B1,
                                   R1 or the 3DGS fit, which build their own)
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from animals import ANIMALS, SPLITS  # noqa: E402

CAM = Path("3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl")
VIEWS = ["%04d" % i for i in range(36)]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def link(source, dest, case):
    """Symlink dest -> source (relative when source lies inside the case, so the case can be moved)."""
    source = Path(source).resolve(strict=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        if dest.resolve() == source:
            return
        raise RuntimeError("conflicting link: %s" % dest)
    if dest.exists():
        raise RuntimeError("refusing to replace existing file: %s" % dest)
    inside = str(source).startswith(str(case.resolve()) + os.sep)
    dest.symlink_to(os.path.relpath(source, dest.parent.resolve()) if inside else source)


def relativize_links(top, case):
    """make_root.py writes absolute links; turn the ones pointing into the case into relative links."""
    croot = str(case.resolve()) + os.sep
    for p in Path(top).iterdir():
        if p.is_symlink():
            t = Path(os.readlink(p))
            if t.is_absolute() and str(t).startswith(croot):
                p.unlink()
                p.symlink_to(os.path.relpath(t, p.parent.resolve()))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_obj(path):
    V, F = [], []
    for l in open(path):
        if l.startswith("v "):
            V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in l.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def run(argv, log, cwd):
    with open(log, "w") as f:
        subprocess.run([sys.executable, *map(str, argv)], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)


def regions_for_pack(data_file, pack_pos):
    """Part labels in the order of this pack: the shipped labels when the pack is the paper's (same patch centres),
    otherwise each patch takes the label of the nearest shipped patch centre."""
    z = np.load(data_file, allow_pickle=False)
    reg = z["patch_region"].astype(str)
    ref_pos = z["patch_pos"] if "patch_pos" in z.files else None
    if ref_pos is None or (ref_pos.shape == pack_pos.shape and np.array_equal(ref_pos, pack_pos)):
        if len(reg) != len(pack_pos):
            raise SystemExit("%s has %d labels, the pack %d patches" % (data_file, len(reg), len(pack_pos)))
        return reg, "copied (pack identical to the paper's)"
    d, i = cKDTree(ref_pos).query(pack_pos)
    return reg[i], "transferred by nearest patch centre (pack differs from the paper's; max distance %.4g)" % d.max()


def prepare(a):
    cfg = ANIMALS[a.animal]
    case = Path(a.out).resolve()
    case.mkdir(parents=True, exist_ok=True)
    source = Path(a.source).resolve(strict=True)
    pl = Path(a.patchlocks).resolve()
    importer = load_module(pl / "patchlocks/deploy/import_artemis_dfa.py", "import_artemis_dfa")

    with open(source / CAM, "rb") as f:
        mats = pickle.load(f)          # the panda's file holds torch tensors (needs torch installed)
    assert set(mats) == set(VIEWS), "camera keys of %s" % (source / CAM)
    if a.flip_y:
        flip = np.diag([1.0, -1.0, 1.0, 1.0])
        mats = {v: np.asarray(mats[v], np.float32) @ flip for v in VIEWS}      # float64, as the reference panda case
    else:
        mats = {v: np.asarray(mats[v], np.float32) for v in VIEWS}

    meshpath = Path(a.release) / cfg["release"] / cfg["mesh"]
    if not (case / "furless.obj").exists() or sha(case / "furless.obj") != sha(meshpath):
        shutil.copyfile(meshpath, case / "furless.obj")
    V, F = load_obj(case / "furless.obj")
    assert np.isfinite(V).all() and np.all((F >= 0) & (F < len(V)))
    points = V[np.linspace(0, len(V) - 1, min(8192, len(V)), dtype=int)]
    homo = np.c_[points, np.ones(len(points))]

    rows, inventory = [], []
    for vid in VIEWS:
        rgb = cv2.imread(str(source / ("images_2/%s.png" % vid)), cv2.IMREAD_COLOR)
        assert rgb is not None, (vid, "rgb")
        h, w = rgb.shape[:2]
        masks = {}
        for name in ["body", "hair"]:
            mask = cv2.imread(str(source / ("masks_2/%s/%s.png" % (name, vid))), 0)
            assert mask is not None and mask.shape == (h, w) and 0 < np.count_nonzero(mask) < h * w, (vid, name)
            masks[name] = mask
        M = np.asarray(mats[vid], dtype=np.float64)
        assert M.shape == (4, 4) and np.isfinite(M).all() and np.linalg.matrix_rank(M) == 4
        A = M[:, [0, 1, 3]].T
        C = -np.linalg.solve(A[:, :3], A[:, 3])
        clip = homo @ M
        positive = clip[:, 3] > 1e-6
        ndc = clip[:, :2] / np.where(positive, clip[:, 3], 1)[:, None]
        xy = np.c_[(ndc[:, 0] + 1) * w / 2, (1 - ndc[:, 1]) * h / 2]
        inbound = positive & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        ij = xy[inbound].astype(int)
        inside = float((masks["body"][ij[:, 1], ij[:, 0]] > 0).mean()) if len(ij) else 0.0
        assert positive.mean() > 0.99, (vid, "mesh behind the camera")
        # orientation maps of the benchmark: structure tensor, sigma 4, confidence inside the hair mask
        angle, conf = importer.orientation_from_image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), masks["hair"], 4.0)
        for rel, arr in [("orientations_2/angles/%s.png" % vid, angle), ("orientations_2/vars/%s.npy" % vid, conf)]:
            dst = case / "all_views" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix == ".png":
                assert cv2.imwrite(str(dst), arr)
            else:
                np.save(dst, arr)
        for rel in ["images_2/%s.png" % vid, "masks_2/body/%s.png" % vid, "masks_2/hair/%s.png" % vid]:
            link(source / rel, case / "all_views" / rel, case)
        split = next(k for k, v in SPLITS.items() if vid in v)
        for rel in ["images_2/%s.png" % vid, "masks_2/body/%s.png" % vid, "masks_2/hair/%s.png" % vid,
                    "orientations_2/angles/%s.png" % vid, "orientations_2/vars/%s.npy" % vid]:
            path = case / "all_views" / rel
            inventory.append({"view": vid, "path": str(path.relative_to(case)), "bytes": path.stat().st_size, "sha256": sha(path)})
            link(path, case / ("%s_views" % split) / rel, case)
        rows.append({"view": vid, "width": w, "height": h, "camera_center": C.tolist(),
                     "matrix_condition": float(np.linalg.cond(M)), "positive_depth_fraction": float(positive.mean()),
                     "in_frame_fraction": float(inbound.mean()), "projected_body_vertex_inside_mask_fraction": inside,
                     "body_pixels": int(np.count_nonzero(masks["body"])), "hair_pixels": int(np.count_nonzero(masks["hair"]))})
    for split, ids in {"all": VIEWS, **SPLITS}.items():
        dest = case / ("%s_views" % split) / CAM
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            pickle.dump({v: mats[v] for v in ids}, f)
        np.savez(dest.with_suffix(".npz"), view_ids=np.asarray(ids), matrices=np.stack([mats[v] for v in ids]),
                 convention=np.asarray("row homogeneous mesh coordinate @ M; NDC x/y; pixel y down; w positive"))
    write_json(case / "splits.json", SPLITS)
    (case / "views.txt").write_text(",".join(SPLITS["fit"]) + "\n")
    field = case / "tangent_field_xaxis.npz"
    np.savez(field, face_flow=np.tile(np.array([1, 0, 0], np.float32), (len(F), 1)),
             note=np.asarray("constant world +x; no reconstructed NeuralFur flow"))
    with np.load(a.pack, allow_pickle=False) as z:
        geo = {k: z[k] for k in z.files}
    geo["mesh_path"] = np.asarray(str(case / "furless.obj"))
    geo["annotation_path"] = np.asarray("")
    assert len(geo["grow_face"]) == len(F) and np.all((geo["patch_face"] >= 0) & (geo["patch_face"] < len(F))), \
        "the patch pack was not built on this mesh"
    np.savez(case / "geodesic_patchpack.npz", **geo)

    surface = None
    if a.surfpack:
        run([pl / "patchlocks/deploy/neuralfur_export_surface_patch_dataset.py", "--pack", case / "geodesic_patchpack.npz",
             "--data_dir", case / "fit_views", "--field_pack", field, "--views", ",".join(SPLITS["fit"]),
             "--out", case / "surfpack"], case / "export.log", pl)
        pack = case / "surfpack/surface_patch_dataset.npz"
        run([pl / "patchlocks/deploy/add_v13_pose_features.py", "--pack", pack], case / "pose.log", pl)
        with np.load(pack, allow_pickle=False) as z:
            assert z["view_ids"].tolist() == SPLITS["fit"]
            surface = {"patches": len(z["centers"]), "H": int(z["H"]), "sha256": sha(pack)}

    # hair-orientation copies (orientation maps that ignore stripe and colour edges); the rest links back
    for d in ["fit_views", "all_views"]:
        subprocess.run([sys.executable, str(REPO / "pipeline/make_root.py"), str(case / d), str(case / (d + "_ho"))], check=True)
        relativize_links(case / (d + "_ho"), case)

    art = cfg["artemis"]
    info = {"name": a.animal, "source": "neuralfur", "strand_radius": cfg["strand_radius"],
            "register_outline": cfg["register_outline"],
            "artemis": {"animal": art["animal"], "motion": art["motion"], "frame": art["frame"]}}
    write_json(case / "case.json", info)
    data = REPO / "data/neuralfur"
    reg, how = regions_for_pack(data / ("%s_patch_region.npz" % a.animal), geo["patch_pos"])
    np.savez(case / "patch_region.npz", patch_region=reg)
    notes = ["patch_region: " + how]
    sil = data / ("%s_patch_region_sil.npz" % a.animal)
    if sil.exists():
        reg_sil, how_sil = regions_for_pack(sil, geo["patch_pos"])
        np.savez(case / "patch_region_sil.npz", patch_region=reg_sil)
        notes.append("patch_region_sil: " + how_sil)
    run([REPO / "pipeline/labels.py", case], case / "labels.log", REPO)

    warnings = ["The release mesh is reconstructed from the same multi-view renders: conditional fur modelling, "
                "not a held-out reconstruction test.",
                "Body/hair masks are the ARTEMIS alpha (>= 8) and include eyes, nose and pads; no bald mask.",
                "Structure-tensor orientations are 2D axial estimates, not strand ground truth."]
    if a.animal == "beagle":
        warnings.append("DFA img/s1/210, the frame NeuralFur names (img/s1_24fps/210 is s1 frame 350, another pose).")
    write_json(case / "manifest.json", {
        "animal": a.animal, "artemis": info["artemis"], "release_mesh": "%s/%s" % (cfg["release"], cfg["mesh"]),
        "mesh_sha256": sha(meshpath), "mesh_vertices": len(V), "mesh_faces": len(F), "patches": int(len(geo["patch_pos"])),
        "cameras_flipped_y": bool(a.flip_y), "splits": SPLITS, "surface_pack": surface, "notes": notes,
        "views": rows, "files": inventory, "warnings": warnings})
    print("%s: case ready at %s (%d views, %d patches; %s)" % (a.animal, case, len(rows), len(geo["patch_pos"]), "; ".join(notes)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", required=True, choices=list(ANIMALS))
    ap.add_argument("--release", required=True, help="NeuralFur results dir (beagle_dog/, cat/, fox/, panda/, whiteTiger/)")
    ap.add_argument("--source", required=True, help="views dir: images_2, masks_2, orientations_2, cameras")
    ap.add_argument("--pack", required=True, help="geodesic_patchpack.npz built on the release mesh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip_y", action="store_true", help="right-multiply the cameras by diag(1,-1,1,1) (NeuralFur's panda views)")
    ap.add_argument("--surfpack", action="store_true")
    ap.add_argument("--patchlocks", default=str(REPO), help="PatchLocks checkout (default: this repo root, the overlay)")
    a = ap.parse_args()
    cv2.setNumThreads(4)
    prepare(a)


if __name__ == "__main__":
    main()
