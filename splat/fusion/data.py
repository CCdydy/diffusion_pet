"""Read a case (photos, masks, cameras of one animal in the NeuralFur layout) and a groom file.

A case directory holds:
  all_views/images_2/<view>.png, all_views/masks_2/body/<view>.png       every view, fit and held-out
  all_views/3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl         {view: 4x4 world->clip matrix}
  all_views_ho/orientations_2/{angles,vars}/<view>                         fur direction maps (optional)
  splits.json   {"fit": [...], "held": [...]}   ("held" optional: then every other camera is held out)
  furless.obj, labels.npz (per-face body parts, see parts.py), case.json (name, unit; optional)
The benchmark cases of PatchLocks already have this layout; pipeline/prepare/ builds it from the NeuralFur release.
Everything is read-only. Cameras come as 4x4 world->clip matrices in the row-vector convention
of 3DGS (clip = [x y z 1] @ M); they are decomposed into the pinhole Camera of this renderer
(x right, y down, z forward, continuous pixel coordinates with pixel centres at +0.5).
"""
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from scipy.linalg import rq

from spaghetti.project import Camera

def case_info(root):
    """case.json of a case directory (name, unit_m, source ...); {} if there is none."""
    p = os.path.join(root, "case.json")
    info = json.load(open(p)) if os.path.exists(p) else {}
    info.setdefault("name", os.path.basename(os.path.normpath(root)))
    return info


def pixel_matrix(M, W, H, flip_y=True):
    """3x4 matrix P with [u w, v w, w] = P @ [X, 1], u/v continuous pixel coordinates.
    flip_y: the stored matrices have NDC y pointing up (OpenGL / nvdiffrast), image rows run down."""
    A = np.asarray(M, dtype=np.float64).T                # column convention: clip = A @ X
    row_v = 0.5 * H * (A[3] - A[1]) if flip_y else 0.5 * H * (A[1] + A[3])
    return np.stack([0.5 * W * (A[0] + A[3]), row_v, A[3]])


def decompose(P):
    """P = s K [R | t] with K upper triangular, positive diagonal, K[2, 2] = 1."""
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    t = np.linalg.solve(K, P[:, 3])                      # P is homogeneous: rescaling K leaves [R | t] alone
    return K / K[2, 2], R, t


def camera_from_matrix(M, W, H, device, flip_y=True):
    K, R, t = decompose(pixel_matrix(M, W, H, flip_y))
    assert abs(K[0, 1]) < 1e-3 * K[0, 0], "skewed camera: %r" % K
    return Camera(R=torch.tensor(R, dtype=torch.float32, device=device), t=torch.tensor(t, dtype=torch.float32, device=device),
                  fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), W=W, H=H), float(np.linalg.det(R))


def load_case(root, device, views=None, flip_y=True, keep_page=False):
    """Returns dict(names, cams, images uint8 (n, H, W, 3), masks bool (n, H, W), splits, root).
    views: None = the fit and held-out views of splits.json ("held" missing: every camera); "fit" = the fit views only.
    keep_page: leave photos that are not on a white page as they are (default: paint the page white)."""
    root = os.path.abspath(root)
    mats = pickle.load(open(os.path.join(root, "all_views", "3d_gaussian_splatting", "GS_", "cameras", "30000_matrices.pkl"), "rb"))
    splits = json.load(open(os.path.join(root, "splits.json")))
    if views is None:
        names = sorted(set(splits["fit"]) | set(splits["held"])) if "held" in splits else sorted(mats)
    elif views == "fit":
        names = list(splits["fit"])
    else:
        names = list(views)
    rd = lambda p: cv2.imread(p, cv2.IMREAD_UNCHANGED)
    with ThreadPoolExecutor(12) as ex:
        imgs = list(ex.map(rd, [os.path.join(root, "all_views", "images_2", n + ".png") for n in names]))
        msks = list(ex.map(rd, [os.path.join(root, "all_views", "masks_2", "body", n + ".png") for n in names]))
    H, W = imgs[0].shape[:2]
    cams, dets = zip(*[camera_from_matrix(mats[n], W, H, device, flip_y) for n in names])
    images = torch.from_numpy(np.stack([cv2.cvtColor(i[..., :3], cv2.COLOR_BGR2RGB) for i in imgs])).to(device)
    masks = torch.from_numpy(np.stack(msks) > 127).to(device)
    if not keep_page and float(images[0][~masks[0]].float().median()) < 250:   # photos not on a white page (synthetic renders on grey):
        images[~masks] = 255                                        # put them on the white page everything here assumes
    return dict(names=names, cams=list(cams), images=images, masks=masks, splits=splits, dets=dets, root=root)


def load_groom(path):
    """strands (S, P, 3), root_face (S,), root_bary (S, 3), radius (S,). The file's mesh path is returned as stored."""
    z = np.load(path)
    return dict(strands=z["strands"], root_face=z["root_face"], root_bary=z["root_bary"], radius=z["radius"], mesh_path=str(z["mesh_path"]))


def load_obj(path):
    """Vertices (V, 3) float32 and triangles (F, 3) int64 of a triangle mesh."""
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    f.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.int64)


def load_directions(root, names, device, sub="all_views_ho"):
    """The photos' fur direction maps for the given views: cos and sin of twice the angle (image
    coordinates, y down; stored as 0..179 for 0..pi) and the confidence. (n, H, W) each."""
    if not os.path.isdir(os.path.join(root, sub)):                  # some cases keep the fit views' maps apart
        sub = "fit_views_ho"
    ang = np.stack([cv2.imread(os.path.join(root, sub, "orientations_2", "angles", n + ".png"), 0) for n in names]).astype(np.float32) * (np.pi / 179)
    conf = np.stack([np.load(os.path.join(root, sub, "orientations_2", "vars", n + ".npy")) for n in names]).astype(np.float32)
    ang = torch.from_numpy(ang).to(device)
    return torch.cos(2 * ang), torch.sin(2 * ang), torch.from_numpy(conf).to(device)
