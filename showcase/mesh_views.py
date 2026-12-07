"""Mesh pictures for the showcase: the body mesh as clay or coloured by a per-vertex quantity, drawn from a case's
own cameras, so that they line up with the photos and with the strand renders (PatchLocks environment: trimesh,
pyrender on EGL).

    python showcase/mesh_views.py --run <run dir of pipeline/run.sh> --case <case dir> --view 0009 --out <dir> [--scale 0.5]

Writes into --out (RGBA PNG, the page transparent; every picture is the photo's size times --scale):
  photo.png            the photo itself (white page)
  mesh_case.png        the case's mesh as clay (before registration)
  mesh_reg.png         the registered mesh as clay
  outline_case.png     the photo with the case mesh's outline (red) over the photo's outline (white)
  outline_reg.png      the same after registration (green)
  flow.png             the registered mesh coloured by the fur flow (hue = direction across the body)
  patches.png          the registered mesh coloured by surface patch, patch centres as dots
  parts.png            the registered mesh coloured by body part
and stats.json (share of the mesh's outline outside the photo's outline, before and after).
Reads only.
"""
import argparse
import colorsys
import json
import os
import pickle

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyrender  # noqa: E402
import trimesh  # noqa: E402
from scipy.linalg import rq  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

CLAY = (0.74, 0.71, 0.67)
PART_COLOURS = {"body": (0.55, 0.62, 0.72), "face": (0.93, 0.62, 0.38), "ears": (0.86, 0.42, 0.52), "legs": (0.45, 0.70, 0.55),
                "paws": (0.95, 0.83, 0.42), "tail": (0.62, 0.50, 0.82), "tail_base": (0.50, 0.42, 0.72)}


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


def camera(M, W, H):
    """K, R, t (x right, y down, z forward) of a stored 4x4 world->clip matrix (row-vector convention, NDC y up)."""
    A = np.asarray(M, dtype=np.float64).T
    P = np.stack([0.5 * W * (A[0] + A[3]), 0.5 * H * (A[3] - A[1]), A[3]])
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    t = np.linalg.solve(K, P[:, 3])
    return K / K[2, 2], R, t


class Painter:
    """One offscreen renderer; draws a mesh with vertex colours (or clay) from a pinhole camera."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.r = pyrender.OffscreenRenderer(W, H)

    def draw(self, V, F, K, R, t, colours=None, flat=False, gloss=0.55):
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.22, 0.22, 0.24])
        tm = trimesh.Trimesh(V, F, process=False)
        if colours is not None:
            c = np.clip(np.asarray(colours, np.float64), 0, 1)
            tm.visual.vertex_colors = np.concatenate([(c * 255).astype(np.uint8), np.full((len(c), 1), 255, np.uint8)], 1)
            mat = None
        else:
            mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*CLAY, 1.0], metallicFactor=0.0, roughnessFactor=gloss)
        scene.add(pyrender.Mesh.from_trimesh(tm, smooth=not flat, material=mat))
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = R, t
        pose = np.linalg.inv(E) @ np.diag([1.0, -1.0, -1.0, 1.0])            # OpenCV camera -> OpenGL camera
        scene.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=100.0), pose=pose)
        # key light over the camera's left shoulder, a softer fill from the right, a rim from behind
        for yaw, pitch, power in ((-0.6, 0.55, 1.7), (0.8, 0.15, 0.6), (3.0, 0.4, 1.0)):
            L = np.eye(4)
            Rl = trimesh.transformations.euler_matrix(pitch, yaw, 0.0)[:3, :3]
            L[:3, :3] = pose[:3, :3] @ Rl
            scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=power), pose=L)
        rgb, depth = self.r.render(scene, flags=pyrender.RenderFlags.RGBA)
        return rgb, depth


def hue_colours(d, axes):
    """Direction of the fur flow as a colour: hue = its angle in the plane of the body's two long axes."""
    a = np.arctan2(d @ axes[1], d @ axes[0])
    h = (a / (2 * np.pi)) % 1.0
    return np.array([colorsys.hsv_to_rgb(x, 0.62, 0.95) for x in h])


def outline(mask, colour, width=3):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    img = np.zeros((*mask.shape, 4), np.uint8)
    cv2.drawContours(img, cs, -1, (*colour, 255), width, cv2.LINE_AA)
    return img


def over(base, top):
    a = top[..., 3:4].astype(np.float32) / 255
    out = base.copy().astype(np.float32)
    out[..., :3] = out[..., :3] * (1 - a) + top[..., :3].astype(np.float32) * a
    if out.shape[-1] == 4:
        out[..., 3] = np.maximum(out[..., 3], top[..., 3])
    return out.round().clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory of pipeline/run.sh (reg/, case/, groom/)")
    ap.add_argument("--case", required=True, help="the case the run was made from")
    ap.add_argument("--view", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5, help="picture size against the photo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    photo = cv2.imread(os.path.join(a.case, "all_views", "images_2", a.view + ".png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(os.path.join(a.case, "all_views", "masks_2", "body", a.view + ".png"), 0) > 127
    H0, W0 = photo.shape[:2]
    W, H = int(round(W0 * a.scale)), int(round(H0 * a.scale))
    photo = cv2.resize(photo[..., :3], (W, H), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    photo = np.where(mask[..., None], photo, 255).astype(np.uint8)
    mats = pickle.load(open(os.path.join(a.case, "all_views", "3d_gaussian_splatting", "GS_", "cameras", "30000_matrices.pkl"), "rb"))
    K, R, t = camera(np.asarray(mats[a.view], dtype=np.float64), W0, H0)
    K = K.copy()
    K[:2] *= a.scale
    paint = Painter(W, H)
    rgba = lambda bgr: np.concatenate([bgr, np.full((*bgr.shape[:2], 1), 255, np.uint8)], -1)  # noqa: E731
    cv2.imwrite(os.path.join(a.out, "photo.png"), rgba(photo))

    V0, F0 = load_obj(os.path.join(a.case, "furless.obj"))
    V1, F1 = load_obj(os.path.join(a.run, "case", "furless.obj"))
    stats = {}
    for name, V, F, colour in (("case", V0, F0, (60, 60, 235)), ("reg", V1, F1, (80, 200, 60))):
        rgb, depth = paint.draw(V, F, K, R, t)
        cv2.imwrite(os.path.join(a.out, "mesh_%s.png" % name), cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA))
        sil = depth > 0
        stats[name] = dict(outside=float((sil & ~mask).sum() / max(sil.sum(), 1)), iou=float((sil & mask).sum() / max((sil | mask).sum(), 1)))
        pic = over(rgba(photo), outline(mask, (255, 255, 255), 5))
        pic = over(pic, outline(mask, (40, 40, 40), 2))
        out_px = np.zeros((H, W, 4), np.uint8)
        out_px[sil & ~mask] = (*colour, 150)                                # mesh outside the photo's outline
        pic = over(pic, out_px)
        pic = over(pic, outline(sil, colour, 3))
        cv2.imwrite(os.path.join(a.out, "outline_%s.png" % name), pic)

    # flow, patches, parts on the registered mesh
    flow = np.load(os.path.join(a.run, "groom", "flow_ve.npz"))["vertex_dir"].astype(np.float64)
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
    c = V1 - V1.mean(0)
    axes = np.linalg.svd(c, full_matrices=False)[2]                          # body's long axis first
    rgb, depth = paint.draw(V1, F1, K, R, t, colours=hue_colours(flow, axes))
    img = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA)
    # comb strokes: at the visible vertex nearest to every cell of a screen grid, a short line along the projected flow
    pc = V1 @ R.T + t
    uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    ix, iy = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ok[ok] &= (depth[iy[ok], ix[ok]] > 0) & (pc[ok, 2] <= depth[iy[ok], ix[ok]] + 0.003)
    cell = max(8, int(round(14 * a.scale * 2)))
    best = {}
    for i in np.nonzero(ok)[0]:
        k = (ix[i] // cell, iy[i] // cell)
        d = (ix[i] % cell - cell / 2) ** 2 + (iy[i] % cell - cell / 2) ** 2
        if k not in best or d < best[k][0]:
            best[k] = (d, i)
    tip = (V1 + flow * 0.012) @ R.T + t
    tuv = tip[:, :2] / tip[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    for _, i in best.values():
        d = tuv[i] - uv[i]
        n = np.linalg.norm(d)
        if n < 1.5:                                                         # flow along the view direction: a dot
            cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), 1, (40, 40, 40, 255), -1, cv2.LINE_AA)
            continue
        d = d / n * 0.42 * cell
        p0, p1 = uv[i] - d, uv[i] + d
        cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (45, 40, 38, 255), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(p1).astype(int)), 2, (45, 40, 38, 255), -1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "flow.png"), img)

    pk = np.load(os.path.join(a.run, "case", "geodesic_patchpack.npz"), allow_pickle=True)
    centres = pk["patch_pos"].astype(np.float64)
    nearest = cKDTree(centres).query(V1)[1]
    rng = np.random.default_rng(3)
    pal = np.array([colorsys.hsv_to_rgb(h, 0.45 + 0.25 * s, 0.80 + 0.18 * v) for h, s, v in rng.random((len(centres), 3))])
    rgb, depth = paint.draw(V1, F1, K, R, t, colours=pal[nearest], flat=False)
    # patch centres that face the camera, as dots
    pc = centres @ R.T + t
    uv = pc[:, :2] / pc[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    img = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA)
    for (u, v), z in zip(uv, pc[:, 2]):
        x, y = int(round(u)), int(round(v))
        if 0 <= x < W and 0 <= y < H and depth[y, x] > 0 and z <= depth[y, x] + 0.004:
            r = max(2, int(round(2.2 * a.scale * 2)))
            cv2.circle(img, (x, y), r + 1, (50, 50, 50, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), r, (250, 250, 250, 255), -1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "patches.png"), img)

    lab = np.load(os.path.join(a.case, "labels.npz"), allow_pickle=True)
    names = [str(x) for x in lab["face_label"]]
    fc = np.array([PART_COLOURS.get(n, (0.7, 0.7, 0.7)) for n in names])
    vc = np.zeros((len(V1), 3))
    cnt = np.zeros(len(V1))
    for k in range(3):
        np.add.at(vc, F1[:, k], fc)
        np.add.at(cnt, F1[:, k], 1)
    rgb, _ = paint.draw(V1, F1, K, R, t, colours=vc / np.maximum(cnt, 1)[:, None])
    cv2.imwrite(os.path.join(a.out, "parts.png"), cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA))
    json.dump(dict(view=a.view, scale=a.scale, size=[W, H], **stats), open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
