"""Body parts of a case's mesh, read from its labels.npz (read-only).

labels.npz (made by pipeline/labels.py from PatchLocks' per-patch regions, as for the paper's paw
measurement): `face_label` (F,) one of body / ears / face / legs / paws / tail /
tail_base per mesh face, `foot` (F,) bool the lowest third of every paw, `up` (3,) the world's up direction.
"""
import os

import numpy as np
import torch

NAMES = ["body", "ears", "face", "legs", "paws", "tail", "tail_base"]


def face_parts(labels, n_faces=None):
    """dict(label (F,) int64 index into NAMES, foot (F,) bool) from a labels.npz path."""
    z = np.load(labels, allow_pickle=True)
    lab = np.array([NAMES.index(str(s)) for s in z["face_label"]], dtype=np.int64)
    assert n_faces is None or len(lab) == n_faces, "part labels %s are for another mesh" % labels
    return dict(label=lab, foot=z["foot"].astype(bool))


def part_views(sc, faces_sel, held_only=True):
    """Rank the views of a Scene by how much of a set of mesh faces looks at the camera, nearest first.
    Returns [(score, view index, (u, v) centre in the photo, (w, h) extent in the photo)]."""
    m = sc.models["base"]
    V, F = m.V, m.F[torch.as_tensor(faces_sel, device=m.V.device)]
    tri = V[F]
    n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(1)
    out = []
    for vi, cam in enumerate(sc.cams):
        if held_only and sc.is_fit[vi]:
            continue
        pc = c @ cam.R.T + cam.t
        to_cam = torch.nn.functional.normalize(cam.campos[None] - c, dim=-1)
        facing = ((n * to_cam).sum(-1) * 0.5).clamp_min(0)          # projected area towards the camera (scene units)
        u, v = cam.fx * pc[:, 0] / pc[:, 2] + cam.cx, cam.fy * pc[:, 1] / pc[:, 2] + cam.cy
        w = facing / facing.sum().clamp_min(1e-12)
        cu, cv = float((w * u).sum()), float((w * v).sum())
        keep = facing > 0
        if int(keep.sum()) < 10:
            continue
        qu = torch.quantile(u[keep], torch.tensor([0.02, 0.98], device=u.device))
        qv = torch.quantile(v[keep], torch.tensor([0.02, 0.98], device=u.device))
        px_area = float((facing * (cam.fx / pc[:, 2]) ** 2).sum())   # how many pixels the part covers, ignoring occlusion
        out.append((px_area, vi, (cu, cv), (float(qu[1] - qu[0]), float(qv[1] - qv[0]))))
    return sorted(out, reverse=True)




def bare_vertices(verts, faces, path=None, grow=2, soles=False, rim=5, rim_min=0.15, labels=None):
    """Where no fur grows, and how the fur shortens towards it.
    Returns (cls (V,) int8, scale (V,) float32).
      cls 2: the eyes and nose that bare.py marked (file `path`), widened by `grow` rings of mesh edges;
             their skin is all one sees of them, so it is sampled densely.
      cls 1: with `soles`, the undersides of the feet (the `foot` faces of `labels` that look down): pads, and
             fur there would hang below the paw through the ground the animal stands on.
      scale: strand length factor. Fur around an eye or a nose is short: it rises from `rim_min` at the
             first ring of vertices around the part to 1 at ring `rim` (otherwise the neighbours' strands,
             as long as the part is wide, lie across it)."""
    cls = np.zeros(len(verts), dtype=np.int8)
    scale = np.ones(len(verts), dtype=np.float32)
    ring = lambda b: np.bincount(faces[b[faces].any(1)].reshape(-1), minlength=len(verts)) > 0
    if path:
        b = np.load(path)["vert_class"] > 0
        for _ in range(grow):
            b = b | ring(b)
        cls[b] = 2
        reach = b.copy()
        for k in range(1, rim):
            nxt = ring(reach) & ~reach
            scale[nxt] = max(rim_min, k / rim)
            reach |= nxt
    if soles:
        z = np.load(labels, allow_pickle=True)
        tri = verts[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-20)
        down = z["foot"].astype(bool) & (n @ z["up"].astype(np.float32) < -0.5)
        sole = np.zeros(len(verts), dtype=bool)
        sole[faces[down].reshape(-1)] = True
        cls[sole & (cls == 0)] = 1
    return cls, scale
