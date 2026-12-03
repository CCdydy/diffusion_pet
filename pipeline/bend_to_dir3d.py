"""11-05 夜：把每根毛的中段、梢段弯向 dir3d.py 解出的可见毛三维方向；根段保留扩散给的形状，段长和毛根不变。
段 k 的方向 s_k → normalize((1 − w_k)·s_k + w_k·d)，w_k = strength · conf(毛根顶点) · smoothstep(u0, u1, u_k)，u_k = 段起点弧长比例；
置信低于 --conf_min 的顶点不动；重建后低于毛根切平面的点推回到 0。只作用在 --regions 部位。
用法: python bend_to_dir3d.py --groom groom_final.npz --mesh furless.obj --fields fields.npz --dir dir3d.npz --out out.npz [--strength 1 --u0 0.2 --u1 0.6]
"""
import argparse

import numpy as np
import trimesh
from scipy.spatial import cKDTree

REGIONS = ["body", "tail", "legs", "paws", "face", "ears"]
ap = argparse.ArgumentParser()
ap.add_argument("--groom", required=True); ap.add_argument("--mesh", required=True); ap.add_argument("--fields", required=True)
ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--strength", type=float, default=1.0); ap.add_argument("--u0", type=float, default=0.2); ap.add_argument("--u1", type=float, default=0.6)
ap.add_argument("--conf_min", type=float, default=0.3); ap.add_argument("--regions", default="body,tail"); ap.add_argument("--chunk", type=int, default=200000)
a = ap.parse_args()
z = np.load(a.groom, allow_pickle=True); out = {k: z[k] for k in z.files}
S = np.asarray(out["strands"], np.float32)
m = trimesh.load(a.mesh, process=False); V = np.asarray(m.vertices, np.float64); VN = np.array(m.vertex_normals, np.float64); VN /= np.linalg.norm(VN, axis=1, keepdims=True)
reg = np.load(a.fields)["region_w"].argmax(1)
dz = np.load(a.dir); D3 = dz["dir3d"].astype(np.float64); cf = np.clip((dz["conf"].astype(np.float64) - a.conf_min) / max(1 - a.conf_min, 1e-6), 0, 1)
vi = cKDTree(V).query(S[:, 0].astype(np.float64))[1]
idx = np.flatnonzero(np.isin(reg[vi], [REGIONS.index(r) for r in a.regions.split(",")]) & (cf[vi] > 0))
for s0 in range(0, len(idx), a.chunk):
    ii = idx[s0:s0 + a.chunk]
    P = S[ii].astype(np.float64); n = VN[vi[ii]]; d = D3[vi[ii]]; c = cf[vi[ii]]
    seg = np.diff(P, axis=1); L = np.linalg.norm(seg, axis=2); s = seg / np.maximum(L[..., None], 1e-12)
    u = np.concatenate([np.zeros((len(P), 1)), np.cumsum(L, 1)[:, :-1]], 1) / np.maximum(L.sum(1, keepdims=True), 1e-12)
    t = np.clip((u - a.u0) / max(a.u1 - a.u0, 1e-6), 0, 1); wk = a.strength * c[:, None] * t * t * (3 - 2 * t)
    s = (1 - wk[..., None]) * s + wk[..., None] * d[:, None]; s /= np.linalg.norm(s, axis=2, keepdims=True) + 1e-12
    Q = np.concatenate([P[:, :1], P[:, :1] + np.cumsum(s * L[..., None], 1)], 1)
    h = ((Q - P[:, :1]) * n[:, None]).sum(2); Q -= np.minimum(h, 0)[..., None] * n[:, None]
    S[ii] = Q.astype(np.float32)
out["strands"] = S
np.savez(a.out, **out)
print(f"弯向三维毛向：{len(idx)}/{len(S)} 根（部位 {a.regions}，强度 {a.strength}，u {a.u0}–{a.u1}）-> {a.out}", flush=True)
