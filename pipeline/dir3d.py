"""11-05 夜：多视角毛向优化从"切平面内一个角度"推广到"可见毛的三维方向"（含离开皮肤的分量）。
现有走线（pipeline/video_orient.py）对每个顶点只解切平面内的方向；熊猫这类蓬松毛的毛梢离皮肤约 24°（NF），
从后方看切向走线缩成点，画面毛向由毛梢决定。这里用同一种约束、去掉切平面限制：
  每个输入视角、每个可见顶点：图像方向图给出角度 φ，要求三维方向 d 的投影与之平行：(Jᵀ m)·d = 0，
  J = 顶点处的投影雅可比（数值差分），m = (−sin φ, cos φ)（画面上垂直于毛线的方向）；
  约束张量 A = Σ c·n̂n̂ᵀ（n̂ = Jᵀm 归一化，c = 方向图置信），在网格上平滑 --smooth 轮，d = A 的最小特征向量；
  置信 = (λ2 − λ1)/(λ2 + λ1 + ε)（两条以上不共面约束才可信）；定号：与走线 flow_ve 同向，并保证不朝皮肤里（仰角 < 0 时投回切平面）。
只用 --views 指定的视角（基准输入视角 = 编号是 3 的倍数的 12 个），留出视角不参与。
用法: python dir3d.py --case <案例> --views 0000,0003,... --flow flow_ve.npz --out dir3d.npz [--ori_dir all_views_ho]
  或（11-06，主流程用）: python dir3d.py --nf <NF 格式数据目录> --mesh furless.obj --flow flow_ve.npz --out dir3d.npz [--views 不给=目录里全部] [--view_weight 0062=1,*=0.02]
"""
import argparse
import pickle

import cv2
import numpy as np
import scipy.sparse as sp
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--case", default=None); ap.add_argument("--views", default=None); ap.add_argument("--flow", required=True)
ap.add_argument("--nf", default=None, help="NF 格式数据目录：相机、方向图、掩码都在里面（给了就不读 --case 的 all_views / --ori_dir）")
ap.add_argument("--mesh", default=None); ap.add_argument("--view_weight", default=None, help="逐视角权重，如 0062=1,*=0.02（缺省全 1）")
ap.add_argument("--ori_dir", default="all_views_ho"); ap.add_argument("--smooth", type=int, default=20); ap.add_argument("--out", required=True)
a = ap.parse_args()
import os
C = a.case
if a.nf:
    CAM = f"{a.nf}/3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl"; ORI = f"{a.nf}/orientations_2"
    MSK = f"{a.nf}/masks_2/body" if os.path.isdir(f"{a.nf}/masks_2/body") else f"{a.nf}/masks_2/hair"
    allv = sorted(f[:-4] for f in os.listdir(f"{a.nf}/images_2") if f.endswith(".png"))
else:
    CAM = f"{C}/all_views/3d_gaussian_splatting/GS_/cameras/30000_matrices.pkl"; ORI = f"{C}/{a.ori_dir}/orientations_2"; MSK = f"{C}/all_views/masks_2/body"; allv = None
views = a.views.split(",") if a.views else allv
vw = {}
if a.view_weight:
    for kv in a.view_weight.split(","):
        k, v = kv.split("="); vw[k] = float(v)
m = trimesh.load(a.mesh or f"{C}/furless.obj", process=False); V = np.asarray(m.vertices, np.float64); nV = len(V)
VN = np.array(m.vertex_normals, np.float64); VN /= np.linalg.norm(VN, axis=1, keepdims=True)
M = pickle.load(open(CAM, "rb"))
e = 1e-4 * np.linalg.norm(np.ptp(V, 0))
A = np.zeros((nV, 3, 3)); nobs = np.zeros(nV)
for vid in views:
    ang = cv2.imread(f"{ORI}/angles/{vid}.png", 0).astype(np.float64) * np.pi / 179
    conf = np.load(f"{ORI}/vars/{vid}.npy").astype(np.float64) * vw.get(vid, vw.get("*", 1.0))
    mask = cv2.imread(f"{MSK}/{vid}.png", 0) > 127; H, W = ang.shape; Mv = np.asarray(M[vid], np.float64)

    def proj(X):
        c = np.c_[X, np.ones(len(X))] @ Mv; w = c[:, 3]; return np.stack([(c[:, 0] / w + 1) * 0.5 * W, (1 - c[:, 1] / w) * 0.5 * H], 1), w
    p, w = proj(V); Pm = Mv.T; A3 = np.array([Pm[0], Pm[1], Pm[3]]); Cc = -np.linalg.solve(A3[:, :3], A3[:, 3])
    facing = ((Cc - V) * VN).sum(1) > 0.25 * np.linalg.norm(Cc - V, axis=1)
    ok = facing & (w > 0) & (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    gx, gy = (p[:, 0] / 4).astype(int), (p[:, 1] / 4).astype(int); zb = np.full((H // 4 + 1, W // 4 + 1), np.inf); np.minimum.at(zb, (gy[ok], gx[ok]), w[ok])
    vis = ok.copy(); vis[ok] = w[ok] <= zb[gy[ok], gx[ok]] * 1.01
    idx = np.flatnonzero(vis); ix, iy = p[idx, 0].astype(int), p[idx, 1].astype(int); keep = mask[iy, ix]; idx, ix, iy = idx[keep], ix[keep], iy[keep]
    phi = ang[iy, ix]; c = conf[iy, ix]
    J = np.stack([(proj(V[idx] + e * ax)[0] - p[idx]) / e for ax in np.eye(3)], 2)          # (n, 2, 3)
    mvec = np.stack([-np.sin(phi), np.cos(phi)], 1)
    nrm = np.einsum("nij,ni->nj", J, mvec); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    np.add.at(A, idx, c[:, None, None] * nrm[:, :, None] * nrm[:, None, :]); np.add.at(nobs, idx, 1)
    print(f"{vid}: 可见顶点 {len(idx)}", flush=True)
E = m.edges_unique
Adj = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nV, nV)).tocsr()
An = sp.diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj
Af = A.reshape(nV, 9)
for _ in range(a.smooth):
    Af = 0.5 * Af + 0.5 * (An @ Af)
A = Af.reshape(nV, 3, 3)
lam, vec = np.linalg.eigh(A)
d = vec[:, :, 0]
conf = (lam[:, 1] - lam[:, 0]) / (lam[:, 1] + lam[:, 0] + 1e-12)
flow = np.load(a.flow)["vertex_dir"].astype(np.float64)
s = np.sign((d * flow).sum(1)); s[s == 0] = 1; d *= s[:, None]
el = (d * VN).sum(1)
d = np.where((el < 0)[:, None], d - el[:, None] * VN, d); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
elev = np.degrees(np.arcsin(np.clip((d * VN).sum(1), -1, 1)))
good = conf > 0.3
print(f"顶点 {nV}，有观测 {np.mean(nobs > 0):.0%}，置信 > 0.3 的 {good.mean():.0%}；可信处离皮仰角中位 {np.median(elev[good]):.1f}°（p25 {np.percentile(elev[good], 25):.1f}，p75 {np.percentile(elev[good], 75):.1f}）", flush=True)
np.savez(a.out, dir3d=d.astype(np.float32), conf=conf.astype(np.float32), nobs=nobs.astype(np.float32), elev=elev.astype(np.float32))
print("->", a.out)
