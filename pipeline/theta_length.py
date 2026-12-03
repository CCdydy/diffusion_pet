"""毛长取扩散参数头的逐块预测（v18 proposals 的 patch_theta_mean['length']：log 中位弧长 / 小块宽，真实长度），
逐毛根按最近 4 个小块中心的高斯权重在对数空间插值，整根毛绕毛根缩放到该长度（形状、立起比例不变）。
内部（轮廓约束不到的地方）毛长由先验给出。合成身体 91：V 毛长只有真值 0.40 倍（v17 读数偏短），θ 给 0.83 倍。
用法: python theta_length.py --groom g.npz --proposals prop/v17_surfpack_proposals.npz --surfpack sp.npz --out g_tl.npz
LS（11-08，论文 B1 配置用的版本）：插值到毛根之前，先在小块中心图上平滑逐块 log 毛长——
  每块取自身 + 最近 --ls_k 个块中心，高斯权重 σ = --ls_sigma × 最近块距中位，迭代 --ls_iters 轮；--ls_region 1 只在同部位
  （--patch_region 的 patch_region，与小块包同序）的块之间平滑。--ls_iters 0（默认）或 --ls_sigma 0 = 不平滑（逐块原值）。
  开启时另写 <out 去扩展名>_ls.json（平滑前后逐块 log 毛长的统计、相邻块跳变占比）。
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(); ap.add_argument("--groom", required=True); ap.add_argument("--proposals", required=True)
ap.add_argument("--surfpack", required=True); ap.add_argument("--scale", type=float, default=1.0, help="整体再乘")
ap.add_argument("--radius", type=float, default=0.0, help=">0：所有毛半径设成这个常数（米）；与原流程同一只动物的输出半径一致，渲染指标才可比")
ap.add_argument("--radius_ratio", type=float, default=0.0, help=">0：毛半径 = 这个比例 × 新毛长（与生长的 arc_ratio 规则一致，0.0136）；0 = 不改")
ap.add_argument("--ls_sigma", type=float, default=0.0, help="LS：高斯宽度 = 这个数 × 最近块距中位；0 = 不平滑")
ap.add_argument("--ls_k", type=int, default=8, help="LS：每块参与平滑的最近块中心数（不含自身）")
ap.add_argument("--ls_iters", type=int, default=0, help="LS：平滑轮数；0 = 不平滑")
ap.add_argument("--ls_region", type=int, default=0, help="LS：1 = 只在同部位的块之间平滑（需 --patch_region）")
ap.add_argument("--patch_region", default="", help="LS：patch_region.npz（逐块部位名，与小块包同序）")
ap.add_argument("--out", required=True)
a = ap.parse_args()
p = np.load(a.proposals, allow_pickle=True); names = [str(x) for x in p["theta_names"]]
sp = np.load(a.surfpack, allow_pickle=True, mmap_mode="r"); C = np.asarray(sp["centers"], np.float64); ps = float(sp["psize"])
logL = p["patch_theta_mean"][:, names.index("length")].astype(np.float64) + np.log(ps)
ls_info = None
if a.ls_iters > 0 and a.ls_sigma > 0:
    dk, nk = cKDTree(C).query(C, k=a.ls_k + 1)                                   # 第 0 列是自身（距离 0）
    spacing = float(np.median(dk[:, 1])); sig = a.ls_sigma * spacing
    w = np.exp(-0.5 * (dk / sig) ** 2)
    if a.ls_region:
        reg = np.load(a.patch_region, allow_pickle=True)["patch_region"].astype(str); assert len(reg) == len(C), (len(reg), len(C))
        w = w * (reg[nk] == reg[:, None])
    w /= w.sum(1, keepdims=True)
    _, n6 = cKDTree(C).query(C, k=7)

    def jump(v, thr):
        return float((np.abs(v[:, None] - v[n6[:, 1:]]).max(1) > np.log(thr)).mean())
    l0 = logL.copy()
    for _ in range(a.ls_iters):
        logL = (w * logL[nk]).sum(1)
    ls_info = dict(sigma_mult=a.ls_sigma, k=a.ls_k, iters=a.ls_iters, region=a.ls_region, spacing_m=spacing, sigma_m=sig,
                   eff_weight_self_med=float(np.median(w[:, 0])), dlogL_abs_med=float(np.median(np.abs(logL - l0))),
                   dlogL_abs_p90=float(np.percentile(np.abs(logL - l0), 90)),
                   patch_jump15_before=jump(l0, 1.5), patch_jump15_after=jump(logL, 1.5),
                   patch_jump125_before=jump(l0, 1.25), patch_jump125_after=jump(logL, 1.25))
    print(f"LS：σ = {a.ls_sigma} × {spacing * 1000:.1f} mm，k {a.ls_k}，{a.ls_iters} 轮，同部位 {a.ls_region}：逐块 log 毛长改变中位 {ls_info['dlogL_abs_med']:.3f}；"
          f"相邻块 >1.5 倍跳变 {ls_info['patch_jump15_before']:.3f} → {ls_info['patch_jump15_after']:.3f}", flush=True)
g = dict(np.load(a.groom, allow_pickle=True)); S = np.asarray(g["strands"], np.float32)
dd, ii = cKDTree(C).query(S[:, 0].astype(np.float64), k=4)
w = np.exp(-(dd / max(np.median(dd[:, 0]) * 2, 1e-6)) ** 2) + 1e-12; w /= w.sum(1, keepdims=True)
target = np.exp((logL[ii] * w).sum(1)) * a.scale
L = np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1)
r = (target / np.maximum(L, 1e-9)).astype(np.float32)
S = S[:, :1] + (S - S[:, :1]) * r[:, None, None]
g["strands"] = S
if a.radius > 0:
    g["radius"] = np.full(len(S), a.radius, np.float32)
elif a.radius_ratio > 0:
    g["radius"] = (a.radius_ratio * target).astype(np.float32)
np.savez(a.out, **g)
if ls_info is not None:
    json.dump(ls_info, open(os.path.splitext(a.out)[0] + "_ls.json", "w"), indent=1)
print(f"毛长中位 {np.median(L) * 1000:.2f} → {np.median(target) * 1000:.2f} mm（缩放 p10/50/90 {np.round(np.percentile(r, [10, 50, 90]), 2).tolist()}）-> {a.out}")
