"""Tile binning and the differentiable rasterization call (PyTorch <-> CuPy RawKernel)."""
import ctypes
import glob
import os
import sys

import torch

_mod = None


def _kernels():
    global _mod
    if _mod is None:
        # CuPy needs NVRTC; reuse the one shipped with the PyTorch wheels.
        for p in sys.path:
            hits = glob.glob(os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*"))
            if hits:
                ctypes.CDLL(sorted(hits)[0], mode=ctypes.RTLD_GLOBAL)
                break
        import cupy as cp
        from .cuda_src import SRC
        m = cp.RawModule(code=SRC, options=("-std=c++14",))
        _mod = (cp, m.get_function("rast_fwd"), m.get_function("rast_bwd"))
    return _mod


def _cp(t):
    cp = _kernels()[0]
    return cp.asarray(t.detach())


TILE = 16


@torch.no_grad()
def bin_tiles(lo, hi, depth, W, H):
    """lo, hi: (P, 2) float pixel AABB per primitive (already culled to the image);
    depth: (P,) positive. Returns ids (int32, sorted by tile then depth) and starts (T+1,)."""
    TW, TH = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    x0 = (lo[:, 0].clamp(0, W - 1) / TILE).floor().long()
    x1 = (hi[:, 0].clamp(0, W - 1) / TILE).floor().long() + 1
    y0 = (lo[:, 1].clamp(0, H - 1) / TILE).floor().long()
    y1 = (hi[:, 1].clamp(0, H - 1) / TILE).floor().long() + 1
    w = x1 - x0
    n = w * (y1 - y0)
    cum = torch.cumsum(n, 0)
    total = int(cum[-1]) if n.numel() else 0
    dev = lo.device
    if total == 0:
        return torch.zeros(0, dtype=torch.int32, device=dev), torch.zeros(TW * TH + 1, dtype=torch.int32, device=dev)
    pid = torch.repeat_interleave(torch.arange(n.numel(), device=dev), n)
    local = torch.arange(total, device=dev) - (cum - n)[pid]
    wp = w[pid]
    tile = (y0[pid] + local // wp) * TW + x0[pid] + local % wp
    key = (tile << 32) | depth.contiguous().view(torch.int32).long()[pid]
    key, order = torch.sort(key)
    ids = pid[order].to(torch.int32)
    starts = torch.searchsorted(key >> 32, torch.arange(TW * TH + 1, device=dev)).to(torch.int32)
    return ids, starts


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prim, ids, starts, W, H, f2d, bg):
        cp, fwd, _ = _kernels()
        prim = prim.contiguous()
        TW, TH = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        img = torch.empty(H, W, 3, device=prim.device, dtype=torch.float32)
        outT = torch.empty(H, W, device=prim.device, dtype=torch.float32)
        last = torch.empty(H, W, device=prim.device, dtype=torch.int32)
        fwd((TW, TH), (TILE, TILE),
            (_cp(prim), _cp(ids), _cp(starts), cp.int32(W), cp.int32(H), cp.int32(TW), cp.float32(f2d),
             cp.float32(bg[0]), cp.float32(bg[1]), cp.float32(bg[2]), _cp(img), _cp(outT), _cp(last)))
        ctx.save_for_backward(prim, ids, starts, outT, last)
        ctx.meta = (W, H, f2d, bg)
        ctx.mark_non_differentiable(outT)
        return img, outT

    @staticmethod
    def backward(ctx, dimg, _dT):
        cp, _, bwd = _kernels()
        prim, ids, starts, outT, last = ctx.saved_tensors
        W, H, f2d, bg = ctx.meta
        TW, TH = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        grad = torch.zeros_like(prim)
        dimg = dimg.contiguous()
        bwd((TW, TH), (TILE, TILE),
            (_cp(prim), _cp(ids), _cp(starts), cp.int32(W), cp.int32(H), cp.int32(TW), cp.float32(f2d),
             cp.float32(bg[0]), cp.float32(bg[1]), cp.float32(bg[2]), _cp(outT), _cp(last), _cp(dimg), _cp(grad)))
        return grad, None, None, None, None, None, None


def rasterize(prim, ids, starts, W, H, f2d, bg):
    """prim: (P, 16) float32 records (see cuda_src). Returns image (H, W, 3), transmittance (H, W)."""
    return _Rasterize.apply(prim, ids, starts, W, H, float(f2d), tuple(float(x) for x in bg))
