"""Several GPUs as one for training: data parallel over views.

Every process holds the whole model and only its own share of the training views (images, masks,
direction maps, cached projections), which is what fills a 16 GB card. Each step every process
renders one of its views; the gradients are averaged over the processes (one NCCL all-reduce), and
the identical update is applied everywhere, so the copies stay equal. Steps that change the model
discretely (relocation, growth) run on rank 0 and are broadcast. Started by launch.py, which gives
every process exactly one GPU (CUDA_VISIBLE_DEVICES), so the rest of the code keeps using "cuda".

With one process everything here is a no-op and the scripts behave exactly as before.

Batch of `world` views per step: the scripts take world times fewer steps for the same number of
views, with the learning rate times sqrt(world) and Adam's betas to the power world (Zhao et al.
2024, "On Scaling Up 3D Gaussian Splatting Training", independent-gradients rule).
"""
import math
import os

import torch
import torch.distributed as D


def setup():
    """Call before anything touches CUDA. Returns (rank, world)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not D.is_initialized():
        torch.cuda.set_device(0)
        D.init_process_group("nccl", device_id=torch.device("cuda", 0))
    return rank(), size()


def rank():
    return D.get_rank() if D.is_initialized() else 0


def size():
    return D.get_world_size() if D.is_initialized() else 1


def main():
    return rank() == 0


def shard(seq):
    """This process's share of a list: every world-th item."""
    return list(seq)[rank()::size()]


def steps(n_views):
    """Optimiser steps that see n_views views."""
    return max(1, math.ceil(n_views / size()))


def lr_scale():
    return math.sqrt(size())


def betas(b1=0.9, b2=0.999):
    return b1 ** size(), b2 ** size()


@torch.no_grad()
def average_grads(params):
    """Average the .grad of params over the processes (NaN/inf zeroed first, as the optimisers do)."""
    if size() == 1:
        return
    ps = [p for p in params if p.grad is not None]
    if not ps:
        return
    flat = torch.cat([torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1) for p in ps])
    if os.environ.get("SPLAT_GRAD_BF16", "0") == "1":     # half the traffic: gradients travel in bfloat16
        h = flat.to(torch.bfloat16)
        D.all_reduce(h)
        flat.copy_(h)
    else:
        D.all_reduce(flat)
    flat /= size()
    o = 0
    for p in ps:
        n = p.grad.numel()
        p.grad.copy_(flat[o:o + n].view_as(p.grad))
        o += n


@torch.no_grad()
def all_sum(t):
    if size() > 1:
        D.all_reduce(t)
    return t


@torch.no_grad()
def broadcast(t):
    """Rank 0's tensor (same shape on every rank) into t, in place."""
    if size() > 1:
        D.broadcast(t, 0)
    return t


@torch.no_grad()
def broadcast_new(t):
    """Rank 0's tensor, of a shape the other ranks may not know yet. Returns a new tensor on the other ranks."""
    if size() == 1:
        return t
    meta = [list(t.shape), str(t.dtype)] if main() else None
    box = [meta]
    D.broadcast_object_list(box, 0)
    shape, dtype = box[0]
    if not main():
        t = torch.empty(shape, dtype=getattr(torch, dtype.split(".")[-1]), device="cuda")
    D.broadcast(t, 0)
    return t


def gather(obj):
    """List of every rank's obj (in rank order)."""
    if size() == 1:
        return [obj]
    out = [None] * size()
    D.all_gather_object(out, obj)
    return out


def barrier():
    if size() > 1:
        D.barrier()


def finish():
    if D.is_initialized():
        D.barrier()
        D.destroy_process_group()
