"""Rebuild a fitted strand model from its output directory (reads its groom, mesh and labels again, read-only)."""
import json
import os

import numpy as np
import torch

from .data import load_groom, load_obj
from .model import StrandSplat
from .parts import bare_vertices


def load_fit(out_dir, device, cams=None):
    ck = torch.load(os.path.join(out_dir, "appearance.pt"), map_location="cpu")
    a = ck["args"]
    groom = load_groom(a["groom"])
    verts, faces = load_obj(a.get("mesh") or os.path.join(a["case"], "furless.obj"))
    bare = (bare_vertices(verts, faces, a.get("bare"), a.get("bare_grow", 2), a.get("bare_soles", False), a.get("rim", 5), labels=a.get("labels"))
            if a.get("bare") or a.get("bare_soles") else (None, None))
    m = StrandSplat(groom, verts, faces, device, levels=a["levels"], n_skin=a["skin"], width=a["width"],
                    strand_step=a["strand_step"], seed=a["seed"], max_shift=a.get("max_shift", 8.0), max_scale=a.get("max_scale", 2.5),
                    fur_opacity=a.get("fur_opacity", 0.5), min_scale=a.get("min_scale"), keep_height=a.get("keep_height", False),
                    tangent_tips=a.get("tangent_tips", False), tip_bound=a.get("tip_bound", 0.5),
                    bare=bare[0], rim=bare[1], bare_boost=a.get("bare_boost", 1.0),
                    trim=np.load(a["trim"])["scale"] if a.get("trim") else None, tip_opacity=a.get("tip_opacity"), keep_length=a.get("keep_length", False), normal_tips=a.get("normal_tips", False))
    m.cache_limit = a.get("cache_views", 64)
    m.load_state(ck["model"])
    m.bake_geometry()
    if cams is not None:
        m.update_filter(cams)
    return m, a
