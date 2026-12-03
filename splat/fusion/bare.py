"""Find the parts of the head that are not fur (eyes, nose) in the fit photos and mark them on the mesh.

    python splat/fusion/bare.py <case dir> --out <dir> [--mesh furless.obj] [--labels labels.npz]

For every fit view the head (PatchLocks' `face` part) is cropped and enlarged, an open-vocabulary detector
(Grounding DINO, text "eye. nose.") returns boxes, and every mesh vertex of the head that the view sees
votes for the box it falls in (the ellipse inscribed in the box). A vertex is bare when at least
`--min-votes` views and at least `--min-share` of the views that see it agree. Held-out views are not used.
A class that would cover more of the head than --max-area is dropped (the detector boxes a panda's black eye
patches, which are fur). Where the mesh's head is posed differently from the photos (cat, beagle) the views
do not agree on where the nose is and it stays unmarked.
Writes <out>/bare.npz (vert_class: 0 fur, 1 eye, 2 nose) and <out>/bare.jpg (what was detected,
and where the marked vertices land in each photo). The detector's weights are read from $WEIGHTS_DIR
(default weights/ at the checkout root, a Hugging Face cache; downloaded on first use).
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.data import load_case, load_obj  # noqa: E402
from fusion.parts import NAMES, face_parts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["eye", "nose"]
COLORS = [(0, 220, 255), (255, 60, 220)]                            # BGR


def seen(V, N, cam, tol, g=4):
    """Which vertices the camera sees (in the image, facing it, not behind another part of the mesh), and
    where they land. Depth test against a coarse buffer of the vertices themselves."""
    pc = V @ cam.R.T + cam.t
    z = pc[:, 2].clamp_min(1e-6)
    u, v = cam.fx * pc[:, 0] / z + cam.cx, cam.fy * pc[:, 1] / z + cam.cy
    W4, H4 = cam.W // g + 1, cam.H // g + 1
    inside = (pc[:, 2] > 1e-3) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H)
    cell = (v / g).long().clamp(0, H4 - 1) * W4 + (u / g).long().clamp(0, W4 - 1)
    zb = torch.full((W4 * H4,), float("inf"), device=V.device).scatter_reduce(0, cell[inside], z[inside], "amin")
    zb = -F.max_pool2d(-zb.view(1, 1, H4, W4), 3, 1, 1).view(-1)
    facing = (N * F.normalize(cam.campos[None] - V, dim=-1)).sum(-1) > 0.2
    return inside & facing & (z <= zb[cell] + tol), u, v


def vertex_normals(V, Fc):
    fn = torch.linalg.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    vn = torch.zeros_like(V).index_add_(0, Fc.reshape(-1), fn.repeat_interleave(3, 0))
    return F.normalize(vn, dim=-1, eps=1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", help="case directory (see data.py)")
    ap.add_argument("--out", required=True, help="directory for bare.npz and bare.jpg")
    ap.add_argument("--mesh", default=None, help="body mesh to mark (same faces as the case's furless.obj); default: the case's")
    ap.add_argument("--labels", default=None, help="per-face body parts; default: the case's labels.npz")
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--side", type=int, default=900, help="the head crop is enlarged to this many pixels")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--max-area", type=float, nargs=2, default=[0.015, 0.03], help="eyes / nose may cover at most this share of the head's surface (a panda's eye patches are fur, not eyes)")
    ap.add_argument("--min-area", type=float, default=0.001, help="... and at least this share, or the views did not agree on where it is")
    ap.add_argument("--min-head", type=float, default=0.35, help="skip views that see less than this share of the head's vertices seen by the best view")
    args = ap.parse_args()
    dev = "cuda"
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    cache = os.environ.get("WEIGHTS_DIR", os.path.join(os.path.dirname(os.path.dirname(HERE)), "weights"))
    proc = AutoProcessor.from_pretrained(args.model, cache_dir=cache)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(args.model, cache_dir=cache).to(dev).eval()

    case = load_case(args.case, dev, views="fit")
    idx = list(range(len(case["names"])))
    Vn, Fn = load_obj(args.mesh or os.path.join(case["root"], "furless.obj"))
    V, Fc = torch.from_numpy(Vn).to(dev), torch.from_numpy(Fn).to(dev)
    N = vertex_normals(V, Fc)
    lab = face_parts(args.labels or os.path.join(case["root"], "labels.npz"), len(Fn))["label"]
    head_faces = torch.from_numpy(lab == NAMES.index("face")).to(dev)
    head = torch.zeros(len(V), dtype=torch.bool, device=dev)
    head[Fc[head_faces].reshape(-1)] = True
    tol = 0.02 * float((V.max(0).values - V.min(0).values).norm())

    views = []
    for i in idx:
        vis, u, v = seen(V, N, case["cams"][i], tol)
        views.append((i, vis & head, u, v))
    most = max(int(s.sum()) for _, s, _, _ in views)
    votes = torch.zeros(len(CLASSES), len(V), device=dev)
    looks = torch.zeros(len(V), device=dev)
    panels = []
    for i, s, u, v in views:
        if int(s.sum()) < args.min_head * most:
            continue
        x0, x1, y0, y1 = [float(t) for t in (u[s].min(), u[s].max(), v[s].min(), v[s].max())]
        half = 0.6 * max(x1 - x0, y1 - y0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        k = args.side / (2 * half)
        M = np.array([[k, 0, args.side / 2 - k * cx], [0, k, args.side / 2 - k * cy]], dtype=np.float32)
        img = case["images"][i].cpu().numpy()
        crop = cv2.warpAffine(img, M, (args.side, args.side), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        inp = proc(images=Image.fromarray(crop), text=" ".join(c + "." for c in CLASSES), return_tensors="pt").to(dev)
        with torch.no_grad():
            out = det(**inp)
        r = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=args.threshold, text_threshold=0.2,
                                                        target_sizes=[(args.side, args.side)])[0]
        names = r.get("text_labels", r.get("labels"))
        found = []
        for box, score, name in zip(r["boxes"].tolist(), r["scores"].tolist(), names):
            cls = [c for c in CLASSES if c in str(name)]
            bw, bh = box[2] - box[0], box[3] - box[1]
            # a part, not the head: a box wider than a third of the crop is the detector naming the whole face
            if len(cls) != 1 or max(bw, bh) > 0.33 * args.side or min(bw, bh) < 6:
                continue
            found.append((score, CLASSES.index(cls[0]), box))
        found.sort(reverse=True)
        keep, count = [], [0] * len(CLASSES)
        for score, c, box in found:
            if count[c] < (2 if CLASSES[c] == "eye" else 1):
                keep.append((score, c, box))
                count[c] += 1
        looks += s.float()
        uc, vc = k * u + M[0, 2], k * v + M[1, 2]
        vis_crop = crop[:, :, ::-1].copy()
        for score, c, (bx0, by0, bx1, by1) in keep:
            ex, ey = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            inside = s & ((((uc - ex) / (0.5 * (bx1 - bx0))) ** 2 + ((vc - ey) / (0.5 * (by1 - by0))) ** 2) <= 1.0)
            votes[c] += inside.float()
            cv2.rectangle(vis_crop, (int(bx0), int(by0)), (int(bx1), int(by1)), COLORS[c], 2)
            cv2.putText(vis_crop, "%s %.2f" % (CLASSES[c], score), (int(bx0), max(14, int(by0) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[c], 2)
        panels.append((case["names"][i], vis_crop, crop[:, :, ::-1].copy(), uc, vc, s))
        print("view %s: %s" % (case["names"][i], ", ".join("%s %.2f" % (CLASSES[c], sc) for sc, c, _ in keep) or "nothing"), flush=True)

    # area of the head's surface that every vertex stands for (a third of its faces)
    tri = V[Fc]
    fa = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=-1)
    va = torch.zeros(len(V), device=dev).index_add_(0, Fc.reshape(-1), (fa / 3).repeat_interleave(3))
    head_area = float(va[head].sum())
    cls = torch.zeros(len(V), dtype=torch.int8, device=dev)
    for c, name in enumerate(CLASSES):
        ok = (votes[c] >= args.min_votes) & (votes[c] >= args.min_share * looks.clamp_min(1))
        share = float(va[ok].sum()) / head_area
        if share > args.max_area[c]:
            print("%s: marked %.1f%% of the head, more than %.1f%% -> dropped (not the part itself)" % (name, 100 * share, 100 * args.max_area[c]))
            continue
        if share < args.min_area:
            print("%s: only %d vertices (%.2f%% of the head) got enough votes -> left as fur" % (name, int(ok.sum()), 100 * share))
            continue
        cls[ok] = c + 1
        print("%s: %d vertices, %.2f%% of the head's surface, votes median %.0f of %.0f views" % (
            name, int(ok.sum()), 100 * share, float(votes[c][ok].median()) if ok.any() else 0, float(looks[ok].median()) if ok.any() else 0))

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "bare.npz"), vert_class=cls.cpu().numpy(), classes=np.array(CLASSES),
             votes=votes.cpu().numpy(), looks=looks.cpu().numpy())
    tiles = []
    for name, boxes, plain, uc, vc, s in panels:
        for c in range(len(CLASSES)):
            sel = s & (cls == c + 1)
            for x, y in zip(uc[sel].tolist(), vc[sel].tolist()):
                cv2.circle(plain, (int(x), int(y)), 2, COLORS[c], -1)
        t = np.concatenate([boxes, plain], 0)
        cv2.putText(t, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        tiles.append(cv2.resize(t, (300, 600), interpolation=cv2.INTER_AREA))
    if tiles:
        cv2.imwrite(os.path.join(args.out, "bare.jpg"), np.concatenate(tiles, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(os.path.join(args.out, "bare.npz"))


if __name__ == "__main__":
    main()
