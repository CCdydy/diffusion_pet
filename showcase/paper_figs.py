"""Figures of the PatchLocks paper for the project page, as web pictures (any environment with OpenCV; pdftoppm).

    python showcase/paper_figs.py --src <paper source folder, the one with Figures/> --out <site dir>

Writes <site dir>/assets/paper/<name>.webp from the paper's own figure files (PDF figures are rasterized with pdftoppm at
the width given below, then encoded as WebP). Reads only, writes under --out.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2

# page name -> (figure file in Figures/, width in pixels)
FIGS = {
    "teaser": ("paper1108/fig1_cover2.pdf", 1100),
    "overview": ("pipeline_v9.png", 2400),
    "nf_compare": ("paper1108/fig3_nf_compare_3x1b.pdf", 2000),
    "nf_zoom": ("paper1108/fig_nfzoom_b1.pdf", 2000),
    "length": ("paper1108/lenmap_2col_v3.pdf", 2000),
    "seams": ("paper1108/seam_detail_v4.pdf", 1100),
    "patches": ("paper1108/patch_fans_3rows.pdf", 2000),
    "fur_detail": ("paper1108/supp_fur_detail.pdf", 2000),
}


def raster(path, width, tmp):
    """The first page of a PDF figure (or a bitmap figure) as a BGR picture, width pixels wide."""
    if path.lower().endswith(".pdf"):
        out = os.path.join(tmp, "page")
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", str(width), "-scale-to-y", "-1", path, out], check=True)
        img = cv2.imread(out + ".png", cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img.shape[1] > width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="paper source folder (holds Figures/)")
    ap.add_argument("--out", required=True, help="site dir; pictures go to <out>/assets/paper/")
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()
    out = os.path.join(a.out, "assets", "paper")
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp()
    try:
        for name, (rel, width) in FIGS.items():
            img = raster(os.path.join(a.src, "Figures", rel), width, tmp)
            dst = os.path.join(out, name + ".webp")
            cv2.imwrite(dst, img, [cv2.IMWRITE_WEBP_QUALITY, a.quality])
            print("%-11s %4d x %4d  %5.0f KB  <- %s" % (name, img.shape[1], img.shape[0], os.path.getsize(dst) / 1024, rel))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
