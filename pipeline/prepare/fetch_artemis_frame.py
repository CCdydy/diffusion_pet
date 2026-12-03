"""Fetch one frame of the public ARTEMIS DFA dataset (the multi-view renders NeuralFur uses) without downloading the
whole archive:

    python pipeline/prepare/fetch_artemis_frame.py --zip fox.zip --motion walk --frame 0 --out <raw dir>

Writes <raw dir>/CamPose.inf, <raw dir>/Intrinsic.inf and <raw dir>/img/<motion>/<frame>/img_%04d.png (+ _alpha.png),
the layout patchlocks/deploy/import_artemis_dfa.py reads, plus download_manifest.json (archive members, sizes, CRC32).

The share is the "DFA datasets" link of the ARTEMIS README (github.com/HaiminLuo/Artemis). Opening it anonymously
gives a session cookie; files then come from SharePoint's download.aspx, which honours HTTP Range requests, so only
the zip's central directory and the selected members are transferred (about 35 MB per frame). Every member is
checked against the CRC32 of the zip directory. Nothing is uploaded and no cookie is written to disk.
"""
import argparse
import fnmatch
import io
import json
import os
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

SHARE = ("https://shanghaitecheducn-my.sharepoint.com/:f:/g/personal/luohm_shanghaitech_edu_cn/"
         "Et60lJpJdp5DoyQF7uzP6jgB_JEW4LIHixAyXEiVhHT3Vw?e=d09jtz")
SITE = "https://shanghaitecheducn-my.sharepoint.com/personal/luohm_shanghaitech_edu_cn"
FOLDER = "/personal/luohm_shanghaitech_edu_cn/Documents/datasets/Artemis/dataset"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) dataset-fetch"}


class Share:
    def __init__(self):
        self.login()

    def login(self):
        s = requests.Session()
        s.headers.update(UA)
        s.get(SHARE, timeout=60).raise_for_status()
        if "FedAuth" not in s.cookies:
            raise RuntimeError("the ARTEMIS share did not hand out a session cookie")
        self.s = s

    def files(self):
        r = self.s.get("%s/_api/web/GetFolderByServerRelativeUrl('%s')/Files" % (SITE, FOLDER),
                       headers={"Accept": "application/json;odata=nometadata"}, timeout=60)
        r.raise_for_status()
        return {f["Name"]: int(f["Length"]) for f in r.json()["value"]}

    def url(self, name):
        return "%s/_layouts/15/download.aspx?SourceUrl=%s" % (SITE, requests.utils.quote(FOLDER + "/" + name, safe=""))

    def range(self, name, a, b):
        """Bytes a..b-1 of a file in the share; logs in again if the cookie expired."""
        for attempt in range(6):
            try:
                r = self.s.get(self.url(name), headers={"Range": "bytes=%d-%d" % (a, b - 1)}, timeout=120)
                if r.status_code in (401, 403) or "login" in r.url:
                    self.login()
                    continue
                if r.status_code != 206:
                    raise IOError("HTTP %d for %s bytes %d-%d" % (r.status_code, name, a, b))
                return r.content
            except (requests.RequestException, IOError) as e:
                if attempt == 5:
                    raise
                print("  retry %s %d-%d: %s" % (name, a, b, e), flush=True)
                time.sleep(3 * (attempt + 1))


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file with one read-ahead window (enough for zipfile's directory reads)."""

    def __init__(self, share, name, size, ahead=1 << 20):
        self.sh, self.name, self.size, self.pos, self.ahead = share, name, size, 0, ahead
        self.b0, self.buf, self.transferred = 0, b"", 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        a, b = self.pos, self.pos + n
        if not (self.b0 <= a and b <= self.b0 + len(self.buf)):
            e = min(self.size, max(b, a + self.ahead))
            self.b0, self.buf = a, self.sh.range(self.name, a, e)
            self.transferred += len(self.buf)
        out = self.buf[a - self.b0:b - self.b0]
        self.pos = b
        return out

    def readinto(self, mv):
        d = self.read(len(mv))
        mv[:len(d)] = d
        return len(d)


def relative_name(member):
    """Archive member -> path under the raw dir: drop the top-level animal folder, keep img/<motion>/<frame>/..."""
    parts = member.split("/")
    if "img" in parts:
        return "/".join(parts[parts.index("img"):])
    return parts[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="archive in the share, e.g. fox.zip, beagle_dog.zip")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    manifest_path = os.path.join(out, "download_manifest.json")
    if os.path.exists(manifest_path):
        m = json.load(open(manifest_path))
        paths = [(os.path.join(out, f["path"]), f["bytes"]) for f in m["files"]]
        if (m.get("archive"), m.get("motion"), m.get("frame")) == (a.zip, a.motion, a.frame) and all(
                os.path.exists(p) and os.path.getsize(p) == n for p, n in paths):
            print("already fetched:", out)
            return
    sh = Share()
    sizes = sh.files()
    if a.zip not in sizes:
        raise SystemExit("%s is not in the share; available: %s" % (a.zip, ", ".join(sorted(sizes))))
    rf = RangeFile(sh, a.zip, sizes[a.zip])
    z = zipfile.ZipFile(rf)
    frame_pat = "*/img/%s/%d/*" % (a.motion, a.frame)
    pick = []
    for i in z.infolist():
        if i.is_dir():
            continue
        depth = i.filename.count("/")
        if os.path.basename(i.filename) in ("CamPose.inf", "Intrinsic.inf") and depth <= 1:
            pick.append(i)
        elif fnmatch.fnmatch(i.filename, frame_pat) and os.path.dirname(i.filename).endswith("img/%s/%d" % (a.motion, a.frame)):
            pick.append(i)
    names = [relative_name(i.filename) for i in pick]
    if "CamPose.inf" not in names or "Intrinsic.inf" not in names or not any(n.startswith("img/") for n in names):
        raise SystemExit("frame img/%s/%d or the camera files not found in %s" % (a.motion, a.frame, a.zip))
    print("%s: %d members of %d (%.1f MB) for img/%s/%d" % (a.zip, len(pick), len(z.infolist()),
                                                           sum(i.compress_size for i in pick) / 1e6, a.motion, a.frame), flush=True)

    def one(i):
        rel = relative_name(i.filename)
        assert ".." not in rel.split("/") and not rel.startswith("/"), i.filename
        raw = sh.range(a.zip, i.header_offset, i.header_offset + 30 + 1024 + i.compress_size)
        assert raw[:4] == b"PK\x03\x04", i.filename
        n, m = int.from_bytes(raw[26:28], "little"), int.from_bytes(raw[28:30], "little")
        data = raw[30 + n + m:30 + n + m + i.compress_size]
        if i.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompressobj(-15).decompress(data)
        elif i.compress_type != zipfile.ZIP_STORED:
            raise ValueError("compression %d in %s" % (i.compress_type, i.filename))
        if len(data) != i.file_size or zlib.crc32(data) != i.CRC:
            raise IOError("size/CRC mismatch for %s" % i.filename)
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            f.write(data)
        os.replace(dst + ".tmp", dst)
        return {"archive_member": i.filename, "path": rel, "bytes": i.file_size, "crc32": "%08x" % i.CRC}

    with ThreadPoolExecutor(a.workers) as ex:
        records = sorted(ex.map(one, pick), key=lambda r: r["path"])
    json.dump({"source_share": SHARE, "archive": a.zip, "archive_bytes": sizes[a.zip], "motion": a.motion,
               "frame": a.frame, "files": records}, open(manifest_path, "w"), indent=1)
    print("fetched %d files -> %s" % (len(records), out), flush=True)


if __name__ == "__main__":
    main()
