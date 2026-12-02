"""Fetch REAL screen / print recapture data for presentation-attack (PAD) work.

Why: the first recapture model was trained on a simulator only and scored a real monitor photo 0.003
(see docs/LIVENESS.md). Real recaptures from many displays and cameras are the missing ingredient.

Sources (all public on the Hugging Face Hub; the licence is whatever the uploader TAGGED - the upstream
terms are NOT verified, so every source is registered in licenses/assets.json as `review` and
`train_ok=False` until someone clears it; train_pad2.py `--sources` decides what a model may see):

  fas_kainyyy   Kainyyy/face-anti-spoof       live + spoof frames, device names in the file names
                                              (monitors / phones as display AND as camera) -> held-out-device splits
  fas_secondlife secondlife-ai/anti-spoofing  real person / printed / screen / unknown (tag: apache-2.0)
  uhdm          leegwang/uhdm                 4K phone photos of screens + their clean source (tag: apache-2.0);
                                              the zip is 48 GB, so a SUBSET is read with HTTP range requests

Everything under --out is untrusted content: decode it only with Pillow, read it with `python -I`.

    python -I scripts/fetch_pad_data.py --out data/pad_real --what fas_kainyyy fas_secondlife
    python -I scripts/fetch_pad_data.py --out data/pad_real --what uhdm --uhdm-pairs 160
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


# ------------------------------------------------------------------ HTTP range access to a big zip
class RangeFile(io.RawIOBase):
    """Seekable read-only file over an HTTP URL that supports Range requests (with a small block cache)."""

    BLOCK = 4 << 20

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "vinplate-research"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1])
        self._cache: dict[int, bytes] = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, idx: int) -> bytes:
        if idx not in self._cache:
            a = idx * self.BLOCK
            b = min(self.size, a + self.BLOCK) - 1
            for attempt in range(4):
                try:
                    req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "vinplate-research"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        self._cache[idx] = r.read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 + 3 * attempt)
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[idx]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, self.BLOCK)
            blk = self._block(idx)
            take = blk[off : off + n]
            if not take:
                break
            out += take
            self.pos += len(take)
            n -= len(take)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def fetch_hf_snapshot(repo: str, out: Path, allow: list[str] | None = None) -> None:
    from huggingface_hub import snapshot_download

    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(out), allow_patterns=allow, max_workers=6)


def fetch_uhdm(out: Path, pairs: int, seed: int = 0) -> None:
    """A random subset of UHDM's training pairs: moire photo + clean ground truth, by HTTP range reads."""
    import random

    from huggingface_hub import hf_hub_url

    out.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url("leegwang/uhdm", "uhdm.zip", repo_type="dataset")
    rf = RangeFile(url)
    print(f"uhdm.zip is {rf.size / 1e9:.1f} GB; reading the central directory ...", flush=True)
    zf = zipfile.ZipFile(rf)
    names = [i for i in zf.infolist() if not i.is_dir()]
    print(f"{len(names)} members; first: {[n.filename for n in names[:6]]}", flush=True)
    names = [i for i in names if i.filename.startswith("test/test/")]   # 500 pairs, ~13 MB each; flat naming NNNN_gt / NNNN_moire
    (out / "_uhdm_members.txt").write_text("\n".join(f"{i.filename}\t{i.file_size}" for i in names), encoding="utf8")
    # pair a moire frame with its clean ground truth (names like  xxx_moire.jpg / xxx_gt.jpg)
    by_stem: dict[str, dict[str, zipfile.ZipInfo]] = {}
    for i in names:
        fn = i.filename
        low = fn.lower()
        if not low.endswith((".jpg", ".jpeg", ".png")):
            continue
        base = fn.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0]
        kind = "moire" if "moire" in low else ("gt" if ("_gt" in low or "/target" in low or "clear" in low or "/gt" in low) else None)
        if kind is None:
            continue
        key = stem.replace("_moire", "").replace("_gt", "")
        by_stem.setdefault(f"{fn.rsplit('/', 2)[0]}::{key}", {})[kind] = i
    full = [v for v in by_stem.values() if "moire" in v and "gt" in v]
    print(f"{len(full)} complete pairs found", flush=True)
    random.Random(seed).shuffle(full)
    (out / "moire").mkdir(parents=True, exist_ok=True)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    got = 0
    t0 = time.time()
    for v in full:
        if got >= pairs:
            break
        try:
            for kind, folder in (("moire", "moire"), ("gt", "clean")):
                info = v[kind]
                name = info.filename.rsplit("/", 1)[-1]
                dst = out / folder / name
                if not dst.exists():
                    dst.write_bytes(zf.read(info))
            got += 1
            if got % 10 == 0:
                print(f"  {got}/{pairs} pairs  ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # a truncated read must not poison the run
            print("  skip:", type(e).__name__, e, flush=True)
    print(f"uhdm: {got} pairs -> {out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--what", nargs="+", required=True, choices=["fas_kainyyy", "fas_secondlife", "uhdm"])
    ap.add_argument("--uhdm-pairs", type=int, default=160)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for w in a.what:
        t = time.time()
        if w == "fas_kainyyy":
            fetch_hf_snapshot("Kainyyy/face-anti-spoof", a.out / w)
            manifest[w] = {"repo": "Kainyyy/face-anti-spoof", "tag_licence": None}
        elif w == "fas_secondlife":
            fetch_hf_snapshot("secondlife-ai/anti-spoofing", a.out / w, allow=["realperson/*", "fake_screen/*", "fake_printed/*", "fake_unknown/*", "README.md"])
            manifest[w] = {"repo": "secondlife-ai/anti-spoofing", "tag_licence": "apache-2.0"}
        elif w == "uhdm":
            fetch_uhdm(a.out / w, a.uhdm_pairs)
            manifest[w] = {"repo": "leegwang/uhdm", "tag_licence": "apache-2.0"}
        manifest[w]["fetched_seconds"] = round(time.time() - t)
        manifest[w]["train_ok"] = False   # uploader-claimed licence, upstream unverified: dev/eval only until cleared
        print(f"== {w} done in {time.time() - t:.0f}s", flush=True)
    mp = a.out / "MANIFEST.json"
    old = json.loads(mp.read_text("utf8")) if mp.exists() else {}
    old.update(manifest)
    mp.write_text(json.dumps(old, indent=2), "utf8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
