"""Fetch Open Images validation photos that contain display devices (laptop, monitor, TV, phone, tablet),
with their boxes, to measure the on-device "is a screen in the photo?" detector.

Same licence handling as fetch_openimages_cars.py: only plain CC BY 2.0 rows are kept and
ATTRIBUTION.csv is written next to the images. Output (untrusted content, decode with Pillow only):

    <out>/images/<ImageID>.jpg
    <out>/boxes.csv     ImageID,Label,XMin,XMax,YMin,YMax,IsGroupOf   (normalised 0..1)
    <out>/ATTRIBUTION.csv

    python -I scripts/fetch_openimages_devices.py --out data/openimages_devices --n 300
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

BASE = "https://storage.googleapis.com/openimages"
CLASSES = {"Laptop", "Computer monitor", "Television", "Mobile phone", "Tablet computer"}


def get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "vinplate-research"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cache", type=Path, default=Path("data/openimages"), help="folder that already holds classes.csv / val_bbox.csv / val_images.csv")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)

    with open(a.cache / "classes.csv", newline="", encoding="utf-8") as f:
        mid2name = {row[0]: row[1] for row in csv.reader(f)}
    want = {m for m, n in mid2name.items() if n in CLASSES}
    boxes: dict[str, list[dict]] = defaultdict(list)
    with open(a.cache / "val_bbox.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["LabelName"] in want and row["Confidence"] == "1":
                boxes[row["ImageID"]].append({**row, "Label": mid2name[row["LabelName"]]})
    print(f"{len(boxes)} validation images contain a device box", flush=True)

    rows = []
    with open(a.cache / "val_images.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] in boxes and r["License"].rstrip("/").endswith("licenses/by/2.0"):
                rows.append(r)
    print(f"{len(rows)} are plain CC BY 2.0", flush=True)
    rows = rows[: a.n * 2]

    def grab(r):
        for key in ("Thumbnail300KURL", "OriginalURL"):
            url = r.get(key)
            if not url:
                continue
            for attempt in range(3):
                try:
                    blob = get(url, 25)
                    im = Image.open(io.BytesIO(blob))
                    im.load()
                    if min(im.size) < 200:
                        break
                    (a.out / "images" / f"{r['ImageID']}.jpg").write_bytes(blob)
                    time.sleep(0.1)
                    return r
                except urllib.error.HTTPError as e:
                    if e.code == 429:
                        time.sleep(2 + 3 * attempt)
                        continue
                    break
                except Exception:
                    break
        return None

    kept = []
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(grab, rows):
            if r:
                kept.append(r)
                if len(kept) % 50 == 0:
                    print(f"  {len(kept)} images", flush=True)
            if len(kept) >= a.n:
                break
    with open(a.out / "boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ImageID", "Label", "XMin", "XMax", "YMin", "YMax", "IsGroupOf"])
        for r in kept:
            for b in boxes[r["ImageID"]]:
                w.writerow([r["ImageID"], b["Label"], b["XMin"], b["XMax"], b["YMin"], b["YMax"], b["IsGroupOf"]])
    with open(a.out / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ImageID", "Author", "Title", "AuthorProfileURL", "OriginalLandingURL", "License"])
        for r in kept:
            w.writerow([r["ImageID"], r["Author"], r["Title"], r["AuthorProfileURL"], r["OriginalLandingURL"], r["License"]])
    print(f"done: {len(kept)} images -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
