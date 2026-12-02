"""Fetch real, high-resolution CAMERA photos of (mostly Indian) cars and plates from Wikimedia Commons.

STATUS 2026-11-25 - DOES NOT WORK AS-IS: the category / image-info API phase runs (152 CC-licensed candidates were found), but Wikimedia's image
servers (upload.wikimedia.org) answered HTTP 429 to almost every bulk download from a generic user-agent; their policy asks bulk clients to
identify themselves with contact details, which an operator must add deliberately (this repo does not invent or embed anyone's). Nothing was
downloaded. Kept as a starting point; bona fide real-camera car photos are still the thinnest part of the recapture data.

Why: the recapture detector needs bona fide examples that look like what the app sees - photos taken by real cameras
and phones, at 1.5-4 MP - and the Open Images set on disk is 640px Flickr renditions (Flickr also rate-limits bulk
originals). Commons has CC-licensed photos of Indian vehicles and registration plates.

Politeness: one request per ~1.2 s, `Retry-After` honoured, a generic user-agent. Licences kept: CC0 / public domain /
CC BY / CC BY-SA (anything else is skipped). ATTRIBUTION.csv records author + licence + page URL for EVERY image
kept - CC BY / BY-SA require it; share-alike applies to the images, so keep them out of anything redistributed.

    python -I scripts/fetch_commons_cars.py --out data/commons_cars --n 260
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

UA = {"User-Agent": "vinplate-research/1.0 (bulk fetch of CC-licensed car photos for a recapture detector)"}
API = "https://commons.wikimedia.org/w/api.php"
SEEDS = ["License plates of India", "Automobiles of India", "Vehicle registration plates of India", "Cars of India", "Taxis of India", "Auto rickshaws in India"]
OK_LICENSE = re.compile(r"^(CC0|Public domain|PD|CC[- ]BY(-SA)?[- ]\d(\.\d)?|CC BY(-SA)? \d)", re.I)
_last = [0.0]


def polite_get(url: str, timeout: int = 60) -> bytes:
    for attempt in range(6):
        wait = 1.2 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(float(e.headers.get("Retry-After", 10 + 10 * attempt)))
                continue
            raise
    raise RuntimeError("giving up after repeated 429s: " + url)


def api(**p) -> dict:
    p["format"] = "json"
    return json.loads(polite_get(API + "?" + urllib.parse.urlencode(p)))


def members(cat: str, kind: str, limit: int = 500) -> list[str]:
    out: list[str] = []
    cont = {}
    while len(out) < limit:
        r = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype=kind, cmlimit="500", **cont)
        out += [m["title"] for m in r["query"]["categorymembers"]]
        if "continue" not in r:
            break
        cont = {"cmcontinue": r["continue"]["cmcontinue"]}
    return out[:limit]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=260)
    ap.add_argument("--min-width", type=int, default=1600)
    ap.add_argument("--thumb", type=int, default=2400, help="server-side scaled width to download (phone-photo scale)")
    ap.add_argument("--depth", type=int, default=2)
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)

    # 1. collect candidate file titles breadth-first through the category tree
    files: list[str] = []
    seen_cat: set[str] = set()
    frontier = list(SEEDS)
    for depth in range(a.depth + 1):
        nxt = []
        for cat in frontier:
            if cat in seen_cat or len(files) >= a.n * 6:
                continue
            seen_cat.add(cat)
            try:
                files += [t for t in members(cat, "file", 400) if t not in files and re.search(r"\.(jpe?g)$", t, re.I)]
                if depth < a.depth:
                    nxt += [t.removeprefix("Category:") for t in members(cat, "subcat", 60)]
            except Exception as e:
                print("  category failed:", cat, type(e).__name__, flush=True)
        frontier = nxt
        print(f"depth {depth}: {len(files)} candidate files, {len(seen_cat)} categories", flush=True)

    # 2. image info (size, licence, author) in batches of 40 titles
    cands = []
    for i in range(0, len(files), 40):
        batch = files[i:i + 40]
        try:
            r = api(action="query", titles="|".join(batch), prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=str(a.thumb))
        except Exception as e:
            print("  imageinfo batch failed:", type(e).__name__, flush=True)
            continue
        for pg in r.get("query", {}).get("pages", {}).values():
            ii = (pg.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") != "image/jpeg" or ii.get("width", 0) < a.min_width:
                continue
            md = ii.get("extmetadata", {})
            lic = md.get("LicenseShortName", {}).get("value", "")
            if not OK_LICENSE.match(lic.strip()):
                continue
            author = re.sub(r"<[^>]+>", "", html.unescape(md.get("Artist", {}).get("value", ""))).strip()[:120]
            cands.append({"id": pg["pageid"], "title": pg["title"], "url": ii.get("thumburl") or ii["url"], "w": ii["width"], "h": ii["height"],
                          "license": lic, "author": author, "page": ii.get("descriptionurl", "")})
        if len(cands) >= a.n * 2:
            break
    print(f"{len(cands)} candidates with an accepted licence and width >= {a.min_width}", flush=True)

    # 3. download
    kept = []
    for c in cands:
        if len(kept) >= a.n:
            break
        try:
            blob = polite_get(c["url"], 90)
            im = Image.open(io.BytesIO(blob))
            im.load()
            if min(im.size) < 900:
                continue
            (a.out / "images" / f"{c['id']}.jpg").write_bytes(blob)
            kept.append(c)
            if len(kept) % 20 == 0:
                print(f"  {len(kept)} images", flush=True)
        except Exception as e:
            print("  skip", c["title"][:60], type(e).__name__, flush=True)
    with open(a.out / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PageID", "Title", "Author", "License", "Page", "Width", "Height"])
        for c in kept:
            w.writerow([c["id"], c["title"], c["author"], c["license"], c["page"], c["w"], c["h"]])
    print(f"done: {len(kept)} images -> {a.out}/images (+ ATTRIBUTION.csv)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
