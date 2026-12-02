"""PAD v2 data layer: index the REAL recapture sets, sample deployment-scale patches, build patch banks.

The v1 recapture model (PadNet) was trained on a simulator only and scored a real monitor photo 0.003. The data
rules that follow from that failure (and from "pooling two vintages makes the vintage the label"):

* Real recaptures (UHDM phone photos of 4K screens, face-spoof replays of many displays) are the positives;
  the simulator is only ONE source among several and is capped.
* Every class must come from several sources, and every source must contribute BOTH classes where it can
  (UHDM: moire photo vs its clean source; face-spoof: live vs replay; ...). Remaining dataset signatures
  (JPEG tables, resolution, camera ISP) are attacked by re-encoding EVERY patch with a random JPEG quality,
  a random down-scale to deployment resolution, and a random sharpen/blur/noise - on both classes.
* Splits are by GROUP (a UHDM pair, a face-spoof display/camera combination, a Flickr photo), never by patch,
  and one test split holds out whole DISPLAYS the model never saw.
* A source that cannot be cleared for commercial use is flagged `train_ok=False` in its MANIFEST and is skipped
  unless `--allow-unverified` is passed (the licence note in licenses/assets.json explains why).

Everything read from data/ is untrusted content: decode with Pillow only.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PATCH = 96
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# face-spoof displays held out of training completely (a monitor / phone the model has never seen)
HOLDOUT_DISPLAYS = {"IIYAMAGB", "NEC90GX2", "SSM20B370", "G780"}


@dataclass
class Item:
    path: str
    label: int            # 1 = attack (screen / print), 0 = bona fide
    source: str           # uhdm | oi_hires | oi_low | fas_kainyyy | fas_secondlife
    kind: str             # screen | print | camera | digital
    group: str            # leak-free unit (pair id / display+camera / photo id)
    split: str            # train | val | test | test_dev
    hires: bool           # native size >= ~1400 px on the long side (can be down-scaled to deployment scale)

    def as_dict(self):
        return asdict(self)


def _h(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_of(group: str, test: float = 0.2, val: float = 0.1) -> str:
    u = _h(group)
    return "test" if u < test else ("val" if u < test + val else "train")


def _long_side(path) -> int:
    try:
        with Image.open(path) as im:
            return max(im.size)
    except Exception:
        return 0


def _images(folder: Path):
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                yield p


def build_index(root: Path, oi_hires: Path, oi_low: Path | None, allow_unverified: bool = True, commons: Path | None = None) -> list[Item]:
    items: list[Item] = []
    man = {}
    mp = root / "MANIFEST.json"
    if mp.exists():
        man = json.loads(mp.read_text("utf8"))

    def ok(name):  # a source that was not cleared is skipped unless the caller explicitly allows it
        return allow_unverified or man.get(name, {}).get("train_ok", False)

    # ---- UHDM: moire photo (attack) vs its clean source (digital)
    if ok("uhdm"):
        for p in _images(root / "uhdm" / "moire"):
            g = "uhdm:" + re.sub(r"_moire$", "", p.stem)
            items.append(Item(str(p), 1, "uhdm", "screen", g, split_of(g), True))
        for p in _images(root / "uhdm" / "clean"):
            g = "uhdm:" + re.sub(r"_gt$", "", p.stem)
            items.append(Item(str(p), 0, "uhdm", "digital", g, split_of(g), True))
    # ---- face-spoof (Kainyyy): both classes are camera captures; names carry <camera>_<display>_<source>
    if ok("fas_kainyyy"):
        base = root / "fas_kainyyy" / "largeCrowd-spoof"
        for lab, folder in ((0, "live"), (1, "spoof")):
            for p in _images(base / folder):
                m = re.match(r"(.+?)_id\d+_s\d+_\d+", p.stem)
                grp = m.group(1) if m else p.stem
                parts = grp.split("_")
                display = parts[1] if (lab == 1 and len(parts) >= 3) else ""
                g = f"fas:{lab}:{grp}"
                sp = "test_dev" if display in HOLDOUT_DISPLAYS else split_of(g)
                items.append(Item(str(p), lab, "fas_kainyyy", "screen" if lab else "camera", g, sp, False))
    # ---- face-spoof (secondlife): web-sourced, mixed attack types
    if ok("fas_secondlife"):
        base = root / "fas_secondlife"
        for folder, lab, kind in (("realperson", 0, "camera"), ("fake_screen", 1, "screen"), ("fake_printed", 1, "print")):
            for p in _images(base / folder):
                g = f"sl:{folder}:{p.stem}"
                items.append(Item(str(p), lab, "fas_secondlife", kind, g, split_of(g), _long_side(p) >= 1400))
    # ---- Open Images car photos: real camera captures (bona fide)
    for p in _images(oi_hires):
        g = "oi:" + p.stem
        items.append(Item(str(p), 0, "oi_hires", "camera", g, split_of(g), True))
    if commons is not None:                    # CC-licensed camera photos of (Indian) cars and plates from Wikimedia Commons
        for p in _images(commons):
            g = "cm:" + p.stem
            items.append(Item(str(p), 0, "commons", "camera", g, split_of(g), True))
    if oi_low is not None:
        for p in _images(oi_low):
            g = "oil:" + p.stem
            items.append(Item(str(p), 0, "oi_low", "camera", g, split_of(g), False))
    return items


# ---------------------------------------------------------------------------- pixel pipeline
def load_rgb(path: str, max_side: int | None = None) -> np.ndarray | None:
    try:
        im = Image.open(path)
        im.draft("RGB", (max_side, max_side) if max_side else None)   # JPEG DCT-domain down-scale: much faster on 4K files
        im = im.convert("RGB")
    except Exception:
        return None
    return np.asarray(im)


def to_deploy_scale(img: np.ndarray, rng: np.random.Generator, hires: bool) -> np.ndarray:
    """Down-scale a high-resolution source to a deployment-like resolution (a phone still of ~1080p..4K whose
    long side we map to 1280..2560 px, i.e. 0.5..1 phone-px per source-px region) and add the post-processing a
    phone ISP applies (unsharp). Low-resolution sources are left alone (up-scaling would invent blur)."""
    if hires:
        h, w = img.shape[:2]
        target = float(rng.choice([1280, 1600, 1920, 1920, 2560]))
        long_side = max(h, w)
        if long_side > target:
            s = target / long_side
            im = Image.fromarray(img).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
            img = np.asarray(im)
    if rng.random() < 0.5:
        r, pct = float(rng.uniform(0.6, 1.6)), int(rng.integers(30, 120))
        img = np.asarray(Image.fromarray(img).filter(ImageFilter.UnsharpMask(radius=r, percent=pct, threshold=2)))
    return img


def jpeg_roundtrip(img: np.ndarray, q: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=q, subsampling=int(0 if q > 85 else 2))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def textured_origins(g: np.ndarray, size: int, k: int, rng: np.random.Generator, pool: int = 40) -> list[tuple[int, int]]:
    """k non-overlapping textured top-left corners (std of the green channel), like the app's pickPatches but with
    a little randomness so one image does not always yield the same patches."""
    h, w = g.shape
    if h < size or w < size:
        return []
    step = size // 2
    cands = []
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            cands.append((float(g[y:y + size:3, x:x + size:3].std()), x, y))
    cands.sort(reverse=True)
    cands = cands[: max(pool, 4 * k)]
    rng.shuffle(cands)
    out: list[tuple[int, int]] = []
    for _, x, y in cands:
        if all(abs(x - a) >= size or abs(y - b) >= size for a, b in out):
            out.append((x, y))
        if len(out) == k:
            break
    return out


def patches_from(img: np.ndarray, k: int, rng: np.random.Generator, jpeg: bool = True, size: int = PATCH) -> list[np.ndarray]:
    """k textured native-resolution patches. The image is JPEG re-encoded as a whole (random quality) BEFORE cropping, so the
    8x8 grid phase of every patch is random like on a real phone photo, and every source - attack or not - carries similar
    compression traces."""
    if jpeg:
        img = jpeg_roundtrip(img, int(rng.integers(62, 96)))
    g = img[..., 1].astype(np.float32)
    return [np.ascontiguousarray(img[y:y + size, x:x + size]) for x, y in textured_origins(g, size, k, rng)]


SCALES = (1.0, 0.5, 0.25)


def reduce_by(img: np.ndarray, f: int) -> np.ndarray:
    """Exact box average by an integer factor (Pillow's Image.reduce): the 1/2 and 1/4 scale views."""
    return img if f == 1 else np.asarray(Image.fromarray(img).reduce(f))


def diverse_origins(g: np.ndarray, size: int, k: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """k non-overlapping patch corners spread over the TEXTURE distribution, flat to busy (green-channel std at random quantiles).
    The earlier picker took the k most textured patches: edges and text, where the broad bands of a moire pattern and a screen's
    smooth glare are least visible. Near-constant and clipped patches say nothing and are rejected."""
    h, w = g.shape
    if h < size or w < size:
        return []
    step = size // 2
    cands = []
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            tile = g[y:y + size:2, x:x + size:2]
            sd = float(tile.std())
            if sd < 1.5 or float(((tile < 3) | (tile > 252)).mean()) > 0.5:
                continue
            cands.append((sd, x, y))
    if not cands:
        return []
    cands.sort()
    out: list[tuple[int, int]] = []
    for q in rng.uniform(0.0, 1.0, size=k * 6):
        _, x, y = cands[min(len(cands) - 1, int(q * len(cands)))]
        if all(abs(x - a) >= size or abs(y - b) >= size for a, b in out):
            out.append((x, y))
        if len(out) == k:
            break
    return out


def multiscale_patches(img: np.ndarray, k: int, rng: np.random.Generator, scales=SCALES, jpeg: bool = True, size: int = PATCH) -> list[tuple[np.ndarray, float]]:
    """k patches at EACH scale (native, 1/2, 1/4 of the deployment-scale image): a 96 px patch of the 1/4-scale view spans a 384 px
    region, wide enough to hold a whole moire band. (patch, scale) pairs."""
    if jpeg:
        img = jpeg_roundtrip(img, int(rng.integers(62, 96)))
    out = []
    for s in scales:
        im = reduce_by(img, round(1 / s))
        if min(im.shape[:2]) < size + 8:
            continue
        g = im[..., 1].astype(np.float32)
        out += [(np.ascontiguousarray(im[y:y + size, x:x + size]), s) for x, y in diverse_origins(g, size, k, rng)]
    return out


def sim_attack(src: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """One simulated screen / print recapture of a 320x320 crop of `src` (synth.recapture), as an extra attack source."""
    from synth.recapture import print_recapture, screen_recapture

    h, w = src.shape[:2]
    if min(h, w) < 320:
        return None
    y, x = int(rng.integers(0, h - 319)), int(rng.integers(0, w - 319))
    crop = np.ascontiguousarray(src[y:y + 320, x:x + 320])
    return (screen_recapture(crop, rng)[0] if rng.random() < 0.7 else print_recapture(crop, rng)[0])
