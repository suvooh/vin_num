"""Build the PAD v2 patch banks (train / val / test / test_dev) from the real recapture sets.

    python -I -X utf8 scripts/build_pad_bank.py --out data/pad_bank --workers 6

Each bank is an .npz: x uint8 [N,96,96,3], y (1 = screen/print attack), src (source name), kind, group, image (the
image index the patch came from, so image-level scores can be aggregated exactly like the app does with 4 patches).
Sources: see training/pad2_data.py. Everything is untrusted content, decoded with Pillow only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.pad2_data import Item, build_index, load_rgb, multiscale_patches, sim_attack, to_deploy_scale  # noqa: E402

# (draws, patches per scale) by source: hires sources are visited `draws` times at different deployment scales, each draw gives
# `k` patches at EACH of the native, 1/2 and 1/4 scale views (see pad2_data.multiscale_patches)
PER_IMAGE = {"uhdm": (5, 3), "oi_hires": (3, 3), "commons": (3, 3), "oi_low": (1, 4), "fas_kainyyy": (1, 3), "fas_secondlife": (3, 3)}
SIM_PER_SOURCE_IMAGE = 3        # simulated attacks made from each hires TRAIN/VAL image (capped, one source among many)


def work(job):
    item: Item = Item(**job["item"])
    rng = np.random.default_rng(job["seed"])
    img = load_rgb(item.path)
    if img is None or min(img.shape[:2]) < 96:
        return []
    out = []
    draws, k = PER_IMAGE[item.source]
    for d in range(draws if item.hires else 1):
        im = to_deploy_scale(img, rng, item.hires)
        for p, sc in multiscale_patches(im, k, rng):
            out.append((p, item.label, item.source, item.kind, item.group, job["idx"], sc))
    if job["sim"] and item.hires and item.label == 0:
        for _ in range(SIM_PER_SOURCE_IMAGE):
            im = to_deploy_scale(img, rng, True)
            s = sim_attack(im, rng)
            if s is not None:
                for p, sc in multiscale_patches(s, 3, rng, scales=(1.0,), jpeg=False):
                    out.append((p, 1, "sim", "screen", item.group + ":sim", job["idx"], sc))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--real", type=Path, default=Path("data/pad_real"))
    ap.add_argument("--oi-hires", type=Path, default=Path("data/openimages_hires/images"))
    ap.add_argument("--oi-low", type=Path, default=Path("data/openimages/images"))
    ap.add_argument("--commons", type=Path, default=Path("data/commons_cars/images"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--only-cleared", action="store_true", help="skip sources whose MANIFEST says train_ok=False (a shippable-weights bank)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    items = build_index(a.real, a.oi_hires, a.oi_low, allow_unverified=not a.only_cleared, commons=a.commons if a.commons.is_dir() else None)
    print(f"{len(items)} images indexed:", dict(Counter((i.source, i.label, i.split) for i in items)), flush=True)
    (a.out / "index.json").write_text(json.dumps([i.as_dict() for i in items]), "utf8")

    banks: dict[str, list] = defaultdict(list)
    t0 = time.time()
    jobs = [{"item": i.as_dict(), "seed": a.seed * 100003 + n, "sim": (not a.no_sim) and i.split in ("train", "val"), "idx": n} for n, i in enumerate(items)]
    with ProcessPoolExecutor(a.workers) as ex:
        for n, res in enumerate(ex.map(work, jobs, chunksize=4)):
            split = items[n].split
            banks[split].extend(res)
            if (n + 1) % 200 == 0:
                print(f"  {n + 1}/{len(items)} images  ({time.time() - t0:.0f}s)", flush=True)
    for split, rows in banks.items():
        x = np.stack([r[0] for r in rows])
        np.savez(a.out / f"bank_{split}.npz", x=x, y=np.array([r[1] for r in rows], np.int8), src=np.array([r[2] for r in rows]),
                 kind=np.array([r[3] for r in rows]), group=np.array([r[4] for r in rows]), image=np.array([r[5] for r in rows], np.int32), scale=np.array([r[6] for r in rows], np.float32))
        c = Counter((r[2], r[1]) for r in rows)
        print(f"bank_{split}: {len(rows)} patches  {dict(c)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
