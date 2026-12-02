"""How well does the on-device screen detector find screens, and how often does it cry wolf on car photos?

    python -I -X utf8 eval/devices_eval.py --model data/models_dl/yolox/yolox_tiny.onnx \
        --devices data/openimages_devices --cars data/openimages/images [--extra-neg DIR ...] [--extra-pos DIR ...]

Positives: Open Images validation photos with a ground-truth laptop / monitor / TV / phone / tablet box.
Negatives: real car photos (no screen of interest). Reports recall by the size of the largest GT device
(a screen that fills the frame is the case that matters for a replay attack) and the false-alarm rate at several
score thresholds. Real photos of phone screens showing a plate do NOT exist in this set: this measures the
detector, not the attack.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vinplate.authenticity.devices import DeviceDetector, device_evidence  # noqa: E402
from vinplate.runtime import make_session  # noqa: E402


def load(p: Path):
    try:
        return np.asarray(Image.open(p).convert("RGB"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--devices", type=Path, required=True)
    ap.add_argument("--cars", type=Path, required=True)
    ap.add_argument("--extra-pos", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-neg", type=Path, nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=400)
    a = ap.parse_args()
    det = DeviceDetector(session=make_session(a.model, "cpu"))

    gt = defaultdict(list)
    with open(a.devices / "boxes.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            x0, x1, y0, y1 = (float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            gt[r["ImageID"]].append((r["Label"], (x1 - x0) * (y1 - y0)))

    rows = []
    t0 = time.time()
    for iid, boxes in list(gt.items())[: a.limit]:
        im = load(a.devices / "images" / f"{iid}.jpg")
        if im is None:
            continue
        ev = device_evidence(det.detect(im))
        top = max((d.score for d in ev.devices), default=0.0)
        rows.append({"id": iid, "max_area": max(b[1] for b in boxes), "top": top, "score": ev.score, "labels": sorted({b[0] for b in boxes})})
    ms = (time.time() - t0) / max(1, len(rows)) * 1000
    print(f"positives: {len(rows)} photos with a GT device ({ms:.0f} ms/photo incl. decode)")

    def neg_scores(folders):
        out = []
        for folder in folders:
            for p in sorted(Path(folder).glob("*.[jp][pn]g"))[: a.limit]:
                im = load(p)
                if im is None:
                    continue
                ev = device_evidence(det.detect(im))
                out.append((p.name, max((d.score for d in ev.devices), default=0.0), ev.score, [d.label for d in ev.devices]))
        return out

    cars = neg_scores([a.cars])
    print(f"negatives (cars): {len(cars)}")
    for thr in (0.30, 0.45, 0.60, 0.75):
        fa = np.mean([c[1] >= thr for c in cars]) if cars else float("nan")
        print(f"  false alarm on cars at device score >= {thr:.2f}: {fa:6.1%}")
    print("  cars flagged (score>=0.45):", [(c[0], round(c[1], 2), c[3]) for c in cars if c[1] >= 0.45][:8])

    print("\nrecall on photos with a GT device, by the largest GT device's share of the frame:")
    print(f"{'GT device area':>16s} {'n':>5s} " + " ".join(f"{'>=%.2f' % t:>7s}" for t in (0.30, 0.45, 0.60)) + f" {'PA score>=1.0':>14s}")
    for lo, hi in ((0.0, 0.05), (0.05, 0.15), (0.15, 0.35), (0.35, 1.01)):
        sel = [r for r in rows if lo <= r["max_area"] < hi]
        if not sel:
            continue
        print(f"{lo:>6.2f}-{hi:<8.2f} {len(sel):5d} " + " ".join(f"{np.mean([r['top'] >= t for r in sel]):7.1%}" for t in (0.30, 0.45, 0.60)) +
              f" {np.mean([r['score'] >= 1.0 for r in sel]):14.1%}")
    prom = [r for r in rows if r["max_area"] >= 0.15]
    print(f"\nprominent devices (>=15% of frame): n={len(prom)}  detected@0.30 {np.mean([r['top'] >= 0.30 for r in prom]):.1%}  detected@0.45 {np.mean([r['top'] >= 0.45 for r in prom]):.1%}")
    by_label = defaultdict(list)
    for r in prom:
        for lab in r["labels"]:
            by_label[lab].append(r["top"] >= 0.30)
    print("  by GT class (>=15% frame, detected@0.30):", {k: f"{np.mean(v):.0%} (n={len(v)})" for k, v in by_label.items()})

    for folder in a.extra_pos:
        ev = [max((d.score for d in device_evidence(det.detect(im)).devices), default=0.0) for p in sorted(folder.glob("**/*.[jp][pn]g"))[: a.limit] if (im := load(p)) is not None]
        print(f"extra positives {folder}: n={len(ev)} detected@0.30 {np.mean([v >= .30 for v in ev]):.1%}  @0.45 {np.mean([v >= .45 for v in ev]):.1%}")
    for folder in a.extra_neg:
        ev = [max((d.score for d in device_evidence(det.detect(im)).devices), default=0.0) for p in sorted(folder.glob("**/*.[jp][pn]g"))[: a.limit] if (im := load(p)) is not None]
        print(f"extra negatives {folder}: n={len(ev)} flagged@0.30 {np.mean([v >= .30 for v in ev]):.1%}  @0.45 {np.mean([v >= .45 for v in ev]):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
