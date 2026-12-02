"""Image-level evaluation of recapture (PAD) models on REAL held-out data, split by device / group.

    python -I -X utf8 eval/pad_real_eval.py --index data/pad_bank/index.json --model build_pad/pad_int8.onnx --name PadNet-v1
    python -I -X utf8 eval/pad_real_eval.py --index ... --model runs/pad2/pad2_fp32.onnx --name PadNet-v2 --threshold-from val

What it reports (per split and per source, so a good average cannot hide a failing display):
  AUC          attack vs bona fide inside the split
  APCER@BPCER  share of attacks accepted when the threshold lets 5% / 10% of bona fide images through as attacks
               (the threshold is chosen on the `val` split, then FROZEN: it is the number a deployment would see)
The aggregation is the app's: 4 textured native-resolution 96x96 patches, image score = sigmoid(mean logit).
High-resolution sources are down-scaled to ~1920 px on the long side first (deployment scale).
Read the numbers as "how well does it transfer to real recaptures it has not seen" - NOT as field accuracy: the
real target (OnePlus 8T through the app, Indian plates) is not in these sets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.pad2_data import load_rgb  # noqa: E402
from vinplate.authenticity import padpatches  # noqa: E402
from vinplate.runtime import make_session  # noqa: E402


def det_patches(path: str, hires: bool):
    """(native, quarter) patch groups of one image, exactly as the app cuts them (vinplate.authenticity.padpatches; no plate region in
    these datasets, so the native group comes from the whole frame). Either may be None when the image is too small for that view."""
    img = load_rgb(path)
    if img is None:
        return None
    if hires and max(img.shape[:2]) > 1920:
        s = 1920 / max(img.shape[:2])
        img = np.asarray(Image.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s)), Image.LANCZOS))
    native, quarter = padpatches.native_patches(img), padpatches.quarter_patches(img)
    if native is None and quarter is None:
        return None
    return native, quarter


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_dev"])
    ap.add_argument("--max-per-cell", type=int, default=250, help="cap images per (split, source, label) so a big source does not dominate")
    ap.add_argument("--save", type=Path, default=None, help="write per-image scores (JSON) for fusion / threshold work")
    a = ap.parse_args()

    items = json.loads(a.index.read_text("utf8"))
    sess = make_session(a.model, "cpu")
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(1)
    cells = defaultdict(list)
    for it in items:
        if it["split"] in a.splits:
            cells[(it["split"], it["source"], it["label"])].append(it)
    rows = []
    for key, lst in sorted(cells.items()):
        if len(lst) > a.max_per_cell:
            lst = [lst[i] for i in rng.choice(len(lst), a.max_per_cell, replace=False)]
        for it in lst:
            pp = det_patches(it["path"], it["hires"])
            if pp is None:
                continue
            per = []
            for grp in pp:
                if grp is not None:
                    per.append(float(np.mean(sess.run(None, {in_name: grp.transpose(0, 3, 1, 2).astype(np.float32) / 255.0})[0])))
            rows.append({**{k: it[k] for k in ("path", "label", "source", "kind", "group", "split")}, "logit": float(np.mean(per)),
                         "logit_native": None if pp[0] is None else per[0], "logit_quarter": None if pp[1] is None else per[-1]})
    if a.save:
        a.save.write_text(json.dumps(rows), "utf8")

    def S(rs, lab):
        return np.array([r["logit"] for r in rs if r["label"] == lab])

    val = [r for r in rows if r["split"] == "val"]
    thr = {}
    for fpr in (0.05, 0.10):
        neg = S(val, 0)
        thr[fpr] = float(np.percentile(neg, 100 * (1 - fpr))) if len(neg) else 0.0
    print(f"== {a.name}: {len(rows)} images; thresholds frozen on val bona fide: " + ", ".join(f"FPR{int(k * 100)}% -> logit {v:+.2f}" for k, v in thr.items()))
    print(f"{'split':9s} {'source':15s} {'kind':7s} {'n att':>6s} {'n real':>6s} {'AUC':>6s} | {'attacks caught @5%':>20s} {'@10%':>7s} | {'real flagged @5%':>17s}")
    for split in a.splits:
        sp = [r for r in rows if r["split"] == split]
        by_src = defaultdict(list)
        for r in sp:
            by_src[r["source"]].append(r)
        groups = [("ALL", sp)] + sorted(by_src.items())
        for name, rs in groups:
            pos, neg = S(rs, 1), S(rs, 0)
            if len(pos) == 0 and len(neg) == 0:
                continue
            kinds = ",".join(sorted({r["kind"] for r in rs if r["label"] == 1})) or "-"
            t5, t10 = thr[0.05], thr[0.10]
            c5 = f"{np.mean(pos > t5):6.1%}" if len(pos) else "   n/a"
            c10 = f"{np.mean(pos > t10):6.1%}" if len(pos) else "   n/a"
            f5 = f"{np.mean(neg > t5):6.1%}" if len(neg) else "   n/a"
            print(f"{split:9s} {name:15s} {kinds[:7]:7s} {len(pos):6d} {len(neg):6d} {auc(pos, neg):6.3f} | {c5:>20s} {c10:>7s} | {f5:>17s}")
    # ---- the app's three probability tiers (the decision adds 0.5 / 1.0 / 1.5 to the attack score at p >= 0.5 / 0.7 / 0.9). Only meaningful for a
    # model exported by export/export_pad2.py, whose tiers are calibrated to real-camera false-alarm rates (5 % / 2 % / 0.5 %).
    print("\nthe app's tiers (p = sigmoid(logit)): share of images at or above  p>=0.5 / 0.7 / 0.9   (calibrated models only)")
    for split in ("val", "test", "test_dev"):
        for lab, name in ((1, "attacks"), (0, "real   ")):
            rs = [r for r in rows if r["split"] == split and r["label"] == lab]
            if not rs:
                continue
            pr = 1 / (1 + np.exp(-np.array([r["logit"] for r in rs])))
            print(f"  {split:9s} {name} n={len(rs):4d}   " + " / ".join(f"{np.mean(pr >= t):6.1%}" for t in (0.5, 0.7, 0.9)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
