"""Measure the WHOLE liveness decision on labelled REAL captures (the numbers that actually matter).

    python -I -X utf8 eval/liveness_real_eval.py --root C:/captures --out reports/run1 [--hsrp] [--pad ../app/assets/models/pad_int8.onnx]

It runs the Python twin of the app pipeline (`backend/app/service.py analyse`: OCR scene reader, screen detector, recapture model,
flash test with the measured noise floor, parallax, decision) on every capture set and reports ISO/IEC 30107-3 style rates:

  APCER  share of ATTACK presentations that were not flagged         (the dangerous error), per attack type / display / phone
  BPCER  share of BONA FIDE presentations that were flagged          (the annoying error)
  "flagged" is reported twice: verdict in {suspect, spoof}  (a retake is asked)  and  verdict == spoof  (a hard "do not trust")
  plus how often a real car was CONFIRMED (verdict live) and how often nothing could be said (unverified / likely_live).

Capture-set layouts (auto-detected):
  A)  <root>/<label>/<set_id>/front.jpg  front_flash.jpg  front_off2.jpg  left.jpg  right.jpg  [vin.jpg]
      label = real | screen | print   (anything else is an attack of that name). The names are the app's step keys.
      Optional <set_id>/meta.json: {"device": "OnePlus 8T", "display": "MacBook 14 OLED", "light": "shade", "hsrp": true, "note": "..."}
  B)  the app's History folder as pulled from a DEBUG build (adb shell run-as <pkg> ...):
      <root>/<scan_id>/photo0.jpg photo1.jpg ... + entry.json. The label is entry.json["label"] (set in Settings -> Developer: test
      campaign, together with entry.json["note"]) or, when a  <root>/labels.csv  exists, its columns  scan_id,label[,display,light,hsrp].
      (the photo roles/names come from entry.json -> result.images.)

Every row of the CSV carries each cue (device score, recapture scores, flash verdict / power / noise, planarity, screen text), so the
weights in liveness.dart / fusion.py can be fitted on REAL data instead of guessed. Nothing here trains on the data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))
sys.path.insert(0, str(REPO / "backend"))

ROLE_BY_STEM = {"front": "plate", "front_flash": "plate_flash", "front_off2": "plate_off2", "left": "angle", "right": "angle", "vin": "vin"}
ATTACK_FLAG = ("suspect", "spoof")


def load_photo(path: Path, max_side: int = 1600) -> np.ndarray:
    """Like the app's decode: EXIF orientation applied, longest side capped (area-average shrink)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    long = max(im.size)
    if long > max_side:
        s = max_side / long
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BOX)
    return np.asarray(im)


def discover(root: Path, labels_csv: Path | None):
    """Yield (set_id, label, meta, [(name, role, path)])."""
    if labels_csv is None and (root / "labels.csv").exists():
        labels_csv = root / "labels.csv"
    entry_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "entry.json").exists())
    if entry_dirs or labels_csv is not None:                           # layout B
        lab = {r["scan_id"]: r for r in csv.DictReader(open(labels_csv, newline="", encoding="utf-8"))} if labels_csv is not None else {}
        for d in entry_dirs:
            entry = json.loads((d / "entry.json").read_text("utf-8"))
            row = lab.get(d.name, {})
            label = (row.get("label") or entry.get("label") or "").strip().lower()
            if not label:
                continue                                                # an untagged scan is not part of the campaign
            meta = {k: v for k, v in row.items() if k not in ("scan_id", "label")}
            note = entry.get("note") or ""
            meta.setdefault("note", note)
            meta.setdefault("display", note)
            imgs = (entry.get("result") or {}).get("images") or []
            files = []
            for im in imgs:
                p = d / f"photo{im['index']}.jpg"
                if p.exists():
                    files.append((im["name"], im.get("role", "auto"), p))
            yield d.name, label, meta, files
        return
    for ld in sorted(p for p in root.iterdir() if p.is_dir()):         # layout A
        for d in sorted(p for p in ld.iterdir() if p.is_dir()):
            files = []
            for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.jpeg")):
                role = ROLE_BY_STEM.get(p.stem)
                if role is None:
                    role = "plate_flash" if "flash" in p.stem else ("plate_off2" if "off2" in p.stem else ("angle" if p.stem[:4] in ("left", "righ", "angl") else "plate"))
                files.append((p.name, role, p))
            meta = json.loads((d / "meta.json").read_text("utf-8")) if (d / "meta.json").exists() else {}
            yield f"{ld.name}/{d.name}", ld.name.lower(), meta, files


def rate(k, n):
    return f"{k}/{n} = {100 * k / n:5.1f}%" if n else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hsrp", action="store_true", help="the plates are HSRP (retroreflective); can be overridden per set in meta.json / labels.csv")
    ap.add_argument("--pad", default=None, help="recapture ONNX to use instead of the shipped one")
    ap.add_argument("--no-devices", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from app.service import ImageIn, analyse
    from vinplate.authenticity import Authenticator
    from vinplate.ocr import PpOcrEngine
    from vinplate.scene import SceneReader

    reader = SceneReader(PpOcrEngine(provider="cpu"))
    auth = Authenticator(a.pad) if a.pad else Authenticator.from_default()
    if a.pad:
        auth._load_devices()
    if a.no_devices:
        auth.devices = None
    print(f"recapture model: {'loaded' if auth.pad is not None else auth.pad_error}; screen detector: {'loaded' if auth.devices is not None else auth.devices_error}", flush=True)

    rows = []
    for set_id, label, meta, files in discover(a.root, a.labels):
        if not files:
            continue
        images = [ImageIn(name=n, payload=p.read_bytes(), rgb=load_photo(p), role=r) for n, r, p in files]
        raw_hsrp = str(meta.get("hsrp", "")).strip().lower()                       # a per-set value wins over --hsrp
        hsrp = (raw_hsrp in ("1", "true", "yes")) if raw_hsrp else a.hsrp
        try:
            out = analyse(images, reader, auth, hsrp_expected=hsrp)
        except Exception as exc:  # noqa: BLE001 - one broken set must not stop the run
            print(f"  {set_id}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        au = out["authenticity"]
        ev = au.get("evidence", {})
        retro = (ev.get("active") or {}).get("retroreflection") or {}
        plan = (ev.get("active") or {}).get("planarity") or {}
        glass = retro.get("glass") or {}            # the torch reflecting off glass in front of the scene (active.flash_glass)
        plate = (out["fields"].get("plate") or {})
        rows.append({
            "set": set_id, "label": label, "attack": int(label != "real"), "display": meta.get("display", ""), "device": meta.get("device", ""), "light": meta.get("light", ""),
            "verdict": au["verdict"], "status": au["status"], "liveness": au["liveness"], "pa": au["pa_score"], "live_score": au.get("live_score"),
            "device_score": ev.get("device_score"), "recapture_counted": ev.get("recapture_counted"),
            "recapture_by_frame": json.dumps(ev.get("recapture_by_frame")), "screen_ctx": (ev.get("screen_context") or {}).get("score"),
            "flash": retro.get("verdict"), "flash_ratio": retro.get("ratio"), "flash_power": retro.get("power"), "flash_gain_plate": retro.get("gain_plate"),
            "glass_score": glass.get("score"), "glass_veil": glass.get("veil"), "glass_contrast": glass.get("contrast_ratio"), "glass_dead": glass.get("dead"),
            "glass_plate_u": glass.get("plate_u"), "glass_lobe": glass.get("lobe"), "glass_lobe_area": glass.get("lobe_area"),
            "planarity": plan.get("verdict"), "plan_baseline_px": plan.get("baseline_px"),
            "plate": plate.get("display") or plate.get("masked"), "reasons": " | ".join(au.get("reasons", []))[:600],
        })
        print(f"  {set_id:40s} {label:8s} -> {au['verdict']:11s} pa={au['pa_score']:<4} live={au.get('live_score')}  flash={retro.get('verdict')} device={ev.get('device_score')} plate={rows[-1]['plate']}", flush=True)

    if not rows:
        print("no capture sets found")
        return 1
    with open(a.out / "cues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    real = [r for r in rows if not r["attack"]]
    att = [r for r in rows if r["attack"]]
    lines = [f"== {len(rows)} capture sets: {len(real)} bona fide, {len(att)} attacks  (root {a.root})", ""]
    lines.append(f"BPCER (real flagged for retake or worse)   {rate(sum(r['verdict'] in ATTACK_FLAG for r in real), len(real))}")
    lines.append(f"BPCER (real called SPOOF)                  {rate(sum(r['verdict'] == 'spoof' for r in real), len(real))}")
    lines.append(f"real confirmed LIVE                        {rate(sum(r['verdict'] == 'live' for r in real), len(real))}")
    lines.append(f"real with no verdict (likely_live/unverified) {rate(sum(r['verdict'] in ('likely_live', 'unverified') for r in real), len(real))}")
    lines.append(f"APCER (attacks NOT flagged)                {rate(sum(r['verdict'] not in ATTACK_FLAG for r in att), len(att))}")
    lines.append(f"APCER (attacks not called SPOOF)           {rate(sum(r['verdict'] != 'spoof' for r in att), len(att))}")
    lines.append(f"attacks CONFIRMED live (worst case)        {rate(sum(r['verdict'] == 'live' for r in att), len(att))}")
    for key in ("label", "display", "device", "light"):
        groups = defaultdict(list)
        for r in att:
            if r[key]:
                groups[r[key]].append(r)
        if len(groups) > 1 or (groups and key != "label"):
            lines.append(f"\nattacks by {key}:  (not flagged / n)")
            for k, g in sorted(groups.items()):
                lines.append(f"  {k:28s} {rate(sum(r['verdict'] not in ATTACK_FLAG for r in g), len(g))}")
    if any(r["light"] for r in real):
        lines.append("\nbona fide by light:  (flagged / n)")
        groups = defaultdict(list)
        for r in real:
            groups[r["light"] or "?"].append(r)
        for k, g in sorted(groups.items()):
            lines.append(f"  {k:28s} {rate(sum(r['verdict'] in ATTACK_FLAG for r in g), len(g))}")
    conf = defaultdict(int)
    for r in rows:
        conf[("attack" if r["attack"] else "real", r["verdict"])] += 1
    lines.append("\nconfusion (rows = truth):")
    for t in ("real", "attack"):
        lines.append(f"  {t:7s} " + "  ".join(f"{v}={conf[(t, v)]}" for v in ("live", "likely_live", "unverified", "suspect", "spoof")))
    lines.append("\nThese are rates on YOUR captures: they are only as representative as the phones, displays, plates, light and attackers in the set.")
    (a.out / "report.txt").write_text("\n".join(lines), "utf-8")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
