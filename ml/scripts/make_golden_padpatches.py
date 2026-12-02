"""Golden data for the on-device patch selection of the recapture model: app/test/fixtures/golden/pad_patches_cases.json.

The reference is `vinplate.authenticity.padpatches` (native patches from the plate region + 4x-reduced whole-photo patches). The images are
PROCEDURAL (integer arithmetic only, so Dart rebuilds them bit for bit; no pixels are stored): a busy third, a mildly textured third and a flat
white third, plus optional clipped areas. For every case: the expected native origins, the quarter-view size, its origins and a SHA-256 of the
reduced image bytes (to pin the exact box-average rounding).

    cd ml && .venv\\Scripts\\python.exe -I -X utf8 scripts/make_golden_padpatches.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
from vinplate.authenticity import padpatches as P  # noqa: E402

OUT = ML.parent / "app" / "test" / "fixtures" / "golden" / "pad_patches_cases.json"


def synth(w: int, h: int, seed: int, clipped: bool = False, constant: bool = False) -> np.ndarray:
    """The procedural test photo (the Dart test has the same formula): busy | mid | flat thirds, integer maths only."""
    if constant:
        return np.full((h, w, 3), 128, np.uint8)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.int64), np.arange(h, dtype=np.int64))
    hsh = ((xx * 73856093) ^ (yy * 19349663) ^ (seed * 83492791)) & 0xFF
    third = (xx * 3) // w
    base = (xx * 7 + yy * 13) % 200 + 20
    v = np.where(third == 0, base + hsh % 41 - 20, np.where(third == 1, base // 2 + 60 + hsh % 7 - 3, 200 + hsh % 3))
    v = np.clip(v, 0, 255)
    g = np.clip(v + (hsh >> 3) % 4, 0, 255)
    img = np.stack([np.clip(v + 5, 0, 255), g, np.clip(v - 9, 0, 255)], -1).astype(np.uint8)
    if clipped:
        img[h // 4: h // 2, : w // 2] = 255          # a blown-out block (> 50 % clipped patches must be rejected)
    return img


CASES = [
    dict(name="plate_region_in_a_busy_scene", w=640, h=360, seed=1, roi=(100, 80, 420, 260)),
    dict(name="whole_frame", w=800, h=450, seed=2, roi=None),
    dict(name="plate_smaller_than_a_patch_widens_the_window", w=960, h=540, seed=3, roi=(400, 250, 540, 310)),
    dict(name="too_small_for_a_quarter_view", w=300, h=200, seed=4, roi=None),
    dict(name="clipped_block_is_rejected", w=720, h=420, seed=5, roi=None, clipped=True),
    dict(name="constant_image_has_nothing_to_look_at", w=400, h=300, seed=6, roi=None, constant=True),
    dict(name="odd_size_crops_the_quarter_remainder", w=833, h=479, seed=7, roi=None),
    dict(name="roi_at_the_image_edge", w=640, h=360, seed=8, roi=(440, 160, 700, 400)),
]


def main() -> None:
    out = []
    for c in CASES:
        img = synth(c["w"], c["h"], c["seed"], c.get("clipped", False), c.get("constant", False))
        roi = c["roi"]
        native = P.spread_origins(img, roi)
        widened = False
        if not native and roi is not None:
            x0, y0, x1, y1 = roi
            cx, cy, half = (x0 + x1) // 2, (y0 + y1) // 2, int(1.5 * P.PATCH)
            native = P.spread_origins(img, (cx - half, cy - half, cx + half, cy + half))
            widened = bool(native)
        q_ok = min(img.shape[:2]) >= P.MIN_QUARTER_SIDE
        small = P.reduce_by(img, 4) if q_ok else None
        out.append({
            "name": c["name"], "w": c["w"], "h": c["h"], "seed": c["seed"], "clipped": c.get("clipped", False), "constant": c.get("constant", False),
            "roi": roi, "native_origins": [list(o) for o in native], "native_widened": widened,
            "quarter_size": None if small is None else [int(small.shape[1]), int(small.shape[0])],
            "quarter_sha256": None if small is None else hashlib.sha256(small.tobytes()).hexdigest(),
            "quarter_sum": None if small is None else int(small.astype(np.uint64).sum()),
            "quarter_samples": None if small is None else [int(v) for v in small.reshape(-1)[:: max(1, small.size // 16)][:16]],
            "quarter_origins": [list(o) for o in (P.spread_origins(small) if small is not None else [])],
            "groups": [n for n, _ in P.groups(img, roi)],
        })
    OUT.write_text(json.dumps({"patch": P.PATCH, "step": P.STEP, "quantiles": list(P.QUANTILES), "min_std": P.MIN_STD, "max_clipped": P.MAX_CLIPPED,
                               "min_quarter_side": P.MIN_QUARTER_SIDE, "cases": out}, indent=1), "utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    for o in out:
        print(f"  {o['name']:50s} native {len(o['native_origins'])} quarter {len(o['quarter_origins'])} groups {o['groups']}")


if __name__ == "__main__":
    main()
