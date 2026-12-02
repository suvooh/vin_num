"""Golden data for the on-device screen / device detector (app/lib/reader/devices.dart):
app/test/fixtures/golden/devices_cases.json, produced by the REAL Python reference
(`vinplate.authenticity.devices`), so the Dart test compares against it. Three families:

  letterbox    tiny RGB images -> the YOLOX input tensor: ratio, resized size, SHA-256 of the uint8 tensor bytes
               (`tensor.astype(np.uint8).tobytes()`, CHW, B first) and 12 (flat index, value) samples. Images are stored
               as zlib + base64 RGB. Covers up- and down-scaling, a tall image, a half-way (x.5) size that rounds to even, a 3 x 2 image
               blown up 139x, an input that already fits (no resize) and another model size (96).
  postprocess  raw YOLOX outputs [N, 85] -> detections (`Detection.as_dict()` + the unrounded numbers) -> evidence.
               A raw output is stored SPARSE: every anchor is background (`defaults`: objectness / class prob 0.001, xy
               offset 0, log-wh 0) except the PLANTED anchors `{i, v: {channel: value}}`. The planted ones are either
               hand-made (boxes given in original pixels, converted to raw offsets here) to hit each rule - a big
               confident tv with NMS duplicates, same-class overlap either side of the IoU threshold, DIFFERENT classes
               overlapping (class-aware NMS keeps both), an anchor with two high classes, a non-device class, scores
               at / under the threshold (one that IS float32(0.45): numpy compares in float32), EXACTLY equal scores (the
               tie order is part of the contract), boxes partly or wholly outside the image, portrait / square / other
               sized inputs - or
               REAL: the YOLOX-tiny output on a few photos (only the numbers are stored, never the photo; Open Images,
               CC BY 2.0, ids in the case notes), reduced to the anchors that could matter. Every case lists several
               `runs` (score / NMS thresholds) with the expected detections and evidence.
  evidence     hand-written detection lists -> `device_evidence` (`DeviceEvidence.as_dict()`), covering every branch of
               the weights and the boundaries between them, the half-even ties of `round()` and of `{:.0%}`.

Reasons are compared as exact strings. `exact_round` tells the Dart test whether the ROUNDED numbers may be compared
exactly: Python computes boxes in float32, Dart in double, so a value within ~1e-3 of a rounding boundary could round the
other way (real photos only; the hand-made cases are checked to be clear of every boundary).

    cd ml
    .venv\\Scripts\\python -I -X utf8 scripts/make_golden_devices.py

Deterministic (fixed seeds; the real-photo cases need ml/data/openimages_devices and keep their previous values when the
photos are missing). Re-run after changing devices.py, then re-run the Dart tests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
import zlib
from decimal import Decimal
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vinplate.authenticity import devices as D  # noqa: E402

OUT = ML.parent / "app" / "test" / "fixtures" / "golden" / "devices_cases.json"
PHOTOS = ML / "data" / "openimages_devices" / "images"
CARS = ML / "data" / "openimages" / "images"
SIZE = 416
DEFAULTS = {"obj": 0.001, "cls": 0.001, "xy": 0.0, "wh": 0.0}
WANT = sorted({*D.DEVICE_CLASSES, *D.DESK_CLASSES})
TV, LAPTOP, MOUSE, REMOTE, KEYBOARD, PHONE, CAR = 62, 63, 64, 65, 66, 67, 2


def r5(v: float) -> float:
    return round(float(v), 5)


# ------------------------------------------------------------------------------------ letterbox
def noise(rng, h, w):
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def blocks(rng, h, w, b=8):
    """Random colour blocks: hard edges and high contrast (a tough input for the antialiased shrink) that zlib squeezes."""
    small = rng.integers(0, 256, (-(-h // b), -(-w // b), 3), dtype=np.uint8)
    return np.ascontiguousarray(np.kron(small, np.ones((b, b, 1), np.uint8))[:h, :w])


def flat_blocks(rng, h, w, b):
    """Large flat colour blocks plus a red square (a hard edge where a swapped colour order would show): zlib squeezes them."""
    img = blocks(rng, h, w, b)
    img[h // 4:h // 2, w // 4:w // 2] = (250, 20, 20)
    return img


def letterbox_case(name: str, rgb: np.ndarray, seed: int, size: int = SIZE) -> dict:
    x, ratio = D.letterbox(rgb, size)
    assert x.shape == (1, 3, size, size) and x.dtype == np.float32
    assert np.array_equal(x, np.floor(x)) and x.min() >= 0 and x.max() <= 255, "the tensor must be integer-valued 0..255"
    t = x[0]
    h, w = rgb.shape[:2]
    nh, nw = max(1, int(round(h * ratio))), max(1, int(round(w * ratio)))
    assert nh <= size and nw <= size
    assert (t[:, nh:, :] == 114).all() and (t[:, :, nw:] == 114).all(), "padding must be 114"
    plane = size * size
    flat = t.reshape(-1)
    rng = np.random.default_rng(1000 + seed)
    idx = [0, plane - 1, 2 * plane + (nh - 1) * size + (nw - 1), plane + nh * size - 1]              # corners of the image / canvas
    idx += [int(c * plane + rng.integers(0, nh) * size + rng.integers(0, nw)) for c in (0, 1, 2, 0, 1, 2)]   # inside the picture
    idx += [int(rng.integers(0, 3 * plane)) for _ in range(2)]                                        # anywhere
    assert len(idx) == 12
    return {"name": name, "w": w, "h": h, "size": size, "rgb_z": base64.b64encode(zlib.compress(rgb.tobytes(), 9)).decode(),
            "ratio": float(ratio), "resized": [nw, nh], "sha256": hashlib.sha256(t.astype(np.uint8).tobytes()).hexdigest(),
            "samples": [[i, int(flat[i])] for i in idx]}


def letterbox_cases() -> list[dict]:
    rng = np.random.default_rng(416)
    imgs = [
        ("noise_64x48_upscale", noise(rng, 48, 64)),
        ("noise_80x60_upscale", noise(rng, 60, 80)),
        ("noise_40x160_tall", noise(rng, 160, 40)),
        ("blocks_416x416_no_resize", flat_blocks(rng, 416, 416, 13)),
        ("noise_832x5_half_way_rounds_to_even", noise(rng, 5, 832)),          # 5 * 0.5 = 2.5 -> 2 (Python), not 3
        ("blocks_640x360_downscale", flat_blocks(rng, 360, 640, 16)),
        ("blocks_1000x300_downscale_wide", flat_blocks(rng, 300, 1000, 20)),
        ("noise_3x2_tiny", noise(rng, 2, 3)),
        ("blocks_300x300_square_upscale", flat_blocks(rng, 300, 300, 12)),
        ("noise_40x30_model_size_96", noise(rng, 30, 40), 96),
    ]
    return [letterbox_case(n, im, i, *rest) for i, (n, im, *rest) in enumerate(imgs)]


# ----------------------------------------------------------------------------------- raw outputs
def anchor_count(size: int) -> int:
    return sum((size // s) ** 2 for s in D.STRIDES)


def build_raw(size: int, defaults: dict, planted: list[dict]) -> np.ndarray:
    """What the Dart test builds too: background everywhere, then the planted channels."""
    raw = np.empty((anchor_count(size), 85), np.float32)
    raw[:, 0:2], raw[:, 2:4], raw[:, 4], raw[:, 5:] = defaults["xy"], defaults["wh"], defaults["obj"], defaults["cls"]
    for p in planted:
        for ch, v in p["v"].items():
            raw[p["i"], int(ch)] = v
    return raw


class Scene:
    """A photo of `w` x `h` and the planted anchors of a raw output for it. Boxes are given in ORIGINAL pixels and turned
    into the raw offsets the model would emit: (x + cell) * stride = centre, exp(w) * stride = width."""

    def __init__(self, w: int, h: int, size: int = SIZE):
        self.w, self.h, self.size = w, h, size
        self.ratio = min(size / h, size / w)
        self.planted: dict[int, dict[str, float]] = {}

    def plant(self, box, obj: float, cls: int, prob: float, stride: int | None = None, extra: dict | None = None) -> None:
        x0, y0, x1, y1 = (v * self.ratio for v in box)               # letterboxed-input pixels
        cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        s = stride or (8 if max(bw, bh) < 64 else 16 if max(bw, bh) < 160 else 32)
        g = self.size // s
        gx, gy = min(g - 1, max(0, int(cx // s))), min(g - 1, max(0, int(cy // s)))
        i = sum((self.size // t) ** 2 for t in D.STRIDES if t < s) + gy * g + gx
        assert i not in self.planted, f"anchor {i} (stride {s}, cell {gx},{gy}) planted twice: pass another stride"
        v = {"0": r5(cx / s - gx), "1": r5(cy / s - gy), "2": r5(math.log(bw / s)), "3": r5(math.log(bh / s)), "4": r5(obj), str(5 + cls): r5(prob)}
        for c, p in (extra or {}).items():
            v[str(5 + c)] = r5(p)
        self.planted[i] = v

    def case(self, name: str, note: str, runs: list[tuple[float, float]] = ((0.25, 0.45),)) -> dict:
        return make_case(name, note, self.size, self.ratio, self.w, self.h, [{"i": i, "v": v} for i, v in sorted(self.planted.items())], runs)


# ------------------------------------------------------------------------------- expectations
def frac_margin(v: float, scale: float) -> float:
    """Distance (in units of v) from the nearest rounding boundary of round(v * scale) / scale."""
    s = abs(v) * scale
    return abs((s - math.floor(s)) - 0.5) / scale


def unclear_roundings(dets: list[D.Detection]) -> list[tuple]:
    """(label, field, value) of every number within float noise of a rounding boundary."""
    bad = []
    for d in dets:
        bad += [(d.label, "score", d.score)] * (frac_margin(d.score, 1e3) <= 2e-6) + [(d.label, "area_frac", d.area_frac)] * (frac_margin(d.area_frac, 1e3) <= 2e-6)
        bad += [(d.label, "box", b) for b in d.box if frac_margin(b, 10) <= 1e-3]
    return bad


def rounding_is_clear(dets: list[D.Detection]) -> bool:
    return not unclear_roundings(dets)


def evidence_is_clear(dets: list[D.Detection], ev: D.DeviceEvidence) -> bool:
    """No detection sits within float noise of a threshold the evidence rules use, the winner of the top-box contest wins by
    a margin, and no printed percentage is within noise of a half."""
    for d in dets:
        if any(abs(d.score - t) < 1e-5 for t in ((D.MIN_DEVICE_SCORE, 0.45, 0.60) if d.label in D.DEVICE_CLASSES.values() else (0.40,))):
            return False
        if any(abs(d.area_frac - t) < 1e-5 for t in (D.PROMINENT_AREA, D.HUGE_AREA, 0.25)):
            return False
    keys = sorted((d.score * (0.5 + min(1.0, d.area_frac / 0.25)) for d in ev.devices), reverse=True)
    if len(keys) > 1 and keys[0] - keys[1] < 1e-5:
        return False
    if ev.devices:
        top = max(ev.devices, key=lambda d: d.score * (0.5 + min(1.0, d.area_frac / 0.25)))
        if any(abs((v * 100) % 1.0 - 0.5) < 1e-3 for v in (top.score, top.area_frac)):
            return False
    return True


def det_raw(d: D.Detection) -> dict:
    return {"label": d.label, "score": d.score, "box": list(d.box), "area_frac": d.area_frac}


def make_case(name, note, size, ratio, w, h, planted, runs, *, hand_made=True) -> dict:
    """Run the Python reference on the sparse raw output. A value on an evidence threshold would make the verdict depend on
    float noise: always refused. A value on a ROUNDING boundary only matters for the exact comparison of the rounded numbers:
    refused for hand-made cases (move the box), flagged `exact_round: false` for real photos."""
    raw = build_raw(size, DEFAULTS, planted)
    out_runs = []
    for score_thr, nms_thr in runs:
        dets = D.postprocess(raw, size, ratio, w, h, score_thr, nms_thr)
        ev = D.device_evidence(dets)
        assert evidence_is_clear(dets, ev), f"{name} run {score_thr}/{nms_thr}: a value sits on an evidence threshold or a percentage on a half"
        exact = rounding_is_clear(dets)
        assert exact or not hand_made, f"{name} run {score_thr}/{nms_thr}: a value sits on a rounding boundary - move it: {unclear_roundings(dets)}"
        out_runs.append({"score_thr": score_thr, "nms_thr": nms_thr, "exact_round": exact, "detections": [d.as_dict() for d in dets],
                         "raw": [det_raw(d) for d in dets], "evidence": ev.as_dict()})
    return {"name": name, "note": note, "size": size, "ratio": float(ratio), "img_w": w, "img_h": h, "defaults": DEFAULTS,
            "planted": planted, "runs": out_runs}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


# ------------------------------------------------------------------------- hand-made postprocess
def synthetic_cases() -> list[dict]:
    cases = []

    # a big confident tv with NMS duplicates, a second small tv elsewhere, a keyboard under it, and a car (ignored)
    s = Scene(1920, 1080)
    s.plant((300, 120, 1500, 820), 0.93, TV, 0.90)                           # score .837: the winner
    s.plant((320, 130, 1530, 830), 0.88, TV, 0.85, stride=16)                # .748: suppressed (IoU ~ .9 with the winner)
    s.plant((280, 100, 1560, 860), 0.70, TV, 0.80, stride=8)                 # .56: suppressed (IoU ~ .86)
    s.plant((1600, 700, 1900, 1000), 0.62, TV, 0.75)                         # .465: far away, survives
    s.plant((500, 880, 1200, 1060), 0.70, KEYBOARD, 0.80)                    # .56 desk equipment
    s.plant((200, 150, 1100, 650), 0.96, CAR, 0.97, stride=8)                # a non-device class with a huge score: never reported
    cases.append(s.case("tv_big_with_duplicates_1920x1080", "winner + 2 same-class duplicates (NMS), a far tv, a keyboard, a car; evidence: prominent + huge + desk",
                        [(0.25, 0.45), (0.25, 0.95), (0.25, 0.05), (0.50, 0.45)]))

    # same-class overlap on either side of the IoU threshold (0.45): .75 / .40 / .50 / .86 are nowhere near it
    s = Scene(640, 480)
    p1 = [(40, 60, 250, 260), (60, 70, 270, 270)]                            # IoU .75 -> second suppressed
    p2 = [(330, 40, 540, 240), (420, 40, 630, 240)]                          # IoU .40 -> both kept
    p3 = [(40, 300, 250, 460), (110, 300, 320, 460)]                         # IoU .50 -> second suppressed
    print("   IoUs of the NMS boundary case:", [round(iou(*p), 3) for p in (p1, p2, p3)])
    for (a, b), (sa, sb) in zip((p1, p2, p3), ((0.85, 0.70), (0.80, 0.75), (0.78, 0.72))):
        s.plant(a, 0.95, LAPTOP, sa / 0.95, stride=32)
        s.plant(b, 0.95, LAPTOP, sb / 0.95, stride=16)
    cases.append(s.case("nms_same_class_iou_boundary_640x480", "three laptop pairs: IoU .75 and .50 lose one box, IoU .40 keeps both",
                        [(0.25, 0.45), (0.25, 0.35), (0.25, 0.55)]))

    # class-aware NMS: a laptop and the keyboard in front of it overlap (IoU .94) and both survive; one anchor with two
    # high classes gives ONE detection (argmax); a mouse (desk) and a remote below the desk threshold
    s = Scene(800, 600)
    s.plant((100, 100, 600, 450), 0.90, LAPTOP, 0.86)                        # .774
    s.plant((105, 105, 590, 445), 0.85, KEYBOARD, 0.70, stride=16)           # .595
    s.plant((500, 50, 785, 200), 0.90, TV, 0.80, extra={LAPTOP: 0.75})      # tv .72 only; the laptop channel loses the argmax
    s.plant((650, 480, 700, 520), 0.70, MOUSE, 0.60)                         # .42 (>= .40: desk)
    s.plant((60, 500, 140, 560), 0.70, REMOTE, 0.50)                         # .35 (< .40: detected, not desk evidence)
    cases.append(s.case("class_aware_nms_and_argmax_800x600", "laptop + keyboard overlap and both survive; two-class anchor -> tv only; mouse / remote",
                        [(0.25, 0.45), (0.25, 0.05)]))

    # a small confident phone (and a car) in a 16:9 frame
    s = Scene(1280, 720)
    s.plant((900, 400, 1000, 560), 0.95, PHONE, 0.92)                        # .874, 1.7% of the frame -> "confident but small"
    s.plant((200, 150, 1100, 650), 0.96, CAR, 0.97, stride=8)
    cases.append(s.case("small_confident_phone_1280x720", "phone .87 at 1.7% of the frame; a car with a huge score is ignored"))

    # scores around the threshold: exactly .25 passes (>=), .26 passes, .24 and .20 do not
    s = Scene(1024, 768)
    s.plant((100, 100, 400, 350), 0.50, TV, 0.50)                            # float32 .25 exactly
    s.plant((500, 100, 800, 350), 0.52, LAPTOP, 0.50)                        # .26
    s.plant((100, 450, 400, 700), 0.50, PHONE, 0.48)                         # .24
    s.plant((600, 450, 900, 700), 0.50, KEYBOARD, 0.40)                      # .20
    s.plant((420, 380, 600, 440), 0.90, KEYBOARD, 0.50, stride=16)           # float32(.9) * .5 == float32(.45) exactly
    cases.append(s.case("score_threshold_edges_1024x768",
                        "scores .25 (kept: >=), .26, .24, .20 under thresholds .25 / .15 / .55; a keyboard whose score IS float32(0.45): "
                        "numpy compares in float32, so a threshold of 0.45 keeps it",
                        [(0.25, 0.45), (0.15, 0.45), (0.55, 0.45), (0.45, 0.45)]))

    # EXACTLY equal scores: the order is part of the contract (higher anchor index first inside a class - the stable sort
    # reversed - then class order, like Python's stable sorted()). Anchor indexes: stride-8 head < stride-16 < stride-32.
    s = Scene(800, 600)
    s.plant((560, 60, 760, 260), 0.80, TV, 0.55, stride=16)                  # tv, lower index (stride 16), on the right
    s.plant((40, 60, 280, 300), 0.80, TV, 0.55, stride=32)                   # tv, higher index, on the left (bigger: the top-box key must differ)
    s.plant((60, 330, 300, 560), 0.80, LAPTOP, 0.55, stride=32)              # laptop pair, IoU ~ .8: the HIGHER index survives
    s.plant((72, 340, 312, 570), 0.80, LAPTOP, 0.55, stride=16)
    s.plant((400, 360, 500, 440), 0.80, KEYBOARD, 0.55)                      # keyboard and phone with the same score
    s.plant((600, 400, 700, 500), 0.80, PHONE, 0.55)
    cases.append(s.case("exact_score_ties_800x600", "equal scores: higher anchor index first inside a class, then class order; the laptop pair keeps the "
                        "higher-index box", [(0.25, 0.45)]))

    # weak devices only: detected (>= .25) but below the evidence minimum (.30): no devices, nothing to report
    s = Scene(800, 600)
    s.plant((100, 100, 400, 350), 0.60, PHONE, 0.47)                         # .282
    s.plant((450, 100, 750, 350), 0.60, LAPTOP, 0.49)                        # .294
    cases.append(s.case("weak_devices_only_800x600", "phone .28 and laptop .29 are detections but not evidence"))

    # boxes that stick out of the photo (clipped at 0 and at the image size) and one wholly in the padding (zero area)
    s = Scene(1920, 1080)
    s.plant((1500, 300, 2100, 700), 0.90, TV, 0.90)                          # sticks out to the right
    s.plant((600, 800, 1300, 1300), 0.90, LAPTOP, 0.80)                      # sticks out below
    s.plant((-80, -60, 150, 200), 0.90, PHONE, 0.85)                         # sticks out top-left
    s.plant((800, 1150, 1000, 1400), 0.90, PHONE, 0.75, stride=16)           # wholly below the photo: clipped to zero height
    cases.append(s.case("clipping_1920x1080", "boxes beyond the image edges are clipped; a box wholly in the padding has area 0"))

    # portrait: the padding is on the right, and a box sticks into it
    s = Scene(1080, 1920)
    s.plant((100, 600, 900, 1300), 0.92, LAPTOP, 0.90)
    s.plant((700, 1300, 1400, 1500), 0.85, KEYBOARD, 0.80, stride=16)       # reaches x = 1400 > 1080
    cases.append(s.case("portrait_1080x1920", "portrait photo: ratio from the height, padding on the right, clipping at x = 1080"))

    # a square photo at the model's own size: ratio 1.0
    s = Scene(416, 416)
    s.plant((50, 60, 300, 250), 0.90, TV, 0.90)
    cases.append(s.case("square_416_ratio_one", "ratio 1.0"))

    # another input size: 3 heads of 12 + 6 + 3 cells
    s = Scene(192, 96, size=96)
    s.plant((20, 10, 150, 80), 0.90, LAPTOP, 0.90)
    s.plant((160, 20, 190, 60), 0.80, PHONE, 0.80)
    cases.append(s.case("input_size_96_192x96", "size 96 -> 189 anchors (144 + 36 + 9)"))

    # desk equipment without any device: listed, but no score and no reason
    s = Scene(640, 480)
    s.plant((100, 100, 300, 200), 0.90, KEYBOARD, 0.90)
    s.plant((350, 300, 400, 340), 0.80, MOUSE, 0.70)
    cases.append(s.case("desk_equipment_only_640x480", "keyboard and mouse, no device: evidence score 0, no reasons"))

    # nothing at all
    cases.append(Scene(640, 480).case("nothing_640x480", "all background: no detections, no evidence"))
    return cases


# ----------------------------------------------------------------------------- real photo outputs
REAL = [
    ("real_laptops_remote_keyboard_640x425", "403656193dc35cad", "two laptops + remote + tv + keyboard: many overlapping candidates"),
    ("real_desk_scene_640x480", "16bb316c7c76b5a5", "mouse, laptop, keyboard, tv: dense desk"),
    ("real_wide_many_small_639x291", "1654c86093ada840", "wide photo, many small tv / laptop boxes"),
    ("real_portrait_480x640", "1f5cf6e96f0e0690", "portrait photo: tv, keyboard, mice"),
    ("real_square_unsure_big_640x640", "1bf773db87da415a", "square photo, one unsure box filling the frame"),
    ("real_three_laptops_keyboard_640x427", "46b3ee69cede9f7c", "three laptops and a keyboard"),
    ("real_phone_and_remotes_508x503", "3fcd4d7ee5c3b03d", "a phone and three remotes"),
]
REAL_CAR = ("real_car_photo_no_device_640x427", "003a5aaf6d17c917", "a car photo: nothing to report")
KEEP = 0.15       # planted anchors: the best wanted-class score is at least this (the runs never go below it)


def real_case(name: str, image_id: str, note: str, sess, folder: Path) -> dict:
    rgb = np.asarray(Image.open(folder / f"{image_id}.jpg").convert("RGB"))
    x, ratio = D.letterbox(rgb, SIZE)
    raw = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    h, w = rgb.shape[:2]
    best = (raw[:, 5:][:, WANT] * raw[:, 4:5]).max(1)
    planted = [{"i": int(i), "v": {**{str(c): r5(raw[i, c]) for c in range(5)}, **{str(5 + c): r5(raw[i, 5 + c]) for c in WANT}}}
               for i in np.nonzero(best >= KEEP)[0]]
    case = make_case(name, f"{note} (YOLOX-tiny on Open Images photo {image_id}; {len(planted)} anchors with a wanted-class score >= {KEEP})",
                     SIZE, ratio, w, h, planted, [(0.25, 0.45), (0.15, 0.45), (0.25, 0.30)], hand_made=False)
    # the reduction (and the 5-decimal rounding) must not change the answer
    full = D.postprocess(raw, SIZE, ratio, w, h)
    got = D.postprocess(build_raw(SIZE, DEFAULTS, planted), SIZE, ratio, w, h)
    assert [d.label for d in full] == [d.label for d in got], f"{name}: sparse output changed the detections"
    assert all(abs(a - b) < 0.05 for f, g in zip(full, got) for a, b in zip(f.box, g.box)), f"{name}: sparse output moved a box"
    return case


def real_cases(previous: dict) -> list[dict]:
    """Run the model on the photos that are there; a photo that is missing keeps the case of the previous file (so the
    fixture can be regenerated on a machine without ml/data and still holds its real-photo cases)."""
    old = {c["name"]: c for c in previous.get("postprocess", []) if c["name"].startswith("real_")}
    sess, out = None, []
    for name, image_id, note, folder in [(n, i, t, PHOTOS) for n, i, t in REAL] + [(*REAL_CAR, CARS)]:
        if (folder / f"{image_id}.jpg").is_file():
            if sess is None:
                from vinplate.runtime import find_model, make_session

                sess = make_session(str(find_model("devices_yolox.onnx")), "cpu", threads=1)
            out.append(real_case(name, image_id, note, sess, folder))
        elif name in old:
            print(f"   {name}: photo {image_id} is missing, keeping the case of the previous file", file=sys.stderr)
            out.append(old[name])
        else:
            print(f"   {name}: photo {image_id} is missing and there is no previous case: skipped", file=sys.stderr)
    return out


# ------------------------------------------------------------------------------------- evidence
def det(label, score, area, box=(10.0, 20.0, 110.0, 220.0)) -> D.Detection:
    return D.Detection(label, score, tuple(box), area)


def percent_double_ties() -> list[float]:
    """x with x * 100 exactly k + .5 in DOUBLE arithmetic, although the decimal x * 100 is not: Python prints the half-even
    neighbour of the product (0.325 -> '32%', not '33%'). Found by scanning, deterministic."""
    found = []
    for k in range(301, 1000):
        x = k / 1000
        v = x * 100
        if v - math.floor(v) == 0.5 and (Decimal(x) * 100) % 1 != Decimal("0.5"):
            found.append(x)
    return found


def round_traps(nd: int, lo: float, hi: float, n: int) -> list[float]:
    """Values in [lo, hi) where a naive scale-and-round (`floor(x * 10**nd + .5) / 10**nd`, half UP on the double product) differs
    from Python's round() (half-even on the exact binary value): the product lands on a tie although x is a hair below / above
    it, or x is an exact tie that must go to the even neighbour. Found by scanning, deterministic."""
    out, p = [], 10 ** nd
    for k in range(int(lo * p), int(hi * p)):
        for x in ((k + 0.5) / p, (k + 0.5) / p + 1e-16 * (k + 1), (k + 0.5) / p - 1e-16 * (k + 1)):
            if lo <= x < hi and round(x, nd) != math.floor(x * p + 0.5) / p and x not in out:
                out.append(x)
        if len(out) >= n:
            break
    return out[:n]


def evidence_cases() -> list[tuple[str, list[D.Detection]]]:
    ties = percent_double_ties()
    t3, t1 = round_traps(3, 0.31, 0.99, 4), round_traps(1, 5.0, 900.0, 8)
    assert len(t3) == 4 and len(t1) == 8
    return [
        ("nothing", []),
        ("prominent_confident_tv", [det("tv", 0.75, 0.20)]),                                   # 1.5
        ("prominent_mid_score_laptop", [det("laptop", 0.50, 0.15)]),                           # 1.0
        ("confident_but_small_phone", [det("phone", 0.80, 0.05)]),                             # 0.5
        ("unsure_big_tv", [det("tv", 0.35, 0.30)]),                                            # 0.3
        ("just_under_mid_score_big", [det("laptop", 0.44, 0.50)]),                             # 0.3, no huge bonus below .45
        ("huge_confident_tv", [det("tv", 0.70, 0.50)]),                                        # 1.5 + .5
        ("huge_mid_score_tv", [det("tv", 0.55, 0.60)]),                                        # 1.0 + .5
        ("boundary_mid_score_and_huge_area_exact", [det("tv", 0.45, 0.35)]),                   # >= on both: 1.0 + .5
        ("boundary_confident_and_prominent_exact", [det("laptop", 0.60, 0.10)]),               # >= on both: 1.5
        ("boundary_confident_just_under_prominent", [det("laptop", 0.60, 0.0999)]),            # 0.5
        ("boundary_device_at_min_score", [det("phone", 0.30, 0.01)]),                          # included: 0.3
        ("boundary_device_below_min_score", [det("phone", 0.299, 0.50)]),                      # not a device at all
        ("desk_bonus_keyboard", [det("laptop", 0.70, 0.20), det("keyboard", 0.50, 0.02)]),     # 1.5 + .3
        ("desk_labels_sorted_and_unique", [det("tv", 0.70, 0.20), det("mouse", 0.60, 0.01), det("keyboard", 0.50, 0.02),
                                           det("remote", 0.45, 0.01), det("keyboard", 0.41, 0.02)]),
        ("desk_only_no_score_no_reason", [det("keyboard", 0.80, 0.10), det("mouse", 0.50, 0.01)]),
        ("desk_boundary_at_min_score", [det("tv", 0.70, 0.20), det("keyboard", 0.40, 0.01)]),  # included
        ("desk_boundary_below_min_score", [det("tv", 0.70, 0.20), det("keyboard", 0.399, 0.01)]),   # excluded
        ("weak_device_plus_desk", [det("phone", 0.31, 0.02), det("mouse", 0.90, 0.001)]),      # 0.3 + 0.3
        ("top_is_the_big_one_not_the_most_confident", [det("phone", 0.90, 0.01), det("tv", 0.60, 0.25)]),
        ("top_tie_goes_to_the_first", [det("tv", 0.60, 0.10), det("laptop", 0.60, 0.10)]),
        ("top_tie_goes_to_the_first_reversed", [det("laptop", 0.60, 0.10), det("tv", 0.60, 0.10)]),
        ("devices_keep_input_order", [det("phone", 0.40, 0.02), det("tv", 0.90, 0.30), det("laptop", 0.65, 0.12)]),
        ("percent_ties_to_even_a", [det("tv", 0.625, 0.375)]),                                 # '62%' of 62.5, '38%' of 37.5
        ("percent_ties_to_even_b", [det("tv", 0.875, 0.125)]),                                 # '88%', '12%'
        *[(f"percent_double_product_tie_{i}", [det("laptop", x, round(1 - x, 3))]) for i, x in enumerate(ties[2:5] + ties[6:7])],
        ("rounding_exact_ties_in_the_json", [det("tv", 0.3125, 0.0625, (10.25, 10.75, 100.05, 200.95)),
                                             det("keyboard", 0.4375, 0.0625, (0.05, 0.15, 0.25, 0.35))]),
        ("rounding_traps_a", [det("tv", t3[0], t3[1], tuple(t1[:4])), det("keyboard", t3[2], t3[3], tuple(t1[4:]))]),
        ("rounding_known_binary_below_tie", [det("laptop", 0.5, 0.1, (2.675, 1.005, 1.45, 8.345))]),
        ("full_frame_everything", [det("tv", 0.97, 1.0, (0.0, 0.0, 1920.0, 1080.0)), det("laptop", 0.91, 0.99), det("keyboard", 0.95, 0.5),
                                   det("mouse", 0.90, 0.001), det("remote", 0.88, 0.001)]),
    ]


def evidence_golden() -> list[dict]:
    out = []
    for name, dets in evidence_cases():
        out.append({"name": name, "dets": [det_raw(d) for d in dets], "expect": D.device_evidence(dets).as_dict()})
    return out


# ------------------------------------------------------------------------------------------ main
def verify(path: Path) -> None:
    """Re-read the written JSON and reproduce every expectation from it alone (what the Dart test starts from)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for c in data["postprocess"]:
        raw = build_raw(c["size"], c["defaults"], c["planted"])
        for run in c["runs"]:
            dets = D.postprocess(raw, c["size"], c["ratio"], c["img_w"], c["img_h"], run["score_thr"], run["nms_thr"])
            assert [d.as_dict() for d in dets] == run["detections"], c["name"]
            assert D.device_evidence(dets).as_dict() == run["evidence"], c["name"]
    for e in data["evidence"]:
        dets = [D.Detection(d["label"], d["score"], tuple(d["box"]), d["area_frac"]) for d in e["dets"]]
        assert D.device_evidence(dets).as_dict() == e["expect"], e["name"]
    for c in data["letterbox"]:
        rgb = np.frombuffer(zlib.decompress(base64.b64decode(c["rgb_z"])), np.uint8).reshape(c["h"], c["w"], 3)
        x, ratio = D.letterbox(rgb, c["size"])
        assert hashlib.sha256(x.astype(np.uint8).tobytes()).hexdigest() == c["sha256"] and ratio == c["ratio"], c["name"]


def main() -> None:
    previous = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    print("letterbox cases")
    lb = letterbox_cases()
    print("hand-made postprocess cases")
    syn = synthetic_cases()
    print("real-photo postprocess cases")
    real = real_cases(previous)
    data = {"format": 1, "letterbox": lb, "postprocess": syn + real, "evidence": evidence_golden()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    verify(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB")
    for c in data["postprocess"]:
        r = c["runs"][0]
        print(f"  {c['name']:44s} planted={len(c['planted']):3d} exact_round={[x['exact_round'] for x in c['runs']]} -> "
              f"{[(d['label'], d['score']) for d in r['detections']][:5]}  evidence={r['evidence']['score']}")


if __name__ == "__main__":
    main()
