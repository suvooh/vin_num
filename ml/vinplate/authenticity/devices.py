"""Is a SCREEN (laptop, monitor, TV, phone, tablet) in the photo?  YOLOX (Apache-2.0, COCO) on the phone.

Why this exists: the cheapest, most reliable sign that a "plate photo" is a picture of a picture is that
the picture contains the device it is on - a bezel, a laptop base, a phone in a hand. It does not depend on
moire (which phone ISPs suppress) or on a recapture model trained on simulated attacks (which scored a
real monitor 0.003). It is NOT sufficient on its own: a screen cropped edge-to-edge shows no device.

Reference implementation for the Dart port (`app/lib/reader/devices.dart`): same letterbox, same grid
decode, same class-aware NMS, same evidence rules, so the two can be compared on golden cases.

YOLOX conventions (verified against the official ONNX exports): input [1,3,S,S] float32 **BGR, 0..255, no
normalisation**, letterboxed with value 114 at the top-left; output [1,N,85] = (cx, cy, w, h) as RAW grid
offsets / log-sizes, then objectness and 80 class probabilities (already sigmoid'ed). Decode with the grid and
the stride of each of the three heads (8, 16, 32).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# COCO class ids (0-based) that are display devices, and what we call them.
DEVICE_CLASSES = {62: "tv", 63: "laptop", 67: "phone"}
# classes that frequently sit next to a screen and say "a desk / computer is in view" (weaker evidence)
DESK_CLASSES = {64: "mouse", 65: "remote", 66: "keyboard"}
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in ORIGINAL image pixels
    area_frac: float                             # box area / image area

    def as_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 3), "box": [round(v, 1) for v in self.box], "area_frac": round(self.area_frac, 3)}


@dataclass
class DeviceEvidence:
    """What the detector says about one photo. ``score`` is the presentation-attack contribution (0..3)."""

    score: float = 0.0
    devices: list[Detection] = field(default_factory=list)
    desk: list[Detection] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"score": round(self.score, 2), "devices": [d.as_dict() for d in self.devices],
                "desk": [d.as_dict() for d in self.desk], "reasons": self.reasons}


# ------------------------------------------------------------------------------------ pre / post
def letterbox(rgb: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize keeping aspect (PIL BILINEAR - which is antialiased when shrinking; the Dart port uses
    `resizePil(..., PilFilter.bilinear)`, an exact replica), paste top-left on a 114 canvas.
    Returns (BGR float32 CHW 0..255 with a batch axis, ratio = resized / original)."""
    from PIL import Image

    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    im = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = np.asarray(im)
    bgr = canvas[..., ::-1]
    return np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], dtype=np.float32), r


def decode(raw: np.ndarray, size: int) -> np.ndarray:
    """raw [N,85] -> [N,85] with (cx, cy, w, h) in letterboxed-input pixels."""
    out = raw.copy()
    grids, strides = [], []
    for s in STRIDES:
        n = size // s
        gy, gx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([gx, gy], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, st = np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)
    out[:, :2] = (out[:, :2] + g) * st
    out[:, 2:4] = np.exp(out[:, 2:4]) * st
    return out


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix0, iy0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix1, iy1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    # best first; EXACT ties go to the HIGHER index (a stable sort, reversed). Plain `argsort()[::-1]` does the same on small
    # arrays but leaves ties to the platform's sort on large ones (numpy's SIMD sorts are not stable), so two machines
    # could keep different boxes. The Dart port (reader/devices.dart) orders ties the same way.
    order = np.argsort(scores, kind="stable")[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) <= thr]
    return keep


def postprocess(raw: np.ndarray, size: int, ratio: float, img_w: int, img_h: int,
                score_thr: float = 0.25, nms_thr: float = 0.45) -> list[Detection]:
    """raw [N,85] -> detections of the classes in DEVICE_CLASSES / DESK_CLASSES, original-image pixels."""
    d = decode(raw, size)
    want = sorted({*DEVICE_CLASSES, *DESK_CLASSES})
    cls = d[:, 5:][:, want] * d[:, 4:5]                       # class-wise score = objectness * class prob
    best = cls.argmax(1)
    score = cls[np.arange(len(cls)), best]
    ok = score >= score_thr
    if not ok.any():
        return []
    d, best, score = d[ok], best[ok], score[ok]
    cx, cy, w, h = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)
    out: list[Detection] = []
    for k in np.unique(best):
        idx = np.where(best == k)[0]
        for j in nms(boxes[idx], score[idx], nms_thr):
            b = boxes[idx[j]]
            cid = want[int(k)]
            label = DEVICE_CLASSES.get(cid) or DESK_CLASSES[cid]
            area = max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / max(1.0, img_w * img_h)
            out.append(Detection(label, float(score[idx[j]]), tuple(float(v) for v in b), float(area)))
    return sorted(out, key=lambda x: -x.score)


# --------------------------------------------------------------------------------------- evidence
# Weights are PROVISIONAL (see docs/LIVENESS.md): chosen so that ONE confident, prominent device is a strong
# hint (>= review) and a device plus a second agreeing cue is a reject, but a small / unsure box alone is not.
MIN_DEVICE_SCORE = 0.30
PROMINENT_AREA = 0.10
HUGE_AREA = 0.35


def device_evidence(dets: list[Detection]) -> DeviceEvidence:
    ev = DeviceEvidence()
    ev.devices = [d for d in dets if d.label in DEVICE_CLASSES.values() and d.score >= MIN_DEVICE_SCORE]
    ev.desk = [d for d in dets if d.label in DESK_CLASSES.values() and d.score >= 0.40]
    if ev.devices:
        top = max(ev.devices, key=lambda d: d.score * (0.5 + min(1.0, d.area_frac / 0.25)))
        w = 0.0
        if top.score >= 0.60 and top.area_frac >= PROMINENT_AREA:
            w = 1.5
        elif top.score >= 0.45 and top.area_frac >= PROMINENT_AREA:
            w = 1.0
        elif top.score >= 0.60:
            w = 0.5              # a confident but small / peripheral device: a phone on a desk next to the car photo
        else:
            w = 0.3
        if top.area_frac >= HUGE_AREA and top.score >= 0.45:
            w += 0.5             # the device fills the frame: the photographed thing IS the device
        ev.score = min(3.0, w)
        ev.reasons.append(f"a {top.label} is visible ({top.score:.0%} sure, {top.area_frac:.0%} of the frame)")
    if ev.desk and ev.score > 0:
        ev.score = min(3.0, ev.score + 0.3)
        ev.reasons.append("desk equipment next to it: " + ", ".join(sorted({d.label for d in ev.desk})))
    return ev


class DeviceDetector:
    """YOLOX ONNX (nano 416 / tiny 416) wrapper. ``session`` may be injected (tests, NPU)."""

    def __init__(self, path: str | Path | None = None, session=None, size: int = 416):
        if session is None:
            from vinplate.runtime import find_model, make_session

            session = make_session(str(path or find_model("devices_yolox.onnx")), "cpu")
        self.sess = session
        self.size = size
        self.input = session.get_inputs()[0].name

    def detect(self, rgb: np.ndarray, score_thr: float = 0.25, nms_thr: float = 0.45) -> list[Detection]:
        x, ratio = letterbox(rgb, self.size)
        raw = self.sess.run(None, {self.input: x})[0][0]
        return postprocess(raw, self.size, ratio, rgb.shape[1], rgb.shape[0], score_thr, nms_thr)

    def evidence(self, rgb: np.ndarray) -> DeviceEvidence:
        return device_evidence(self.detect(rgb))
