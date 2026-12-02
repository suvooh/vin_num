"""INT8-quantise the screen / device detector (YOLOX-tiny) and CHECK what that costs on the same photos as the FP32 model.

    python -I -X utf8 export/quantize_devices.py --fp32 data/models_dl/yolox/yolox_tiny.onnx --out build_devices \
        --calib-images data/openimages_devices/images data/openimages/images --n-calib 96

KNOWN ISSUE 2026-11-25: the QDQ model this produced for YOLOX-tiny was rejected by ONNX Runtime 1.31 (INVALID_GRAPH at a DequantizeLinear node), so
the detector ships in FP32 (20 MB). Untried fixes: per-tensor weights, QOperator format, excluding the Slice / Concat / SiLU nodes.

A detector can lose its small / unsure boxes to quantisation without any change in a top-line number, so this reports, for FP32 and INT8 on
the same photos: recall of prominent devices (>= 15 % of the frame) at score 0.30 / 0.45, false alarms on car photos, and the mean absolute
difference of the best device score per photo. Ship INT8 only if the cost is within noise (the script prints a verdict, it does not decide).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
from PIL import Image

from vinplate.authenticity.devices import DeviceDetector, device_evidence, letterbox


def load(p):
    try:
        return np.asarray(Image.open(p).convert("RGB"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib-images", type=Path, nargs="+", required=True)
    ap.add_argument("--n-calib", type=int, default=96)
    ap.add_argument("--devices", type=Path, default=Path("data/openimages_devices"))
    ap.add_argument("--cars", type=Path, default=Path("data/openimages/images"))
    ap.add_argument("--limit", type=int, default=150)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    files = [p for d in a.calib_images for p in sorted(Path(d).glob("*.jpg"))]
    rng = np.random.default_rng(5)
    files = [files[i] for i in rng.permutation(len(files))[: a.n_calib]]
    inp = ort.InferenceSession(str(a.fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(files)

        def get_next(self):
            for p in self.it:
                im = load(p)
                if im is not None:
                    return {inp: letterbox(im, 416)[0]}
            return None

    pre, int8 = a.out / "devices_pre.onnx", a.out / "devices_yolox_int8.onnx"
    quant_pre_process(str(a.fp32), str(pre), skip_symbolic_shape=True)
    t = time.time()
    quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink(missing_ok=True)
    print(f"quantised in {time.time() - t:.0f}s: fp32 {a.fp32.stat().st_size / 1e6:.1f} MB -> int8 {int8.stat().st_size / 1e6:.1f} MB")

    gt = {}
    with open(a.devices / "boxes.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            x0, x1, y0, y1 = (float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            gt.setdefault(r["ImageID"], []).append((x1 - x0) * (y1 - y0))
    pos = [(i, max(v)) for i, v in gt.items() if max(v) >= 0.15][: a.limit]
    cars = sorted(Path(a.cars).glob("*.jpg"))[: a.limit]
    results = {}
    for name, path in (("fp32", a.fp32), ("int8", int8)):
        det = DeviceDetector(session=ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))
        top_pos, top_car = [], []
        t = time.time()
        for iid, _ in pos:
            im = load(a.devices / "images" / f"{iid}.jpg")
            if im is not None:
                top_pos.append(max((d.score for d in device_evidence(det.detect(im)).devices), default=0.0))
        for p in cars:
            im = load(p)
            if im is not None:
                top_car.append(max((d.score for d in device_evidence(det.detect(im)).devices), default=0.0))
        results[name] = (np.array(top_pos), np.array(top_car), (time.time() - t) / max(1, len(top_pos) + len(top_car)) * 1000)
    print(f"\n{len(pos)} photos with a prominent GT device, {len(cars)} car photos")
    print(f"{'':6s} {'recall@0.30':>12s} {'recall@0.45':>12s} {'cars FA@0.30':>13s} {'cars FA@0.45':>13s} {'ms/photo':>9s}")
    for k, (p, c, ms) in results.items():
        print(f"{k:6s} {np.mean(p >= .30):12.1%} {np.mean(p >= .45):12.1%} {np.mean(c >= .30):13.1%} {np.mean(c >= .45):13.1%} {ms:9.0f}")
    d = np.abs(results["fp32"][0] - results["int8"][0]).mean()
    print(f"mean |fp32 - int8| of the best device score on the device photos: {d:.3f}")
    drop = np.mean(results["fp32"][0] >= .30) - np.mean(results["int8"][0] >= .30)
    print(f"verdict: recall@0.30 changed by {-drop:+.1%}; " + ("within noise: INT8 is fine to ship" if drop <= 0.02 else "a real loss: keep FP32"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
