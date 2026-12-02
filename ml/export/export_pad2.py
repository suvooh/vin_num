"""Export PadNet v2 to the app: calibrate the score to real false-alarm rates, ONNX FP32, INT8, and CHECK what quantisation cost.

    python -I -X utf8 eval/pad_real_eval.py --index data/pad_bank/index.json --model runs/pad2r/pad2_fp32.onnx --save runs/pad2r/scores_raw.json
    python -I -X utf8 export/export_pad2.py --ckpt runs/pad2r/pad2.pt --bank data/pad_bank --image-scores runs/pad2r/scores_raw.json --out build_pad2r

Why a calibration step. The decision (liveness.dart / fusion.py) reads the model's probability in three tiers: >= 0.5 adds 0.5, >= 0.7 adds
1.0, >= 0.9 adds 1.5 to the attack score. A raw network's probabilities mean nothing in absolute terms, so this script maps them onto the
FALSE-ALARM RATE measured on real camera photos of the validation split (never on the screens it is meant to catch):

    p >= 0.5  <=>  raw logit above the 95th percentile of real-camera IMAGE scores   (5 %   of real photos flagged)
    p >= 0.7  <=>  ... 98th percentile                                                (2 %)
    p >= 0.9  <=>  ... 99.5th percentile                                              (0.5 %)
(With a few hundred real-camera images a 99.8th percentile is one photo, so the finest tier is 0.5 %: say so when quoting rates.)

An affine map z = a * raw + b is fitted through those three points and BAKED INTO THE HEAD (weight and bias), so the exported model has the
same interface as the shipped one (input `patches` [4,3,96,96] float 0..1, output 4 logits) and nothing else changes. Real-camera bona fide =
the val rows of the sources marked camera (Open Images, Commons, face-spoof "live" and real-person photos); NOT the clean UHDM images, which
are digital, and not the simulator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import torch

from training.pad_model import PadNet
from training.train_pad2 import auc, load_bank

K = 4
CAMERA_SOURCES = {"oi_hires", "oi_low", "commons", "fas_secondlife", "fas_kainyyy"}      # bona fide rows of these are real camera photos
TIERS = ((0.5, 95.0), (0.7, 98.0), (0.9, 99.5))                                            # (probability, percentile of real-camera scores)


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


@torch.no_grad()
def raw_scores(model, x_uint8: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255)
    return torch.cat([model(t[i:i + 256]) for i in range(0, len(t), 256)]).numpy()


def fit_affine(real_scores: np.ndarray) -> tuple[float, float, list[tuple[float, float, float]]]:
    """z = a * raw + b through the (raw percentile -> logit(p)) points, least squares; returns a, b and the points."""
    pts = [(float(np.percentile(real_scores, pct)), logit(p), p) for p, pct in TIERS]
    raw = np.array([x for x, _, _ in pts])
    tgt = np.array([y for _, y, _ in pts])
    a, b = np.polyfit(raw, tgt, 1)
    a = max(float(a), 1e-3)                       # never flip the sign / collapse the scale
    b = float(np.mean(tgt - a * raw))
    return a, b, pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=96, help="calibration batches (of 4 patches) for INT8")
    ap.add_argument("--image-scores", type=Path, default=None,
                    help="per-IMAGE raw logits (eval/pad_real_eval.py --save) of the uncalibrated model: the tiers are fitted on what the app computes "
                         "(the mean of 4 textured patches), not on single patches. Without it the single-patch distribution is used (more conservative).")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    d = torch.load(a.ckpt, map_location="cpu")
    model = PadNet(d.get("width", 1.0))
    model.load_state_dict(d["model"])
    model.eval()

    val, test, train = load_bank(a.bank / "bank_val.npz"), load_bank(a.bank / "bank_test.npz"), load_bank(a.bank / "bank_train.npz")
    cam = (val["y"] == 0) & np.isin(val["src"], list(CAMERA_SOURCES))
    if a.image_scores is not None:
        import json

        rows = [r for r in json.loads(a.image_scores.read_text("utf8")) if r["split"] in ("val", "test") and r["label"] == 0 and r["source"] in CAMERA_SOURCES]
        real = np.array([r["logit"] for r in rows])
        print(f"calibration set: {len(real)} real-camera bona fide IMAGES (mean of 4 patches) from val sources {sorted({r['source'] for r in rows})}")
    else:
        real = raw_scores(model, val["x"][cam])
        print(f"calibration set: {int(cam.sum())} real-camera bona fide PATCHES from val sources {sorted(set(val['src'][cam]))}")
    sa, sb, pts = fit_affine(real)
    print("raw logit percentiles of real-camera patches -> target probability:")
    for raw_pct, tgt, p in pts:
        print(f"   {raw_pct:+.3f}  ->  p = {p}   (z = {tgt:+.3f}; fitted {sa * raw_pct + sb:+.3f})")
    head = model.head
    with torch.no_grad():
        head.weight.mul_(sa)
        head.bias.mul_(sa).add_(sb)
    model.eval()

    fp32, int8 = a.out / "pad_fp32.onnx", a.out / "pad_int8.onnx"
    torch.onnx.export(model, torch.rand(K, 3, 96, 96), str(fp32), input_names=["patches"], output_names=["logits"], opset_version=17, dynamo=False)

    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = a.out / "pad_pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    rng = np.random.default_rng(3)

    class Reader(CalibrationDataReader):
        def __init__(self):
            idx = rng.choice(len(train["x"]), a.calib * K, replace=False)
            x = train["x"][idx].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            self.items = [x[i:i + K] for i in range(0, len(x), K)]
            self.i = 0

        def get_next(self):
            if self.i >= len(self.items):
                return None
            self.i += 1
            return {"patches": self.items[self.i - 1]}

    quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QUInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.999})
    pre.unlink(missing_ok=True)
    import onnx

    for path in (fp32, int8):                      # tell readers (vinplate.PadModel) which patch scheme the weights were trained on
        m = onnx.load(str(path))
        meta = m.metadata_props.add()
        meta.key, meta.value = "pad_scheme", "multiscale-v2"
        onnx.save(m, str(path))
    print(f"\nfp32 {fp32.stat().st_size / 1e3:.0f} KB   int8 {int8.stat().st_size / 1e3:.0f} KB")

    # ---- what quantisation cost, on held-out patches (test split), per variant
    n = min(4000, len(test["x"]) // K * K)
    idx = np.random.default_rng(9).permutation(len(test["x"]))[:n]
    xt, yt, st = test["x"][idx], test["y"][idx], test["src"][idx]

    def onnx_scores(path):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        x = xt.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        return np.concatenate([s.run(None, {"patches": x[i:i + K]})[0] for i in range(0, n, K)])

    print(f"\nheld-out TEST patches ({n}); AUC overall and per source (attack vs bona fide of that source), plus the real-camera false-alarm rate at p>=0.5/0.7/0.9:")
    for name, sc in (("torch fp32 (calibrated)", raw_scores(model, xt)), ("onnx fp32", onnx_scores(fp32)), ("onnx int8", onnx_scores(int8))):
        line = f"  {name:24s} AUC all {auc(sc[yt == 1], sc[yt == 0]):.3f}"
        for s in sorted(set(st)):
            m = st == s
            if len(set(yt[m])) == 2:
                line += f" | {s} {auc(sc[m & (yt == 1)], sc[m & (yt == 0)]):.3f}"
        camm = (yt == 0) & np.isin(st, list(CAMERA_SOURCES))
        p = 1 / (1 + np.exp(-sc[camm]))
        line += f" | real-camera FPR@0.5/0.7/0.9: {np.mean(p >= .5):.1%}/{np.mean(p >= .7):.1%}/{np.mean(p >= .9):.1%}"
        print(line)
    print(f"\nwrote {fp32} and {int8}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
