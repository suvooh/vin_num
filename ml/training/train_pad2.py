"""Train PadNet v2 on REAL recapture patches (banks from scripts/build_pad_bank.py).

    python -I -X utf8 training/train_pad2.py --bank data/pad_bank --out runs/pad2r --steps 4000

Differences from train_pad.py (which trained on a simulator only):
  * positives are real phone photos of screens (UHDM), real replay frames of many displays (face-spoof sets) and
    web-sourced screen / print photos; the simulator is just one source;
  * DOMAIN-BALANCED sampling: every (source, label) cell has equal total weight inside its class, so a big source
    cannot teach the network "the source IS the label" (the failure measured twice by another project: AUC 0.9994
    from vintage alone);
  * validation is reported per source, and the held-out DISPLAYS (`test_dev`) are only touched by eval/pad_real_eval.py.
The exported ONNX has the SAME interface as the shipped model (input `patches` [4,3,96,96] float 0..1, output 4
logits, the app averages them), so the Dart side needs no change.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from training.pad_model import PadNet


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_bank(p: Path):
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def sampler_cdf(y: np.ndarray, src: np.ndarray):
    """Per-patch probabilities: class-balanced (50/50) and, inside each class, equal mass per source."""
    w = np.zeros(len(y), np.float64)
    for lab in (0, 1):
        srcs = sorted(set(src[y == lab]))
        for s in srcs:
            m = (y == lab) & (src == s)
            w[m] = 0.5 / len(srcs) / m.sum()
    return np.cumsum(w / w.sum())


def augment(x: torch.Tensor, rng: np.random.Generator, crop: int = 72) -> torch.Tensor:
    b = x.shape[0]
    if crop and crop < x.shape[-1]:                       # the net is fully convolutional + global-average: train on random crops (2x cheaper), test on 96
        oy, ox = (int(v) for v in rng.integers(0, x.shape[-1] - crop + 1, 2))
        x = x[..., oy:oy + crop, ox:ox + crop]
    k = int(rng.integers(4))
    x = torch.rot90(x, k, (2, 3))
    if rng.random() < 0.5:
        x = x.flip(3)
    c = torch.from_numpy(rng.uniform(0.75, 1.3, (b, 1, 1, 1))).float()
    br = torch.from_numpy(rng.uniform(-0.12, 0.12, (b, 1, 1, 1))).float()
    wb = torch.from_numpy(rng.uniform(0.94, 1.06, (b, 3, 1, 1))).float()
    g = torch.from_numpy(rng.uniform(0.8, 1.25, (b, 1, 1, 1))).float()
    x = ((x.clamp(1e-4, 1) ** g - 0.5) * c + 0.5 + br) * wb
    x = x + torch.from_numpy(rng.uniform(0, 0.012, (b, 1, 1, 1))).float() * torch.randn_like(x)
    return x.clamp(0, 1)


@torch.no_grad()
def evaluate(model, bank, n_max=6000):
    model.eval()
    idx = np.random.default_rng(0).permutation(len(bank["y"]))[:n_max]
    x = torch.from_numpy(bank["x"][idx]).permute(0, 3, 1, 2).float().div_(255)
    lg = torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)]).numpy()
    y, src = bank["y"][idx], bank["src"][idx]
    out = {"auc_all": auc(lg[y == 1], lg[y == 0])}
    for s in sorted(set(src)):
        m = src == s
        if len(set(y[m])) == 2:
            out[f"auc_{s}"] = auc(lg[m & (y == 1)], lg[m & (y == 0)])
    # attacks of each source against ALL bona fide patches: shows which attack source is hard
    neg = lg[y == 0]
    for s in sorted(set(src[y == 1])):
        out[f"att_{s}_vs_real"] = auc(lg[(y == 1) & (src == s)], neg)
    model.train()
    return out


def export_onnx(model, path: Path):
    model.eval()
    torch.onnx.export(model, torch.rand(4, 3, 96, 96), str(path), input_names=["patches"], output_names=["logits"], opset_version=17, dynamo=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--crop", type=int, default=72, help="random training crop (0 = full 96)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    tr, va = load_bank(a.bank / "bank_train.npz"), load_bank(a.bank / "bank_val.npz")
    print(f"train {len(tr['y'])} patches {dict(Counter(zip(tr['src'].tolist(), tr['y'].tolist())))}", flush=True)
    print(f"val   {len(va['y'])} patches {dict(Counter(zip(va['src'].tolist(), va['y'].tolist())))}", flush=True)
    cdf = sampler_cdf(tr["y"], tr["src"])
    rng = np.random.default_rng(a.seed)
    model = PadNet(a.width)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M  width {a.width}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    t0, run, best = time.perf_counter(), None, -1.0
    for step in range(1, a.steps + 1):
        idx = np.searchsorted(cdf, rng.random(a.batch)).clip(0, len(cdf) - 1)
        x = torch.from_numpy(tr["x"][idx]).permute(0, 3, 1, 2).float().div_(255)
        y = torch.from_numpy(tr["y"][idx].astype(np.float32))
        x = augment(x, rng, a.crop)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if run is None else 0.97 * run + 0.03 * loss.item()
        if step % 50 == 0:
            print(f"step {step:5d} loss {run:.4f}  {(time.perf_counter() - t0) / step:.2f}s/step", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            m = evaluate(model, va)
            print("  VAL " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()), flush=True)
            score = np.nanmean([v for k, v in m.items() if k.startswith("auc_") and k != "auc_all"] or [m["auc_all"]])
            torch.save({"model": model.state_dict(), "width": a.width, "step": step, "val": m}, a.out / "pad2_last.pt")
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "width": a.width, "step": step, "val": m}, a.out / "pad2.pt")
                export_onnx(model, a.out / "pad2_fp32.onnx")
                model.train()
    print(f"done {(time.perf_counter() - t0) / 60:.1f} min; best mean per-source val AUC {best:.3f} -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
