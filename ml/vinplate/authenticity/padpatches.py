"""Which 96 px patches does the recapture model look at?  (v2: multi-scale, texture-spread.)

Reference for the Dart port (`app/lib/offline/padnet.dart`, checked by `app/test/fixtures/golden/pad_patches_cases.json`).

Why not "the 4 most textured patches" (v1): edges and text mask what a recapture leaves behind. Moire is a BROAD pattern (bands of 50-400 px
that no single 96 px patch of a busy region can show) and a screen's lattice / glare is clearest on FLAT areas (a plate's white background,
bodywork, sky). So the model is shown

  * NATIVE: 4 patches of the photo at the camera's own pixels, spread over the texture distribution (flat ... busy) of the plate region;
  * QUARTER: 4 patches of the whole photo reduced 4x (a 96 px patch there spans 384 px: room for a whole moire band),

and the image score is the mean of the two groups' mean logits (a group that cannot be cut - a photo too small - is skipped).
"""

from __future__ import annotations

import math

import numpy as np

PATCH = 96
STEP = PATCH // 2
QUANTILES = (0.15, 0.4, 0.65, 0.9, 0.3, 0.55, 0.8, 0.05, 0.95)     # the first four are the picks; the rest only fill a gap left by overlap
MIN_STD, MAX_CLIPPED = 1.5, 0.5
MIN_QUARTER_SIDE = 4 * (PATCH + 8)                                   # the photo must reduce to a view that still holds a patch


def reduce_by(img: np.ndarray, f: int) -> np.ndarray:
    """Exact box average by an integer factor, rounded to nearest (sum + f*f/2) // (f*f); the remainder rows / columns are cropped.
    Defined here (not Pillow's reduce) so the Dart port can reproduce it bit for bit."""
    if f == 1:
        return img
    h, w = img.shape[:2]
    h2, w2 = h // f * f, w // f * f
    a = img[:h2, :w2].astype(np.uint32).reshape(h2 // f, f, w2 // f, f, -1)
    return ((a.sum((1, 3)) + f * f // 2) // (f * f)).astype(np.uint8)


def spread_origins(img: np.ndarray, roi: tuple[int, int, int, int] | None = None, k: int = 4) -> list[tuple[int, int]]:
    """k top-left corners of non-overlapping 96 px patches inside ``roi`` (x0, y0, x1, y1; None = the whole image), taken at fixed texture
    quantiles of the candidate patches (green-channel std over a stride-2 sample), near-constant and clipped candidates rejected. Fewer than
    k only when the region holds fewer; [] when it holds none. Deterministic."""
    g = img[..., 1].astype(np.int64)
    h, w = g.shape
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else (max(0, roi[0]), max(0, roi[1]), min(w, roi[2]), min(h, roi[3]))
    cands = []
    for y in range(y0, y1 - PATCH + 1, STEP):
        for x in range(x0, x1 - PATCH + 1, STEP):
            t = g[y:y + PATCH:2, x:x + PATCH:2]
            n = t.size
            s1, s2 = int(t.sum()), int((t * t).sum())      # exact integers: the mean / variance below are then the same IEEE operations in every port
            mean = s1 / n
            sd = math.sqrt(max(0.0, s2 / n - mean * mean))
            clipped = int(((t < 3) | (t > 252)).sum())
            if sd < MIN_STD or clipped / n > MAX_CLIPPED:
                continue
            cands.append((sd, y, x))              # ties broken by position so every port orders them the same way
    if not cands:
        return []
    cands.sort()
    out: list[tuple[int, int]] = []
    for q in QUANTILES:
        _, y, x = cands[min(len(cands) - 1, int(q * len(cands)))]
        if all(abs(x - a) >= PATCH or abs(y - b) >= PATCH for a, b in out):
            out.append((x, y))
        if len(out) == k:
            break
    return out


def cut(img: np.ndarray, origins: list[tuple[int, int]], k: int = 4) -> np.ndarray | None:
    """[k, 96, 96, 3]; a short list is padded by repeating its patches (the model takes a fixed k)."""
    if not origins:
        return None
    o = [origins[i % len(origins)] for i in range(k)]
    return np.stack([img[y:y + PATCH, x:x + PATCH] for x, y in o])


def native_patches(rgb: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> np.ndarray | None:
    """4 patches at the camera's own pixels from the plate region; a plate smaller than a patch widens the region to 3 patches around it."""
    patches = cut(rgb, spread_origins(rgb, roi))
    if patches is None and roi is not None:
        x0, y0, x1, y1 = roi
        cx, cy, half = (x0 + x1) // 2, (y0 + y1) // 2, int(1.5 * PATCH)
        patches = cut(rgb, spread_origins(rgb, (cx - half, cy - half, cx + half, cy + half)))
    return patches


def quarter_patches(rgb: np.ndarray) -> np.ndarray | None:
    """4 patches from the whole photo reduced 4x; None when the photo is too small to hold one."""
    if min(rgb.shape[:2]) < MIN_QUARTER_SIDE:
        return None
    small = reduce_by(rgb, 4)
    return cut(small, spread_origins(small))


def groups(rgb: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> list[tuple[str, np.ndarray]]:
    out = []
    n, q = native_patches(rgb, roi), quarter_patches(rgb)
    if n is not None:
        out.append(("native", n))
    if q is not None:
        out.append(("quarter", q))
    return out
