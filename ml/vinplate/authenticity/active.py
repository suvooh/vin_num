"""Active / multi-frame physical checks for presentation attacks (photo of a screen or print).

These need capture support: the app must lock exposure and ISO and take a short burst, with one
frame flash-OFF and one flash-ON a few tens of ms apart, plus (for parallax) IMU data. They are
the strongest *physical* separators between a real vehicle and a re-photographed picture of one,
and they do not depend on the attacker's screen resolution or moire suppression.

1. ``retroreflection``  HSRP sheeting is retroreflective: flash light returns straight to the
   lens, so under flash the plate brightens far more than the (diffusely reflecting) paint and
   plastic around it. A screen EMITS its own light (flash barely changes it); a print reflects
   diffusely like everything else (plate and surround brighten alike). Ratio of the plate's
   flash gain to its surround's flash gain separates the three.
     * applies ONLY to retroreflective plates (HSRP). An old painted plate is "not retroreflective"
       for innocent reasons, so the caller must say ``hsrp_expected``; otherwise the verdict is
       "inconclusive" - never a fraud signal on its own.
2. ``planarity``  A screen or print is one flat plane; a real scene has depth. Between two frames
   with camera TRANSLATION, a flat scene's motion is a single homography; depth breaks it.
   Weak evidence: needs real translation (not pure rotation, which also looks planar), a textured
   scene with real depth, and does not cover a screen held in front of a real background. Use it
   only as supporting evidence.

Every verdict has an "inconclusive" outcome and says why. Thresholds are provisional and were
only exercised against a physics *simulation* in tests - they have not been validated on real
captures. That validation is the first thing to do with the capture-app data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------------------- helpers
def _lum_linear(rgb: np.ndarray) -> np.ndarray:
    """Approximate linear luminance (sRGB-ish gamma 2.2)."""
    x = (rgb.astype(np.float32) / 255.0) ** 2.2
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Sub-pixel displacement (dx, dy) of content from ``a`` to ``b`` (feature at p in a is at
    p+d in b) by phase correlation, and the correlation peak height (confidence 0..1)."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-6
    c = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    peak = float(c[iy, ix])

    def refine(m1, m0, p1):  # parabolic peak interpolation
        den = m1 - 2 * m0 + p1
        return 0.0 if abs(den) < 1e-9 else 0.5 * (m1 - p1) / den

    dx = ix + refine(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    dy = iy + refine(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    dx = dx - w if dx > w / 2 else dx
    dy = dy - h if dy > h / 2 else dy
    return float(dx), float(dy), peak


def align_translation(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """Shift ``mov`` (HxWx3) by whole pixels so it lines up with ``ref`` - compensates the small
    hand-shake between a flash-off and a flash-on frame. Uses luminance phase correlation."""
    ga, gb = _lum_linear(ref) ** 0.5, _lum_linear(mov) ** 0.5
    dx, dy, _ = phase_shift(gb, ga)   # displacement that moves mov onto ref
    return np.roll(np.roll(mov, int(round(dy)), axis=0), int(round(dx)), axis=1)


# ------------------------------------------------------------------ 1. retroreflection
MAX_GAIN_SPREAD = 2.5      # p90/p10 of the flash gain over the bright plate background: above this it is not uniform
HOTSPOT_P90_OVER_P50 = 3.0
HOTSPOT_MAX_MEDIAN_GAIN = 2.0
GAIN_MIN_PIXELS = 50


@dataclass
class RetroResult:
    verdict: str                      # retroreflective | not_retroreflective | specular_hotspot | inconclusive
    ratio: float | None = None
    gain_plate: float | None = None
    gain_surround: float | None = None
    reasons: list[str] = field(default_factory=list)
    gain_spread: float | None = None  # p90/p10 of the per-pixel flash gain over the plate background (1.0 = uniform)
    hotspot: bool = False             # the gain is concentrated in a small bright spot (glare on glass), not plate-wide
    power: float | None = None        # how strongly the flash lit ordinary diffuse surfaces (gain - 1), see flash_power()
    glass: dict | None = None         # the torch reflecting off glass in front of the scene (flash_glass().as_dict()), computed whatever the verdict

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# ---- the torch reflecting off a flat glossy surface IN FRONT of the scene (a screen's glass, a laminated print)
# Measured on a REAL attack pair (a phone photographing a video of a plate, 2026-11-25): one huge saturated glare lobe, and - on the
# ends of the plate the lobe did not cover - NO retroreflective response (the plate gained only ~8 % of the brightening it could show)
# while the plate's own contrast FELL by a third (black characters lifted as much as the white background: ink 0.11 -> 0.23, background
# 0.47 -> 0.54 in linear light; the no-flash control kept its contrast at 0.98). A glass surface ADDS light; a real surface (diffuse or
# retroreflective) SCALES with its own brightness, so black characters stay black. The older "plate vs surround gain ratio" test could not
# judge this pair at all ("no headroom": the torch was so strong that even a real plate would have saturated). These cues need no
# ratio and no headroom, only the shape of the response, and they are read on the plate itself (one surface, one illumination: nothing
# a patchy ambient light or a far bright background could fake). Distribution statistics (percentiles of the same plate pixels in each
# frame), so a pixel or two of hand shake between the frames does not matter.
GLASS_BLOCK, GLASS_TARGET = 8, 320                                         # analysis blocks; the photo is box-averaged to ~320 px on its long side first
LOBE_D, LOBE_SAT, LOBE_MIN_AREA, LOBE_OUTSIDE = 0.20, 0.95, 0.02, 0.20      # lobe: flash adds >= 0.2, core clipped, >= 2 % of the photo, >= 20 % beyond the plate
LOBE_GROW = 1                                                               # blocks the lobe is grown by before 'away from the glare' is measured (2 left too
                                                                            # little of the plate on the real pair: the score flipped with a pixel of misalignment)
DEAD_U, ALIVE_U, DEAD_MIN_PIXELS = 0.30, 0.50, 60                           # plate bg reached <= 30 % (dead) / >= 50 % (alive) of the gain it could show
VEIL_MIN_PIXELS, VEIL_MIN_C, VEIL_RATIO, VEIL_PCT = 150, 0.35, 0.80, (10.0, 80.0)   # plate contrast under the torch <= 80 % of before (ink = p10, background = p80)
VEIL_STRONG = 0.65                                                          # a loss this big (<= 65 %) is believed even on a plate that lit up like sheeting


@dataclass
class GlassResult:
    lobe: bool = False                  # a large saturated glare lobe that spills beyond the plate
    lobe_area: float = 0.0              # share of the photo
    lobe_outside: float = 0.0           # share of the lobe beyond the (grown) plate box
    dead: bool | None = None            # the plate, away from the lobe, did not light up (True) / lit up like sheeting (False) / unmeasurable or in between (None)
    plate_u: float | None = None        # median share of the achievable gain the plate background reached outside the lobe
    veil: bool = False                  # the plate lost contrast under the torch (black characters lifted as much as the background)
    contrast_ratio: float | None = None  # plate contrast with the torch / without (1.0 = unchanged; real plates keep or gain contrast)
    score: float = 0.0                  # attack-score contribution, see flash_glass()
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        r = lambda v, n=3: None if v is None else round(float(v), n)   # noqa: E731
        return {"lobe": self.lobe, "lobe_area": r(self.lobe_area), "lobe_outside": r(self.lobe_outside), "dead": self.dead, "plate_u": r(self.plate_u),
                "veil": self.veil, "contrast_ratio": r(self.contrast_ratio), "score": self.score, "reasons": list(self.reasons)}


def _bmean(a: np.ndarray, b: int) -> np.ndarray:
    h, w = a.shape
    nh, nw = h // b, w // b
    return a[: nh * b, : nw * b].reshape(nh, b, nw, b).mean((1, 3))


def flash_glass(lo: np.ndarray, ln: np.ndarray, pm: np.ndarray, hsrp_expected: bool = True, eps: float = 1e-3) -> GlassResult | None:
    """Is the torch reflecting off glass in front of the scene?  ``lo`` / ``ln``: aligned linear luminance without / with the torch;
    ``pm``: plate mask. None when the photo is too small or has no plate region.

    Three cues, all read on the plate pixels the glare lobe does not cover (R):
      lobe  a large saturated glare blob that spills beyond the plate (a light source mirrored on a flat glossy surface);
      dead  the plate background reached <= 30 % of the brightening it could show (sheeting would light up: >= 50 %);
      veil  the plate's contrast (p80 - p10) / (p80 + p10) fell to <= 80 % under the torch (additive light; sheeting and diffuse paint keep it).
    Score (a provisional attack weight): veil + dead plate 2.0; veil with the plate in between / unmeasured 1.5; veil on a painted plate 1.0
    (nothing to back it up); each +0.5 with the lobe; a MILD veil (> 65 % of the contrast kept) on a plate that lit up like sheeting 0.5
    (conflict: blur, tone mapping, lens haze); lobe + dead plate without a veil 0.5; otherwise 0."""
    B = GLASS_BLOCK
    f = max(1, (max(lo.shape) + GLASS_TARGET // 2) // GLASS_TARGET)       # the thresholds were tuned at ~320 px: a 1600 px frame is averaged down 5x first
    if f > 1:
        lo, ln = _bmean(lo, f), _bmean(ln, f)
        pm = _bmean(pm.astype(np.float32), f) >= 0.5
    bo, bn = _bmean(lo, B), _bmean(ln, B)
    nh, nw = bo.shape
    if nh < 12 or nw < 12:
        return None
    pmb = _bmean(pm.astype(np.float32), B) >= 0.5
    if not pmb.any():
        return None
    ys, xs = np.nonzero(pmb)
    py0, py1, px0, px1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    pw, ph = px1 - px0 + 1, py1 - py0 + 1
    D = bn - bo
    g = GlassResult()

    # (1) the lobe: the biggest 4-connected region of D >= LOBE_D that holds a clipped block
    comp = None
    lab, n = ndi.label(D >= LOBE_D)
    best = 0.0
    for k in range(1, n + 1):
        c = lab == k
        if (bn[c] >= LOBE_SAT).any():
            s = float(D[c].sum())
            if s > best:
                best, comp = s, c
    lobe_px = np.zeros(lo.shape, bool)
    if comp is not None:
        g.lobe_area = float(comp.mean())
        gx, gy = max(1, int(0.1 * pw + 0.5)), max(1, int(0.1 * ph + 0.5))
        box = np.zeros_like(comp)
        box[max(0, py0 - gy): py1 + gy + 1, max(0, px0 - gx): px1 + gx + 1] = True
        g.lobe_outside = float((comp & ~box).sum() / comp.sum())
        g.lobe = g.lobe_area >= LOBE_MIN_AREA and g.lobe_outside >= LOBE_OUTSIDE
        grown = ndi.binary_dilation(comp, iterations=LOBE_GROW) if LOBE_GROW > 0 else comp       # (scipy: iterations=0 would mean 'until nothing changes')
        up = np.kron(grown, np.ones((B, B), bool))                                                # the lobe's penumbra is not "away from the glare"
        lobe_px[: up.shape[0], : up.shape[1]] = up
    R = pm & ~lobe_px

    # (2) dead: away from the lobe the plate background reached only a small share of the gain a reflective plate would show
    if hsrp_expected:
        med = float(np.median(lo[pm]))
        bgm = R & (lo >= 0.5 * med) & (lo <= 0.9)
        if int(bgm.sum()) >= DEAD_MIN_PIXELS:
            gain = (ln[bgm] + eps) / (lo[bgm] + eps)
            gmax = (1.0 + eps) / (lo[bgm] + eps)
            u = (gain - 1.0) / np.maximum(gmax - 1.0, 1e-3)
            g.plate_u = float(np.median(u))
            g.dead = True if g.plate_u <= DEAD_U else (False if g.plate_u >= ALIVE_U else None)

    # (3) veil: the plate lost contrast under the torch (needs visible characters in R: C_off >= 0.35)
    if int(R.sum()) >= VEIL_MIN_PIXELS:
        po, pn = np.percentile(lo[R], VEIL_PCT), np.percentile(ln[R], VEIL_PCT)
        c_off = float((po[1] - po[0]) / (po[1] + po[0] + 1e-6))
        c_on = float((pn[1] - pn[0]) / (pn[1] + pn[0] + 1e-6))
        if c_off >= VEIL_MIN_C:
            g.contrast_ratio = c_on / c_off
            g.veil = g.contrast_ratio <= VEIL_RATIO

    # The veil is the physical proof (nothing real loses contrast under a torch); 'dead' backs it up; the lobe only corroborates.
    if g.veil:
        if hsrp_expected and g.dead is False and g.contrast_ratio > VEIL_STRONG:
            g.score = 0.5                 # conflicting: the plate lit up like sheeting yet lost a little contrast (blur? tone mapping? lens haze?) - a hint only
        else:
            g.score = (2.0 if g.dead else 1.5) if hsrp_expected else 1.0      # a painted plate has no 'dead' to back the veil up: a smaller weight
            if g.lobe:
                g.score += 0.5
    elif g.lobe and g.dead:
        g.score = 0.5                     # a glare lobe on a plate that did not respond, nothing more: a hint, it adds to other cues
    if g.score > 0:
        if g.lobe:
            g.reasons.append(f"the torch left a saturated glare lobe covering {g.lobe_area:.0%} of the photo, {g.lobe_outside:.0%} of it beyond the plate: "
                             "the reflection of a light source on a flat glossy surface")
        if g.dead:
            g.reasons.append(f"away from the glare the plate reached only {max(g.plate_u, 0.0):.0%} of the brightening reflective sheeting shows")
        if g.veil:
            g.reasons.append(f"the torch lowered the plate's own contrast to {g.contrast_ratio:.0%} of what it was (the black characters were lifted as much as the "
                             "background: glass adds light, a real plate does not)")
    return g


# ---- is the flash strong enough to say anything?  (the false-spoof fix, see docs/LIVENESS.md)
# A retroreflective plate returns the torch ~100-1000x better than a diffuse surface, so wherever the flash lights ordinary
# surfaces by even a few percent a REAL plate glows several-fold. But in shade / daylight the flash adds ~0-10% to everything
# and a real plate shows only ~1.1x: "ratio <= 1.4" there is NOT evidence of a screen. The test may only call a plate
# "not retroreflective" when the flash demonstrably lit something diffuse (power >= need), measured against the noise floor.
MIN_POWER, MIN_PLATE_LIFT, NOISE_K, DEFAULT_NOISE = 0.10, 0.20, 4.0, 0.04


def flash_power(lo: np.ndarray, ln: np.ndarray, skip: np.ndarray | None = None, step: int = 16) -> float:
    """75th percentile of (flash gain - 1) over 16px blocks of the frame, outside ``skip``, whose flash-OFF luminance is
    neither near-black nor clipped. 0.0 when there are too few such blocks."""
    h, w = lo.shape
    hh, ww = h // step * step, w // step * step
    if hh < step * 4 or ww < step * 4:
        return 0.0
    bo = lo[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3))
    bn = ln[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3))
    ok = (bo >= 0.03) & (bo <= 0.8)
    if skip is not None:
        sk = skip[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3)) > 0.0
        ok &= ~sk
    if int(ok.sum()) < 20:
        return 0.0
    g = (bn[ok] + 1e-3) / (bo[ok] + 1e-3)
    return max(0.0, float(np.percentile(g, 75)) - 1.0)


def gain_noise(off: np.ndarray, off2: np.ndarray, skip: np.ndarray | None = None, step: int = 16, align: bool = True) -> tuple[float, float] | None:
    """The pipeline's own noise, measured on two flash-OFF frames of the same scene: (sigma, drift) of the block gain
    log(L2 / L1) over ``step``-px blocks that are neither near-black nor clipped. ``sigma`` = 1.4826 x MAD (hand shake,
    sensor noise, tone-mapping wobble, flicker); ``drift`` = the median (a global exposure change between the frames).
    The flash test needs the flash to beat max(sigma, |drift|) by NOISE_K. ``None`` with too few usable blocks."""
    if align:
        off2 = align_translation(off, off2)
    l1, l2 = _lum_linear(off), _lum_linear(off2)
    h, w = l1.shape
    hh, ww = h // step * step, w // step * step
    if hh < step * 4 or ww < step * 4:
        return None
    b1 = l1[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3))
    b2 = l2[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3))
    ok = (b1 >= 0.03) & (b1 <= 0.8)
    if skip is not None:
        ok &= ~(skip[:hh, :ww].reshape(hh // step, step, ww // step, step).mean((1, 3)) > 0.0)
    if int(ok.sum()) < 20:
        return None
    d = np.log((b2[ok] + 1e-3) / (b1[ok] + 1e-3))
    med = float(np.median(d))
    return float(1.4826 * np.median(np.abs(d - med))), med


def retroreflection(off: np.ndarray, on: np.ndarray, plate_mask: np.ndarray, *,
                    hsrp_expected: bool = True, min_ratio: float = 2.5, max_ratio: float = 1.4,
                    ring_px: int | None = None, align: bool = True, noise: float = DEFAULT_NOISE) -> RetroResult:
    """``off`` / ``on``: flash-off and flash-on RGB frames of the same scene (same exposure
    settings). ``plate_mask``: bool HxW of the plate's *white background* region (the detector's
    rectified quad, eroded so characters/border are mostly excluded is fine - medians are used).
    ``noise``: the measured 1-sigma noise of a no-flash gain (from two flash-OFF frames); the flash must beat it by NOISE_K."""
    if align:
        on = align_translation(off, on)
    lo, ln = _lum_linear(off), _lum_linear(on)
    pm = plate_mask.astype(bool)
    glass = flash_glass(lo, ln, pm, hsrp_expected)           # whatever the retro verdict (even 'no headroom', or a painted plate)
    gd = None if glass is None else glass.as_dict()
    if not hsrp_expected:
        return RetroResult("inconclusive", reasons=["plate is not expected to be retroreflective (non-HSRP)"], glass=gd)
    r = ring_px or max(6, int(0.5 * np.sqrt(pm.sum())))
    ring = ndi.binary_dilation(pm, iterations=r) & ~ndi.binary_dilation(pm, iterations=max(2, r // 4))
    if pm.sum() < 300 or ring.sum() < 300:
        return RetroResult("inconclusive", reasons=["plate or surround region too small to measure"], glass=gd)
    eps = 1e-3
    off_p, on_p = float(np.median(lo[pm])), float(np.median(ln[pm]))
    off_r, on_r = float(np.median(lo[ring])), float(np.median(ln[ring]))
    gp, gr = (on_p + eps) / (off_p + eps), (on_r + eps) / (off_r + eps)
    res = RetroResult("inconclusive", gain_plate=round(gp, 3), gain_surround=round(gr, 3), glass=gd)
    if max(gp, gr) < 1.03:
        res.reasons.append("flash does not appear to have fired (no frame brightened)")
        return res
    if off_p > 0.85:
        res.reasons.append("plate already saturated without flash (strong ambient light): not measurable")
        return res
    if off_p < 0.01 and off_r < 0.01:
        res.reasons.append("scene too dark in the flash-off frame")
        return res
    # Headroom: the sensor clips at 1.0, so the largest gain the plate can show is (1)/(off_p).
    # If that cannot reach min_ratio relative to the surround's gain, a retroreflective plate
    # would be MEASURED as "not retroreflective" - the worst failure here - so refuse to judge.
    headroom = (1.0 + eps) / (off_p + eps)
    if headroom / max(gr, 1.0) < min_ratio * 1.15:
        res.reasons.append(f"no headroom: plate is already {off_p:.2f} (linear) without flash, so it cannot show "
                           f"a {min_ratio}x gain. Meter exposure on the plate (aim <= ~0.3) and lock it for both frames.")
        return res
    res.ratio = round(gp / gr, 3)
    spread, hotspot = gain_uniformity(lo, ln, pm, eps)
    res.gain_spread = None if spread is None else round(spread, 3)
    res.hotspot = hotspot
    power = max(gr - 1.0, flash_power(lo, ln, ndi.binary_dilation(pm, iterations=r)))   # plate + its surround ring are skipped by the frame statistic
    res.power = round(power, 3)
    need_power, need_plate = max(MIN_POWER, NOISE_K * noise), max(MIN_PLATE_LIFT, NOISE_K * noise)
    if hsrp_expected and hotspot:
        # A bright spot on an otherwise unchanged plate is a reflection of the flash on a glossy surface (the glass
        # of a screen, a laminated print), not the plate-wide return of retroreflective sheeting.
        res.verdict = "specular_hotspot"
        res.reasons.append("the flash lit a small hot-spot on the plate while the rest barely changed: that is glare on a "
                           "glossy surface (a screen or print), not the plate-wide return of retroreflective sheeting")
    elif res.ratio >= min_ratio:
        if spread is None or spread <= MAX_GAIN_SPREAD:
            res.verdict = "retroreflective"
        else:
            res.reasons.append(f"the flash gain is not uniform across the plate (p90/p10 = {spread:.1f} > {MAX_GAIN_SPREAD}): "
                               "retroreflective sheeting brightens evenly, so this is not accepted as proof")
    elif power < need_power and (gp - 1.0) < need_plate:
        res.reasons.append(f"the flash was too weak against the ambient light to test the plate: it brightened the surroundings by only "
                           f"{power:.0%} and the plate by {gp - 1.0:.0%} (needs >= {need_power:.0%} / {need_plate:.0%}, 4x the measured noise). "
                           "Retake in shade or at dusk, or closer.")
    elif res.ratio <= max_ratio:
        if power >= need_power:
            res.verdict = "not_retroreflective"
            res.reasons.append(f"plate brightened {gp:.2f}x under flash vs {gr:.2f}x for its surround while the flash lit the surroundings "
                               f"by {power:.0%} (a screen emits its own light; a print reflects like its surroundings)")
        else:
            res.reasons.append("the flash lit the plate slightly but not the surroundings: too weak to judge")
    else:
        res.reasons.append("ratio in the grey zone between retroreflective and not")
    return res


def gain_uniformity(lo: np.ndarray, ln: np.ndarray, plate: np.ndarray, eps: float = 1e-3) -> tuple[float | None, bool]:
    """How evenly the flash brightened the plate. Retroreflective sheeting returns the light straight back, so
    the WHOLE white background gains about the same factor. A flash reflected off glass (a screen, a glossy print)
    lights a small spot: a few pixels gain a lot, the rest nothing. Over the plate-mask pixels that are bright
    without flash (the white background, not the dark characters): G = (on + eps) / (off + eps);
    returns (p90/p10, hotspot) with hotspot = p90/p50 >= 3 and median G < 2. (None, False) with too few pixels."""
    pm = plate.astype(bool)
    bg = pm & (lo >= 0.5 * float(np.median(lo[pm])))
    if int(bg.sum()) < GAIN_MIN_PIXELS:
        return None, False
    g = (ln[bg] + eps) / (lo[bg] + eps)
    p10, p50, p90 = (float(v) for v in np.percentile(g, [10, 50, 90]))
    return p90 / p10, bool(p90 / p50 >= HOTSPOT_P90_OVER_P50 and p50 < HOTSPOT_MAX_MEDIAN_GAIN)


# ------------------------------------------------------------------------- 2. planarity
@dataclass
class PlanarityResult:
    verdict: str                      # planar | non_planar | inconclusive
    residual_px: float | None = None
    baseline_px: float | None = None
    tiles: int = 0
    inlier_frac: float | None = None
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _dlt(p: np.ndarray, q: np.ndarray) -> np.ndarray | None:
    def norm(x):
        c = x.mean(0)
        s = np.sqrt(2) / (np.sqrt(((x - c) ** 2).sum(1)).mean() + 1e-9)
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return (np.c_[x, np.ones(len(x))] @ T.T)[:, :2], T

    pn, tp = norm(p)
    qn, tq = norm(q)
    A = []
    for (x, y), (u, v) in zip(pn, qn):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    try:
        h = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    except np.linalg.LinAlgError:
        return None
    H = np.linalg.inv(tq) @ h @ tp
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)


def _apply(H, p):
    x = np.c_[p, np.ones(len(p))] @ H.T
    return x[:, :2] / x[:, 2:3]


def planarity(a: np.ndarray, b: np.ndarray, *, work: int = 512, tile: int = 64,
              min_baseline_px: float = 1.5, seed: int = 0) -> PlanarityResult:
    """Is the motion between two frames explained by ONE plane? ``a``/``b``: RGB frames.
    Statistic: the fraction of tile motions the best single homography explains (RANSAC inlier
    fraction). A median residual would be dominated by whichever plane covers most tiles."""
    sc = work / max(a.shape[:2])
    ga = ndi.zoom(_lum_linear(a) ** 0.5, sc, order=1)
    gb = ndi.zoom(_lum_linear(b) ** 0.5, sc, order=1)
    ga, gb = ga - ndi.gaussian_filter(ga, 6), gb - ndi.gaussian_filter(gb, 6)   # texture only
    h, w = ga.shape
    P, Q = [], []
    for y in range(0, h - tile + 1, tile // 2):
        for x in range(0, w - tile + 1, tile // 2):
            ta, tb = ga[y : y + tile, x : x + tile], gb[y : y + tile, x : x + tile]
            if ta.std() < 0.004 or tb.std() < 0.004:
                continue
            dx, dy, pk = phase_shift(ta, tb)
            if pk < 0.18 or abs(dx) > tile / 3 or abs(dy) > tile / 3:
                continue
            c = np.array([x + tile / 2, y + tile / 2])
            P.append(c)
            Q.append(c + [dx, dy])
    res = PlanarityResult("inconclusive", tiles=len(P))
    if len(P) < 12:
        res.reasons.append("too few textured, matchable tiles")
        return res
    P, Q = np.array(P), np.array(Q)
    mot = np.linalg.norm(Q - P, axis=1)
    base = float(np.median(mot))
    res.baseline_px = round(base, 2)
    if base < min_baseline_px:
        res.reasons.append(f"camera moved only {base:.2f}px at {work}px width: not enough baseline")
        return res
    rng = np.random.default_rng(seed)
    tau = max(0.35, 0.06 * base)                     # px tolerance at the working resolution
    best, best_in = None, -1
    with np.errstate(all="ignore"):
        for _ in range(300):
            idx = rng.choice(len(P), 4, replace=False)
            H = _dlt(P[idx], Q[idx])
            if H is None:
                continue
            err = np.linalg.norm(_apply(H, P) - Q, axis=1)
            n_in = int(np.nansum(err <= tau))
            if n_in > best_in:
                best, best_in, best_err_all = H, n_in, err
    if best is None:
        return res
    frac = best_in / len(P)
    res.residual_px = round(float(np.nanmedian(best_err_all)), 3)
    res.inlier_frac = round(frac, 3)
    if frac >= 0.85:
        res.verdict = "planar"
        res.reasons.append(f"{frac:.0%} of tiles move as ONE plane (motion {base:.1f}px). Consistent with a screen/print - "
                           "but also with a flat, shallow scene or a pure camera rotation.")
    elif frac < 0.8:
        res.verdict = "non_planar"
    else:
        res.reasons.append("ambiguous planarity")
    return res
