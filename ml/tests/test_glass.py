"""Physics-simulation tests for the torch-reflecting-off-glass evidence (active.flash_glass).

Toy scenes only: they prove the code computes what the model says (additive light on glass vs multiplicative on real surfaces), and that the
rules do not fire on the real-surface cases we can simulate. They do NOT prove behaviour on real phones; the one real attack pair the rules
were designed on (a phone photographing a video) is described in docs/LIVENESS.md and is not committed (it shows a real registration plate).
"""

import numpy as np
import pytest
from scipy import ndimage as ndi

from vinplate.authenticity.active import flash_glass, retroreflection
from vinplate.authenticity.fusion import decide
from vinplate.authenticity.provenance import ProvenanceReport

H, W = 240, 400
PLATE = np.zeros((H, W), bool)
PLATE[90:150, 100:300] = True
INK = np.zeros((H, W), bool)
for _i in range(9):                                   # nine black characters, 7 px wide, 36 px tall (about a fifth of the plate)
    INK[102:138, 106 + 22 * _i: 113 + 22 * _i] = True
YY, XX = np.mgrid[0:H, 0:W]


def textured(seed):
    rng = np.random.default_rng(seed)
    g = sum(ndi.gaussian_filter(rng.standard_normal((H, W)), s) * a for s, a in ((1.5, 5), (5, 10), (16, 14), (40, 18)))
    g = (g - g.min()) / np.ptp(g)
    return np.clip(0.08 + 0.3 * g, 0, 1)


def to_u8(lin):
    return (255 * np.clip(lin, 0, 1) ** (1 / 2.2)).astype(np.uint8)[..., None].repeat(3, -1)


def blob(cy, cx, sy, sx, amp):
    return amp * np.exp(-(((YY - cy) / sy) ** 2 + ((XX - cx) / sx) ** 2))


def scene(kind, seed=0):
    """A plate (white background 0.30, black characters 0.02, linear light) on a textured body, with and without the torch."""
    rng = np.random.default_rng(seed)
    off = textured(seed)
    off[PLATE] = 0.30 + 0.006 * rng.standard_normal(int(PLATE.sum()))
    off[INK] = 0.02
    lit = 0.9 + 0.1 * rng.random((H, W))
    paint_lobe = blob(40, 200, 18, 45, 1.2)             # a glossy bumper / bonnet reflecting the torch, above the plate

    def retro(on, add=1.4):                              # reflective sheeting: the white background returns the torch, the black paint does not
        on = on.copy()
        on[PLATE & ~INK] = off[PLATE & ~INK] * 1.25 + add
        return on

    if kind == "glass_screen":                           # video on a glass screen: additive veil + a big saturated glare lobe over the plate's middle
        on = off + 0.06 * lit + blob(120, 200, 50, 35, 1.3)
    elif kind == "glass_screen_veil_only":               # the same glass without a lobe (the torch hit at an angle)
        on = off + 0.06 * lit
    elif kind == "glass_screen_strong_veil":             # glass with a strong torch: everything lifted by 0.4, the plate background 'lights up' but the characters are no longer black
        on = off + 0.4 * lit
    elif kind == "real_hsrp_hazy":                      # a real plate that lit up (sheeting) behind a hazy lens / case: +0.15 over everything
        on = retro(off * (1 + 0.25 * lit), 0.4) + 0.15
    elif kind == "glass_screen_faint":                   # a very weak veil: nothing measurable
        on = off + 0.012 * lit
    elif kind == "real_hsrp":                            # night, strong torch: diffuse parts x1.25, sheeting saturates
        on = retro(off * (1 + 0.25 * lit))
    elif kind == "real_hsrp_moderate":                   # a gentler torch: the sheeting lights up (u ~ 0.7) without saturating
        on = retro(off * (1 + 0.25 * lit), 0.4)
    elif kind == "real_hsrp_paint_lobe":                 # + a saturated highlight on the paint above the plate
        on = retro(off * (1 + 0.25 * lit), 0.4) + paint_lobe
    elif kind == "worn_plate":                           # old, dull plate: lit like the paint around it, nothing more
        on = off * (1 + 0.3 * lit)
    elif kind == "worn_plate_paint_lobe":
        on = off * (1 + 0.3 * lit) + paint_lobe
    elif kind == "matte_print":                          # diffuse everywhere, strong torch: plate and surround scale together
        on = off * (1 + 1.0 * lit)
    elif kind == "daylight":                             # the torch is negligible against the sun
        on = off * 1.02
        on[PLATE] = off[PLATE] * 1.12
    else:
        raise ValueError(kind)
    return to_u8(off), to_u8(on)


def glass_of(kind, seed=0, **kw):
    off, on = scene(kind, seed)
    return retroreflection(off, on, PLATE, **kw).glass


def test_glass_screen_is_flagged_even_when_the_ratio_test_cannot_judge_it():
    off, on = scene("glass_screen")
    r = retroreflection(off, on, PLATE)
    g = r.glass
    assert g is not None
    assert g["veil"] is True and g["dead"] is True and g["score"] >= 2.0, g
    assert g["lobe"] is True and g["score"] == 2.5, g
    assert g["contrast_ratio"] < 0.8 and g["plate_u"] < 0.3
    assert any("lowered the plate's own contrast" in x for x in g["reasons"])


def test_veil_alone_without_a_lobe_still_counts_as_glass():
    g = glass_of("glass_screen_veil_only")
    assert g["lobe"] is False and g["veil"] is True and g["dead"] is True and g["score"] == 2.0, g


@pytest.mark.parametrize("kind", ["real_hsrp", "real_hsrp_moderate", "real_hsrp_paint_lobe", "worn_plate", "matte_print", "daylight", "glass_screen_faint"])
def test_real_surfaces_and_unmeasurable_flashes_do_not_score(kind):
    g = glass_of(kind)
    assert g is not None and g["veil"] is False and g["score"] == 0.0 and g["reasons"] == [], (kind, g)


def test_a_glare_lobe_on_a_dead_plate_alone_is_only_a_hint():
    g = glass_of("worn_plate_paint_lobe")
    assert g["lobe"] is True and g["dead"] is True and g["veil"] is False
    assert g["score"] == 0.5, g


def test_real_retroreflective_plate_with_a_paint_highlight_is_never_glass():
    g = glass_of("real_hsrp_paint_lobe")
    assert g["lobe"] is True and g["dead"] is False and g["veil"] is False and g["score"] == 0.0, g
    g = glass_of("real_hsrp_moderate")
    assert g["lobe"] is False and g["dead"] is False and g["plate_u"] > 0.5 and g["contrast_ratio"] > 1.0, g       # sheeting RAISES the contrast
    g = glass_of("real_hsrp")                                  # saturated sheeting: the plate IS the lobe, nothing is left to measure, nothing fires
    assert g["lobe"] is False and g["score"] == 0.0, g


def test_hand_shake_between_the_frames_does_not_hide_the_glass():
    off, on = scene("glass_screen", 3)
    g = retroreflection(off, np.roll(np.roll(on, 3, axis=0), -4, axis=1), PLATE).glass
    assert g["veil"] is True and g["score"] >= 2.0, g


def test_painted_plate_needs_the_veil_and_gets_less_weight():
    g = glass_of("glass_screen", hsrp_expected=False)
    assert g["dead"] is None and g["veil"] is True and g["score"] == 1.5, g                     # veil 1.0 + lobe 0.5: nothing backs the veil up
    g = glass_of("glass_screen_veil_only", hsrp_expected=False)
    assert g["score"] == 1.0, g
    assert glass_of("worn_plate_paint_lobe", hsrp_expected=False)["score"] == 0.0


def test_flash_glass_is_none_when_there_is_nothing_to_measure():
    lo = np.full((200, 300), 0.3, np.float32)
    assert flash_glass(lo, lo, np.zeros((200, 300), bool)) is None
    assert flash_glass(lo[:64, :64], lo[:64, :64], np.ones((64, 64), bool)) is None           # fewer than 12 x 12 blocks
    off, _ = scene("glass_screen")
    assert retroreflection(off, off.copy(), PLATE).glass["score"] == 0.0                      # the torch did not fire


def test_glass_is_a_presentation_attack_cue_in_the_decision_and_replaces_the_weaker_ratio_cue():
    off, on = scene("glass_screen")
    r = retroreflection(off, on, PLATE)
    prov = ProvenanceReport()
    d = decide(prov, active={"retroreflection": r})
    assert d.pa_score == 2.5 and d.status == "review"
    assert any("reflected off glass" in x for x in d.reasons)
    # a ratio verdict (1.5) does not stack with the glass cue (the same flash event): the larger of the two counts, never both
    for glass_score, expect in ((2.0, 2.0), (1.5, 1.5), (0.5, 1.5)):
        active = {"retroreflection": {"verdict": "not_retroreflective", "glass": {"score": glass_score, "reasons": ["x"]}}}
        assert decide(prov, active=active).pa_score == expect, (glass_score, expect)
    # a retroreflective verdict is positive evidence and survives a hint-sized glass cue (a conflict is only a hint)
    hint = decide(prov, active={"retroreflection": {"verdict": "retroreflective", "glass": {"score": 0.5, "reasons": ["x"]}}})
    assert hint.pa_score == 0.5 and "retroreflection_passed" in hint.positive and hint.status == "no_flags"


def test_result_does_not_depend_on_the_photo_resolution():
    """The app hands the check 1600 px frames, the tests 400 px ones: the photo is box-averaged to ~320 px first, so thresholds mean the same."""
    up = lambda a: np.repeat(np.repeat(a, 4, axis=0), 4, axis=1)       # noqa: E731
    big_plate = up(PLATE)
    off, on = scene("glass_screen")
    g = retroreflection(up(off), up(on), big_plate).glass
    assert g["veil"] is True and g["dead"] is True and g["score"] >= 2.0, g
    for kind in ("real_hsrp", "real_hsrp_moderate", "real_hsrp_paint_lobe", "worn_plate", "daylight"):
        off, on = scene(kind)
        g = retroreflection(up(off), up(on), big_plate).glass
        assert g["veil"] is False and g["score"] == 0.0, (kind, g)


def test_a_strong_veil_is_believed_even_when_the_plate_background_lit_up():
    """Glass with a strong torch lifts the plate background by more than half of its headroom ('alive') - but the characters are lifted too, so the
    contrast collapses (ratio << 0.65). Sheeting cannot do that: the plate is lit up by the veil, not by retroreflection."""
    g = glass_of("glass_screen_strong_veil")
    assert g["dead"] is False and g["veil"] is True and g["contrast_ratio"] < 0.65, g
    assert g["score"] == 1.5, g


def test_a_mild_veil_on_a_plate_that_lit_up_like_sheeting_is_only_a_hint():
    """Lens haze / tone mapping / blur can shave 20-30 % off the contrast of a REAL reflective plate: that alone must not call it a screen."""
    g = glass_of("real_hsrp_hazy")
    assert g["dead"] is False and g["veil"] is True and 0.65 < g["contrast_ratio"] <= 0.8, g
    assert g["score"] == 0.5, g
