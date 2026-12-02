"""The v2 recapture model's patch selection (vinplate.authenticity.padpatches) and its use by PadModel / Authenticator.

These prove the selection is deterministic, stays inside the region, never overlaps, ignores flat / clipped areas, and that a v2 model is
scored on BOTH patch groups. They say nothing about detection accuracy (that is eval/pad_real_eval.py on real data).
"""

import numpy as np
import pytest

from vinplate.authenticity import padpatches as P
from vinplate.authenticity.assess import Authenticator, PadModel


def photo(w=960, h=540, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (60 + 100 * (xx / w)).astype(np.float32) + rng.normal(0, 14, (h, w))
    img = np.stack([base, base * 0.98, base * 0.9], -1)
    img[:, 2 * w // 3:] = 200 + rng.normal(0, 2.5, (h, w - 2 * w // 3, 1))        # a flat, plate-background-like third (sensor noise: sd 2.5)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_origins_are_deterministic_inside_the_region_and_never_overlap():
    img = photo()
    roi = (100, 80, 700, 400)
    a, b = P.spread_origins(img, roi), P.spread_origins(img, roi)
    assert a == b and 1 <= len(a) <= 4
    for x, y in a:
        assert roi[0] <= x and x + P.PATCH <= roi[2] and roi[1] <= y and y + P.PATCH <= roi[3]
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            assert abs(a[i][0] - a[j][0]) >= P.PATCH or abs(a[i][1] - a[j][1]) >= P.PATCH


def test_the_picks_span_flat_to_busy_not_just_the_most_textured():
    img = photo()
    g = img[..., 1].astype(np.float64)
    sds = [g[y:y + P.PATCH, x:x + P.PATCH].std() for x, y in P.spread_origins(img)]
    assert min(sds) < 5 and max(sds) > 8                      # a flat patch AND a busy one: the v1 picker only ever returned the busy ones


def test_flat_clipped_and_constant_areas_are_rejected():
    assert P.spread_origins(np.full((400, 400, 3), 128, np.uint8)) == []
    assert P.spread_origins(np.full((400, 400, 3), 255, np.uint8)) == []
    img = photo(640, 360)
    img[:, :] = 255                                           # everything blown out
    assert P.spread_origins(img) == []


def test_quarter_view_needs_a_big_enough_photo_and_reduce_is_an_exact_box_average():
    assert P.quarter_patches(photo(300, 200)) is None
    q = P.quarter_patches(photo(960, 540))
    assert q is not None and q.shape == (4, 96, 96, 3)
    img = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    r = P.reduce_by(img, 4)
    assert r.shape == (2, 2, 3)
    assert r[0, 0, 0] == (int(img[:4, :4, 0].astype(int).sum()) + 8) // 16     # round-to-nearest box mean
    assert P.reduce_by(photo(833, 479), 4).shape[:2] == (479 // 4, 833 // 4)   # remainder rows / columns cropped


def test_a_plate_smaller_than_a_patch_widens_the_window():
    img = photo(960, 540)
    g = dict(P.groups(img, (400, 250, 480, 290)))
    assert "native" in g and g["native"].shape == (4, 96, 96, 3)


class FakeOnnx:
    def __init__(self, logits):
        self.logits, self.calls = logits, 0

    def run(self, _, feeds):
        self.calls += 1
        return [np.full((4,), self.logits.pop(0), np.float32)]


def test_a_v2_model_scores_both_groups_and_averages_their_logits():
    m = PadModel.__new__(PadModel)
    m.sess, m.provider, m.multiscale = FakeOnnx([3.0, -1.0]), "cpu", True
    p, note = m.score_image(photo(960, 540))
    assert note is None and p == pytest.approx(1 / (1 + np.exp(-1.0)))          # mean(3, -1) = 1
    assert m.sess.calls == 2


def test_authenticator_uses_the_v2_path_only_for_a_multiscale_model():
    m = PadModel.__new__(PadModel)
    m.sess, m.provider, m.multiscale = FakeOnnx([0.0, 0.0, 0.0, 0.0]), "cpu", True
    score, note = Authenticator(m).recapture_score(photo(960, 540), (100, 80, 700, 400))
    assert score == pytest.approx(0.5) and m.sess.calls == 2
    seen = []
    Authenticator(lambda patches: seen.append(len(patches)) or 0.3).recapture_score(photo(960, 540), (100, 80, 700, 400))
    assert seen == [4]                                                          # a plain callable keeps the single-call v1 behaviour
