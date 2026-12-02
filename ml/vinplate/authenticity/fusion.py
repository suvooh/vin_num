"""Combine authenticity evidence into one decision. Deliberately conservative.

Rules, in order:
  1. A hard provenance flag (declared AI / screenshot / print, failed C2PA validation,
     undecodable file) or a failed attestation check  ->  reject.
  2. Presentation-attack (photo of a screen or print) evidence is summed from independent signals,
     each with a weight. >= REVIEW_AT -> review;  >= REJECT_AT -> reject. A single weak cue can
     never reject: wrongly rejecting a genuine customer is a real cost too.
        a screen / laptop / TV / phone is visible             0.3-3.0  (devices.device_evidence: a confident, prominent
                                                                       device 1.5-2.0; a small or unsure one 0.3-0.5)
        screen / interface text visible in the scene         0.5-3.0  (see scene.screen_context: URL 1.0,
                                                                       >=3 interface words 1.5, >=14 text lines 0.5)
        torch reflected off glass in front of the scene       0.5-2.5 (active.flash_glass: the plate lost contrast under the torch
                                                                       - additive light - plus a dead plate / a glare lobe; replaces the
                                                                       cue below when larger, it is the same flash event)
        retroreflection failed under flash (HSRP expected)   1.5   only when the flash demonstrably lit the surroundings
                                                                    (active.retroreflection: a weak flash is `inconclusive`);
                                                                    real HSRP plates can fail it (old, dirty, wet, steep angle)
        learned recapture score >= 0.9 / 0.7 / 0.5           1.5 / 1.0 / 0.5   (the caller passes the SECOND-highest score of the
                                                                    photos: one outlier photo cannot flag a bundle)
        moire / chroma-moire pattern                         1.0
        horizontal (rolling-shutter) banding                 0.5   weak
        flash lit a small hot-spot, not the whole plate      0.5   glare: a real HSRP plate is glossy too
        motion fits a single plane                           0.3   weak (see active.planarity)
  3. Other soft flags (editor metadata, stale EXIF thumbnail, tamper / AI-generated model
     above threshold, ELA / noise / JPEG-grid flags)  ->  review.
  4. Otherwise ``no_flags``. That is NOT "authentic". ``assurance`` says what actually backs the
     image ("none" / "attested" / "c2pa") and ``positive`` lists affirmative physical evidence
     (e.g. "retroreflection_passed"). Nothing here may auto-approve a high-value action on
     assurance "none" with no positive evidence; that is the caller's policy (``require_assurance``).

Every check that did not run is listed in ``not_run``: a missing model or a missing flash frame
is never silently treated as a pass. All weights/thresholds are PROVISIONAL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vinplate.authenticity.forensics import ForensicsReport
from vinplate.authenticity.provenance import ProvenanceReport

ASSURANCE_ORDER = ["none", "attested", "c2pa"]
MODEL_THRESHOLDS = {"tamper": 0.5, "ai_generated": 0.5}          # generic models -> review
REVIEW_AT, REJECT_AT = 1.0, 3.0
SPOOF_AT, DEVICE_SPOOF_AT = 2.0, 1.5      # pa score that LABELS a bundle a suspected spoof; a device score that does so by itself
PA_FLAGS = {"periodic_pattern": 1.0, "chroma_periodic_pattern": 1.0, "horizontal_banding": 0.5}
ACTIVE_CHECKS = ("retroreflection", "planarity")


@dataclass
class AuthDecision:
    status: str                       # reject | review | no_flags
    assurance: str                    # none | attested | c2pa
    reasons: list[str] = field(default_factory=list)
    not_run: list[str] = field(default_factory=list)
    positive: list[str] = field(default_factory=list)
    pa_score: float = 0.0
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _glass(x) -> dict:
    """The torch-reflecting-off-glass result carried by a RetroResult (object or dict); {} when absent."""
    g = None if x is None else (x.get("glass") if isinstance(x, dict) else getattr(x, "glass", None))
    return g or {}


def _verdict(x) -> str | None:
    if x is None:
        return None
    return x.get("verdict") if isinstance(x, dict) else x.verdict


def decide(
    provenance: ProvenanceReport,
    forensics: ForensicsReport | None = None,
    attestation: dict | None = None,
    model_scores: dict[str, float] | None = None,
    require_assurance: str | None = None,
    active: dict | None = None,
    context: dict | None = None,
    device: dict | None = None,
) -> AuthDecision:
    """``attestation``: result of the SERVER-side check of the capture, e.g.
    ``{"verified": True, "device_integrity": True, "nonce_ok": True, "hash_matches": True}``.
    ``active``: ``{"retroreflection": RetroResult, "planarity": PlanarityResult}`` from
    ``authenticity.active`` (needs the flash-off/flash-on burst). ``model_scores``: optional
    trained detectors, keys ``recapture`` / ``tamper`` / ``ai_generated`` in 0..1. ``context``: the scene's
    ``screen_context`` (interface text read by the OCR); its ``score`` is ALREADY the weighted presentation-attack
    contribution (0..3). ``device``: ``{"score": 0..3, "reasons": [...]}``, the screen / device evidence aggregated over the photos
    (``devices.device_evidence``); its score is likewise ALREADY the weighted contribution."""
    reasons: list[str] = []
    reject = review = False
    positive: list[str] = []
    model_scores = model_scores or {}

    for f in provenance.hard:
        reject = True
        reasons.append(f"{f.code}: {f.detail}")

    assurance = "none"
    if attestation is not None:
        bad = [k for k in ("verified", "device_integrity", "nonce_ok", "hash_matches") if attestation.get(k) is False]
        if bad:
            reject = True
            reasons.append(f"attestation failed: {', '.join(bad)}")
        elif attestation.get("verified"):
            assurance = "attested"
    if provenance.c2pa.get("verified"):
        assurance = "c2pa"

    for f in provenance.soft:
        review = True
        reasons.append(f"{f.code}: {f.detail}")

    # ---- presentation attack: weighted, independent signals
    pa = 0.0
    parts: list[str] = []
    if forensics is not None:
        for fl in forensics.flags:
            if fl in PA_FLAGS:
                pa += PA_FLAGS[fl]
                parts.append(f"{fl} (+{PA_FLAGS[fl]})")
            else:
                review = True
                reasons.append(f"pixel forensics: {fl} ({forensics.scores})")
    if device and float(device.get("score") or 0.0) > 0.0:
        w = float(device["score"])
        pa += w
        parts.append(f"a screen or device is visible in the photo (+{w:g}): " + "; ".join((device.get("reasons") or [])[:2]))
    rs = model_scores.get("recapture")
    if rs is not None:
        w = 1.5 if rs >= 0.9 else (1.0 if rs >= 0.7 else (0.5 if rs >= 0.5 else 0.0))
        if w:
            pa += w
            parts.append(f"learned recapture score {rs:.2f} (+{w})")
    retro = (active or {}).get("retroreflection")
    rv = _verdict(retro)
    glass = _glass(retro)
    gs = float(glass.get("score") or 0.0)
    retro_w = {"not_retroreflective": 1.5, "specular_hotspot": 0.5}.get(rv, 0.0)
    if gs > retro_w:
        # the torch reflected off a flat glossy surface IN FRONT of the scene (active.flash_glass): additive light, the plate's own contrast
        # lost. It replaces the weaker ratio cue instead of adding to it (it is the same flash event), but never lowers it.
        pa += gs
        parts.append(f"the torch reflected off glass in front of the scene - a screen or a laminated print (+{gs:g}): " + "; ".join(glass.get("reasons") or []))
    elif rv == "not_retroreflective":
        pa += 1.5
        parts.append("the flash lit the surroundings but the plate did not retroreflect (+1.5)")
    elif rv == "specular_hotspot":
        pa += 0.5
        parts.append("plate showed a specular hot-spot under flash, not a retroreflective response (+0.5)")
    if rv == "retroreflective":
        positive.append("retroreflection_passed")
    if context and float(context.get("score") or 0.0) > 0.0:
        w = float(context["score"])
        pa += w
        parts.append(f"screen / interface context in the scene (+{w:g}): " + "; ".join(context.get("reasons") or []))
    pv = _verdict((active or {}).get("planarity"))
    if pv == "planar":
        pa += 0.3
        parts.append("scene motion fits a single plane (+0.3)")
    if pa >= REJECT_AT:
        reject = True
        reasons.append(f"presentation attack suspected, score {pa:.1f} >= {REJECT_AT}: " + "; ".join(parts))
    elif pa >= REVIEW_AT:
        review = True
        reasons.append(f"possible presentation attack, score {pa:.1f}: " + "; ".join(parts))
    elif parts:
        reasons.append("weak presentation-attack hints only: " + "; ".join(parts))

    # ---- other models (tamper / AI-generated)
    for name, thr in MODEL_THRESHOLDS.items():
        if name in model_scores and model_scores[name] >= thr:
            review = True
            reasons.append(f"model '{name}' score {model_scores[name]:.2f} >= {thr}")

    not_run = [n for n in ("recapture", *MODEL_THRESHOLDS) if n not in model_scores]
    not_run += [n for n in ACTIVE_CHECKS if _verdict((active or {}).get(n)) in (None, "inconclusive")]

    if require_assurance and ASSURANCE_ORDER.index(assurance) < ASSURANCE_ORDER.index(require_assurance):
        review = True
        reasons.append(f"assurance '{assurance}' below required '{require_assurance}'")

    status = "reject" if reject else ("review" if review else "no_flags")
    return AuthDecision(status, assurance, reasons, not_run, positive, round(pa, 2),
                        {"provenance": provenance.as_dict(),
                         "forensics": forensics.as_dict() if forensics else None,
                         "screen_context": context,
                         "device": device,
                         "active": {k: (v.as_dict() if hasattr(v, "as_dict") else v) for k, v in (active or {}).items()}})
