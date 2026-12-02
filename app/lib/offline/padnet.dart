// The screen / print ("recapture") detector on the phone: PadNet INT8 on 4 native-resolution 96x96
// patches. Mirrors lib/pipeline.dart (same model, input shape and score) and Python's
// `Authenticator.recapture_score` (patches from the plate region; when the plate is smaller than a
// patch, judge a window around it instead of giving up).
import 'dart:math' as math;
import 'dart:typed_data';

import '../checks.dart' show Box, Rgb, pickPatches, sigmoid;
import '../engine/ort.dart';
import '../engine/types.dart';

const _patch = 96;

/// Which patch scheme the bundled recapture model was trained on. false = v1 (the 4 most textured native patches of the plate region; the
/// simulator-trained model, which does not work on real recaptures), true = v2 (`padpatches`: texture-spread native patches + 4x-reduced
/// whole-photo patches). Flip together with the asset (`assets/models/pad_int8.onnx`), see docs/LIVENESS.md.
const bool kPadMultiScale = true;

/// Scores one frame: (probability the frame is a screen / print, or null; a note or reason).
abstract interface class PadScorer {
  (double?, String?) score(RgbImage frame, (int, int, int, int)? roi);
  void dispose();
}

/// Patch selection + score, with the model run injected so it is testable without native code.
/// [roi] null = the whole frame. Port of `Authenticator.recapture_score` (+ `pick_patches`).
(double?, String?) recaptureScore(RgbImage frame, (int, int, int, int)? roi, double Function(Float32List patches) run) {
  final im = Rgb(frame.width, frame.height, frame.rgb);
  String? note;
  Float32List? patches;
  if (roi == null) {
    patches = pickPatches(im, Box(0, 0, frame.width, frame.height));
  } else {
    final (x0, y0, x1, y1) = roi;
    patches = pickPatches(im, Box(x0, y0, x1, y1));
    if (patches == null) {
      // A plate in a full-car framing is often smaller than one native patch. Screen / print artefacts
      // (moire, halftone, glare) cover the whole recaptured frame, so judge a window at least 3 patches
      // across around the plate instead of giving up.
      final cx = (x0 + x1) ~/ 2, cy = (y0 + y1) ~/ 2, half = (1.5 * _patch).toInt();
      patches = pickPatches(
          im,
          Box(cx - half < 0 ? 0 : cx - half, cy - half < 0 ? 0 : cy - half, cx + half > frame.width ? frame.width : cx + half,
              cy + half > frame.height ? frame.height : cy + half));
      if (patches != null) note = 'plate smaller than one native patch: recapture model judged the surrounding area';
    }
  }
  if (patches == null) return (null, 'recapture model not run: region smaller than one native patch');
  return (run(patches), note);
}

/// PadNet through ONNX Runtime. XNNPACK with automatic CPU fallback (fixed input shape, unlike PP-OCR).
class PadNetScorer implements PadScorer {
  PadNetScorer._(this._model, this.multiScale);
  final Model _model;

  /// the v2 patch scheme (see [kPadMultiScale])
  final bool multiScale;

  /// Loads the model; null (never throws) when it cannot be loaded - the caller then reports the
  /// check as not run. [error] receives the reason.
  static PadNetScorer? tryLoad(Uint8List? bytes, {void Function(String reason)? error, bool multiScale = kPadMultiScale}) {
    if (bytes == null || bytes.isEmpty) {
      error?.call('the screen / print model is not bundled with this build');
      return null;
    }
    try {
      final m = Model.load('pad', bytes, accelerator: Accelerator.xnnpack);
      final s = PadNetScorer._(m, multiScale);
      try {
        s._run(Float32List(4 * 3 * _patch * _patch)); // warm-up: the first run compiles kernels
      } catch (_) {}
      return s;
    } catch (e) {
      error?.call('the screen / print model could not be loaded: $e');
      return null;
    }
  }

  /// mean logit of the 4 patches
  double _runLogit(Float32List patches) {
    final out = _model.run(_model.inputNames.first, patches, const [4, 3, _patch, _patch]).values.first.$1;
    var sum = 0.0;
    for (final v in out) {
      sum += v;
    }
    return sum / out.length;
  }

  double _run(Float32List patches) => sigmoid(_runLogit(patches));

  @override
  (double?, String?) score(RgbImage frame, (int, int, int, int)? roi) =>
      multiScale ? recaptureScoreMultiScale(frame, roi, _runLogit) : recaptureScore(frame, roi, _run);

  @override
  void dispose() => _model.release();
}

// ===================================================================================== v2: multi-scale patch selection
// Port of ml/vinplate/authenticity/padpatches.py (golden: test/fixtures/golden/pad_patches_cases.json). Moire is a BROAD pattern that no
// single 96 px patch of a busy region can show, and a screen's lattice / glare is clearest on FLAT areas, so the model is shown 4 patches of
// the photo at the camera's own pixels, spread over the texture distribution (flat ... busy) of the plate region, AND 4 patches of the whole
// photo reduced 4x (a patch there spans 384 px). The image score is the mean of the two groups' mean logits.
const _padStep = _patch ~/ 2;
const _padQuantiles = [0.15, 0.4, 0.65, 0.9, 0.3, 0.55, 0.8, 0.05, 0.95]; // the first four are the picks; the rest only fill a gap left by overlap
const _padMinStd = 1.5, _padMaxClipped = 0.5;

/// A photo must be at least this many px on its short side to be reduced 4x and still hold a patch.
const minQuarterSide = 4 * (_patch + 8);

/// Exact box average by an integer factor, rounded to nearest ((sum + f*f/2) ~/ (f*f)); remainder rows / columns cropped.
RgbImage reduceBy(RgbImage im, int f) {
  if (f == 1) return im;
  final w2 = im.width ~/ f, h2 = im.height ~/ f;
  final out = Uint8List(w2 * h2 * 3);
  final half = f * f ~/ 2, div = f * f;
  for (var y = 0; y < h2; y++) {
    for (var x = 0; x < w2; x++) {
      for (var c = 0; c < 3; c++) {
        var sum = 0;
        for (var j = 0; j < f; j++) {
          final row = ((y * f + j) * im.width + x * f) * 3 + c;
          for (var i = 0; i < f; i++) {
            sum += im.rgb[row + i * 3];
          }
        }
        out[(y * w2 + x) * 3 + c] = (sum + half) ~/ div;
      }
    }
  }
  return RgbImage(w2, h2, out);
}

/// Up to [k] top-left corners of non-overlapping 96 px patches inside [roi] (null = the whole image), at fixed texture quantiles of the
/// candidates (green-channel std over a stride-2 sample); near-constant and clipped candidates are rejected. Deterministic; fewer than [k]
/// only when the region holds fewer, empty when it holds none.
List<(int, int)> spreadOrigins(RgbImage im, {(int, int, int, int)? roi, int k = 4}) {
  final w = im.width, h = im.height;
  final x0 = roi == null ? 0 : math.max(0, roi.$1), y0 = roi == null ? 0 : math.max(0, roi.$2);
  final x1 = roi == null ? w : math.min(w, roi.$3), y1 = roi == null ? h : math.min(h, roi.$4);
  final cands = <(double, int, int)>[]; // (std, y, x): ties are broken by position so every port orders them alike
  for (var y = y0; y <= y1 - _patch; y += _padStep) {
    for (var x = x0; x <= x1 - _patch; x += _padStep) {
      var n = 0, clipped = 0;
      var s = 0.0, s2 = 0.0;
      for (var j = 0; j < _patch; j += 2) {
        for (var i = 0; i < _patch; i += 2) {
          final g = im.rgb[((y + j) * w + x + i) * 3 + 1];
          s += g;
          s2 += g.toDouble() * g;
          if (g < 3 || g > 252) clipped++;
          n++;
        }
      }
      final mean = s / n;
      final sd = math.sqrt(math.max(0.0, s2 / n - mean * mean));
      if (sd < _padMinStd || clipped / n > _padMaxClipped) continue;
      cands.add((sd, y, x));
    }
  }
  if (cands.isEmpty) return const [];
  cands.sort((a, b) {
    final c = a.$1.compareTo(b.$1);
    if (c != 0) return c;
    final d = a.$2.compareTo(b.$2);
    return d != 0 ? d : a.$3.compareTo(b.$3);
  });
  final out = <(int, int)>[];
  for (final q in _padQuantiles) {
    final c = cands[math.min(cands.length - 1, (q * cands.length).floor())];
    if (out.every((o) => (c.$3 - o.$1).abs() >= _patch || (c.$2 - o.$2).abs() >= _patch)) out.add((c.$3, c.$2));
    if (out.length == k) break;
  }
  return out;
}

/// [k] patches (NCHW float32 0..1) cut at [origins]; a short list is padded by repeating its patches (the model takes a fixed k).
Float32List? cutPatches(RgbImage im, List<(int, int)> origins, {int k = 4}) {
  if (origins.isEmpty) return null;
  final out = Float32List(k * 3 * _patch * _patch);
  var o = 0;
  for (var n = 0; n < k; n++) {
    final (x, y) = origins[n % origins.length];
    for (var c = 0; c < 3; c++) {
      for (var j = 0; j < _patch; j++) {
        for (var i = 0; i < _patch; i++) {
          out[o++] = im.rgb[((y + j) * im.width + x + i) * 3 + c] / 255.0;
        }
      }
    }
  }
  return out;
}

/// The patch groups the v2 model scores: native (plate region; a plate smaller than a patch widens the window to 3 patches around it) and
/// quarter (whole photo, reduced 4x; absent when the photo is too small). (name, patches) pairs.
List<(String, Float32List)> patchGroups(RgbImage frame, (int, int, int, int)? roi) {
  final out = <(String, Float32List)>[];
  var native = spreadOrigins(frame, roi: roi);
  if (native.isEmpty && roi != null) {
    final cx = (roi.$1 + roi.$3) ~/ 2, cy = (roi.$2 + roi.$4) ~/ 2, half = (1.5 * _patch).toInt();
    native = spreadOrigins(frame, roi: (cx - half, cy - half, cx + half, cy + half));
  }
  final n = cutPatches(frame, native);
  if (n != null) out.add(('native', n));
  if (math.min(frame.width, frame.height) >= minQuarterSide) {
    final small = reduceBy(frame, 4);
    final q = cutPatches(small, spreadOrigins(small));
    if (q != null) out.add(('quarter', q));
  }
  return out;
}

/// v2 score: sigmoid of the mean of the groups' mean logits. [runLogit] returns the mean logit of one group of 4 patches.
(double?, String?) recaptureScoreMultiScale(RgbImage frame, (int, int, int, int)? roi, double Function(Float32List patches) runLogit) {
  final groups = patchGroups(frame, roi);
  if (groups.isEmpty) return (null, 'recapture model not run: photo smaller than one native patch');
  var z = 0.0;
  for (final g in groups) {
    z += runLogit(g.$2);
  }
  return (sigmoid(z / groups.length), null);
}
