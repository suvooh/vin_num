/// Is a SCREEN (TV / monitor, laptop, phone) in the photo? A "plate photo" that contains the device it is shown on
/// is a picture of a picture. That is the cheapest, most robust sign of a replay: it does not depend on moire
/// (phone ISPs suppress it) or on a recapture model trained on simulated attacks (it scored a real monitor 0.003).
/// It is NOT sufficient alone: a screen cropped edge to edge shows no device.
///
/// Dart port of `ml/vinplate/authenticity/devices.py` (the reference): the same letterbox, grid decode,
/// class-aware NMS and evidence rules, checked on golden cases (`test/reader/devices_test.dart`). Pure Dart (no
/// ONNX, no Flutter): the model run lives in `offline/device_scorer.dart`, so all of this is testable natively.
///
///     letterboxBgr(frame) -> tensor [1,3,416,416] BGR 0..255, ratio      (YOLOX-tiny input, COCO, Apache-2.0)
///     postprocessYolox(raw [3549,85], ...) -> detections in ORIGINAL pixels
///     deviceEvidence(detections) -> DeviceEvidence {score 0..3, devices, desk, reasons}
///
/// Differences from the Python (deliberate, so nobody assumes bit-equality):
///  * numpy computes boxes in float32, this port in double: coordinates agree to ~1e-4 px. The class score
///    (objectness * class prob) and the ratio ARE rounded to float32 like numpy's, so the score threshold decides
///    identically.
///  * equal scores (exact ties) go to the higher anchor index first in the NMS; numpy's plain `argsort` leaves
///    them to the platform on big arrays (the Python reference was changed to the same explicit order).
///  * `round()` / `{:.0%}` in the JSON and the reasons follow Python (half to even on the exact value).
library;

import 'dart:math' as math;
import 'dart:typed_data';

import '../engine/image_ops.dart' show PilFilter, resizePil, roundHalfEven;
import '../engine/types.dart';

// ------------------------------------------------------------------------------ constants
// mirrors ml/vinplate/authenticity/devices.py - change both together

/// COCO class ids (0-based) that are display devices, and what we call them.
const Map<int, String> deviceClasses = {62: 'tv', 63: 'laptop', 67: 'phone'};

/// Classes that often sit next to a screen and say "a desk / computer is in view" (weaker evidence).
const Map<int, String> deskClasses = {64: 'mouse', 65: 'remote', 66: 'keyboard'};

/// Strides of the three YOLOX heads.
const List<int> yoloxStrides = [8, 16, 32];

/// Model input side (square), pixels.
const int yoloxSize = 416;

// Evidence thresholds. The weights inside [deviceEvidence] are PROVISIONAL (see the Python reference): chosen so
// that ONE confident, prominent device is a strong hint (>= review) and a device plus a second agreeing cue is a
// reject, but a small / unsure box alone is not.
const double minDeviceScore = 0.30;
const double minDeskScore = 0.40; // the literal 0.40 in Python's device_evidence
const double prominentArea = 0.10;
const double hugeArea = 0.35;

// Output layout of a YOLOX head: (cx, cy, w, h), objectness, 80 COCO class probabilities (already sigmoid).
const int yoloxChannels = 85;
const int _firstClass = 5;
const int _objectness = 4;

/// The COCO ids we read, ascending (Python: `sorted({*DEVICE_CLASSES, *DESK_CLASSES})`).
final List<int> _want = ([...deviceClasses.keys, ...deskClasses.keys]..sort());

/// Anchors (rows of the raw output) for a square input of [size]: 3549 for 416.
int yoloxAnchors(int size) => yoloxStrides.fold(0, (n, s) => n + (size ~/ s) * (size ~/ s));

// ---------------------------------------------------------------------------------- results
/// One detected object. [box] is x0, y0, x1, y1 in ORIGINAL image pixels, [areaFrac] its share of the image.
class DeviceDetection {
  const DeviceDetection(this.label, this.score, this.box, this.areaFrac);

  /// 'tv' | 'laptop' | 'phone' (devices) or 'mouse' | 'remote' | 'keyboard' (desk equipment).
  final String label;
  final double score;
  final (double, double, double, double) box;
  final double areaFrac;

  /// Python's `Detection.as_dict()`: score and area_frac to 3 decimals, box to 1.
  Map<String, dynamic> toJson() => {
        'label': label,
        'score': _round(score, 3),
        'box': [_round(box.$1, 1), _round(box.$2, 1), _round(box.$3, 1), _round(box.$4, 1)],
        'area_frac': _round(areaFrac, 3),
      };
}

/// What the detector says about one photo. [score] is the presentation-attack contribution (0..3).
class DeviceEvidence {
  const DeviceEvidence({this.score = 0, this.devices = const [], this.desk = const [], this.reasons = const []});

  final double score;
  final List<DeviceDetection> devices, desk;
  final List<String> reasons;

  /// Nothing seen: the result for a photo with no screen and no desk equipment.
  static const DeviceEvidence none = DeviceEvidence();

  /// Python's `DeviceEvidence.as_dict()` (score to 2 decimals).
  Map<String, dynamic> toJson() => {
        'score': _round(score, 2),
        'devices': [for (final d in devices) d.toJson()],
        'desk': [for (final d in desk) d.toJson()],
        'reasons': reasons,
      };
}

// ------------------------------------------------------------------------------ pre-processing
/// Resize keeping the aspect (Pillow BILINEAR, antialiased when shrinking: exact replica in `resizePil`), paste
/// top-left on a 114 canvas, and lay it out as the model wants it: BGR, CHW, float32 0..255, no normalisation.
/// [ratio] = resized / original, needed to map boxes back.
({Float32List tensor, double ratio}) letterboxBgr(RgbImage img, {int size = yoloxSize}) {
  final h = img.height, w = img.width;
  if (h <= 0 || w <= 0) throw ArgumentError('cannot letterbox an empty image ($w x $h)');
  final r = math.min(size / h, size / w);
  final nh = math.max(1, roundHalfEven(h * r)), nw = math.max(1, roundHalfEven(w * r));
  final px = (nw == w && nh == h ? img : resizePil(img, nw, nh, PilFilter.bilinear)).rgb;
  final plane = size * size;
  final t = Float32List(3 * plane)..fillRange(0, 3 * plane, 114.0);
  for (var y = 0; y < nh; y++) {
    var p = y * nw * 3, o = y * size;
    for (var x = 0; x < nw; x++, p += 3, o++) {
      t[o] = px[p + 2].toDouble(); // B
      t[plane + o] = px[p + 1].toDouble(); // G
      t[2 * plane + o] = px[p].toDouble(); // R
    }
  }
  return (tensor: t, ratio: r);
}

// ----------------------------------------------------------------------------- post-processing
final Float32List _f32Scratch = Float32List(1);

/// [v] rounded to float32, as numpy does for the class score.
double _f32(double v) {
  _f32Scratch[0] = v;
  return _f32Scratch[0];
}

class _Cand {
  _Cand(this.anchor, this.score, this.x0, this.y0, this.x1, this.y1);
  final int anchor;
  final double score, x0, y0, x1, y1;
}

double _clip(double v, int hi) => math.min(math.max(v, 0.0), hi.toDouble());

double _iou(_Cand a, _Cand b) {
  final iw = math.max(0.0, math.min(a.x1, b.x1) - math.max(a.x0, b.x0));
  final ih = math.max(0.0, math.min(a.y1, b.y1) - math.max(a.y0, b.y0));
  final inter = iw * ih;
  final ua = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
  return inter / math.max(ua, 1e-9);
}

/// Greedy NMS: best score first (exact ties: the higher anchor index first, like Python's stable argsort reversed),
/// drop what overlaps a kept box by more than [thr].
List<_Cand> _nms(List<_Cand> c, double thr) {
  c.sort((a, b) {
    final s = b.score.compareTo(a.score);
    return s != 0 ? s : b.anchor.compareTo(a.anchor);
  });
  final keep = <_Cand>[];
  final dead = List<bool>.filled(c.length, false);
  for (var i = 0; i < c.length; i++) {
    if (dead[i]) continue;
    keep.add(c[i]);
    for (var j = i + 1; j < c.length; j++) {
      if (!dead[j] && _iou(c[i], c[j]) > thr) dead[j] = true;
    }
  }
  return keep;
}

/// Raw YOLOX output ([raw] = flat [anchors x 85], e.g. 3549 x 85 for 416) -> detections of the classes in
/// [deviceClasses] / [deskClasses], in ORIGINAL image pixels, best score first. Grid decode (strides 8, 16, 32),
/// class-wise score = objectness * class probability >= [scoreThr], then NMS per class (so a laptop and the
/// keyboard in front of it both survive). [ratio] is the one [letterboxBgr] returned.
List<DeviceDetection> postprocessYolox(Float32List raw, int size, double ratio, int imgW, int imgH,
    {double scoreThr = 0.25, double nmsThr = 0.45}) {
  if (size <= 0 || size % 32 != 0) throw ArgumentError.value(size, 'size', 'must be a positive multiple of 32');
  final n = yoloxAnchors(size);
  if (raw.length != n * yoloxChannels) {
    throw ArgumentError.value(raw.length, 'raw', 'expected $n anchors x $yoloxChannels values for size $size');
  }
  final thr = _f32(scoreThr), r = _f32(ratio); // numpy turns a Python float meeting a float32 array into float32
  final want = _want, channel = [for (final c in want) _firstClass + c]; // channel of each wanted class
  final f32 = Float32List(1); // float32 rounding of the class score, as numpy's multiply does
  final byClass = [for (final _ in want) <_Cand>[]];
  var a = 0; // anchor index: the three heads one after the other, each row-major
  for (final stride in yoloxStrides) {
    final g = size ~/ stride;
    for (var gy = 0; gy < g; gy++) {
      for (var gx = 0; gx < g; gx++, a++) {
        final o = a * yoloxChannels, obj = raw[o + _objectness];
        f32[0] = raw[o + channel[0]] * obj;
        var best = f32[0], k = 0; // the best wanted class of this anchor (first one on a tie, like argmax)
        for (var j = 1; j < channel.length; j++) {
          f32[0] = raw[o + channel[j]] * obj;
          if (f32[0] > best) {
            best = f32[0];
            k = j;
          }
        }
        if (!(best >= thr)) continue;
        final cx = (raw[o] + gx) * stride, cy = (raw[o + 1] + gy) * stride; // letterboxed-input pixels
        final w = math.exp(raw[o + 2]) * stride, h = math.exp(raw[o + 3]) * stride;
        byClass[k].add(_Cand(a, best, _clip((cx - w / 2) / r, imgW), _clip((cy - h / 2) / r, imgH),
            _clip((cx + w / 2) / r, imgW), _clip((cy + h / 2) / r, imgH)));
      }
    }
  }
  final area = math.max(1.0, (imgW * imgH).toDouble());
  final kept = <(double, int, DeviceDetection)>[]; // (score, output order, detection)
  for (var k = 0; k < want.length; k++) {
    final label = deviceClasses[want[k]] ?? deskClasses[want[k]]!;
    for (final c in _nms(byClass[k], nmsThr)) {
      final fraction = math.max(0.0, (c.x1 - c.x0) * (c.y1 - c.y0)) / area;
      kept.add((c.score, kept.length, DeviceDetection(label, c.score, (c.x0, c.y0, c.x1, c.y1), fraction)));
    }
  }
  // Python's sorted(key=-score) is stable: equal scores stay in (class, NMS) order
  kept.sort((p, q) {
    final s = q.$1.compareTo(p.$1);
    return s != 0 ? s : p.$2.compareTo(q.$2);
  });
  return [for (final (_, _, d) in kept) d];
}

// ------------------------------------------------------------------------------------ evidence
/// Python's `f"{x:.0%}"`: x * 100 in double, then rounded half to even.
String _pct(double x) => '${roundHalfEven(x * 100)}%';

/// Turns detections into a presentation-attack contribution. One confident, prominent device is a strong hint; a
/// small or unsure box a weak one; desk equipment next to a device adds a little. Never a verdict on its own.
/// mirrors ml/vinplate/authenticity/devices.py - change both together
DeviceEvidence deviceEvidence(List<DeviceDetection> dets) {
  final devices = [for (final d in dets) if (deviceClasses.containsValue(d.label) && d.score >= minDeviceScore) d];
  final desk = [for (final d in dets) if (deskClasses.containsValue(d.label) && d.score >= minDeskScore) d];
  var score = 0.0;
  final reasons = <String>[];
  if (devices.isNotEmpty) {
    // the most telling box: confident AND big (first one wins a tie, like Python's max())
    double key(DeviceDetection d) => d.score * (0.5 + math.min(1.0, d.areaFrac / 0.25));
    var top = devices.first;
    for (final d in devices.skip(1)) {
      if (key(d) > key(top)) top = d;
    }
    double w;
    if (top.score >= 0.60 && top.areaFrac >= prominentArea) {
      w = 1.5;
    } else if (top.score >= 0.45 && top.areaFrac >= prominentArea) {
      w = 1.0;
    } else if (top.score >= 0.60) {
      w = 0.5; // a confident but small / peripheral device: a phone on a desk next to the car photo
    } else {
      w = 0.3;
    }
    if (top.areaFrac >= hugeArea && top.score >= 0.45) {
      w += 0.5; // the device fills the frame: the photographed thing IS the device
    }
    score = math.min(3.0, w);
    reasons.add('a ${top.label} is visible (${_pct(top.score)} sure, ${_pct(top.areaFrac)} of the frame)');
  }
  if (desk.isNotEmpty && score > 0) {
    score = math.min(3.0, score + 0.3);
    reasons.add('desk equipment next to it: ${({for (final d in desk) d.label}.toList()..sort()).join(', ')}');
  }
  return DeviceEvidence(score: score, devices: devices, desk: desk, reasons: reasons);
}

// ------------------------------------------------------------------------------------ rounding
const List<int> _pow5 = [1, 5, 25, 125];
const List<int> _pow10 = [1, 10, 100, 1000];

/// Python's `round(x, nd)` (nd 0..3): the EXACT binary value rounded to [nd] decimals, an exact tie going to the
/// even neighbour. `toStringAsFixed` is exact too but rounds a tie up, so ties (x = odd / 2^(nd+1)) are done here.
double _round(double x, int nd) {
  if (!x.isFinite) return x;
  final ax = x.abs(), t = ax * (2 << nd); // t = ax * 2^(nd+1) is exact; a tie <=> t is an odd integer
  if (ax < 1e6 && t == t.floorToDouble() && t.toInt().isOdd) {
    final lo = (t.toInt() * _pow5[nd] - 1) ~/ 2; // ax * 10^nd = lo + 0.5
    final even = lo.isEven ? lo : lo + 1;
    return (x < 0 ? -even : even) / _pow10[nd];
  }
  return double.parse(x.toStringAsFixed(nd));
}
