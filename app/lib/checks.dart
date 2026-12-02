// Ports of the Python reference checks (ml/vinplate/authenticity). Pure Dart, unit-tested.
// All thresholds are PROVISIONAL and mirror the Python provisional values.
import 'dart:math' as math;
import 'dart:typed_data';

// ---------------------------------------------------------------- image helper
class Rgb {
  final int w, h;
  final Uint8List data; // interleaved RGB
  Rgb(this.w, this.h, this.data);
  int at(int x, int y, int c) => data[(y * w + x) * 3 + c];
}

final Float64List _linLut = Float64List.fromList([for (var i = 0; i < 256; i++) math.pow(i / 255.0, 2.2).toDouble()]);
double _lin(int v) => _linLut[v];
double lum(Rgb im, int x, int y) =>
    _lin(im.at(x, y, 0)) * 0.2126 + _lin(im.at(x, y, 1)) * 0.7152 + _lin(im.at(x, y, 2)) * 0.0722;

double _median(List<double> v) {
  if (v.isEmpty) return 0;
  final s = [...v]..sort();
  return s[s.length ~/ 2];
}

// ------------------------------------------------------------ retroreflection
class Box {
  final int x0, y0, x1, y1;
  const Box(this.x0, this.y0, this.x1, this.y1);
  bool contains(int x, int y) => x >= x0 && x < x1 && y >= y0 && y < y1;
}

class RetroResult {
  final String verdict; // retroreflective | not_retroreflective | inconclusive
  final double? ratio, gainPlate, gainSurround;

  /// How strongly the flash lit ordinary diffuse surfaces (gain - 1); see [flashPower]. null when not measured.
  final double? power;
  final List<String> reasons;
  RetroResult(this.verdict, {this.ratio, this.gainPlate, this.gainSurround, this.power, this.reasons = const []});
}

// ---- is the flash strong enough to say anything? (mirrors active.py MIN_POWER / MIN_PLATE_LIFT / NOISE_K / DEFAULT_NOISE)
// A retroreflective plate returns the torch ~100-1000x better than a diffuse surface, so wherever the flash lights ordinary
// surfaces by even a few percent a REAL plate glows several-fold. In shade / daylight the flash adds ~0-10% to everything and
// a real plate shows only ~1.1x: "ratio <= 1.4" there is NOT evidence of a screen. A plate may only be called "not
// retroreflective" when the flash demonstrably lit something diffuse, measured against the noise floor.
const minPower = 0.10, minPlateLift = 0.20, noiseK = 4.0, defaultNoise = 0.04;

double _pct(List<double> s, double p) {
  // numpy.percentile, linear interpolation; [s] sorted ascending
  final k = (s.length - 1) * p / 100.0;
  final lo = k.floor(), hi = math.min(s.length - 1, lo + 1);
  return s[lo] + (s[hi] - s[lo]) * (k - lo);
}

/// 75th percentile of (flash gain - 1) over [step]px blocks of the frame outside [skip] whose flash-OFF luminance is neither
/// near-black nor clipped; 0 when fewer than 20 such blocks. [dx],[dy]: where the content of [off] sits in [on].
/// Port of active.flash_power.
double flashPower(Rgb off, Rgb on, Box skip, {int dx = 0, int dy = 0, int step = 16}) {
  final bw = off.h ~/ step, bx = off.w ~/ step;
  if (bw < 4 || bx < 4) return 0;
  final g = <double>[];
  for (var by = 0; by < bw; by++) {
    for (var bxi = 0; bxi < bx; bxi++) {
      final x0 = bxi * step, y0 = by * step;
      if (x0 < skip.x1 && x0 + step > skip.x0 && y0 < skip.y1 && y0 + step > skip.y0) continue;
      if (x0 + dx < 0 || y0 + dy < 0 || x0 + dx + step > on.w || y0 + dy + step > on.h) continue;
      var so = 0.0, sn = 0.0;
      for (var j = 0; j < step; j++) {
        for (var i = 0; i < step; i++) {
          so += lum(off, x0 + i, y0 + j);
          sn += lum(on, x0 + i + dx, y0 + j + dy);
        }
      }
      final mo = so / (step * step), mn = sn / (step * step);
      if (mo < 0.03 || mo > 0.8) continue;
      g.add((mn + 1e-3) / (mo + 1e-3));
    }
  }
  if (g.length < 20) return 0;
  g.sort();
  return math.max(0.0, _pct(g, 75) - 1.0);
}

/// Small whole-pixel shift of [mov] that best matches [ref] (SAD on a 4x box-downsampled luma).
(int, int) alignShift(Rgb ref, Rgb mov, {int search = 5}) {
  const f = 4;
  List<double> small(Rgb im) {
    final w = im.w ~/ f, h = im.h ~/ f;
    final o = List<double>.filled(w * h, 0);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var s = 0.0;
        for (var j = 0; j < f; j++) {
          for (var i = 0; i < f; i++) {
            s += math.sqrt(lum(im, x * f + i, y * f + j));
          }
        }
        o[y * w + x] = s / (f * f);
      }
    }
    return o;
  }

  final w = ref.w ~/ f, h = ref.h ~/ f;
  final a = small(ref), b = small(mov);
  var best = double.infinity;
  var bx = 0, by = 0;
  for (var dy = -search; dy <= search; dy++) {
    for (var dx = -search; dx <= search; dx++) {
      var sad = 0.0;
      var n = 0;
      for (var y = search; y < h - search; y += 2) {
        for (var x = search; x < w - search; x += 2) {
          sad += (a[y * w + x] - b[(y + dy) * w + (x + dx)]).abs();
          n++;
        }
      }
      sad /= n;
      if (sad < best) {
        best = sad;
        bx = dx;
        by = dy;
      }
    }
  }
  return (bx * f, by * f); // content in mov sits at +d relative to ref
}

/// Flash-OFF vs flash-ON frames. HSRP sheeting is retroreflective: it brightens far more under
/// flash than its surround. A screen emits its own light; a print reflects diffusely.
RetroResult retroreflection(Rgb off, Rgb on, Box plate,
    {bool hsrpExpected = true, double minRatio = 2.5, double maxRatio = 1.4, bool align = true, double noise = defaultNoise}) {
  if (!hsrpExpected) {
    return RetroResult('inconclusive', reasons: ['plate not expected to be retroreflective (non-HSRP)']);
  }
  var dx = 0, dy = 0;
  if (align) (dx, dy) = alignShift(off, on);
  final ringPx = math.max(6, (0.5 * math.sqrt((plate.x1 - plate.x0) * (plate.y1 - plate.y0))).round());
  final outer = Box(plate.x0 - ringPx, plate.y0 - ringPx, plate.x1 + ringPx, plate.y1 + ringPx);
  final inner = Box(plate.x0 - ringPx ~/ 4, plate.y0 - ringPx ~/ 4, plate.x1 + ringPx ~/ 4, plate.y1 + ringPx ~/ 4);
  final offP = <double>[], onP = <double>[], offR = <double>[], onR = <double>[];
  for (var y = math.max(0, outer.y0); y < math.min(off.h, outer.y1); y += 2) {
    for (var x = math.max(0, outer.x0); x < math.min(off.w, outer.x1); x += 2) {
      final ox = x + dx, oy = y + dy;
      if (ox < 0 || oy < 0 || ox >= on.w || oy >= on.h) continue;
      final lo = lum(off, x, y), ln = lum(on, ox, oy);
      if (plate.contains(x, y)) {
        offP.add(lo);
        onP.add(ln);
      } else if (!inner.contains(x, y)) {
        offR.add(lo);
        onR.add(ln);
      }
    }
  }
  if (offP.length < 100 || offR.length < 100) {
    return RetroResult('inconclusive', reasons: ['plate or surround region too small to measure']);
  }
  const eps = 1e-3;
  final op = _median(offP), np = _median(onP), or = _median(offR), nr = _median(onR);
  final gp = (np + eps) / (op + eps), gr = (nr + eps) / (or + eps);
  List<String> why(String s) => [s];
  if (math.max(gp, gr) < 1.03) {
    return RetroResult('inconclusive', gainPlate: gp, gainSurround: gr, reasons: why('flash/torch did not brighten the scene (did it fire?)'));
  }
  if (op > 0.85) {
    return RetroResult('inconclusive', gainPlate: gp, gainSurround: gr, reasons: why('plate already saturated without flash (strong ambient light)'));
  }
  if (op < 0.01 && or < 0.01) {
    return RetroResult('inconclusive', gainPlate: gp, gainSurround: gr, reasons: why('scene too dark in the flash-off frame'));
  }
  final headroom = (1 + eps) / (op + eps);
  if (headroom / math.max(gr, 1.0) < minRatio * 1.15) {
    return RetroResult('inconclusive', gainPlate: gp, gainSurround: gr, reasons: why(
        'flash too strong for the exposure to measure: the surround brightened ${gr.toStringAsFixed(1)}x and the plate '
        '(${op.toStringAsFixed(2)} linear before flash) could only show ${headroom.toStringAsFixed(1)}x before the sensor clips. '
        'Retake from further away or in more ambient light (plate not near-black, flash not overwhelming).'));
  }
  final ratio = gp / gr;
  final power = math.max(gr - 1.0, flashPower(off, on, outer, dx: dx, dy: dy));
  if (ratio >= minRatio) return RetroResult('retroreflective', ratio: ratio, gainPlate: gp, gainSurround: gr, power: power);
  final needPower = math.max(minPower, noiseK * noise), needPlate = math.max(minPlateLift, noiseK * noise);
  String pc(double v) => '${(v * 100).round()}%';
  if (power < needPower && gp - 1.0 < needPlate) {
    return RetroResult('inconclusive', ratio: ratio, gainPlate: gp, gainSurround: gr, power: power, reasons: why(
        'the flash was too weak against the ambient light to test the plate: it brightened the surroundings by only ${pc(power)} and the plate by '
        '${pc(gp - 1.0)} (needs >= ${pc(needPower)} / ${pc(needPlate)}, 4x the measured noise). Retake in shade or at dusk, or closer.'));
  }
  if (ratio <= maxRatio) {
    if (power >= needPower) {
      return RetroResult('not_retroreflective', ratio: ratio, gainPlate: gp, gainSurround: gr, power: power, reasons: [
        'plate brightened ${gp.toStringAsFixed(2)}x under flash vs ${gr.toStringAsFixed(2)}x for its surround while the flash lit the surroundings '
            'by ${pc(power)} (a screen emits its own light; a print reflects like its surroundings)'
      ]);
    }
    return RetroResult('inconclusive', ratio: ratio, gainPlate: gp, gainSurround: gr, power: power, reasons: why('the flash lit the plate slightly but not the surroundings: too weak to judge'));
  }
  return RetroResult('inconclusive', ratio: ratio, gainPlate: gp, gainSurround: gr, power: power, reasons: why('ratio in the grey zone between retroreflective and not'));
}

/// The pipeline's own noise, measured on two flash-OFF frames of the same scene: (sigma, drift) of the block gain
/// log(L2 / L1) over [step]px blocks that are neither near-black nor clipped, outside [skip]. sigma = 1.4826 x MAD (hand shake, sensor
/// noise, tone-mapping wobble, flicker); drift = the median (a global exposure change). The flash test needs the flash to beat
/// max(sigma, |drift|) by [noiseK]. null with too few usable blocks. [dx],[dy]: where the content of [a] sits in [b]. Port of active.gain_noise.
(double, double)? gainNoise(Rgb a, Rgb b, Box skip, {int dx = 0, int dy = 0, int step = 16}) {
  final nby = a.h ~/ step, nbx = a.w ~/ step;
  if (nby < 4 || nbx < 4) return null;
  final d = <double>[];
  for (var by = 0; by < nby; by++) {
    for (var bx = 0; bx < nbx; bx++) {
      final x0 = bx * step, y0 = by * step;
      if (x0 < skip.x1 && x0 + step > skip.x0 && y0 < skip.y1 && y0 + step > skip.y0) continue;
      if (x0 + dx < 0 || y0 + dy < 0 || x0 + dx + step > b.w || y0 + dy + step > b.h) continue;
      var s1 = 0.0, s2 = 0.0;
      for (var j = 0; j < step; j++) {
        for (var i = 0; i < step; i++) {
          s1 += lum(a, x0 + i, y0 + j);
          s2 += lum(b, x0 + i + dx, y0 + j + dy);
        }
      }
      final m1 = s1 / (step * step), m2 = s2 / (step * step);
      if (m1 < 0.03 || m1 > 0.8) continue;
      d.add(math.log((m2 + 1e-3) / (m1 + 1e-3)));
    }
  }
  if (d.length < 20) return null;
  d.sort();
  final med = _pct(d, 50);
  final dev = [for (final v in d) (v - med).abs()]..sort();
  return (1.4826 * _pct(dev, 50), med);
}

// ------------------------------------------------------------ the torch reflecting off glass
// Port of active.flash_glass (see docs/LIVENESS.md). A screen's glass (or a laminated print) ADDS the torch's light to everything behind
// it; a real surface - diffuse paint or retroreflective sheeting - SCALES it with its own brightness, so black characters stay black.
// Measured on a real attack pair (a phone photographing a video of a plate): a huge saturated glare lobe, a plate whose uncovered ends
// reached ~8 % of the brightening sheeting shows, and the plate's own contrast down by a third. The ratio test could not judge that pair
// at all ("no headroom"). These cues need no ratio: they are read on the plate pixels the lobe does not cover, as statistics of the same
// region in each frame, so a pixel of hand shake does not matter. All thresholds are PROVISIONAL.
const glassBlock = 8, glassTarget = 320; // the photo is box-averaged to ~320 px on its long side first (the thresholds were tuned there)
const lobeD = 0.20, lobeSat = 0.95, lobeMinArea = 0.02, lobeOutsideMin = 0.20;
const lobeGrow = 1; // blocks the lobe is grown by before "away from the glare" is measured (2 left too little plate on the real pair)
const deadU = 0.30, aliveU = 0.50, deadMinPixels = 60;
const veilMinPixels = 150, veilMinC = 0.35, veilRatio = 0.80;
const veilStrong = 0.65; // a loss this big (<= 65 % of the contrast kept) is believed even on a plate that lit up like sheeting

class GlassEvidence {
  const GlassEvidence({
    this.lobe = false,
    this.lobeArea = 0,
    this.lobeOutside = 0,
    this.dead,
    this.plateU,
    this.veil = false,
    this.contrastRatio,
    this.score = 0,
    this.reasons = const [],
  });

  /// a large saturated glare lobe that spills beyond the plate
  final bool lobe;
  final double lobeArea, lobeOutside;

  /// the plate, away from the lobe, did not light up (true) / lit up like sheeting (false) / unmeasurable or in between (null)
  final bool? dead;
  final double? plateU;

  /// the plate lost contrast under the torch (black characters lifted as much as the background)
  final bool veil;
  final double? contrastRatio;

  /// attack-score contribution: veil + dead plate 2.0; veil with the plate in between / unmeasured 1.5; veil on a painted plate 1.0 (nothing
  /// backs it up); each +0.5 with the lobe; a MILD veil (> 65 % of the contrast kept) on a plate that lit up like sheeting 0.5 (conflict: blur, tone
  /// mapping, lens haze); lobe + dead plate without a veil 0.5; otherwise 0
  final double score;
  final List<String> reasons;

  static double? _r3(double? v) => v == null ? null : (v * 1000).roundToDouble() / 1000;

  factory GlassEvidence.fromJson(Map<String, dynamic> j) => GlassEvidence(
        lobe: (j['lobe'] as bool?) ?? false,
        lobeArea: (j['lobe_area'] as num?)?.toDouble() ?? 0,
        lobeOutside: (j['lobe_outside'] as num?)?.toDouble() ?? 0,
        dead: j['dead'] as bool?,
        plateU: (j['plate_u'] as num?)?.toDouble(),
        veil: (j['veil'] as bool?) ?? false,
        contrastRatio: (j['contrast_ratio'] as num?)?.toDouble(),
        score: (j['score'] as num?)?.toDouble() ?? 0,
        reasons: [for (final r in (j['reasons'] as List? ?? const [])) '$r'],
      );

  Map<String, dynamic> toJson() => {
        'lobe': lobe,
        'lobe_area': _r3(lobeArea),
        'lobe_outside': _r3(lobeOutside),
        'dead': dead,
        'plate_u': _r3(plateU),
        'veil': veil,
        'contrast_ratio': _r3(contrastRatio),
        'score': score,
        'reasons': reasons,
      };
}

/// numpy.median: the mean of the two middle values for an even count.
double _npMedian(List<double> v) {
  final s = [...v]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2.0;
}

/// Is the torch reflecting off glass in front of the scene? [plate] is the (eroded) plate box in [off]'s coordinates; [dx],[dy]: where the
/// content of [off] sits in [on] (from `alignForGain`). null when the photo is too small. Port of active.flash_glass.
GlassEvidence? flashGlass(Rgb off, Rgb on, Box plate, {bool hsrpExpected = true, int dx = 0, int dy = 0, double eps = 1e-3}) {
  const bsz = glassBlock;
  final f = math.max(1, (math.max(off.w, off.h) + glassTarget ~/ 2) ~/ glassTarget);
  final w = off.w ~/ f, h = off.h ~/ f;
  final nh = h ~/ bsz, nw = w ~/ bsz;
  if (nh < 12 || nw < 12) return null;

  // box-average to the analysis scale; the plate mask is the box (a reduced pixel is in when at least half of its f x f block is)
  final lo = Float64List(w * h), ln = Float64List(w * h);
  final pm = List<bool>.filled(w * h, false);
  final inv = 1.0 / (f * f);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      var so = 0.0, sn = 0.0;
      for (var j = 0; j < f; j++) {
        final yy = y * f + j, ys = math.min(on.h - 1, math.max(0, yy + dy));
        for (var i = 0; i < f; i++) {
          final xx = x * f + i, xs = math.min(on.w - 1, math.max(0, xx + dx));
          so += lum(off, xx, yy);
          sn += lum(on, xs, ys);
        }
      }
      lo[y * w + x] = so * inv;
      ln[y * w + x] = sn * inv;
      final ox = math.max(0, math.min(x * f + f, plate.x1) - math.max(x * f, plate.x0));
      final oy = math.max(0, math.min(y * f + f, plate.y1) - math.max(y * f, plate.y0));
      pm[y * w + x] = 2 * ox * oy >= f * f;
    }
  }

  // 8 x 8 block means
  final bo = Float64List(nh * nw), bn = Float64List(nh * nw);
  final pmb = List<bool>.filled(nh * nw, false);
  var py0 = nh, py1 = -1, px0 = nw, px1 = -1;
  for (var by = 0; by < nh; by++) {
    for (var bx = 0; bx < nw; bx++) {
      var so = 0.0, sn = 0.0;
      var pc = 0;
      for (var j = 0; j < bsz; j++) {
        final row = (by * bsz + j) * w + bx * bsz;
        for (var i = 0; i < bsz; i++) {
          so += lo[row + i];
          sn += ln[row + i];
          if (pm[row + i]) pc++;
        }
      }
      bo[by * nw + bx] = so / (bsz * bsz);
      bn[by * nw + bx] = sn / (bsz * bsz);
      if (2 * pc >= bsz * bsz) {
        pmb[by * nw + bx] = true;
        py0 = math.min(py0, by);
        py1 = math.max(py1, by);
        px0 = math.min(px0, bx);
        px1 = math.max(px1, bx);
      }
    }
  }
  if (py1 < 0) return null;
  final pw = px1 - px0 + 1, ph = py1 - py0 + 1;

  // (1) the lobe: the biggest 4-connected region of D >= lobeD that holds a clipped block
  final d = Float64List(nh * nw);
  for (var i = 0; i < d.length; i++) {
    d[i] = bn[i] - bo[i];
  }
  final seen = List<bool>.filled(nh * nw, false);
  List<int>? comp;
  var best = 0.0;
  for (var s = 0; s < nh * nw; s++) {
    if (seen[s] || d[s] < lobeD) continue;
    final cells = <int>[s];
    seen[s] = true;
    var sum = 0.0, clipped = false;
    for (var q = 0; q < cells.length; q++) {
      final c = cells[q];
      sum += d[c];
      if (bn[c] >= lobeSat) clipped = true;
      final cy = c ~/ nw, cx = c % nw;
      for (final (ny, nx) in [(cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)]) {
        if (ny < 0 || nx < 0 || ny >= nh || nx >= nw) continue;
        final k = ny * nw + nx;
        if (seen[k] || d[k] < lobeD) continue;
        seen[k] = true;
        cells.add(k);
      }
    }
    if (clipped && sum > best) {
      best = sum;
      comp = cells;
    }
  }
  var lobeArea = 0.0, lobeOutside = 0.0;
  var lobe = false;
  final lobeBlk = List<bool>.filled(nh * nw, false);
  if (comp != null) {
    for (final c in comp) {
      lobeBlk[c] = true;
    }
    lobeArea = comp.length / (nh * nw);
    final gx = math.max(1, (0.1 * pw + 0.5).floor()), gy = math.max(1, (0.1 * ph + 0.5).floor());
    final by0 = math.max(0, py0 - gy), by1 = math.min(nh - 1, py1 + gy), bx0 = math.max(0, px0 - gx), bx1 = math.min(nw - 1, px1 + gx);
    var outside = 0;
    for (final c in comp) {
      final cy = c ~/ nw, cx = c % nw;
      if (cy < by0 || cy > by1 || cx < bx0 || cx > bx1) outside++;
    }
    lobeOutside = outside / comp.length;
    lobe = lobeArea >= lobeMinArea && lobeOutside >= lobeOutsideMin;
  }
  // the lobe's penumbra is not "away from the glare": grow it (a cross, like scipy's default structure)
  var grown = lobeBlk;
  for (var it = 0; it < lobeGrow && comp != null; it++) {
    final next = [...grown];
    for (var by = 0; by < nh; by++) {
      for (var bx = 0; bx < nw; bx++) {
        if (!grown[by * nw + bx]) continue;
        if (by > 0) next[(by - 1) * nw + bx] = true;
        if (by < nh - 1) next[(by + 1) * nw + bx] = true;
        if (bx > 0) next[by * nw + bx - 1] = true;
        if (bx < nw - 1) next[by * nw + bx + 1] = true;
      }
    }
    grown = next;
  }
  bool inLobe(int x, int y) => y < nh * bsz && x < nw * bsz && grown[(y ~/ bsz) * nw + (x ~/ bsz)];

  // R: the plate pixels the lobe does not cover
  final r = <int>[];
  final plateLo = <double>[];
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final i = y * w + x;
      if (!pm[i]) continue;
      plateLo.add(lo[i]);
      if (!inLobe(x, y)) r.add(i);
    }
  }

  // (2) dead: away from the lobe the plate background reached only a small share of the gain a reflective plate would show
  double? plateU;
  bool? dead;
  if (hsrpExpected && plateLo.isNotEmpty) {
    final med = _npMedian(plateLo);
    final us = <double>[];
    for (final i in r) {
      if (lo[i] < 0.5 * med || lo[i] > 0.9) continue;
      final gain = (ln[i] + eps) / (lo[i] + eps), gmax = (1.0 + eps) / (lo[i] + eps);
      us.add((gain - 1.0) / math.max(gmax - 1.0, 1e-3));
    }
    if (us.length >= deadMinPixels) {
      plateU = _npMedian(us);
      dead = plateU <= deadU ? true : (plateU >= aliveU ? false : null);
    }
  }

  // (3) veil: the plate lost contrast under the torch (needs visible characters in R: C_off >= 0.35)
  var veil = false;
  double? contrastRatio;
  if (r.length >= veilMinPixels) {
    final so = [for (final i in r) lo[i]]..sort();
    final sn = [for (final i in r) ln[i]]..sort();
    double c(List<double> s) {
      final p10 = _pct(s, 10), p80 = _pct(s, 80);
      return (p80 - p10) / (p80 + p10 + 1e-6);
    }

    final cOff = c(so), cOn = c(sn);
    if (cOff >= veilMinC) {
      contrastRatio = cOn / cOff;
      veil = contrastRatio <= veilRatio;
    }
  }

  // The veil is the physical proof (nothing real loses contrast under a torch); 'dead' backs it up; the lobe only corroborates.
  var score = 0.0;
  if (veil) {
    if (hsrpExpected && dead == false && contrastRatio! > veilStrong) {
      score = 0.5; // conflicting: the plate lit up like sheeting yet lost a little contrast (blur? tone mapping? lens haze?) - a hint only
    } else {
      score = hsrpExpected ? (dead == true ? 2.0 : 1.5) : 1.0; // a painted plate has no 'dead' to back the veil up: a smaller weight
      if (lobe) score += 0.5;
    }
  } else if (lobe && dead == true) {
    score = 0.5; // a glare lobe on a plate that did not respond, nothing more: a hint, it adds to other cues
  }
  String pc(double v) => '${(v * 100).toStringAsFixed(0)}%';
  final reasons = <String>[
    if (score > 0 && lobe)
      'the torch left a saturated glare lobe covering ${pc(lobeArea)} of the photo, ${pc(lobeOutside)} of it beyond the plate: '
          'the reflection of a light source on a flat glossy surface',
    if (score > 0 && dead == true) 'away from the glare the plate reached only ${pc(math.max(plateU!, 0.0))} of the brightening reflective sheeting shows',
    if (score > 0 && veil)
      "the torch lowered the plate's own contrast to ${pc(contrastRatio!)} of what it was (the black characters were lifted as much as the "
          'background: glass adds light, a real plate does not)',
  ];
  return GlassEvidence(
      lobe: lobe,
      lobeArea: lobeArea,
      lobeOutside: lobeOutside,
      dead: dead,
      plateU: plateU,
      veil: veil,
      contrastRatio: contrastRatio,
      score: score,
      reasons: reasons);
}

// ---------------------------------------------------------------- provenance
class Finding {
  final String code, severity, detail; // hard | soft | info
  Finding(this.code, this.severity, this.detail);
}

const _aiTools = [
  'stable diffusion', 'midjourney', 'dall-e', 'dall·e', 'firefly', 'imagen', 'gemini', 'flux', 'comfyui',
  'automatic1111', 'novelai', 'invokeai', 'leonardo.ai', 'ideogram', 'sdxl', 'openai', 'dreamstudio', 'nano banana'
];
const _editors = [
  'photoshop', 'gimp', 'lightroom', 'snapseed', 'pixlr', 'paint.net', 'canva', 'picsart', 'affinity', 'photopea',
  'facetune', 'meitu', 'capture one', 'luminar', 'fotor', 'pixelmator'
];
const _dstHard = {
  'trainedalgorithmicmedia', 'compositewithtrainedalgorithmicmedia', 'algorithmicmedia', 'compositesynthetic',
  'datadrivenmedia', 'screencapture', 'print'
};

/// Metadata scan over the raw file bytes (EXIF Software, XMP DigitalSourceType, AI-tool markers,
/// C2PA presence). Absence of a marker means NOTHING; C2PA is reported "present, NOT verified"
/// because verification needs the c2pa library (server side).
List<Finding> scanProvenance(Uint8List bytes) {
  final out = <Finding>[];
  final text = String.fromCharCodes(bytes.length > 400000 ? bytes.sublist(0, 400000) : bytes).toLowerCase();
  if (text.contains('digitalsourcetype')) {
    for (final m in RegExp(r'digitalsourcetype/([a-z]+)').allMatches(text)) {
      final v = m.group(1)!;
      if (_dstHard.contains(v)) out.add(Finding('xmp_$v', 'hard', 'XMP DigitalSourceType = $v'));
    }
  }
  // Tool names are matched only inside the XMP packet and the header region (where EXIF/comment
  // strings live), on word boundaries: short tokens ("flux") must not match random JPEG bytes.
  final x0 = text.indexOf('<x:xmpmeta');
  final x1 = x0 < 0 ? -1 : text.indexOf('</x:xmpmeta>', x0);
  final region = (x0 >= 0 && x1 > x0 ? text.substring(x0, x1) : '') + text.substring(0, math.min(text.length, 20000));
  String? aiHit;
  for (final t in _aiTools) {
    if (RegExp('(^|[^a-z0-9])${RegExp.escape(t)}([^a-z0-9]|\$)').hasMatch(region)) {
      aiHit = t;
      break;
    }
  }
  if (aiHit != null) {
    out.add(Finding('ai_marker', 'hard', 'metadata names an AI image tool ($aiHit)'));
  } else if (text.contains('steps: ') && text.contains('sampler: ') && text.contains('cfg scale')) {
    out.add(Finding('ai_marker', 'hard', 'Stable-Diffusion generation parameters embedded'));
  }
  if (out.every((f) => f.code != 'ai_marker')) {
    for (final e in _editors) {
      if (RegExp('(^|[^a-z0-9])${RegExp.escape(e)}').hasMatch(region)) {
        out.add(Finding('editor_marker', 'soft', 'metadata mentions an image editor ($e)'));
        break;
      }
    }
  }
  if (text.contains('c2pa') && text.contains('jumb')) {
    out.add(Finding('c2pa_unverified', 'info', 'C2PA manifest present but NOT verified on device'));
  }
  if (!text.contains('exif')) {
    out.add(Finding('no_exif', 'info', 'no EXIF (stripped by a messenger/screenshot, or not a camera file)'));
  }
  return out;
}

// -------------------------------------------------------------------- fusion
class Decision {
  final String status; // REJECT | REVIEW | NO FLAGS
  final double paScore;
  final List<String> errors; // user-facing errors, one per failed check
  final List<String> notRun;
  final List<String> positive;
  Decision(this.status, this.paScore, this.errors, this.notRun, this.positive);
}

Decision decide({
  required List<Finding> provenance,
  double? recaptureScore,
  RetroResult? retro,
  required bool flashCaptured,
  required bool fromLiveCamera,
  double? tamperScore,
  bool located = true,
}) {
  final errors = <String>[], notRun = <String>[], positive = <String>[];
  var reject = false, review = false;
  for (final f in provenance.where((f) => f.severity == 'hard')) {
    reject = true;
    errors.add('AI / SCREEN-CAPTURE DECLARED: ${f.detail}');
  }
  for (final f in provenance.where((f) => f.severity == 'soft')) {
    review = true;
    errors.add('EDITED? ${f.detail}');
  }
  if (!located) {
    notRun.add('plate/VIN not located by OCR: liveness and edit checks used the guide box, not the real region');
  }
  // The text-edit model is EXPERIMENTAL (held-out AUC 0.79 on simulated edits, 38% detection at 5%
  // false positives): its score is displayed but deliberately never changes the verdict.
  notRun.add('text-edit (tamper) check: experimental, score shown but NOT used in the decision'
      '${tamperScore == null ? ' (no plate/VIN region located)' : ''}');
  var pa = 0.0;
  final parts = <String>[];
  if (recaptureScore == null) {
    notRun.add('screen/print model');
  } else if (recaptureScore >= 0.9) {
    pa += 2;
    parts.add('screen/print model ${recaptureScore.toStringAsFixed(2)} (+2)');
  } else if (recaptureScore >= 0.5) {
    pa += 1;
    parts.add('screen/print model ${recaptureScore.toStringAsFixed(2)} (+1)');
  }
  if (!fromLiveCamera) {
    notRun.add('liveness (flash retroreflection): image was not captured live');
  } else if (!flashCaptured || retro == null) {
    notRun.add('liveness (flash retroreflection)');
  } else if (retro.verdict == 'not_retroreflective') {
    pa += 2;
    parts.add('plate did not retroreflect under flash (+2)');
  } else if (retro.verdict == 'retroreflective') {
    positive.add('plate retroreflected under flash (consistent with a real HSRP plate)');
  } else {
    notRun.add('liveness inconclusive: ${retro.reasons.join('; ')}');
  }
  if (pa >= 3) {
    reject = true;
    errors.add('LIVENESS / SCREEN-CAPTURE FAILED (score ${pa.toStringAsFixed(1)}): ${parts.join('; ')}');
  } else if (pa >= 1) {
    review = true;
    errors.add('POSSIBLE SCREEN/PRINT RE-CAPTURE (score ${pa.toStringAsFixed(1)}): ${parts.join('; ')}');
  }
  // "No flags" with nothing affirmative is NOT a pass: it means the checks that could catch a fake
  // either did not run or were inconclusive. Say so.
  final status = reject ? 'REJECT' : (review ? 'REVIEW' : (positive.isNotEmpty ? 'NO FLAGS' : 'CANNOT VERIFY'));
  if (status == 'CANNOT VERIFY') {
    errors.add('Nothing affirmative could be established: no liveness evidence, so this image is UNVERIFIED '
        '(a photo of a screen or print could look exactly like this to the checks that did run).');
  }
  return Decision(status, pa, errors, notRun, positive);
}

// ------------------------------------------------------------------- patches
/// 4 textured, non-overlapping native-resolution 96x96 patches from [roi], NCHW float32 in 0..1.
Float32List? pickPatches(Rgb im, Box roi, {int k = 4, int size = 96}) {
  final x0 = math.max(0, roi.x0), y0 = math.max(0, roi.y0);
  final x1 = math.min(im.w, roi.x1), y1 = math.min(im.h, roi.y1);
  if (x1 - x0 < size || y1 - y0 < size) return null;
  final cands = <(double, int, int)>[];
  for (var y = y0; y <= y1 - size; y += size ~/ 2) {
    for (var x = x0; x <= x1 - size; x += size ~/ 2) {
      var s = 0.0, s2 = 0.0;
      var n = 0;
      for (var j = 0; j < size; j += 3) {
        for (var i = 0; i < size; i += 3) {
          final g = im.at(x + i, y + j, 1).toDouble();
          s += g;
          s2 += g * g;
          n++;
        }
      }
      cands.add((s2 / n - (s / n) * (s / n), x, y));
    }
  }
  cands.sort((a, b) => b.$1.compareTo(a.$1));
  final chosen = <(int, int)>[];
  for (final c in cands) {
    if (chosen.every((p) => (c.$2 - p.$1).abs() >= size || (c.$3 - p.$2).abs() >= size)) chosen.add((c.$2, c.$3));
    if (chosen.length == k) break;
  }
  while (chosen.length < k) {
    chosen.add(chosen.isEmpty ? (x0, y0) : chosen[chosen.length % chosen.length]);
  }
  final out = Float32List(k * 3 * size * size);
  var o = 0;
  for (final p in chosen) {
    for (var c = 0; c < 3; c++) {
      for (var j = 0; j < size; j++) {
        for (var i = 0; i < size; i++) {
          out[o++] = im.at(p.$1 + i, p.$2 + j, c) / 255.0;
        }
      }
    }
  }
  return out;
}

double sigmoid(double x) => 1 / (1 + math.exp(-x));

/// Up to [k] native 96px patches spread across [box] (horizontally, centred vertically), clamped
/// inside the image: what the tamper model inspects. NCHW float32 in 0..1, or null if the image
/// is smaller than one patch.
Float32List? patchesAround(Rgb im, Box box, {int k = 4, int size = 96}) {
  if (im.w < size || im.h < size) return null;
  final cy = (box.y0 + box.y1) ~/ 2;
  final span = math.max(1, box.x1 - box.x0);
  final out = Float32List(k * 3 * size * size);
  var o = 0;
  for (var n = 0; n < k; n++) {
    final cx = box.x0 + (span * (n + 0.5) / k).round();
    final x = (cx - size ~/ 2).clamp(0, im.w - size);
    final y = (cy - size ~/ 2).clamp(0, im.h - size);
    for (var c = 0; c < 3; c++) {
      for (var j = 0; j < size; j++) {
        for (var i = 0; i < size; i++) {
          out[o++] = im.at(x + i, y + j, c) / 255.0;
        }
      }
    }
  }
  return out;
}
