// The v2 recapture model's patch selection (padnet.dart: spreadOrigins / reduceBy / patchGroups) against the Python reference
// (ml/vinplate/authenticity/padpatches.py) on PROCEDURAL photos - the formula below is the Python generator's, integer maths only, so both
// languages build the very same pixels and the picks must agree exactly. Golden: test/fixtures/golden/pad_patches_cases.json
// (ml/scripts/make_golden_padpatches.py). These prove the port cuts the same patches; they do NOT say anything about detection accuracy.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:vinplate_tester/engine/types.dart';
import 'package:vinplate_tester/offline/padnet.dart';

/// busy | mid | flat thirds (+ an optional blown-out block): the same formula as make_golden_padpatches.synth
RgbImage synth(int w, int h, int seed, {bool clipped = false, bool constant = false}) {
  final out = Uint8List(w * h * 3);
  int cl(int v) => v < 0 ? 0 : (v > 255 ? 255 : v);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final o = (y * w + x) * 3;
      if (constant) {
        out[o] = out[o + 1] = out[o + 2] = 128;
        continue;
      }
      final hsh = ((x * 73856093) ^ (y * 19349663) ^ (seed * 83492791)) & 0xFF;
      final third = (x * 3) ~/ w;
      final base = (x * 7 + y * 13) % 200 + 20;
      final v = cl(third == 0 ? base + hsh % 41 - 20 : (third == 1 ? base ~/ 2 + 60 + hsh % 7 - 3 : 200 + hsh % 3));
      out[o] = cl(v + 5);
      out[o + 1] = cl(v + (hsh >> 3) % 4);
      out[o + 2] = cl(v - 9);
      if (clipped && y >= h ~/ 4 && y < h ~/ 2 && x < w ~/ 2) out[o] = out[o + 1] = out[o + 2] = 255;
    }
  }
  return RgbImage(w, h, out);
}

List<(int, int)> pairs(List l) => [for (final e in l) ((e as List)[0] as int, e[1] as int)];

void main() {
  final golden = (jsonDecode(File('test/fixtures/golden/pad_patches_cases.json').readAsStringSync()) as Map).cast<String, dynamic>();

  test('the constants are the reference ones', () {
    expect(golden['patch'], 96);
    expect(golden['min_quarter_side'], minQuarterSide);
  });

  for (final c in (golden['cases'] as List).cast<Map<String, dynamic>>()) {
    test('${c['name']}', () {
      final img = synth(c['w'] as int, c['h'] as int, c['seed'] as int, clipped: c['clipped'] as bool, constant: c['constant'] as bool);
      final roiL = c['roi'] as List?;
      final roi = roiL == null ? null : (roiL[0] as int, roiL[1] as int, roiL[2] as int, roiL[3] as int);

      var native = spreadOrigins(img, roi: roi);
      var widened = false;
      if (native.isEmpty && roi != null) {
        final cx = (roi.$1 + roi.$3) ~/ 2, cy = (roi.$2 + roi.$4) ~/ 2, half = (1.5 * 96).toInt();
        native = spreadOrigins(img, roi: (cx - half, cy - half, cx + half, cy + half));
        widened = native.isNotEmpty;
      }
      expect(native, pairs(c['native_origins'] as List), reason: 'native origins');
      expect(widened, c['native_widened']);

      final qs = c['quarter_size'] as List?;
      if (qs == null) {
        expect(img.width < minQuarterSide || img.height < minQuarterSide, isTrue, reason: 'no quarter view only for a small photo');
      } else {
        final small = reduceBy(img, 4);
        expect([small.width, small.height], qs, reason: 'quarter size');
        var sum = 0;
        for (final b in small.rgb) {
          sum += b;
        }
        expect(sum, c['quarter_sum'], reason: 'the box average and its rounding are exact');
        final samples = c['quarter_samples'] as List;
        final stride = (small.rgb.length ~/ 16) < 1 ? 1 : small.rgb.length ~/ 16;
        for (var i = 0; i < samples.length; i++) {
          expect(small.rgb[i * stride], samples[i], reason: 'quarter sample $i');
        }
        expect(spreadOrigins(small), pairs(c['quarter_origins'] as List), reason: 'quarter origins');
      }
      expect([for (final g in patchGroups(img, roi)) g.$1], (c['groups'] as List).cast<String>(), reason: 'which groups exist');
    });
  }

  test('cutPatches: NCHW 0..1, a short origin list is padded by repeating, nothing to cut is null', () {
    final img = synth(400, 300, 1);
    final o = spreadOrigins(img, roi: (0, 0, 400, 300));
    final t = cutPatches(img, o)!;
    expect(t.length, 4 * 3 * 96 * 96);
    expect(t.every((v) => v >= 0 && v <= 1), isTrue);
    final (x, y) = o.first;
    expect(t[0], closeTo(img.rgb[(y * 400 + x) * 3] / 255.0, 1e-6)); // first value = R of the first patch's first pixel (float32)
    final one = cutPatches(img, [o.first])!;
    expect(one.sublist(0, 3 * 96 * 96), one.sublist(3 * 96 * 96, 6 * 96 * 96)); // patch 1 == patch 0
    expect(cutPatches(img, const []), isNull);
  });

  test('recaptureScoreMultiScale: sigmoid of the mean of the groups\' mean logits; skipped when there is nothing to cut', () {
    final img = synth(960, 540, 3);
    final calls = <int>[];
    final (p, note) = recaptureScoreMultiScale(img, null, (patches) {
      calls.add(patches.length);
      return calls.length == 1 ? 2.0 : -2.0; // native +2, quarter -2
    });
    expect(calls, [4 * 3 * 96 * 96, 4 * 3 * 96 * 96]);
    expect(p, closeTo(0.5, 1e-9)); // mean logit 0
    expect(note, isNull);
    final (none, why) = recaptureScoreMultiScale(synth(400, 300, 1, constant: true), null, (_) => 9.0);
    expect(none, isNull);
    expect(why, contains('smaller than one native patch'));
  });
}
