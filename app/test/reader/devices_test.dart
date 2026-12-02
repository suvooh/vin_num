// The Dart screen / device detector (lib/reader/devices.dart) against the Python reference
// (ml/vinplate/authenticity/devices.py), replayed on the SAME inputs. Fixture: test/fixtures/golden/devices_cases.json,
// written by ml/scripts/make_golden_devices.py - re-run it when the Python weights change; nothing about the weights
// is hard-coded here. Three families: letterbox (pixels in -> tensor hash + ratio), postprocess (sparse raw YOLOX output
// -> detections -> evidence; hand-made and REAL model outputs) and the evidence rules on hand-written detections.
// Reasons / labels / counts must match exactly; scores to 1e-4, boxes to 0.05 px (numpy computes them in float32).

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:vinplate_tester/engine/types.dart';
import 'package:vinplate_tester/reader/devices.dart';

Map<String, dynamic> loadGolden(String name) => (jsonDecode(File('test/fixtures/golden/$name.json').readAsStringSync()) as Map).cast<String, dynamic>();

List<Map<String, dynamic>> maps(Object? l) => (l as List).cast<Map<String, dynamic>>();
double dbl(Object? v) => (v as num).toDouble();

// ------------------------------------------------------------------------------------ SHA-256
/// SHA-256 (FIPS 180-4), so the 519 KB tensors can be compared with a 64-character fixture field without a new
/// dependency. The constants are derived (fractional parts of the roots of the first primes); the vectors below check them.
String sha256Hex(Uint8List data) {
  final primes = <int>[];
  for (var n = 2; primes.length < 64; n++) {
    if (primes.every((p) => n % p != 0)) primes.add(n);
  }
  int frac(double v) => ((v - v.floorToDouble()) * 4294967296.0).floor();
  final k = [for (final p in primes) frac(math.pow(p, 1 / 3).toDouble())];
  final h = [for (final p in primes.take(8)) frac(math.sqrt(p))];
  int rotr(int x, int n) => ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF;

  final padded = Uint8List(((data.length + 9 + 63) ~/ 64) * 64)
    ..setRange(0, data.length, data)
    ..[data.length] = 0x80;
  final bd = ByteData.sublistView(padded)..setUint64(padded.length - 8, data.length * 8);
  final w = List<int>.filled(64, 0);
  for (var off = 0; off < padded.length; off += 64) {
    for (var i = 0; i < 16; i++) {
      w[i] = bd.getUint32(off + 4 * i);
    }
    for (var i = 16; i < 64; i++) {
      final s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      final s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) & 0xFFFFFFFF;
    }
    var [a, b, c, d, e, f, g, hh] = h;
    for (var i = 0; i < 64; i++) {
      final t1 = (hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & 0xFFFFFFFF & g)) + k[i] + w[i]) & 0xFFFFFFFF;
      final t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & 0xFFFFFFFF;
      hh = g;
      g = f;
      f = e;
      e = (d + t1) & 0xFFFFFFFF;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) & 0xFFFFFFFF;
    }
    for (var i = 0; i < 8; i++) {
      h[i] = (h[i] + [a, b, c, d, e, f, g, hh][i]) & 0xFFFFFFFF;
    }
  }
  return [for (final v in h) v.toRadixString(16).padLeft(8, '0')].join();
}

// -------------------------------------------------------------------------------- fixtures -> inputs
/// The raw output the fixture describes: background everywhere (`defaults`), then the planted channels.
Float32List buildRaw(Map<String, dynamic> c) {
  final size = c['size'] as int, d = (c['defaults'] as Map).cast<String, dynamic>();
  final raw = Float32List(yoloxAnchors(size) * yoloxChannels);
  for (var o = 0; o < raw.length; o += yoloxChannels) {
    raw[o] = raw[o + 1] = dbl(d['xy']);
    raw[o + 2] = raw[o + 3] = dbl(d['wh']);
    raw[o + 4] = dbl(d['obj']);
    for (var j = 5; j < yoloxChannels; j++) {
      raw[o + j] = dbl(d['cls']);
    }
  }
  for (final p in maps(c['planted'])) {
    for (final e in (p['v'] as Map).entries) {
      raw[(p['i'] as int) * yoloxChannels + int.parse(e.key as String)] = dbl(e.value);
    }
  }
  return raw;
}

DeviceDetection detOf(Map<String, dynamic> j) {
  final b = (j['box'] as List).map(dbl).toList();
  return DeviceDetection(j['label'] as String, dbl(j['score']), (b[0], b[1], b[2], b[3]), dbl(j['area_frac']));
}

// ------------------------------------------------------------------------------------ comparisons
/// Detections: same labels in the same order, unrounded numbers within float32 noise, and the JSON (rounded) numbers
/// exactly equal - or, when the fixture says a value is within noise of a rounding boundary, within one rounding step.
void expectDetections(List<DeviceDetection> got, List<Map<String, dynamic>> want, List<Map<String, dynamic>>? wantRaw, bool exact, String id) {
  expect([for (final d in got) d.label], [for (final w in want) w['label']], reason: '$id labels (in order)');
  for (var i = 0; i < want.length; i++) {
    final g = got[i], w = want[i], j = g.toJson();
    expect(j.keys.toSet(), w.keys.toSet(), reason: '$id #$i keys');
    if (wantRaw != null) {
      final r = wantRaw[i];
      expect(g.score, closeTo(dbl(r['score']), 1e-4), reason: '$id #$i score');
      expect(g.areaFrac, closeTo(dbl(r['area_frac']), 1e-4), reason: '$id #$i area_frac');
      final rb = (r['box'] as List).map(dbl).toList(), gb = [g.box.$1, g.box.$2, g.box.$3, g.box.$4];
      for (var k = 0; k < 4; k++) {
        expect(gb[k], closeTo(rb[k], 0.05), reason: '$id #$i box[$k]');
      }
    }
    if (exact) {
      expect(j, w, reason: '$id #$i as_dict');
    } else {
      expect(dbl(j['score']), closeTo(dbl(w['score']), 1.0001e-3), reason: '$id #$i score (rounded)');
      expect(dbl(j['area_frac']), closeTo(dbl(w['area_frac']), 1.0001e-3), reason: '$id #$i area_frac (rounded)');
      for (var k = 0; k < 4; k++) {
        expect(dbl((j['box'] as List)[k]), closeTo(dbl((w['box'] as List)[k]), 0.1001), reason: '$id #$i box[$k] (rounded)');
      }
    }
  }
}

void expectEvidence(DeviceEvidence got, Map<String, dynamic> want, bool exact, String id) {
  final j = got.toJson();
  expect(j['score'], want['score'], reason: '$id evidence score');
  expect(j['reasons'], (want['reasons'] as List).cast<String>(), reason: '$id reasons (wording is part of the contract)');
  expectDetections(got.devices, maps(want['devices']), null, exact, '$id devices');
  expectDetections(got.desk, maps(want['desk']), null, exact, '$id desk');
}

void main() {
  final gold = loadGolden('devices_cases');

  group('sha256 helper (checked against the standard vectors)', () {
    test('vectors', () {
      expect(sha256Hex(Uint8List(0)), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
      expect(sha256Hex(Uint8List.fromList(utf8.encode('abc'))), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
      expect(sha256Hex(Uint8List.fromList(utf8.encode('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'))),
          '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
    });
  });

  // ============================================================================================ letterbox
  group('letterbox: Python letterbox (PIL BILINEAR, 114 canvas, BGR CHW) vs letterboxBgr', () {
    final cases = maps(gold['letterbox']);
    test('there are cases to compare', () => expect(cases.length, greaterThanOrEqualTo(8)));
    for (final c in cases) {
      test(c['name'] as String, () {
        final w = c['w'] as int, h = c['h'] as int, size = c['size'] as int;
        final img = RgbImage(w, h, Uint8List.fromList(zlib.decode(base64Decode(c['rgb_z'] as String))));
        final (:tensor, :ratio) = letterboxBgr(img, size: size);
        expect(ratio, c['ratio'], reason: 'ratio (the same double arithmetic)');
        expect(tensor.length, 3 * size * size);
        final bytes = Uint8List(tensor.length);
        for (var i = 0; i < tensor.length; i++) {
          final v = tensor[i];
          if (v != v.roundToDouble() || v < 0 || v > 255) fail('tensor[$i] = $v is not an integer in 0..255');
          bytes[i] = v.toInt();
        }
        final (nw, nh) = ((c['resized'] as List)[0] as int, (c['resized'] as List)[1] as int);
        if (nh < size) expect(tensor[nh * size], 114.0, reason: 'the row below the picture is padding (114)');
        if (nw < size) expect(tensor[nw], 114.0, reason: 'the column right of the picture is padding (114)');
        for (final s in (c['samples'] as List).cast<List>()) {
          expect(tensor[s[0] as int], (s[1] as num).toDouble(), reason: 'tensor[${s[0]}]');
        }
        expect(sha256Hex(bytes), c['sha256'], reason: 'SHA-256 of the whole uint8 tensor: a pixel of the resize, the paste or the BGR order differs');
      });
    }

    test('the picture is pasted top-left, BGR: the first pixel of an unscaled image lands in all three planes', () {
      final px = Uint8List(416 * 416 * 3);
      px[0] = 10; // R
      px[1] = 20; // G
      px[2] = 30; // B
      final (:tensor, :ratio) = letterboxBgr(RgbImage(416, 416, px));
      expect(ratio, 1.0);
      expect([tensor[0], tensor[416 * 416], tensor[2 * 416 * 416]], [30.0, 20.0, 10.0]);
    });

    test('an empty image is refused', () => expect(() => letterboxBgr(RgbImage(0, 0, Uint8List(0))), throwsArgumentError));
  });

  // ========================================================================================== postprocess
  group('postprocess: sparse raw YOLOX output -> detections -> evidence (Python postprocess + device_evidence)', () {
    final cases = maps(gold['postprocess']);
    test('there are cases to compare, hand-made and real', () {
      expect(cases.length, greaterThanOrEqualTo(15));
      expect(cases.where((c) => (c['name'] as String).startsWith('real_')).length, greaterThanOrEqualTo(5));
    });
    for (final c in cases) {
      test('${c['name']}', () {
        final raw = buildRaw(c);
        for (final run in maps(c['runs'])) {
          final id = '${c['name']} (score >= ${run['score_thr']}, nms ${run['nms_thr']})';
          final exact = run['exact_round'] as bool;
          final got = postprocessYolox(raw, c['size'] as int, dbl(c['ratio']), c['img_w'] as int, c['img_h'] as int,
              scoreThr: dbl(run['score_thr']), nmsThr: dbl(run['nms_thr']));
          expectDetections(got, maps(run['detections']), maps(run['raw']), exact, id);
          expectEvidence(deviceEvidence(got), (run['evidence'] as Map).cast<String, dynamic>(), exact, id);
        }
      });
    }

    test('a box is a share of the photo: half the frame reads as area_frac 0.5 (and the box maps back to pixels)', () {
      // a tv over the left half of a 640 x 480 photo: letterbox ratio 0.65, box (0, 0, 208, 312) in model pixels,
      // centre (104, 156) = cell (3, 4) of the stride-32 head at offset (0.25, 0.875), size exp(raw) * 32
      final raw = Float32List(yoloxAnchors(416) * yoloxChannels);
      for (var o = 0; o < raw.length; o += yoloxChannels) {
        raw[o + 4] = 0.001;
      }
      final a = (52 * 52 + 26 * 26 + 4 * 13 + 3) * yoloxChannels;
      raw[a] = 0.25;
      raw[a + 1] = 0.875;
      raw[a + 2] = math.log(208 / 32);
      raw[a + 3] = math.log(312 / 32);
      raw[a + 4] = 0.9;
      raw[a + 5 + 62] = 0.9;
      final dets = postprocessYolox(raw, 416, 416 / 640, 640, 480);
      expect(dets, hasLength(1));
      expect(dets.single.label, 'tv');
      expect(dets.single.areaFrac, closeTo(0.5, 1e-4));
      expect(dets.single.box.$1, closeTo(0, 1e-3));
      expect(dets.single.box.$3, closeTo(320, 1e-2));
      expect(dets.single.box.$4, closeTo(480, 1e-2));
      expect(dets.single.score, closeTo(0.81, 1e-6));
    });

    test('a wrong raw length or input size is a programming error, not a quiet empty result', () {
      expect(() => postprocessYolox(Float32List(100), 416, 1.0, 640, 480), throwsArgumentError);
      expect(() => postprocessYolox(Float32List(yoloxAnchors(416) * yoloxChannels), 400, 1.0, 640, 480), throwsArgumentError);
    });

    test('anchor counts', () {
      expect(yoloxAnchors(416), 3549);
      expect(yoloxAnchors(96), 189);
    });

    test('an all-background output gives nothing', () {
      final raw = Float32List(yoloxAnchors(416) * yoloxChannels);
      expect(postprocessYolox(raw, 416, 0.5, 640, 480), isEmpty);
    });
  });

  // ============================================================================================ evidence
  group('deviceEvidence: the weights and thresholds on hand-written detection lists (Python device_evidence)', () {
    final cases = maps(gold['evidence']);
    test('there are cases to compare', () => expect(cases.length, greaterThanOrEqualTo(25)));
    for (final c in cases) {
      test(c['name'] as String, () {
        final got = deviceEvidence([for (final d in maps(c['dets'])) detOf(d)]);
        final want = (c['expect'] as Map).cast<String, dynamic>();
        // the same double arithmetic on the same doubles: the JSON (rounded numbers, reasons) is identical, not just close
        expect(got.toJson(), want);
        expect(jsonDecode(jsonEncode(got.toJson())), want, reason: 'the JSON is plain, round-trips');
      });
    }

    test('no detections: the "nothing seen" result', () {
      final ev = deviceEvidence(const []);
      expect(ev.score, 0);
      expect(ev.devices, isEmpty);
      expect(ev.desk, isEmpty);
      expect(ev.reasons, isEmpty);
      expect(ev.toJson(), DeviceEvidence.none.toJson());
      expect(DeviceEvidence.none.score, 0);
    });

    test('desk equipment alone is listed but never scores', () {
      final ev = deviceEvidence(const [DeviceDetection('keyboard', 0.9, (0, 0, 10, 10), 0.5)]);
      expect(ev.desk, hasLength(1));
      expect(ev.score, 0);
      expect(ev.reasons, isEmpty);
    });
  });

  // ============================================================================================ benchmark
  group('speed (printed, not asserted: the VM here is JIT, a release build is faster, a phone is slower)', () {
    /// A raw output that looks like a real one: every anchor is background with scores < 0.1 (random offsets and sizes).
    Float32List noisyRaw(math.Random rnd) {
      final raw = Float32List(yoloxAnchors(416) * yoloxChannels);
      for (var o = 0; o < raw.length; o += yoloxChannels) {
        raw[o] = rnd.nextDouble();
        raw[o + 1] = rnd.nextDouble();
        raw[o + 2] = rnd.nextDouble() - 0.5;
        raw[o + 3] = rnd.nextDouble() - 0.5;
        for (var j = 4; j < yoloxChannels; j++) {
          raw[o + j] = rnd.nextDouble() * 0.3;
        }
      }
      return raw;
    }

    double msPerCall(void Function() f, {int runs = 100}) {
      for (var i = 0; i < 10; i++) {
        f();
      }
      final sw = Stopwatch()..start();
      for (var i = 0; i < runs; i++) {
        f();
      }
      return sw.elapsedMicroseconds / runs / 1000;
    }

    test('postprocessYolox on a full-size raw [3549, 85] output: nothing / 40 scattered boxes / a 500-candidate cluster', () {
      final rnd = math.Random(7);
      final quiet = noisyRaw(rnd), scattered = noisyRaw(rnd), cluster = noisyRaw(rnd);
      for (var n = 0; n < 40; n++) {
        final o = rnd.nextInt(3549) * yoloxChannels;
        scattered[o + 4] = 0.7 + rnd.nextDouble() * 0.3;
        scattered[o + 5 + 62 + rnd.nextInt(6)] = 0.6 + rnd.nextDouble() * 0.4;
      }
      // the worst plausible NMS load: stride-8 cells 20..39 x 20..39 and stride-16 cells 10..19 x 10..19 all claim one big tv
      void claim(int anchor) {
        final o = anchor * yoloxChannels;
        cluster[o] = 0.5;
        cluster[o + 1] = 0.5;
        cluster[o + 2] = 2.3;
        cluster[o + 3] = 2.0;
        cluster[o + 4] = 0.8 + rnd.nextDouble() * 0.15;
        cluster[o + 5 + 62] = 0.8 + rnd.nextDouble() * 0.15;
      }

      for (var gy = 20; gy < 40; gy++) {
        for (var gx = 20; gx < 40; gx++) {
          claim(gy * 52 + gx);
        }
      }
      for (var gy = 10; gy < 20; gy++) {
        for (var gx = 10; gx < 20; gx++) {
          claim(52 * 52 + gy * 26 + gx);
        }
      }
      List<DeviceDetection> run(Float32List raw) => postprocessYolox(raw, 416, 0.3, 1280, 960);
      final t = [for (final raw in [quiet, scattered, cluster]) msPerCall(() => run(raw))];
      // ignore: avoid_print
      print('postprocessYolox per call: ${t[0].toStringAsFixed(2)} ms (no candidate), ${t[1].toStringAsFixed(2)} ms (40 scattered boxes), '
          '${t[2].toStringAsFixed(2)} ms (500 overlapping candidates -> ${run(cluster).length} kept)');
      expect(run(quiet), isEmpty);
      expect(run(scattered), isNotEmpty);
      expect(run(cluster).where((d) => d.label == 'tv'), isNotEmpty);
    });

    test('letterboxBgr on a 1920 x 1080 and a 4000 x 3000 frame', () {
      for (final (w, h) in [(1920, 1080), (4000, 3000)]) {
        final img = RgbImage(w, h, Uint8List(w * h * 3));
        final sw = Stopwatch()..start();
        letterboxBgr(img);
        sw.stop();
        // ignore: avoid_print
        print('letterboxBgr ${w}x$h: ${sw.elapsedMilliseconds} ms');
      }
    });
  });
}
