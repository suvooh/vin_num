// The "is a screen in the photo?" detector on the phone: YOLOX-tiny (COCO, Apache-2.0) through ONNX Runtime.
// A plate photo that contains a TV / monitor / laptop / phone is a picture of a picture. The pre- and
// post-processing and the evidence rules are pure Dart in reader/devices.dart (reference:
// ml/vinplate/authenticity/devices.py); this file only runs the model, the way padnet.dart runs PadNet.
import 'dart:typed_data';

import '../engine/ort.dart';
import '../engine/types.dart';
import '../reader/devices.dart';

/// Scores one frame for display devices. [score] throws when the model run fails: the caller must treat that as
/// "check not run", never as "no device seen" (a silent pass would let a replay through).
abstract interface class DeviceScorer {
  DeviceEvidence score(RgbImage frame);
  void dispose();
}

/// YOLOX-tiny 416 through ONNX Runtime. Static input shape, so XNNPACK applies (as for PadNet); if the model
/// will not load or run with it, the session is rebuilt on the plain CPU provider.
class YoloxDeviceScorer implements DeviceScorer {
  YoloxDeviceScorer._(this._model);
  final Model _model;

  /// Loads the model and runs one warm-up inference (the first run compiles kernels, and proves the model gives the
  /// shape [postprocessYolox] expects). Null - never throws - when it cannot be loaded; [error] receives the reason.
  static YoloxDeviceScorer? tryLoad(Uint8List? bytes, {void Function(String reason)? error}) {
    if (bytes == null || bytes.isEmpty) {
      error?.call('the screen / device model is not bundled with this build');
      return null;
    }
    Object? failure;
    for (final want in const [Accelerator.xnnpack, Accelerator.cpu]) {
      Model? m;
      try {
        m = Model.load('devices', bytes, accelerator: want);
        final s = YoloxDeviceScorer._(m).._run(Float32List(3 * yoloxSize * yoloxSize));
        return s;
      } catch (e) {
        failure = e;
        try {
          m?.release();
        } catch (_) {}
        if (m != null && m.accelerator == Accelerator.cpu) break; // plain CPU failed as well: retrying it is pointless
      }
    }
    error?.call('the screen / device model could not be loaded: $failure');
    return null;
  }

  /// Model output as a flat [3549 x 85] array.
  Float32List _run(Float32List tensor) {
    final out = _model.run(_model.inputNames.first, tensor, const [1, 3, yoloxSize, yoloxSize]).values.first.$1;
    final want = yoloxAnchors(yoloxSize) * yoloxChannels;
    if (out.length != want) throw StateError('the screen / device model returned ${out.length} values, expected $want');
    return out;
  }

  @override
  DeviceEvidence score(RgbImage frame) {
    final (:tensor, :ratio) = letterboxBgr(frame);
    return deviceEvidence(postprocessYolox(_run(tensor), yoloxSize, ratio, frame.width, frame.height));
  }

  @override
  void dispose() => _model.release();
}
