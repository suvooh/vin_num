# Liveness v2 - is this a real car, or a picture of one?

Written 2026-11-25. This is the engineering record of the rework of the "real car vs screen / print" check: what was wrong
(measured), what the app does now, what has been measured and what has **not**, and how to measure it properly on your
own captures. Read section 5 before quoting any accuracy figure.

## 1. Why the old check was unreliable

| # | Finding | Evidence |
|---|---|---|
| 1 | The learned screen / print model (PadNet v1) does not work on real recaptures. It was trained on a simulator only. | Measured 2026-11-25 on 1,292 real images (`ml/eval/pad_real_eval.py`): **AUC 0.53** (a coin flip); on real 4K phone photos of screens (UHDM) it caught **0 of 29** at a 5 % false-alarm rate. |
| 2 | The app captured at 720p (`ResolutionPreset.high`) and `photo_decode.dart` capped every photo at 1600 px, so the "native-resolution" 96 px patches never saw native pixels. | `capture_page.dart`, `photo_decode.dart` |
| 3 | The flash test called a plate "not retroreflective" (+2.0 and an outright "suspected spoof") whenever plate/surround gain was <= 1.4 and the torch had brightened *anything* by >= 3 % (noise level). A retroreflective plate returns the torch ~100-1000x better than a diffuse surface, but only *relative to the ambient light*: in shade or daylight a REAL plate shows ~1.1x. | physics + `checks.dart` `retroreflection()`; reproduced by `real_hsrp_daylight` in `ml/tests/test_active.py` |
| 4 | A flash hot-spot counted as spoof evidence, but a real HSRP plate is a smooth glossy film and glints too. | user's own demo-build change to `liveness.dart` |
| 5 | The side-step (parallax) test is evaluated over the whole frame: a monitor standing in an office has depth, so it could not tell screen-in-room from car. It can only ever be weak evidence. | `ml/docs/CAPTURE_PROTOCOL.md`, real attack of 2026-11-12 |

## 2. What the app does now

One answer to "is this a real car?" with four outcomes (`Authenticity.verdict`) and retake guidance:

| verdict | meaning | needs |
|---|---|---|
| `live` | real vehicle confirmed | a passed, **uniform** flash retroreflection on an HSRP plate (the only physical proof we have) and no attack evidence |
| `likely_live` | no sign of a screen or print, but not physically confirmed | all detectors ran and found nothing |
| `suspect` | possible screen or print: retake | attack score >= 1.0 or an editor tag in the metadata |
| `spoof` | screen or print detected | attack score >= 2.0, or a prominent confident device, or screen text, or a declared screen / print origin |
| `unverified` | too few checks ran to say | - |

`status` (`no_flags | review | reject`) and `liveness` (`confirmed | not_established | suspected_spoof`) keep their old meaning so stored
scans still load. A plate that reads differently in two photos or a "require liveness" policy raise `status` but never turn the
*verdict* into `suspect` (they are not doubts about the scene).

### Evidence and weights (attack score; all PROVISIONAL)

| cue | what it sees | weight | silent when |
|---|---|---|---|
| **screen / device detector** (new) | YOLOX-tiny (COCO, Apache-2.0, `app/assets/models/devices_yolox.onnx`): a laptop / monitor / TV / phone in a photo | 0.3-2.0 (confident + prominent 1.5; huge +0.5; seen in 2 photos +0.3; desk gear +0.3) | nothing found |
| screen text | OCR read a URL / browser words / many text lines | 0.5-3.0 | no UI text |
| recapture model | PadNet on 96 px native patches; the **second-highest** score of the photos counts (one outlier photo cannot flag a bundle) | 0.5 / 1.0 / 1.5 at >= 0.5 / 0.7 / 0.9 | below 0.5 |
| flash: plate did not glow | torch lit the surroundings (>= 10 % and >= 4x the measured noise) but the plate did not outshine them | 1.5 | **the torch lit nothing measurable (daylight)** -> inconclusive, never a spoof |
| **flash: the torch reflecting off glass** (new) | the plate lost contrast under the torch (black characters lifted as much as the white background) and did not light up like sheeting, with / without a big saturated glare lobe | 0.5-2.5 (veil + dead plate 2.0; veil on a plate in between 1.5; veil on a painted plate 1.0; each + lobe 0.5; a mild veil on a plate that lit up like sheeting 0.5; lobe + dead plate alone 0.5). **Replaces** the two flash cues around it when larger: it is the same flash event | the plate lit up like sheeting and the contrast loss is mild (> 65 % kept: 0.5 only); no visible characters left in the uncovered part of the plate; the torch added nothing |
| flash: hot-spot | a small bright glint on the plate | 0.5 | - |
| planar motion | the side-step photos move as one plane | 0.3 | - |
| provenance | declared screenshot / AI / print origin in the metadata | reject | no such tag |

Positive evidence (`live_score`): flash retroreflection 2.0 (confirms), depth between photos 0.7 and "all detectors clean" 0.5
(never enough alone).

### Capture changes

* Front step = **three** frames from one spot: torch off, torch on, torch off again. The second torch-off frame measures how much
  the phone's own pipeline wobbles with no flash at all (hand shake, tone mapping, flicker); the flash test must beat 4x that.
* Resolution 720p -> **1080p** (`ResolutionPreset.veryHigh`).
* The detector runs on every photo except the two torch-pair helper frames.

## 3. What was built where

| piece | Python (reference / benchmark) | Dart (the app) |
|---|---|---|
| screen detector | `ml/vinplate/authenticity/devices.py`, `ml/eval/devices_eval.py` | `app/lib/reader/devices.dart`, `app/lib/offline/device_scorer.dart` |
| flash test (noise-aware) | `ml/vinplate/authenticity/active.py` (`flash_power`, `gain_noise`) | `app/lib/checks.dart`, `app/lib/reader/liveness.dart` |
| torch reflecting off glass | `ml/vinplate/authenticity/active.py` (`flash_glass`), `ml/tests/test_glass.py` | `app/lib/checks.dart` (`flashGlass`), `app/lib/reader/liveness.dart` (`alignPhase`, `judgeFlash`) |
| decision + verdict | `ml/vinplate/authenticity/fusion.py`, `bundle.py` | `app/lib/reader/liveness.dart` |
| pipeline | `backend/app/service.py` (`analyse`, mirrors the app; pixel forensics OFF like the app) | `app/lib/offline/scan_pipeline.dart` |
| real-recapture data + PAD v2 | `ml/scripts/fetch_pad_data.py`, `ml/training/pad2_data.py`, `ml/scripts/build_pad_bank.py`, `ml/training/train_pad2.py`, `ml/eval/pad_real_eval.py` | `padnet.dart` (same interface) |
| measure on YOUR captures | `ml/eval/liveness_real_eval.py` | debug-build "test campaign" tag in Settings |

Python and Dart share one decision policy; `app/test/fixtures/golden/liveness_*.json` are generated by the Python and compared
by the Dart tests (`ml/scripts/make_golden_liveness.py`, `make_golden_devices.py`).

## 4. Measured so far

All numbers below are on **public data and physics-based unit tests, not on your phone or your plates** (section 5).

### 4.1 Screen / device detector (YOLOX-tiny) - `ml/eval/devices_eval.py`

198 Open Images photos that contain a laptop / monitor / TV / phone / tablet (CC BY, ground-truth boxes) and the 271 car photos:

| | detected @ score 0.30 | detected @ 0.45 | false alarms on 271 car photos @ 0.30 / 0.45 |
|---|---|---|---|
| devices filling >= 15 % of the frame (n = 152) | **89.5 %** | 86.2 % | **0.0 % / 0.0 %** |
| by class (>= 15 % of frame) | phone 92 %, tablet 100 %, laptop 78 %, monitor 95 %, TV 95 % | | |
| YOLOX-nano (rejected) | 80.9 % | 68.4 % | 0.7 % / 0.4 % |

It only helps when a device is IN the photo; a screen cropped edge to edge shows none. INT8 quantisation produced an invalid graph in
ONNX Runtime and was dropped (FP32, 20 MB, ships).

### 4.2 Learned recapture model (PadNet) on REAL recaptures - `ml/eval/pad_real_eval.py`

Real data: UHDM (real 4K phone photos of screens, 120 pairs), two face-spoof sets (replay frames of monitors / phones / laptops, real
photos), Open Images cars, plus a simulator source. Split by GROUP (a UHDM pair, a display / camera combination, a photo); a separate
`test_dev` split holds out whole displays (iiyama, NEC, Samsung, G780) the model never saw. Image score = the app's aggregation.

| model | held-out AUC (all real recaptures) | UHDM (real phone photos of screens) caught @ 5 % false alarms | held-out displays caught |
|---|---|---|---|
| PadNet **v1** (shipped until 2026-11-25; simulator-trained) | **0.53** | **0 of 29** | 1 % |
| PadNet **v2** (real recaptures, multi-scale patches, calibrated) | **0.80** (UHDM 0.78, face replays 0.79, web screen / print photos 0.70) | **62 %** | **69 %** |

v2 as used by the app (INT8 - identical to FP32 within 0.001 AUC), at its three score tiers (the decision adds 0.5 / 1.0 / 1.5 to the attack
score at p >= 0.5 / 0.7 / 0.9; tiers fitted to 5 % / 2 % / 0.5 % false alarms on 413 real-camera photos, so the 0.5 % rate is about two photos):

| held-out split | real photos at or above p 0.5 / 0.7 / 0.9 | attacks at or above p 0.5 / 0.7 / 0.9 |
|---|---|---|
| test (n = 332 real, 349 attacks) | 5.7 % / 3.0 % / 0.6 % | 42.7 % / 32.7 % / 18.9 % |
| test_dev (displays never seen) | - | 70.4 % / 65.2 % / 52.4 % |

How to read it: v2 is a useful cue, **not a detector you can rely on alone** (it misses more than half of the attacks at its first tier). That is
why the decision only lets it ADD to the attack score, requires two photos of the bundle to agree, and never treats a clean score as proof.
The classical moire statistics (no training) scored AUC 0.50-0.72 on the same real data and were not ported to the phone.

What changed vs v1 and why it matters: v1 looked only at the most textured native-resolution patches of the plate region, trained on a
simulator. Moire is a BROAD pattern (bands of 50-400 px) that a single busy 96 px patch cannot show, and a screen's glare / lattice is clearest
on FLAT areas. v2 is trained on real recaptures and looks at texture-spread native patches plus 4x-reduced whole-photo patches
(`padpatches.py`, `padnet.dart`; the Dart port is golden-tested to match the Python picks exactly).

### 4.3 Flash test

Physics unit tests (`ml/tests/test_active.py`, `app/test/reader/flash_uniformity_test.dart`, `checks_test.dart`, 30+ golden cases generated
by the Python and replayed in Dart): a real HSRP plate in daylight (plate +12 %, everything else +2 %) is `inconclusive` instead of a spoof;
an edge-to-edge screen is `inconclusive`; a screen with a torch-lit room around it and a print are `not_retroreflective`; the measured
no-flash noise raises the bar. **No real torch pair has been analysed.**

### 4.4 The torch reflecting off a screen's glass (added 2026-11-25 after the first real phone test)

The first real test was a photo of a YouTube video of a white Suzuki on a laptop / phone screen with the torch on (the screenshot of the result
page: "Possible screen or print", tip "the torch was too strong, stand further back", although the glare blob over the plate was plain to see).
The ratio test could not judge that pair ("no headroom: plate is already 0.48 (linear) without flash"): the torch was so strong that even a real
plate would have saturated, so the whole analysis was discarded - including the glare that gave the screen away.

What the pair showed (3 thumbnails, 186 x 141 px; numbers from `flash_glass`; the images are NOT in the repository: they show a real registration plate):

| measured on the plate pixels the glare lobe does not cover | the real attack pair | what a real surface does |
|---|---|---|
| the glare lobe | 28 % of the photo, saturated, 29 % of it beyond the plate | a bumper highlight can do this too (weak cue) |
| share of the brightening reflective sheeting could show that the plate reached ("dead" <= 30 %, "alive" >= 50 %) | **7 %** | sheeting lights up; diffuse paint scales with the torch |
| the plate's own contrast `(p80 - p10) / (p80 + p10)` with torch / without | **0.61** (ink 0.11 -> 0.23, background 0.47 -> 0.54, linear light) | >= 1.0: sheeting RAISES it, diffuse paint keeps it |
| the same ratio between two torch-OFF frames (no flash) | 0.98-0.99 | |

Physics: a glass surface in front of the scene **adds** the torch's light to everything behind it; a real surface (diffuse or retroreflective)
**scales** it with its own brightness, so black characters stay black. That is measurable without any gain ratio and without headroom.

How it is computed (`active.flash_glass`, `checks.dart flashGlass`; both box-average the photo to ~320 px on its long side first so one set of
thresholds serves a 400 px test frame and a 1600 px phone frame): (1) the lobe = the biggest 4-connected region of 8 x 8 blocks where the torch added
>= 0.2 that holds a clipped block; (2) R = the plate pixels outside the lobe grown by one block; (3) `dead` from the median share of the achievable
gain over R's background pixels; (4) `veil` from the percentile contrast above (needs >= 150 pixels of R and visible characters: C_off >= 0.35, otherwise
"not measurable" - never a pass or a fail). Percentiles of the same region in each frame, so a pixel or two of hand shake does not matter; the frames
are first aligned by phase correlation (`align_translation` in Python, `alignPhase` in Dart; the block search of the ratio test only reaches +-20 px).

On the pair: **score 2.5 -> verdict `spoof`** in Python and, through `judgeFlash` / `assessLiveness`, in Dart at 186, 744 and 1488 px; the two
no-flash controls score 0; guidance becomes "Photograph the vehicle itself - not a screen, phone, tablet or print." and the misleading "stand further
back" tip is suppressed whenever the glare is the evidence. Toy-physics negatives that must NOT score (`ml/tests/test_glass.py`, replayed in Dart through
`liveness_retro.json`): saturated and moderate retroreflective plates, a retroreflective plate with a glossy highlight on the paint, a worn (diffuse) plate
with and without a highlight (0.5), a matte print, daylight, a very weak veil.

Honest limits: **one** real attack pair and **no** real negative pairs have met this code; the 0.8 contrast threshold, the 0.3 / 0.5 "dead" / "alive"
shares and the 0.2 lobe threshold were set on that pair and on toy physics. Things that could fool it: a smudged lens or phone case that adds
veiling glare to a real photo AND a worn (non-reflective) plate (veil + dead = 2.0 = `spoof`; a retroreflective plate that lit up caps the cue at 0.5),
a phone whose tone mapping flattens contrast between the torch-off and torch-on frames by more than 20 %, and a glossy *print* with a weak torch.
A screen photographed with the torch aimed away from the glass (no glare, tiny veil) is not caught by this cue. The test campaign of section 6 is
what turns these into measured rates; `ml/eval/liveness_real_eval.py` should be extended with the `glass` fields from `evidence.active.retroreflection.glass`.

### 4.5 Test suites

Python (`ml/tests`, `backend/tests`) and Dart (`flutter test`, 774 tests) all pass; the Python and Dart decisions are compared on 70+ golden cases and the
flash analysis on 30+ frame pairs, including the glass scenes.

## 5. What has NOT been measured (read this before quoting a number)

* Nothing here has been run on a real phone through the app's capture flow. No real Indian-plate attack set exists on disk
  (the one real monitor attack of 2026-11-12 is not saved). The numbers in section 4 are on public datasets, which differ from
  your phone, your displays and your plates; the face-spoof sets are tiny face crops, UHDM is 4K and not a plate, and there are
  almost no high-resolution real-camera photos of CARS in the bona fide set (Flickr and Wikimedia Commons both rate-limit bulk
  downloads), so the false-alarm rates on real car photos taken by phones are the least certain number here.
* The detector never saw a real attack on a plate: a phone or laptop must be IN the photo, or the screen must show UI text, for
  the cheap cues to fire. A plate picture cropped edge to edge on a screen with no moire and no flash response is `likely_live`.
* The flash logic is validated on a physical toy model and by unit tests (including the daylight false-spoof it used to cause),
  and the glass cue on ONE real attack pair (below), not on real torch pairs of real cars: its false-alarm rate on real HSRP plates is unknown.
* All weights and thresholds are provisional. `ml/eval/liveness_real_eval.py` writes a `cues.csv` with every cue per capture set so
  they can be fitted on real data instead of guessed.

## 6. Measure it on your own captures (the step that decides everything)

1. Build a **debug** APK (`flutter build apk --debug`), install it.
2. Settings -> *Developer: test campaign*: pick **Real car**, type a note (e.g. "Swift, shade"), do 5-10 full plate scans of real
   cars; switch to **Screen** (note: "MacBook OLED 100 %"), and photograph a plate picture on a laptop / monitor / TV / another phone
   (vary brightness, distance 15-60 cm, angle, with and without the browser window visible); then **Print**. Every scan is saved to
   History with its tag (the debug build keeps 300).
3. Pull and measure in one go: `cd app; .\pull_campaign.ps1` (add `-Serial <ip:port>` for wireless debugging, `-NoHsrp` for painted plates). It copies the
   History off the phone with `adb exec-out run-as com.tieitup.vinplate_tester tar cf - files/history` (debug builds only), unpacks it and runs
   `ml\eval\liveness_real_eval.py` (also usable by hand on any folder, see its docstring).
4. Read `captures\report\report.txt` (APCER / BPCER per display and light) and send `captures\report\cues.csv`; the photos are personal data, keep them private.

Target set (ISO/IEC 30107-3 style): >= 100 bona fide sets over >= 30 cars, HSRP and painted, sun / shade / dusk / night;
>= 100 attack sets over >= 6 displays and 2 prints. Hold out whole displays and phones when tuning.

## 7. Retrain the recapture model

```
cd ml
.venv\Scripts\python.exe -I -X utf8 scripts/fetch_pad_data.py --out data/pad_real --what fas_kainyyy fas_secondlife
.venv\Scripts\python.exe -I -X utf8 scripts/fetch_pad_data.py --out data/pad_real --what uhdm --uhdm-pairs 120
.venv\Scripts\python.exe -I -X utf8 scripts/build_pad_bank.py --out data/pad_bank --workers 4
.venv\Scripts\python.exe -I -X utf8 training/train_pad2.py --bank data/pad_bank --out runs/pad2r --steps 3000
.venv\Scripts\python.exe -I -X utf8 eval/pad_real_eval.py --index data/pad_bank/index.json --model runs/pad2r/pad2_fp32.onnx
```

CPU training is enough for this model (0.24 M parameters). The Hexagon NPU is inference-only (Qualcomm's QNN / HTP cannot
train); a GPU is only worth renting for a much larger model.

## 8. Licences

Every public dataset used here carries only an *uploader's* licence tag with unverified upstream terms. They are marked
`train_ok=false` in `ml/data/pad_real/MANIFEST.json` and `review` in `ml/licenses/assets.json`; `build_pad_bank.py --only-cleared`
keeps them out of any bank that feeds shipped weights. Decide with counsel before shipping weights trained on them.
YOLOX is Apache-2.0 (Megvii), trained on COCO (mixed image licences): same grey area as any COCO-trained detector.
