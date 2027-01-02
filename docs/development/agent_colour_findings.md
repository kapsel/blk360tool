# Colour / photo / thermal findings — seq024 scan1771 (2026-12-21/22)

Scope: use only `raw/` + `target/` bytes; generic numpy/ffmpeg/OpenCV used. New
code: `work/agent_colour_lib.py`, `work/agent_colour_test.py`.

## 1. dataentry_*.proto

Generic wire dump: `f1` is the message type, `f2` is a subtype.

| f1 | f2 | contents |
|---|---|---|
| 2 | 1 | **scan**: `f3` scan id, `f4` sequence, `f5` unix timestamp, `f6` `.bin` size, `f8` scan geometry `{f1=1, f2=1, f3 {rows, cols, f4 fov=3.260026, f6 2π, f7=1}}` |
| 2 | 2 | **JPEG photo / thermal frame**: `f3` entry id, `f4` sequence, `f5` timestamp, `f6` uncompressed byte size, `f7` camera block, `f8=1, f9=1, f11=4.0`, `f13 {f1=2, f2=0.05}` |
| 3 | — | **IMU entry** (e.g. dataentry_1769, 22118 B; XML `blk360:imu`) |

Photo `f7` block:
`{f1=6, f2=6, f3=3, f4=513432 (setup/position counter), f7=92,
f6 { f1 camId, f2 sensor w (2592), f3 sensor h (1944), f4 azimuth (rad float),
     f6/f7 thermal extra floats, f8 whiteBalanceR, f9=1.0, f10 whiteBalanceB,
     f11 exposure ticks } }`

* `camId` 1,2,3 = RGB cameras; `camId` 4 = FLIR Lepton 3.5 thermal.
* JPEG files are **1296×972**, 12-bit, **4 components** (ffmpeg reports `yuva444p16le`,
  Adobe APP14 transform 0; raw components, plane 3 ≈ 2nd spectral/IR-ish channel).
  All values are 12-bit in the high bits of 16-bit rawvideo (`>>4` → 0..4095).
  Verified component 0 against a hand-written Huffman+IDCT decoder on block 0.
* Thermal files are exactly **38 400 B = 160×120 uint16 LE** (Lepton T-linear
  centi-Kelvin).
* Each photo position = 3 JPEGs with identical `(camId, azimuth, WB)` and
  exposures `128358 / 513432 / 2053728` (exact 1 : 4 : 16 bracket); `f6.f11`.
* seq24: 84 JPEGs = 28 positions × 3 exposures, 10 thermal frames, 1 scan
  (`dataentry_1771`, 53 052 316 B), 1 IMU. The target XML `<colour><positions>`
  has exactly 28 entries, in raw order; `azimuth` matches raw `f6.f4` to 0 rad,
  `whiteBalanceR/B` match `f6.f8/f10` (1.2197265625 / 1.7666015625).

Raw scan ↔ target mapping: `dataentry_1771.proto` f3=1771, f4=24, f6=53052316
= raw bin size; target `blk360_seq024_scan1771.e57`.

## 2. datasequence_*.proto (station / camera calibration)

Top-level: `f1` sequence, `f2/f3/f4` timing messages, `f6=84,f7=84,f8=10,f9=10`,
`f13` calibration, `f14` scanner (mirror) calibration, `f15` device info
(device name, serial number, firmware v2.1.1, Linux 4.4.221-colibri),
`f16`, `f18` setup name (`Setup015`).

`f13` repeated `f1` blocks, keyed by `f1` = camId **3, 2, 1, 4**:

* `f2`: 4×4 pose (top-left 3×3 orthonormal rotation `R`, det=+1; bottom row
  `t` = translation in metres: RGB cams |t|≈3–4 cm, thermal |t|≈12.2 cm).
* `f3`: 4×4 projection matrix (OpenGL-style); useful entries
  `P[0,0]=fx, P[1,1]=fy, P[2,0]=ox, P[2,1]=oy`.
  RGB: fx≈1.8614–1.8717, fy≈2.4814–2.4956 (1206 px focal for 1296×972).
  Thermal: fx=1.96523, fy=2.62030 (157.2 px focal for 160×120).
* `f4`: 10 float distortion/calibration parameters (per RGB cam; thermal has none).
* `f5`: 16 flags/floats (9–11 = 1, last 0.65).
* `f6`: 2592 bytes, one per sensor column (values 13-17): column dark offsets,
  see NOTES.md (Jan 1); used by `colour.column_offsets`.
* `f7`: 9240 bytes = header `[32,24,1/31,1/23,0,0]` + **24×32×3 float grid**
  = RGB **vignetting gain** table (≈1 at centre, up to ≈3.1 at corners; matches
  observed image radial falloff 1218→360 over centre→corner).
* `f9`: 4×4 **colour matrix** (rows 0–2 = 3×3 `A`; column sums ≈0.743/0.706/0.720
  ⇒ neutral maps to grey under row-vector use):
  ```
  A = [[ 1.6472, -0.2843,  0.6599],
       [-0.7345,  1.1445, -1.1291],
       [-0.1699, -0.1542,  1.1895]]
  ```
  Target colour is `clip((wb_cam @ A) * scale, 0, 255)` (row-vector):
  applying `inv(A)` to target RGB gives neutral-ish camera RGB (mean ≈
  [156,147,146]); forward on a wall pixel after white balance gives the pink
  target look.

### Pose / projection formula

```
p_cam = R_c @ Q @ Rz(-azimuth) @ p_world + t_c
u = W/2 + (P[0,0]*W/2) * (x/z) + P[2,0]*W/2
v = H/2 + (P[1,1]*H/2) * (y/z) + P[2,1]*H/2
```
The calibration frame is a fixed 90°-ish axis convention away from the E57
scan frame: a fixed rotation `Q` is needed. Fitting `Q` to target XML
`visiblePoints` across all 28 positions gives `Q_FIT` (in lib):
```
[[ 0.0358, -0.9992,  0.0164],
 [-0.0526, -0.0183, -0.9985],
 [ 0.9980,  0.0349, -0.0533]]
```
which predicts optical axes (base, before head azimuth):
cam1 az≈270° el≈-34°, cam2 az≈273° el≈+14°, cam3 az≈277° el≈+62° —
i.e. the three RGB cameras are tilted down / slightly up / steeply up, not
horizontal. Predicted point-in-FOV counts vs XML `visiblePoints`: ratios mostly
1.0–1.4 (outliers at frames that see very few points); this fit is approximate.

A second, colour-geometry check used two features of image 1681 (cam3,
az=3.576819): lamp pixel (790,305) ↔ target lamp direction (alpha 129.4°,
beta 52.5°), and cable pixel (700,542) ↔ target cable point (alpha 122.6°,
beta 41.5°). Solving the 2-vector rotation gives optical axis az≈127.5°,
el≈41.8° (R_pair). Rendering target point-cloud colours with that pose
reproduces the ceiling lamp, cable, tiled wall and white conduit box positions
of image 1681; it is clearly geometrically close, but exact target colour
matching needs an exact Q/pose plus target's blend/gain stage (see §3).

## 3. Normal target colour verification

Target XML `<colour>` (seq24/scan1771):
* `blended=1`, `colourCorrected=1`, `pointsColoured=6261595 / 6476266`
  (214 671 points RGB=0, i.e. uncoloured; `allzero` count matches exactly).
* `photoPairs=61`, sum of per-position `visiblePoints = 11 839 860` ≈ 1.89
  positions per coloured point ⇒ target **blends overlapping photos**.
* `positions` per photo position: `camId`, `azimuth` (= raw), `gainR/G/B`
  (solved per position from overlaps), `whiteBalanceR/B` (= raw), `visiblePoints`.
* global `neutralGainR=0.8601`, `neutralGainB=1.0242`,
  `neutralStrength=0.482`, `medianPairOffsetBefore/AfterGains`,
  `scanBrightnessScale=568086.8`.

Observed target RGB in a photo's FOV (image 1681, cam3): mean/std ≈
[173,112,130] / [39,26,27]; target G/B are tightly clustered because the pink
ceiling is nearly uniform after correction. Best single-image linear fit
(target RGB from 4 vignetted raw channels + offset) gave:
* optimised rotation near az≈150°, el≈60°: R²≈0.55–0.59, corr(R)=0.66–0.72,
  corr(G/B)≈0 (clipping/low variance); mean |error| tens of levels.
* two-point geometry pose (R_pair): R²≈0.16 without vignetting, visual geometry
  aligned.
* exact pixel match rate vs target: **0.00%** on the 120k-point test subset
  (mean |ours-target| ≈ 68.7 levels); this is because target's colour is a
  blend of ~2 overlapping positions with per-position gains + clipping, and the
  exact Q/vignetting/selection stage is not fully pinned down. The target XML
  itself states gains were solved from overlaps and neutral was an estimate.

Implemented seam-free scheme (`agent_colour_lib.blend_point_colours`):
* use all 28 mid-exposure JPEGs (HDR merge helper for the 1:4:16 brackets);
* project points to each photo (inside test + z>0.1);
* per-photo weight = angular falloff around principal point × smooth border
  feather (`smoothstep`/linear margin, 15% of short side);
* solve per-photo per-channel gains from overlapping scan points (normal
  equations minimising weighted variance, gauge fixed to geometric mean 1),
  exposure-normalise, weighted blend in linear camera RGB;
* apply colour matrix (row-vector) and scale, clip to uint8.

Seam measurement on first 120k scan-grid points (adjacent points, dominant
photo changes boundary vs same photo):
| | boundary mean |ΔRGB| | same-photo mean |ΔRGB| | ratio |
|---|---:|---:|---:|
| our blended | 8.47 | 6.17 | **1.37** |
| target E57 | 14.36 | 6.75 | 2.13 |
A ratio near 1 means no visible jump at photo boundaries; our feathering +
gain blend reduces the boundary jump from target's 2.13× to 1.37× on this test.
(Our colours are brighter/offset vs target because global colour/exposure solve
is not exact; the seam ratio is the relevant metric.)

## 4. Thermal variant

Thermal target XML (`blk360:thermal`):
* `frames=10`, `encoding=Lepton T-linear centi-Kelvin`,
  `displayFormula: degC = value/100 - 273.15`, `sceneEmissivity=0.05`,
  `rawLow=36067`, `rawHigh=47296`, `displayLowC=87.52`, `displayHighC=199.81`,
  `pointsColoured=2041169`, `pointsTotal=6476266`, `noIrColour=rgb(96,96,96)`.
* Target point fields identical positions/schema to normal E57; XYZ/I/row/col
  arrays exactly identical to normal target. Only R,G,B differ.
* Target RGB has 138 unique colours: `(96,96,96)` for 4 435 097 points not seen
  by IR (matches `pointsTotal - pointsColoured` exactly), plus 137 palette
  colours for 2 041 169 coloured points. `RGB==RGB` for 69.5% (grey + black).
* Raw thermal frames (10 × 38 400 B) have 228 unique uint16 values overall;
  values inside `[36067, 47296]` are **exactly 137 unique values**, matching the
  137 unique target non-grey colours 1:1. Values `<rawLow` map black (0,0,0),
  `>rawHigh` map white (255,255,220).

Palette: piecewise-linear black → purple → red → orange → yellow → white,
`t = clip((raw - 36067) / (47296 - 36067), 0, 1)`:
knots `[0, 0.18385, 0.26780, 0.49996, 0.75012, 1]`
anchors `[(0,0,0), (58.30,14.27,87.71), (88.02,21.53,115.21),
(199.45,49.69,59.51), (249.58,159.49,29.51), (254.57,254.54,219.49)]`.
Fitted residuals max ≈0.61 level; rounded prediction matches target unique
colours ≈81–93% exactly (max diff 1 level; remainder off-by-one rounding).
This is implemented as `thermal_palette()` + `decode_thermal()`.

Thermal projection: calibration entry camId=4, 160×120, `P[0,0]=1.96523`,
`P[1,1]=2.62030`, `focal_px=157.218`, offsets `ox≈+1.97 px`, `oy≈-2.97 px`,
translation `t=(0.1008,-0.0694,0.0004)` (12 cm offset!). Using a fitted thermal
frame-rotation `Q_THERMAL` (see test script; single-frame fit to raw↔target
palette correlation) the union of all 10 thermal FOVs covers **29.8%** of random
scan points vs target coloured fraction **31.5%** (close; remaining gap is
pose/frame selection). Per-frame raw-vs-target palette correlation up to
0.73–0.86, but exact point colour match with a single projected frame is only
~3–5% because target selects a specific visible IR frame per point (drifts
between frames show as seams, per XML) and small pose/frame-selection errors
shift discretised values; exact selection rule still to pin down (likely
nearest-optical-axis / last-visible frame with z-buffer).

## 5. Library / app additions implemented

`work/agent_colour_lib.py`:
* protobuf wire parser + `parse_dataentry_proto` / `parse_datasequence_proto`
  (scan geometry, photo metadata, camera calibration, vignetting grid, colour
  matrix, device info);
* `inventory_raw(raw_dir)` catalog sorted by entry id;
* `read_e57_points` / `read_e57_xml` wrappers on `work/e57read.py`;
* `decode_jpeg12` (generic ffmpeg rawvideo 12-bit 4-channel) and `decode_thermal`;
* `hdr_merge` for 1:4:16 brackets;
* pose/projection helpers (`camera_pose`, `project_points`), bilinear sampling,
  `vignette_gain`, row-vector colour matrix application;
* thermal palette encode/decode (`THERMAL_KNOTS/ANCHORS`, `thermal_palette`);
* seam-free blending (`blend_point_colours`) + gains solver + `seam_metric`.

`work/agent_colour_test.py` runs the full seq024 verification (catalog, XML
position check, thermal palette/coverage, 28-photo blend/seam test):
```
uv run --with numpy python3 work/agent_colour_test.py
```
Current test output: 84 JPEG + 10 thermal + 1 scan; 28 positions; XML azimuth
error 0; thermal coloured 2 041 169 exact, 137 unique raw/colour match; thermal
FOV union 29.8% vs target 31.5%; blend 120k pts × 28 photos in ~2.6 s; seam
ratio 1.37 (ours) vs 2.13 (target).

## 6. Next steps / library improvement ideas

1. Pin exact fixed frame convention `Q` (the calibration matrices are stored in
   a rotated convention: fitted Q is ~axis cycle; likely one exact signed
   permutation/documented matrix order). Validate with `visiblePoints` counts to
   <1% and with target RGB.
2. Reproduce target's full colour stage: exact HDR merge/exposure scale,
   vignetting orientation (test showed dividing by grid is better at the
   geometry pose), per-position gains solved from overlaps, neutral estimate,
   and clipping order (likely before/after matrix).
3. Add a z-buffer visibility pass (splat nearest depth per pixel at ~0.05°
   point spacing) to reject occluded points before blending; implement
   per-photo gain solving with robust/masked overlap points.
4. Thermal: determine per-point frame selection rule (nearest optical axis /
   z-buffer / first or last frame) and exact thermal Q; use exact 137-entry
   palette LUT (or confirm anchor constants/rounding) for 100% palette match.
5. Performance: ffmpeg decode can be cached as `.npy`/memmap; add CLI
   `catalog`/`export_ply` and point-cloud preview helpers; vectorise proto
   inventory (currently parses 3 307 protos in ~1 s).
