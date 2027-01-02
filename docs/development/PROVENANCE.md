# Provenance and clean-room policy

`blk360tool` is developed as a clean-room, black-box implementation using only:

- bytes in the local `raw/` capture side files and E57 payloads in `target/`
- public standards (ASTM E2807 / E57, protobuf wire format, PNG/JPEG, CRC-32C)
- generic libraries (NumPy, stdlib, optional imagecodecs / ffmpeg)

Constants, calibration models, filter features and tests are derived from
those inputs. No source code, generated bindings, decoded shader code or
vendor SDK/firmware material from Leica or other projects is copied into this
repository. Any future SDK-derived functionality requires a fresh clean-room
specification/implementation process and must not reuse this repository's
reverse-engineered material.

## Scanner calibration (2027-01-01)

Below, scanner A is the one behind the 33 reference files and scanner B the one
behind scan 4504.

`scanner_calibration.py` and the "Scanner calibration" section of FORMAT.md
were derived by a separate agent (Claude) in an isolated copy of this
repository at release 0.2.3.  It worked only from this repository, 34 raw
captures of two scanners, 33 reference E57 files of the first scanner, one
export of the second scanner made by other software, and per-scan fits made
with the released `fit_scan_calibration`.  It did not read an
implementation from outside this work, search the web, or see a vendor
document or schema.  A dated log of every step, including dead ends, was kept
during the work.

A second agent studied the scatter of the mirror zero under the same rules, in
a separate folder.  Both found the mirror-zero formula independently.  After
that the first agent was told to read the study (log and scripts) and build on
it.  From the study come: that the export of scanner B keeps single shots and
follows the local mirror speed with delay 230748, its first-harmonic beam tilt
(`m1`, `m2`), and the 6.64 mm beam offset.  The first agent checked these with
its own code and added the reflection model (mirror angle, axis tilt, path
before the mirror), the cyclic range tables, the range drift, and the tests on
raw data of scanner A.

Remarks about the subject that were in its context beforehand, verbatim:

- From the task description: "the calibration 'is included in protobuf
  fields'" (quoted there as a known remark that names no field, value or
  formula), and that the record types 6, 7 and 8 were mostly unexplored.
- From an automatically loaded list of note titles: "Clean-room scanner
  calibration — decode type-7 record black-box; no vendor descriptions".
  The note itself was not opened.  NOTES.md already called record 7
  "calibration proto" at that point.

Each element was found from data: the base target by looking at what the
beam hits outside the field of view; the averaging window by a free search,
which gave 4.38318 and 4.683185 rad, that is 2 pi - 1.9 and 2 pi - 1.6; the
unit of the mode steps from the ratio of measured to stored steps (0.4682 m,
2048 range ticks); the clock delay from the correlation of the fitted mirror
zeros with mirror speed; the kind of average by comparing several.  Names of
fields and quantities are our own.

## Camera model (2027-01-02)

The "Cameras" section of FORMAT.md and the camera code in `colour.py`
(`camera_model`, `distort_rays`, `project_points`, `mirror_calibrations`) were
derived by a separate agent (Claude) in an isolated copy of this repository.  It
worked only from that copy, the raw captures of scanner A with their
33 pairs of reference E57 files, and one scan of scanner B with an export
made by other software.  It did not read an implementation from
outside this work, search the web, or see a vendor document or schema.  A dated
log of every step, including dead ends, was kept during the work.

Remarks about the scanner that were in its context beforehand, verbatim:

- From the task description: the calibration "is included in protobuf fields"
  (quoted there as a known remark that names no message, field, number, layout,
  unit, value or formula).
- From an automatically loaded list of note titles: "Clean-room scanner
  calibration — decode type-7 record black-box; no vendor descriptions" and
  "Lumen360 test data — corpus + second-scanner scan locations".  The
  notes were not opened.  FORMAT.md already described the type-7 record.
- From the instructions of the lumen360 project: "in the reference set sequence
  1 is HDR, 14 single exposure", and the rule that nothing derived from the
  Leica SDK, firmware or vendor source may be used.
- From lumen360's commit titles: "Release 0.2.3: HDR previews and exports, clean
  highlights and colours", "Release 0.2.2: stitched photos line up", "Release
  0.2.1: no colour bands in previews and exports".

Which fields hold the camera matrices, lens numbers and vignetting grid was known
from this repository.  How to read them was found from data: every
combination of signs, sides and lens direction was projected with the stored
numbers and compared with the reference colours, then with the laser
intensity of the raw points, which does not depend on any reference.  No number
was fitted.  The same reading was then checked on the second scanner and on the
thermal camera.  Names are our own.

## Alignment of the two halves of a scan (2027-01-02)

`scan_alignment.py`, its tests, the FORMAT.md paragraph "Agreement of the two
halves, tilted mirror" and the NOTES.md section "a scan that no longer matches
its calibration" were written by a separate agent (Claude) in an isolated copy
of this repository.  It worked from that copy, the raw captures of scanner
A, the raw capture of scan 4504 of scanner B, and the logs and
scripts of the calibration, scatter and photo studies described above.  It did
not use an export or reference file (only the existing tests compare with them), read an implementation from outside
this work, search the web, or see a vendor document or schema.  A dated log of every
step, including dead ends, was kept during the work.

Remarks about the scanner that were in its context beforehand, verbatim:

- From the task description: the calibration "is included in protobuf fields"
  (quoted there as a known remark that names no message, field, number, layout,
  unit, value or formula).  Not used: nothing new was read from a field.
- From an automatically loaded list of note titles: "Clean-room scanner
  calibration — decode type-7 record black-box; no vendor descriptions" and
  "Lumen360 test data — corpus + second-scanner scan locations".  The
  notes were not opened.  FORMAT.md already described the type-7 record.
- From the instructions of the lumen360 project: "Lumen360: PySide6 desktop app
  for the BLK360 G1.", "in the reference set sequence 1 is HDR, 14 single
  exposure", "Lumen360 only reads from the scanner (anonymous FTP)", and the rule
  that nothing derived from the Leica SDK, firmware or vendor source may be used.
- From lumen360's commit titles: "Release 0.2.3: HDR previews and exports, clean
  highlights and colours", "Release 0.2.2: stitched photos line up", "Release
  0.2.1: no colour bands in previews and exports".

That the two halves of scan 4504 disagree, and that two fitted mirror angles
and one photo azimuth (-17.9, +15.4, -3.3 mrad) reduce it, was known from the
photo study (NOTES.md, Jan 2).  New, and found from the data: what the laser strips can
and cannot show (from the geometry already in FORMAT.md), the measurement of
the strips, that one number explains both angles, the comparison with other
causes, and all limits, which come from the scans of scanner A.  No number is
stored in the code as a property of a scanner: each scan is measured.  Names
are our own.

## Range processing (2027-01-02)

`range_smoothing.py`, the phase of the cyclic range table (`cyclic_origin`) and the
section "Range processing of the newer export" of FORMAT.md were derived by a
separate agent (Claude) in an isolated copy of this repository.  It worked only
from that copy, the logs and scripts of the earlier clean studies, the raw
captures of scanner A (33 scans) and one scan of scanner B with an
export made by other software.  It did not read an implementation from outside this work, search
the web, or see a vendor document or schema.  A dated log of every step,
including dead ends, was kept during the work.

One slip against its reading rules: it wrote the output of one of its own
scripts to its session's temporary folder and read that file back, although the folder
was not on its list.  It listed and opened nothing else there, and the log
says so.

Remarks about the scanner that were in its context beforehand, verbatim:

- From the task description: the calibration "is included in protobuf fields"
  (quoted there as a known remark that names no message, field, number, layout,
  unit, value or formula).  The description also gave the earlier findings of
  this repository: smoothing weights of about 0.27 and 0.07, and a
  signal-strength term of about +2 to -4 mm.
- From an automatically loaded list of note titles: "Clean-room scanner
  calibration — decode type-7 record black-box; no vendor descriptions" and
  "Lumen360 test data — corpus + second-scanner scan locations".  The
  notes were not opened.  FORMAT.md already described the type-7 record.
- From the instructions of the lumen360 project: "in the reference set sequence
  1 is HDR, 14 single exposure", "There is no control protocol", and the rule that
  nothing derived from the Leica SDK, firmware or vendor source may be used.
- From lumen360's commit titles: "Release 0.2.3: HDR previews and exports, clean
  highlights and colours", "Release 0.2.2: stitched photos line up", "Release
  0.2.1: no colour bands in previews and exports", "Lock blk360tool v0.2.3 at
  its rewritten commit".

The rule was found by pairing every exported point with its raw shot and
explaining the difference in range: first shots without neighbours, then the scanner's
own base by signal strength, then the weights of the neighbours.  Its
constants are measured on that one export.  Names are our own.

## Other components

The bundled target-like MLP model (`target_filter.py`,
`_target_filter_model_data.py`) is trained on raw/target cell labels and uses
only the feature formulas in that module at inference time; model metadata
and thresholds are recorded in reports. Raw/target data itself is never
committed (see `.gitignore`).

Third-party dependencies are generic open-source libraries; retain their
licence notices in distributions (notably ffmpeg, or imagecodecs and the
libjpeg-turbo it bundles, if distributed).

The photo and thermal colour conclusions of 2027-01-01 (column table,
vignetting orientation, sRGB output, neutral strength, thermal range; see
NOTES.md) were derived from the raw photos and thermal frames, the camera
calibration bytes in `datasequence_*.proto`, and the reference E57 exports
(their RGB values and XML `colour`/`thermal` blocks) of scanners A and
B, with generic camera-pipeline knowledge (Bayer sensors, flat-field
correction, the sRGB transfer curve from IEC 61966-2-1, CIEDE2000).

The fallback for scenes without grey (2027-01-02, `NEUTRAL_FALLBACK`) comes from
the reference exports and from gains this repository already had.

The session that coordinated the work merged it here.  It edited
`metadata.py`, `proto.py`, `correct_photo` in `colour.py` (moved, not changed), the
field notes of `proto_inventory.py` and `PROTO_COVERAGE.md`, joined the alignment and
smoothing options in `pipeline.py`, `sequence.py`, `cli.py` and `commands.py`, and switched
smoothing on in `convert_sequence` after the repeatability test in NOTES.md.  Its
statements about calibration fields are limited to what FORMAT.md establishes.
