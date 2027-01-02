# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project uses
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2027-01-02

### Added
- `sequence.panorama`: the finished panorama of a sequence in one call, with or
  without the scan data.  With it, the photos are joined at the distances the
  scanner measured.
- `render_panorama` and `render_thermal_panorama` take a `rotation`, and the
  `panorama` command levels its pictures with the scanner's tilt sensor
  (`--no-level` keeps the scanner's own frame).

### Changed
- The photo panorama (`panorama`, `render_panorama`) finishes its colours like
  point colours: the same automatic white balance, exposure, highlight
  handling and sRGB output.  It used a grey-world white balance and a fixed
  linear scale, which came out dark and, in gardens, pink.  White balance and
  exposure are measured over the full sphere, so size, tiling and cropping do
  not change the colours.
- Panoramas no longer match the photos to each other by default, as in
  `convert_sequence` and `paint_points`; the matching shifted colours without
  making the seams smaller.  `--solve-gains` (`solve_gains=True`) turns it on.
- The `panorama` command merges the exposures of a bracketed scan by default
  (`--no-hdr` uses one exposure).

### Fixed
- Panoramas, photo and thermal, were mirrored: text in them read backwards.
  Columns now run clockwise as seen from above.  `equirect_to_cubemap` and
  `equirect_to_stereographic` expect this direction; their own output is
  unchanged, but a panorama saved by an earlier version must be flipped first.
- The depth grid of a panorama was never cached, and every run left an 8 MB
  file in the cache folder.

## [0.3.0] - 2027-01-02

### Fixed
- Scans of other scanners came out cone-shaped, with ranges several
  centimetres wrong: the mirror zero and the range offsets were constants
  measured on one scan of one scanner.  Both are now computed for every scan
  from constants and measurements stored in the capture
  (`scanner_calibration`, `default_calibration`, `calibrate_scan`).  With
  `geometry="single_offset"` the typical error against the reference exports
  drops from 7 mm to below 0.001 mm.
- Photo colours sat about 20 mrad (about 25 photo pixels, 4 cm at 2 m) away
  from where they belong, in points, panoramas and previews.  The stored camera pose
  was read the wrong way round, the vertical image centre had the wrong
  sign, and for points the lens formula was applied backwards.  The stored
  numbers are now used as they are, with nothing fitted; the photos land
  on the points to about one pixel.  See "Cameras" in
  docs/development/FORMAT.md.
- Thermal colours had the same pose error (up to 9 thermal pixels close to
  the scanner).  Points now fall on the pixel the reference exports use, to
  half a pixel (the exports cut the position to a whole pixel).
- Photos were sampled half a pixel off.
- The cyclic range correction counted from range zero instead of from the raw
  range of the scanner's base, an error of up to 0.7 mm (mirror model only).
- The field-of-view mask ignored a given `beta_c0`.
- The raw depth grid of panoramas ignored the grid size of the scan.

### Added
- Mirror-model geometry, the new default: the mirror angle is read from the
  encoder at every shot, and the stored beam, mirror and axis errors, the
  beam offset (6.64 mm), the cyclic range error and the range drift during the
  scan are corrected.  `--geometry single_offset` (or `geometry=`) gives the
  older geometry with one mirror offset per scan, as in the reference exports.
  A calibration fitted to a target, or a given `beta_c0`, keeps using that.

- Range smoothing: on in `convert_sequence` (`range_smoothing=False` gives the
  ranges as measured), off by default in `convert_raw_capture`,
  `convert_raw_to_e57`, `decode_from_raw` and `convert` (`range_smoothing=True`,
  `--range-smoothing`).  It averages each range with similar neighbours and
  keeps edges, like the newer of the two kinds of export.  Surfaces that a scan
  sees twice then agree better, see docs/development/NOTES.md.  Against that export half of the ranges then agree within 0.09 mm
  (before: 4.7 mm).  It also lets the range offset follow the signal strength;
  `signal_ranges` (`--signal-ranges`, `--no-signal-ranges`) switches that
  separately.  Functions: `range_shifts`, `smooth_ranges`; `decode_payloads`
  takes the result as `range_shift`.  Adds 15 to 20 s per scan.
- `camera_model` and `distort_rays`; `cal["pose_stored"]` holds the stored pose.
- Alignment check (`scan_alignment`): conversion compares the two narrow strips
  that a scan sees twice, at its start and at its end, and warns when they do not
  match, because the scanner no longer matches its calibration or moved during the
  scan.  On by default (`--no-check-alignment`, `check_alignment=False`), takes
  about 1.5 s, leaves the points as they are; details in `report["alignment"]`.
- `convert --correct-alignment` (`correct_alignment=True` in `convert_raw_capture`
  and `convert_sequence`) estimates the mirror tilt behind such a mismatch
  from the scan and removes it.  Refused when the mismatch is small, poorly
  determined, of another kind, or when the photos contradict it.

### Changed
- `parse_datasequence_proto`: `cal["R"]`, `cal["t"]` and `cal["P"]` are now a
  plain `R p + t` camera with `z` forward for the photo as stored, no longer the
  stored matrices.  `Q_EXACT` is `[[0,1,0],[0,0,1],[1,0,0]]` and `camera_pose`
  uses it by default; `project_points` returns positions counted from the
  image edge.  Code that used these values directly must be adapted.
- `PHOTO_FOCAL_SCALE` is 1.0.  The factor 1.05 of 0.2.2 only hid part of the
  error above.
- `mirror_calibrations` mirrors the whole camera; with a mirrored photo it
  gives the same colours as the stored photo with the parsed calibration.
- `convert_raw_capture`, `decode_from_raw`, `auto_fit_calibration` without a
  target, `calibrate --metadata-only` and the raw depth grid of panoramas use
  this calibration.  Target fits start from it.  Reports name the source in
  `beta_c0_method` and `range_b_method`.  Captures without the stored constants
  fall back to the old values, with a warning.  Decoding takes one more pass
  (about 7 s for a full scan).

### Changed
- Photo colours of points are sRGB-encoded and exposed per scan: the
  scene's median luminance is put at `MID_GREY` (0.166) and the sRGB curve
  applied (`OUTPUT = "srgb"`, `encode_output`, `auto_exposure`), as in the
  reference exports.  Before, colours were linear with a fixed scale, which
  made shadows far too dark and left the brightness to the camera's metering.
  `OUTPUT = "linear"` gives the old output (with `scale`).  Shadows and
  mid-tones are noticeably brighter in previews and exports.
- The vignetting grid stored with each photo camera is applied per colour
  channel and at the stored pixel (`VIGNETTING = "calibrated"`); the fitted
  `PHOTO_SHADING` is now a small residual on top of it (every term within
  3%).  The old use is `VIGNETTING = "green"` (with
  `PHOTO_SHADING_GREEN_GRID`).
- Both green planes of the photos are used (`GREEN_PLANES`): 25% less
  green noise.
- The per-column dark offsets stored with each photo camera are removed
  before HDR merging (`column_offsets`, `COLUMN_OFFSETS`).
- `hdr_merge` keeps the brighter frame up to 3000-3600 levels
  (`HDR_SATURATION`, `HDR_SOFT`; was 1600-2400): the sensor stays linear to
  the clip.  Merged photos are in units of the metered exposure (entry field
  7.4).
- The automatic colour-cast correction (`auto_neutral_gains`) is applied
  with a strength that follows how many of the scene's colours lie near the
  estimated grey, instead of being clamped to +-15% around fixed gains.
  `prior`/`limit` still clamp when passed.  Scenes with hardly any grey, such
  as gardens, take the missing part from fixed gains (`NEUTRAL_FALLBACK`);
  they came out pink without it.
- The photo panorama applies the same photo corrections as point colouring
  (`correct_photo`); it used the green vignetting grid only, mirrored.
- Thermal colours span the 2nd..98th percentile of the scan's own thermal
  values (`thermal_range`) instead of the fixed range of one scan, which
  turned most frames of other scenes (and every frame of another scanner)
  black.  The thermal panorama does the same when no range is given.
- The thermal export states the emissivity stored with the frames
  (`scene_emissivity`, entry field 7.13.2) instead of a fixed 0.05.

On the 33 reference scans the photo colours' error against the reference
exports drops from RMSE 50.8 to 10.6 and mean CIEDE2000 from 18.0 to 6.1:
to 23.8 and 8.7 with these changes, the rest with the corrected camera
projection (docs/development/NOTES.md, Jan 1 and 2).

### Fixed
- Scans that were cut short (entry field 1 = 4) are found as scans, so such
  a sequence converts; one that recorded no points raises a clear
  `SequenceError`.  Entries carry `completion_code` and `complete`.
- Capture times are Unix time, not GPS time: the default scan name shows the
  real date (it was ten years early) and `scan_timestamp_unix` is right.  The
  E57 `acquisitionStart`/`End` values are unchanged; `inspect_raw_metadata`
  also returns them as `acquisitionStartUnix`/`acquisitionEndUnix`.
- A file cut short inside a number raises `ValueError`, like any other
  truncated side file.
- A photo that cannot be decoded is skipped with a warning instead of
  failing the colouring of the whole sequence.

### Known issue
- In the one scan we have from a second scanner the two halves of the scan
  disagree sideways: 0 at the horizon, about 50 mrad at 47 degrees below it.
  Its points no longer match its stored calibration, in our export and in
  that of other software alike.  The cause is a mirror that leans by 0.9
  degrees.  Conversion now warns about such scans, and
  `--correct-alignment` removes the error; without that option the points are
  still wrong (by 5 cm in the median, 15 cm for the worst 5%).

### Changed keys
- `parse_datasequence_proto`: the column table is `cal["column_table"]`
  (2592 uint8, one per sensor column); `f6_u16` is gone.
- `parse_dataentry_proto`: `photo["roll_deg"]` and `photo["fade"]` are
  replaced by `unknown_7_7`, `emissivity_code` and `scene_emissivity`; new
  `exposures_per_position`, `metered_exposure`, `exposure_ratio`; scan
  `end_head_angle` (the old name `fov` is kept).

## [0.2.3] - 2026-12-30

### Fixed
- Blown-out lamps and windows no longer come out magenta, green or cyan in
  photo colours.  Pixels the sensor clipped are made neutral before the
  colour matrix (`neutral_clipped`), and colours brighter than white are
  desaturated until they fit instead of being clipped per channel
  (`fit_highlights`), so they keep their hue or turn white.  A soft shoulder
  (`tone_shoulder`, from `TONE_KNEE` = 200) compresses the brightest tones
  instead of cutting them off.
- `hdr_merge` chose the exposure per colour plane, which mixed exposures
  within a pixel and gave purple patches: in the brighter exposure red and
  blue turn non-linear well before the sensor clips.  It now chooses per
  pixel from its brightest plane and fades to the darker exposure between
  1600 and 2400 levels.
- Visible colour seams between neighbouring photos: each photo camera's
  colour shading (up to about 10-15% in red towards the image edges) is now
  removed with a correction fitted from photo overlaps (`PHOTO_SHADING`,
  `photo_shading_gain`).  On scans not used for the fit, the colour mismatch
  between overlapping photos drops from 3.8% to 1.5% (red/green) and from
  2.3% to 1.6% (blue/green).
- The automatic colour-cast correction (`neutral="auto"`,
  `auto_neutral_gains`) made the image pink: it balanced the colours before
  the colour matrix, which does not map grey to grey.  It now makes the
  scene's near-white surfaces grey in the output, starting from the
  brightest quarter and ignoring the brightest and darkest 5%, and stays
  within about 15% (`NEUTRAL_LIMIT`) of the typical correction on our scans
  (`NEUTRAL_PRIOR`).

The highlight handling and the shading correction can be switched off with
the module settings `colour.HIGHLIGHTS` and `colour.SHADING`.  They apply to
photo colouring of points (`paint_points`, `convert_sequence`,
`recolour_scan`, the `colour` and `convert` commands); the `panorama`
command has its own colour path and is unchanged.

### Changed
- The `Portable builds` workflow runs again: the retired `macos-13` and
  `macos-14` runners are replaced by `macos-latest`, and the export smoke test
  writes a template E57 first.

## [0.2.2] - 2026-12-30

### Fixed
- Overlapping photos were placed 1-2.5 degrees apart (ghosted edges and
  doubled objects in previews and photo-coloured exports).  The focal lengths
  stored for the three photo cameras are about 5% too short; the parser now
  multiplies them by `PHOTO_FOCAL_SCALE` (1.05), which cuts the median offset
  between neighbouring photos from 7-12 px to 3-6 px at 2048 px panorama
  width.  The stored matrix stays in `cal["P_stored"]` and
  `parse_datasequence_proto(path, focal_scale=1.0)` gives the old behaviour.
  The thermal camera is not changed.

## [0.2.1] - 2026-12-30

### Fixed
- `recolour_scan` with `neutral="auto"` (`paint_points(auto_neutral=True)`,
  `--auto-neutral`) solved the neutral gains separately for every 300k-point
  chunk, giving each chunk its own colour cast: hard horizontal bands in
  previews and colour shifts between chunks in exports.  The gains are now
  solved once per scan from a random sample.
- Neighbouring cameras disagreed in colour and brightness where their photos
  overlap.  The vignetting grid is no longer mirrored in x
  (`mirror_calibrations` now only copies) and only its green channel is
  applied to all three colour channels; `vignette_gain(per_channel=True)`
  keeps the old per-channel gains.

## [0.2.0] - 2026-12-29

### Added
- `blk360tool.sequence`: per-sequence API for applications — `scan_entry`,
  `convert_sequence` (one decode for both photo and thermal colours),
  `write_e57`, `paint_points` (colour arbitrary points such as a preview
  sphere from the photos alone), `tilt` / `level_rotation`; data problems
  raise `SequenceError`.
- `pipeline.photo_point_colours` / `thermal_point_colours`, and
  `blend=False` (each point from its best photo) for photo colouring.
- In-process 12-bit JPEG decoding with `imagecodecs` (`jpeg` extra); ffmpeg
  remains the fallback (`BLK360TOOL_JPEG_BACKEND=ffmpeg` forces it).
- `metadata.gravity_up` / `pose_quaternion`.

### Fixed
- `convert --thermal` crashed (`colour.THERMAL_RAW_LOW` was missing).
- `project_points` no longer lets rays whose lens-model inverse does not
  converge land inside a photo (spurious colours far outside its frame).

### Changed
- Photo colouring of a full scan is about 6× faster: the lens model is only
  evaluated near each photo's frame and vignetting gains are cached.
- With `imagecodecs` the JPEG disk cache is off by default (decoding is
  faster than reading it back).

## [0.1.0] - 2026-12-22

### Added
- First public package release: `src/blk360tool/` library + `blk360tool` CLI.
- E57 reader/writer with exact BLK360 payload block layout and bitstreams.
  Default XML template is libE57/CloudCompare-compatible (empty Codecs vector,
  `fileOffset=48`, standard cartesian bounds and updated prototype limits).
- Per-page **CRC-32C (Castagnoli)** checksum writing and verification, matching
  the checksum convention expected by strict readers such as
  CloudCompare/libE57 (`ErrorBadChecksum` fixed).
- E57 inspection and verification: header, XML, block layout, field widths,
  point counts, payload round-trip, optional page checksums.
- Raw/target discovery and protobuf side-file parsing (`dataentry_*.proto`,
  `datasequence_*.proto`).
- Raw BLK360 type-9 decoder: variable-length token framing (L2-L6), predictive
  range/intensity state machine, exact timing/angle cell mapping, geometry,
  fixed intensity LUT, standard raw validity/cell emission, and an optional
  standalone-point cleanup filter. RGB is left as an external colour stage.
- Configurable point-cloud filters: finite/bounds, range, intensity,
  zero-intensity, far range-cluster rejection, robust range MAD, voxel radius
  outlier removal, duplicate `(row, col)` policies (`first`, `last`, `mean`,
  `drop_all`).
- RGB photo projection and seam-free blending for BLK360 captures, including
  horizontal mirror alignment, exact calibration-to-scan rotation `Q_EXACT`,
  vignetting gain multiplication, neutral gains, optional HDR bracket merging
  and optional per-photo gain solving.
- Thermal (FLIR Lepton) frame decoding and 137-colour palette projection.
- Seamless equirectangular panorama stitching from all raw RGB photos (`render_panorama` / `blk360tool panorama`), with HDR merge, vignette/white-balance correction, overlap gain matching, dominant-photo seam metric and PNG/JPG/PPM output.
- One-command raw capture conversion (`convert`): decode + filter presets + RGB/thermal colour + raw metadata/IMU/pose XML template + E57 export.
- Per-scan calibration fitting (`fit_scan_calibration`, `calibrate`) for range offsets and elevation/mirror zero offset.
- E57 metadata fidelity from raw side files (`metadata.py`): sensor model/serial/firmware/hardware, acquisition times, IMU tilt/gravity, pose rotation quaternion, `blk360:imu`/`blk360:raw` XML blocks.
- Optional approximate target-like edge/noise filter heuristic and filter presets (`clean`, `strict`, `target-like`).
- Panorama enhancements: scan-depth parallax correction, auto neutral/white balance, feather/top2/dominant blending, tone controls, unsharp mask, 8/16-bit PNG, JPEG/PPM output, latitude crop, HTML interactive viewer, cubemap export, thermal panorama stitching, and batch rendering/contact sheets.
- Point-cloud registration/merge module (`registration.py`): Kabsch rigid fit, voxel-grid ICP, transform helpers, merge/register E57 CLI command.
- Progress reporting for raw decoding.
- Streaming/thread-parallel raw payload decoding (`iter_decode_payload_chunks`, `workers=`), auto-neutral point-cloud colouring, auto calibration discovery (`--auto-calibrate`), compact format spec (`docs/development/FORMAT.md`) and raw benchmark script.
- Bundled NumPy-only MLP target-like hole filter surrogate (`target_filter.py`, 90-feature full/point-only models) integrated into `apply_target_filter` / `convert --preset target-like` (scan1771 F1 0.84; held-out scan3115 F1 0.75).
- Multi-scan E57 support: `write_e57_scans`/`write_points_e57_scans`, `read_e57_scans`, per-scan `read_points(scan_index=)`, `iter_read_points`/`sample_points`, per-scan `inspect_e57`, and automatic multi-scan expansion in merge/ICP/global registration. Streaming merge (`merge_point_clouds_streaming`) and streaming PLY/html3d export avoid full-cloud loading.
- JPEG decode cache (`jpeg_*.npz` under cache dir, `--no-jpeg-cache`, `cache --clean`), target-assisted iterative calibration refinement (`refine_scan_calibration`, `calibrate --refine/--scan-index/--multi`, `fit_calibration_multiscan`), and photometric tuning (`fit_photometric_profile*`, `--tune-photometric`, `--photometric-profile/--photometric-out`, colour grade flags on `colour`/`convert`).
- Major tooling pass: full `blk360:imu` fit/stations/rawSamples and colour/thermal E57 extensions; atomic outputs; streaming E57 reader/writer (`iter_read_points`, `write_points_e57_stream`); config/env defaults, `--quiet`/`--log-file`, default output names; parameterized raw scan grid; calibration JSON loading/caching; MLP threshold/score export/evaluation/training script; occlusion z-buffer option; 16-bit/developed undistort output; batch convert/panorama/undistort modes with resume/dry-run; cache command; html3d viewer; demo script; provenance/benchmark docs and extra tests.
- Lens distortion correction: calibrated distortion model applied by default to colouring/panorama projection (`lens_bend_inverse` / `project_points`), optional `--no-lens-distortion` fallback, and `undistort` CLI/functions (`undistort_image`, `undistort_jpeg12`) for rectified JPEG/PNG photo export.
- Sane CLI defaults: `filter`/`convert` default to `clean` preset (plus new `none` preset), `convert` auto-calibrates and auto-colours when possible, `colour`/`convert` default overlap gains + auto-neutral, `panorama` defaults auto-neutral, `inspect` verifies checksums by default, `undistort` defaults auto-scale, and BooleanOptionalAction flags expose `--no-*` opt-outs.
- Named `range` filter preset keeping points in the inclusive 0.6–60 m scanner range window.
- Module split: image I/O and tone helpers moved to `image_io.py`, panorama stitching/depth grids to `panorama.py` (re-exported by `colour.py`), stats/filters to `filters.py` (re-exported by `core.py`), and CLI handlers to `commands.py` (re-exported by `cli.py`); added `proto.py`, `tools.py`, `registration_global.py` layout and dedicated tests for batched JPEG decode, vectorised CRC-32C/checksum mismatch handling and registration prescreen.
- Performance/correctness pass: batched ffmpeg concat JPEG decoding, vectorised NumPy page CRC-32C (`crc32c_pages`, ~0.56 s for 150 MB), chunked E57 page placement, process-pool raw workers, vectorised PNG filters, bounds-safe isolated filter, CLI preset overrides, lean raw decode with optional model/state arrays.
- Registration intrinsic-volume/descriptor-histogram candidate prescreen (`prescreened_pairs` report) plus gravity-assisted rotation hypotheses and isolated-cloud diagnostics.
 chunked E57 page placement, stdout-pipe parallel JPEG decoding, process-pool raw workers, vectorised PNG filters, shared `proto.py`/`tools.py`, bounds-safe isolated filter, CLI preset overrides, lean raw decode with optional model/state arrays.
- Panorama tiled/banded rendering (with exact parity to full render), spherical depth-grid cache/`build_panorama_depth_grid_from_e57`, thermal per-frame overlap gain/offset radiometric correction, and calibration group diagnostics/warnings.
- Target-like filter surrogate upgraded with range/intensity edge rules and `S=255` invalid-state pocket rule (precision ~0.999 alone; F1 ~0.705 with grid features on scan 1771).
- Registration gravity-assisted rotation hypotheses (`gravity_ups`), candidate/isolated-cloud summaries and warnings.
- Portable PyInstaller one-folder packaging (`packaging/`), ffmpeg bundle/PATH resolution, multi-OS portable CI workflow, and expanded deterministic tests (62 offline tests + 8 local integration tests).
- E57 scan naming controls (`--name` / `write_points_e57(scan_name=...)`, filename-stem default, metadata names with sequence/scan/acquisition timestamp).
- Automatic raw-metadata calibration estimator (`auto_calibration.py`, `calibrate --metadata-only`, `--auto-calibrate` fallback) and global multi-scan overlap graph / pose graph / loop-closure registration (`--global`).
- Panorama multiband blending, tone mapping (`reinhard`/`filmic`), edge-aware denoise and stereographic reprojection.
- PLY export (binary and ASCII), point-cloud statistics, comparison helpers,
  and batch/export/e2e CLI commands.
- Synthetic point-cloud generator, minimal built-in E57 XML template, offline
  pytest suite, and GitHub Actions CI (Linux + macOS).

### Known limitations
- Some target E57 cells are removed by an additional target-side edge/noise
  filter not encoded in raw type-9 fields; raw decoding therefore has extra
  valid cells unless that external filter is reproduced. Raw streams contain
  no RGB, so colour/thermal projection remains a separate stage.
- Thermal projection is approximate (pose/frame selection fitted), so exact
  per-point thermal colours are not guaranteed.
- Rendered RGB differs from vendor software in global brightness/grade; the
  geometric alignment and seam blending are the verified properties.
