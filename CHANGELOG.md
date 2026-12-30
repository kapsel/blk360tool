# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project uses
[Semantic Versioning](https://semver.org/).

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
- Lens distortion correction: calibrated CamParam distortion model applied by default to colouring/panorama projection (`lens_bend_inverse` / `project_points`), optional `--no-lens-distortion` fallback, and `undistort` CLI/functions (`undistort_image`, `undistort_jpeg12`) for rectified JPEG/PNG photo export.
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
