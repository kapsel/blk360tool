# blk360tool

A free, open-source Python library and command-line tool for working with
**E57 point clouds** and **BLK360 captures**:

- read and write E57 files with exact block/bitstream layout
- verify E57 integrity, including per-page CRC-32C checksums
- decode raw BLK360 type-9 captures, fit per-scan calibration, filter and export E57
- filter invalid, noisy, far-reflection, and duplicate points
- project RGB photos onto scans with seam-free blending
- stitch RGB or thermal panoramas (feather/top2/dominant/multiband), tiled rendering, depth-grid caching, thermal frame radiometric matching, cubemap/stereographic/HTML
- project FLIR Lepton thermal frames with a fitted colour palette
- register/merge scans with pairwise/global ICP
- export PLY for point-cloud viewers
- inspect, compare, and batch-process scans

> **Status: v0.1.0 alpha.** The E57, filter, colour, thermal, and raw
> type-9 point-stream decoder tooling is usable and tested. See
> [Limitations](#limitations) for target-side filtering/colour caveats.

## Installation

Requires Python 3.10+ and NumPy.

```sh
pip install "blk360tool[jpeg] @ git+https://github.com/kapsel/blk360tool"
```

From a checkout:

```sh
pip install -e ".[dev]"
# or, with uv:
uv pip install -e ".[dev]"
```

Decoding the 12-bit RGB JPEG captures (for `colour`, `align`, panoramas and
`convert`'s auto-colour) needs either the `jpeg` extra (`pip install
"blk360tool[jpeg]"`, in-process via `imagecodecs`, preferred) or `ffmpeg` on
`PATH`. The two agree to within one 12-bit level; set
`BLK360TOOL_JPEG_BACKEND=ffmpeg` to force ffmpeg.

## Portable binary

PyInstaller one-folder bundles for macOS (Intel/arm64), Linux and Windows are
built by `packaging/build.py` and the `Portable builds` GitHub Actions workflow;
optional `ffmpeg` can be bundled with `--ffmpeg`. See `packaging/README.md`.

## Module layout

- `blk360tool.core` / `filters.py` — E57 inspection, comparison and point-cloud stats/filters
- `blk360tool.colour` / `image_io.py` / `panorama.py` — photo projection, PNG/tone helpers, panorama stitching and depth grids
- `blk360tool.raw` / `scanner_calibration.py` / `target_filter.py` — type-9 decoder, calibration from the capture itself and approximate target-hole surrogate (`auto_calibration.py` is the older metadata model)
- `blk360tool.scan_alignment` — do the two halves of a scan agree; correction for a tilted mirror
- `blk360tool.registration` / `registration_global.py` — pairwise ICP and global overlap/pose-graph registration
- `blk360tool.cli` / `commands.py` — parser/entry point and command implementations (re-exported for compatibility)
- `blk360tool.proto`, `tools.py`, `metadata.py`, `pano_extras.py`, `e57read.py`, `e57write.py`

## Quick start (CLI)

```sh
# Verify one E57 file (header, XML, blocks, points, payload round-trip,
# and strict page checksums as checked by CloudCompare/libE57)
blk360tool inspect scan.e57 --roundtrip --checksums

# Point-cloud statistics
blk360tool stats scan.e57 --json

# Filter invalid/far/noise/duplicate points and write a new E57
# (default preset: clean; use --preset none to skip filtering)
blk360tool filter scan.e57 --out scan_clean.e57

# Keep only points between 0.6 m and 60 m (inclusive near/far cutoff)
blk360tool filter scan.e57 --preset range --out scan_0.6-60m.e57

# Recolour a scan from raw RGB photos (seam-free blend)
blk360tool colour scan.e57 --raw-dir raw --out scan_coloured.e57

# Thermal colouring from Lepton frames
blk360tool thermal scan.e57 --raw-dir raw --out scan_thermal.e57

# One-command raw capture -> E57 (decode + clean filter + auto calibration
# + metadata; auto-colours when ffmpeg and RGB photos are available)
blk360tool convert raw/dataentry_1771.bin --out out/scan1771.e57

# Undistort raw RGB JPEG photos (grid rectification; JPEG or PNG output)
blk360tool undistort --seq 24 --raw-dir raw --out-dir out/undistorted --format jpg

# Colour/panorama projection applies calibrated lens distortion by default;
# pass --no-lens-distortion for the legacy pinhole model.

# Fit per-scan range/elevation calibration
blk360tool calibrate --scan 1771 --target target/blk360_seq024_scan1771.e57

# Merge scans (pairwise ICP, or global overlap graph + pose graph + loop closure)
blk360tool merge a.e57 b.e57 --out merged.e57 --icp
blk360tool merge scan*.e57 --out merged.e57 --global

# Stitch all raw RGB photos into a seamless equirectangular panorama
blk360tool panorama --seq 24 --raw-dir raw --out panorama.png --width 4096 --height 2048

# Export PLY for a viewer (binary by default; add --ascii for ASCII)
blk360tool ply scan.e57 --out scan.ply

# Measure photo<->scan alignment correlation against a reference E57
blk360tool align scan.e57 --raw-dir raw
```

Run `blk360tool --help` or `blk360tool <command> --help` for all options.

### Configuration and environment

CLI defaults can be configured through a JSON config file (`BLK360TOOL_CONFIG`,
`~/.config/blk360tool/config.json`, or `~/.blk360tool.json`) with keys
`raw_dir`, `target_dir`, `cache_dir`; environment variables
`BLK360TOOL_RAW_DIR`, `BLK360TOOL_TARGET_DIR`, `BLK360TOOL_CACHE_DIR` override
the config. Global `--quiet` and `--log-file PATH` suppress or record stdout.
Commands whose output path is omitted derive sensible names from the input or
scan (`blk360_seqNNN_scanMMMM.e57`, `_coloured.e57`, `.ply`, etc.).

### Streaming, atomic I/O and multi-scan

- `write_e57`/`write_points_e57`/`write_points_e57_scans` write atomically via
  a temp file and replace; PLY/PNG/JPEG/JSON outputs do the same.
- `iter_read_points` / `read_points_stream` / `iter_e57_points` read E57 blocks
  in chunks and accept `scan_index=`; `write_points_e57_stream` writes chunked
  point sources without holding the whole cloud in memory.
- **Multi-scan E57:** `write_points_e57_scans(path, [pts1, pts2, ...])` emits
  one `data3D` scan section per point set; `list_scans(path)` returns per-scan
  metadata/offsets, `read_points(path, scan_index=i)`/`read_e57_scans(path)`/
  `sample_points(path, max_points=...)` read individual scans, and
  `inspect_e57()` validates every scan. `merge`/`--icp`/`--global` expand
  multi-scan E57 inputs into separate clouds automatically.
- `merge` writes block-by-block through `merge_point_clouds_streaming` when
  `--out` is given (`--no-stream` opts out); `ply` and `html3d` also stream
  (multi-scan `ply` accepts `--scan-index`).
- Decoded 12-bit JPEG planes are cached under `BLK360TOOL_CACHE_DIR` (or temp
  cache) keyed by path/size/mtime; `--no-jpeg-cache` or
  `BLK360TOOL_DISABLE_JPEG_CACHE=1` disables it. `cache` inspects or cleans
  cached depth-grid, calibration and decoded-JPEG files (`cache --clean`).

### Sane defaults

- `filter` / `convert`: preset **clean** (duplicates/intensity/far-cluster cleanup); use `--preset none` to skip.
- `convert`: auto-calibration on (matching target fit if present, else the scan's own stored calibration), auto-colour on when ffmpeg and RGB photos exist, auto-neutral on, overlap gain solving on, metadata on, lens distortion on. Use `--no-colour`, `--no-auto-calibrate`, `--no-auto-neutral`, `--no-solve-gains`, `--no-metadata`, `--no-lens-distortion` to opt out.
- `colour`: overlap gain solving, auto-neutral and lens distortion on by default.
- `panorama`: 4096×2048, feather blending, auto-neutral, automatic exposure with sRGB output as for point colours, scan-depth parallax, lens distortion, thermal radiometric matching and tiled rendering (auto for large images) on by default. HDR merging of bracketed scans and levelling with the tilt sensor are on too; `--no-hdr`, `--no-level` to opt out. `--solve-gains` also matches the photos to each other.
- `inspect`: page CRC-32C checksum verification on by default (`--no-checksums` to skip).
- `undistort`: JPG output and full-FOV auto-scale on by default; `--format png` or `--no-auto-scale` for alternatives.
- `ply`: binary little-endian PLY by default; `--ascii` for text.

### Commands

| Command | Purpose |
|---|---|
| `discover` | map target E57s to raw `dataentry_*.bin` captures |
| `inspect` | verify one E57 (header, XML, blocks, points, round-trip, checksums) |
| `verify-all` | verify many E57s, optionally payload/full round-trip |
| `stats` | range, intensity, duplicate, grid and range-cluster statistics |
| `filter` | configurable point-cloud filters + presets (`range` 0.6–60 m / `clean` / `strict` / `target-like`); optionally write E57 |
| `export` | decode source (`target`, `raw`, `synthetic`, `oracle`, `npz`) → E57 |
| `e2e` | export + compare against a target E57 |
| `compare` | compare produced E57 against target E57 |
| `roundtrip` | read → write → read-back round-trip check |
| `batch` | batch runner over scans |
| `colour` | RGB photo projection with seam-free blending |
| `convert` | one-command raw decode → filter → colour → metadata E57 |
| `calibrate` | fit/refine per-scan range offsets and elevation calibration (`--refine` default on, `--scan-index` for multi-scan targets, `--multi` to fit all raw/target pairs) |
| `thermal` | Lepton thermal frame projection and palette colouring |
| `panorama` | Seamless equirectangular panorama from RGB photos (or thermal frames); tone/blend/HTML/cubemap/batch options |
| `align` | photo↔scan alignment correlation metric |
| `merge` | merge E57 scans (streaming, multi-scan aware) with pairwise `--icp` or global `--global` pose-graph registration |
| `undistort` | rectify raw sequence RGB JPEG photos to PNG/JPEG using calibrated lens distortion |
| `html3d` | export an E57 to a self-contained 3D HTML canvas viewer |
| `cache` | inspect or clean cached depth grids/calibrations/decoded JPEGs |
| `ply` | streaming E57 → PLY export (`--scan-index`, `--limit`, `--ascii`) |

## Python library

```python
import blk360tool as b

# Read / inspect / write
pts = b.read_points("scan.e57")
report = b.inspect_e57("scan.e57", roundtrip=True, checksums=True)
assert report["ok"]

clean, filter_report = b.apply_filters(
    pts,
    b.default_filter_config(
        range_min=0.01,
        range_max=7.51,
        drop_zero_intensity=True,
        far_cluster_gap=0.5,
        duplicate_policy="first",
    ),
)
b.write_points_e57("scan_clean.e57", clean)  # built-in XML template if none given
```

Public API highlights:

- **E57 I/O / integrity:** `read_points`, `write_e57`, `write_points_e57`,
  `write_points_e57_scans`, `write_points_e57_stream`, `read_e57_scans`,
  `list_scans`, `iter_read_points`, `read_points_stream`, `sample_points`,
  `inspect_e57`, `verify_page_checksums`, `crc32c`, `roundtrip_e57`,
  `default_xml_template`
- **Format helpers:** `clean_xml`, `clean_payload`, `parse_xml`, `read_header`,
  `xml_summary`, `xml_semantic_diff`
- **Discovery / raw containers:** `discover_pairs`, `parse_dataentry_proto`,
  `parse_datasequence_proto`, `inventory_raw`, `walk`, `type9_payloads`,
  `encoder_entries`
- **Processing:** `point_stats`, `default_filter_config`, `apply_filters`,
  `apply_duplicate_policy`, `synthetic_points`, `compare_points`,
  `compare_e57`
- **Raw pipeline:** `decode_payloads`, `iter_decode_payload_chunks`, `fit_scan_calibration`, `refine_scan_calibration`, `fit_calibration_from_files`, `fit_calibration_multiscan`, `default_calibration`, `calibrate_scan`, `calibrate_from_raw_metadata`, `convert_raw_to_e57`, `build_e57_template`, `auto_fit_calibration`
- **Registration / merge:** `icp_register`, `global_register_scans`, `merge_point_clouds`, `merge_point_clouds_streaming`, `merge_scans_global`, `register_and_merge_e57`
- **Colour / thermal:** `recolour_points`, `recolour_scan`, `render_panorama`, `render_thermal_panorama`, `equirect_to_cubemap`, `equirect_to_stereographic`, `write_panorama_html`, `thermal_colours`, `lens_bend`, `lens_bend_inverse`, `undistort_image`, `undistort_jpeg12`,
  `alignment_correlation`, `blend_point_colours`, `seam_metric`,
  `seam_metric_grid`, `apply_photometric_profile`, `fit_photometric_profile`,
  `fit_photometric_profile_to_target`, `vignette_gain`, `thermal_palette`,
  `project_points`, `camera_pose`

The package also exposes `python -m blk360tool`.

### Sequence-level API

`blk360tool.sequence` works per sequence (one press of the button), for
applications that list, preview and export whole captures:

```python
from blk360tool import sequence as sq

cap = sq.convert_sequence("raw", 14, colour=True, thermal=True,
                          auto_neutral=True, range_max=45.0, log=print)
sq.write_e57(cap, "out/seq14.e57", name="Kitchen")
sq.write_e57(cap, "out/seq14_thermal.e57", thermal=True)

# Colour arbitrary scanner-frame points from the photos only (no scan data),
# e.g. a sphere for an equirectangular preview, levelled with the IMU tilt.
R = sq.level_rotation("raw", 14)           # scanner -> level frame, or None
rgb, covered = sq.paint_points("raw", 14, sphere_xyz @ R)
# the finished panorama; also works before the scan itself is downloaded
picture, covered = sq.panorama("raw", 14, width=4096)
```

The scan is decoded once for both colourings.  `blend=False` takes each
point's colour from its best photo instead of blending; `range_min` /
`range_max` override the `clean` filter preset.  Missing data raises
`sequence.SequenceError`.

## E57 format notes

The BLK360 E57 files are 1024-byte paged files. Every page ends with a
**big-endian CRC-32C (Castagnoli)** checksum over the first 1020 bytes of the
page (page 0 includes the 64-byte header). `pye57` ignores these bytes, but
strict readers such as CloudCompare/libE57 reject files with zero or wrong
checksums. `blk360tool` writes and verifies them automatically.

Payload blocks hold 2250 points with 9 fields: `X, Y, Z, intensity` (float32),
`R, G, B` (uint8), and continuous LSB-first bitstreams for `row` and `col`.
The writer updates XML `recordCount`, `rowMaximum`/`columnMaximum`, and
`cartesianBounds`.

## Metadata, IMU and extensions

`convert` writes full scan metadata from raw side files. `blk360:imu` includes
tilt/gravity, a station-mean gravity/bias fit, 8 station summaries and all raw
50 Hz samples; `blk360:colour` and `blk360:thermal` are written when colour or
thermal processing runs. `inspect_raw_metadata()` also exposes `imu_quality`
metrics (gyro mean/std, accelerometer/magnetometer statistics, motion flag).

Calibration can be loaded from a JSON file with `--calibration FILE` on
`convert`, and is cached under `BLK360TOOL_CACHE_DIR` keyed by source mtimes
and sizes. `calibrate`/`fit_calibration_from_files(..., refine=True)` apply
target-assisted iterative refinement: cells are rematched to the target, range
outliers are rejected using per-group robust MAD centering, and `range_a`,
the six `range_b` offsets and `beta_c0` are re-solved with before/after
diagnostics. `calibrate --multi` / `fit_calibration_multiscan` fits and
aggregates a bundle over many raw/target pairs, and `--scan-index` selects a
scan inside a multi-scan target E57. `--target-threshold` and
`--target-score-out FILE.npz` expose the MLP target-like filter threshold and
per-cell scores; `evaluate_target_filter` and `scripts/train_target_filter.py`
support held-out validation/training.

Photometric tuning: `fit_photometric_profile`/`fit_photometric_profile_to_target`
fit an optional gamma plus a 3×3 affine RGB colour matrix and per-channel
offset against a target E57 (matched by row/col cells) and report before/after
RMSE. `--tune-photometric` on `colour`/`convert` fits and applies it,
`--photometric-profile FILE` applies a stored profile, and
`--photometric-out FILE` saves the fitted profile. `--gamma`, `--contrast`,
`--saturation`, `--brightness`, `--tone-map` and `--tone-exposure` provide
manual colour grading on the same commands.

`--occlusion` enables a per-photo z-buffer visibility test during point
colouring. `undistort --format png` writes 16-bit RGB PNG; `--develop` applies
white balance/colour matrix before output.

`filter`/`convert` support `--preset range|clean|strict|target-like|none`.
`batch` supports `convert`, `panorama`, `undistort` modes with `--resume`,
`--force` and `--dry-run`. `html3d` writes a self-contained canvas point-cloud
viewer for any E57.

## Filters

Stages run in this fixed order, and each stage reports input/output/removed
counts:

1. **Validity/bounds** — finite values and optional `row`/`col` bounds.
2. **Range** — keep `range_min ≤ r ≤ range_max` (metres).
3. **Intensity** — optional min/max and drop-zero.
4. **Far range clusters** — split sorted ranges at gaps larger than
   `far_cluster_gap` and keep the cluster containing the median range.
5. **Range MAD** — robust `|r − median| ≤ k · 1.4826 · MAD` outlier rejection.
6. **Voxel radius outlier removal** — keep points with at least
   `voxel_min_neighbors` neighbours within `voxel_radius`.
7. **Duplicates** — `(row, col)` cell policy: `none`, `first`, `last`, `mean`,
   or `drop_all`.

Only `require_finite=True` is enabled by default.

## Colour alignment and seams

- The stored camera calibration is used as it is, without fitted numbers: the
  pose is the camera's axes and position in the turning head, the lens
  formula goes from the ray to the image.  `parse_datasequence_proto` turns
  it into the usual `R p + t` with `z` forward (`camera_model`); the stored
  matrices stay in `pose_stored` and `P_stored`.  On the 11 scans of
  one scanner where this was measured, the photos then land on the points to about
  one pixel.
- RGB JPEGs are stored mirrored in x, and the calibration describes them that
  way.  By default photo and calibration are mirrored together
  (`mirror_calibrations`); using both as stored gives the same colours.  The
  vignetting grid is always in the stored pixels' orientation.
- Image positions count from the image edge: pixel `i` covers `i` to `i + 1`.
- Head → scan rotation is the exact axis permutation
  `Q_EXACT = [[0,1,0],[0,0,1],[1,0,0]]` (old fitted `Q_FIT` via `--q-fit`).
- Vignetting grid values are **correction gains** (multiply, not divide):
  ~1 in the centre and >1 at corners. Only the green grid is applied, to all
  three channels (`vignette_gain(..., per_channel=True)` for the old
  behaviour).
- Neutral gains from the target XML (`0.8601, 1.0, 1.0242`) are applied before
  the colour matrix; default scale is `0.16`.
- Photos are blended in linear camera RGB with angular falloff and smooth
  border feathering. Per-photo gain solving is opt-in (`--solve-gains`) and
  solves each overlap connected component independently.
- `seam_metric_grid` measures adjacent same-row columns and compares
  dominant-photo boundaries with same-photo pairs. On the verified test scan
  the boundary delta is lower than the same-photo delta (ratio ≈ 0.66), i.e.
  no visible seam.

## Thermal

Lepton frames are 160×120 uint16 values mapped through a fitted 137-colour
palette anchored to the vendor thermal palette (black–purple–red–orange–
yellow–white); points not seen by any thermal frame use `(96, 96, 96)`.

## Documentation

- [`docs/development/FORMAT.md`](docs/development/FORMAT.md) — concise raw
  type-9 → E57 format and decoder specification.
- [`docs/development/target_filter_note.md`](docs/development/target_filter_note.md)
  — residual target-side filter findings.
- `benchmarks/benchmark_raw.py` — quick raw decode timing/accuracy benchmark.

## Limitations

- **Raw type-9 decoder validity vs target-side filter.** `raw.decode_payloads`
  decodes the type-9 stream exactly for geometry, intensity and row/col cells
  on scan seq024, with the standard raw validity/FOV/cell rule. A small
  fraction (~1.9% on seq024) of raw-valid cells are absent from the target E57
  due to an additional target-side edge/noise filter that is not represented
  by any raw token bit; see
  [`docs/development/target_filter_note.md`](docs/development/target_filter_note.md).
  An optional `drop_isolated=True` grid clean-up filter is available, but is
  off by default so output stays closest to the full raw capture.
- **Raw RGB/thermal are external stages.** Type-9/encoder streams contain no
  colour, so `decode_payloads` returns zero RGB channels; use `convert --colour`,
  `panorama`, or the photo/thermal projection pipeline to colour raw points.
  Per-scan calibration can be fitted/refined against a target E57 (`calibrate`
  / `--fit-to` / `--auto-calibrate`, including multi-scan targets via
  `--scan-index` and `calibrate --multi`), but this is not needed: by default
  it is computed from the capture (`calibrate --metadata-only` prints it).
  `convert --geometry single_offset` gives the geometry of the older reference
  exports instead of the full mirror model, see
  [`docs/development/FORMAT.md`](docs/development/FORMAT.md).
  `convert --range-smoothing` averages ranges over similar neighbours, as the
  newer kind of export does; it is off by default there and on in
  `blk360tool.sequence.convert_sequence`. Conversion warns
  when the two halves of a scan do not match (a scanner that no longer matches
  its calibration, or that moved); `convert --correct-alignment` removes the
  error of a tilted mirror. Calibration reports include method, confidence,
  refinement before/after RMS and partial-fit group diagnostics.
- **Target-like filter is approximate.** The optional `target-like` preset uses
  a pure-NumPy neighbourhood surrogate (range/intensity roughness, gap edges,
  and raw S=255 invalid-state pockets when available); it is not an exact
  replica of the external target-side filter (which is not encoded in raw
  fields). Standard raw decoding remains the exact raw validity rule.
- **Portable binary builds** use PyInstaller one-folder bundles (see
  `packaging/README.md`); `ffmpeg` can be bundled or supplied externally via
  `BLK360TOOL_FFMPEG`.
- **Global registration is best-effort.** Pairwise and pose-graph ICP connect
  overlapping scans; scans with no overlap or large unmodelled displacement
  cannot be aligned automatically.
- **Thermal panorama** covers the thermal camera's limited elevation band
  (~30% of the sphere), with black for uncovered directions.
- **Thermal pose/frame selection is approximate.** Coverage matches the vendor
  output closely (~30%), but exact per-point thermal colour match is low.
- **Colour grade differs** from vendor software by default; geometry alignment
  and seam quality are the verified properties. `--tune-photometric` /
  photometric profiles can fit an affine RGB grade to match a reference target
  where one is available.
- No vendor SDK, vendor code, or reverse-engineered vendor source is used.
  See [Provenance and legal](#provenance-and-legal).

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The offline test suite uses synthetic point clouds and temporary files; it
does not need `raw/` or `target/` data. To run the optional local integration
tests against a real capture dataset:

```sh
BLK360TOOL_LOCAL_TESTS=1 pytest tests/test_integration_local.py
```

The local data folders (`raw/`, `target/`, `out/`) are git-ignored and must
never be committed.

## Provenance and legal

This project was developed as a clean-room, black-box effort using only file
bytes from the author's own captures and generic libraries (NumPy, standard
library, optional imagecodecs or ffmpeg). It does **not** include, link against, or copy any
Leica/BLK360 SDK, source code, or snippets from reverse-engineered vendor
code. Format notes under `docs/development/` document observations made from
capture files.

Users are responsible for supplying their own data and for complying with any
laws or agreements that apply to their captures. No customer or sample capture
data is included in this repository.

## License

MIT — see [LICENSE](LICENSE).
