> Historical prototype notes. The public package API and CLI are documented in
> the repository README; these notes describe the original `work/` prototype
> (scripts referenced there were scratch and were removed in v0.1.0).

# blk360tool — usage & architecture

Unified CLI/library for working with the BLK360 raw captures and E57 files
in this repo.  All code is in `work/`; only generic numpy/stdlib/ffmpeg are
used.  Derived only from bytes in `raw/` and `target/`.

## Quick start

Run from the repo root with `uv run --with numpy python3`:

```sh
# 1. Verify all 66 target E57s (headers, XML, payload blocks, round-trip)
uv run --with numpy python3 work/blk360tool.py verify-all

# 2. Inspect / round-trip one E57
uv run --with numpy python3 work/blk360tool.py inspect target/blk360_seq024_scan1771.e57 --roundtrip

# 3. Point-cloud stats
uv run --with numpy python3 work/blk360tool.py stats target/blk360_seq024_scan1771.e57 --json

# 4. Filter invalid/far/noise/duplicate points and write a new E57
uv run --with numpy python3 work/blk360tool.py filter \
  target/blk360_seq024_scan1771.e57 \
  --range-min 0.01 --range-max 7.51 --drop-zero-intensity \
  --far-cluster-gap 0.5 --duplicate-policy first \
  --out filtered_seq024.e57

# 5. Recolour from raw RGB photos with seam-free blending (chunked for full scans)
uv run --with numpy python3 work/blk360tool.py colour \
  target/blk360_seq024_scan1771.e57 --out recoloured_seq024.e57

# 6. Check photo<->scan alignment correlation against a reference E57
uv run --with numpy python3 work/blk360tool.py align target/blk360_seq024_scan1771.e57

# 7. Thermal colouring from Lepton frames
uv run --with numpy python3 work/blk360tool.py thermal \
  target/blk360_seq024_scan1771.e57 --out thermal_seq024.e57

# 8. Export PLY for a viewer
uv run --with numpy python3 work/blk360tool.py ply \
  target/blk360_seq024_scan1771.e57 --out seq024.ply
```

Core E57/raw commands are delegated to `work/agent_tool_cli.py`
(`discover`, `inspect`, `verify-all`, `stats`, `filter`, `export`, `e2e`,
`compare`, `roundtrip`, `batch`).  `colour`, `thermal`, `align`, `ply` are
implemented in `work/blk360tool.py` on top of `work/agent_colour_lib.py`.

## Libraries

- `work/agent_tool_lib.py` — E57 reader/writer verification, payload block
  decoding, raw↔target discovery, configurable point-cloud filters, point
  comparison, decode-source hook (`oracle`, `target`, `raw`, `synthetic`).
- `work/agent_colour_lib.py` — dataentry/datasequence proto parsing, 12-bit
  JPEG decoding, thermal uint16 decoding, camera calibration/pose/projection,
  vignetting, colour matrix, HDR merge, seam-free photo blending, thermal
  palette, `recolour_points` / `recolour_scan` / `thermal_colours` /
  `alignment_correlation`.
- `work/e57read.py` / `work/e57write.py` — exact E57 header/XML/payload
  read/write (byte-identical payload round-trip).
- `work/t9.py` / `work/t9decode.py` — raw scan record walker and type-9
  payload decoder hook.  `t9decode.py` is still `NotImplementedError`; the
  raw point stream is a proprietary/nonlinear code (see `work/NOTES.md`).

## Filters

`filter` exposes: `--range-min/--range-max` (m), `--intensity-min/max`,
`--drop-zero-intensity`, `--far-cluster-gap` (keep main range cluster),
`--range-mad-k` (robust MAD), `--voxel-radius/--voxel-min-neighbors`
(radius outlier removal), `--duplicate-policy`
(`none|first|last|mean|drop_all`), `--row-bounds`, `--col-bounds`,
`--no-require-finite`.  Every stage reports removed counts.

## Colour alignment / seams

- RGB JPEGs are mirrored in x relative to the calibrated projection:
  the pipeline samples with `u -> W-1-u`; the vignetting grid is not mirrored
  and only its green channel is applied (NOTES.md, Dec 30).
- Calibration-frame → scan-frame rotation is the signed permutation
  `Q_EXACT = [[0,-1,0],[0,0,-1],[1,0,0]]` (legacy approximate `Q_FIT` is
  available with `--q-fit`).
- Blending uses an angular falloff × smooth border feather, all overlapping
  photos weighted in linear camera RGB, vignetting gain grid multiplied
  (grid is the correction gain: ~1 centre, >1 corners), neutral gains
  `(0.8601, 1.0, 1.0242)` from the target XML applied, then colour matrix
  + scale 0.16.
- `--solve-gains` optionally solves per-photo gains from overlaps (off by
  default because the overlap solve is unstable on noisy projections).
- Two seam metrics are reported: array-order adjacency (`seam_metric`) and
  grid-aware same-row col±1 adjacency (`seam_metric_grid`, the meaningful
  one).  On seq024 200k, grid metric boundary |dRGB| ≈ 2.1 vs same-photo
  ≈ 6.1 (ratio 0.34) — boundaries are smoother than normal same-photo
  variation; target ratio ≈ 2.1-2.5.  Array-order metric on the full scan
  is inflated by row wraps / invalid-cell gaps.

## Verification results (current tree)

- `verify-all`: 66/66 target E57s ok (0 errors/warnings), payload round-trip
  identical on sampled files; `agent_tool_selftest.py` passes.
- Filters: oracle `far_cluster_gap=0.5` removes 16,096 far points; seq024
  filtered 6,476,266 → 6,451,162 and written E57 round-trips exact.
- Colour: seq024 full 6,476,265/6,476,266 coloured, output 144,318,464 B,
  E57 inspect + round-trip ok; alignment mean correlation across scans:
  seq5 0.58, seq14 0.51, seq24 0.48, seq1 0.45, seq39 0.36; with vignetting
  multiply + neutral gains, seq024 200k mean |RGB error| vs target ≈ 32
  levels (was 51) and grid seam ratio ≈ 0.66 (boundary 5.6 vs same-photo
  8.5; boundary smoother than same-photo).
- Thermal: coverage 30.8% vs target 30.7% (seq024 200k); exact per-point
  colour match still low (thermal frame pose/frame selection approximate).

## Known limitations / next steps

- Raw type-9 point data decoder is not cracked (proprietary nonlinear code;
  exact framing and token→cell mapping are known, data bits are opaque).
  `--decode-source raw` returns a clean `NotImplementedError` until then.
- Thermal pose/frame selection needs exact frame-to-scan azimuth/time
  alignment for exact per-point thermal colours.
- Colour output differs from target in global brightness/colour grade
  (target uses extra neutral gain/scan-brightness stages); geometry and
  seam quality are the verified properties.

## E57 file format detail: page checksums

Every 1024-byte page ends with a big-endian CRC-32C (Castagnoli) of the
page's first 1020 bytes (page 0 includes the 64-byte header).  The writer
stamps these automatically; `inspect --checksums` validates them (pye57
ignores them, but CloudCompare/libE57 rejects wrong/zero checksums).
