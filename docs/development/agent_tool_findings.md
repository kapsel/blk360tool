# E57 tooling, verification and point-cloud filtering — findings

Date: 2026-12-21.  Scope: independent of the still-open raw type-9 point
decoder.  Only bytes in `raw/` and `target/` were used; no Leica SDK or
reverse-engineered Leica code.  `raw/` and `target/` were not modified and
no existing `work/*.py` or `work/NOTES.md` was edited.  All new code is in
`work/agent_tool_*`.

## Files built

| File | Purpose |
|---|---|
| `work/agent_tool_lib.py` | Library: proto/discovery, E57 inspect/verify/round-trip, decode hook (oracle/npz/target/raw/synthetic), point stats, configurable filters, produced-vs-target comparison, batch helpers |
| `work/agent_tool_cli.py` | CLI: `discover`, `inspect`, `verify-all`, `stats`, `filter`, `export`, `e2e`, `compare`, `roundtrip`, `batch` |
| `work/agent_tool_selftest.py` | Assertion self-test (discovery, smallest pair E57, oracle stats, filters, synthetic E57 write/read/compare) |
| `work/agent_tool_findings.md` | This document |
| `work/agent_tool_verify_all.json` | Full `verify-all` result for all 66 target E57s |
| `work/agent_tool_stats.json` | Batch point-cloud stats for 4 scan pairs (normal + thermal) |
| `work/agent_tool_filter_batch.json` | Batch filter report for 4 normal scans |
| `work/agent_tool_e2e_batch.json` | Batch end-to-end (target-replay decode) report for 4 normal scans |
| `work/agent_tool_e2e_oracle.json` | End-to-end smallest-pair oracle decode report |

Python is always invoked with `uv run --with numpy python3` (system python3
has no numpy).  All commands below are run from the repo root.

## 1. E57 reader/writer verification across all 66 targets

### Command

```sh
uv run --with numpy python3 work/agent_tool_cli.py verify-all \
  --roundtrip-files \
    blk360_seq024_scan1771.e57 \
    blk360_seq024_scan1771_thermal.e57 \
    blk360_seq001_scan96.e57 \
    blk360_seq039_scan3211.e57 \
    blk360_seq005_scan480.e57 \
    blk360_seq005_scan480_thermal.e57 \
  --out work/agent_tool_verify_all.json
```

### Result (all 33 normal + 33 thermal = 66 files)

- **66/66 files `ok=True`, 0 errors, 0 warnings**, 96.47 s total.
- Headers: magic `ASTM-E57`; `hdr[1] == actual file size`; `hdr[4] == 1024`;
  `hdr[5] == 1`; `hdr[2] == xml_offset`; `hdr[6] == cleaned_payload_len + 16`
  in every file; payload starts with 16-byte prefix `50` + 15 zero bytes
  in every file; no trailing payload bytes (`end_offset == payload_len`).
- XML: cleaned XML parses in all 66; `recordCount` equals decoded point
  count and block point sum in all 66.  Trailing cleaned XML bytes after
  the `hdr[3]` document length vary from **0 to 996 bytes** (not a fixed
  600 as in the smallest normal); always slice the first `hdr[3]` cleaned
  bytes and ignore the rest.
- Payload block structure: all blocks have 9 fields (`[1, block_len, 9,
  len0..len8]`); **full block size is always 2250 points**; the last block
  is partial (9 to 1880 points); block count == `ceil(recordCount / 2250)`
  for every file; padding after fields (and included in `block_len_field`)
  takes values **0, 1, 2, 3** across the corpus (smallest pair only used
  0 and 2).  `block_len_field == 24 + sum(field_lens) + pad - 1`.
- Field layout: fields 0-3 always `4*n` bytes float32, fields 4-6 always
  `n` bytes uint8; fields 7/8 bitstream block lengths match the expected
  rule (intermediate flush to 16-bit boundary, final flush ceil(bits/8)
  padded even) for **all 66 files**.
- **Bit widths vary**: column width is always **13 bits**
  (`columnMaximum == 5399` in every file).  Row width is **12 bits except
  `blk360_seq005_scan480{,_thermal}.e57`, where `rowMaximum == 1551` and
  row width is 11 bits**.  `rowMaximum` ranges over
  `[1551, 2742, 2746, 2748, 2749, 2750, 2751, 2752, 2753, 2754, 2755,
  2757, 2758, 2759, 2761, 2764]` (it can exceed 2755).  Widths are
  therefore `ceil(log2(max+1))` per file, not constants.
- Point counts: `recordCount` ranges **6,476,266 .. 11,759,486** (33
  distinct values; normal and thermal in a pair are equal).
- Prototype fields: exactly one field set across all 66, in order:
  `cartesianX, cartesianY, cartesianZ, intensity, colorRed, colorGreen,
  colorBlue, rowIndex, columnIndex` (X/Y/Z/intensity Float single, RGB
  Integer 0-255, row/col Integer with maxima).
- XML normal vs thermal:
  - normal child sections: `description, sensorModel, sensorSerialNumber,
    sensorFirmwareVersion, sensorHardwareVersion, imu, colour` (33/33)
  - thermal child sections: same minus `colour`, plus `thermal` (33/33)
  - both always have `imu` and `images2D`; prototype fields identical.
  - normal XML is larger by **17,852 .. 18,256 bytes** (normal doc
    385,116..410,744 bytes; thermal 366,956..392,504 bytes).
  - normal has a `colour` section (photo blending/gains/positions);
    thermal has a `thermal` section (encoding/display formula/frames/
    `noIrColour` etc.).
- **Normal vs thermal point data**: X, Y, Z, intensity, row and col are
  identical; **RGB differs for essentially every point** (e.g. seq024:
  6,449,862 / 6,476,266 R values differ; seq005: 6,708,744 / 6,752,260).
  The payload length and geometry/intensity are the same, but the RGB
  fields carry photo colours in normal and thermal colours in thermal.

### Payload byte-identical round-trip

In-memory `read_points -> build_payload` matched `clean_payload` byte-for-byte
on 6 files: seq001/96 normal, seq005/480 normal+thermal, seq024/1771
normal+thermal, seq039/3211 normal (all `payload_roundtrip_identical=True`).
Full `read_points -> write_e57 -> read_points` round-trip:

```sh
uv run --with numpy python3 work/agent_tool_cli.py roundtrip \
  target/blk360_seq024_scan1771.e57
uv run --with numpy python3 work/agent_tool_cli.py roundtrip \
  target/blk360_seq024_scan1771_thermal.e57
uv run --with numpy python3 work/agent_tool_cli.py roundtrip \
  target/blk360_seq005_scan480.e57
```

Verified:
- seq024 normal: header identical (`[1, 144318464, 143920912, 395396, 1024,
  1, 143358676]`), payload identical, points exact, XML semantic equal,
  file size unchanged.
- seq024 thermal: payload identical, points exact, XML semantic equal,
  file size unchanged; written cleaned XML is 3 bytes shorter (377544 ->
  377541) due to ET serialisation, still parses and is semantically equal.
- seq005 normal (11-bit row): header `xml_cleaned_size` 404680 -> 404678
  (2 bytes), payload identical, points exact, XML semantic equal, file
  size unchanged.

## 2. Raw scan discovery and decode hook

### Command

```sh
uv run --with numpy python3 work/agent_tool_cli.py discover
```

### Result

- All **3,307** `raw/dataentry_*.proto` files parse cleanly (0 wire-format
  errors).
- Proto field quirk: `f6` is not always the `.bin` size.  Top-level
  `(f1, f2, f6 present, f6==bin size)` counts:
  - `(2, 2, True, False)`: 2,879 (f6 constant 10,077,696)
  - `(2, 2, True, True)`: 356
  - `(2, 3, False, False)`: 37
  - `(2, 1, True, True)`: 32
  - `(4, 1, True, True)`: 3
  For all 33 target scans, `f3 == scan`, `f4 == seq`, `f6 == actual .bin
  size`; 32 target pairs have `f1/f2 = 2/1`, and **seq005/scan480 has
  `f1/f2 = 4/1`**.  Each target pair maps to exactly one raw candidate
  (`dataentry_<scan>.bin`).
- **33/33 scan pairs complete**: normal + thermal E57 exist for all 33;
  all 33 map to an existing raw `.bin` whose size matches proto `f6`;
  no missing variants, no missing raw, no unmatched targets.
- Target scan list (seq/scan): 1/96, 2/192, 3/288, 4/384, 5/480, 7/633,
  8/729, 9/825, 10/921, 14/964, 17/1099, 18/1195, 19/1291, 20/1387,
  21/1483, 22/1579, 23/1675, 24/1771, 25/1867, 26/1963, 27/2059,
  28/2155, 29/2251, 30/2347, 31/2443, 32/2539, 33/2635, 34/2731,
  35/2827, 36/2923, 37/3019, 38/3115, 39/3211.

Decode hook (`agent_tool_lib.decode_points`) supports:
- `oracle` / `oracle:/tmp/oracle.npz` / `npz:<path>` — keys X,Y,Z,I,R,G,B,row,col
- `target[:<path>]` — replay points from a target E57 (used for batch pipeline tests)
- `raw[:<bin>]` — calls existing `work/t9.py` + `work/t9decode.py`; currently
  raises `NotImplementedError` cleanly (CLI exit 3) until the raw decoder lands;
  `--allow-fallback` falls back to synthetic
- `synthetic[:n=10000,seed=42,anomalies=1]` — deterministic synthetic cloud

## 3. Point-cloud statistics and filters

### Oracle / smallest scan reference

`uv run --with numpy python3 work/agent_tool_cli.py stats --decode-source oracle:/tmp/oracle.npz`

- 6,476,266 points; range 0.006145 .. 75.0636 m (median 1.759 m).
- Range buckets:
  - <0.01 m: 1
  - 0.01-3.76 m: 5,905,633
  - 3.76-7.51 m: 554,537
  - 7.51-15 m: 3
  - 15-22 m: 16,074
  - 22-50 m: 14
  - 50-75 m: 0
  - >=75 m: 4 (the far points are ~75.01-75.06 m)
- Range clusters with gap 0.5 m: 6 clusters:
  `0.0061` (1), `0.5583-5.5066` (6,460,170), `10.608-10.663` (3),
  `15.300-17.992` (8,250), `18.735-22.112` (7,838), `75.011-75.064` (4).
  (With gap 0.5 the 15-22 m cluster splits into two; use a larger gap or
  `range_max` if treating it as one.)
- Intensity: min 0, max 1; zero = 110 (same as <=1e-6 and <0.01);
  <0.05 = 594,448; <0.1 = 1,254,034; no NaN/negative.
- Duplicates: 9,025 duplicate points in 9,025 `(row,col)` cells
  (0.139% of points), max multiplicity 2; unique cells 6,467,241.
- Grid: 2756 x 5400 = 14,882,400 cells; occupied 6,467,241 (43.46%),
  empty/invalid/no-return cells 8,415,159; all 2756 rows and 4,501 columns
  occupied; 0 out-of-bounds points.

### Statistics across 4 scan pairs (normal + thermal)

Command:

```sh
uv run --with numpy python3 work/agent_tool_cli.py batch --mode stats \
  --scans 1/96,5/480,24/1771,39/3211 --both-variants \
  --out work/agent_tool_stats.json
```

Normal and thermal statistics are identical for geometry/intensity/grid/
duplicates (RGB differs).  Summary per pair (both variants):

| seq/scan | points | range min..max (m) | 0.01-3.76 | 3.76-7.51 | 7.51-15 | 15-22 | 22-50 | 50-75 | >=75 | I==0 | dup pts | occupancy |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/96 | 11,624,163 | 0.0332..75.04 | 10,393,377 | 1,113,776 | 11,212 | 101,690 | 4,105 | 0 | 3 | 62 | 19,575 | 0.7798 |
| 5/480 | 6,752,260 | 0.0118..20.90 | 6,204,294 | 464,550 | 81,301 | 2,115 | 0 | 0 | 0 | 27 | 9,953 | 0.8045 |
| 24/1771 | 6,476,266 | 0.0061..75.06 | 5,905,633 | 554,537 | 3 | 16,074 | 14 | 0 | 4 | 110 | 9,025 | 0.4346 |
| 39/3211 | 6,829,958 | 0.0074..75.07 | 1,678,447 | 2,432,865 | 2,208,704 | 328,527 | 180,284 | 1,127 | 3 | 223 | 12,762 | 0.4589 |

Scan 39 has a much larger far-reflection population (2.21 M points in
7.51-15 m alone), showing why range/far-cluster filtering must be
configurable per scan.

### Configurable filters

Implemented in `agent_tool_lib.apply_filters` (all stages record
before/after/removed):

- `range_min` / `range_max` (metres, inclusive)
- `intensity_min` / `intensity_max`; `drop_zero_intensity` (I == 0)
- `far_cluster_gap`: split sorted ranges at gaps > gap, keep the main
  cluster containing the median; `far_cluster_min_points` for reporting
- `range_mad_k`: robust range outlier rejection
  `|r - median| <= k * 1.4826 * MAD`
- `voxel_radius` / `voxel_min_neighbors`: approximate radius outlier
  removal via a 3D voxel grid (3x3x3 neighbour counts)
- `duplicate_policy`: `none | first | last | mean | drop_all` on `(row,col)`
- `row_bounds` / `col_bounds` / `require_finite` for validity/bounds
- stages run in order: finite/bounds -> range -> intensity -> far clusters
  -> range MAD -> voxel radius -> duplicates

Verified:
- Oracle `far_cluster_gap=0.5` alone: 6,476,266 -> 6,460,170 (removes the
  same 16,096 outlier points: 1 near-zero + 16,095 far; main cluster
  0.5583-5.5066 m).
- Oracle `range_mad_k=5`: 6,476,266 -> 5,965,280 (removes 510,986).
- Synthetic cloud with injected far reflections, zero intensity, duplicate
  cells and an isolated 3D outlier: all invariants pass; voxel ROR on a
  dense lattice + one outlier removes exactly the outlier.
- Duplicate policy test (100 points, one 3-point cell and one 2-point cell):
  `none=100`, `first=97`, `last=97`, `mean=97`, `drop_all=95`; first/last/
  mean values verified against the expected original points.

### Filter run across 4 scans

```sh
uv run --with numpy python3 work/agent_tool_cli.py batch --mode filter \
  --scans 1/96,5/480,24/1771,39/3211 \
  --range-min 0.01 --range-max 7.51 --drop-zero-intensity \
  --far-cluster-gap 0.5 --duplicate-policy first \
  --out work/agent_tool_filter_batch.json
```

| seq/scan | in | out | range removed | intensity removed | far-cluster | duplicate removed |
|---|---:|---:|---:|---:|---:|---:|
| 1/96 | 11,624,163 | 11,487,805 | 117,010 | 45 | 0 | 19,303 |
| 5/480 | 6,752,260 | 6,659,029 | 83,416 | 19 | 0 | 9,796 |
| 24/1771 | 6,476,266 | 6,451,162 | 16,096 | 101 | 0 | 8,907 |
| 39/3211 | 6,829,958 | 4,103,458 | 2,718,646 | 126 | 0 | 7,728 |

(With `range_max=7.51`, the far-cluster stage correctly removes 0 because
all remaining points are inside the main cluster; the far-cluster-only test
above removes the same far points when no range cap is given.)

### Filtered E57 write + comparison

```sh
OUT=$(mktemp -d)
uv run --with numpy python3 work/agent_tool_cli.py filter \
  target/blk360_seq024_scan1771.e57 \
  --range-min 0.01 --range-max 7.51 --drop-zero-intensity \
  --far-cluster-gap 0.5 --duplicate-policy first \
  --out "$OUT/filtered_seq024_scan1771.e57" \
  --report "$OUT/filter_report.json"
```

- 6,476,266 -> 6,451,162 (25,104 removed); written E57 readback exact;
  `inspect --roundtrip` on the filtered E57: ok=True, payload round-trip
  identical, 2,868 blocks, last block 412 points.
- `compare` filtered vs target: produced 6,451,162 vs target 6,476,266;
  matched 6,451,162 points, produced-only 0, target-only 25,104;
  `xyz_max_abs=0.0`, `intensity_max_abs=0.0`, RGB mismatches 0 on all
  matched points; produced key coverage 1.0, target coverage 0.99751;
  grid common cells 6,451,162, produced-only 0, target-only 16,079,
  cell Jaccard 0.99751.

## 4. End-to-end pipeline and batch runner

### Smallest pair using oracle as decode input

```sh
OUT=$(mktemp -d)
uv run --with numpy python3 work/agent_tool_cli.py e2e \
  --seq 24 --scan 1771 --decode-source oracle:/tmp/oracle.npz \
  --out "$OUT/produced_seq024_scan1771.e57" \
  --out-report work/agent_tool_e2e_oracle.json
```

Verified output:
- decoded 6,476,266, written 6,476,266, readback exact True, ok True.
- compare: counts equal; direct-order `xyz_max_abs=0.0`,
  `intensity_max_abs=0.0`, `rgb_channel_mismatches=0`,
  `row_mismatches=0`, `col_mismatches=0`; key-match also 0 errors;
  `exact_replay=True` (about 14.5 s total, including 144 MB write + target read).

### Thermal smallest pair replay

```sh
uv run --with numpy python3 work/agent_tool_cli.py e2e \
  --seq 24 --scan 1771 --variant thermal --decode-source target \
  --out "$OUT/produced_seq024_scan1771_thermal.e57"
```

Verified: decoded 6,476,266, readback exact True, compare exact replay True
(including thermal RGB), ok True.

### Batch runner over several scans (target-replay decode)

```sh
uv run --with numpy python3 work/agent_tool_cli.py batch --mode e2e \
  --scans 1/96,5/480,24/1771,39/3211 --decode-source target \
  --out-dir "$OUT/e2e_batch" --out work/agent_tool_e2e_batch.json
```

Verified:
- seq001/96: 11,624,163 pts, readback True, compare True, ok True (28.12 s)
- seq005/480: 6,752,260 pts, readback True, compare True, ok True (14.65 s; exercises 11-bit row width)
- seq024/1771: 6,476,266 pts, readback True, compare True, ok True (14.71 s)
- seq039/3211: 6,829,958 pts, readback True, compare True, ok True (15.72 s)
- 4/4 ok.

### Raw decoder hook status

```sh
uv run --with numpy python3 work/agent_tool_cli.py export \
  --seq 24 --scan 1771 --decode-source raw --out "$OUT/raw_out.e57"
# error: type-9 point-data encoding not yet cracked; ... (exit 3)
```

`--decode-source raw` resolves the discovered `.bin`, calls
`t9.type9_payloads`/`encoder_entries` and `t9decode.decode_payloads`, and
surfaces the current `NotImplementedError`.  When the decoder lands it only
has to return the canonical point dict (`X,Y,Z,I,R,G,B,row,col`) and the
existing export/write/compare pipeline is ready.  Synthetic source works
end-to-end (`export --decode-source synthetic:n=2000,seed=7` wrote a valid
E57 with `inspect` ok=True).

## 5. CLI reference / usage

```sh
# discover target<->raw pairs (33/33 complete)
uv run --with numpy python3 work/agent_tool_cli.py discover [--json] [--out FILE]

# inspect/verify one E57
uv run --with numpy python3 work/agent_tool_cli.py inspect FILE \
  [--no-decode] [--roundtrip] [--full-roundtrip] [--json] [--out FILE]

# verify all 66 targets
uv run --with numpy python3 work/agent_tool_cli.py verify-all \
  [--variant normal|thermal|both] [--roundtrip N] \
  [--roundtrip-files F1 F2 ...] [--full-roundtrip N] [--json] [--out FILE]

# point-cloud stats (E57 or decode source)
uv run --with numpy python3 work/agent_tool_cli.py stats FILE [--json]
uv run --with numpy python3 work/agent_tool_cli.py stats \
  --decode-source oracle:/tmp/oracle.npz

# filter (writes E57 if --out; all filter options below)
uv run --with numpy python3 work/agent_tool_cli.py filter FILE \
  --range-min 0.01 --range-max 7.51 --drop-zero-intensity \
  --far-cluster-gap 0.5 --duplicate-policy first \
  --out filtered.e57 [--xml-template FILE] [--compare-target TARGET]
# other options: --intensity-min, --intensity-max, --range-mad-k,
#   --voxel-radius, --voxel-min-neighbors, --row-bounds MIN MAX,
#   --col-bounds MIN MAX, --no-require-finite, --with-stats

# export decode source -> E57 (optional verify)
uv run --with numpy python3 work/agent_tool_cli.py export \
  --seq 24 --scan 1771 --decode-source oracle:/tmp/oracle.npz \
  --out out.e57 [--verify] [--variant normal|thermal] [--json]

# end-to-end smallest pair + compare
uv run --with numpy python3 work/agent_tool_cli.py e2e \
  --seq 24 --scan 1771 --decode-source oracle:/tmp/oracle.npz --out out.e57

# compare two E57s (error stats, grid coverage, row/col key match)
uv run --with numpy python3 work/agent_tool_cli.py compare produced.e57 target.e57 \
  [--tol-xyz 1e-4] [--tol-intensity 1e-5] [--json]

# full read->write->read round-trip
uv run --with numpy python3 work/agent_tool_cli.py roundtrip FILE [--out FILE]

# batch runner
uv run --with numpy python3 work/agent_tool_cli.py batch \
  --mode verify|discover|stats|filter|e2e \
  [--scans 1/96,24/1771] [--seq N --scan N] [--limit N] \
  [--variant normal|thermal] [--both-variants] \
  [--decode-source target|oracle[:path]|raw[:path]|synthetic:...] \
  [--out-dir DIR] [--out FILE] [filter options]
```

`work/agent_tool_lib.py` can be imported directly:

```python
import sys; sys.path.insert(0, "work")
import agent_tool_lib as L
pts = L.decode_points("oracle:/tmp/oracle.npz")
out, report = L.apply_filters(pts, L.default_filter_config(
    range_min=0.01, range_max=7.51, drop_zero_intensity=True,
    far_cluster_gap=0.5, duplicate_policy="first"))
info = L.write_points_e57("out.e57", out,
                          xml_template_path="target/blk360_seq024_scan1771.e57")
```

## 6. Self-test

```sh
uv run --with numpy python3 work/agent_tool_selftest.py
```

Result: **ALL SELFTESTS PASSED** (33/33 discovery, smallest normal+thermal
inspect/payload round-trip, oracle stats invariants, synthetic anomaly
filters, all duplicate policies, voxel ROR outlier removal, synthetic E57
write/readback/inspect/compare).
