# Coverage of the raw side files

Which fields of `dataentry_*.proto`, `datasequence_*.proto`, the scan `.bin`
and the IMU `.bin` blk360tool reads, which it does not, and what the unread
ones are good for. Written 2027-01-01 against the working tree of branch
`per-scanner-calibration`.

Tools: `blk360tool.proto_inventory`

```python
from blk360tool.proto_inventory import field_inventory, collect_extras
field_inventory("raw")       # every field path, with its coverage state
collect_extras("raw", 24)    # the values no other parser returns
```

`field_inventory` needs no schema. It marks a path that is not listed below as
`new`, so a capture from another firmware shows its extra fields directly.

## Sources

Only capture files, reference E57 files and this repository were used. Field
names are our own descriptions.

- **Scanner A**: 3307 entries, 38 sequences (numbers 1-40), February and
  November 2026, firmware 2.1.0 and 2.1.1; 33 reference E57 files.
- **Scanner B**: one sequence (1525), 96 entries, firmware 2.1.1; one
  reference E57.

How the coverage was established: every leaf field of sample entries and of a
sequence file was deleted in turn, the file re-encoded, and the output of each
parser compared. The `FIELDS` table agrees with that test for all 166 fields
checked (one thermal frame, one scan, one sequence file). `7.6.9` is the one exception
by design: it is read, but its value 1.0 equals the default.

Confidence: **high** = an exact or near-exact relation with independent data;
**medium** = consistent with everything seen, not proven; **unknown** = no
meaning established.

## What the unread and unused items are

| Item | Meaning | Evidence | Confidence | Use |
|---|---|---|---|---|
| seq 6/7, 8/9 | photos and thermal frames planned / recorded | equal to the number of entries in every sequence; seq 6 has 84/51 and 10/6 | high | UI: completeness |
| seq 10/11 | scan bytes planned / recorded, unpacked | 11 = `.bin` size - type-9 payload bytes + 49158 per type-9 record, exact in 36 of 36 scans (49158 = 8192 * 6 + 6) | high | damage check, progress (seq 5: 54%) |
| seq 12 | status code, 7 = complete | 7 in all 33 complete sequences; 6, 5 or 3 in the 6 others | high for 7, unknown for the rest | UI: completeness |
| entry 1 | completion code, 2 = complete, 4 = cut short | 4 only on the scans of seq 5, 11, 40 | high | see finding 2 |
| 7.3, 7.11 | exposures per position, ratio between them | exposures are 1/4, 1 and 4 times 7.4 in every photo | high | UI; HDR merging without guessing |
| 7.4 | metered (middle) exposure | equals the middle or only exposure in every photo entry | high | HDR reference exposure |
| 7.6.11 unit | 1 microsecond | entry spacing grows by 0.96 s per 1e6 units (n = 949) | high | UI, motion-blur warning (up to 2.05 s) |
| 7.13.2, 16.13.2 | scene emissivity set for the thermal camera | 0.05 equals `sceneEmissivity` in 33 of 33 reference files; B has 0.95 and its frames read -0.5..19.3 deg C | high | thermal metadata, see finding 4 |
| 7.6.6, 7.6.7 | two thermal-camera temperatures, deg C | r = 0.992 and 0.995 with the type-8 temperature | high (temperatures), unknown (which part) | diagnostics; does not improve the range model |
| 7.1, 7.2 | image mode and format codes | 7.1 is 6 with three exposures, 7 with one, 5 thermal; 7.2 is 6 photo, 4 thermal | medium | none beyond 7.3 |
| 16.* | the photo settings of the sequence | field 7 without 7.4 and 7.6 is identical to field 16 in 2963 of 2963 photos | high | settings without opening an entry |
| 8.1 | density code | 1 with 5400 columns, 2 with 1800 (one scan) | medium | UI |
| 8.3.1 | mirror turns recorded | floor(type-9 records * 8192 / columns), exact | high | already used |
| 8.3.4 | head angle at the end of the scan | within a few mrad of the last type-4 angle modulo 2 pi | high | none |
| 13.4.1, 14.4.1 | camera / scanner calibration time | plausible dates, minutes apart (A 2022-03-22, B 2023-01-09) | high | UI, E57 metadata |
| 13.3, 13.5, 13.6.* | serial, version text and device block at calibration | text | high | diagnostics |
| 15.2.3-9, 15.3.* | component versions, hardware revisions | text | high (kind), unknown (which component) | support information |
| seq 4 | a time 40-57 ms before the start time; firmware 2.1.1 only | compared with field 2 | medium (request time) | none |
| 7.7 / 16.7 | constant 92, firmware 2.1.1 only | not the JPEG quality: quantisation tables are identical with and without it | unknown | none |
| 7.8, 7.9, 8.2, 8.3.7 = 1; 13.2 = 2; 15.1.3 = "850000" | constants | - | unknown | none |
| 13.1.2.5 | 16 float32: nine 0, three 1, three 0, 0.65; same for all cameras and both scanners | compared | unknown | none seen |

The scanner calibration record (14.1) gives the exact geometry, see
`FORMAT.md`, "Scanner calibration". None of the other newly read values
improves range or angles. Adding
the two thermal-camera temperatures to the range model gives a
leave-one-scan-out error of 0.590 and 0.596 mm against 0.546 mm without them.

## Findings about existing parsers

Each names the function.  State on Jan 2: 1 to 6 and 9 are fixed (see
CHANGELOG, Unreleased); the text below describes the code before the fix.
8 remains, but that model is now only used for captures without the stored
scanner constants.

1. **`f6_u16` has the wrong element width** (`colour.parse_datasequence_proto`,
   path 13.1.2.6). The blob is 2592 one-byte values (13..17), one per sensor
   column; the sensor is 2592 wide (7.6.2). Neighbouring values are equal in
   95-98% of the pairs (55% for camera 2 of scanner A) and the table is a
   smooth dome. Read as `<u2` it gives 1296 values near 3600.
   `colour.column_offsets` reads the array back as bytes, so its result is
   right; the key name and dtype are still misleading to other callers.
   `read_sequence_extras(...)["camera_calibration"]["column_tables"]` returns
   the bytes. The other camera arrays have the right type, width and length.
2. **Scans that were cut short are not found.** `colour.parse_dataentry_proto`
   calls an entry a scan only for field 1 = 1, or 2 with subtype 1. Entries
   with field 1 = 4 become "photo", and `sequence.scan_entry` raises
   `no scan entry` for sequences 5, 11 and 40. With subtype 1 always treated
   as a scan, sequence 5 converts to 6,793,080 points; its reference E57 has
   6,752,260. Sequences 11 and 40 hold no points.
3. **Entry and sequence times are Unix UTC, not GPS.** Scanner A's file times
   agree. `metadata._gps_to_unix` subtracts the GPS offset from a Unix time.
   The E57 `acquisitionStart`/`End` values come out right (E57 wants GPS
   seconds), but `scan_timestamp_unix` is not Unix time and the default scan
   name shows 2016-10-30 for a scan of 2026-11-04.
4. **Scene emissivity is fixed at 0.05** (`pipeline.thermal_point_colours`,
   `metadata._add_thermal_extension`). Scanner B's file says 0.95, so its
   thermal export would state a wrong value.
5. **The thermal palette range is that of one scan** (raw 36067..47296). All
   192,000 thermal pixels of scanner B lie in 27260..29245 and come out black.
   32 of 33 reference files use bounds more than 500 raw units away from it.
   How the references choose their bounds was not found.
6. **Misnamed keys**: `roll_deg` (7.7) is a constant 92, `fade` (7.13) holds
   the emissivity setting, `fov` (8.3.4) is the end head angle.
7. **Type-8 second float is not humidity** (`auto_calibration`). It follows
   86.04 + 0.704 * temperature with a scatter of 0.43 over 35 scans; the
   calibration record (14.1.2.7) holds a slope of 0.7, a reference temperature
   and a reference value. A temperature-compensated detector setting fits;
   what it physically is stays open.
8. **The range model extrapolates on sequence number.** For scanner B
   (sequence 1525) even and odd shots end up 17, 49 and 91 mm apart in the
   three modes, against about -20 to -29 mm measured from raw data on both
   scanners. Only the flag `sequence_outside_training_range` tells.
9. **A file cut inside a varint raises `IndexError`**, not `ValueError`, in
   `proto.read_varint`; it escapes `metadata._parse_sequence_extras`.
10. **Encoder clock**: 98.6 +- 1.5 MHz from 36 scans, so 100 MHz rather than
    the 33.2 MHz in NOTES. Point capture takes about 92 s. The 276.4 s in
    `metadata.DEFAULT_DURATION_S` is a whole sequence with photos.

## Containers

Scan `.bin`, 36 files: record types 6, 8, 7, 2, 4 and 9 only, no bytes left
over.

| Record | Read | Not read |
|---|---|---|
| all | type, length | 3 flag bytes; constant per type (`080101` for 6, 7, 9; `080102` for 2, 4, 8) |
| 6 (8 B) | - | two integers, 230748 and 2823 on both scanners; unknown. 230748 is also 14.1.5.5 |
| 8 (16 B) | two floats | the same two integers in front |
| 7 (966 B) | by `scanner_calibration` | byte-identical to sequence field 14 in 36 of 36 scans |
| 2, 4 | encoder and head angle records | flag bytes |
| 9 | time, mode, parity, tokens | constant header bits, and byte 11 bit 7, which is constant within each of the 4 scans checked and looks like the complement of the parity flag (not checked per record) |

IMU `.bin`: every field is read; 1.10 is always 1. The magnetometer does not
give a usable heading (fit residual 0.11 against a field of about 0.3; one axis
of scanner A sits at a constant 4.16).

Photos: no bytes after the JPEG end marker in 2963 files, one quantisation
table throughout. Thermal frames are always 38400 bytes.

## Thermal frames at low emissivity

With emissivity 0.05 the camera multiplies differences from the background by
about 20 and clamps at 0 K. In scanner A, 8 of 36 sequences with thermal
frames (33-40) have 8-27% of their pixels below 10 K. Those pixels carry no
temperature and cannot be corrected later. `collect_extras` warns when the
setting is below 0.5.

## Ambiguous encodings

- 13.1.2.6: one-byte elements or packed varints; the same bytes for values
  below 128.
- "850000" and "1.0.18060" are also valid messages; text in context.
- 13.1.2.5, 14.1.2.7.5, 14.1.2.11.4 and 14.1.2.12.4 would also pass as
  doubles; float32 gives round or monotonic values.

## Full table

State: `used` in a conversion or in written metadata; `read` into a dict that
nothing uses; `unread`. Readers: entry = `colour.parse_dataentry_proto`,
sequence = `colour.parse_datasequence_proto`, extras =
`metadata._parse_sequence_extras`, imu = `metadata._parse_imu_proto`. Ranges
are minimum..maximum over all files of scanner A and B; for lists, over all
elements. Serial numbers and setup names are left out.

### Table: scan 

| Path | Kind | A | B | Name | State | Reader |
|---|---|---|---|---|---|---|
| 1 | varint | 2..4 | 2 | completion code (2 complete, 4 cut short) | used | entry |
| 2 | varint | 1 | 1 | entry type (1 scan, 2 image, 3 IMU) | used | entry |
| 3 | varint | 96..3307 | 4504 | entry id | used | entry |
| 4 | varint | 1..40 | 1525 | sequence number | used | entry |
| 5 | varint | 1771675441..1793801856 | 1798473931 | time, Unix seconds | used | entry |
| 6 | varint | 75177..54600243 | 55061976 | size of the .bin file | used | entry |
| 8.1 | varint | 1..2 | 1 | density code (1: 5400, 2: 1800 columns) | read | entry |
| 8.2 | varint | 1 | 1 | unknown, constant 1 | read | entry |
| 8.3.1 | varint | 1548..2764 | 2738 | mirror turns recorded | used | entry |
| 8.3.2 | varint | 1800..5400 | 5400 | shots per mirror turn | used | entry |
| 8.3.4 | float32 | 1.81318..6.27617 | 3.24622 | head angle at the end, rad | read | entry |
| 8.3.6 | float32 | 6.28319 | 6.28319 | constant 2*pi | read | entry |
| 8.3.7 | varint | 1 | 1 | unknown, constant 1 | read | entry |

### Table: photo 

| Path | Kind | A | B | Name | State | Reader |
|---|---|---|---|---|---|---|
| 1 | varint | 2 | 2 | completion code (2 complete, 4 cut short) | used | entry |
| 2 | varint | 2 | 2 | entry type (1 scan, 2 image, 3 IMU) | used | entry |
| 3 | varint | 1..3306 | 4409..4503 | entry id | used | entry |
| 4 | varint | 1..40 | 1525 | sequence number | used | entry |
| 5 | varint | 1771675228..1793801841 | 1798473719..1798473817 | time, Unix seconds | used | entry |
| 6 | varint | 10077696 | 10077696 | unpacked image size, bytes | read | entry |
| 7.1 | varint | 6..7 | 6 | image mode code | unread |  |
| 7.2 | varint | 6 | 6 | image format code | unread |  |
| 7.3 | varint | 3 | 3 | exposures per position | unread |  |
| 7.4 | varint | 8128..513432 | 139698 | metered exposure, microseconds | unread |  |
| 7.6.1 | varint | 1..3 | 1..3 | camera id | used | entry |
| 7.6.2 | varint | 2592 | 2592 | sensor width | read | entry |
| 7.6.3 | varint | 1944 | 1944 | sensor height | read | entry |
| 7.6.4 | float32 | 0.00904081..6.2294 | 0.241978..5.89729 | head azimuth, rad | used | entry |
| 7.6.8 | float32 | 1.04395..1.46973 | 1.55273 | white balance R | used | entry |
| 7.6.9 | float32 | 1 | 1 | white balance G | used | entry |
| 7.6.10 | float32 | 1.27539..2.0459 | 1.1416 | white balance B | used | entry |
| 7.6.11 | varint | 2032..2053728 | 34925..558792 | exposure, microseconds | used | entry |
| 7.7 | varint | 92 | 92 | unknown, constant 92 | read | entry (as unknown_7_7) |
| 7.8 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 7.9 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 7.11 | float32 | 4 | 4 | exposure ratio of the bracket | unread |  |
| 7.13.1 | varint | 2 | 1 | emissivity setting code | used | entry |
| 7.13.2 | float32 | 0.05 | 0.95 | scene emissivity | used | entry |

### Table: thermal 

| Path | Kind | A | B | Name | State | Reader |
|---|---|---|---|---|---|---|
| 1 | varint | 2 | 2 | completion code (2 complete, 4 cut short) | used | entry |
| 2 | varint | 2 | 2 | entry type (1 scan, 2 image, 3 IMU) | used | entry |
| 3 | varint | 4..3299 | 4412..4496 | entry id | used | entry |
| 4 | varint | 1..40 | 1525 | sequence number | used | entry |
| 5 | varint | 1771675231..1793801836 | 1798473722..1798473811 | time, Unix seconds | used | entry |
| 6 | varint | 38400 | 38400 | unpacked image size, bytes | read | entry |
| 7.1 | varint | 5 | 5 | image mode code | unread |  |
| 7.2 | varint | 4 | 4 | image format code | unread |  |
| 7.3 | varint | 3 | 3 | exposures per position | unread |  |
| 7.4 | varint | 8128..513432 | 139698 | metered exposure, microseconds | unread |  |
| 7.6.1 | varint | 4 | 4 | camera id | used | entry |
| 7.6.2 | varint | 160 | 160 | sensor width | read | entry |
| 7.6.3 | varint | 120 | 120 | sensor height | read | entry |
| 7.6.4 | float32 | 0.00903287..6.21603 | 0.241985..5.89723 | head azimuth, rad | used | entry |
| 7.6.6 | float32 | 19.58..29.16 | 18.24..18.63 | thermal camera temperature a, deg C | read | entry |
| 7.6.7 | float32 | 18.15..28.14 | 17.37..17.75 | thermal camera temperature b, deg C | read | entry |
| 7.6.8 | float32 | 1.04395..1.46973 | 1.55273 | white balance R | used | entry |
| 7.6.9 | float32 | 1 | 1 | white balance G | used | entry |
| 7.6.10 | float32 | 1.27539..2.0459 | 1.1416 | white balance B | used | entry |
| 7.6.11 | varint | 8128..513432 | 139698 | exposure, microseconds | used | entry |
| 7.7 | varint | 92 | 92 | unknown, constant 92 | read | entry (as unknown_7_7) |
| 7.8 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 7.9 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 7.11 | float32 | 4 | 4 | exposure ratio of the bracket | unread |  |
| 7.13.1 | varint | 2 | 1 | emissivity setting code | used | entry |
| 7.13.2 | float32 | 0.05 | 0.95 | scene emissivity | used | entry |

### Table: imu 

| Path | Kind | A | B | Name | State | Reader |
|---|---|---|---|---|---|---|
| 1 | varint | 2 | 2 | completion code (2 complete, 4 cut short) | used | entry |
| 2 | varint | 3 | 3 | entry type (1 scan, 2 image, 3 IMU) | used | entry |
| 3 | varint | 93..3304 | 4502 | entry id | used | entry |
| 4 | varint | 1..40 | 1525 | sequence number | used | entry |
| 5 | varint | 1771675334..1793801841 | 1798473817 | time, Unix seconds | used | entry |
| 9.1 | float64 | -0.0432843..0.0434259 | -0.0221504 | tilt X, rad | used | imu |
| 9.2 | float64 | -0.0331882..0.0493496 | 0.0134695 | tilt Y, rad | used | imu |

### Table: sequence 

| Path | Kind | A | B | Name | State | Reader |
|---|---|---|---|---|---|---|
| 1 | varint | 1..40 | 1525 | sequence number | used | sequence |
| 2.1 | varint | 1771675218..1793801743 | 1798473710 | start, Unix seconds | used | extras |
| 2.2 | varint | 104917000..973032000 | 126183000 | start, nanoseconds | used | extras |
| 3.1 | varint | 1771675443..1793801857 | 1798473932 | end, Unix seconds | used | extras |
| 3.2 | varint | 12429000..993312000 | 816052000 | end, nanoseconds | used | extras |
| 4.1 | varint | 1793784165..1793801743 | 1798473710 | unknown time 40-57 ms before start, Unix seconds | unread |  |
| 4.2 | varint | 101838000..932317000 | 69140000 | same, nanoseconds | unread |  |
| 6 | varint | 28..84 | 84 | photos planned | unread |  |
| 7 | varint | 28..84 | 84 | photos recorded | unread |  |
| 8 | varint | 10 | 10 | thermal frames planned | unread |  |
| 9 | varint | 6..10 | 10 | thermal frames recorded | unread |  |
| 10 | varint | 11533040..96112350 | 91265052 | scan bytes planned, unpacked | unread |  |
| 11 | varint | 75177..92029965 | 91265052 | scan bytes recorded, unpacked | unread |  |
| 12 | varint | 3..7 | 7 | status code (7 complete) | unread |  |
| 13.1.1 | varint | 1 | 1 | camera id | used | sequence |
| 13.1.2.2 | float32 | 64 B, -0.57358..1 | 64 B, -0.578454..1 | camera pose, 4x4 float32 | used | sequence |
| 13.1.2.3 | float32 | 64 B, -2..2.48909 | 64 B, -2..2.51076 | projection matrix, 4x4 float32 | used | sequence |
| 13.1.2.4 | float32 | 40 B, -5.16748..8.10819 | 40 B, -2.98482..1.77016 | lens parameters, 10 float32 | used | sequence |
| 13.1.2.5 | float32 | 64 B, 0..1 | 64 B, 0..1 | unknown, 16 float32, same for all cameras | read | sequence |
| 13.1.2.6 | bytes | 2592 B, 13..17 | 2592 B, 13..16 | table with one byte per sensor column | used | sequence |
| 13.1.2.7 | float32 | 9240 B, 0..32 | 9240 B, 0..32 | vignetting grid, 6 + 24x32x3 float32 | used | sequence |
| 13.1.2.9 | float32 | 64 B, -1.12911..1.6472 | 64 B, -1.12911..1.6472 | colour matrix, 4x4 float32 | used | sequence |
| 13.2 | varint | 2 | 2 | unknown, constant 2 | unread |  |
| 13.3 | string | (serial) | (serial) | camera calibration: serial number | unread |  |
| 13.4.1 | varint | 1647937899 | 1673252022 | camera calibration: Unix seconds | unread |  |
| 13.5 | string | v2.1.0,APS_03,APS_SW_1.2.19 | v2.1.1,APS_02,APS_SW_1.2.26 | camera calibration: version text | unread |  |
| 13.6.* | message | | | device block at camera calibration time, same layout as 15.* | unread |  |
| 13.7 | empty | empty | - | empty | unread |  |
| 14.1.1.1 | float32 | 8 B, 0..3.14172 | 8 B, 0..3.14109 | beam direction m1, rad | used | scanner_calibration |
| 14.1.1.2 | float32 | 8 B, 0..0.000447026 | 8 B, 0..0.000637712 | beam direction m2, rad | used | scanner_calibration |
| 14.1.1.3 | float32 | 8 B, 0..0.785309 | 8 B, 0..0.785474 | mirror angle, rad | used | scanner_calibration |
| 14.1.1.4 | float32 | 8 B, 0..1.57191 | 8 B, 0..1.57162 | mirror axis to head axis, rad | used | scanner_calibration |
| 14.1.1.5 | float32 | 8 B, -2.3248..0 | 8 B, 0..1.72933 | mirror zero, rad | used | scanner_calibration |
| 14.1.2.7.1 | float32 | 139.4 | 144.1 | meaning unknown | unread |  |
| 14.1.2.7.2 | float32 | 0.7 | 0.7 | meaning unknown | unread |  |
| 14.1.2.7.3 | float32 | 29.38 | 28.13 | meaning unknown | unread |  |
| 14.1.2.7.4 | float32 | 107.4 | 115.3 | meaning unknown | unread |  |
| 14.1.2.7.5 | float32 | 8 B, 0.272334..1.53201 | 8 B, 0.302228..2.1603 | meaning unknown | unread |  |
| 14.1.2.11.2 | float32 | 0.031326 | 0.0268016 | base distance, m, parity 0 | used | scanner_calibration |
| 14.1.2.11.3 | float32 | 12 B, 0..0.0108527 | 12 B, 0..0.0115768 | range step per gain mode, parity 0 | used | scanner_calibration |
| 14.1.2.11.4 | float32 | 128 B, 0..4 | 128 B, 0..4 | cyclic range table, x, parity 0 | used | scanner_calibration |
| 14.1.2.11.5 | float32 | 128 B, -0.0124817..0.0122919 | 128 B, -0.0115732..0.0118845 | cyclic range table, y, parity 0 | used | scanner_calibration |
| 14.1.2.12.2 | float32 | 0.0395469 | 0.0331913 | base distance, m, parity 1 | used | scanner_calibration |
| 14.1.2.12.3 | float32 | 12 B, 0..0.0196231 | 12 B, 0..0.0157408 | range step per gain mode, parity 1 | used | scanner_calibration |
| 14.1.2.12.4 | float32 | 128 B, 0..4 | 128 B, 0..4 | cyclic range table, x, parity 1 | used | scanner_calibration |
| 14.1.2.12.5 | float32 | 128 B, -0.0116006..0.00966966 | 128 B, -0.0123746..0.00800106 | cyclic range table, y, parity 1 | used | scanner_calibration |
| 14.1.2.17 | float32 | 8 B, -1.8013e-09..5.5155e-06 | 8 B, -1.31132e-10..5.04996e-07 | meaning unknown | unread |  |
| 14.1.3.2 | float32 | 8 B, 0..0.00664 | 8 B, 0..0.00664 | beam offset forward, m | used | scanner_calibration |
| 14.1.3.3 | float32 | 8 B, 0..0.00664 | 8 B, 0..0.00664 | beam offset up, m | used | scanner_calibration |
| 14.1.5.1 | float32 | 34.1 | 20 | meaning unknown | unread |  |
| 14.1.5.2 | empty | - | empty | meaning unknown | unread |  |
| 14.1.5.2.1 | varint | 1647936026 | - | meaning unknown | unread |  |
| 14.1.5.3 | varint | 230825 | 230825 | clock delay, mean mirror speed, ticks | used | scanner_calibration |
| 14.1.5.5 | varint | 230748 | 230748 | clock delay, single shots, ticks | used | scanner_calibration |
| 14.2 | varint | 1 | 1 | meaning unknown | unread |  |
| 14.3 | string | (serial) | (serial) | scanner calibration: serial number | unread |  |
| 14.4.1 | varint | 1647937684 | 1673251915 | scanner calibration: Unix seconds | unread |  |
| 14.5 | string | v2.1.0,APS_03,APS_SW_1.2.19 | v2.1.1,APS_02,APS_SW_1.2.26 | scanner calibration: version text | unread |  |
| 14.6.* | message | | | device block at scanner calibration time | unread |  |
| 15.1.1 | string | BLK360-(serial) | BLK360-(serial) | device name | used | sequence |
| 15.1.2 | string | (serial) | (serial) | serial number | used | sequence |
| 15.1.3 | string | 850000 | 850000 | unknown, '850000' | unread |  |
| 15.2.1 | string | Linux 4.4.221... | Linux 4.4.221... | kernel version | read | sequence |
| 15.2.2 | string | v2.1.0 | v2.1.1 | firmware version | used | sequence |
| 15.2.3-9 | string | 1.2.2.19, 0.52.0, 1.50.0, 1.0.18060, 1.6.5, 0.36, 2.1.0 | same except 1.52.0, 2.1.1 | component versions | unread |  |
| 15.3.6 | string | V1 | V1 | hardware revision | used | extras |
| 15.3.1-5, 7, 8 | string | D C D B D B C | D D E B G B C | hardware revisions | unread |  |
| 16.1 | varint | 6..7 | 6 | image mode code | unread |  |
| 16.2 | varint | 6 | 6 | image format code | unread |  |
| 16.3 | varint | 3 | 3 | exposures per position | unread |  |
| 16.7 | varint | 92 | 92 | unknown, constant 92 | unread |  |
| 16.8 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 16.9 | varint | 1 | 1 | unknown, constant 1 | unread |  |
| 16.11 | float32 | 4 | 4 | exposure ratio of the bracket | unread |  |
| 16.13.1 | varint | 2 | 1 | emissivity setting code | unread |  |
| 16.13.2 | float32 | 0.05 | 0.95 | scene emissivity | unread |  |
| 18 | string | (text) | (text) | setup name | used | sequence |

## Reproducing

```sh
BLK360TOOL_INVENTORY_DATA=/path/to/raw pytest tests/test_proto_inventory.py
```

The real-data tests check that no unlisted field occurs, that the counters
match the files, that the exposures follow 7.4 and 7.11, and that the unpacked
byte count matches field 11.
