# Development notes (historical research log)

These notes document the black-box format work behind v0.1.0. References to
`work/agent_*.py` or probe scripts are to scratch scripts that were used
during research and removed from the published tree. Current code lives in
`src/blk360tool/`; current usage is in `README.md`.

# Checkpoint — 2026-12-21 (context saved; updated after Dec 21 probing)

Black-box attempt: `raw/` → `target/` E57, from bytes only.
No converter yet. This file is the resume point; `README.md` has the rules.
**Keep this file updated as work progresses** (user request, Dec 21).

## Status at a glance (2026-12-21)

- **E57 header + XML cleaning: SOLVED** (see below).
- **E57 binary payload: SOLVED** (see "E57 payload — decoded" below).
  `work/payload.py` walks blocks; fields 0–3 float32, 4–6 uint8,
  7 = 12-bit LSB continuous bitstream (row), 8 = 13-bit LSB continuous
  bitstream (col). Verified 1.0 match vs oracle for first 18,000 points.
- **Raw side: PARTLY mapped, point payload still open.**
  `raw/dataentry_1771.bin` record framing decoded (`work/t9.py`):
  records from offset **0** (first 3 records are a header: types 6/8/7,
  lens 8/16/969; the old offset-1017 start just skipped them),
  `[type][08 01 02|08 01 01][u32 LE len][payload]`. Walk ends exactly
  at EOF: 23,859 records — type 2 ×2630, type 4 ×19411, type 9 ×1815,
  plus header types 6/8/7 ×1 each. Types 2/4 = 12-byte encoder entries
  (float32 angle, u32 counter, u32 channel); 9 = point payloads
  (17-byte header + data). 1815 type-9 payloads, ~27.9 KB each,
  50.6 MB total; oracle has 6,476,266 points ⇒ ~3568 points/payload
  (~7.8 B/point). Header bytes 0–16 partially understood (byte 0 steps
  +0x10, bytes 1–3 counter stepping exactly 316,035, byte 4 = group
  every ~53 payloads, bytes 6/11 nibble flags, bytes 7/9/12/14 doubling
  pairs, bytes 15/16 counter-like). The point-data encoding (from
  byte 17) is **not yet decoded** — many prefix-code / fixed-width /
  adaptive / trie sweeps failed (see below).
- **Interleaving:** first 823 records before first type-9 are type 2/4
  only (6144 type-2 + 724 type-4 entries); between successive type-9s
  only ~10–13 records (9–12 type 4, 1–2 type 2). Type-9s are buffered
  dumps, not per-encoder-step. Total encoder entries 187,731 vs
  6,476,266 points ⇒ ~34.5 points per encoder entry, so az/el are
  probably implicit/interpolated from the encoder stream, not per-point.
- **`.proto` files decoded** (`work/proto_dump.py`, generic wire-format
  dumper): `dataentry_1771.proto` (46 B) = f1=2, f2=1, f3=1771 (scan),
  f4=24 (seq), f5=1793797870 (timestamp), f6=53052316 (== .bin size,
  confirms mapping), f8 nested with f1=2753, f2=5400, floats 3.26 and
  2π. `datasequence_24.proto` (38,139 B) = seq 24, station entries
  (timestamps + counts), f13 = repeated station/calibration blocks
  (float arrays; the old "0x0e/0x0f region" was inside float arrays),
  device info (serial 3503859, firmware v2.1.0/v2.1.1, Linux 4.4.221),
  calibration angles (π, π/4, π/2, …), f18="SetUp015". Metadata only —
  no point-data encoding parameters found.
- Oracle: `/tmp/oracle.npz` (regenerable from smallest E57 via pye57;
  keys X,Y,Z,I,R,G,B,row,col,rng,el,az; 6,476,266 points, E57 order =
  row-major). `/tmp/target_smallest.npz` similar. These are /tmp caches,
  not committed — rebuild if lost.

## Repo state

- `blk360-blackbox-scratch/` — git repo, **no commits yet** (as of this checkpoint).
- `raw/` (6,652 files, 5.8 GB) and `target/` (66 files, 13 GB) are copied
  from `blk360blackbox/` and gitignored. Do not edit them.
- `work/` — probe scripts and derived artefacts (see below).
- Python: system `python3` has no numpy. Use `uv run --with numpy python3 …`
  (numpy 2.5.5 verified). No other packages installed yet.

## Data inventory (from filenames only — contents still to confirm)

- `raw/dataentry_1..3307` — one `.bin` + one `.proto` each (3,307 stems).
  First bytes seen: `dataentry_1.bin` starts JPEG magic `\xff\xd8\xff\xee` /
  `Adobe`; `.proto` files start with protobuf-style varint bytes.
- `raw/datasequence_*.proto` — 38 files: 1–12, 14, 15, 17–40
  (13 and 16 absent). 11 and 12 are ~1.2 KB; the rest ~37–38 KB.
- `target/` — 33 scans × 2 variants (`blk360_seqNNN_scanNNNN.e57` and
  `…_thermal.e57`), seqs 1,2,3,4,5,7,8,9,10,14,17–39.
  Scan numbers step by ~96 (96, 192, 288, 384, 480, 633, 729, … 3211).
- Smallest pair (starting point): `blk360_seq024_scan1771.e57`
  (144,318,464 B) and `…_thermal.e57` (144,300,032 B).
  Likely raw hint: `raw/datasequence_24.proto` (37 KB) — **unconfirmed**.

## E57 header (all 66 targets — see `work/headers.tsv`)

First 8 bytes: ASCII `ASTM-E57`. Then uint64 LE at offsets 8,16,24,32,40,48,56:

```
[1, file_size, xml_offset, xml_size_field, 1024, 1, last_field]
```

- `hdr[1]` == actual file size in every file.
- `hdr[2]` == XML offset (binary payload is bytes 64 … xml_offset).
- `hdr[4]` is always 1024, `hdr[5]` always 1.
- `hdr[3]` (xml_size_field) is **not** the raw tail length:
  `file_size - (xml_offset + hdr[3])` is 1,500–2,500 B in every file.
  It **is** the length of the *cleaned* XML document (see below).
- `hdr[6]` (last_field) is close to, but not equal to, the cleaned binary
  length (see payload section).

## Corruption / cleaning rule (empirical, all targets checked for XML)

Every 1024-byte block has its **last 4 bytes** (absolute offset mod 1024
in 1020–1023) overwritten with garbage. This affects the whole file,
binary payload and XML alike.

Cleaning = keep only bytes with `(absolute_offset % 1024) < 1020`.

For the XML region, cleaning must run from `xml_offset` to **EOF** (not
to `xml_offset + hdr[3]`), then take the first `hdr[3]` cleaned bytes:

- Smallest normal: cleaned-to-EOF = 395,996 B; first 395,396 B parse as
  XML; `</e57Root>` ends at cleaned offset 395,395. The remaining 600 B
  are trailing duplicate/fragment `vectorChild` data, not part of the doc.
- Smallest thermal: cleaned-to-EOF = 377,636 B; first 377,544 B parse;
  `</e57Root>` ends at cleaned offset 377,539.
- `work/dump_xml.py` is **wrong** in this respect: it cleaned
  `xml_offset … xml_offset+hdr[3]` (raw range) → 393,852 B, parse fails
  "unclosed token: line 6043". Fix it to clean to EOF, then slice.

Derived artefacts saved (regenerable, gitignored):
`work/smallest_cleaned.xml` (cleaned to EOF), `work/smallest_xml_tree.txt`
(5,612-line element dump of the first 395,396 cleaned bytes).

## Target XML — smallest pair (normal variant)

- `e57LibraryVersion`: `pye57-0.4.19`; namespace `urn:blk360tool:e57:1.0`.
- `data3D`: 1 `vectorChild`, name `BLK360 seq 24 scan 1771`.
- `indexBounds`: rowMaximum 2755, columnMaximum 5399 (minima empty).
- `intensityLimits`: intensityMaximum 1. `colorLimits`: max 255 each.
- `cartesianBounds`: x [-73.5019237, 17.4686662], y [-13.6834232, 40.1111005],
  z [-53.6035666, 69.6223867].
- `pose.rotation`: w 0.9999703214, x -0.00553909166, y 0.00535488164, z empty;
  translation all empty.
- `acquisitionStart` 1.47783281356060505e+09, `acquisitionEnd`
  1.47783308996952891e+09. `temperature`/`relativeHumidity`/
  `atmosphericPressure` empty.
- `points`: `CompressedVector`, `fileOffset="48"`, `recordCount="6476266"`.
  Prototype fields, in order:
  `cartesianX/Y/Z` (Float, precision `single`),
  `intensity` (Float, single),
  `colorRed/Green/Blue` (Integer 0–255),
  `rowIndex` (0–2755), `columnIndex` (0–5399).
  Prototype carries first-point values for X/Y/Z only:
  (-28.016628, 13.213839, 8.0094099); other prototype fields empty.
- Sensor: `BLK360 G1`, serial `3503859`, firmware `2.1.1`, hardware `V1`.
- `blk360:imu`: sequenceNumber 24, imuEntry 1769, timestamp 1793797756,
  8 stations, 50 Hz raw samples, `sampleTimeFine` 10 kHz.
- `colour` section follows `imu` (thermal variant differs here — not yet diffed).
- Many XML elements are genuinely empty (`<x type="Float"/>`) — pye57
  writing unset fields, not a cleaning artefact.

## E57 payload — decoded (2026-12-21)

- Payload = bytes 64 … `xml_offset` (143,920,912 for smallest pair).
  Cleaned (strip last 4 B per 1024 block): length 143,358,660 —
  16 B less than `hdr[6]` (143,358,676). Ratio 22.136 B/record
  (6,476,266 records).
- Block walk (`work/payload.py`): first block at cleaned offset 16.
  Header = 12 × uint16 LE: `[1, block_len, 9, len(f0), …, len(f8)]`
  (9 field lengths). Next block at `hoff + h[1] + 1`. 2879 blocks,
  2250 points each (last block partial). Field lengths in block 0:
  9000, 9000, 9000, 9000, 2250, 2250, 2250, 3374, 3656.
- Fields 0–3: float32 LE X, Y, Z, intensity — verified vs oracle
  (first values -0.796742, -0.0012974, -1.37745, 0.242973).
- Fields 4–6: raw uint8 R, G, B (1 byte/point).
- Field 7 (row): **continuous bitstream across blocks**, 12-bit
  LSB-first values (bit 0 of byte 0 first). Field lengths alternate
  3374/3376 bytes because the last value of a block is truncated at
  the byte boundary and its remaining bits appear at the start of
  the next block's field. Concatenating all field-7 bytes and
  decoding 12-bit LSB values gives row exactly (18,000/18,000).
  Width 12 = bits needed for rowMaximum 2755.
- Field 8 (col): same scheme, **13-bit** LSB-first values
  (colMaximum 5399). Concatenated decode matches oracle 18,000/18,000.
- So the E57 side is fully readable with `work/payload.py` + the
  bitstream rule above. Widths are presumably `ceil(log2(max+1))`
  per field — confirm on other files before generalising.

## Raw side — framing decoded, point payload open (2026-12-21)

- `work/t9.py`: records start at offset **0** in `dataentry_1771.bin`
  (first 3 records: types 6/8/7, lens 8/16/969). Framing:
  `[type byte][08 01 02 or 08 01 01][u32 LE length][payload]`,
  next record at `pos + 8 + len`. Walk ends exactly at EOF.
  23,859 records: type 2 ×2630, type 4 ×19411, type 9 ×1815,
  plus header types 6/8/7 ×1 each.
- Types 2/4 payloads: 12-byte entries `(float32 angle, u32 counter,
  u32 channel)` — encoder azimuth (type 2) / elevation (type 4).
- Type 9 payloads: 17-byte header + point data. 1815 payloads,
  lengths 25,315–30,593 (mean 27,883), total 50,607,679 bytes.
  6,476,266 oracle points / 1815 ≈ 3568 points/payload.
- Type-9 header (first 40, see `probe_header2.py` output):
  byte 0 steps +0x10 mod 256 (low nibble 8); bytes 1–3 = counter
  (increments ~316k); byte 4 = group, increments every ~53 payloads
  (1,2,3,…); byte 5 = 0; byte 6 ∈ {0x10,0x30,0x50}; byte 10 = 1;
  byte 11 ∈ {0x80,0xa0,0xc0}; bytes 7,9,12,14 show doubling pairs
  (byte12 ≈ 2·byte7, byte14 ≈ 2·byte9+1 mod 256); bytes 15,16
  look like a counter/checksum (byte 16 steps +131 mod 256 in
  early probes — verify). Header meaning not fully pinned down.
- Point data (byte 17+): **not decoded**. Failed so far (Dec 21):
  gamma/delta/Rice/unary prefix sweeps (`prefix.py`, `prefix_sweep*.py`,
  `probe_firstvals.py`, `probe_gamma_full.py`, `probe_kprefix.py`,
  `probe_adaptive.py`); fixed-width bit scans 4–16 bits, LSB/MSB,
  field-major chunks and sliding windows (`probe_fieldmajor.py`,
  `probe_fixedwidth*.py`, `probe_planes.py`); byte-period consistency
  tests period 5/7 (`probe_consistency.py`); nibble streams
  (`probe_nibstreams.py`); deterministic-prefix trie segmentation
  (`probe_trie*.py`); header-vs-oracle rank correlations
  (`probe_header_rank.py`, `probe_header_bytes/joint.py`);
  payload-length vs oracle-window correlations
  (`probe_seqmap*.py`, `probe_groupmap.py`, `probe_encwin.py`).
  Payload 0 data starts: `8a 68 24 03 02 8a a8 53 54 61 18 00 76 d6
  56 09 11 06 d8 55 81 10 06 d8 34 03 0e 46 b8 54 06 50 …`
- Data byte stats (first 20 payloads, byte 17+): bit frequencies by
  bit position [0.221, 0.319, 0.368, 0.239, 0.516, 0.326, 0.396, 0.220]
  — bit 4 is a fair coin, others biased low; 77.9% of bytes even.
  Lo-nibble dist: 0:29.5%, 4:14.8%, 2:9.4%, 8:8.5%, 6:7.1% (77.9%
  even); hi-nibble: 0:17.3%, 1:14.8%, 5:14.1%, 4:8.4%, 2:8.3%, 3:7.9%.
  Hi/lo dependent (corr −0.074): hi=5 ⇒ lo mostly ≤8; lo=4 ⇒ hi ∈
  {0,1,3,5,7,9}. Strong low-3 transitions: cur=2 → next=0 at 82%,
  cur=4 → next=0 at 70%. Bit lag-2 autocorrelation +0.10, lag 24
  +0.076. No fixed byte period (P(equal) at lags 1–200 all ~0.02–0.05).
  `probe_fw_full.py` (fixed-width 6–17 bits, LSB/MSB, starts 17/33):
  no hit; w=6 anomalous (P(v=0)=0.112, med|zz|=8) but likely just
  bit-bias artefact — needs entropy-vs-shuffled-baseline test.
- Oracle order is row-major (row nondecreasing, col increasing within
  row); raw order is presumably encoder (az/el) order — mapping
  payload → oracle points must be established via az/el, not assumed
  sequential (sequential-chunk tests in `probe_seqmap.py` were weak).
  Oracle az/el are essentially continuous (6.1M unique el values) —
  type-9 likely carries per-point angles or timestamps, not just
  rng/colour. Type-2 first angle 0.5851, step 0.10867 rad, counter
  step 57600; type-4 first angle 6.1595 (≡ −0.1237 mod 2π), counter
  step 500,000, angle drifting slowly over 0..2π.
- **Dec 21 (later) token findings:** byte-pair enrichment analysis
  found fixed tokens: `00 4b 7b` (1279× in first 20 payloads; 0x4b
  only follows 0x00, 0x4b→0x7b at 56.5%, then a byte with low nibble
  6/e), `00 14 xx` (xx a multiple of 16), `00 50 4b`, `00 d0 4b`.
  Bytes with low nibble 0 never follow 0x00; after 0x00 the next
  byte's low nibble is 4 (49.5%) or 10 (15.3%). Low nibble predicts
  next byte (MI 0.61) vs high nibble (0.27); next high nibble is
  ~independent of current high nibble (MI 0.026). Bit-plane linear
  complexity is maximal (no LFSR/XOR mask). Low-k prefix + high-bit
  data brute force (k=2,3, all terminal sets) shows no signal vs
  shuffled null. High-k prefix + low-bit data brute force (k=2,3)
  also no signal. Top bytes are all multiples of 4 (low2=0: 55%);
  low2=1 and low2=3 behave identically in transitions (bit1 is the
  operative flag).
- **Dec 21 (evening) payload-boundary structure:** the first and last
  ~6 bytes of every type-9 payload have position-dependent
  distributions (interior is stationary). First data byte: low
  nibble 4 (36%) / 2 (23%) / 6 (10%) / 10 (8%); low nibbles 8 and
  14 NEVER occur. Second data byte: low nibble 0 (41%) / 8 (35%),
  and it is strongly determined by the first byte (H(byte1|byte0)=
  3.52 vs H(byte1)=6.18): byte0 lo=4 → byte1 lo=0 (92%), lo=2 →
  byte1 lo=8 (95%), lo=6 → byte1 lo=8 (77%), lo=0 → byte1 hi=0
  (86%). Last byte: hi nibble 0 (57.5%), 1/4/5 (13% each); hi
  nibbles 8-13 NEVER occur. This looks like a bitstream with a
  reset at the start and a flush at the end, but no fixed-width /
  prefix / length-coded / nibble-plane / interleaved assembly of
  the first pair matched an oracle field (best: (b1hi,b0hi) vs R
  KS=0.21, still no). Byte conditional entropy: H(next|prev 1)=
  5.65, H(next|prev 2)=3.32 (biased; with min_count=20, 4.38),
  H(next|prev 3)=4.28 — roughly second-order Markov. BPE merges
  just pair frequent bytes (00,14), (50,14), (00,34), (00,4b),
  (00,4b,7b). Chaining transforms (XOR/diff with prev byte/nibbles)
  increase entropy — the stream is already entropy-coded.
  Encoder: type-2 records are all 768 B (64 entries, angle step
  +0.10867 rad, channels 0/1/2); type-4 records are 12 B (1 entry,
  counter step 500k, angle drifting slowly, wraps 2π) — type-2 is
  the fast axis, type-4 the slow axis. Oracle az covers -π..π,
  el -1.18..1.56 rad (-68°..90°).

- **E57 reader DONE (2026-12-21 evening):** `work/e57read.py` reads
  header, cleans XML (to EOF then slice hdr[3]), walks payload blocks
  and decodes fields 0-3 float32, 4-6 uint8, 7 row / 8 col via
  LSB-first continuous bitstreams with widths from XML
  (ceil(log2(max+1))). Verified EXACT (all 9 fields) vs oracle on
  `blk360_seq024_scan1771.e57`; works on seq001/scan96 and
  seq003/scan288 (rowMaximum 2754 → still 12 bits, colMaximum 5399 →
  13 bits; counts match recordCount). `dump_xml.py` still has the old
  wrong clean-range bug — use e57read.py instead.

- **First byte pair structure (strongest lead):** in the first two
  data bytes, byte1's low nibble ≈ (byte0's low 2 bits) << 2 when
  byte0 bit0=0 (72% overall; 92% for lo=4, 95% for lo=2, 77% for
  lo=6). I.e. bits 8-11 of the stream = 0000 if bits 0-1 = 00
  (85%), = 1000 if bits 0-1 = 01 (84%); bits 8-11 are free when
  bit0=1. This mirroring is unique to the (+0,+1) pair (later pairs
  decay to interior levels). Last byte: hi nibble 8-13 never occurs
  (flush). Byte stream is a second-order Markov-ish entropy code,
  not a simple prefix code (all prefix/varint/fixed-width/nibble-
  prefix/length-coded sweeps vs shuffled nulls are flat; BPE just
  pairs frequent bytes; chaining transforms increase entropy).
  No float16/integer/float32 structure in 4-byte groups; no row
  periodicity. First value assemblies (hi-hi, 12-bit, Gray, interleave,
  (b0>>2)|((b1>>2)<<6), etc.) do not match oracle fields (best KS
  ~0.21-0.23 vs R/rng_mm, still no).

## Dec 21 (later) — geometry, clocks, grid, header, range quantum

Big structural progress, type-9 byte encoding still open.

### Oracle geometry is EXACTLY separable in (row, col)

Z is up (`blk360:imu/gravityUp` ≈ (-0.0107,-0.0111,0.9999) = +Z).
Direction of point (row,col):
  d = cos(beta)*u(alpha) + sin(beta)*zhat,  u(alpha)=(cos a, sin a, 0)
  alpha(row) = 0.002 + 0.001162*row       (slow axis; residual ~0.0003 rad,
                                           constant within a row, smooth drift)
  beta(col)  = -0.381957 - (2*pi/5400)*col (fast axis; residual UNIFORM in
                                           ±step/2, constant within a row,
                                           random phase per row)
So: X=rng*cos(beta)*cos(alpha), Y=rng*cos(beta)*sin(alpha), Z=rng*sin(beta),
rng=|XYZ|.  E57 row/col are the rounded grid indices (5400 cols/rev; 2756
rows).  Row 0 is horizontal great circle (beta=0 -> all dirs in XY plane),
el/az in oracle.npz are NOT the scanner angles (they are atan2(Y,X)/asin(Y/r)
style) — ignore oracle el/az, use the (alpha,beta) above.
The per-row random beta phase (±half col step) means the raw shots are on
the col grid (5400/rev, spacing exactly step) but each row's start phase is
uniform random; no duplicate (row,col) except 9025 collisions (0.14%).

### Grid / shots / payloads

- Grid = 2756 rows x 5400 cols = 14,882,400 cells. 1815 payloads ->
  ~8200 shots/payload; row-major order == time order (1 mirror rev per row).
- Payload lengths 25.3-30.6 KB (mean 27.9 KB, std 1.1 KB) nearly constant
  across all 33 scans (B/pay 24.7-28.8 KB) although points/payload varies
  3568-6408 and B/pt 3.8-7.8 across scans => payloads are fixed-time chunks,
  ~8200 shots each (all shots encoded, incl. ones E57 later drops).
- Across scans: B/pay = 30792 - 0.869*pts_per_payload (r=-0.73): valid
  cells ~3.76 B, invalid ~4.62 B (invalid/no-return data is noisier).
  Within a scan corr(L, valid_count_in_window) ~ -0.6; weak corr with
  range-delta stats. Class A regions correlate with small |drange| (r~-0.21
  for P(lo=0)) and class C with large |drange| (+0.20): the stream is a
  delta-coded range (and intensity) stream whose statistics vary with scene.

### Clocks / counters (exact)

- Type-9 header bytes 0-3 = u32 LE counter C, step ~80,905,000 per payload
  (jitter ±80, std 32), wraps mod 2^32.  C/16 == the encoder counter
  (T2/T4 fields): ratio exactly 16.0002.  T2 (fast axis) entries: 64 per
  record, counter step 57,600, angle step 0.108666 rad (57.82/rev),
  168,320 entries total; T4 (slow axis) entries: step 500,000, 19,411 total,
  angle sweeps -0.1237..3.2624 rad (3.386 rad).  "channel" field in T2/T4
  entries is the high bits of a 34-bit counter (ch0/ch1 each cover one
  2^32 wrap; continuous across ch).
- E57 acquisition duration 276.4089 s == payload C span / 531.25 MHz
  (146.8427e9 ticks) -> **header clock 531.25 MHz**; encoder clock
  33.203 MHz.  Payload interval = 152.291 ms = 5,056,562 enc ticks =
  1.518 mirror revolutions.  1815*1.518 = 2755.7 rows == 2756 rows.
- Header bytes 15-16 = u16 counter stepping 33,573 per payload (std 32,
  wraps mod 65536); low nibble of h15 = (h10<<1)|bit0 where h10 is a 3-bit
  field (1,2,3,4,6) and bit0 random => header is bit-packed.  h16-h1 = 38/39
  (carry) because both counters' byte-1 step ≡131 mod 256 (coincidence).
- Header bytes 7..16 are bit-packed and have a *duplicate shifted copy*:
  h12 ≈ 2*h7 + small even delta (corr 0.86), h14 ≈ 2*h9+1+delta (corr 0.83
  with 2*h9), h15 low nibble = 2*h10+bit, h6 bits5-6 == h11 bits5-6
  (h6=0x10/0x30/0x50 -> h11=h6+0x70=0x80/0xa0/0xc0); h8,h13,h16 uniform
  and uncorrelated (h13 even).  h7 = 7-bit geom-ish; h9 8-bit.
  Mode h6 = 3 values (plus +0x80 in seq1) and sets the first data byte's
  low nibble: 0x10->2, 0x30->6/12, 0x50->4/10 (seq1 h6=0x90/0xb0/0xd0 same
  with b18 lo=0 vs 8 in seq24/5).  Mode effect on byte stats decays over
  ~1000 bytes (adaptive-model init?).  No header field correlates with the
  oracle boundary point values (tried first/last valid cell).

### Range quantum (important)

E57 range is quantized: `rng` = k*Q + corr(direction) with
**Q = 0.000228666 m (0.228666 mm)**; global lattice found on the high-count
rng values (conc 0.53), same Q in all col sectors and for 15-22 m points;
lattice phase varies smoothly with col (±0.3 Q = ±0.07 mm) = calibration
correction.  Q corresponds to 1.5255 ps ToF (655.5 GHz) or 15 m/2^16
(0.09% off).  Raw range is an integer tick count (deltas ~±35 ticks along a
row, median |drange|=8 mm).  Intensity has NO lattice (1.72M unique) => an
analog/float value derived via calibration.  `datasequence_24.proto` f14
= scanner calibration (f1.f2.f11/f12 have 32-pt tables: f4=angles 0..4 rad
step 0.129, f5=correction curve ~0.001-0.04; f1.f2.f7 = 139.4, 0.7, 29.38,
107.4; f1.f1 = π, 0.00045, π/4, π/2, -2.3248; f1.f5 = 34.1 + counters
230825/230748 == dataentry rec0 type6!).  Dataentry rec0 type6 = 230748,
2823; rec1 type8 = 230748, 2823, 24.0, 103.0; rec2 type7 = same
calibration protobuf as f14.

### Type-9 data stream structure (still undecoded)

- Byte distribution: 78% even; bit freq [0.221,0.319,0.368,0.239,0.516,
  0.326,0.396,0.220]; lo nibble dist 0:29.5%,4:14.8%,2:9.4%,8:8.5%,6:7.1%,
  5:4.6%,1:4.5%,10:4.5%...; hi nibble dist 0:17.6%,1:14.5%,5:14.5%,4:8.5%,
  2:8.0%,3:7.7%...
- Bytes are stationary mod k (k=2..32) over interior bytes => byte-oriented
  stream (no fixed byte-aligned record length).  Stream is NOT a stationary
  bitstream (bit-position profile within byte strongly non-uniform), so
  codes are byte-aligned.
- HIGH nibbles are nearly i.i.d. (MI(hi_i,hi_i+1)=0.026); LOW nibbles form
  a strongly correlated Markov chain (MI(lo_i,lo_i+1)~0.41).  Bit2 (the
  0x4 bit of lo nibble) is by far the most autocorrelated bit across bytes
  (lag 1 0.11, 3 0.12, 4 0.12 in class A; bit1/bit2 lag 3 0.12/0.12 in C).
  => likely each byte = 4-bit code/state (lo) + 4 data bits (hi).
- Stream is NON-stationary at KB scale: regions of 3 statistical types
  (window classifier: A if P(lo=0)>0.36; C if P(lo=2)>0.17; else B):
  * A (smooth): lo 0:44%,4:22%,10:6%,8:4%...; lo=4 -> next lo=0 at 92%!
    lo=0 -> next lo=4 37%,10 9%,0 8.5%; lo=10 -> 0 57%/8 40%;
    lo=8 -> {0,4,5,6,7}; other lo -> 0 50-80%.  P(hi|lo=4) = odd hi
    (1:29%,3:21%,5:20%,7:8%,9:9%); P(hi|lo=0)= {0:23%,5:21%,...};
    P(hi|lo=8) ≈ uniform.  Typical bytes: 00 50 14 34 54 74 94 20 10 30...
    Typical bigrams [x0][y4]: 00 14, 50 14, 00 34, 00 54, 50 54, 50 34,
    14 00, 14 50...  lo-nibble stream split at zeros: mostly single
    nonzero nibbles (0,X) with X=4 dominant (1168), 10 (186), others ~75-110.
  * C (noisy): lo 2:26%,0:19%,8:13%,4:8%,5:7%,6:6%,7:4%...;
    {3,4,5,6,7} -> lo=2 at 43-76%; lo=2 -> lo=0 48% or 8 47%;
    lo=8 -> {4:21%,6:23%,5:20%,7:12%}; lo=0 -> {4,5,6,2,7}.  P(hi|lo=2) =
    decreasing 0..15 (0:19%,1:18%,2:16%,3:9%,4:8.5%... 8+: small);
    P(hi|lo=5,6,7)= {0,5} mostly; P(hi|lo=8)=uniform.  Top bytes: 02 12 22
    32 42 52 62 72 05 50 04 06 56 54 55 52 53 57 ...
    lo-nibble segments between zeros: length 5 dominant: (4,2,8,6,2),
    (5,2,8,6,2), (5,2,8,5,2), (7,4)... i.e. [a,2,8,b,2] a∈4..7,b∈3..7.
  * B intermediate (00 14 48 14 00 34 00 54 48 34 48 54 00 4b 7b ...).
  Frequent token `00 4b 7b` (~64/payload, always preceded by x0 and
  followed by y6 then {50,d0,06,0a,...}) and 3-byte patterns
  [small 00-05][lo][hi] where lo+hi<<8 ≈ 20k-43k (e.g. 00 4b 7b =0x7b4b
  =31563, 03 ae 9b = 0x9bae=39854, 04 5d 78=30813) — looks like
  0.1mm-range-like values (~3.0-4.0 m) or another 16-bit fixed-point.
  First data byte lo is set by header mode h6; second byte lo 8/0;
  first 2 bytes' low nibbles look like [mode bits][000][0/1].
  Last byte of payload: hi nibble 0..5 only (P(0)=0.22) => bit-buffer flush.
- Ruled out: zlib/raw-deflate/gzip/bz2/lzma/LZ4/snappy from offsets,
  bit0- or bit7-continuation varints, fixed-width bit packing (6..24 bits,
  all phases), 16-bit/float16 windows, Huffman-style prefix over bytes,
  header as CRC32/Adler32, simple mod-k record lengths, linear maps to
  oracle values, DTW alignment of class profile to E57 valid/gap (no
  correspondence: class profile does NOT track validity in row-major order,
  only weakly tracks |drange|).

## Next moves

1. Type-9 data encoding is the remaining blocker.  Best concrete leads:
   - byte = (4-bit code in low nibble, 4 data bits in high nibble);
     code grammar differs by region (A: 0<->4 cycle; C: {3..7}->2->{0,8});
   - look for the *meaning* of the [small][16-bit ~30-40k] triples and the
     00 4b 7b token in the class-A/B regions; test whether the 16-bit
     values are raw range ticks (Q=0.228666mm) or fixed-point angle;
   - test whether the stream is a *nibble-level* variable-length code
     (each code = 1-3 nibbles, first nibble = length/type) with the
     high nibble as data; use the range quantum Q to check decoded deltas;
   - header h7..h16: bit-packed state, h12..h15 ≈ 2×h7..h10 shifted copy;
     check if it is an initial predictor/seed (e.g. first/last shot values
     after calibration) rather than a checksum.
2. Once range/intensity per shot are decoded: map shots to grid cells
   (row = mirror step, col = head step, 5400 cols/rev, 2756 rows,
   ~8200 shots/payload starting at k*S), derive alpha/beta with the
   calibration tables (datasequence f14) and rng = k*Q + corr, write E57
   via work/e57write.py (already byte-identical on payload).  Verify on
   seq024/scan1771 oracle, then generalise to all 33 pairs (normal+thermal;
   colour from JPEGs/photo positions in XML, thermal from 160x120 Lepton
   frames, IMU metadata from datasequence f14/f13).
3. Map smallest pair to raw files — CONFIRMED: `blk360_seq024_scan1771.e57`
   ↔ `raw/dataentry_1771.bin`; proto f3=scan, f4=seq, f6=bin size.
4. After substantial work, ask Kasper whether to commit findings as a new
   skill/update in opencode-resources.

## Dec 21 (night) — 3-byte record structure, P/Q alternation, tokens

Saved progress after spawning 5 parallel subagents (bitfields, codecs,
oracle-alignment, tool/filters, colour/thermal). They write
`work/agent_*_findings.md` and `work/agent_*` files; do not edit NOTES until
they report.

New findings from my probing (all on `raw/dataentry_1771.bin` unless noted):

- **Payload -> time alignment confirmed:** payload k covers rows
  `k*1.5184610373672096 .. (k+1)*1.518461`, time order = row-major cells.
  Header C = 16 * enc_counter + offset, offset ≈ -4.356e9; enc clock ≈ 33.2 MHz
  (mirror rev = 2π/0.108666*57600 = 3,330,432 enc ticks = 100.29 ms; 2756 rows
  = scan duration 276.41 s). Type-4 slow angle at payload 0 ≈ 0.00284 rad ≈
  oracle alpha row 0 (0.00233). Type-2 entries: 2630 records × 64 entries,
  counter step 57600, angle step 0.108666 rad; type-4: 19411 entries, counter
  step 500000. Counters wrap mod 2^32 with channel field = high bits (34-bit).
  Encoder log has ~11 s before payload 0 and ~5 s after last payload.
- **Payload data stream = ~3-byte records + occasional 2/4-byte tokens.**
  Global byte marginals are stationary mod k (washed out because 2-byte tokens
  shift phase), but bit autocorrelation peaks at lag 24 bits (+0.076) and 48
  bits (+0.135). Long clean runs of consecutive 3-byte records exist (e.g.
  payload 1 bytes 9708..9852 = 48 records; payload 500 bytes 23294..23432 = 46;
  payload 0 bytes 8859..8928 = 23; payload 100 bytes 0..72 and 109..325).
  In nibble order (low nibble of each byte first: n0,n1,n2,n3,n4,n5):
  P = `[2, a, 8, b, c, d]`, Q = `[2, e, 0, f, g, h]`, strictly alternating
  P,Q,P,Q. So bits 0-3 = 2 constant, bits 8-10 = 0 constant, bit 11 alternates
  1/0 (P/Q), bit 18 ≈ 1 (0.96), bit 23 = 0. Over 3581 clean records:
  bits 12-17 uniform 0.5; n1 geometric-like (0 most common); n3 uniform 0-15;
  n4 mostly 4-7 (bit2=1) or 12-15 (bit3 sometimes); n5 P mostly 4/5, Q mostly
  0. Strong within-record bit corr only among {11,19,20,21,22}; bits 4-7 and
  12-17 uncorrelated. P vs Q bit means differ strongly in bits 19-22.
- **Tokens:** e.g. payload 500 byte 1026 = `0b 1a` (2 bytes, nibbles b,0,a,1)
  between P records; byte 1055 = `64 80 12 00` (4 bytes) acts as a Q record
  (nibble2=0) between P records; byte 1077..1080 `24 50 14 50` etc. Shifts are
  multiples of 2 bytes (4 nibbles). Candidate starts (nib0=2, nib2∈{0,8}) have
  gaps 6 nibbles most often, then 6+4k. First nibble of records varies in
  non-clean regions (4,0,5,...), so first nibble is not a fixed header.
- **Range lattice phase:** `frac(rng/Q)` alternates ±0.1 by col parity
  (even col +0.1, odd col -0.1) on top of a smooth col drift, so
  `k=round(rng/Q)` recovers the integer raw range ticks to ±1. Even/odd col
  parity suggests two interleaved measurement channels, matching the strict
  P/Q alternation in the stream. (Global row histogram of frac is broad due to
  smooth col drift + parity.)
- **Clean P/Q runs occur in specific value bands** (e.g. payload 500 byte 1005
  region: I*255 ≈ 8, rng ~0.85-1.76 m; payload 0 byte 8859 region: rng ~4 m,
  I*255 ~53; payload 100: rng ~4.7 m, I ~65). Consistent with fixed bits being
  high bits of encoded fields (or a magnitude-dependent code).
- **Header bytes 7..16:** bits of 40-bit first half duplicated at offset +41
  bits (1-bit left shift) in second half: bit i ↔ bit i+41 (corr up to 0.88),
  e.g. h12≈2*h7, h14≈2*h9, h15 low bits ≈2*h10, h11≈(h6&0x60)|0x80. h8,h13,h16
  uniform; h16 steps +131 mod 256 per payload. Mode h6 ∈{0x10,0x30,0x50}
  sequence looks like a cycling/bit-packed field, affects first data bytes.
  No direct match yet to encoder angles or oracle boundary values.
- **Tried/negative:** fixed-width smoothness scan all widths 2..48 and phases
  (LSB/MSB) — only byte-lag-3/6 effects; 16-bit nibble permutations; 8×8/6×8
  bit transpose; varints with any continuation bit; nibble-level varints;
  direct search for oracle range tick sequences (row 759 cols 4432+ ticks
  7607,7657,...) in payload 500 bitstream at strides 12-32 bits: no hit;
  correlations of candidate fields with oracle intensity/range over short
  runs were spurious (validity-mask driven).
- Oracle intensity is analog float (I*255 frac uniform, not exact 8-bit);
  1.72M unique values.
- datasequence proto f13 entries: f1=station index, f2=12144B embedded msg
  with 4x4 transforms/calibration, f6=2592 bytes (~0x0d-0x10 values),
  f7=2310 floats = 32,24,1/31,1/23 + 3×32×24 thermal calibration.
  dataentry rec0 type6=(230748,2823), rec1 type8=(230748,2823,24.25,103.0),
  rec2 type7=calibration proto.

## Dec 22 — exact E57 grid/timing model; tool agent done

- Tool/filter agent finished: `work/agent_tool_lib.py`, `agent_tool_cli.py`,
  `agent_tool_selftest.py`, `agent_tool_findings.md`; 66/66 target E57s verified
  (row width 11 bits for seq005/scan480, 12 otherwise; col always 13; block
  2250 pts; round-trips exact); 33/33 raw↔target pairs mapped; filters and
  e2e pipeline verified using oracle decode. Use these instead of rewriting.
- **E57 beta(col) exact:** beta(col) = -0.381957 - (2π/5400)*col. With
  elevation = arcsin(sin(beta_true)), per-row residual over all cols has
  std 0.0001 rad (~0.09 col). No random per-row beta phase (earlier note was
  wrong). alpha(row) = 0.002334 + 0.00116197*row (residual smooth ±0.0015 rad
  = calibration).
- **Shots are angle-locked:** mirror angle advances exactly 2π/5400 per shot;
  within-row slope residual <0.0001 rad over 5400 cols. Time order within row
  has col DECREASING: col(S) = (col0 - S) mod 5400 for global shot S (constant
  col0; col0=5400 ↔ (-S) mod 5400). S = 5400*row + ((col0-col) mod 5400)
  works: using type-2 stream to find time when raw mirror angle reaches
  beta(col)+2πk and type-4 stream for head alpha at that time, alpha matches
  oracle alpha(row) to ±0.004 rad with cycle offset koff≈+107 revs (encoder log
  has ~107 rows before the scan; encoder log spans 2911.032 mirror revs =
  168,320 type-2 entries × 57600 ticks, counter step exactly 57600; angle span
  18290.554 rad). Mirror speed wobbles slowly (angle residual vs linear fit
  ±1.7 rad over the log; rev avg 3,330,486 ticks). So shots/payload varies
  slightly (fixed 152.29ms chunks, ~8200 shots) — do NOT assume 8198
  shots/payload when aligning; use type-2/type-4 streams and payload C.
- **Payload 0 starts near row 0, col ~3479** (raw type-2 angle at
  enc0≈361.8-362.0M ticks; fast-axis calibration <0.0001 rad, slow-axis
  calibration ~0.001-0.004 rad). E57 scan duration 276.4089 s = 1815 payload
  steps (C clock 531.25 MHz, C = 16*enc + b, b ≈ -4.356e9).
- Range ticks k=round(rng/Q), Q=0.00022866554; frac(rng/Q) alternates
  +0.1/-0.1 by col parity plus smooth ±1Q drift across row.
- Subagents still running: bitfields, codecs, oracle-alignment, colour/thermal.
  Agent findings files: `work/agent_*_findings.md`.

## Dec 22 (later) — token framing solved; data bits still opaque

- **Exact type-9 token framing** (all 1815 payloads): every payload (after the
  17-byte header) tiles exactly into **8190 tokens**. Token length from low
  nibble of byte0: `LEN=[5,2,3,2,4,2,3,2,1,2,3,2,4,2,3,2]` (ctz + 2; nibble 8
  never occurs as a token start). Prefix = unary LSB-first `0^k 1` with
  `k=ctz` (L2..L4), L5 nibble0 has bit4=1 (prefix `00001`). Remaining data
  bits ~`7L+1` (L2=15, L3=22, L4=29, L5=35/36). Total 14,864,850 tokens.
- **Token -> cell mapping**: uniform token time within payload
  `t_j = t_pay[k] + (j+0.5)/8190*(t_pay[k+1]-t_pay[k])`,
  `theta=interp(t_j, c2, a2u)`, `col=round((beta0-theta)/step+C) mod 5400`
  (`beta0=-0.381957`, `step=2π/5400`, `C mod 5400 ~= 2394.79`),
  `row=round((interp(t_j,c4,a4u)-2π-a0)/rowstep)` with
  `a0=0.002334`, `rowstep=0.00116197`. Near/far scene boundary at
  row1 col~2870 aligns with token class transition (tokens ~2995-3007).
  Also tested an angle-locked per-payload mapping `col=(col0-j)%5400`
  (payloads have ~8190 tokens but payload start angle advances ~8198.6
  columns -> ~8.6-column gaps between payloads; cumulative 18.24 rad over
  1815 payloads). Both mappings give the same negative result below.
- **Token data bits are statistically independent of the mapped cell's
  T/I**: within nibble class (e.g. L3 nib2) linear R2 of T/I on all data
  bits ~0.02-0.05; HistGradientBoosting R2 ~0 even within a single payload
  or a single column across all 1815 payloads; token identity ANOVA
  within/total ~0.98 for T and I within nib2; fixed-column tokens are all
  unique despite T std 25 ticks / I std 7.7; MI(key,T) is finite-sample
  bias. Also negative: neighbor/2D residuals, MED/planar predictors,
  vertical/horizontal XOR deltas, GF(2)-linear solve (inconsistent),
  Gray code, float/mantissa, sin/cos & sawtooth periods 5..100k ticks,
  column-parity/channel split, per-payload XOR, bit-plane/continuous
  stream, Exp-Golomb first-code, 7-bit groups. Bit means are non-uniform
  and stable per class (e.g. nib2 data means
  `[0,0,.41,.41,.28,.11,.01,0,0,.51,.5,.51,.5,.5,.5,.46,.89,.15,.38,.11,.46,0]`),
  bit9 = column parity (99% vs col parity), bits16-20 differ between the
  two interleaved channels (P/Q). Only class/nibble (coarse range band)
  and a weak field A (byte0 high nibble, Spearman 0.14 vs T) carry
  cell-value information. Conclusion: token payload is a proprietary
  nonlinear/entropy/predictive code; `work/t9decode.py` still open.
- **Header bytes 7..16** are a bit-packed state: bits0..26 V duplicated
  at bits41..67 W (same bit means), bits68..79 X = 11-bit counter stepping
  ~99-104 per payload + alternating bit11; h6 (mode) determines first
  token nibble; h16 steps +131 mod 256. No correlation with oracle
  boundary/mean T/I.
- **Tool/colour state**: `work/agent_tool_lib.py` + `agent_tool_cli.py`
  verify 66/66 target E57s, filters (range/intensity/far-cluster/MAD/voxel/
  duplicates), e2e pipeline ready for a raw decoder; `agent_colour_lib.py`
  parses protos/cameras, decodes 12-bit JPEGs + thermal, projects points,
  seam-free blending (seam ratio 1.37 vs target 2.13 on 120k pts),
  thermal palette 137 colours. Integration into a single app CLI is next.

## Dec 22 (evening) — unified app CLI, colour alignment + seam fixes

- **Unified CLI `work/blk360tool.py`** (imports `agent_tool_lib` +
  `agent_colour_lib`): delegates core commands (`discover`, `inspect`,
  `verify-all`, `stats`, `filter`, `export`, `e2e`, `compare`, `roundtrip`,
  `batch`) to `agent_tool_cli.py` and adds `colour`, `thermal`, `align`,
  `ply`. Verified: `colour` on seq024/seq001 (chunked full scan), `thermal`,
  `align`, `ply`, `filter`, `inspect --roundtrip`, `stats`; all written E57s
  inspect ok + payload round-trip; `agent_tool_selftest.py` still passes.
- **Colour alignment fix**: the RGB JPEGs are mirrored in image x relative
  to the calibrated projection. Sampling with `u -> W-1-u` (and mirroring the
  vignetting grid) raises single-photo grey correlation with target RGB from
  ~0.36 to ~0.48 mean (cam1/2 per-photo 0.6-0.8). Also the exact
  calibration-frame -> scan-frame rotation is the signed permutation
  `Q_EXACT = [[0,-1,0],[0,0,-1],[1,0,0]]` (Q_FIT was an approximate fit).
  Optical axes under Q_EXACT: cam1 az~180 el-35, cam2 az~180 el+13,
  cam3 az~0 el+61 (back/down, back/up, forward/up), cam4 thermal az~180 el~0.
- **Seam-free blending**: with `Q_EXACT`, mirror_u, feather=0.10 and
  `solve_gains=False` (per-photo gain solve is unstable on noisy overlaps,
  now opt-in `--solve-gains`), seam metric on contiguous row-major points:
  seq024 first 200k boundary |dRGB|=3.9 vs same-photo 6.2 (ratio 0.63);
  seq001 150k boundary 2.4 vs same 3.8 (ratio 0.64); full seq024 boundary
  5.5 vs same 4.2 (ratio 1.32 with old constant gain; no-gain run pending).
  Target seam ratio ~2.1-2.5. HDR merge implemented (`--hdr`) and rescaled to
  mid-exposure units. `recolour_scan` chunks points (300k) and solves/reuses
  gains once for memory-safe full-scan output (6.47M pts in ~2 min; full
  seq024 recoloured E57 = 144,318,464 B).
- **Thermal**: `thermal_colours` projects 10 Lepton frames with `Q_THERMAL`
  + exact 137-colour palette; coverage matches target (30.8% vs 30.7% on
  seq024 200k) but exact per-point colour match is low (~2%) because the
  thermal frame pose/azimuth/frame-selection is still approximate (frames
  0/9 correlate ~0.6, others poor; per-frame azimuth offsets vary).
- **Still open**: raw type-9 token data decoder (`work/t9decode.py`); raw
  `--decode-source raw` remains a clean NotImplementedError hook.

### Dec 22 late — grid seam metric & multi-scan alignment verification

- Added grid-aware seam metric (`seam_metric_grid`, same-row col±1 pairs,
  dominant-photo boundary vs same photo) because array-order adjacency on
  full scans is inflated by row wraps / invalid-cell gaps.  seq024 first
  200k: boundary |dRGB| 2.10 vs same-photo 6.10 -> ratio **0.34** (target
  array-order ratio ~2.45; our grid metric is the meaningful no-visible-line
  check).  Full-scan no-gain run: 6,476,265/6,476,266 coloured, output
  144,318,464 B, E57 inspect+roundtrip ok.
- Multi-scan photo alignment (Q_EXACT + mirror_u, weighted grey corr vs
  target RGB): seq5/480 0.58, seq14/964 0.51, seq24/1771 0.48, seq1/96 0.45,
  seq39/3211 0.36 (24-28 photos each).
- Gains solver fixed to solve per overlap connected component (no more
  isolated photo driven to 4.0); kept opt-in (`--solve-gains`) because the
  overlap solve is noisy and can introduce boundary jumps; default no-gain
  + feather 0.10 gives the best seams.  HDR merge rescaled to mid-exposure
  units.
- Colour grade fixes: vignetting grid is a *correction gain* (multiply, not
  divide: ~1 centre, >1 corners); applying neutral gains (0.8601, 1.0,
  1.0242) from target XML before colour matrix cuts seq024 200k mean |RGB|
  error vs target from ~51 to ~32 levels.  Grid seam ratio stays ~0.66
  (boundary 5.6 vs same-photo 8.5).  Global affine fit on our RGB vs target
  leaves ~17 levels mean error (remaining difference is target's extra
  neutral-strength/scan-brightness/gamma-like stage).

### Dec 22 — E57 per-page CRC-32C checksum (CloudCompare/libE57 fix)

- The 4 "filler/garbage" bytes at offsets `%1024 == 1020..1023` that the
  reader had been stripping are NOT filler: they are a **big-endian CRC-32C
  (Castagnoli, poly 0x82F63B78, init/xorout 0xffffffff) over the first 1020
  bytes of each 1024-byte page**.  Verified on all 140,936 pages of
  `target/blk360_seq024_scan1771.e57` (0 mismatches).  Page 0 includes the
  64-byte header.
- `pye57` ignores these bytes, which is why the old writer (zeros there)
  round-tripped fine, but strict readers (CloudCompare / libE57) report
  `ErrorBadChecksum` (`storedChecksum=0`).
- Fixed `work/e57write.py`: adds slicing-by-8 `crc32c()`,
  `stamp_page_checksums()` writes the checksum into every page after the
  final header/size/XML offsets are set.  `work/e57read.py` adds
  `verify_page_checksums()`; `inspect --checksums` validates them and
  reports `page_checksums`.
- Re-generated `out/blk360_seq024_scan1771_clean.e57`: 140,391/140,391 pages
  checksum-ok, payload round-trip identical, inspect ok, selftest passes.

### Dec 30 — horizontal colour bands in photo colouring; vignetting grid use

- Hard-edged, full-width horizontal colour bands in `paint_points` previews
  were not camera differences: `recolour_scan` passes `neutral="auto"` down to
  `blend_point_colours` per 300k-point chunk, so every chunk got its own
  neutral gains.  At preview width 1536 the band edges sat exactly at rows
  195/390/586 (300000/1536), inside single-photo coverage.  Fixed by solving
  the auto neutral once per scan from a 200k random point sample.
- Camera overlap agreement (median log ratio of the same sphere points seen
  by two photos, unsaturated pixels only, 11 sequences): raw cameras agree
  within a few percent in chroma; the per-channel vignetting grid made it
  worse.  Mean chroma / brightness mismatch: grid as used 3.46% / 9.37%,
  green grid for all channels 2.53% / 9.37%, grid not mirrored 3.21% /
  8.24%, both 2.53% / 8.24% (flip-y, rot180, sqrt, no grid all worse).
  Default is now: unmirrored green grid.
- Still open: blown highlights (sensor 4095 in all channels) turn magenta or
  green after white balance + colour matrix because channels are clipped
  separately; fixed output scale 0.16 clips bright walls per channel.

### Dec 30 — photo cameras: stored focal length ~5% short

Overlapping photos of one scan were visibly offset (doubled edges, ghosted
people). Measured by projecting every photo of a sequence on its own onto a
sphere (preview path, 2048 px wide) and phase-correlating 64 px patches in
every overlapping pair; the median patch shift per pair is the offset.

- The offset (7-14 px, about 1.2-2.5 deg) is the same for sphere radii from
  1.5 m to 1 km, so it is not parallax from the missing depth.
- Neighbouring photos of the same camera are shifted consistently along the
  image axis: a field-of-view error, not a pose error.
- Scaling P[0,0] and P[1,1] of cameras 1-3 by a common factor, median |shift|:
  seq40 1.00 -> 7.3 px, 1.04 -> 3.0, 1.06 -> 5.2; seq17 1.00 -> ~10,
  1.06 -> 4.0, 1.08 -> 3.6; seq2 1.06 -> 2.7; seq5 1.05 -> 3.6; seq25
  1.06 -> 3.0; seq30 1.06 -> 3.6; seq38 1.05 -> 2.8. Outdoor scenes prefer
  1.04-1.05, indoor 1.05-1.06; 1.05 was chosen (`PHOTO_FOCAL_SCALE`).
- Remaining 3-6 px could come from per-ring or per-scan differences; a
  per-scan fit from the overlaps is possible but not done.
- Camera 4 (thermal) was not measured and is left at its stored value.

### Dec 30 — highlights, HDR merge, colour shading and the colour-cast correction

Four separate causes of colour problems in photo colouring, each measured on
the reference scans and checked in before/after galleries of all 36 scans
with photos.

- **Clipped highlights.** The sensor clips at about 4039 in every plane.
  After white balance a clipped pixel is roughly (4627, 4095, 7793), which
  the colour matrix turns magenta; per-channel clipping to 0..255 then
  shifts the hue of anything brighter than white.  Now: pixels whose raw
  maximum is within 15% of 4000 fade to their brightest channel before the
  matrix, colours over 255 are desaturated towards their luminance until
  they fit, and a shoulder above 200 compresses the brightest tones.
- **HDR merge.** Exposures are linear at about 1:4:16 (measured ratios
  3.9-4.0 for mid-level pixels).  But in the brighter frame red and blue
  read too high from about 2000-2500 levels (ratio to the next darker frame
  4.2-9 instead of 4), and once any plane clips the others are unreliable.
  The old per-plane switch at 3800 mixed exposures within a pixel and made
  purple patches.  Now the whole pixel fades to the darker exposure as its
  brightest plane goes from 1600 to 2400.  Note that the area around a
  ceiling light can be beyond display range even in the darkest exposure
  (dark x4 is white too): only the shoulder makes that range visible.
- **Colour shading.** Each photo's colour drifts towards its edges and the
  three cameras differ.  Fitted from overlaps: every photo of a scan
  projected on its own onto a 10 m sphere (768 px wide), 9x9 box-blurred,
  pixels with raw max < 3000 and all channels > 80; for each overlapping
  pair, the difference of log(R/G), log(B/G) and log(G) is modelled as
  f_cam(a) - f_cam(b), with f a polynomial in image position (1, x, y, x^2,
  y^2, xy, r^4, x r^2, y r^2) per camera.  Robust (Huber) least squares with
  a small ridge term (1e-4), because a colour gradient along elevation is
  the same in every photo and cannot be seen from overlaps.  Trained on
  scans 2, 8, 17, 22, 25, 33, 38, tested on 5, 20, 30, 40: median |R/G
  mismatch| 3.78% -> 1.48%, |B/G| 2.25% -> 1.62%, |G| 5.08% -> 4.54%.
- **Colour-cast correction.** The colour matrix maps camera (1,1,1) to
  about (0.743, 0.706, 0.72), 5% red and 2% blue heavy, so a grey world
  before the matrix comes out pink; the magenta highlights had partly hidden
  this.  Grey world over the whole scene also fails when one coloured
  surface dominates (seq33, a green door).  Near-white surfaces work for
  most scenes but fail on cream tiles (seq30 went cyan) and make sunlit
  streets orange (seq38, seq40).  The resulting gains on 11 scans cluster
  around (0.86-0.94, 1, 0.93-1.02) with outliers at (0.55, 1, 1.43) for
  seq30 and (1.14-1.17, 1, 0.59-0.61) for the street scans, so the result is
  limited to +-0.15 (log) around (0.90, 1, 0.97).  seq30 is still uncertain
  (pinkish tiles; its sister scan seq25 shows the same tiles as pinkish).
  The scanner's own white balance alone, or the old fixed neutral
  (0.86, 1, 1.024), both come out clearly pink or inconsistent.

