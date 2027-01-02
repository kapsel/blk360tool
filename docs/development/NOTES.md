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
  device info (serial number, firmware v2.1.0/v2.1.1, Linux 4.4.221),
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
- Sensor: `BLK360 G1`, serial number (left out here), firmware `2.1.1`, hardware `V1`.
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


### Jan 1 — photo calibration fully used; sRGB output; thermal range

From here on, scanner A is the one behind the 33 reference files and scanner B
the one behind scan 4504 (sequence 1525).

Every item of the photo cameras' calibration (datasequence field 13) was
checked against the raw photos and the reference exports.  Measured on all
33 reference scans of scanner A (150k random coloured points of each
reference E57, coloured by us from the same XYZ, so geometry errors are left
out) and, as a secondary check, on scanner B (sequence 1525).
"Overlap agreement" is the median |log difference| of the same point seen by
two photos, per photo pair and 4x4 image cell (robust to texture).

- **Photo planes.**  The four JPEG planes are R, G, B, G: planes 1 and 3
  have the same level (medians 56/56, 540/549) and are the two green sites of
  the 2592x1944 sensor (the 1296x972 photo is one value per 2x2 cell).  Plane
  3 was thrown away; averaging both greens lowers green noise by 25% (ratio
  0.755 of pixel-to-pixel noise in flat areas, 24 photos) and the pair
  disagreement of single points from 8.57% to 8.02%.
- **Black level.**  The photos have no pedestal: dark areas reach 0, and
  between exposures `e(4t) = 3.94..3.97 e(t) + c` with |c| < 2 levels in the
  dark frame.  Nothing to subtract globally.
- **Column table (13.1.2.6, 2592 bytes).**  One byte per sensor column,
  13..17, a smooth dome (14 at the edges, 16 in the middle) with a period-4
  pattern; the stored photo column j covers bytes 2j and 2j+1.  The column
  pattern of the photos (high-passed column means, averaged over 6-48
  photos per camera) follows it with r = +0.35..+0.48 and a slope of about
  one level per unit in dark frames, in the stored orientation (reversed:
  r < 0); with a quadratic trend removed the slope is 0.7-1.1 at every
  signal level, so it is an additive per-column offset.  Subtracting the
  table (minus its mean) lowers the column stripe level of dark frames
  (cam 1 1.93 -> 1.89, cam 2 1.46 -> 1.36, cam 3 0.89 -> 0.84 levels);
  scanner B's frames improve with their own table (1.40 -> 1.35) and
  get worse with the other scanner's (1.40 -> 1.43), so it is per unit.  No
  measurable change in point colours (HDR merged photos keep shadows in the
  bright frame).  Used: `column_offsets`, `COLUMN_OFFSETS`.
- **Vignetting grid (13.1.2.7).**  A table over the stored (sensor)
  pixels, per colour channel.  Sampled at the stored column (flip_x for the
  mirrored image the projector uses) and per channel, it beats the earlier
  use (green grid only, in the mirrored orientation, plus the fitted
  `PHOTO_SHADING`) on the reference colours and on overlap agreement in G
  without any fitted term (33 scans): G disagreement 6.66% (mirrored) ->
  6.27% (stored), its spatial part 4.00% -> 3.46%, dE 10.82 -> 10.42.  Its red/green and blue/green ratios (up to
  +15% red, -9% blue at the edges) are real colour shading: dropping them
  raises R/G disagreement from 1.98% to 3.88%.  y-flip and rot180 are worse.
  The earlier finding (Dec 30) that the per-channel grid makes overlaps worse
  came from sampling it in the mirrored orientation.  A small residual
  (`PHOTO_SHADING`, refitted on top of the grid, every term within 3%) still
  helps: on 16 scans not used for the fit, target RMSE 24.18 -> 24.04,
  R/G disagreement 2.10% -> 1.58%.
- **Lens model (13.1.2.4).**  Confirmed as used: the stored map goes from
  pixel to ray, projection uses its inverse.  Pair disagreement of single
  points (misregistration shows here) on 5 scans: inverse 6.99%, no lens
  model 7.18%, the map applied the other way 7.53%.
- **HDR merge.**  Exposure ratios between neighbouring frames stay 3.9-4.0
  in every plane up to about 3950 levels and only break at the clip (binned
  by the brighter frame's value, 13 scans).  The earlier fade from 1600 to
  2400 gave away the brighter, less noisy frame too early; now 3000 to 3600
  (`HDR_SATURATION`, `HDR_SOFT`); a fade from 3200 to 3600 measured dE
  10.67 -> 10.53 and G disagreement 5.68% -> 5.60%.  Merged
  photos are expressed in the position's metered exposure (entry field 7.4)
  and the single-exposure choice uses it too.
- **Colour matrix 4th row/column (13.1.2.9)** = (-0.0219, -0.0194, -0.0217)
  and 1.5, identical on both scanners.  Tried as an offset after the matrix
  (in photo units, 1024..16380 per unit: dE 10.67 -> 11.1..27.5; after the
  exposure normalisation: 10.94..12.04) and as weights of the second green
  plane (10.67 -> 10.76).  All worse; not used, meaning open.
- **13.1.2.5 (16 floats: nine 0, three 1, three 0, 0.65)**: the same for all
  cameras of both scanners.  As an HDR threshold (0.65 x 4095 = 2662) it is
  no better than the measured one; not used, meaning open.
- **Output encoding.**  The reference colours are sRGB-encoded and
  normalised per scan: fitting `255 * srgb(k * linear)` to them leaves RMSE
  16-35 against 36-79 for our linear output, and `k * median luminance` is
  0.166 on every scan (coefficient of variation 5.5%; reference median
  output 100-116 of 255).  Our output was linear with a fixed scale.  Now:
  exposure so the median luminance is `MID_GREY` = 0.166, then the sRGB
  curve (`OUTPUT = "srgb"`, `encode_output`), fixed once per scan.
- **Neutral (auto white balance).**  The reference gains equal our
  unlimited grey estimate raised to a strength below 1 when few colours are
  near grey (strength 0.06-1.0, e.g. seq24 0.48: log ratio 0.39).  Our
  estimate with the strength taken from the share of the brighter half of
  the colours within 0.08 of grey, `(share - 0.08) / 0.47` clipped to 0..1,
  tracks the reference strength with rms 0.14 (2-fold cross-validated 0.16-
  0.17); it replaces the fixed +-0.15 clamp: dE 10.67 -> 9.47 (clamp) with
  the reference's own gains at 9.09.
- **Thermal palette range.**  The references span the 2nd..98th percentile
  of the raw values the scan's points receive: that rule gives their range
  within about 100 raw units on 32 of 33 scans (seq 29 is off: a few points
  at 25624-27272).  Mean |dRGB| of thermal colours against the references
  81.3 -> 22.4 (20.1 with the references' own range; the rest is frame pose
  and selection); points mapped to black 43% -> 3%.  Scanner B's
  frames (27260..29245) all fell below the old fixed range.
- **Entry fields** (see PROTO_COVERAGE.md): interrupted scans (field 1 = 4)
  are scans (seq 5 converts, 6,793,080 points; seq 11 and 40 give a clear
  error), the emissivity comes from field 7.13.2, the column table is read
  as bytes (`column_table`), `roll_deg`/`fade` are renamed, photos that
  cannot be decoded (seq 17 has one) are skipped with a warning instead of
  failing the whole colouring.

Result on the 33 reference scans (library, `hdr=True, auto_neutral=True`, as
lumen360 calls it): RMSE 50.84 -> 23.83, mean CIEDE2000 18.00 -> 8.73,
median 17.26 -> 6.95 (32 scans; seq 17 could not be coloured before),
after a per-scan affine fit 24.97 -> 21.85; overlap agreement G 5.68% ->
5.54%, R/G 1.58% -> 1.48%, B/G 1.76% -> 1.67%, single-point pair
disagreement 8.57% -> 7.73%.

### 2027-01-01 - Scanner calibration from the capture itself

Until 0.2.3, `c0` and the six range offsets `B` were constants fitted to scan
1771 of scanner A.  On scanner B they gave cones (`c0` off by
127.73 degrees, ranges by 65 to 80 mm).  Both now come from the capture; the
formulas are in FORMAT.md.  None of their numbers is fitted.

**How it was found.**

- Outside the field of view (beta 248 to 284 degrees) both scanners see a
  strong, near, fixed surface in every turn: the scanner's own base.  Using
  the fitted `B` of each scan its distance is the same in all scans to about
  0.1 mm, while `B` moves by 17 mm (about -2 mm per degree on type 8's first
  float).  So the base measures `B`.
- Searching for the averaging window that makes `A*mean(U)+B` constant over 32
  scans: whole scan, upper edge 4.683185 rad, lower edge 4.38318 rad (from
  mode 2), that is beta -1.9 to -1.6 rad.  The constants are then the two
  stored distances (mode 0) and, for modes 1 and 2, these minus 2048*A times
  the stored steps.  Windows on part of the scan miss by 0.2 to 0.8 mm,
  because the base reading drifts by about 25 ticks during a scan.
- `c0 + z` (z = stored mirror zero) is about 0.4353 rad and follows the mean
  mirror speed of the scan with correlation 0.98: a clock delay.  Delay 230825
  ticks (stored) times speed leaves, by kind of average (std over 32 scans):
  median speed 91 urad, mean over the point records 53 urad, line through the
  encoder entries of the same span 17 urad, line through all entries
  0.000004 urad.

**Accuracy against the 33 targets** (same row and column, points that are
alone in their cell):

| | median of scan medians | worst 95th percentile | largest | `c0` rms | `B` rms |
|---|---|---|---|---|---|
| scan 1771 constants | 7.0 mm | 15.4 mm | 32.9 mm | 0.31 mrad | 8.0 mm |
| metadata model (`auto_calibration`) | 0.57 mm | 7.2 mm | 32.8 mm | 0.27 mrad | 0.46 mm |
| stored constants | 0 | 0.95 um | 5.5 um | 4e-12 rad | 0.31 um |

Nothing was fitted, so these are also the errors for a new scan.  The 0.31 um
is the rounding of `RANGE_A` (1.4e-8).  The field-of-view mask used the scan
1771 `c0` for every scan; with the scan's own, target cells that we do not
produce fall from 16448 to 135 over the 33 scans.

**Scan 1579** was treated as anomalous (68 mm fit residual).  It is not: its
first grid row holds no valid point and the target numbers rows from the first
row that does, so the fit compared neighbouring scan lines.  With a shift of
one row it matches to 1.4 um.  `fit_scan_calibration` does not handle this.

The table above is the single-offset geometry (`geometry="single_offset"`).

**Two geometries.**  The targets of scanner A use one mirror offset per scan and
an ideal mirror.  The export of scanner B (scan 4504, made by other software)
does not.  It keeps the single shots: all 6,298,718 points pair one to one with
raw shots by time.  A separate study in the same clean-room setup found that it follows the
local mirror speed (delay 230748), a beam tilt and a beam offset of 6.64 mm.
Checked again with separate code and completed to a full reflection model with
the stored numbers only (FORMAT.md): mirror angle, axis tilt and the change of
path before the mirror (up to 9.4 mm) were missing.  Residual directions:
0.20 urad along the mirror turn and 0.18 urad across it (1.48 MAD).  Other signs or a delay on the
head angle are worse by a factor 200.  The 14.2 % of pairs that the
study found one shot off came from its pairing rule, not from the scanner.

Library output against that export, same shot, no alignment, nothing fitted:

| scan 4504 | sideways median / p95 | 3D median / p95 | range median | range spread | nearest neighbour median / p95 |
|---|---|---|---|---|---|
| mirror model | 0.018 / 0.078 mm | 4.7 / 15.1 mm | +0.22 mm | 6.9 mm | 3.4 / 12.6 mm |
| single offset | 10.3 / 16.5 mm | 12.6 / 21.9 mm | +0.06 mm | 7.6 mm | 6.7 / 18.8 mm |
| old constants | metres | metres | -75.5 mm | 9.5 mm | 984 / 4116 mm |

The export smooths ranges over neighbouring shots and mirror turns (own shot
about 0.27, direct neighbours 0.07 each), so single-shot noise stays in the 3D
and range columns.

**The mirror model on scanner A, without an export.**  The head turns 2.5 degrees
more than half a turn, so both mirror faces see two strips of the scene.  With
the mirror model the faces agree better than with the single offset in 15 of
the 16 scans with enough common surface (median mismatch 0.81 against
3.80 mm).  The exception is scan 3115 (4.35 against 1.55 mm).  Free deviations from the stored
values come out near zero: index +0.016 +- 0.013 mrad, beam -0.06 +- 0.04,
mirror angle +0.019 +- 0.005, beam offset -0.2 +- 0.2 mm.  The index also
settles the two delays: with 230825 for single shots it would be -0.145 mrad.
230825 belongs to the formula with the mean speed.

**Ranges.**  Three terms, in the export of scanner B:

- Drift.  The export follows the base through the scan; without it the
  difference runs from -1.8 to +1.7 mm, with it it stays within 0.6 mm.
- Cyclic error.  The two stored 32-point tables, period 8192 ticks (1.87 m),
  up to +-5.8 mm.  Corrected ranges put through one smoothing kernel
  match the export to 2.32 mm (held-out half, robust sigma), without the tables
  to 3.87 mm.  Raw data of scanner A agree: a wrong range makes
  large flat surfaces wavy, and there the tables appear with a factor of 1.01
  (1 expected; 31 scans weighted by points, 0.93 +- 0.06 over the 14 best).
  With the phase shifted by quarter cycles it is -0.57, +0.08 and -0.73.
  Comparing neighbouring shots of opposite parity, which sees only the small difference
  of the two tables, gave -0.40 +- 0.09 where -1 was expected: inconclusive, scene effects
  are as large.
- Signal strength.  What is left depends on `S`: about +1 to +2 mm below 44,
  -3 mm at 53 to 59, -3.5 to -4.5 mm above 70, the same in modes 0 and 1 and in both halves of the
  scan to about 0.5 mm (1.1 at worst).  Taking it out lowers 2.33 to 1.5 mm.  No stored value gives
  the curve, and 18 numbers fitted to one export are not applied.

**Default.**  The mirror model, because both scanners support it.  It differs
from the targets of scanner A on purpose, by 9.6 mm in the median (largest 95th
percentile 21.6 mm).  The beam offset alone is 9.4 mm (6.64 up and forward).
Use the single offset to reproduce those files.

**Left open.**

- The signal-strength term, and the remaining 1.5 mm against the smoothed
  export.
- On scanner A the two faces want an axis tilt 0.26 +- 0.03 mrad smaller than
  the stored 1.12 mrad (0.39 in scan 3115, which explains most of its
  mismatch).  The cause is unknown.  The stored value is used.
- Why there are two delays 77 ticks apart.
- Photo colours and panoramas use the new points as they are; the change of up to about
  1 cm was not checked against the photos.
- Two scanners and one single-shot export only.  A capture without record 7 or
  without a visible base falls back to the constants with a warning.

### Jan 2 — ranges: what the newer export does to them

The export of scan 4504 (scanner B) agreed with us in direction but not in range:
6.9 mm of scatter.  Its rule is now known, FORMAT.md has it.  Differences
ours minus export, the same shot, all 6.3 million shots (last two rows: 200,000
of them, drawn at random), no alignment:

| ranges | median | robust sigma | 95th percentile |
|---|---|---|---|
| library before | +0.22 mm | 6.93 mm | 15.1 mm |
| default now (new phase of the cyclic table) | +0.28 mm | 6.92 mm | 15.1 mm |
| signal term only | +0.07 mm | 6.73 mm | 15.0 mm |
| smoothing only | -0.38 mm | 1.50 mm | 3.2 mm |
| `range_smoothing=True` (both) | +0.05 mm | 0.11 mm | 1.21 mm |
| both, only the export's points as neighbours | +0.05 mm | 0.09 mm | 0.50 mm |
| the same in the export's chunks of 120 turns | +0.05 mm | 0.09 mm | 0.41 mm |

**How it was found.**

- *Single shots first.*  1579 shots have no neighbour within reach, so the
  export shows their single-shot range.  It is met to 0.0006 mm when
  the cyclic table counts from the base reading instead of from range zero.  That change is now the
  default.  It uses stored numbers only and changes ranges by up to 0.7 mm.
- *Signal term.*  The raw range of the base depends on `S` by 6 to 12 mm in every group on
  both scanners.  The export's curve is that dependence, per group and block of turns.
- *Smoothing.*  Not linear: a neighbour counts less the further its
  range is off, with a Gaussian of width `3 s`.  Neighbours are turns and shot
  numbers, not angles; gain mode, channel and the neighbour's `S` do not matter.
  The step to other rows at -1.6 rad, the window, the widths and the chunks
  each showed up as sharp changes in the residual.
- On 46,639 shots whose base readings are known exactly the rule is right to
  0.8 um in the median (81 % below 2 um), where smoothing moves them by up
  to 19 mm.

**Fitted numbers.**  Thirteen noise figures with their limits, the line
`0.205 s - 0.33`, the 2 in `2 |sin beta|`, the bin counts, signal limits and block lengths.  All
come from parts of this one export and were checked on all its shots, those
parts included.
There is no second export of this kind, so nothing shows that they hold
for another scanner or software version.

**Is the signal term real?**  Tested without any export, on raw data of all 34
scans.  The same surface is often measured in two gain modes, or by both channels, in
neighbouring shots; the ranges must agree.  Higher minus lower mode, mm, median of
the 33 scans of scanner A (none of them used to find the rule), scanner B in
brackets:

| step | library before | new phase | export's rule | nearer to zero with the signal term |
|---|---|---|---|---|
| mode 0 to 1 | +0.85 (+0.80) | -1.02 (-0.32) | -4.44 (-2.57) | 0 of 33 scans |
| mode 1 to 2 | +7.59 (+2.54) | +7.64 (+2.56) | +0.23 (-0.27) | 33 of 33 scans |

Standard errors per scan are 0.1 to 0.45 mm.  Flat patches with bright and dark spots, 1 meaning the
term is right and 0 that it is absent: mode 0 1.2, mode 1 0.7, mode 2 0.3 (median of scanner A; the
middle 80 % of scans spread from 0.3 to 1.5 in mode 0 and from -0.7 to 2.2 in mode 2), but
0.1 +- 0.3 and -0.9 +- 0.15 in modes 0 and 1 of scanner B.

So part of it is real, and it mends the large step between modes 1 and 2 on both
scanners.  As the export combines it with base distances and mode steps it
makes the step between modes 0 and 1 worse on both.  Therefore it is not in the
default.  It comes with the smoothing option, which is there to reproduce the export;
`signal_ranges` switches it separately.

**Does smoothing bring ranges closer to the truth?**  Tested without an export, by the
session that merged this work.  The end of a scan sees two strips again that its start has seen, with
other shots and the other side of the mirror turn.  Each early shot on a locally flat surface
is compared with a plane through the 24 nearest late shots.  Spread (robust sigma) of the
difference along the ray, median of 19 scans of scanner A:

| ranges | spread |
|---|---|
| as measured | 6.2 mm |
| smoothing only | 2.0 mm |
| smoothing and signal term | 2.0 mm |

Every scan gains, most by a factor of 3; 2923 (10.1 to 5.2), 3211 (11.9 to 8.1) and above all 3115 (11.0 to
10.5) gain less, and there the patches themselves are rough.  A 20th scan, 1963, had one usable
shot.  The signal term moves the median difference by 1 mm at most and does not change the spread,
so this test is neutral on it.  For this reason `convert_sequence` smooths by default, with the signal term, because
that is what the newer export does.  The low-level functions stay with the ranges as measured.

**Left open.**

- The channels disagree on surfaces by +6.3, +3.0 and +2.6 mm (modes 0, 1, 2;
  scanner A, median) and +4.9, +4.7, +3.2 mm (scanner B), odd minus even, with and without the
  signal term.  A base that depends on `S` (all samples), one distance for both
  channels and no mode steps would bring all steps and channel differences
  of the medians to 2 mm or less on both scanners, but it contradicts the stored distances and
  steps and both kinds of export.  Not applied.
- The cyclic tables make the channel difference vary less with range on scanner B
  (2.1 to 1.6 mm) but more on three scans of scanner A (by 0.3 to 0.7 mm).
- The order in which the export cuts samples of equal `S` into bins.  We share them
  evenly, which costs 0.1 to 0.2 mm and is most of the remaining difference.
- Which shots the export leaves out.  At middle heights "fewer than four of
  eight neighbours within five sigma" fits 99.5 % of them but also 16 % of those
  it keeps; near the cut-off below the scanner it fits few.  This makes most of the 95th percentile: 1.21 against 0.50 mm.
- The window of blocks 3 to 10 is off by up to 100 turns (below 0.2 mm), and where
  the limits 32 and 46 come from.

### Jan 2 — photo and thermal cameras: the stored calibration was misread

Photo colours sat about 20 mrad from where they belong.  The reading of the camera
calibration was wrong, not its values; FORMAT.md, "Cameras", has the right one.
Nothing is fitted.

**Cause.**  Four errors, found by projecting the points of the reference files
with every reading of the stored numbers (median distance to the best position,
photo pixels; one pixel is 0.83 mrad):

| reading | px |
|---|---|
| pose as camera axes and position, looking along -z, lens formula from ray to image | 0.9 |
| same, lens formula applied backwards (as for points until now) | 11.7 |
| same, no lens | 6.0 |
| other sign of the horizontal / vertical image centre (no lens) | 37-46 / 25-47 |
| position read as a world-to-camera translation (no lens) | 51-82 |

The old code took the pose for a world-to-camera matrix with z forward.  That is
right for the large terms and wrong for the small ones (up to 18 mrad), and put
the camera 3 cm to the wrong side.  The focal factor 1.05 of Dec 30 compensated part
of it, as did the panorama code, which applied the lens formula in the right direction
but mirrored.

**Superseded:** "stored focal length ~5% short" (Dec 30), the lens direction
"confirmed" on Jan 1 from pair disagreement (measured with the wrong
pose), and the `Q_EXACT` matrix of Dec 22.

**Result**, median / 90th percentile of the shift in mrad.  References: their own
colours.  Laser: intensity edges of the raw points, independent of any reference.
Tiles without a clear match are left out, which favours the old code.

| seq | references old | new | laser, `mirror_model` old | new | laser, `single_offset` new |
|---|---|---|---|---|---|
| 8 | 21.2 / 26.1 | 0.7 / 2.1 | 21.6 / 29.2 | 1.6 / 5.1 | 5.1 / 8.6 |
| 14 | 17.1 / 25.0 | 0.5 / 1.7 | 15.5 / 27.7 | 1.6 / 4.8 | 8.2 / 13.6 |
| 22 | 17.5 / 25.0 | 0.5 / 1.6 | 19.9 / 27.9 | 1.3 / 3.6 | 5.8 / 9.6 |
| 24 | 20.4 / 25.5 | 0.6 / 2.1 | 22.0 / 28.9 | 1.4 / 4.0 | 4.4 / 8.7 |
| 30 | 20.7 / 28.6 | 0.6 / 2.1 | 22.8 / 39.5 | 2.0 / 4.8 | 5.8 / 14.1 |
| 35 | 22.4 / 31.0 | 0.5 / 1.7 | 25.1 / 32.8 | 1.3 / 3.2 | 1.8 / 5.9 |
| 38 | 22.5 / 31.0 | 0.5 / 1.6 | 23.9 / 33.3 | 1.6 / 3.3 | 3.4 / 6.8 |
| 39 | 22.8 / 30.8 | 0.6 / 1.6 | 23.2 / 33.0 | 1.4 / 3.8 | 2.4 / 5.1 |

**The two geometries.**  With the mirror model the photos fit the laser at all ranges:
medians of 1.3 to 2.5 mrad below 2 m, 1.1 to 1.8 beyond 5 m.  With the single offset
they fit beyond 5 m (1.4 to 3.3) and are 4.7 to 9.0 mrad off below 2 m: that is the beam
offset (6.64 mm) this geometry leaves out, not the cameras.  The reference files
have the same misfit.  The camera numbers are stored apart from the mirror's, so
this is independent support for the mirror model.

**Colours** (33 scans, 150k points each): RMSE 23.6 -> 10.6, mean CIEDE2000
8.67 -> 6.10, correlation of log brightness 0.885 -> 0.989.

**Thermal.**  Same misreading, plus rows stored the other way up.  Points seen by
one frame, coloured with the references' range and with their way of cutting positions to whole
pixels, match exactly in 100, 100 and 99% of cases (seq 24, 38, 8).  Shift by range (<1.6, 1.6-3,
3-6, >6 m) 9.0/2.8/1.6/3.7 -> 0.8/0.7/0.7/0.7 thermal pixels, which is their half
pixel; mean colour difference 22.3 -> 15.2.  In overlaps the smallest distance from
the frame centre explains 96% of the references' choices.  They also leave 1 to
2% more points grey, perhaps an occlusion test.

**Tuned settings**, tried again with aligned photos on all 33 scans: shading
residual (also refitted on one half and tested on the other), feather, angle weight,
exposure, neutral strength, highlight limits, HDR limits, vignetting, thermal
percentiles.  None is clearly better, none was changed.  The largest error left is
the estimate of the neutral colour: with the references' own gains mean
CIEDE2000 would be 5.58.

**Scanner B (scan 4504): open.**  Its camera numbers read the same way and
neighbouring photos agree to 0.2-1.7 mrad, yet photos and laser disagree by 25 mrad
(55 before).  The laser points disagree with each other: surfaces
seen in both halves of the scan are 70 mrad apart at -52 degrees elevation, 32 at
-28, 3 at -4 and 17 the other way at +20 (seq 38 of scanner A: 0 everywhere).  The export made by other software has the same
defect, so its colours prove nothing here.  Two mirror angles and one photo
azimuth (-17.9, +15.4, -3.3 mrad), fitted to this scan's photos as a diagnosis, bring the
photo shift to 1.1 mrad (3.8 without the azimuth) and, as a check not used in the fit, close the seam between the halves from
70/50/32/18 to 7.5/4.5/3/3 mrad.  So mirror and beam no longer match the stored
calibration, by about a degree.  Why is not known.  Points move by 6 cm
(median).  These angles come from a single scan and are NOT applied.

### Jan 2 (later) — a scan that no longer matches its calibration

Continues "Scanner B (scan 4504): open" above.  Code: `scan_alignment.py`.
Geometry: FORMAT.md, "Agreement of the two halves, tilted mirror".

**Cause.**  The mirror with its axis leans by 15.5 mrad (0.9 degrees) about the
forward direction, against the laser and the cameras.  One number, constant during the
scan.  Two independent measurements give it: the laser strips seen twice
15.50 +- 0.09 mrad, the photos against the laser points 15.52 +- 0.02.  The two mirror angles
fitted earlier (-17.9, +15.4) are this one number with opposite signs; that they differ by 2.5
is the first open point below.

Other causes, each fitted to the photo tiles of scan 4504 with the photo azimuth free.  Median distance
left, all photos / photos left out of the fit:

| cause | mrad |
|---|---|
| none | 23.9 |
| photo azimuth only | 22.5 / 23.6 |
| eccentric head encoder | 22.8 / 22.7 |
| mirror encoder: zero and eccentricity | 18.3 / 20.2 |
| scanner leans, the same all the time | 17.0 / 16.1 |
| leans and moves steadily during the scan | 11.5 / 11.1 |
| leans and jumps half way | 11.9 / 11.3 |
| mirror not at 45 degrees | 12.0 / 12.1 |
| mirror axis alone | 11.7 / 11.5 |
| beam alone | 6.7 / 6.8 |
| **mirror and axis lean as one piece (one number)** | **0.83 / 0.90** |
| beam and axis free (two numbers) | 0.56 / 0.59 |

Movement, or a change of the angles during the scan, on top of the last two gains nothing.
Why the mirror leans (a knock, a loose mount) the data cannot say.

**What a scan can determine.**  From the strips alone: the difference between axis and
beam lean (`roll`), the mirror's 45 degrees (`side`), the beam's forward lean
(`up_slope`), the mirror zero (`up`), closure of the head angle (`turn`).  Not
from the strips: what beam and axis have in common, which lifts both halves alike, and
whether a `roll` comes from the mirror or from the scanner tilting between start and end.
Both need the photos (or large flat surfaces; scan 4504 is a garden and has none).

**Check.**  The ends of the scan (0.22 rad of head turn each) become images of log
intensity, 2 mrad per pixel; tiles of 90 mrad height are matched and five numbers fitted.
Intensity only: range images gave false matches in scenes with few surfaces.
1.5 s per scan, 3 s with a mismatch.  Values in mrad:

| scans | result | roll | largest side / turn / up / up_slope |
|---|---|---|---|
| scanner A, 31 scans | ok | mean -0.16, sd 0.31, -0.61 to +0.65 | 0.77 / 0.80 / 0.25 / 1.26 |
| scanner A, 480 | could not check: turned only 103 degrees | | |
| scanner A, 964 | could not check: 5 tiles, 3 agree | (-0.11) | |
| scanner B, 4504 | mismatch | 62.0 +- 0.4 | 0.73 / 0.25 / 0.01 / 0.95 |

Limit: 3 mrad and 5 times the uncertainty.  That is 9 times the scatter of the roll and 2.4 times the
largest other number on sound scans, and 2 cm at 10 m, 45 degrees down.  Scan 4504
is 20 times above it.  The uncertainty of the roll includes the scatter between scans
(0.35), which is larger than the formal error.

The same scans with changes put into the data (33 with points, less 480: 32 scans):

| change | ok | could not check | mismatch |
|---|---|---|---|
| cut off after 182.5 / 182.0 / 181.6 degrees | 30 / 29 / 26 | 2 / 3 / 6 | 0 |
| 30 / 50 / 70% of the scene moved by up to 60 mrad | 31 / 18 / 5 | 1 / 14 / 27 | 0 |
| end of another scan | 0 | 32 | 0 |
| scanner turned at the end: 6 mrad up, 4 mrad about the vertical | 0 | 2 | 30 |
| 12 mrad roll, 5 mrad up | 0 | 1 | 31 |
| 30 mrad roll | 0 | 1 | 31 |

Below 181.5 degrees nothing is said: at 181.0 one scan gave a false alarm.

**Correction** (`--correct-alignment`, off by default).  The tilt is a quarter of the
roll.  Done only if the roll is the only number above the limit.  Then ten
photos, which play no part in the estimate, are compared with the corrected points, in the up direction only:
a tilted mirror moves both halves up, a scanner that moved does not.  If they
contradict it the points stay as they were; without usable photos the
correction is made and the report says it is not confirmed.

The photo fit has to allow for a movement at any moment of the scan.  A first version did not, and called
12 of 72 simulated movements (real scans, the scanner tipped by 20 to 60 mrad at some
moment) a tilted mirror, all of them near half or three quarters of the scan.  With it: none of 71.  The
share of the tilt that the photos ask back is 0.63 to 1.16 if the scanner moved and 0.07 on scan 4504.  On
sound scans they ask for 0.2 +- 0.9 mrad (largest 3.1), so they are not used below 6 mrad.
Limits: under 0.4 confirmed, over 0.55 contradicted.  Then tried on 72 new cases
(other scans, moments and tilts): 60 movements gave 59 contradicted, 1 undecided; 12 tilted mirrors
gave 11 confirmed, 1 undecided.

Scan 4504, judged on data not used for the estimate:

| | before | after |
|---|---|---|
| photos against laser points, median | 23.9 mrad | 2.4 mrad |
| strip 2, tilt from strip 1 (15.49), sideways | 15.8 mrad | 0.5 mrad |
| strip 1, tilt from strip 2 (15.41), sideways | 24.4 mrad | 0.9 mrad |
| above -15 degrees, tilt from below (15.61), sideways | 10.2 mrad | 0.7 mrad |
| below -15 degrees, tilt from above (15.41), sideways | 30.8 mrad | 0.6 mrad |

The photos are fully independent.  For the parts of the strips, the places to
compare were found with a first rough value from both strips.  With the tilt from
all strips, the range steps between the passes in the same direction (medians by
strip and elevation) go from 18-226 mm to 9-20 mm.

Points move by 54 mm in the median, 152 mm at 95%, 1.7 m at most (far points).  Number, rows, columns and
intensity of the points stay the same.

Sound scans: nothing is applied.  With an artificial tilt of 1, 2, -8, -15.5 and 25 mrad all 31
are reported, and the tilt comes back within 0.2 mrad.  Two sound scans corrected by force
with their own estimate (-0.07, -0.15 mrad) keep their range steps to 1 mm.  A
correction wrongly derived for a sound scan (15.5 on 3115 and 964, -8 on 1387) is contradicted by the photos.

**Open.**
- The common lift of both halves is taken from the one-piece assumption.  On 4504
  the photos want axis and beam lean to add up to -2.2 to -3.2 mrad instead of 0.  On
  sound scans the same sum scatters around -0.85 by 0.87 (-2.7 to +1.7), so this is not clear
  enough to correct.  Half of it is lift: heights may be off by 1 to 2 mm per metre.
- Photo azimuth against laser on 4504: -3.0 mrad (sound scans +0.5 +- 0.26).
  Real, shifts colours only, not corrected.
- One scan of one damaged scanner.  Whether the tilt stays the same from scan to scan is not
  known; each scan is measured anew.
- A scanner that tips about the line through the strips only, by less than 24 mrad (6 mrad of
  mirror tilt), cannot be told from a tilted mirror.  The same without photos.  The correction is then made on
  request and the report says that it is not confirmed and wrong if the scanner moved.
- A tilted mirror leaves a thin wedge near the start direction, steeply down, that was never scanned.

### Jan 2 (later) — pink cast in scenes without grey

Scan 4504 (a garden) came out pink: gravel (203, 167, 169).  Its strength is only 0.17
(0.15 to 0.19 when estimated from fifths of the points), so the colours stayed close to
the scanner's own white balance, which is pink (Dec 30).  The lowest strength in the 33
reference scans is 0.33 (seq 24), the next 0.46.

Now the missing part of the correction is taken from fixed gains, (0.8601, 1, 1.0242),
the ones used when no estimate is asked for: `gains = estimate^s * fixed^((1-s)*k)`,
with `k` falling from 1 at `s` = 0.20 to 0 at 0.40 (`NEUTRAL_FALLBACK`,
`NEUTRAL_FALLBACK_RANGE`).

Mean CIEDE2000 on the 33 references (100k points each, 25k for the variants; points the
references leave black count in the variants):

| variant | mean | worst scan | best scan |
|---|---|---|---|
| before | 6.320 | | |
| filled in at every strength | 6.682 | +3.9 | -1.2 |
| k from 0.25/0.05 or 0.30/0.10 | 6.320 | 0 | 0 |
| k from 0.40/0.20 (used) | 6.301 | 0 | -0.63 |
| k from 0.45/0.15 | 6.299 | 0 | -0.68 |
| k from 0.50/0.20 | 6.297 | +0.07 | -0.78 |
| k from 0.55/0.25 | 6.321 | +0.44 | -0.73 |
| fixed gains only | 9.061 | | |

So the references want the estimate wherever there is one; filling in everywhere would
undo it.  With the final code and only points the references colour: mean CIEDE2000
6.10 -> 6.08, RMSE 10.58 -> 10.55; seq 24 5.46 -> 4.83, the other 32 scans are
identical.  The gravel of scan 4504 is now (185, 173, 164).

Limits: seq 24 is the only reference scan the change touches, and there is no neutral
reference for the garden, whose only export is dark and green with 18% of the points
black.  The app's preview of scan 4504 does not change: it also sees the
overcast sky, finds plenty of grey there (strength 1) and uses gains
(0.94, 1, 0.87), so preview and export differ slightly in tone.
