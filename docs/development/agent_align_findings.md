# Raw stream alignment and encoded-field search — findings

Date: 2026-12-21/22. Subagent `agent_align`. Only bytes in `raw/` and
`target/` were read; `raw/` and `target/` untouched; no Leica SDK or
reverse-engineered Leica code used. Python invoked with
`uv run --with numpy python3` (scipy only for one Spearman probe).

All scripts are new files `work/agent_align*.py` (plus the DP map
`work/agent_align_dp_map0.npz`).

## 1. Raw byte -> shot alignment

### Correct shot-order model (verified)

The raw type-9 data stream (payload offset +17) is in **shot/time order =
row-major with 5400 shots per row, columns decreasing cyclically**:

```
row = row_base + (S // 5400)
col = (col0 - (S % 5400)) mod 5400
```

where `S` is the shot index within the payload (S=0 is first shot of the
payload). This was established by scanning `(row_base, col0)` and comparing
windowed raw low-nibble statistics (`P(lo=0)`, `P(lo=2)`, clean 3-byte
record coverage) with oracle range/intensity/validity in the same cells.
The non-reversed cell order (col increasing) gives near-zero correlation
(rng r ~ -0.06..+0.16, validity r ~ 0.06); the decreasing-col cyclic model
gives r up to 0.80-0.86 (see table).

Key independent confirmations:

- **5400-shot row periodicity in the raw stream itself**: raw byte features
  repeat between row 0 and row 1 at byte lag **18,409** (payload 0, data
  offset relative to byte 17):
  - clean-record coverage correlation = **0.864** (exact 0/1 equality 79.6%),
  - `lo2` fraction correlation = **0.812**, `lo0` = 0.548.
  This is the byte length of one 5400-shot row, i.e. **3.409 B/shot** on
  average in row 0 of payload 0.
- **Sharp scene edge**: oracle row 0 has a range discontinuity at col
  2870/2869 (rng jumps 1.99 m -> 4.57 m, k=8685 -> 20008). In raw payload 0
  the clean 3-byte-record regime stops abruptly at byte ~9700-9725 and the
  type-A regime starts (see section 2). Before the edge the local byte rate
  is ~3.25-3.27 B/shot, after the edge ~3.6 B/shot (clean/short records for
  small range, longer records for large range).
- **Sharp clean-regime cutoff with range**: valid shots have clean-record
  coverage ~0.67-0.82 for rng 0.9-1.8 m, ~0.27 for 1.8-2.0 m, and ~0.04
  for rng > 2.0 m (payloads 0, 1, 100; see section 2).

### Per-payload approximate maps (payload start S=0)

Scanned `row_base` and `col0` (10-col steps, 50-shot windows, feature
`P(lo=0)`/`P(lo=2)` vs oracle rng/I); best candidates:

| payload | bytes L | row_base | col0 | corr lo0 vs rng | corr lo0 vs I | note |
|---|---:|---:|---:|---:|---:|---|
| 0 | 27517 | 0 | 420-470 (best 420/470, ~440) | +0.78..0.82 | -0.75..-0.78 | strong; col0 broad ±40 |
| 1 | 28198 | 0-1 | 3050-3100 | +0.71..0.76 | -0.75..-0.76 | strong |
| 100 | 26796 | 150-154 | 200-210 | +0.81..0.83 | -0.61..-0.64 | strong |
| 500 | 26427 | 760-761 | 250-310 | ~0.5-0.66 (mixed signs) | ~0.4-0.58 | weak; scene range nearly constant (~0.7 m), so rng/I correlation is not discriminative |

For payload 0, col0=440 and row_base=0 give validity correlation 0.68
(feature `lo0-0.5*lo2`) and rng/I window correlations ~0.80/-0.73.
Payload 0 mapped valid fraction = 0.345 (oracle cell window valid fraction
for row0+part row1 is 0.35, consistent). Payload 100's first 18 shots
(S=0..17) map to row 153, cols 200..183, which are all **invalid** in the
oracle, and raw bytes there are 18 clean 3-byte records.

### Exact alignment / warp

A dynamic-programming alignment was implemented in `work/agent_align_dp.py`
(band ±1500 bytes around linear rate, 2..6 bytes/shot, cost = squared
difference between smoothed raw byte-nibble features and a linear
prediction from oracle rng/I; invalid shots have zero cost). Endpoint
constraint byte_pos(5400)=18409 was imposed; it yields byte_pos(0..5400)
saved in `work/agent_align_dp_map0.npz`. The DP gives local shot lengths
2..6 bytes and puts the 23-record clean run at data offset 8858 at shot
**2622, col 3218** (byte interval 8857..8859), i.e. the clean run starts
at shot ~2622. Mean length before shot 2990 = 3.37 B/shot, after = 3.46
B/shot (the DP does not sharply localize the range edge because the raw
feature is noisy at 20-shot scale; treat local mapping as ±10-30 shots).
The coarse piecewise-linear mapping (row0: 0..~9700 bytes for shots
0..~2970, then to 18409 bytes at shot 5400) is more robust for window-scale
work.

## 2. Byte-stream structure and regimes

Type-9 data byte statistics (data = payload[17:]):

- Overall byte bit frequencies: [0.221, 0.319, 0.368, 0.239, 0.516, 0.326,
  0.396, 0.220] (LSB-first within byte); bit-position structure has period
  8 (byte-oriented), not 4/12/16/24.
- Low nibble is strongly Markov; high nibble nearly iid
  (MI(hi_i,hi_{i+1})=0.037 bits vs MI(lo_i,lo_{i+1})=0.43 bits).
  Global low-nibble transition examples: `4->0` 0.69, `2->0` 0.45 /
  `2->8` 0.38, `a->0` 0.45 / `a->8` 0.32, `8->{4,5,6,7}` ~0.7.
- **Clean 3-byte records** (dominant in small-range regimes):
  bytes `[b0,b1,b2]` with `b1&0xF == 2` and `b2&0xF` alternating 8/0
  between consecutive records (P/Q); `b0&0xF` mostly 4-7 (84%).
  Over 1415 clean records from runs>=5 in payload 0:
  - bit means (LSB-first over 24 bits): bit2=0.90, bit3=0.07, bit7=0.01,
    bits8-11 = 0,1,0,0 (value 2), bits16-18 = 0,0,0, bit19 = parity
    (alternates P/Q), b2 high nibble uniform 0-15 (~6% each), b1 high
    nibble decreasing 0:18%,1:15%,2:16%,..., b0 high nibble mostly 0
    (40%) or 5 (35%).
  - P records (`b2lo=8`) and Q records (`b2lo=0`) have different b0hi
    distributions (P mostly 0; Q mostly 5/other), consistent with the two
    interleaved mirror channels / col parity.
  - Clean records are ~3 bytes/shot and cover ~27% of payload 0 bytes
    overall, up to 70-90% in small-range regions.
- **Regime A** (large-range / noisy): low nibble `lo0`~0.42-0.45,
  `lo2`~0.02, `lo4`~0.20-0.23, `lo6`~0.2-0.4; byte-stationary marginals
  but bit autocorrelation peaks at lags 32/64/96 bits (4-byte period) and
  low-nibble autocorrelation alternates sign at lag 1 (-0.28) / lag 2
  (+0.29), with many `[X0][Y4]` bigrams (e.g. `00 14`, `50 14`, `00 34`,
  `50 54`). This is the dominant regime when range >~2 m.
- **Regime B** (intermediate): `lo0`~0.17-0.25, `lo2`~0.04-0.06,
  `lo4`~0.09-0.15, bit autocorrelation peaks at lag 24/48 bits.

Clean-record coverage vs oracle range (mapped cells, per-shot byte window
at linear rate):

| payload | rng 0.9-1.4 | 1.4-1.6 | 1.6-1.8 | 1.8-2.0 | 2.0-3.0 | >3.0 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.57 | 0.67 | 0.77 | 0.27 | 0.04 | 0.04 |
| 1 | 0.66 | 0.67 | 0.64 | 0.35 | 0.04 | 0.04 |
| 100 | 0.54 | 0.69 | 0.82 | 0.59 | 0.04 | 0.04 |

Above ~2 m the byte stream switches to regime A (`lo0`~0.44, `lo2`~0.02).
This explains the payload-length correlation with valid count/scene and the
"3-byte records + 2/4-byte tokens" observation: record length is
value/range-regime dependent.

## 3. Encoded range / intensity field search (negative so far)

We searched for directly encoded range ticks `k=round(rng/Q)`,
`Q=0.00022866554`, intensity `I*255`, adjacent deltas `dk`,`dI`, lag-2
(within-parity) deltas, residuals, and signed/unsigned/zigzag forms:

- On the 23-record clean run at data offset 8858 (P/Q alternating,
  consecutive shots), tested every contiguous bit slice of width 2..16 at
  all 24 bit offsets, LSB-first and MSB-first, unsigned and two's
  complement, plus uint16/float16 windows and all single nibbles/bytes,
  against oracle `k`, `I*255`, `dk`, `dI`, `dk2`, `dI2` for shot offsets
  covering all 5400 row-0 columns (and local offsets ±250 around the
  expected shot 2600-2750). Scripts: `agent_align_colscan.py`,
  `agent_align_local3.py`, `agent_align_clean2.py`, `agent_align_clean3.py`,
  `agent_align_float.py`, `agent_align_joint.py`, `agent_align_rank.py`.
- **No field matched**: after excluding the parity bit (bit 19) and
  detrending per col parity, no bit slice reached |r|>0.90 (expected
  spurious max over ~5400 positions is ~0.9); Spearman max 0.87 (spurious);
  uint16/float16 max 0.93 only when including the alternating parity bit
  and `dk` (parity-driven: adjacent range ticks alternate in sign due to
  P/Q channel offset, so bit19 correlates with dk by construction).
- The clean record's 14 variable bits (bits 0,1,3,4,5,6, 12-15, 20-23) have
  near-zero lag-1 autocorrelation across consecutive records (range/intensity
  absolute values are smooth, so the record is not storing absolute k/I
  directly). It is likely delta/predictive/entropy-coded or nonlinear, and
  the exact field packing remains open.
- `frac(rng/Q)` has smooth col drift + alternating parity component; note
  that P/Q record alternation aligns with col parity, so any field search
  must detrend by parity.

## 4. Invalid / no-return shots and filtering

- Raw stream includes all shots; **invalid cells are not a distinct raw
  code**. Under the mapped cells, per-shot raw statistics for valid vs
  invalid shots (payload 0/1/100/500) are:
  - payload 0: clean coverage 0.49 valid vs 0.15 invalid; lo2 0.18 vs 0.07
  - payload 1: 0.28 vs 0.13; lo2 0.10 vs 0.06
  - payload 100: 0.55 vs 0.20; lo2 0.19 vs 0.09
  - payload 500: 0.32 vs 0.31 (mapping uncertain)
  Invalid shots span the same clean/A/B byte regimes as valid shots, and
  clean 3-byte records occur in fully invalid stretches (e.g. payload 100
  S=0..17, row 153 cols 200..183, all invalid).
- Therefore validity is a post-acquisition filter/drop, not an explicit
  invalid token in the raw stream. The E57 oracle retains points at ranges
  up to 75 m (15-22 m cluster 16,074 points) and intensity 0..1 (110 zero
  intensity points), so there is no simple global range/intensity cutoff
  visible from the retained side; the dropped ~8.4M cells (56.5% of grid)
  are consistent with no-return/shadow cells whose raw noise measurements
  still get encoded.
- Filter statistics from target E57s (see `work/agent_tool_findings.md`):
  scan 24/1771 has 6,476,266 points (43.46% grid occupancy), range
  0.0061..75.06 m, intensity 0..1; across scans 1/96, 5/480, 24/1771,
  39/3211 occupancy is 78.0%, 80.5%, 43.5%, 45.9% and range distributions
  vary strongly (scan 39 has 2.2M points in 7.5-15 m). A candidate filter
  with range 0.01-7.51 m + drop zero intensity + far-cluster gap 0.5 m
  removes 16,096 range outliers, 101 zero-intensity points, 8,907
  duplicates on scan 24 (6,451,162 left).

## Files

- `work/agent_align_rev.py`, `agent_align_scan.py`, `agent_align_scan_pays.py`,
  `agent_align_valid.py`, `agent_align_valid2.py`, `agent_align_col0.py`,
  `agent_align_edge.py`, `agent_align_selfsim.py`, `agent_align_selfsim2.py`:
  mapping/reversal/col0/row-periodicity scans.
- `work/agent_align_dp.py` + `agent_align_dp_map0.npz`: DP byte->shot map for
  payload 0 row 0.
- `work/agent_align_gaps.py`, `agent_align_regions.py`, `agent_align_tokens.py`,
  `agent_align_parse.py`: clean-record/token/regime structure.
- `work/agent_align_anchor.py`, `agent_align_bitslice.py`,
  `agent_align_search.py`, `agent_align_delta.py`, `agent_align_local*.py`,
  `agent_align_clean*.py`, `agent_align_colscan.py`, `agent_align_float.py`,
  `agent_align_joint.py`, `agent_align_parity.py`, `agent_align_rank.py`:
  field searches (all negative).
- `work/agent_align_stats.py`: valid vs invalid raw statistics and oracle
  value bounds.
