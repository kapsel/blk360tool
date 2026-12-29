# BLK360 type-9 raw point-stream bitfields — findings

Scope: bytes in `raw/dataentry_1771.bin` and oracle arrays in `/tmp/oracle.npz`
+ `/tmp/oracle_grid.npz`; no Leica SDK/code was used. All numbers below were
produced by the new scripts in `work/agent_bitfields_*.py` (see verification
section at the bottom).

## 1. Exact tokenizer rule (verified on all 1815 type-9 payloads)

For each type-9 record, skip the 17-byte record payload header (`p+17` is the
first token). A token's length is determined by the low bits of its first byte
`b0` (LSB-first prefix code):

| condition on `b0` | token length |
|---|---|
| `b0 & 1 == 1` | 2 bytes |
| `(b0 & 3) == 2` | 3 bytes |
| `(b0 & 7) == 0` | 5 bytes |
| otherwise (`(b0 & 7) == 4`) | 4 bytes |

Equivalent short form:

```python
def toklen(b0):
    if b0 & 1: return 2
    if (b0 & 3) == 2: return 3
    if (b0 & 7) == 0: return 5
    return 4
```

Every type-9 payload parses to **exactly 8190 tokens**, with **0 truncated
tokens** and **0 leftover bytes**:

- payloads: 1815
- total tokens: 14,864,850
- 2-byte tokens: 1,412,544
- 3-byte tokens: 6,743,674
- 4-byte tokens: 6,022,446
- 5-byte tokens: 686,186

The earlier "codec" 2/3/4-byte rule is wrong (it misses the 5-byte branch).
Token values are read little-endian from those bytes.

## 2. Correct token -> point mapping (uniform time, not fixed angle)

The old fixed-angle mapping `col = col0 + j` is wrong. Tokens are
**uniform-time samples**; the mirror speed wobbles, so a constant `col+j`
mapping drifts ~19 columns per payload.

Parameters (in `work/agent_bitfields_helper.py`):

- type-2 stream `c2`, unwrapped angle `a2u`
- type-9 payload header counter `C` (u32 at `payload+8`); unwrap cumulative
  `Cu`; `T = Cu/16 + off` with `off = 269,176,501`
- `shot_ticks = 5,056,562 / 8190 = 617.40659` encoder ticks per token
- token time `T_j = T[pi] + j * shot_ticks`
- mirror angle at token `a2T_j = interp(T_j, c2, a2u)`
- `step = 2*pi/5400`
- global best mapping: `S = floor(a2T_j/step + cs)`, `row = S//5400 + ro`,
  `col = S % 5400`, with **cs ≈ 4198.3** (global scan 4194–4206 gave best
  around 4198.25–4198.5; earlier L5-only scan gave 4199) and **ro = -107**.

Validation: on aligned stretches this maps tokens to the oracle grid cells
one-for-one; in payload 0 row 0, the first valid token (j=669) maps to
(col=1472,row=0) whose oracle point has I=61.96 and range 1.591 m, matching the
first oracle point.

### 2.1 Parallax residual and oracle range parity offset

The uniform-time mapping predicts geometric column from encoder angle, but the
oracle `row/col` are geometric angles; a range-dependent parallax causes
occasional ±1-column shifts. Consequence: a single global `cs` aligns a subset
of tokens/stretches; outside them the mapped cell can be off by one (or more)
column. In aligned stretches we found:

- Oracle range K = `rng / Q`, `Q = 0.00022866554`.
- Comparing `dK = K[j]-K[j-1]` to the token-decoded raw range delta `zR`, the
  residual is dominated by `±3.2` (fractional part varies ~0.2–0.27 with row/Q
  drift):
  `dK ≈ zR + 3.2 * (+1 if j odd else -1)`.
- For aligned L3 tokens the sign/offset is tied to **token index j parity**
  (not geometric column parity): 99%+ of aligned tokens have odd j → positive
  offset and even j → negative offset. Fractional residual varies by row
  (e.g. 3.2 on row 0 and row 455, ~3.27 on row 0 early stretch).
- Because of this, all range comparisons below use
  `corr = 3.2 * (+1 if j&1 else -1)`, `dR = round(dK - corr)`.

## 3. Token class bit layouts and exact field rules

Fields below are numbered from bit 0 = LSB of the little-endian token value.
`zigzag(x) = (x>>1) ^ -(x&1)` for non-negative x; for standard zigzag of a
signed delta `d`: `zzinv(d) = 2*d if d>=0 else -2*d-1`.

### 3.1 2-byte class (L2): prefix `bit0 = 1`

| bits | width | meaning |
|---|---|---|
| 0 | 1 | prefix `1` |
| 1–5 | 5 | intensity delta: `zI = zigzag(bits1-5)` (±16) |
| 6–12 | 7 | range delta: `zR = zigzag(127 - bits6-12)` (±64) |
| 13–15 | 3 | unknown field D3 (values 0..7) |

Verified:
- `bits1-5` matches oracle intensity deltas with local intensity calibration
  scale (median ratio dI/zI ≈ 3.85 in aligned set; 1.0/2.8/2.95 in clean
  stretches depending on region).
- `bits6-12` inverted-zigzag formula matched **63–70%** of near-aligned L2
  tokens (70% for mode-0-ish group, 57–65% others; residual mismatches are
  mapping/parallax or edge tokens). In exact clean stretches (payload 299 row
  455) it matched every L2 token.
- There is **no separate mode field** in L2; bits 1–2 are just the low bits of
  the 5-bit intensity delta field.

### 3.2 3-byte class (L3): prefix `bits0-1 = 01`

| bits | width | meaning |
|---|---|---|
| 0–1 | 2 | prefix `01` |
| 2–3 | 2 | mode/subformat: 0 and 1 are normal; 2/3 mostly special/no-return |
| 4–10 | 7 | intensity delta: `zI = zigzag(bits4-10)` (±64) |
| 11–18 | 8 | range delta: `zR = zigzag(bits11-18 - bias)`, `bias = 128` for mode 0, **`bias = 158` for mode 1** |
| 19–22 | 4 | unknown field D4 |
| 23 | 1 | pad, almost always 0 (3 exceptions in 26,527 aligned tokens) |

Exact verification on the first 50 payloads (`/tmp/agent_bitfields_correct.npz`):
- mode 0: `zR = zigzag(bits11-18 - 128)` matched **16,644** aligned tokens
  (residual |dK-corr-zR| < 0.1).
- mode 1: `zR = zigzag(bits11-18 - 158)` matched **7,022** aligned tokens;
  in near-aligned mode-1 regions it matched 70.5% (remaining = parallax/shift).
- `bits4-10` intensity delta verified: mode 0 local ratio median **3.84**
  (p10 3.48, p90 4.07, n=8,165 with |zI|>=2); mode 1 ratio median **0.80**
  (p10 0.70, p90 0.98, n=6,519). This shows the mode/region selects the
  intensity quantization scale (see §4).
- Note bit 18 is the MSB of the 8-bit range field and is 1 for all valid
  range deltas ±64; bit 11 is the zigzag sign/parity bit (1 = negative delta).
  Do not mistake bit 11 for a standalone parity bit: it is the LSB of
  `128+zigzag` and is exactly why range-delta sign correlates with j parity.

### 3.3 4-byte class (L4): prefix `bits0-2 = 001`

| bits | width | meaning |
|---|---|---|
| 0–2 | 3 | prefix `001` |
| 3–4 | 2 | mode/subformat: 0/1 normal, 2/3 special/no-return |
| 5–11 | 7 | intensity delta: `zI = zigzag(bits5-11)` (±64) |
| 12–25 | 14 | range delta: `zR = zigzag(bits12-25 - bias)`, `bias = 128` for mode 0, **`bias = 158` for mode 1** |
| 26–30 | 5 | unknown field (bit 26 is 0 in all aligned tokens; bits27-30 = D4-like field) |
| 31 | 1 | pad, 0 |

Verification on aligned/near-aligned L4 tokens:
- mode 0 bias 128 matched **85.8%** (n=2,460)
- mode 1 bias 158 matched **83.5%** (n=2,352)
- mode 2/3 bias matches 0% (special/no-return)
- intensity field `bits5-11` verified in clean stretch payload 299 row 455
  (scale 2.95) and in row 0 (scale ~1.0–2.8); median dI/zI ratios in aligned
  set 3.65–3.84.

### 3.4 5-byte class (L5): prefix `bits0-4 = 00001`

Earlier findings (from `work/agent_bitfields_L5pool2.py` etc, under corrected
uniform-time mapping):

- prefix bits 0–4 = `00001`; bits 5–6 = mode (0/1 normal, 2 mostly
  special/no-return/other); bit 7 ≈ token parity `j&1` (100% in observed
  tokens); bits 8–38 data; bit 39 = 0.
- sentinel token: `bytes[1:4] == 00 4b 7b`, i.e.
  `((v>>8)&0xffffff)==0x7b4b00`; maps mostly to invalid oracle cells —
  exclude it.
- 1,395 mode-0/1 non-sentinel valid tokens across 27 payloads:
  - `f5 = (v>>25)&63`; `b24=(v>>24)&1`; `r5 = K - 512*f5`.
  - `r5` percentiles `[1021,1523,1643,1826,1938,2071,2252,2369,2791]`;
    after per-payload column polynomial deg-4 residual std **179.6**.
  - bit 24 correlates with residual 0.597; mean residual bit24=0/1 =
    −108.7/+105.8.
  - adding bits 8–23 gives R² 0.315; adding bits 8–24 gives R² 0.683,
    residual std 109.5 (coefficients not clean powers of two because of
    residual mapping/parallax).
  - bits 8–15 linearly predict oracle E57 I with test R² ≈ 0.60 pooled;
    bits 16–23 unrelated to I; bits 24–30 are range high bits.
  - L5 exact low-9 range bits and exact intensity field remain **unresolved**
    (candidate ΔI field around bits 8–15; needs exact parallax-corrected
    alignment).

### 3.5 The 2-bit mode field and D3/D4 fields

- **Mode bits** (L3 bits2-3, L4 bits3-4, L5 bits5-6):
  - 0 and 1 are the two normal subformats; 2/3 are mostly special/no-return
    (mode 2 tokens dominate the no-return region at the start of payload 94,
    and mode 2 L5 tokens fail the normal range formula).
  - Mode correlates strongly with oracle intensity bands and with the local
    intensity quantization step: in aligned L3 mode 0 median dI/zI = 3.84,
    mode 1 = 0.80; mode 1 is concentrated at low E57 I (<64/255).
  - The range-field bias difference (128 vs 158) is empirical and exact on
    aligned tokens; likely tied to the same subformat/scale selection but the
    reason for +30 is not understood.
- **D3 (L2 bits13-15) / D4 (L3 bits19-22, L4 bits27-30, L5 bits35-38)**:
  - Not part of ΔI or ΔR: changing D4 while keeping bits 0–18 fixed does not
    change the decoded intensity or range delta; D4 is uncorrelated with
    oracle X,Y,Z,I,rng,el,az,R,G,B (rank |r| < 0.04).
  - Not a deterministic function of the other token bits (2,694 collisions
    with >1 D4 value out of 7,541 unique keys bits0–18; bit-wise linear GF(2)
    fit fails for most bits).
  - D4 correlates with bit 11/range sign and j parity (rank r ≈ 0.50 / −0.53);
    values are concentrated at 0 and 10 (binary 1010) depending on token
    parity/sign, with a broad tail 1..15. D3 similarly has all values 0..7.
  - Exact meaning unresolved; likely a separate flag/checksum/aux field rather
    than intensity or range.

## 4. Intensity calibration / local lattice

Oracle E57 intensity `I` (0..255 scale = `I_grid*255`) is a nonlinear
calibration of raw scanner intensity. The token encodes raw intensity deltas
`zI`; the oracle intensity difference is `dI ≈ s * zI` with a locally smooth
scale `s` that varies by row/column/region:

- payload 299 row 455 clean stretch: `s ≈ 2.95`; `dI = 2.95*zI` to ±0.03.
- payload 0 row 0 early (cols 1472–1670): `s ≈ 0.98`; later (cols 1848+):
  `s ≈ 2.8`.
- aligned L3: mode 0 median 3.84, mode 1 median 0.80; aligned L2/L4 medians
  3.65–3.85.
- Because of this quantization, oracle I values locally form a lattice with
  step ~0.8–4.0 (in I*255 units), which is why intensity deltas match to
  ±0.1–0.5 and why naïve pooled intensity correlations are noisy.

## 5. Negative results / corrections to earlier notes

- The old fixed-angle mapping (`col=col0+j`) and all bit-vs-oracle
  correlations/trees computed under it are invalid due to mirror-speed drift
  (~19 cols/payload). Re-run with the uniform-time mapping above.
- The codec agent's 2/3/4-byte tokenizer rule is wrong; the 5-byte class is
  real (686,186 tokens).
- `t4` alpha-table row mapping is unreliable (±3 rows); use `t2` revolution
  count for row.
- Generic codecs (zlib/lzma/etc) and byte-level encryption/XOR were ruled out
  by the codec agent; fields are bit-packed delta-coded records.
- L5 mode-2 tokens and the sentinel token must be excluded from normal range
  analysis; they often map to invalid oracle cells or fail the range formula.
- Earlier L5 `f5` correlations under the old mapping are superseded by the
  pooled uniform-mapping numbers in §3.4.

## 6. Verification commands

Run from the repository root:

```bash
# 1. Tokenizer rule: 8190 tokens/payload, all bytes consumed
uv run --with numpy python3 work/agent_bitfields_rulecheck.py

# 2. Global uniform-time mapping scan (ro/cs)
uv run --with scipy --with numpy python3 work/agent_bitfields_uni_scan.py

# 3. Gather aligned tokens for first 50 payloads (writes /tmp/agent_bitfields_correct.npz)
uv run --with scipy --with numpy python3 work/agent_bitfields_gather_correct.py 50 /tmp/agent_bitfields_correct.npz

# 4. Re-check field formulas on aligned tokens (new verification script)
uv run --with scipy --with numpy python3 work/agent_bitfields_verify.py

# 5. L5 pooled analysis
uv run --with scipy --with numpy python3 work/agent_bitfields_L5pool2.py
```

Key files:
- `work/agent_bitfields_rulecheck.py` — tokenizer proof.
- `work/agent_bitfields_helper.py` — streams, oracle grid, parse/mapping helper.
- `work/agent_bitfields_correctmap.py`, `agent_bitfields_uni_scan.py`,
  `agent_bitfields_uni_perpay.py` — uniform-time mapping.
- `work/agent_bitfields_L5pool2.py` — L5 pooled data.
- `work/agent_bitfields_verify.py` — NEW verification script for the field
  formulas above.
