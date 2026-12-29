# Type-9 point-stream codec findings (agent_codec, 2026-12-22)

Scope: bytes-only analysis of `raw/dataentry_1771.bin` type-9 payloads (17-byte
header + data) vs `/tmp/oracle.npz` (6,476,266 valid points, grid 2756x5400).
All results are quantitative and reproducible from the `work/agent_codec_*.py`
scripts. No Leica SDK/code used; no raw/target files modified.

## Headerline summary

- No generic compression codec (zlib/deflate/gzip/bz2/lzma raw LZMA1/LZMA2 all
  filter combos/zstd frame+magicless+dict/brotli/lz4 frame+block+dict/snappy/
  LZF/LZ4-block/LZJB/FastLZ-L1/LZSS/LZO1X), with byte transforms (identity,
  byte-reverse, per-byte bit-reverse, nibble swap, both, nibble bit-reverse,
  nibble deinterleave, even/odd deinterleave, byte delta, byte XOR-delta) at
  offsets 0..64 with header as dict, decrypts the type-9 data.
- No bit-level Rice/Golomb/exp-Golomb (all 8 bit phases, LSB/MSB, k=0..8,
  signed/unsigned), no byte-varint with continuation bit at any bit position
  0..7 (7-bit chunks, order variants, signed/unsigned) produces distributions
  distinguishable from a shuffled-byte null. (Details below.)
- **New structural finding:** the data IS a byte-oriented variable-length token
  stream: token length is encoded in the low 2 bits of byte 0 (with bit0=1 →
  2-byte token; bit0=0,bit1=1 → 3-byte; bit0=0,bit1=0 → 4-byte). These tokens
  tile every payload completely to the last byte. A 2/3/4-byte token taxonomy,
  not a raw codec output. The token payloads have strong fixed/biased bit
  layouts per (length, subtype) class. This is the strongest lead for decoding;
  it also explains the previous "3-byte P/Q records" observation.
- Header bytes 7..16 are bit-packed metadata/state, not a compression dictionary
  or generic codec seed; they contain a 1-bit-shifted duplicate copy relation
  (h12 ≈ 2*h7, h14 ≈ 2*h9+1, etc.).
- Entropy/range-coder hypothesis is ruled out quantitatively: output is far
  from uniform (H(byte)=6.82 overall, 6.96 first 6k bytes vs 8.0; 78% even bytes;
  bit P(1)=0.347; fixed bits at exact 24/32-bit period), while a range/ANS
  coder over generic point data would remove such fixed byte-position bias.

## 1. Generic codecs / transforms — all negative

Script: `work/agent_codec_libs.py`, `work/agent_codec_tests.py`.

Tested on payload 0 and 1 data (and full payload incl. 17-byte header), plus
10 byte transforms (identity/reverse/bitrev/nibswap/both/nibrev/deint_lh/even/
odd/evenodd/delta/xordelta) and offsets 0,1,2,3,4,8,12,16,32,64:

- Python/lib codecs: zlib (wbits 15, raw -15), gzip, bz2, lzma (alone, raw
  LZMA1 with lc=0..4,lp=0..2,pb=0..4,dict=1MB; raw LZMA2), zstandard (frame,
  magicless, with dict = header[0:17], header[7:17], header[:7]), brotli,
  lz4.frame, lz4.block (with uncompressed_size 10MB and dict variants), snappy.
- Custom decoders: LZF, LZ4 raw block, LZJB, FastLZ level1, LZSS (4KB window),
  simplified LZO1X.
- Results: 0 hits >512 bytes. Only spurious tiny raw-deflate decodes of 1-106
  bytes (e.g. rev/8 rawdeflate gives 106 x 0xb4) which are noise. zlib zdict and
  lz4 dict with header bytes: 0 hits. zstd magicless/dict: 0 hits.
- LZMA raw filter sweep: 0 hits.

## 2. Entropy coding / bit-level hypotheses — ruled out

Script: `work/agent_codec_entropy.py`, `work/agent_codec_validate.py`.

Basic statistics first 6000 data bytes (payload 0):
- H(byte)=6.961 bits, H(low nibble)=3.453, H(high nibble)=3.677.
- Bit P(1)=0.347; i.i.d. bit entropy 0.932 bits.
- P(byte even)=0.744, P(low nibble=0)=0.259.
- H(byte_{i+1}|byte_i)=4.449 bits (strong order-1 Markov structure).
- Bit conditional entropy: H(next)=0.9317, H(next|prev1)=0.9317,
  H(next|prev2)=0.9253, H(next|prev3)=0.9236 → no useful bit-level context.
- Bit P(1) profile per byte over all data: [0.221,0.319,0.368,0.239,0.516,
  0.326,0.396,0.220] (bit4 fair coin, others biased); 78% even. Stationary mod
  k=2..32 over interior bytes => byte-oriented, not a stationary bitstream.

Bit-level decoders:
- Rice/Golomb/exp-Golomb over 6000 bytes, all 8 bit phases, LSB/MSB, k=0..8,
  signed via zigzag: best smallness scores (k=1) are a trivial artifact of bit
  bias; shuffled-bit null gives P(|v|<=64) mean 0.751/max 1.000, identical to
  original. For k=3..7, decoded (n, median|v|, ac1, std) on original vs
  shuffled-byte null are statistically indistinguishable, e.g.:
  - k=4 LSB: orig (29761, 13.0, -0.041, 30.4) vs null (30026, 14.0, 0.004, 30.2)
  - k=5 LSB: orig (26073, 32.0, -0.054, 59.5) vs null (26744, 28.0, -0.002, 58.4)
  - k=6 LSB: orig (23737, 59.0, -0.058, 111.5) vs null (24097, 49.0, -0.007, 114.4)
  No decoded sequence shows value autocorrelation or smooth cumsum beyond the
  random-walk baseline.
- Byte varint with continuation flag at bit 0..7, 7-bit chunks, bit/accumulation
  order variants, signed/unsigned on 3000 bytes: best P(|v|<=64) 0.78 vs
  shuffled-byte null 0.456 (again just byte bias); signed decodes have huge
  stds (1e9..1e10) or counts inconsistent with shot count; no plausible
  delta sequence.
- Fixed-width raw value/delta entropy on naive bit-packed payload 0: w=8..24
  H(value)=6.96..11.15 bits, H(delta)=8.45..11.56, H(delta2)=9.28..11.67;
  no width gives a bounded Laplacian delta (median |dv| ranges 67..4.2e6,
  incompatible with oracle Δk median |33| / ΔI ~0.014).
- Static Huffman over nibbles/bytes, ANS/rANS, or adaptive context binary coder
  are ruled out by: byte-periodic fixed bits (see token section), exact
  nibble-position distributions independent of payload, and the near-uniform
  output expected from arithmetic/range/ANS coders not present (H(byte)=6.8,
  P(bit0=1)=0.221, P(low nibble=0)=0.295).

## 3. New structural discovery: variable-length tokens

Scripts: `work/agent_codec_tokcount.py`, `work/agent_codec_tokbits.py`,
`work/agent_codec_subtype.py`, `work/agent_codec_pairs2.py`,
`work/agent_codec_smooth*.py`, `work/agent_codec_runparity.py`.

Token framing rule (tiles every payload exactly):
- first byte low nibble low 2 bits:
  - `bit0=1` (odd low nibble) → 2-byte token (1-bit prefix), payload bits 1..15
  - `bit0=0, bit1=1` (low nibble ≡2 mod4: 2,6,a,e) → 3-byte token (2-bit
    prefix 01), payload bits 2..23
  - `bit0=0, bit1=0` (low nibble ≡0 mod4: 0,4,8,c) → 4-byte token (2-bit
    prefix 00), payload bits 2..31
- This is equivalent to a bit-level prefix code read LSB-first: `1`→2B,
  `01`→3B, `00`→4B. Token bytes are byte-aligned.

Token counts over all 1815 payloads (`dataentry_1771.bin`):
- total tokens = 15,298,748; mean 8429.06/payload, std 197.44, min 8214,
  max 9076.
- mix: 3-byte 6,771,774 (44.3%), 4-byte 6,603,539 (43.2%), 2-byte 1,923,435
  (12.6%).
- Expected grid cells/payload = 14,882,400/1815 = 8199.67. Raw tokens are
  ~2.8% above cell count on average, and per-payload count varies by ±2.3%
  (real variation, not a token-length-table artifact: single low-nibble length
  modifications cannot reduce std; best single changes were worse).
- Header clock C (bytes0-3 u32 LE) step ~80,905,000 ticks (std 32), span
  146.76e9 ticks = 276.26 s at 531.25 MHz (E57 duration 276.41 s). No shock:
  payloads are fixed-time chunks, so token count variation implies occasional
  extra tokens per shot or raw sampling > E57 grid cell count.

Per-token types (length, subtype = low nibble bits2-3) have distinct internal
bit profiles; examples (P(1) per bit, LSB-first within token):
- L3 subtype 0 (lo0=2, 49% of L3): bits0-3=0010 fixed; bits4-7 normal high
  nibble distribution [0.43,0.41,0.35,0.18]; bits8-10 ~0.05/0.01/0.00, bit11
  ≈0.50; bits12-15 uniform 4 bits; byte2 low nibble [0.49,0.48,0.94,0.16]
  (mostly values 4-7); byte2 high nibble [0.43,0.12,0.46,0.00] (values mostly
  0/5, bit23≈0).
- L3 subtype 1 (lo0=6): same layout but bits8-10 non-zero [0.23,0.17,0.05],
  byte0 high nibble flatter; subtype bits2-3 = 10.
- L3 subtype 2 (lo0=a): byte2 high nibble biased to 5/0; bit18=0.70.
- L4 subtype 1 (lo0=4, 78% of L4): bits0-3=0100 fixed; byte1 low nibble 0
  (93%: bits8-11≈0); bits12-15 uniform; byte3 low nibble 0 (83%+14% 8);
  byte0 high nibble odd (bit4=0.92) with bits5-7 [0.36,0.36,0.18];
  byte2 high nibble [0.64,0.42,0.19,0.06] geometric.
- L2 tokens: bit0=1 fixed; bits1-3 biased decreasing [0.36,0.35,0.24];
  bits4-5 low, bits6-10 near-uniform, bits12-15 biased.
- Subtype bit patterns show that the byte0 nibble is genuinely a 2-bit length
  code + 2-bit subtype/field; MI matrix confirms bits0-1 are independent of
  payload within fixed-length classes, and bits2-3 are data/subtype.
- There are occasional exact anomalies: e.g., L3 subtype0 tokens with byte1
  low nibble 6/7 (rare, ~0.2-0.7%) have bit11 flipped relative to usual 8/0
  pattern, suggesting another data bit can occupy bit8/bit10.

### Alternating bit / P-Q observation explained

In runs of consecutive L3 subtype0 tokens, bit11 (bit3 of byte1 low nibble,
which selects nibble 8 vs 0) alternates almost deterministically: between
consecutive subtype0 tokens with no intervening token, P(flip)=0.980
(45,030 transitions: 44,143 flip, 887 not). With one intervening 4-byte token,
P(flip=0)=0.988; with one intervening 2-byte token, P(flip=0)=0.85-0.98; with
two intervening tokens P(flip=1)≈0.96. This matches bit11 being close to the
parity of the **token index** (with ~2% exceptional tokens where bit8/bit10
intrudes), not a data sign bit. However, across long mixed-type sequences,
bit11 parity vs global token index changes phase in long blocks (Chunked match
rates are 0.98-1.00 or 0.00-0.05, i.e. exact alternation with phase slips, not
random). This indicates that the "P/Q" alternation is a structural parity/phase
marker tied to a counter that resets/flips at some token types or extra
tokens, not range/intensity data. The accompanying byte2 high-nibble difference
(P: d≈5, Q: d≈0 in clean runs) means the parity bit is correlated with byte2
high bits — so either two alternating channels/token subtypes or a packed
multi-bit field spanning these positions.

Pair analysis (`smooth2.py`, `pairfields.py`, `pairs2.py`):
- Treating (P,Q) as one 6-byte pair (bit11=1 then 0) gives a smooth signal in
  Q token bits: per-bit autocorrelation across pairs for Q byte2 bits is
  [bit19 ac1 +0.93, bit20 +0.55, bit21 +0.42, bit22 +0.85, bit23 +0.59];
  contiguous high-bit slices of Q token (bits 19..23 etc) have ac1 ~0.88.
  P token byte2 bits have ac1 ~0.4 or less, and some negative (bit21 -0.27).
  This is suggestive of an absolute slowly varying field in Q's byte2 high
  bits, but no bit slice gives autocorr >0.95 as expected for E57 absolute
  range k (adjacent valid-cell ac1=0.9987) or intensity I (ac1=0.9766).
- Within pairs, cross-nibble MI is dominated by bit11/byte2 parity
  (e.g. nibble2↔nibble2 MI 0.92 bits); all other cross-nibble MI ≤0.28 bits.
- Token-index alignment attempts vs oracle: per-payload token-type fractions
  correlate with oracle valid fraction (len3 fraction +0.60..+0.73, len4
  fraction -0.60..-0.74 depending on window width/offset), and canonical
  correlation across payloads peaks at row offset ~0 for simple features (col
  offset ~2200-3000, width 8200 cells). But per-token correlation of len/type
  with oracle validity is weak (max |r| ~0.3-0.4 at scale 0.975), and candidate
  token fields (byte2, nibble fields) correlate with oracle k/I at most
  r≈0.5. So exact per-token→cell mapping is not yet established; the coarse
  payload correlation may reflect scene-level modulation of token type mix.

## 4. Header bytes 7..16 as coder state / dictionary / predictor

Scripts: `work/agent_codec_hdrbits2.py`, `agent_codec_hdrshift.py`,
`agent_codec_hdcrcorr.py`, `agent_codec_hdrtok.py`, `agent_codec_validate.py`.

- Header layout: bytes0-3 u32 LE counter (531.25 MHz clock, step ~80.905M),
  byte4 group (steps every ~53 payloads), byte5=0, byte6 mode ∈{0x10,0x30,0x50},
  byte10 mostly 1 (1..6), byte11 = h6+0x70 (0x80/0xa0/0xc0), bytes7,8,9,12..16
  bit-packed state.
- Header bytes7..11 vs 12..16 bit-level relation (LSB-first stream order):
  bits 4..7 of bytes7..11 match bits 5..8 of bytes12..16 (match rates
  0.86,0.91,0.97,1.00); bits 18..26 match bits 19..27 (0.58..0.97). Whole
  shifted streams do not match (mean 0.66, most bits ~0.5), so it is not a
  literal 1-bit copy of the whole 40-bit region.
- Byte-level duplicate relations: h12 = 2*h7 + small even delta mod 256
  (P(|d|<=8)=0.858, h12 always even); h14 = 2*h9 + 1 + small delta
  (P(|d|<=8)=0.943); h15 low nibble = 2*h10 + bit0. h13 even 99.6%.
  h8/h13/h16 are uniform/un-correlated. No header field correlates with
  payload index (wrapped counters/state).
- h6 mode sets the first data byte's low nibble: h6=0x10→lo=2 (404/540
  tokens, len3 subtype0), h6=0x30→lo=6 (169/297, len3 subtype1),
  h6=0x50→lo=4 (592/978, len4 subtype1) or lo=10 (144/978, len3 subtype2);
  overall first-token-length matches h6 class 0.777. Mode h11 mirrors this.
- Header bits do not encode the first token's data fields: strongest
  correlation of any header7..16 bit with first-4-data-byte bits is |r|=0.61,
  all strong pairs involve h6/h11 mode bits vs byte0 low-bits/first-token type;
  only 19/2560 bit pairs have |r|>0.3. Thus header is not a predictor/dictionary
  seed for the point fields (or is encrypted/scaled separately); LZ dict tests
  (zlib zdict, zstd dict, lz4 dict) also produce 0 hits.
- Header bytes7..16 are 10 bytes = 80 bits; per-bit profile has fixed bits
  (e.g., byte10 bits [0,0,0,0,0,0.01,0.01,0.99] = mostly 0x01; byte11 bits
  [1.0,0.52,0.16,0,0,0,0,0] = mode+zero) consistent with a bit-packed
  metadata struct rather than arithmetic/range coder state.

## 5. Open leads / next steps (ranked)

1. **Token field layout**: The byte stream is definitely a 2/3/4-byte token
   stream with 2-bit prefix length code; the payload bits have fixed bitfields
   per (length, subtype). Need to determine the exact bit-level field split
   (candidate widths that align with 2-bit length differences: payload bits
   excluding prefix are 15/22/30 bits, or 20/28 bits after fixed 4-bit tag;
   detect monotonic P1 runs and MI blocks per subtype; note 4-byte subtype1 has
   uniform bits12-15, geometric byte2 high nibble, etc.). Try decoding each
   subtype as 2 bit-packed fields with widths inferred from the 4-bit
   increment per extra byte, and validate against oracle via coarse alignment.
2. **Extra tokens / token count**: tokens are 2.8% more numerous than E57 grid
   cells and count varies 8214..9076 per payload while payload duration is
   constant; excess correlates +0.98 with count of L4 subtype0 tokens (mean
   759, std 632) and +0.82 with total 2-byte tokens. Investigate whether some
   token types are extra/non-cell or whether raw sampling/column count differs
   from the E57 5400 grid.
3. **Byte2 alternating bits**: L3 subtype0 tokens have bit11 parity-like
   alternation with rare phase slips; byte2 high nibble (bits20-22) is strongly
   correlated with bit11 in clean runs (P/Q d≈5 vs0). Test whether bit11+byte2
   high bits together form a multi-bit field (e.g. bit-interleaved / packed
   across bytes) or two interleaved channels/token subtypes; search bit
   permutations / field groupings using MI block structure.
4. **Alignment**: use a clean subtype run with known per-token field candidates
   and search per-token alignment vs oracle (scale ~0.973-0.98 tokens/cell,
   col offset ~2200-3000, row offset ~0) using correlation of candidate fields
   with oracle k/I and validity; verify exact token→cell mapping before
   decoding range/intensity.

## Files added by this task

`work/agent_codec_*.py` (exploration, tokenization, MI, codec tests, entropy
tests, header tests) and this `work/agent_codec_findings.md`. No existing
`work/NOTES.md` or `work/*.py` files were modified; `raw/` and `target/`
untouched.
