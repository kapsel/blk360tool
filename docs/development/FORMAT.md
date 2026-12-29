# BLK360 raw capture → E57 format and decoder specification

Concise reference for the black-box raw type-9 decoder implemented in
`src/blk360tool/raw.py`.  Derived only from bytes in `raw/` and `target/`.

## Raw container

`dataentry_<scan>.bin` records: `[type:u8][3 flags][len:u32 LE][payload]`.
Types used: 2 = fast encoder entries (64 entries/record), 4 = slow encoder
entry (1/record), 9 = point payload, 6/7/8 = metadata/calibration headers.
`dataentry_<scan>.proto` carries scan id/sequence/timestamps; type-2/subtype-3
entries with field 9 fixed64 `tiltX,tiltY` are the IMU entry.
`datasequence_<seq>.proto` carries camera calibration (`cameras[1..4]`:
`R,t,P,vignette_grid,colour_matrix`) and acquisition GPS timestamps.

## Type-9 payload

`[17-byte header][exactly 8190 variable-length tokens]` = 8192 point slots:
header `V0`, header `W`, body tokens 0..8189.

Token length from first byte (LSB-first prefix):
`b0&1 -> 2`; `(b0&3)==2 -> 3`; `(b0&7)==4 -> 4`;
low3==0 and `b0&0x10` -> 5; low3==0 and bit4 clear -> 6.

Header:
- `full40 = u40_le(bytes 0..4)`, `T0 = full40 // 16`.
- `H = u80_le(bytes 7..16)`: `V0=H&((1<<27)-1)`, `mode_init=(H>>37)&3`,
  `W=(H>>41)&((1<<27)-1)`, `X12=(H>>68)&0xfff`.
- `base = (X12 - T0) & 4095`; `parity_flag = (hdr[6]>>7)&1`.
- header point 0 uses `V0` state and `mode=(hdr[6]>>5)&3`; header point 1
  and body carried state use `W`, `mode_init`.

Token fields (zigzag `P(x)=(x>>1)^-(x&1)`):
- L2: 7-bit range delta, 5-bit intensity delta, 3-bit `D`; inherits mode.
- L3: 2-bit mode, 7-bit intensity delta, 8-bit range delta, 5-bit `D`.
- L4: 2-bit mode, 7-bit intensity delta, **15-bit** range delta (bits 12..26),
  5-bit `D`.
- L5: mode, parity bit7, 8-bit `S`, 19-bit `U`, 5-bit `D`.
- L6: mode, parity bit7, bit8=0, 8-bit `S` bits9..16, 19-bit `U` bits17..35,
  12-bit absolute time `Y` bits36..47; no `D`.

State: `U,S,mode`. L2/L3/L4 accumulate deltas; L3/L4 set mode first. L5/L6
anchor (`mid=(Ufield>>15)&15 !=12`) sets carried `U,S,mode`. Sentinel
(`mid==12`, `Ufield=0x67B4B`, `S=0`) emits its own speculative point
(~75 m, I=0) then restores earlier carried state; tokens after a sentinel
until the next anchor are dropped.

Timing: `T_hdr0=T0`, `T_hdr1=T0+base`. For normal token j:
`T_j = T_prev + bcur + P(D_j)`. For L6: `Y` resolves absolute time modulo
4096 near `T_prev+bcur` and sets a new `bcur`. Encode global time is
interpolated into unwrapped type-2/type-4 angle streams:
`theta2=interp(T,c2,a2u)`, `theta4=interp(T,c4,a4u)`.

## Geometry / grid / intensity

- Cell: `step=2*pi/5400`, `Sgrid=floor(theta2/step)`,
  `row=Sgrid//5400 - row_offset`, `col=Sgrid%5400` (row_offset aligns the
  first raw cell to row 0; 106 for seq024).
- Direction: `beta=theta2 - c0` (`c0=2.760228316466162`),
  `d=-cos(beta)*u(theta4)+sin(beta)*z`;
  `X=-R cosβ cosθ4`, `Y=-R cosβ sinθ4`, `Z=R sinβ`.
- Range: `R = A*U + B[2*mode + parity_eff]`,
  `A=0.0002286580115634195`, `parity_eff=(slot_index&1)^parity_flag`;
  default `B` is the scan1771 fit (use `fit_scan_calibration` / `calibrate`).
- Intensity: `T(S,m)=(S+floor(S/16)/16)/4^m`; `F(rng)` is a 256-knot
  piecewise-linear LUT at `5/17 m` spacing (`_intensity_lut.py`);
  `I=clip(F(R)*T/255,0,1)` if `S` valid (`7..92` modes 0/1, `15..92` mode2)
  else 0.

## Validity / cells

Sample rule: continuous FOV `sin(beta)>=-sqrt(3)/2`, not sentinel, not
post-sentinel region, `R>=0.6`, valid `S`, inside grid.  Cell emission: a
grid cell is active iff its first raw sample passes the rule; then all
FOV-passing samples in that active cell are emitted.  Raw time order is
row-major.  An external target-side edge/noise mask removes ~1.9% of
raw-valid cells in seq024 and is not encoded in raw fields; see
`target_filter_note.md`.

## E57 output

Points written row-major as float32 `X,Y,Z,I`, uint8 `R,G,B`, row/col
bitstreams; 1024-byte pages with big-endian CRC-32C at each page tail.
Raw metadata template (`metadata.py`) adds sensor fields, acquisition times,
IMU/gravity, pose quaternion and `blk360:imu`/`blk360:raw` XML blocks.
RGB/thermal are separate projection stages; panoramas stitch raw photos or
Lepton frames onto equirectangular directions.

## Known unresolved limits

- Exact target-side edge/noise mask not reproduced; optional target-like
  heuristic is approximate.
- Per-scan calibration offsets must be fitted against a target E57
  (`calibrate`, `--fit-to`, `--auto-calibrate`) for exact geometry on scans
  other than seq024.
- RGB/thermal colour grade is approximate vs vendor output.
