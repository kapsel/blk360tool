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
- The formulas below are the single-offset geometry of the target files.  The
  default is the mirror model, see "Scanner calibration".
- Direction: `beta=theta2 - c0` (`c0` per scan, see "Scanner calibration"),
  `d=-cos(beta)*u(theta4)+sin(beta)*z`;
  `X=-R cosβ cosθ4`, `Y=-R cosβ sinθ4`, `Z=R sinβ`.
- Range: `R = A*U + B[2*mode + parity_eff]`,
  `A=0.0002286580115634195`, `parity_eff=(slot_index&1)^parity_flag`;
  `B` per scan, see "Scanner calibration".  `A` is the same for every scan:
  `c/(2*n*2^16*10 MHz)` with the refractive index of air `n=1.000286`.
- Intensity: `T(S,m)=(S+floor(S/16)/16)/4^m`; `F(rng)` is a 256-knot
  piecewise-linear LUT at `5/17 m` spacing (`_intensity_lut.py`);
  `I=clip(F(R)*T/255,0,1)` if `S` valid (`7..92` modes 0/1, `15..92` mode2)
  else 0.

## Scanner calibration

Everything needed to turn `U` and `theta2` into metres and elevation is in the
capture.  Implemented in `scanner_calibration.py`; names are ours.

**Stored constants.**  Record type 7 of `dataentry_<scan>.bin` is a protobuf
message, byte-identical for all scans of a scanner and identical to top-level
field 14 of `datasequence_<seq>.proto`.  Used from it (paths are field numbers;
floats are packed float32).  Scanner A is the one behind the 33 reference files,
scanner B the one behind scan 4504:

| Path | Our name | scanner A | scanner B |
|---|---|---|---|
| `1.1.5`, first value | mirror zero `z` (rad) | -2.324798 | 1.729328 |
| `1.5.3` | clock delay `k` (encoder ticks) | 230825 | 230825 |
| `1.2.11.2` / `1.2.12.2` | base distance `D[p]` (m), parity 0 / 1 | 0.031326 / 0.039547 | 0.026802 / 0.033191 |
| `1.2.11.3` / `1.2.12.3` | mode steps `e[p][m]`, units of 2048 ticks of `U` | 0, .010853, .006672 / 0, .019623, .018478 | 0, .009252, .011577 / 0, .011275, .015741 |

**Mirror zero.**  `c0 = w*k - z (mod 2 pi)`, where `w` is the slope (rad per
tick) of the least-squares line through all type-2 entries of the scan
(unwrapped angle against counter).  This is the single-offset geometry: one
`c0` for the whole scan, as in the target files of scanner A.

**Range offsets.**  Every mirror turn the beam hits the scanner's own base
just past straight down.  With `mean_U[m,p]` the mean `U` of all samples of
mode `m` and parity `p` with `beta` in `[-1.9, -1.6]` rad, over the whole scan:

`B[2m+p] = D[p] - A*(mean_U[m,p] + 2048*e[p][m])`

**Mirror model (default).**  Uses these values of the same record as well:

| Path | Our name | scanner A | scanner B |
|---|---|---|---|
| `1.1.1`, `1.1.2` | beam direction `m1`, `m2` (rad) | 3.141723, .000447 | 3.141091, .000638 |
| `1.1.3` | mirror angle `m3` (rad) | .785309 | .785474 |
| `1.1.4` | mirror axis to head axis `m4` (rad) | 1.571913 | 1.571615 |
| `1.3.2`, `1.3.3` | beam offset from the mirror axis, forward and up (m) | .00664, .00664 | .00664, .00664 |
| `1.5.5` | shot delay `k1` (encoder ticks) | 230748 | 230748 |
| `1.2.11.4/.5`, `1.2.12.4/.5` | cyclic range table `x`, `y`, parity 0 / 1 | 32 points | 32 points |

For a shot stamped `T`, in the head frame (x sideways, y forward, z up):

1. `beta = theta2(T - k1) + z`, read from the encoder log at that moment.
2. Path: `r = A*U + B + drift(T)`, then
   `r += 2048*A * table_p((r - D[p])/(2048*A) + e[p][m] mod 4)`: the table
   counts from the raw range of the base.  (Until calibration version
   "stored-2" it counted from `r = 0`, an error of up to 0.7 mm.)
   `drift` is the deviation of the base reading from its mean over the scan,
   in blocks of 32 mirror turns, all modes and parities pooled.  The
   base reading itself is not corrected with the table.
3. Beam `i = (-1, pi-m1, m2)` (normalised) from `O = (0, .00664, .00664)`;
   mirror normal `n = (cos m3, sin m3 cos beta, sin m3 sin beta)` through the
   origin.  The beam meets the mirror after `t = -(n.O)/(n.i)` (up to 9.4 mm).
4. Point `O + t*i + (r - t)*(i - 2(n.i)n)`; then lean by `m4 - pi/2` about y:
   `x' = x cos e + z sin e`, `z' = z cos e - x sin e`; then turn by
   `theta4(T)` (no delay).  Forward is `(-cos theta4, -sin theta4, 0)`.

Rows, columns, intensity and validity are the same in both geometries; the
field-of-view limit uses `beta` of the geometry.

**Agreement of the two halves, tilted mirror.**  Nothing in the capture says
whether the scanner still matches these numbers, but the scan shows it.  The
head turns 183.5 to 183.7 degrees, so two strips of about 3.6 degrees are
scanned twice: by the start of the scan with one half of the mirror turn, by its
end with the other.  Let `dm1`, `dm2`, `dm3`, `dm4`, `dbeta` be what must be added
to the numbers used (small), and `el` the elevation.  Then the end of the scan shows
the same surface shifted against the start by (upper signs: the strip that
the start saw with `cos(beta) > 0`)

- sideways (towards larger azimuth) `+-K sin(el) -+ 4 dm3`, with `K = 2 (dm4 - dm2)`,
- up `+-2 dm1 sin(el) +- 2 dbeta`.

Both are also off together, by `dm1 cos(el)` sideways and `dm2 cos(el)` up; the strips
cannot show that.  A tilt of the whole scanner between start and end, about
the horizontal line through the strips, looks exactly like `K`; about the
other horizontal axis exactly like `dbeta`.

If the mirror and its axis lean as one piece by `t` about the forward direction,
against beam and cameras, then `dm4 = t`, `dm2 = -t` and `K = 4 t`
(`scan_alignment.tilted_calibration`).  Measured: 15.5 mrad on scan 4504 of scanner
B, 0.0 +- 0.1 mrad on the scans of scanner A.  This number is measured, not
stored, and applied only on request.

Not used, meaning unknown: the other values of the message.  Record types 6 and 8 start with the integers
(230748, 2823); type 8 adds two floats that
rise during a session (22.6 to 31.5 and 101 to 110; the first is probably a
temperature, `B` falls about 2 mm per unit).

## Range processing of the newer export (optional here)

Found from scan 4504 of scanner B and its export; `range_smoothing.py`, on in
`convert_sequence`, elsewhere an option (`range_smoothing=True`, `--range-smoothing`).  Nothing of it is stored in
the capture as far as we know.  Names are ours; evidence is in NOTES.md.

**Turn and row.**  A turn is the run of shots from `beta = -1.6` rad to the
next; the row is the number of the shot in it, both parities counted.

**Signal term.**  `r = D[p] - 2048*A*e[p][m] + x + 2048*A*table_p(x/(2048*A) mod 4)`
with `x = A*(U - U_b(g, S))`.  The base reading `U_b` depends on group
`g = 2m + p` and signal strength `S`.  It is renewed every 50 turns from the base
samples (`beta` -1.9 to -1.7) of the 250 turns before, the first 250 at the
start of the scan.  The samples of a group are sorted by `S` and cut into 20,
20, 10 bins of equal count for `m` = 0, 1, 2; those with `S < 32` (`m` = 0) or
`S < 46` (`m` = 2) are left out.  Between the bins' means (`S`, `U`) the reading is
interpolated, outside it is constant.  `drift` is not needed then.

**Smoothing.**  After all single-shot terms, on the path `r`:

`r_i' = sum_j w_ij r_j / sum_j w_ij`,
`w_ij = exp(-(dt^2 + dr^2)/(2 w^2) - (r_j - r_i)^2/(2 (3 s)^2))`, `w_ii = 1`

`dt`, `dr`: distance in turns and rows, each up to `ceil(2w)`.  `s` is a noise
figure in mm that depends on the `S` of shot `i` only, and
`w = max(0.205 s - 0.33, 2 |sin beta|)`:

| `S` from | 0 | 8 | 10 | 11 | 13 | 15 | 22 | 28 | 33 | 44 | 55 | 64 | 76 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s` (mm) | 15 | 12.8 | 12.2 | 11 | 10.8 | 10.6 | 10.4 | 10 | 8 | 7.6 | 7.4 | 7.2 | 7.0 |

In the export only points that it contains take part, and it works in chunks
of 120 turns: a shot has no neighbours in the next chunk, and those in the
chunk before are already smoothed.  The library uses all valid shots and no
chunks.

## Cameras

One calibration per camera in `datasequence_*.proto` (1, 2, 3 photo, 4
thermal).  The reading below uses the stored numbers only; nothing is fitted.
`Y'`, `Z'`, `X'` are the axes of the turning head, `(X', Y', Z')` being the
scan point after undoing the head azimuth of the photo: `p' = Rz(-azimuth) p`,
`h = (Y', Z', X')`.

- **Pose**, 4x4, row vectors.  Rows 0 to 2 are the camera's x, y and z axes
  in head axes, row 3 its position in metres (scanner A: 4 to 5 cm from
  the head's origin for the photo cameras, 12 cm for the thermal camera).  The camera looks along its own **-z**:
  `c = (h - row3) @ rows.T`, `xn = c_x / -c_z`, `yn = c_y / -c_z`.  It is
  neither a world-to-camera matrix nor one with z forward.
- **Lens**, 10 numbers, photo cameras only.  The formula (`lens_bend`) goes
  from the ray `(xn, yn)` to the image, so colouring points applies it as it
  is and rectifying a photo samples through it too.  Outside the frame it can
  fold back: on camera 3 of scanner B from a ray length of 1.05 (frame corner 0.67),
  so rays far outside must be dropped first.
- **Projection**, 4x4.  With `(xd, yd)` from the lens formula and a photo of
  `W` by `H`: `u = W/2 (1 + P00 xd + P20)`, `v = H/2 (1 + P11 yd + P21)`, in
  the orientation in which the JPEG is stored, which is a mirror image.  The
  signs of `P20` and `P21` are measured: the opposite ones move the
  photos by 24 to 47 pixels.  (The layout resembles an OpenGL matrix, where
  both would be subtracted.)
  `camera_model` turns pose and projection into `R p + t`, `z` forward.
- **Thermal camera**: the same pose, 160 x 120, no lens numbers, rows stored
  the other way up: `u = 80 (1 + P00 xn + P20)`,
  `v = 60 (1 - P11 yn - P21)`.
- **Pixels**: `u` and `v` count from the image edge, pixel `i` covers `i` to
  `i + 1`.  The reference exports cut `u - 0.5` to a whole number, so their
  colours sit half a pixel off on average; we interpolate.

## Validity / cells

Sample rule: continuous FOV `sin(beta)>=-sqrt(3)/2` (with the scan's own `c0`), not sentinel, not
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
- The target files of scanner A use the single-offset geometry and contain its
  errors: mirror speed wobble (0.3 to 0.5 mrad), range drift (about 5 mm from
  start to end), the beam offset and the cyclic range error.  Use
  `geometry="single_offset"` to compare with them.
- The export of scanner B also corrects ranges for signal strength `S`, by about
  +2 mm (weak) to -4 mm (strong).  No stored value gives that curve; it is not
  applied (see NOTES.md).  Added 2027-01-02: the curve comes from the scanner's own
  base, see "Range processing of the newer export".  It is part of the
  smoothing option only, because surfaces contradict it in part.
- Ranges of the two channels and three gain modes do not agree on one and the
  same surface: odd minus even channel +2.6 to +6.3 mm, mode 2 minus mode 1
  +7.6 mm on scanner A and +2.5 mm on scanner B (see NOTES.md).
- RGB/thermal colour grade is approximate vs vendor output.
- Scan 4504 of scanner B: the points of the two halves of the scan do not meet
  (up to 70 mrad at -52 degrees elevation), in our decoding and in the other
  software's export alike, so photos cannot fit both.  See NOTES.md, Jan 2.
  Explained by a tilted mirror, detected, and corrected on request: see
  "Agreement of the two halves" above and NOTES.md, "a scan that no longer
  matches its calibration".
