"""Raw BLK360 capture record walking and type-9 point decoder.

The raw container consists of records ``[type][3 flag bytes][u32 length][payload]``.
Type 2/4 records carry timestamped fast/slow encoder angles; type 9 payloads
carry the predictive point stream.  The decoder in this module was derived
black-box from the bytes in ``raw/`` and the corresponding ``target/`` E57s.

``walk`` / ``type9_payloads`` / ``encoder_entries`` parse the container;
``decode_payloads`` turns the type-9 payloads + encoder streams into point
arrays (``X, Y, Z, I, R, G, B, row, col``).  RGB values are not present in the
type-9/encoder streams and are returned as zeros; colour/thermal projection is
a separate raw-photo / thermal stage.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from ._intensity_lut import F_KNOTS

START = 0

# Exact range law: metres = A * U + B[2*mode + parity_eff].
# RANGE_A holds for every scan.  RANGE_B and BETA_C0 were fitted to one scan of
# one scanner and are only a last resort: use scanner_calibration.
RANGE_A = 0.0002286580115634195
RANGE_B = np.array([
    -22.103856320958172, -22.117758146530495,
    -22.065515697620675, -22.082831687291986,
    -22.019337948090577, -22.037273860814857,
], dtype=np.float64)

BETA_C0 = 2.760228316466162
R_GRID = 2800
C_GRID = 5400
STEP = 2.0 * math.pi / C_GRID
FOV_SIN_MIN = -math.sqrt(3.0) / 2.0
S_VALID_MIN = (7, 7, 15)
S_VALID_MAX = 92
RANGE_MIN_M = 0.6

_F_KNOTS = np.asarray(F_KNOTS, dtype=np.float64)

def scan_grid(proto_path=None, *, default_rows=R_GRID,
              default_cols=C_GRID):
    """Return grid geometry from a scan dataentry proto when available.

    Result dict keys ``rows``, ``cols`` and ``step``.  The decoded row grid
    includes a small margin above the metadata scanline count because scans
    can include partial lines at start/end; defaults are the widest values
    observed in the corpus.
    """
    rows = int(default_rows)
    cols = int(default_cols)
    if proto_path:
        try:
            from . import colour
            meta = colour.parse_dataentry_proto(proto_path)
            sc = meta.get("scan") or {}
            if sc.get("cols"):
                cols = int(sc["cols"])
            if sc.get("rows"):
                rows = max(rows, int(sc["rows"]) + 16)
        except Exception:
            pass
    if cols <= 0:
        cols = C_GRID
    step = 2.0 * math.pi / cols
    return {"rows": int(rows), "cols": int(cols), "step": float(step)}



def walk(path):
    with open(path, "rb") as f:
        b = f.read()
    pos = START
    recs = []
    while pos < len(b):
        t = b[pos]
        ln = struct.unpack_from("<I", b, pos + 4)[0]
        recs.append((pos, t, ln))
        pos += 8 + ln
    assert pos == len(b), (pos, len(b))
    return b, recs


def type9_payloads(path):
    b, recs = walk(path)
    return [b[p + 8:p + 8 + ln] for p, t, ln in recs if t == 9]


def encoder_entries(path):
    """Return (angles, counters, channels, rec_index) for type 2/4 entries."""
    b, recs = walk(path)
    angles, counters, channels, rec_idx = [], [], [], []
    for ri, (p, t, ln) in enumerate(recs):
        if t in (2, 4):
            for off in range(p + 8, p + 8 + ln, 12):
                a, c, ch = struct.unpack_from("<fII", b, off)
                angles.append(a)
                counters.append(c)
                channels.append(ch)
                rec_idx.append(ri)
    return (np.array(angles), np.array(counters, dtype=np.int64),
            np.array(channels), np.array(rec_idx))


def cache(path, out="t9_cache.npz"):
    pays = type9_payloads(path)
    lens = np.array([len(x) for x in pays])
    blob = np.concatenate([np.frombuffer(x, dtype=np.uint8) for x in pays])
    offs = np.concatenate([[0], np.cumsum(lens)])
    np.savez(out, blob=blob, offs=offs, lens=lens)
    return out


# ---------------------------------------------------------------------------
# Type-9 tokenizer / state / geometry
# ---------------------------------------------------------------------------

def token_length(b0):
    """Token length in bytes from the first byte's LSB-first prefix code."""
    b0 = int(b0)
    if b0 & 1:
        return 2
    if (b0 & 3) == 2:
        return 3
    if (b0 & 7) == 4:
        return 4
    return 5 if (b0 & 0x10) else 6


def tokenize_payload(payload):
    """Split a type-9 record (17-byte header + tokens) into (hdr, L, V)."""
    if len(payload) < 17:
        raise ValueError("type-9 payload shorter than 17-byte header")
    hdr = bytes(payload[:17])
    q = bytes(payload[17:])
    n = len(q)
    lengths = []
    values = []
    i = 0
    while i < n:
        ln = token_length(q[i])
        if i + ln > n:
            raise ValueError(f"truncated type-9 token at byte {i}/{n}")
        lengths.append(ln)
        values.append(int.from_bytes(q[i:i + ln], "little"))
        i += ln
    return (hdr, np.asarray(lengths, dtype=np.int8),
            np.asarray(values, dtype=np.int64))


def _zz(x):
    x = np.asarray(x, dtype=np.int64)
    return (x >> 1) ^ -(x & 1)


def _unwrap_angle(a):
    a = np.asarray(a, dtype=np.float64)
    if len(a) == 0:
        return a
    out = np.empty(len(a), dtype=np.float64)
    out[0] = a[0]
    if len(a) > 1:
        d = np.diff(a)
        d = np.where(d < -math.pi, d + 2.0 * math.pi,
                     np.where(d > math.pi, d - 2.0 * math.pi, d))
        out[1:] = a[0] + np.cumsum(d)
    return out


def _split_encoder(encoder):
    """Split encoder entries into unwrapped fast (2) and slow (4) streams."""
    if isinstance(encoder, dict):
        e = dict(encoder)
        if "a2u" not in e:
            e["a2u"] = _unwrap_angle(e["a2"])
        if "a4u" not in e:
            e["a4u"] = _unwrap_angle(e["a4"])
        return e
    angles, counters, channels, rec_idx = encoder
    angles = np.asarray(angles, dtype=np.float64)
    counters = np.asarray(counters, dtype=np.int64)
    channels = np.asarray(channels, dtype=np.int64)
    rec_idx = np.asarray(rec_idx)
    if len(angles) == 0:
        raise ValueError("empty encoder stream")
    counters34 = (channels << 32) + counters
    _, inv, cnt = np.unique(rec_idx, return_inverse=True, return_counts=True)
    mult = cnt[inv]
    m2 = mult > 1                     # type-2 records have 64 entries
    m4 = ~m2                          # type-4 records have 1 entry

    def stream(mask):
        aa = angles[mask]
        cc = counters34[mask]
        if len(cc) > 1 and not np.all(np.diff(cc) > 0):
            order = np.argsort(cc)
            aa = aa[order]
            cc = cc[order]
        return aa, cc, _unwrap_angle(aa)

    a2, c2, a2u = stream(m2)
    a4, c4, a4u = stream(m4)
    if len(c2) == 0 or len(c4) == 0:
        raise ValueError("encoder stream is missing type-2 or type-4 records")
    return {"a2": a2, "c2": c2.astype(np.float64), "a2u": a2u,
            "a4": a4, "c4": c4.astype(np.float64), "a4u": a4u}


def _angle_at(ticks, c, a):
    """Encoder angle at clock times, continued linearly outside the log."""
    out = np.interp(ticks, c, a)
    if len(c) > 1:
        for outside, i, j in ((ticks < c[0], 0, 1), (ticks > c[-1], -1, -2)):
            if outside.any():
                slope = (a[j] - a[i]) / (c[j] - c[i])
                out[outside] = a[i] + slope * (ticks[outside] - c[i])
    return out


def cyclic_range(distance, parity, mirror_model, range_a=RANGE_A):
    """Stored cyclic range error of each channel (metres), or 0.

    Periodic in 8192 range ticks; ``distance`` is ``A`` times the ticks since
    the zero point of the tables.
    """
    tables = mirror_model.get("cyclic_range")
    if not tables:
        return 0.0
    unit = 2048.0 * range_a
    phase = np.mod(np.asarray(distance, dtype=np.float64) / unit, 4.0)
    return unit * np.where(
        np.asarray(parity) == 0,
        np.interp(phase, tables[0]["x"], tables[0]["y"]),
        np.interp(phase, tables[1]["x"], tables[1]["y"]))


def mirror_model_range(ticks, distance, parity, mirror_model, *,
                       range_a=RANGE_A, mode=None):
    """Apply the range terms of a mirror model to ``A*U + B`` (metres).

    ``range_drift`` follows the scanner's own base through the scan;
    ``cyclic_range`` is the stored error of each channel, periodic in 8192
    range ticks.  It counts from the raw range of the base, which lies at
    ``cyclic_origin[2*mode + parity]``; without that (or without ``mode``) it
    counts from range zero.  Any of the three may be missing.
    """
    out = np.asarray(distance, dtype=np.float64)
    drift = mirror_model.get("range_drift")
    if drift:
        out = out + np.interp(ticks, drift["ticks"], drift["metres"])
    origin = mirror_model.get("cyclic_origin")
    beyond = out
    if origin is not None and mode is not None:
        beyond = out - np.asarray(origin, dtype=np.float64)[
            2 * np.asarray(mode) + np.asarray(parity)]
    return out + cyclic_range(beyond, parity, mirror_model, range_a)


def mirror_model_points(beta, head, path, mirror_model):
    """Cartesian points from mirror angle, head angle and optical path.

    The beam leaves the head at ``beam_offset`` (forward, up) from the
    mirror axis, almost along that axis, and is reflected by a mirror that
    turns by ``beta`` about it.  The stored angles say how far beam, mirror
    and axis are from ideal.  The path counts from the point abreast of the
    mirror centre, so the part before the mirror, which changes with
    ``beta``, is subtracted.
    """
    m1, m2 = mirror_model["beam_direction"]
    tilt = mirror_model["mirror_angle"]
    lean = mirror_model["axis_angle"] - math.pi / 2.0
    forward, up = mirror_model["beam_offset"]
    i = np.array([-1.0, math.pi - m1, m2])
    i /= np.sqrt(i @ i)
    nx = math.cos(tilt)
    ny = math.sin(tilt) * np.cos(beta)
    nz = math.sin(tilt) * np.sin(beta)
    along = i[0] * nx + i[1] * ny + i[2] * nz
    before = -(forward * ny + up * nz) / along
    after = np.asarray(path, dtype=np.float64) - before
    # Head frame: x sideways, y forward, z up.
    x = before * i[0] + after * (i[0] - 2.0 * along * nx)
    y = forward + before * i[1] + after * (i[1] - 2.0 * along * ny)
    z = up + before * i[2] + after * (i[2] - 2.0 * along * nz)
    cl, sl = math.cos(lean), math.sin(lean)
    x, z = x * cl + z * sl, z * cl - x * sl
    ca, sa = np.cos(head), np.sin(head)
    return x * sa - y * ca, -x * ca - y * sa, z


def _decode_payload(payload, enc, row_offset=None, range_a=RANGE_A,
                    range_b=RANGE_B, beta_c0=BETA_C0, include_model=False,
                    r_grid=R_GRID, c_grid=C_GRID, step=STEP,
                    mirror_model=None, range_shift=None):
    """Decode one type-9 payload to 8192 candidate point slots."""
    hdr, L, V = tokenize_payload(payload)
    n = len(L)
    H = int.from_bytes(hdr[7:17], "little")
    full40 = int.from_bytes(hdr[0:5], "little")
    T0 = full40 // 16
    V0 = H & ((1 << 27) - 1)
    W = (H >> 41) & ((1 << 27) - 1)
    mode_v0 = (int(hdr[6]) >> 5) & 3
    mode_init = (H >> 37) & 3
    parity_flag = (int(hdr[6]) >> 7) & 1
    X12 = (H >> 68) & 0xFFF
    base0 = (X12 - T0) & 4095

    is2 = L == 2
    is3 = L == 3
    is4 = L == 4
    is5 = L == 5
    is6 = L == 6
    is56 = is5 | is6

    # State deltas / modes for delta tokens.
    dU = np.zeros(n, dtype=np.int64)
    dS = np.zeros(n, dtype=np.int64)
    mode_field = np.full(n, -1, dtype=np.int16)
    dU[is2] = _zz((V[is2] >> 6) & 0x7F)
    dS[is2] = _zz((V[is2] >> 1) & 0x1F)
    mode_field[is3] = ((V[is3] >> 2) & 3).astype(np.int16)
    dU[is3] = _zz((V[is3] >> 11) & 0xFF)
    dS[is3] = _zz((V[is3] >> 4) & 0x7F)
    mode_field[is4] = ((V[is4] >> 3) & 3).astype(np.int16)
    dU[is4] = _zz((V[is4] >> 12) & 0x7FFF)
    dS[is4] = _zz((V[is4] >> 5) & 0x7F)

    # L5 / L6 absolute anchors and no-return sentinels.
    mid = np.zeros(n, dtype=np.int64)
    Ufield = np.zeros(n, dtype=np.int64)
    Sfield = np.zeros(n, dtype=np.int64)
    Mfield = np.zeros(n, dtype=np.int64)
    mid[is5] = (V[is5] >> 31) & 15
    Ufield[is5] = (V[is5] >> 16) & 0x7FFFF
    Sfield[is5] = (V[is5] >> 8) & 0xFF
    Mfield[is5] = (V[is5] >> 5) & 3
    mid[is6] = (V[is6] >> 32) & 15
    Ufield[is6] = (V[is6] >> 17) & 0x7FFFF
    Sfield[is6] = (V[is6] >> 9) & 0xFF
    Mfield[is6] = (V[is6] >> 5) & 3
    sent = is56 & (mid == 12)
    anch = is56 & (mid != 12)
    mode_field[anch] = Mfield[anch].astype(np.int16)

    # Carried mode (L2 inherits).
    arr_m = np.empty(n + 1, dtype=np.int16)
    arr_m[0] = mode_init
    arr_m[1:] = mode_field
    idx_m = np.where(arr_m >= 0, np.arange(n + 1), -1)
    idx_m = np.maximum.accumulate(idx_m)
    mode_carried = arr_m[idx_m[1:]].astype(np.int64)

    # Carried U/S.  Sentinels have dU=dS=0 and are not carried anchors, so
    # the carried state naturally stays unchanged across them.
    csU = np.cumsum(dU)
    csS = np.cumsum(dS)
    U1 = W >> 8
    S1 = W & 255
    U = U1 + csU
    S = S1 + csS
    apos = np.flatnonzero(anch)
    if len(apos):
        offU = Ufield[apos] - csU[apos]
        offS = Sfield[apos] - csS[apos]
        ai = np.searchsorted(apos, np.arange(n), side="right") - 1
        has = ai >= 0
        U[has] = offU[ai[has]] + csU[has]
        S[has] = offS[ai[has]] + csS[has]
    Uout = U.copy()
    Sout = S.copy()
    Mout = mode_carried.copy()
    Uout[sent] = Ufield[sent]
    Sout[sent] = Sfield[sent]
    Mout[sent] = Mfield[sent]

    # Tokens after a sentinel, until the next anchor, are dropped by target.
    j = np.arange(n, dtype=np.int64)
    last_sent = np.maximum.accumulate(np.where(sent, j, -1))
    last_anch = np.maximum.accumulate(np.where(anch, j, -1))
    after_body = last_sent > last_anch

    # Exact integer token times; L6 carries an absolute time mod 4096.
    Df = np.zeros(n, dtype=np.int64)
    Df[is2] = (V[is2] >> 13) & 7
    Df[is3] = (V[is3] >> 19) & 31
    Df[is4] = (V[is4] >> 27) & 31
    Df[is5] = (V[is5] >> 35) & 31
    Pd = _zz(Df)
    has_l6 = bool(is6.any())
    if not has_l6:
        T_body = T0 + (j + 2) * base0 + np.cumsum(Pd)
    else:
        T_body = np.empty(n, dtype=np.int64)
        bcur = base0
        Tprev = T0 + base0
        for k in range(n):
            if is6[k]:
                Y = (int(V[k]) >> 36) & 0xFFF
                pred = Tprev + bcur
                delta = (Y - pred) & 4095
                if delta > 2048:
                    delta -= 4096
                tj = pred + delta
                bcur = tj - Tprev
            else:
                tj = Tprev + bcur + int(Pd[k])
            T_body[k] = tj
            Tprev = tj
    T = np.empty(n + 2, dtype=np.int64)
    T[0] = T0
    T[1] = T0 + base0
    T[2:] = T_body

    theta2 = np.interp(T.astype(np.float64), enc["c2"], enc["a2u"])
    theta4 = np.interp(T.astype(np.float64), enc["c4"], enc["a4u"])
    if row_offset is None:
        row_offset = int(math.floor(theta2[0] / step)) // c_grid
    sgrid = np.floor(theta2 / step).astype(np.int64)
    row = sgrid // c_grid - row_offset
    col = np.mod(sgrid, c_grid)
    cell = row * c_grid + col
    if mirror_model is None:
        beta = theta2 - beta_c0
    else:
        beta = (_angle_at(T - float(mirror_model["shot_delay"]),
                          enc["c2"], enc["a2u"])
                + mirror_model["mirror_zero"])
    fov = np.sin(beta) >= FOV_SIN_MIN

    # State arrays for header points V0, W and body tokens.
    Uall = np.empty(n + 2, dtype=np.int64)
    Sall = np.empty(n + 2, dtype=np.int64)
    Mall = np.empty(n + 2, dtype=np.int64)
    Uall[0], Sall[0], Mall[0] = V0 >> 8, V0 & 255, mode_v0
    Uall[1], Sall[1], Mall[1] = U1, S1, mode_init
    Uall[2:], Sall[2:], Mall[2:] = Uout, Sout, Mout
    parity = ((np.arange(n + 2, dtype=np.int64)) & 1) ^ parity_flag
    if np.any(Mall > 2):
        raise ValueError("unsupported token mode 3 in type-9 payload")
    R = range_a * Uall + range_b[2 * Mall + parity]

    # Cells, validity and intensity below keep using the plain range R.
    path = R
    if mirror_model is not None:
        path = mirror_model_range(T.astype(np.float64), R, parity,
                                  mirror_model, range_a=range_a, mode=Mall)
    if range_shift is not None:
        path = path + range_shift
    if mirror_model is None:
        cb, sb = np.cos(beta), np.sin(beta)
        ca, sa = np.cos(theta4), np.sin(theta4)
        X, Y, Z = -path * cb * ca, -path * cb * sa, path * sb
    else:
        X, Y, Z = mirror_model_points(beta, theta4, path, mirror_model)
    X = X.astype(np.float32)
    Y = Y.astype(np.float32)
    Z = Z.astype(np.float32)

    # Intensity: exact 256-knot range response * scaled state, clipped to [0,1].
    Tval = (Sall + np.floor(Sall / 16.0) / 16.0) / (4.0 ** Mall)
    xk = np.clip(R * 17.0 / 5.0, 0.0, 255.0)
    k0 = np.minimum(np.floor(xk).astype(np.int64), 254)
    fr = xk - k0
    Fv = _F_KNOTS[k0] * (1.0 - fr) + _F_KNOTS[k0 + 1] * fr
    s_min = np.asarray(S_VALID_MIN, dtype=np.int64)[np.clip(Mall, 0, 2)]
    valid_s = (Sall >= s_min) & (Sall <= S_VALID_MAX)
    I = np.where(valid_s, np.clip(Fv / 255.0 * Tval, 0.0, 1.0), 0.0).astype(np.float32)

    sent_full = np.zeros(n + 2, dtype=bool)
    sent_full[2:] = sent
    after = np.zeros(n + 2, dtype=bool)
    after[2:] = after_body
    in_grid = (row >= 0) & (row < r_grid) & (col >= 0) & (col < c_grid)
    fov = fov & in_grid
    rule = fov & (~sent_full) & (R >= RANGE_MIN_M) & valid_s & (~after)
    s255 = (Sall == 255) & in_grid
    out = {
        "X": X, "Y": Y, "Z": Z, "I": I, "row": row, "col": col,
        "cell": cell, "fov": fov, "rule": rule, "row_offset": row_offset,
        "_s255_row": row[s255], "_s255_col": col[s255],
    }
    if include_model:
        out.update({"theta2": theta2, "theta4": theta4, "T": T,
                    "U": Uall, "mode": Mall, "parity": parity,
                    "S": Sall, "valid_s": valid_s,
                    "sentinel": sent_full, "after": after})
    return out


def filter_isolated_points(points, min_neighbors=1):
    """Optional standalone-point filter on the scan grid.

    Removes points whose (row, col) cell has fewer than `min_neighbors`
    active cells among its four orthogonal neighbours.  Grid size is derived
    from the points so nonstandard or negative coordinates do not crash.
    This is an optional clean-up filter, not part of standard decoding.
    """
    row = np.asarray(points["row"], dtype=np.int64)
    col = np.asarray(points["col"], dtype=np.int64)
    n = len(row)
    if n == 0:
        return points
    valid_coord = np.isfinite(row) & np.isfinite(col)
    if not valid_coord.any():
        out = {}
        for k, v in points.items():
            a = np.asarray(v)
            out[k] = a[:0] if len(a) == n else v
        return out
    rmin = int(row[valid_coord].min())
    rmax = int(row[valid_coord].max())
    cmin = int(col[valid_coord].min())
    cmax = int(col[valid_coord].max())
    H = rmax - rmin + 3
    W = cmax - cmin + 3
    if H * W > 500_000_000:
        raise ValueError("isolated-point grid too large")
    grid = np.zeros((H, W), dtype=bool)
    rr = row - rmin + 1
    cc = col - cmin + 1
    grid[rr[valid_coord], cc[valid_coord]] = True
    nbr = np.zeros((H, W), dtype=np.int16)
    nbr[1:, :] += grid[:-1, :]
    nbr[:-1, :] += grid[1:, :]
    nbr[:, 1:] += grid[:, :-1]
    nbr[:, :-1] += grid[:, 1:]
    keep = np.zeros(n, dtype=bool)
    keep[valid_coord] = nbr[rr[valid_coord], cc[valid_coord]] >= int(min_neighbors)
    out = {}
    for k, v in points.items():
        a = np.asarray(v)
        out[k] = a[keep] if len(a) == n else v
    return out


_PROC_WORKER_STATE = None


def _proc_worker_init(enc, row_offset, ra, rb, bc, include_model,
                      r_grid, c_grid, step, mirror_model=None):
    global _PROC_WORKER_STATE
    _PROC_WORKER_STATE = (enc, row_offset, ra, rb, bc, include_model,
                          r_grid, c_grid, step, mirror_model)


def _proc_worker_decode(payload, range_shift=None):
    (enc, row_offset, ra, rb, bc, include_model,
     r_grid, c_grid, step, mirror_model) = _PROC_WORKER_STATE
    return _decode_payload(payload, enc, row_offset=row_offset,
                           range_a=ra, range_b=rb, beta_c0=bc,
                           include_model=include_model,
                           r_grid=r_grid, c_grid=c_grid, step=step,
                           mirror_model=mirror_model, range_shift=range_shift)


def iter_decode_payload_chunks(payloads, encoder, *, chunk_payloads=64,
                               validity=True, range_a=None, range_b=None,
                               beta_c0=None, return_model=False,
                               progress=None, workers=None, drop_isolated=False,
                               invalid_state_sink=None, r_grid=R_GRID,
                               c_grid=C_GRID, step=None, mirror_model=None,
                               range_shift=None):
    """Stream decoded point chunks payload-by-payload.

    Yields dicts with the same fields as :func:`decode_payloads` every
    ``chunk_payloads`` payloads (non-empty chunks only).  Cell carry state is
    preserved across chunk boundaries, so concatenating yielded chunks is
    identical to :func:`decode_payloads`.  ``workers > 1`` decodes payload
    bodies concurrently with threads (the first payload is always decoded
    synchronously to determine grid alignment).
    """
    if drop_isolated:
        raise ValueError("streaming decode does not support drop_isolated")
    if len(payloads) == 0:
        raise ValueError("no type-9 payloads supplied")
    if range_shift is None:
        range_shift = [None] * len(payloads)
    elif len(range_shift) != len(payloads):
        raise ValueError("range_shift needs one array per payload")
    enc = _split_encoder(encoder)
    ra = RANGE_A if range_a is None else float(range_a)
    rb = RANGE_B if range_b is None else np.asarray(range_b, dtype=np.float64)
    bc = BETA_C0 if beta_c0 is None else float(beta_c0)
    r_grid = int(r_grid or R_GRID)
    c_grid = int(c_grid or C_GRID)
    step = float(step) if step is not None else 2.0 * math.pi / c_grid
    first = _decode_payload(payloads[0], enc, row_offset=None,
                            range_a=ra, range_b=rb, beta_c0=bc,
                            include_model=return_model,
                            r_grid=r_grid, c_grid=c_grid, step=step,
                            mirror_model=mirror_model,
                            range_shift=range_shift[0])
    row_offset = first["row_offset"]

    keys = ("X", "Y", "Z", "I", "row", "col")
    model_keys = ("U", "mode", "parity", "theta2", "theta4", "S", "valid_s")
    if return_model:
        keys = keys + model_keys
    dtypes = {"X": np.float32, "Y": np.float32, "Z": np.float32,
              "I": np.float32, "row": np.int64, "col": np.int64,
              "U": np.int64, "mode": np.int64, "parity": np.int64,
              "theta2": np.float64, "theta4": np.float64,
              "S": np.int64, "valid_s": bool}
    chunk_outs = {k: [] for k in keys}
    carry = None

    def emit(arrs, idx):
        for k in keys:
            chunk_outs[k].append(arrs[k][idx])

    def make_chunk():
        nonlocal chunk_outs
        if not any(chunk_outs[k] for k in keys):
            return None
        out = {k: (np.concatenate(chunk_outs[k]).astype(dtypes[k])
                   if chunk_outs[k] else np.zeros(0, dtype=dtypes[k]))
               for k in keys}
        n = len(out["X"])
        out["R"] = np.zeros(n, dtype=np.uint8)
        out["G"] = np.zeros(n, dtype=np.uint8)
        out["B"] = np.zeros(n, dtype=np.uint8)
        chunk_outs = {k: [] for k in keys}
        return out

    ex = None
    pending = {}
    nxt = [1]

    def fill():
        if ex is None:
            return
        while nxt[0] < len(payloads) and len(pending) < max(2, int(workers) * 2):
            idx = nxt[0]
            pending[idx] = ex.submit(_proc_worker_decode, payloads[idx],
                                     range_shift[idx])
            nxt[0] += 1

    if workers is not None and int(workers) > 1:
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(
            max_workers=int(workers), initializer=_proc_worker_init,
            initargs=(enc, row_offset, ra, rb, bc, return_model,
                      r_grid, c_grid, step, mirror_model))
        fill()

    try:
        for pi in range(len(payloads)):
            if pi == 0:
                arrs = first
            elif ex is not None:
                fut = pending.pop(pi)
                arrs = fut.result()
                fill()
            else:
                arrs = _decode_payload(payloads[pi], enc, row_offset=row_offset,
                                       range_a=ra, range_b=rb, beta_c0=bc,
                                       include_model=return_model,
                                       r_grid=r_grid, c_grid=c_grid, step=step,
                                       mirror_model=mirror_model,
                                       range_shift=range_shift[pi])
            if invalid_state_sink is not None:
                invalid_state_sink[0].append(arrs["_s255_row"])
                invalid_state_sink[1].append(arrs["_s255_col"])
            if progress is not None:
                progress(pi + 1, len(payloads))
            if not validity:
                emit(arrs, np.arange(len(arrs["row"])))
            else:
                cell = arrs["cell"]
                rule = arrs["rule"]
                fov = arrs["fov"]
                n = len(cell)
                if n == 0:
                    continue
                starts = np.r_[0, np.flatnonzero(cell[1:] != cell[:-1]) + 1]
                ends = np.r_[starts[1:], n]
                nrun = len(starts)
                merged = False
                if carry is not None:
                    if carry["active"] and len(carry["idx"]):
                        emit(carry["arrs"], carry["idx"])
                    if carry["cell"] == cell[0]:
                        merged = True
                        merged_active = carry["active"]
                    carry = None
                active_run = rule[starts].copy()
                if merged:
                    active_run[0] = merged_active
                if nrun > 1:
                    run_id = np.repeat(np.arange(nrun), ends - starts)
                    active = active_run[run_id]
                    sel = (np.arange(n) < starts[-1]) & fov & active
                    emit(arrs, np.flatnonzero(sel))
                ls, le = int(starts[-1]), int(ends[-1])
                last_active = bool(active_run[-1])
                idx_last = np.arange(ls, le)
                store = idx_last[fov[idx_last]] if last_active else idx_last[:0]
                carry = {
                    "cell": int(cell[0] if nrun == 1 else cell[ls]),
                    "active": last_active,
                    "arrs": {k: arrs[k][ls:le] for k in keys},
                    "idx": store - ls,
                }
            if (pi + 1) % max(1, int(chunk_payloads)) == 0:
                chunk = make_chunk()
                if chunk is not None:
                    yield chunk
        if carry is not None and validity and carry["active"] and len(carry["idx"]):
            emit(carry["arrs"], carry["idx"])
        chunk = make_chunk()
        if chunk is not None:
            yield chunk
    finally:
        if ex is not None:
            ex.shutdown(wait=True)


def decode_payloads(payloads, encoder, *, validity=True, drop_isolated=False,
                    range_a=None, range_b=None, beta_c0=None,
                    return_model=False, progress=None, workers=None,
                    collect_invalid_state=False, r_grid=R_GRID,
                    c_grid=C_GRID, step=None, mirror_model=None,
                    range_shift=None):
    """Decode type-9 payloads into point arrays.

    Parameters
    ----------
    payloads : sequence of bytes
        Type-9 payloads from :func:`type9_payloads` (17-byte header + body).
    encoder : tuple or dict
        ``(angles, counters, channels, rec_idx)`` from
        :func:`encoder_entries` (or a dict with ``a2/c2/a2u/a4/c4/a4u``).
    validity : bool, default True
        Apply the standard raw validity / FOV / cell-emission filtering that
        best matches the target E57 files.  If False, emit every raw slot.
    drop_isolated : bool, default False
        Optional extra clean-up removing cells with no orthogonal active
        neighbour.
    workers : int or None
        Optional thread parallelism for payload decoding (same deterministic
        output; see :func:`iter_decode_payload_chunks`).
    mirror_model : dict or None
        Geometry from :func:`blk360tool.scanner_calibration.default_calibration`
        (its ``"mirror_model"``).  None uses one mirror offset, ``beta_c0``,
        for the whole scan, as the reference exports do.  Rows, columns and
        intensities do not depend on it.
    range_shift : sequence of arrays or None
        Metres to add to the range of each shot, one array per payload, from
        :func:`blk360tool.range_smoothing.range_shifts`.  Only ``X, Y, Z``
        change.

    Returns
    -------
    dict
        ``X, Y, Z, I`` (float32), ``R, G, B`` (uint8), ``row, col`` (int64),
        in row-major scan order.  Colour channels are zeros because RGB is not
        carried by the type-9/encoder streams.
    """
    if len(payloads) == 0:
        raise ValueError("no type-9 payloads supplied")
    keys = ("X", "Y", "Z", "I", "row", "col")
    if return_model:
        keys = keys + ("U", "mode", "parity", "theta2", "theta4", "S", "valid_s")
    dtypes = {"X": np.float32, "Y": np.float32, "Z": np.float32,
              "I": np.float32, "row": np.int64, "col": np.int64,
              "U": np.int64, "mode": np.int64, "parity": np.int64,
              "theta2": np.float64, "theta4": np.float64,
              "S": np.int64, "valid_s": bool}
    sink = ([], []) if collect_invalid_state else None
    chunks = list(iter_decode_payload_chunks(
        payloads, encoder, chunk_payloads=len(payloads), validity=validity,
        range_a=range_a, range_b=range_b, beta_c0=beta_c0,
        return_model=return_model, progress=progress, workers=workers,
        invalid_state_sink=sink, r_grid=r_grid, c_grid=c_grid, step=step,
        mirror_model=mirror_model, range_shift=range_shift))
    if chunks:
        out = {k: np.concatenate([c[k] for c in chunks]).astype(dtypes[k])
               for k in keys}
    else:
        out = {k: np.zeros(0, dtype=dtypes[k]) for k in keys}
    n = len(out["X"])
    out["R"] = np.zeros(n, dtype=np.uint8)
    out["G"] = np.zeros(n, dtype=np.uint8)
    out["B"] = np.zeros(n, dtype=np.uint8)
    if drop_isolated:
        out = filter_isolated_points(out)
    if collect_invalid_state:
        out["s255_row"] = (np.concatenate(sink[0]).astype(np.int64)
                           if sink[0] else np.zeros(0, dtype=np.int64))
        out["s255_col"] = (np.concatenate(sink[1]).astype(np.int64)
                           if sink[1] else np.zeros(0, dtype=np.int64))
    return out

def fit_scan_calibration(payloads, encoder, target_points, *,
                         base_range_a=RANGE_A, base_range_b=None,
                         base_beta_c0=BETA_C0, min_group_points=10,
                         r_grid=R_GRID, c_grid=C_GRID, step=None):
    """Fit per-scan range offsets B[mode,parity] and elevation offset.

    Matches every target E57 point cell to the corresponding raw-decoded cell
    and solves the affine range law and beta-zero offset for that scan.
    Returns a dict suitable for passing back to :func:`decode_payloads`:
    ``range_a``, ``range_b``, ``beta_c0``, plus residual statistics.
    """
    if base_range_b is None:
        base_range_b = RANGE_B
    pts = decode_payloads(payloads, encoder, validity=True, return_model=True,
                          range_a=base_range_a, range_b=base_range_b,
                          beta_c0=base_beta_c0, r_grid=r_grid, c_grid=c_grid,
                          step=step)
    if len(pts["X"]) == 0 or len(target_points["X"]) == 0:
        raise ValueError("empty raw decode or target points")
    pc = pts["row"] * c_grid + pts["col"]
    tc = (np.asarray(target_points["row"], dtype=np.int64) * c_grid
          + np.asarray(target_points["col"], dtype=np.int64))
    up, ip = np.unique(pc, return_index=True)
    ut, it = np.unique(tc, return_index=True)
    common, a, b = np.intersect1d(up, ut, return_indices=True)
    pi = ip[a]
    ti = it[b]
    x = np.asarray(target_points["X"], dtype=np.float64)[ti]
    y = np.asarray(target_points["Y"], dtype=np.float64)[ti]
    z = np.asarray(target_points["Z"], dtype=np.float64)[ti]
    rng = np.sqrt(x * x + y * y + z * z)
    U = pts["U"][pi].astype(np.float64)
    mode = pts["mode"][pi].astype(np.int64)
    par = pts["parity"][pi].astype(np.int64)
    A = float(base_range_a)
    B = np.asarray(base_range_b, dtype=np.float64).copy()
    resid_parts = []
    group_counts = []
    group_rms = []
    groups_filled = []
    groups_defaulted = []
    for m in range(3):
        for p in (0, 1):
            sel = (mode == m) & (par == p)
            cnt = int(sel.sum())
            group_counts.append(cnt)
            if cnt >= int(min_group_points):
                # Fit slope globally? Keep universal A and solve offset.
                B[2 * m + p] = float(np.mean(rng[sel] - A * U[sel]))
                rg = rng[sel] - (A * U[sel] + B[2 * m + p])
                resid_parts.append(rg)
                group_rms.append(float(np.sqrt(np.mean(rg ** 2))))
                groups_filled.append(2 * m + p)
            else:
                group_rms.append(None)
                groups_defaulted.append(2 * m + p)
    if not resid_parts:
        raise ValueError("no matched cells to fit calibration")
    resid = np.concatenate(resid_parts)
    theta2 = pts["theta2"][pi]
    theta4 = pts["theta4"][pi]
    rr = np.maximum(rng, 1e-9)
    dx, dy, dz = x / rr, y / rr, z / rr
    ux, uy = np.cos(theta4), np.sin(theta4)
    proj_u = dx * ux + dy * uy
    beta_target = np.arctan2(dz, -proj_u)
    # Resolve wrapped beta modulo 2*pi relative to the nominal model.
    nominal = theta2 - BETA_C0
    beta_unwrapped = beta_target + 2.0 * math.pi * np.round(
        (nominal - beta_target) / (2.0 * math.pi))
    beta_c0 = float(np.median(theta2 - beta_unwrapped))
    beta_resid = beta_unwrapped - nominal
    return {
        "range_a": A,
        "range_b": B.tolist(),
        "beta_c0": beta_c0,
        "delta_beta": float(BETA_C0 - beta_c0),
        "range_residual_rms_m": float(np.sqrt(np.mean(resid ** 2))),
        "beta_residual_rms_rad": float(np.sqrt(np.mean(beta_resid ** 2))),
        "n_matched": int(len(common)),
        "group_counts": group_counts,
        "group_rms_m": group_rms,
        "groups_filled": groups_filled,
        "groups_defaulted": groups_defaulted,
        "partial": bool(groups_defaulted),
        "dof": int(BETA_C0),
    }


def refine_scan_calibration(payloads, encoder, target_points, *,
                            calibration=None, refine_range_a=True,
                            robust=True, max_iter=3,
                            outlier_mad=5.0,
                            base_range_a=RANGE_A, base_range_b=None,
                            base_beta_c0=BETA_C0, min_group_points=10,
                            r_grid=R_GRID, c_grid=C_GRID, step=None):
    """Target-assisted iterative refinement of per-scan raw calibration.

    Starts from ``calibration`` (or an initial :func:`fit_scan_calibration`
    fit) and repeatedly re-decodes the raw capture, matches point cells to the
    target E57, rejects range outliers using a robust MAD threshold, and
    re-solves the affine range law (optionally refining the universal
    ``range_a`` slope together with the six per-group offsets) and elevation
    zero offset ``beta_c0``.  Useful when only an approximate metadata-based
    calibration is available and exact target XYZ is required.

    Returns a calibration dict compatible with :func:`decode_payloads` plus a
    ``refinement`` diagnostics block (iterations, before/after RMS, outliers
    rejected and parameter deltas).
    """
    if base_range_b is None:
        base_range_b = RANGE_B
    initial = None
    if calibration is None:
        initial = fit_scan_calibration(
            payloads, encoder, target_points,
            base_range_a=base_range_a, base_range_b=base_range_b,
            base_beta_c0=base_beta_c0, min_group_points=min_group_points,
            r_grid=r_grid, c_grid=c_grid, step=step)
    else:
        initial = dict(calibration)
    A = float(initial.get("range_a", base_range_a))
    B = np.asarray(initial.get("range_b", base_range_b), dtype=np.float64).copy()
    if B.shape != (6,):
        raise ValueError(f"calibration range_b must have 6 entries, got {B.shape}")
    beta_c0 = float(initial.get("beta_c0", base_beta_c0))

    tc = (np.asarray(target_points["row"], dtype=np.int64) * int(c_grid)
          + np.asarray(target_points["col"], dtype=np.int64))
    ut, it = np.unique(tc, return_index=True)
    tx = np.asarray(target_points["X"], dtype=np.float64)[it]
    ty = np.asarray(target_points["Y"], dtype=np.float64)[it]
    tz = np.asarray(target_points["Z"], dtype=np.float64)[it]
    t_rng = np.sqrt(tx * tx + ty * ty + tz * tz)

    history = []
    last_pts = None
    last_pi = None
    last_ti = None
    before_range_rms = None
    before_beta_rms = None
    final_matched = 0
    final_outliers = 0
    final_group_counts = [0] * 6
    iterations = 0
    for itn in range(max(1, int(max_iter))):
        iterations = itn + 1
        pts = decode_payloads(
            payloads, encoder, validity=True, return_model=True,
            range_a=A, range_b=B, beta_c0=beta_c0,
            r_grid=r_grid, c_grid=c_grid, step=step)
        if len(pts["X"]) == 0:
            raise ValueError("empty raw decode during calibration refinement")
        pc = (pts["row"] * int(c_grid) + pts["col"]).astype(np.int64)
        up, ip = np.unique(pc, return_index=True)
        common, a, b = np.intersect1d(up, ut, return_indices=True)
        if len(common) < 3:
            raise ValueError("too few matched cells for calibration refinement")
        pi = ip[a]
        ti = b
        U = pts["U"][pi].astype(np.float64)
        mode = pts["mode"][pi].astype(np.int64)
        par = pts["parity"][pi].astype(np.int64)
        grp = 2 * mode + par
        rng = t_rng[ti]
        cur_res = rng - (A * U + B[grp])
        cur_rms = float(np.sqrt(np.mean(cur_res ** 2)))
        theta2 = pts["theta2"][pi]
        theta4 = pts["theta4"][pi]
        rr = np.maximum(rng, 1e-9)
        dx, dy, dz = tx[ti] / rr, ty[ti] / rr, tz[ti] / rr
        ux, uy = np.cos(theta4), np.sin(theta4)
        proj_u = dx * ux + dy * uy
        beta_target = np.arctan2(dz, -proj_u)
        nominal = theta2 - beta_c0
        beta_unwrapped = beta_target + 2.0 * math.pi * np.round(
            (nominal - beta_target) / (2.0 * math.pi))
        beta_resid = beta_unwrapped - nominal
        cur_beta_rms = float(np.sqrt(np.mean(beta_resid ** 2)))
        if before_range_rms is None:
            before_range_rms = cur_rms
            before_beta_rms = cur_beta_rms

        keep = np.ones(len(rng), dtype=bool)
        if robust and len(rng) > 10:
            # Center each mode/parity group by its own median so an
            # approximate initial calibration's group-offset errors are not
            # mistaken for outliers.
            centered = np.empty_like(cur_res)
            for g in range(6):
                sel = grp == g
                if sel.any():
                    centered[sel] = cur_res[sel] - float(np.median(cur_res[sel]))
                else:
                    centered[sel] = 0.0
            med = float(np.median(centered))
            mad = float(np.median(np.abs(centered - med)))
            scale = 1.4826 * mad
            if scale > 1e-12:
                keep = np.abs(centered - med) <= float(outlier_mad) * scale
                if int(keep.sum()) < max(10, min_group_points):
                    keep[:] = True
        n_out = int((~keep).sum())

        A_new = A
        if refine_range_a and int(keep.sum()) >= 10:
            num = 0.0
            den = 0.0
            for g in range(6):
                sel = keep & (grp == g)
                if int(sel.sum()) < 3:
                    continue
                uu = U[sel] - U[sel].mean()
                rr_g = rng[sel] - rng[sel].mean()
                num += float(np.dot(uu, rr_g))
                den += float(np.dot(uu, uu))
            if den > 1e-12:
                A_cand = num / den
                # Guard against pathological slopes from degenerate U spread.
                if math.isfinite(A_cand) and abs(A_cand - A) <= 0.02 * abs(A):
                    A_new = float(A_cand)

        B_new = B.copy()
        group_counts = [0] * 6
        groups_filled = []
        groups_defaulted = []
        group_rms = []
        for g in range(6):
            sel_all = grp == g
            sel = sel_all & keep
            cnt = int(sel.sum())
            group_counts[g] = int(sel_all.sum())
            if cnt >= int(min_group_points):
                B_new[g] = float(np.mean(rng[sel] - A_new * U[sel]))
                rg = rng[sel] - (A_new * U[sel] + B_new[g])
                group_rms.append(float(np.sqrt(np.mean(rg ** 2))))
                groups_filled.append(g)
            else:
                # Not enough inlier points: keep previous offset and report.
                rg = rng[sel_all] - (A_new * U[sel_all] + B_new[g])
                group_rms.append(float(np.sqrt(np.mean(rg ** 2)))
                                 if len(rg) else None)
                groups_defaulted.append(g)

        # Weighted mean of beta zero offset after robust trimming.
        bvals = theta2 - beta_unwrapped
        if robust and len(bvals) > 10:
            bmed = float(np.median(bvals))
            bmad = float(np.median(np.abs(bvals - bmed)))
            if 1.4826 * bmad > 1e-12:
                bk = np.abs(bvals - bmed) <= float(outlier_mad) * 1.4826 * bmad
                if int(bk.sum()) >= 3:
                    beta_new = float(np.mean(bvals[bk]))
                else:
                    beta_new = bmed
            else:
                beta_new = bmed
        else:
            beta_new = float(np.mean(bvals))

        new_res = rng - (A_new * U + B_new[grp])
        new_rms = float(np.sqrt(np.mean(new_res[keep] ** 2))) if keep.any() else 0.0
        new_beta_res = beta_unwrapped - (theta2 - beta_new)
        new_beta_rms = float(np.sqrt(np.mean(new_beta_res ** 2)))
        history.append({
            "iteration": iterations,
            "range_rms_m": cur_rms,
            "beta_rms_rad": cur_beta_rms,
            "outliers": n_out,
            "range_a": A_new,
            "beta_c0": beta_new,
            "range_b": B_new.tolist(),
        })
        dA = abs(A_new - A)
        dB = float(np.max(np.abs(B_new - B))) if len(B_new) else 0.0
        dbeta = abs(beta_new - beta_c0)
        A, B, beta_c0 = A_new, B_new, beta_new
        last_pts, last_pi, last_ti = pts, pi, ti
        final_matched = int(len(common))
        final_outliers = n_out
        final_group_counts = group_counts
        if dA < 1e-13 and dB < 1e-10 and dbeta < 1e-11:
            break
        last_beta_rms = new_beta_rms

    # Final residuals with the converged calibration, reusing the last
    # decoded model arrays (U/theta/cell layout is independent of calibration
    # for the matched cells).
    pts = last_pts
    pi = last_pi
    ti = last_ti
    U = pts["U"][pi].astype(np.float64)
    grp = (2 * pts["mode"][pi].astype(np.int64)
           + pts["parity"][pi].astype(np.int64))
    rng = t_rng[ti]
    final_res = rng - (A * U + B[grp])
    final_rms_all = float(np.sqrt(np.mean(final_res ** 2)))
    theta2 = pts["theta2"][pi]
    theta4 = pts["theta4"][pi]
    rr = np.maximum(rng, 1e-9)
    dx, dy, dz = tx[ti] / rr, ty[ti] / rr, tz[ti] / rr
    ux, uy = np.cos(theta4), np.sin(theta4)
    beta_target = np.arctan2(dz, -(dx * ux + dy * uy))
    nominal = theta2 - BETA_C0
    beta_unwrapped = beta_target + 2.0 * math.pi * np.round(
        (nominal - beta_target) / (2.0 * math.pi))
    beta_c0 = float(np.mean(theta2 - beta_unwrapped))
    beta_resid = beta_unwrapped - (theta2 - beta_c0)
    group_rms = []
    for g in range(6):
        sel = grp == g
        group_rms.append(float(np.sqrt(np.mean(final_res[sel] ** 2)))
                         if int(sel.sum()) else None)
    out = dict(initial)
    out.update({
        "range_a": float(A),
        "range_b": B.tolist(),
        "beta_c0": float(beta_c0),
        "delta_beta": float(BETA_C0 - beta_c0),
        "range_residual_rms_m": final_rms_all,
        "beta_residual_rms_rad": float(np.sqrt(np.mean(beta_resid ** 2))),
        "n_matched": final_matched,
        "group_counts": final_group_counts,
        "group_rms_m": group_rms,
        "groups_filled": [g for g in range(6)
                          if final_group_counts[g] >= int(min_group_points)],
        "groups_defaulted": [g for g in range(6)
                             if final_group_counts[g] < int(min_group_points)],
        "partial": any(final_group_counts[g] < int(min_group_points)
                       for g in range(6)),
        "dof": int(BETA_C0),
        "method": "target_refined",
        "refinement": {
            "iterations": int(iterations),
            "before_range_rms_m": float(before_range_rms or 0.0),
            "after_range_rms_m": final_rms_all,
            "before_beta_rms_rad": float(before_beta_rms or 0.0),
            "after_beta_rms_rad": float(np.sqrt(np.mean(beta_resid ** 2))),
            "outliers_rejected": int(final_outliers),
            "range_a_delta": float(A - float(initial.get("range_a", A))),
            "beta_c0_delta": float(beta_c0 - float(
                initial.get("beta_c0", beta_c0))),
            "refine_range_a": bool(refine_range_a),
            "robust": bool(robust),
            "history": history,
        },
    })
    return out


if __name__ == "__main__":
    import sys
    print(cache(sys.argv[1] if len(sys.argv) > 1 else "raw/dataentry_1771.bin"))
