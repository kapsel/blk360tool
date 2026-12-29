"""Approximate target-side hole/edge filter for decoded BLK360 scans.

The standard raw decoder in :mod:`blk360tool.raw` reproduces the target E57
geometry, intensity, and scan-grid cells exactly for every target point, but
the target E57 also omits a further small fraction of raw-valid cells
(about 1.9% on scan 1771, 2.8% on scan 3115) due to an unspecified
target-side point filter.  No exact local or standard rule reproduces that
mask, so this module provides a compact approximate surrogate shipped with
the package and implemented with NumPy only at inference time.

Important
---------
This filter is **approximate**.  It cannot be exact without the target mask.
It predicts which raw-valid grid cells are likely to be absent from the
target scan, and removes all duplicate points belonging to a removed cell.

The model is a small MLP (90 engineered local-grid features) trained offline
with scikit-learn on multiple scans; only its float32 weights are stored in
``_target_filter_model.npz`` and inference uses plain NumPy.

Two models are shipped:

``full`` (default when raw state features are supplied)
    Uses local range/intensity/3-D neighbourhood statistics from the decoded
    points plus the raw type-9 state grid ``S`` (especially counts of
    ``S == 255`` no-return pocket neighbours).  This is the accurate model.

``pointonly`` (fallback when no raw state grid is supplied)
    Uses only features derived from the decoded point cloud.  Noticeably
    weaker, but requires no raw payloads.

Examples
--------
Point-cloud-only (fallback model)::

    from blk360tool.target_filter import apply_target_filter
    filtered, report = apply_target_filter(points)

With raw state features (recommended)::

    from blk360tool.raw import type9_payloads, encoder_entries
    from blk360tool.target_filter import (
        extract_raw_grid_features, apply_target_filter)
    pays = type9_payloads("raw/dataentry_1771.bin")
    enc = encoder_entries("raw/dataentry_1771.bin")
    raw_feats = extract_raw_grid_features(points, payloads=pays, encoder=enc)
    filtered, report = apply_target_filter(
        points, raw_grid_features=raw_feats)

``payloads=`` and ``encoder=`` may also be passed directly to
``apply_target_filter`` / ``score_target_filter`` to run the helper
implicitly.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import raw as _raw

_R_GRID = int(_raw.R_GRID)
_C_GRID = int(_raw.C_GRID)
_STEP = float(_raw.STEP)
_MODEL_PATH = os.path.join(os.path.dirname(__file__),
                           "_target_filter_model.npz")

# Feature order is part of the model file format.  Keep in sync with the
# offline training script that produced _target_filter_model.npz.
FEATURE_NAMES = (
    "r0", "i0", "state0", "log_r0",
    "n1", "n4", "ndiag", "n2", "n1_frac", "n2_frac",
    "r_mean1", "r_std1", "r_range1", "r_min1", "r_max1",
    "r_diff_mean1", "r_absdiff_mean1", "r_absdiff_max1",
    "r_z1", "r_frac1", "r_std_rel1", "r_medpos1",
    "i_mean1", "i_std1", "i_range1", "i_min1", "i_max1",
    "i_diff_mean1", "i_absdiff_mean1", "i_absdiff_max1",
    "i_z1", "i_frac1", "i_std_rel1",
    "r_mean2", "r_std2", "r_range2", "r_min2", "r_max2",
    "r_diff_mean2", "r_absdiff_mean2", "r_absdiff_max2",
    "i_mean2", "i_std2", "i_range2", "i_min2", "i_max2",
    "i_diff_mean2", "i_absdiff_mean2", "i_absdiff_max2",
    "s255_n1", "s255_n4", "s255_n2",
    "sinv_n1", "sinv_n4", "sinv_n2",
    "s255_frac1", "s255_frac2", "sinv_frac1", "sinv_frac2",
    "snbr_mean", "snbr_std", "snbr_min", "snbr_frac255",
    "d3_mean1", "d3_max1", "d3_min1", "d3_std1",
    "d3_mean_rel", "d3_max_rel", "d3_over_r0_max",
    "r_abs_hmax", "r_abs_vmax", "i_abs_hmax", "i_abs_vmax",
    "r_std1_over_r0", "r_std2_over_r0", "r_absdiff_max1_over_r0",
    "r_std2_rel",
    "i_absdiff_max1_over_i", "i_std1_over_i",
    "r_absdiff_max_over_std1", "i_absdiff_max_over_std1",
    "r0_over_rmax1", "r0_over_rmin1", "r0_over_rmax2", "r0_over_rmin2",
    "r_lap_h", "r_lap_v", "r_opp_h", "r_opp_v",
)

_RAW_STATE_FEATURES = (
    "state0",
    "s255_n1", "s255_n4", "s255_n2",
    "sinv_n1", "sinv_n4", "sinv_n2",
    "s255_frac1", "s255_frac2", "sinv_frac1", "sinv_frac2",
    "snbr_mean", "snbr_std", "snbr_min", "snbr_frac255",
)
_RAW_STATE_COLS = np.array(
    [FEATURE_NAMES.index(n) for n in _RAW_STATE_FEATURES], dtype=np.int64)

_MODEL_CACHE: dict[tuple[str, str], dict] = {}


# ---------------------------------------------------------------------------
# Raw type-9 state-grid extraction
# ---------------------------------------------------------------------------

def _decode_payload_state(payload, enc, row_offset=None):
    """State-only counterpart of ``raw._decode_payload``.

    Returns ``row, col, S, row_offset`` for all slots of one type-9 payload.
    The token/state logic mirrors ``raw._decode_payload`` exactly but skips
    geometry/intensity arrays that are not needed for the state grid.
    """
    hdr, L, V = _raw.tokenize_payload(payload)
    n = len(L)
    H = int.from_bytes(hdr[7:17], "little")
    full40 = int.from_bytes(hdr[0:5], "little")
    T0 = full40 // 16
    V0 = H & ((1 << 27) - 1)
    W = (H >> 41) & ((1 << 27) - 1)
    X12 = (H >> 68) & 0xFFF
    base0 = (X12 - T0) & 4095

    is2 = L == 2
    is3 = L == 3
    is4 = L == 4
    is5 = L == 5
    is6 = L == 6
    is56 = is5 | is6

    dS = np.zeros(n, dtype=np.int64)
    dS[is2] = _raw._zz((V[is2] >> 1) & 0x1F)
    dS[is3] = _raw._zz((V[is3] >> 4) & 0x7F)
    dS[is4] = _raw._zz((V[is4] >> 5) & 0x7F)

    mid = np.zeros(n, dtype=np.int64)
    Sfield = np.zeros(n, dtype=np.int64)
    mid[is5] = (V[is5] >> 31) & 15
    Sfield[is5] = (V[is5] >> 8) & 0xFF
    mid[is6] = (V[is6] >> 32) & 15
    Sfield[is6] = (V[is6] >> 9) & 0xFF
    sent = is56 & (mid == 12)
    anch = is56 & (mid != 12)

    csS = np.cumsum(dS)
    S1 = W & 255
    S = S1 + csS
    apos = np.flatnonzero(anch)
    if len(apos):
        offS = Sfield[apos] - csS[apos]
        ai = np.searchsorted(apos, np.arange(n), side="right") - 1
        has = ai >= 0
        S[has] = offS[ai[has]] + csS[has]
    Sout = S.copy()
    Sout[sent] = Sfield[sent]

    # Exact integer token times -> fast encoder angle -> row/col.
    Df = np.zeros(n, dtype=np.int64)
    Df[is2] = (V[is2] >> 13) & 7
    Df[is3] = (V[is3] >> 19) & 31
    Df[is4] = (V[is4] >> 27) & 31
    Df[is5] = (V[is5] >> 35) & 31
    Pd = _raw._zz(Df)
    j = np.arange(n, dtype=np.int64)
    if not bool(is6.any()):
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
    if row_offset is None:
        row_offset = int(math.floor(theta2[0] / _STEP)) // _C_GRID
    sgrid = np.floor(theta2 / _STEP).astype(np.int64)
    row = sgrid // _C_GRID - row_offset
    col = np.mod(sgrid, _C_GRID)

    Sall = np.empty(n + 2, dtype=np.int64)
    Sall[0] = V0 & 255
    Sall[1] = S1
    Sall[2:] = Sout
    return row, col, Sall, row_offset


def extract_raw_grid_features(points=None, payloads=None, encoder=None, *,
                              row_offset=None):
    """Compute raw type-9 state-grid features from payloads + encoder.

    Parameters
    ----------
    points : dict or None, optional
        Decoded points dict.  Accepted for API symmetry; the state grid is
        derived from ``payloads``/``encoder`` and aligned with the same grid
        as :func:`blk360tool.raw.decode_payloads`.
    payloads : sequence of bytes
        Type-9 payloads from ``raw.type9_payloads(bin_path)``.
    encoder : tuple or dict
        Encoder stream from ``raw.encoder_entries(bin_path)`` (or a split
        encoder dict with ``c2``/``a2u``).
    row_offset : int, optional
        Scan-grid row offset.  Defaults to the value derived from the first
        payload, exactly as ``decode_payloads`` does.

    Returns
    -------
    dict
        ``{"state": int16[R_GRID, C_GRID], "grid_shape": (R, C),
        "row_offset": int, "filled": int, "s255_count": int}``.
        Cells not covered by the payload stream have state ``-1``.
    """
    if payloads is None or encoder is None:
        raise ValueError("payloads and encoder are required to extract raw "
                         "state grid features")
    if len(payloads) == 0:
        raise ValueError("no type-9 payloads supplied")
    enc = _raw._split_encoder(encoder)
    state = np.full((_R_GRID, _C_GRID), -1, dtype=np.int16)
    ro = row_offset
    for payload in payloads:
        row, col, S, ro = _decode_payload_state(payload, enc, row_offset=ro)
        m = ((row >= 0) & (row < _R_GRID)
             & (col >= 0) & (col < _C_GRID))
        if m.any():
            state[row[m], col[m]] = S[m].astype(np.int16)
    return {
        "state": state,
        "grid_shape": (_R_GRID, _C_GRID),
        "row_offset": int(ro) if ro is not None else None,
        "filled": int((state >= 0).sum()),
        "s255_count": int((state == 255).sum()),
    }


# ---------------------------------------------------------------------------
# Local grid feature extraction (pure NumPy)
# ---------------------------------------------------------------------------

def extract_grid_features(row, col, rng, inten, state=None,
                          X=None, Y=None, Z=None):
    """Build the 90-column feature matrix for unique candidate cells.

    Parameters
    ----------
    row, col : array-like of int
        Scan-grid coordinates (BLK360 grid 2756 x 5400), one per candidate
        cell.
    rng, inten : array-like of float
        Point range (metres) and decoded intensity for each cell.
    state : int16 array (R_GRID, C_GRID) or None, optional
        Raw type-9 state grid ``S`` from :func:`extract_raw_grid_features`.
        If None, raw-state feature columns are set to neutral zeros.
    X, Y, Z : array-like of float, optional
        Cartesian coordinates for each cell.  Required for the 3-D
        neighbourhood distance features.

    Returns
    -------
    numpy.ndarray
        ``float32`` array with shape ``(n_cells, 90)`` in
        :data:`FEATURE_NAMES` order.
    """
    n = len(row)
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    rng = np.asarray(rng, dtype=np.float32)
    inten = np.asarray(inten, dtype=np.float32)
    P = 2
    Wp = _C_GRID + 2 * P
    Hp = _R_GRID + 2 * P
    Rpad = np.zeros((Hp, Wp), dtype=np.float32)
    Ipad = np.zeros((Hp, Wp), dtype=np.float32)
    Apad = np.zeros((Hp, Wp), dtype=bool)
    has_xyz = X is not None and Y is not None and Z is not None
    if has_xyz:
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        Z = np.asarray(Z, dtype=np.float32)
        Xpad = np.zeros((Hp, Wp), dtype=np.float32)
        Ypad = np.zeros((Hp, Wp), dtype=np.float32)
        Zpad = np.zeros((Hp, Wp), dtype=np.float32)
    rr = row + P
    cc = col + P
    Rpad[rr, cc] = rng
    Ipad[rr, cc] = inten
    Apad[rr, cc] = True
    if has_xyz:
        Xpad[rr, cc] = X
        Ypad[rr, cc] = Y
        Zpad[rr, cc] = Z
    pidx = rr * Wp + cc
    rf = Rpad.ravel()
    inf = Ipad.ravel()
    af = Apad.ravel()
    if has_xyz:
        xf = Xpad.ravel()
        yf = Ypad.ravel()
        zf = Zpad.ravel()
    if state is not None:
        Spad = np.full((Hp, Wp), -1, dtype=np.int16)
        Spad[P:P + _R_GRID, P:P + _C_GRID] = state
        sf = Spad.ravel()
        s255f = (Spad == 255).ravel().astype(np.int8)
        sinvf = ((Spad >= 0) & ((Spad < 7) | (Spad > 92))).ravel().astype(np.int8)
        s0 = sf[pidx].astype(np.float32)
    else:
        sf = None
        s255f = None
        sinvf = None
        s0 = np.zeros(n, dtype=np.float32)

    n1 = np.zeros(n, dtype=np.float32)
    n4 = np.zeros(n, dtype=np.float32)
    ndiag = np.zeros(n, dtype=np.float32)
    n2 = np.zeros(n, dtype=np.float32)
    r_sum = np.zeros(n, dtype=np.float32)
    r_sq = np.zeros(n, dtype=np.float32)
    r_min = np.full(n, np.inf, dtype=np.float32)
    r_max = np.full(n, -np.inf, dtype=np.float32)
    r2_sum = np.zeros(n, dtype=np.float32)
    r2_sq = np.zeros(n, dtype=np.float32)
    r2_min = np.full(n, np.inf, dtype=np.float32)
    r2_max = np.full(n, -np.inf, dtype=np.float32)
    i_sum = np.zeros(n, dtype=np.float32)
    i_sq = np.zeros(n, dtype=np.float32)
    i_min = np.full(n, np.inf, dtype=np.float32)
    i_max = np.full(n, -np.inf, dtype=np.float32)
    i2_sum = np.zeros(n, dtype=np.float32)
    i2_sq = np.zeros(n, dtype=np.float32)
    i2_min = np.full(n, np.inf, dtype=np.float32)
    i2_max = np.full(n, -np.inf, dtype=np.float32)
    r_abs_sum = np.zeros(n, dtype=np.float32)
    r_abs_max = np.zeros(n, dtype=np.float32)
    i_abs_sum = np.zeros(n, dtype=np.float32)
    i_abs_max = np.zeros(n, dtype=np.float32)
    r2_abs_sum = np.zeros(n, dtype=np.float32)
    r2_abs_max = np.zeros(n, dtype=np.float32)
    i2_abs_sum = np.zeros(n, dtype=np.float32)
    i2_abs_max = np.zeros(n, dtype=np.float32)
    r_hmax = np.zeros(n, dtype=np.float32)
    r_vmax = np.zeros(n, dtype=np.float32)
    i_hmax = np.zeros(n, dtype=np.float32)
    i_vmax = np.zeros(n, dtype=np.float32)
    s255_n1 = np.zeros(n, dtype=np.float32)
    s255_n4 = np.zeros(n, dtype=np.float32)
    s255_n2 = np.zeros(n, dtype=np.float32)
    sinv_n1 = np.zeros(n, dtype=np.float32)
    sinv_n4 = np.zeros(n, dtype=np.float32)
    sinv_n2 = np.zeros(n, dtype=np.float32)
    snbr_sum = np.zeros(n, dtype=np.float32)
    snbr_sq = np.zeros(n, dtype=np.float32)
    snbr_min = np.full(n, np.inf, dtype=np.float32)
    snbr_n = np.zeros(n, dtype=np.float32)
    d3_sum = np.zeros(n, dtype=np.float32)
    d3_sq = np.zeros(n, dtype=np.float32)
    d3_max = np.zeros(n, dtype=np.float32)
    d3_min = np.full(n, np.inf, dtype=np.float32)
    r_left = np.full(n, np.nan, dtype=np.float32)
    r_right = np.full(n, np.nan, dtype=np.float32)
    r_up = np.full(n, np.nan, dtype=np.float32)
    r_down = np.full(n, np.nan, dtype=np.float32)

    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            j = pidx + dr * Wp + dc
            av = af[j]
            avf = av.astype(np.float32)
            rfj = rf[j]
            ifj = inf[j]
            rv = rfj * avf
            iv = ifj * avf
            ring1 = (abs(dr) <= 1 and abs(dc) <= 1)
            n2 += avf
            r2_sum += rv
            r2_sq += rv * rv
            i2_sum += iv
            i2_sq += iv * iv
            dr2 = np.abs(rv - rng) * avf
            di2 = np.abs(iv - inten) * avf
            r2_abs_sum += dr2
            i2_abs_sum += di2
            np.maximum(r2_abs_max, dr2, out=r2_abs_max)
            np.maximum(i2_abs_max, di2, out=i2_abs_max)
            rnan = np.where(av, rfj, np.nan)
            inan = np.where(av, ifj, np.nan)
            np.fmin(r2_min, rnan, out=r2_min)
            np.fmax(r2_max, rnan, out=r2_max)
            np.fmin(i2_min, inan, out=i2_min)
            np.fmax(i2_max, inan, out=i2_max)
            if sf is not None:
                s255j = s255f[j]
                sinvj = sinvf[j]
                s255_n2 += s255j
                sinv_n2 += sinvj
            if ring1:
                n1 += avf
                card = (dr == 0) != (dc == 0)
                if card:
                    n4 += avf
                else:
                    ndiag += avf
                r_sum += rv
                r_sq += rv * rv
                i_sum += iv
                i_sq += iv * iv
                r_abs_sum += dr2
                i_abs_sum += di2
                np.maximum(r_abs_max, dr2, out=r_abs_max)
                np.maximum(i_abs_max, di2, out=i_abs_max)
                if dr == 0:
                    np.maximum(r_hmax, dr2, out=r_hmax)
                    np.maximum(i_hmax, di2, out=i_hmax)
                elif dc == 0:
                    np.maximum(r_vmax, dr2, out=r_vmax)
                    np.maximum(i_vmax, di2, out=i_vmax)
                np.fmin(r_min, rnan, out=r_min)
                np.fmax(r_max, rnan, out=r_max)
                np.fmin(i_min, inan, out=i_min)
                np.fmax(i_max, inan, out=i_max)
                if sf is not None:
                    s255_n1 += s255j
                    sinv_n1 += sinvj
                    if card:
                        s255_n4 += s255j
                        sinv_n4 += sinvj
                    sv = sf[j].astype(np.float32)
                    svalid = av & (sv >= 0)
                    svf = sv * svalid
                    snbr_sum += svf
                    snbr_sq += svf * svf
                    snbr_n += svalid
                    np.minimum(snbr_min,
                               np.where(svalid, sv, np.inf), out=snbr_min)
                if has_xyz:
                    dx = xf[j] - X
                    dy = yf[j] - Y
                    dz = zf[j] - Z
                    d3 = np.sqrt(dx * dx + dy * dy + dz * dz) * avf
                    d3_sum += d3
                    d3_sq += d3 * d3
                    np.maximum(d3_max, d3, out=d3_max)
                    np.minimum(d3_min, np.where(av, d3, np.inf), out=d3_min)
                if dr == 0 and dc == -1:
                    r_left = np.where(av, rfj, np.nan)
                if dr == 0 and dc == 1:
                    r_right = np.where(av, rfj, np.nan)
                if dr == -1 and dc == 0:
                    r_up = np.where(av, rfj, np.nan)
                if dr == 1 and dc == 0:
                    r_down = np.where(av, rfj, np.nan)

    eps = 1e-8
    n1s = np.maximum(n1, 1)
    n2s = np.maximum(n2, 1)
    has1 = n1 > 0
    has2 = n2 > 0
    r_mean1 = r_sum / n1s
    r_var1 = np.maximum(r_sq / n1s - r_mean1 * r_mean1, 0)
    r_std1 = np.sqrt(r_var1)
    i_mean1 = i_sum / n1s
    i_var1 = np.maximum(i_sq / n1s - i_mean1 * i_mean1, 0)
    i_std1 = np.sqrt(i_var1)
    r_mean2 = r2_sum / n2s
    r_var2 = np.maximum(r2_sq / n2s - r_mean2 * r_mean2, 0)
    r2_std = np.sqrt(r_var2)
    i_mean2 = i2_sum / n2s
    i_var2 = np.maximum(i2_sq / n2s - i_mean2 * i_mean2, 0)
    i2_std = np.sqrt(i_var2)
    r_min1_o = np.where(has1, r_min, rng).astype(np.float32)
    r_max1_o = np.where(has1, r_max, rng).astype(np.float32)
    i_min1_o = np.where(has1, i_min, inten).astype(np.float32)
    i_max1_o = np.where(has1, i_max, inten).astype(np.float32)
    r_min2_o = np.where(has2, r2_min, rng).astype(np.float32)
    r_max2_o = np.where(has2, r2_max, rng).astype(np.float32)
    i_min2_o = np.where(has2, i2_min, inten).astype(np.float32)
    i_max2_o = np.where(has2, i2_max, inten).astype(np.float32)
    r_range1 = r_max1_o - r_min1_o
    i_range1 = i_max1_o - i_min1_o
    r_range2 = r_max2_o - r_min2_o
    i_range2 = i_max2_o - i_min2_o
    r_diff_mean1 = np.where(has1, rng - r_mean1, 0).astype(np.float32)
    i_diff_mean1 = np.where(has1, inten - i_mean1, 0).astype(np.float32)
    r_absdiff_mean1 = r_abs_sum / n1s
    i_absdiff_mean1 = i_abs_sum / n1s
    r_absdiff_mean2 = r2_abs_sum / n2s
    i_absdiff_mean2 = i2_abs_sum / n2s
    r_diff_mean2 = np.where(has2, rng - r_mean2, 0).astype(np.float32)
    i_diff_mean2 = np.where(has2, inten - i_mean2, 0).astype(np.float32)
    r_z1 = r_diff_mean1 / np.maximum(r_std1, 1e-5)
    i_z1 = i_diff_mean1 / np.maximum(i_std1, 1e-5)
    r_frac1 = np.where(
        has1, (rng - r_min1_o) / np.maximum(r_range1, 1e-5), 0.5
    ).astype(np.float32)
    i_frac1 = np.where(
        has1, (inten - i_min1_o) / np.maximum(i_range1, 1e-5), 0.5
    ).astype(np.float32)
    r_std_rel1 = r_std1 / np.maximum(r_mean1, 0.1)
    i_std_rel1 = i_std1 / np.maximum(i_mean1, 0.05)
    r2_rel = r2_std / np.maximum(r_mean2, 0.1)
    epsr = np.maximum(rng, 0.03)
    if sf is not None:
        snbr_mean = np.where(
            snbr_n > 0, snbr_sum / np.maximum(snbr_n, 1), s0
        ).astype(np.float32)
        snbr_std = np.sqrt(np.maximum(
            snbr_sq / np.maximum(snbr_n, 1) - snbr_mean * snbr_mean, 0
        )).astype(np.float32)
        snbr_min_o = np.where(
            np.isfinite(snbr_min), snbr_min, s0
        ).astype(np.float32)
        snbr_frac255 = s255_n1 / np.maximum(n1, 1)
    else:
        snbr_mean = s0
        snbr_std = np.zeros(n, dtype=np.float32)
        snbr_min_o = s0
        snbr_frac255 = np.zeros(n, dtype=np.float32)
    if has_xyz:
        d3_mean = d3_sum / n1s
        d3_var = np.maximum(d3_sq / n1s - d3_mean * d3_mean, 0)
        d3_std = np.sqrt(d3_var)
        d3_max_o = np.where(has1, d3_max, 0).astype(np.float32)
        d3_min_o = np.where(has1, d3_min, 0).astype(np.float32)
        d3_mean_rel = d3_mean / np.maximum(rng * _STEP, 1e-4)
        d3_max_rel = d3_max_o / np.maximum(rng * _STEP, 1e-4)
        d3_over_r0_max = d3_max_o / epsr
    else:
        z0 = np.zeros(n, dtype=np.float32)
        d3_mean = z0
        d3_max_o = z0
        d3_min_o = z0
        d3_std = z0
        d3_mean_rel = z0
        d3_max_rel = z0
        d3_over_r0_max = z0
    all4 = (np.isfinite(r_left) & np.isfinite(r_right)
            & np.isfinite(r_up) & np.isfinite(r_down))
    r_lap_h = np.where(
        all4, (r_left + r_right - 2 * rng) / epsr, 0
    ).astype(np.float32)
    r_lap_v = np.where(
        all4, (r_up + r_down - 2 * rng) / epsr, 0
    ).astype(np.float32)
    r_opp_h = np.where(
        np.isfinite(r_left) & np.isfinite(r_right),
        np.abs(r_left - r_right) / epsr, 0
    ).astype(np.float32)
    r_opp_v = np.where(
        all4, np.abs(r_up - r_down) / epsr, 0
    ).astype(np.float32)
    log_r0 = np.log(np.maximum(rng, 1e-4)).astype(np.float32)
    feats = [
        rng, inten, s0, log_r0,
        n1, n4, ndiag, n2, n1 / 8.0, n2 / 24.0,
        r_mean1.astype(np.float32), r_std1, r_range1,
        r_min1_o, r_max1_o, r_diff_mean1, r_absdiff_mean1,
        r_abs_max, r_z1.astype(np.float32), r_frac1,
        r_std_rel1.astype(np.float32), r_frac1,
        i_mean1.astype(np.float32), i_std1, i_range1,
        i_min1_o, i_max1_o, i_diff_mean1, i_absdiff_mean1,
        i_abs_max, i_z1.astype(np.float32), i_frac1,
        i_std_rel1.astype(np.float32),
        r_mean2.astype(np.float32), r2_std.astype(np.float32), r_range2,
        r_min2_o, r_max2_o, r_diff_mean2, r_absdiff_mean2, r2_abs_max,
        i_mean2.astype(np.float32), i2_std.astype(np.float32), i_range2,
        i_min2_o, i_max2_o, i_diff_mean2, i_absdiff_mean2, i2_abs_max,
        s255_n1, s255_n4, s255_n2,
        sinv_n1, sinv_n4, sinv_n2,
        s255_n1 / 8.0, s255_n2 / 24.0,
        sinv_n1 / 8.0, sinv_n2 / 24.0,
        snbr_mean, snbr_std, snbr_min_o, snbr_frac255,
        d3_mean, d3_max_o, d3_min_o, d3_std,
        d3_mean_rel, d3_max_rel, d3_over_r0_max,
        r_hmax, r_vmax, i_hmax, i_vmax,
        (r_std1 / epsr).astype(np.float32),
        (r2_std / epsr).astype(np.float32),
        (r_abs_max / epsr).astype(np.float32),
        r2_rel.astype(np.float32),
        (i_abs_max / np.maximum(i_mean1, 0.02)).astype(np.float32),
        (i_std1 / np.maximum(i_mean1, 0.02)).astype(np.float32),
        (r_abs_max / np.maximum(r_std1, 1e-4)).astype(np.float32),
        (i_abs_max / np.maximum(i_std1, 1e-4)).astype(np.float32),
        (rng / np.maximum(r_max1_o, 1e-4)).astype(np.float32),
        (rng / np.maximum(r_min1_o, 1e-4)).astype(np.float32),
        (rng / np.maximum(r_max2_o, 1e-4)).astype(np.float32),
        (rng / np.maximum(r_min2_o, 1e-4)).astype(np.float32),
        r_lap_h, r_lap_v, r_opp_h, r_opp_v,
    ]
    Xm = np.empty((n, len(feats)), dtype=np.float32)
    for k, f in enumerate(feats):
        Xm[:, k] = f
    return Xm


# ---------------------------------------------------------------------------
# Model loading / saving / forward pass
# ---------------------------------------------------------------------------

def load_target_filter_model(kind: str = "full", path: str | None = None):
    """Load a model as a plain dict of NumPy arrays.

    Parameters
    ----------
    kind : {"full", "pointonly"}
        Which bundled model to load from the package data file.
    path : str, optional
        Path to a model ``.npz``.  If omitted, loads the bundled file.
        Custom files saved by :func:`train_target_filter_model` /
        ``save_path=`` use unprefixed ``W0``/``b0``/... keys and are detected
        automatically.
    """
    path = _MODEL_PATH if path is None else path
    key = (os.path.abspath(path), kind)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if path == _MODEL_PATH and not os.path.exists(path):
        import base64
        import io
        from ._target_filter_model_data import MODEL_B64
        z = np.load(io.BytesIO(base64.b64decode(MODEL_B64)))
    else:
        z = np.load(path)
    with z:
        keys = set(z.files)
        if "W0" in keys:
            prefix = ""
            uses_raw = bool(int(z["uses_raw_state"][0])) if "uses_raw_state" in keys else True
            threshold = float(z["threshold"][0]) if "threshold" in keys else 0.5
            name = str(z["name"][0]) if "name" in keys else "custom"
        else:
            if kind not in ("full", "pointonly"):
                raise ValueError("kind must be 'full' or 'pointonly'")
            prefix = kind + "_"
            uses_raw = bool(int(z[prefix + "uses_raw_state"][0]))
            threshold = float(z[prefix + "threshold"][0])
            name = "target_filter_" + kind
        weights = []
        biases = []
        i = 0
        while f"{prefix}W{i}" in keys:
            weights.append(np.asarray(z[f"{prefix}W{i}"], dtype=np.float32))
            biases.append(np.asarray(z[f"{prefix}b{i}"], dtype=np.float32))
            i += 1
        if not weights:
            raise ValueError(f"no MLP layers found in model file {path}")
        model = {
            "name": name,
            "kind": kind if prefix else "custom",
            "uses_raw_state": uses_raw,
            "feature_names": FEATURE_NAMES,
            "mean": np.asarray(z[prefix + "mean"], dtype=np.float32),
            "std": np.asarray(z[prefix + "std"], dtype=np.float32),
            "weights": weights,
            "biases": biases,
            "threshold": threshold,
            "version": "1",
        }
    if model["mean"].shape != (len(FEATURE_NAMES),):
        raise ValueError(
            f"model expects {model['mean'].shape[0]} features, "
            f"this module has {len(FEATURE_NAMES)}"
        )
    _MODEL_CACHE[key] = model
    return model


def save_target_filter_model(model: dict, path: str):
    """Save a model dict (e.g. from :func:`train_target_filter_model`)."""
    out = {
        "mean": np.asarray(model["mean"], dtype=np.float32),
        "std": np.asarray(model["std"], dtype=np.float32),
        "threshold": np.array([float(model.get("threshold", 0.5))],
                              dtype=np.float32),
        "uses_raw_state": np.array(
            [1 if model.get("uses_raw_state", True) else 0], dtype=np.uint8),
        "name": np.array([str(model.get("name", "custom"))]),
        "version": np.array([str(model.get("version", "1"))]),
    }
    for i, (w, b) in enumerate(zip(model["weights"], model["biases"])):
        out[f"W{i}"] = np.asarray(w, dtype=np.float32)
        out[f"b{i}"] = np.asarray(b, dtype=np.float32)
    np.savez_compressed(path, **out)
    return path


def _resolve_model(model, has_raw_state: bool):
    if model is None:
        chosen = load_target_filter_model("full" if has_raw_state
                                          else "pointonly")
        return chosen
    if isinstance(model, str):
        if model in ("full", "pointonly"):
            if model == "full" and not has_raw_state:
                raise ValueError(
                    "the full model needs raw state features; pass "
                    "raw_grid_features=extract_raw_grid_features(...) or "
                    "use model='pointonly'"
                )
            return load_target_filter_model(model)
        chosen = load_target_filter_model(path=model)
        if chosen["uses_raw_state"] and not has_raw_state:
            raise ValueError(
                "this model requires raw state features; supply "
                "raw_grid_features or payloads/encoder"
            )
        return chosen
    if isinstance(model, dict):
        if not all(k in model for k in ("mean", "std", "weights", "biases")):
            raise ValueError("model dict needs mean, std, weights, biases")
        if model.get("uses_raw_state", True) and not has_raw_state:
            raise ValueError(
                "this model requires raw state features; supply "
                "raw_grid_features or payloads/encoder"
            )
        return model
    raise TypeError("model must be None, 'full', 'pointonly', a path, or dict")


def _mlp_forward(model: dict, X: np.ndarray, chunk: int = 500000):
    n = X.shape[0]
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    mean = np.asarray(model["mean"], dtype=np.float32)
    std = np.asarray(model["std"], dtype=np.float32)
    weights = model["weights"]
    biases = model["biases"]
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        h = (X[a:b] - mean) / std
        h = h.astype(np.float32, copy=False)
        for li, (w, bi) in enumerate(zip(weights, biases)):
            h = h @ np.asarray(w, dtype=np.float32) \
                + np.asarray(bi, dtype=np.float32)
            if li < len(weights) - 1:
                np.maximum(h, 0, out=h)
        z = np.clip(h[:, 0], -30.0, 30.0)
        out[a:b] = 1.0 / (1.0 + np.exp(-z))
    return out


# ---------------------------------------------------------------------------
# Public scoring / filtering API
# ---------------------------------------------------------------------------

def _grid_state_from_arg(raw_grid_features):
    if raw_grid_features is None:
        return None
    if isinstance(raw_grid_features, dict):
        state = raw_grid_features.get("state",
                                      raw_grid_features.get("S"))
        if state is None:
            raise ValueError(
                "raw_grid_features dict must contain 'state' (or 'S')"
            )
    else:
        state = raw_grid_features
    state = np.asarray(state)
    if state.shape != (_R_GRID, _C_GRID):
        raise ValueError(
            f"raw state grid shape {state.shape} != "
            f"({_R_GRID}, {_C_GRID})"
        )
    return state.astype(np.int16, copy=False)


def _score_points_impl(points, model=None, raw_grid_features=None,
                       payloads=None, encoder=None):
    if not isinstance(points, dict):
        raise TypeError("points must be a dict")
    needed = ("X", "Y", "Z", "I", "row", "col")
    missing = [k for k in needed if k not in points]
    if missing:
        raise KeyError(f"points missing keys: {missing}")
    X = np.asarray(points["X"], dtype=np.float32)
    Y = np.asarray(points["Y"], dtype=np.float32)
    Z = np.asarray(points["Z"], dtype=np.float32)
    I = np.asarray(points["I"], dtype=np.float32)
    row = np.asarray(points["row"], dtype=np.int64)
    col = np.asarray(points["col"], dtype=np.int64)
    n = int(len(X))
    for k, a in (("Y", Y), ("Z", Z), ("I", I), ("row", row), ("col", col)):
        if len(a) != n:
            raise ValueError(f"field {k} length {len(a)} != {len(X)}")

    t0 = time.time()
    point_scores = np.zeros(n, dtype=np.float32)
    if n == 0:
        return {
            "point_scores": point_scores,
            "usable_mask": None, "n_cells": 0, "kept_cells": 0,
            "removed_cells": 0, "out_of_grid_points": 0,
            "n_removed": 0, "model": None, "threshold": None,
            "elapsed_s": 0.0,
        }

    # Resolve raw state features / implicit helper.
    state = _grid_state_from_arg(raw_grid_features)
    if state is None and payloads is not None and encoder is not None:
        state = _grid_state_from_arg(
            extract_raw_grid_features(points, payloads=payloads,
                                      encoder=encoder))

    model = _resolve_model(model, state is not None)
    threshold = float(model.get("threshold", 0.5))
    uses_raw = bool(model.get("uses_raw_state", True))
    if uses_raw and state is None:
        raise ValueError(
            "the full model needs raw state features; pass "
            "raw_grid_features=extract_raw_grid_features(...), payloads+"
            "encoder, or model='pointonly'"
        )

    valid = ((row >= 0) & (row < _R_GRID)
             & (col >= 0) & (col < _C_GRID))
    valid_idx = np.flatnonzero(valid)
    out_of_grid = int(n - len(valid_idx))
    if len(valid_idx) == 0:
        return {
            "point_scores": point_scores,
            "usable_mask": np.zeros(n, dtype=bool),
            "n_cells": 0, "kept_cells": 0, "removed_cells": 0,
            "out_of_grid_points": out_of_grid,
            "n_removed": 0, "model": model, "threshold": threshold,
            "elapsed_s": time.time() - t0,
        }

    rng = np.sqrt(
        X.astype(np.float64) ** 2
        + Y.astype(np.float64) ** 2
        + Z.astype(np.float64) ** 2
    ).astype(np.float32)

    cell_valid = row[valid_idx] * _C_GRID + col[valid_idx]
    uc, first = np.unique(cell_valid, return_index=True)
    chosen = valid_idx[first]
    uc_row = uc // _C_GRID
    uc_col = uc % _C_GRID

    feats = extract_grid_features(
        uc_row, uc_col, rng[chosen], I[chosen],
        state=state if uses_raw else None,
        X=X[chosen], Y=Y[chosen], Z=Z[chosen],
    )
    cell_scores = _mlp_forward(model, feats)
    del feats

    # Map cell scores back to every input point (duplicates share a cell).
    flat = np.zeros(_R_GRID * _C_GRID, dtype=np.float32)
    flat[uc] = cell_scores
    point_scores[valid_idx] = flat[cell_valid]
    del flat

    cutoff = threshold if threshold is not None else 0.5
    removed_cells = int((cell_scores >= cutoff).sum())
    return {
        "point_scores": point_scores,
        "usable_mask": valid,
        "uc": uc,
        "cell_scores": cell_scores,
        "n_cells": int(len(uc)),
        "kept_cells": int(len(uc) - removed_cells),
        "removed_cells": removed_cells,
        "out_of_grid_points": out_of_grid,
        "n_removed": None,  # filled by apply
        "model": model,
        "threshold": cutoff,
        "elapsed_s": time.time() - t0,
    }


def score_target_filter(points, model=None, raw_grid_features=None, *,
                        payloads=None, encoder=None):
    """Return per-point hole probabilities (higher = more likely removed).

    Parameters
    ----------
    points : dict
        Decoded point cloud with ``X, Y, Z, I, row, col`` (other fields are
        ignored here).  Duplicate points in one ``(row, col)`` cell receive
        the same score.
    model : None, "full", "pointonly", path, or dict
        Model selection; default uses the full model when raw state features
        are supplied, otherwise the point-only fallback.
    raw_grid_features : dict or array, optional
        State grid returned by :func:`extract_raw_grid_features` (or a raw
        ``int16[R_GRID, C_GRID]`` state array).
    payloads, encoder : optional
        If given and ``raw_grid_features`` is None, the raw state grid is
        extracted automatically with :func:`extract_raw_grid_features`.

    Returns
    -------
    numpy.ndarray
        ``float32`` scores of shape ``(n_points,)`` in ``[0, 1]``.
        Out-of-grid points get score 0.0.
    """
    return _score_points_impl(
        points, model=model, raw_grid_features=raw_grid_features,
        payloads=payloads, encoder=encoder,
    )["point_scores"]


def apply_target_filter(points, model=None, threshold=None,
                        return_scores=False, raw_grid_features=None, *,
                        payloads=None, encoder=None):
    """Remove points whose scan cell is predicted to be a target-side hole.

    This is an approximate surrogate for the unspecified target-side filter:
    it is not guaranteed to reproduce the exact target mask.  All points in
    a removed ``(row, col)`` cell are removed together, so duplicate-cell
    semantics are preserved (a cell is kept or dropped as a unit; surviving
    duplicates remain duplicate points).

    Parameters
    ----------
    points : dict
        Decoded point cloud with at least ``X, Y, Z, I, row, col``.  Any
        additional length-matching fields are filtered with the same mask;
        non-array/short entries are copied unchanged.
    model : None, "full", "pointonly", path, or dict
        Default: full model if raw state features are available, otherwise
        the weaker point-only model.
    threshold : float, optional
        Remove cells with ``score >= threshold``.  Defaults to the bundled
        model threshold (0.93 full, 0.90 point-only).
    return_scores : bool, default False
        If True return ``(filtered_points, report, point_scores)`` where
        ``point_scores`` has one score per **input** point.
    raw_grid_features : dict or array, optional
        Raw type-9 state grid from :func:`extract_raw_grid_features` (or a
        bare state array).  Strongly recommended for the accurate model.
    payloads, encoder : optional
        Convenience: if supplied and ``raw_grid_features`` is None, the raw
        state grid is extracted automatically.

    Returns
    -------
    (filtered_points, report) or (filtered_points, report, scores)
        ``report`` contains counts, model/threshold info, timing, and a note
        that the filter is approximate.
    """
    t0 = time.time()
    if not isinstance(points, dict):
        raise TypeError("points must be a dict")
    n = len(np.asarray(points["X"])) if "X" in points else 0
    info = _score_points_impl(
        points, model=model, raw_grid_features=raw_grid_features,
        payloads=payloads, encoder=encoder,
    )
    ps = info["point_scores"]
    if threshold is None:
        threshold = info["threshold"]
    if threshold is None:
        if info["model"] is not None:
            threshold = float(info["model"].get("threshold", 0.5))
        elif isinstance(model, str) and model in ("full", "pointonly"):
            threshold = float(load_target_filter_model(model).get("threshold",
                                                               0.5))
        elif raw_grid_features is not None or (
            payloads is not None and encoder is not None
        ):
            threshold = float(_resolve_model(
                model if model is not None else "full", True
            ).get("threshold", 0.5))
        elif model is None:
            threshold = float(load_target_filter_model(
                "pointonly").get("threshold", 0.5))
        else:
            threshold = 0.5
    usable = info["usable_mask"]
    if n == 0:
        keep = np.zeros(0, dtype=bool)
    else:
        keep = np.ones(n, dtype=bool)
        if usable is not None and usable.any():
            keep[usable] = ps[usable] < threshold
    filtered = {}
    for k, v in points.items():
        a = np.asarray(v)
        if a.ndim >= 1 and a.shape[0] == n and k not in (
            "row", "col"
        ):
            filtered[k] = np.asarray(v)[keep]
        elif k in ("row", "col") and a.ndim >= 1 and a.shape[0] == n:
            filtered[k] = np.asarray(v)[keep]
        else:
            filtered[k] = v
    removed_points = int(n - int(keep.sum()))
    model_used = info["model"]
    report = {
        "approximate": True,
        "note": ("approximate target-like surrogate; exact target mask is "
                 "not encoded in raw fields"),
        "model": model_used.get("name") if model_used else None,
        "model_version": (model_used.get("version", "1")
                          if model_used else None),
        "used_raw_state_features": bool(
            model_used and model_used.get("uses_raw_state", False)),
        "threshold": float(threshold),
        "input_points": int(n),
        "output_points": int(keep.sum()),
        "removed_points": removed_points,
        "input_cells": int(info["n_cells"]),
        "output_cells": int(info["kept_cells"]),
        "removed_cells": int(info["removed_cells"]),
        "removed_cell_fraction": (
            float(info["removed_cells"]) / info["n_cells"]
            if info["n_cells"] else 0.0
        ),
        "out_of_grid_points": int(info["out_of_grid_points"]),
        "score_min": float(ps.min()) if n else 0.0,
        "score_max": float(ps.max()) if n else 0.0,
        "score_mean": float(ps.mean()) if n else 0.0,
        "elapsed_s": round(time.time() - t0, 3),
    }
    if return_scores:
        return filtered, report, ps
    return filtered, report


def evaluate_target_filter(points, target_points, model=None, threshold=None,
                           raw_grid_features=None, *, payloads=None,
                           encoder=None):
    """Evaluate hole prediction against a reference target point cloud.

    Returns cell-level precision/recall/F1 plus optional threshold sweep
    suggestions.  Target membership is by presence of the same (row, col)
    cell; true holes are raw-valid cells absent from the target.
    """
    n = len(points["X"])
    ps = _score_points_impl(
        points, model=model, raw_grid_features=raw_grid_features,
        payloads=payloads, encoder=encoder)["point_scores"]
    if threshold is None:
        threshold = float(load_target_filter_model(
            "full" if raw_grid_features is not None or payloads is not None
            else "pointonly").get("threshold", 0.5))
    row = np.asarray(points["row"], dtype=np.int64)
    col = np.asarray(points["col"], dtype=np.int64)
    cell = row * int(_C_GRID) + col
    u, idx = np.unique(cell, return_index=True)
    score_cell = ps[idx]
    trow = np.asarray(target_points["row"], dtype=np.int64)
    tcol = np.asarray(target_points["col"], dtype=np.int64)
    tset = np.unique(trow * int(_C_GRID) + tcol)
    is_target = np.isin(u, tset)
    holes = ~is_target

    def stats(pred):
        pred = np.asarray(pred, dtype=bool)
        tp = int((pred & holes).sum())
        fp = int((pred & ~holes).sum())
        fn = int((~pred & holes).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": prec,
                "recall": rec, "f1": f1}

    pred = score_cell >= float(threshold)
    out = {
        "candidate_cells": int(len(u)),
        "true_holes": int(holes.sum()),
        "threshold": float(threshold),
        **stats(pred),
    }
    # A small threshold sweep for diagnostics/tuning.
    sweep = []
    for thr in (0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99):
        st = stats(score_cell >= thr)
        sweep.append({"threshold": thr, **st})
    out["threshold_sweep"] = sweep
    return out


# ---------------------------------------------------------------------------
# Optional offline training helper (requires scikit-learn)
# ---------------------------------------------------------------------------

def train_target_filter_model(points, target_points=None, labels=None,
                              raw_grid_features=None, *, payloads=None,
                              encoder=None, use_raw_state=None,
                              hidden_layer_sizes=(64, 32), max_iter=60,
                              threshold=0.5, name="custom",
                              random_state=0, save_path=None, **mlp_kwargs):
    """Train a compact MLP surrogate offline using scikit-learn.

    This is an optional helper for re-fitting or experimenting; the package
    ships a pre-trained model in ``_target_filter_model.npz`` and inference
    never imports scikit-learn.

    Parameters
    ----------
    points : dict
        Candidate point cloud (typically ``raw.decode_payloads(...)``).
    target_points : dict, optional
        Target E57 points; cells present in ``target_points`` are labelled
        keep (0), absent cells are labelled hole (1).
    labels : array-like, optional
        Alternative to ``target_points``: boolean/int labels where 1 means
        hole.  May be per point or per unique candidate cell.
    raw_grid_features : dict or array, optional
        Raw state grid; if omitted and ``payloads``/``encoder`` are given it
        is extracted with :func:`extract_raw_grid_features`.
    use_raw_state : bool, optional
        Default: True if raw state features are available, else False.
    hidden_layer_sizes : tuple, default (64, 32)
        MLP hidden layers.
    max_iter, threshold, name, random_state, save_path, **mlp_kwargs
        Passed to ``sklearn.neural_network.MLPClassifier`` / stored in the
        returned model dict.  Only parameters valid for MLPClassifier should
        be used in ``mlp_kwargs``.

    Returns
    -------
    dict
        Model dict compatible with :func:`apply_target_filter` and
        :func:`score_target_filter`.
    """
    try:
        from sklearn.neural_network import MLPClassifier
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "train_target_filter_model requires scikit-learn "
            "(install with `pip install scikit-learn`)"
        ) from exc

    X = np.asarray(points["X"], dtype=np.float32)
    Y = np.asarray(points["Y"], dtype=np.float32)
    Z = np.asarray(points["Z"], dtype=np.float32)
    I = np.asarray(points["I"], dtype=np.float32)
    row = np.asarray(points["row"], dtype=np.int64)
    col = np.asarray(points["col"], dtype=np.int64)
    rng = np.sqrt(
        X.astype(np.float64) ** 2
        + Y.astype(np.float64) ** 2
        + Z.astype(np.float64) ** 2
    ).astype(np.float32)

    state = _grid_state_from_arg(raw_grid_features)
    if state is None and payloads is not None and encoder is not None:
        state = _grid_state_from_arg(
            extract_raw_grid_features(points, payloads=payloads,
                                      encoder=encoder))
    if use_raw_state is None:
        use_raw_state = state is not None
    if use_raw_state and state is None:
        raise ValueError("use_raw_state=True needs raw_grid_features or "
                         "payloads+encoder")

    valid = ((row >= 0) & (row < _R_GRID)
             & (col >= 0) & (col < _C_GRID))
    vidx = np.flatnonzero(valid)
    if len(vidx) == 0:
        raise ValueError("no points on the BLK360 scan grid")
    cell = row[vidx] * _C_GRID + col[vidx]
    uc, inv, first = np.unique(cell, return_inverse=True,
                               return_index=True)
    chosen = vidx[first]
    uc_row = uc // _C_GRID
    uc_col = uc % _C_GRID

    if target_points is not None:
        tr = np.asarray(target_points["row"], dtype=np.int64)
        tc = np.asarray(target_points["col"], dtype=np.int64)
        tcell = tr * _C_GRID + tc
        hole = ~np.isin(uc, np.unique(tcell))
    elif labels is not None:
        lab = np.asarray(labels).astype(bool)
        if len(lab) == len(uc):
            hole = lab
        elif len(lab) == len(X):
            hole = lab[chosen]
        else:
            raise ValueError(
                "labels must have one entry per unique cell or per point"
            )
    else:
        raise ValueError("provide target_points or labels")

    Xf = extract_grid_features(
        uc_row, uc_col, rng[chosen], I[chosen],
        state=state if use_raw_state else None,
        X=X[chosen], Y=Y[chosen], Z=Z[chosen],
    )
    mean = Xf.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = Xf.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-4)
    Xs = ((Xf - mean) / std).astype(np.float32)
    del Xf

    mlp = MLPClassifier(
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        activation=mlp_kwargs.pop("activation", "relu"),
        batch_size=mlp_kwargs.pop("batch_size", 1024),
        learning_rate_init=mlp_kwargs.pop("learning_rate_init", 1e-3),
        max_iter=int(max_iter),
        early_stopping=mlp_kwargs.pop("early_stopping", True),
        n_iter_no_change=mlp_kwargs.pop("n_iter_no_change", 5),
        validation_fraction=mlp_kwargs.pop("validation_fraction", 0.08),
        alpha=mlp_kwargs.pop("alpha", 1e-4),
        random_state=random_state,
        **mlp_kwargs,
    )
    mlp.fit(Xs, hole.astype(np.int8))
    model = {
        "name": str(name),
        "kind": "custom",
        "uses_raw_state": bool(use_raw_state),
        "feature_names": FEATURE_NAMES,
        "mean": mean,
        "std": std,
        "weights": [np.asarray(w, dtype=np.float32) for w in mlp.coefs_],
        "biases": [np.asarray(b, dtype=np.float32) for b in mlp.intercepts_],
        "threshold": float(threshold),
        "n_iter": int(mlp.n_iter_),
    }
    if save_path:
        save_target_filter_model(model, save_path)
    return model
