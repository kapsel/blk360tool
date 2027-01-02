"""Metadata-only per-scan RAW calibration (range B offsets and beta zero).

Superseded by :mod:`blk360tool.scanner_calibration`, which computes both
exactly from the capture and works for other scanners.  This model was fitted
to one scanner; it is kept for captures without the stored constants.

This module estimates the per-scan calibration used by
:func:`blk360tool.raw.decode_payloads` without reading a target E57.  It uses
only the raw capture side files and the small header of the dataentry
container:

* ``dataentry_<scan>.proto`` -- scan entry id/sequence/timestamp/geometry.
* First records of ``dataentry_<scan>.bin`` -- type-8 header record (an
  8-byte fixed prefix followed by two little-endian float32 values, f0 and
  f1; they look like scanner environmental readings, roughly temperature
  deg C and relative humidity percent).
* ``datasequence_<seq>.proto`` -- only as a timestamp fallback when the scan
  side proto is unavailable.

Findings behind the model
-------------------------
Fits over the 33 target E57 pairs in this corpus (effective parity
``(token_index & 1) ^ ((hdr[6] >> 7) & 1)``, verified against
``fit_scan_calibration`` residuals of ~3e-8..2.5e-7 m) show:

* ``range_b[6]`` is genuinely scan-specific.  The default scan-1771 table is
  off by 6.3 mm mean bias / 8.0 mm RMS across the 32 clean scans.  The type-8
  ``f0``/``f1`` values explain most of that shift: mean-B correlation is
  about -0.969 for f0 and -0.964 for f1.  A per-entry linear model in
  ``(f0, f1, scan_timestamp, sequence)`` gives 0.46 mm in-sample RMS and
  0.55 mm leave-one-scan-out RMS (max 1.57 mm) across those scans.  There is
  no exact relation; ~0.5 mm residual scatter remains, probably from an
  unrecorded continuous thermal/internal state.  Scan 1579 is excluded from
  the coefficient fit because its target/raw range fit is itself anomalous
  (~68 mm residual); the metadata model still predicts its fitted B to
  2.7 mm RMS.
* ``beta_c0`` / ``delta_beta`` is NOT predictable from the raw metadata
  found here.  ``delta_beta = BETA_C0 - beta_c0`` is a constant per-scan
  mirror-elevation zero offset with std ~0.27 mrad; correlations with type-8
  values, timestamp, sequence, geometry, IMU tilt, thermal metadata, header
  bits and token timing are all weak (<0.4).  The best fallback is the
  corpus mean ``delta_beta = +1.4486e-4 rad`` (RMS 0.270 mrad; using zero
  gives 0.307 mrad).  If exact target XYZ is required, use a target fit
  (``pipeline.fit_calibration_from_files``) or override ``delta_beta``.

All model constants below are deterministic and embedded; no target E57 or
network access is used.
"""
from __future__ import annotations

import math
import os
import re
import struct

from .raw import RANGE_A, RANGE_B, BETA_C0
from . import core

__all__ = [
    "calibrate_from_raw_metadata",
    "read_scan_environment",
    "MODEL_COEFFICIENTS",
]

# ---------------------------------------------------------------------------
# Fitted metadata model (32 clean target-fit scans; scan 1579 excluded)
# ---------------------------------------------------------------------------
# Features are centred for numerical stability:
#   x = [f0 - F0_REF, f1 - F1_REF, (timestamp - TIME_REF) / 1e6,
#        sequence - SEQ_REF]
# Each row is [intercept, f0_coef, f1_coef, time_coef, seq_coef] for one
# effective range_b entry, ordered [mode0_par0, mode0_par1, mode1_par0,
# mode1_par1, mode2_par0, mode2_par1].
F0_REF = 27.0
F1_REF = 105.0
TIME_REF = 1793797870.0
SEQ_REF = 24.0

MODEL_COEFFICIENTS = (
    (-22.110490471804685, -0.0021779683480114696, -6.796278174259585e-05,
     -0.00017026631714718056, 3.5995793548962066e-05),
    (-22.12465726614666, -0.002031169023178332, -0.0003866906517461567,
     -0.000151102751562917, 5.8535955087203967e-05),
    (-22.071340842728773, -0.002073025048160332, 2.6287569276248673e-05,
     -0.00017227894258260322, 2.2299971758304688e-05),
    (-22.08912578594569, -0.001802291520090813, -0.0004575526465118828,
     -0.00014836861539336673, 6.949105044124405e-05),
    (-22.024881364035814, -0.0020864314791099407, 0.00010089326182220836,
     -0.00016370992658969505, 6.27196420113442e-06),
    (-22.043507021856136, -0.0017802821247068115, -0.0004296393067979146,
     -0.00013992866137892227, 8.190084605711999e-05),
)

# Best no-environment metadata fallback: mean of the 32 clean fitted B tables
# (4.91 mm RMS vs individual scans, compared with 8.01 mm for scan1771 B).
_FALLBACK_RANGE_B = (
    -22.110483694448394,
    -22.12487632373524,
    -22.07120844474654,
    -22.089317489593085,
    -22.0247398967602,
    -22.0437638828924,
)

# delta_beta = BETA_C0 - beta_c0.  Not predictable from available metadata;
# corpus-mean fallback minimises expected RMS error (0.270 mrad).
_DELTA_BETA_FALLBACK = 0.00014485813191322805

# Validation estimates (metres / radians).
_LOO_RANGE_RMS_M = 0.0005461305575616952
_LOO_RANGE_MAX_ABS_M = 0.0015670455990637322
_IN_SAMPLE_RANGE_RMS_M = 0.00045953860548773
_FALLBACK_RANGE_RMS_M = 0.00491151079262222
_DEFAULT_RANGE_RMS_M = 0.008011477111175807
_DELTA_BETA_RMS_RAD = 0.0002702354217514271
_DELTA_BETA_ZERO_RMS_RAD = 0.00030661223320435513

# Observed metadata envelope for confidence / extrapolation flags.
_F0_RANGE = (22.625, 31.5)
_F1_RANGE = (101.30000305175781, 108.0)
_TIME_RANGE = (1771675441.0, 1793801692.0)
_SEQ_RANGE = (1.0, 39.0)


def _read_bin_headers(bin_path):
    """Read header records (types 6/7/8) from the start of a dataentry bin."""
    out = {}
    try:
        size = os.path.getsize(bin_path)
    except OSError:
        return out
    with open(bin_path, "rb") as f:
        pos = 0
        # Header records are at the start of the container.  Stop once the
        # data records begin; cap iterations as a guard against corrupt data.
        for _ in range(64):
            if pos + 8 > size:
                break
            f.seek(pos)
            head = f.read(8)
            if len(head) < 8:
                break
            rec_type = head[0]
            rec_len = struct.unpack_from("<I", head, 4)[0]
            if pos + 8 + rec_len > size:
                break
            if rec_type in (6, 7, 8):
                payload = f.read(rec_len)
                out[rec_type] = payload
                if rec_type == 8 and len(payload) >= 16:
                    break
            if rec_type in (2, 4, 9):
                break
            pos += 8 + rec_len
    return out


def read_scan_environment(bin_path):
    """Extract scan-header metadata from ``dataentry_*.bin`` (no decoding).

    Returns a dict with ``scan`` (from filename, or None), ``has_type8``,
    ``f0``/``f1`` (type-8 float pair), ``type8_prefix`` (hex), and
    ``type8_payload_len``.  Missing/corrupt records yield ``None`` fields.
    """
    bin_path = os.fspath(bin_path)
    out = {
        "bin_path": bin_path,
        "scan": None,
        "has_type8": False,
        "f0": None,
        "f1": None,
        "type8_prefix": None,
        "type8_payload_len": None,
    }
    m = re.search(r"dataentry_(\d+)\.bin$", os.path.basename(bin_path))
    if m:
        out["scan"] = int(m.group(1))
    recs = _read_bin_headers(bin_path)
    p8 = recs.get(8)
    if p8 is not None and len(p8) >= 16:
        prefix = p8[:8].hex()
        f0, f1 = struct.unpack_from("<ff", p8, 8)
        if math.isfinite(f0) and math.isfinite(f1):
            out.update({
                "has_type8": True,
                "f0": float(f0),
                "f1": float(f1),
                "type8_prefix": prefix,
                "type8_payload_len": len(p8),
            })
    return out


def _parse_scan_proto(proto_path):
    """Parse a dataentry scan side proto; return {} on failure."""
    try:
        meta = core.parse_dataentry_proto(proto_path)
    except Exception:
        return {}
    timestamp = meta.get("timestamp")
    try:
        timestamp = float(timestamp) if timestamp is not None else None
    except (TypeError, ValueError):
        timestamp = None
    return {
        "proto_path": proto_path,
        "scan": meta.get("scan"),
        "seq": meta.get("seq"),
        "timestamp": timestamp,
        "f1": meta.get("f1"),
        "f2": meta.get("f2"),
        "bin_size": meta.get("bin_size"),
    }


def _find_scan_proto(bin_path, raw_dir, scan):
    candidates = [os.path.splitext(bin_path)[0] + ".proto"]
    if scan is not None:
        candidates.append(os.path.join(raw_dir, f"dataentry_{int(scan)}.proto"))
    seen = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if os.path.exists(p):
            return p
    return None


def _parse_datasequence_end(raw_dir, seq):
    """Fallback acquisition end timestamp from datasequence proto (Unix sec)."""
    if seq is None:
        return None
    path = os.path.join(raw_dir, f"datasequence_{int(seq)}.proto")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            pb = core.parse_proto(f.read())
        for field in (3, 2, 4):
            blob = None
            for fld, wire, val in pb:
                if fld == field and wire == 2:
                    blob = val
                    break
            if not blob:
                continue
            sub = core.parse_proto(blob)
            sec = nsec = None
            for fld, wire, val in sub:
                if wire != 0:
                    continue
                if fld == 1:
                    sec = val
                elif fld == 2:
                    nsec = val
            if sec is not None:
                return float(sec) + float(nsec or 0) / 1e9
    except Exception:
        return None
    return None


def _predict_range_b(f0, f1, timestamp, seq):
    x_f0 = float(f0) - F0_REF
    x_f1 = float(f1) - F1_REF
    x_t = (float(timestamp) - TIME_REF) / 1e6
    x_seq = float(seq) - SEQ_REF
    out = []
    for row in MODEL_COEFFICIENTS:
        val = (row[0] + row[1] * x_f0 + row[2] * x_f1
               + row[3] * x_t + row[4] * x_seq)
        out.append(float(val))
    return out


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def calibrate_from_raw_metadata(bin_path, raw_dir=None, seq=None, scan=None):
    """Return per-scan raw decode calibration from metadata alone.

    Parameters
    ----------
    bin_path : str or os.PathLike
        Path to ``dataentry_<scan>.bin``.  Only its small header and nearby
        ``.proto`` side file are inspected; type-9 payloads are not decoded.
    raw_dir : str or None
        Directory holding ``dataentry_*.proto`` / ``datasequence_*.proto``.
        Defaults to the directory containing ``bin_path``.
    seq : int or None
        Sequence number override.  Otherwise read from the scan proto.
    scan : int or None
        Scan entry id override.  Otherwise inferred from the filename / proto.

    Returns
    -------
    dict
        ``range_a`` (float), ``range_b`` (list of 6 floats, effective-parity
        order ``2*mode + parity_eff``), ``beta_c0`` (float),
        ``delta_beta`` (float, ``BETA_C0 - beta_c0``), ``method`` (str),
        ``residual_estimate`` (float, expected range_b RMS error in metres),
        ``beta_residual_estimate`` (float, rad), ``confidence`` (float 0..1),
        plus ``confidence_details``, ``residual_details``, ``metadata`` and
        ``flags``.

    The function is deterministic and uses only numpy/stdlib.  It never opens
    a target E57.  Missing metadata degrades gracefully: missing timestamp or
    sequence uses reference values (flagged, lower confidence); missing
    type-8 environmental values fall back to the corpus-mean range table.
    """
    bin_path = os.fspath(bin_path)
    if raw_dir is None:
        raw_dir = os.path.dirname(os.path.abspath(bin_path))
    raw_dir = os.fspath(raw_dir)
    flags = []

    env = read_scan_environment(bin_path)
    if scan is None:
        scan = env.get("scan")
    else:
        scan = int(scan)
    if env.get("scan") is not None and scan is not None and env["scan"] != scan:
        flags.append("scan_id_arg_differs_from_filename")

    proto_path = _find_scan_proto(bin_path, raw_dir, scan)
    pmeta = _parse_scan_proto(proto_path) if proto_path else {}
    if pmeta.get("scan") is not None:
        if scan is None:
            scan = int(pmeta["scan"])
        elif int(pmeta["scan"]) != scan:
            flags.append("scan_id_proto_differs_from_arg")
    if seq is None and pmeta.get("seq") is not None:
        seq = int(pmeta["seq"])
    elif seq is not None:
        try:
            seq = int(seq)
            if pmeta.get("seq") is not None and int(pmeta["seq"]) != seq:
                flags.append("seq_arg_differs_from_proto")
        except (TypeError, ValueError):
            seq = None
            flags.append("bad_seq_arg")

    timestamp = pmeta.get("timestamp") if pmeta else None
    timestamp_from = "scan_proto"
    if not _finite(timestamp):
        timestamp = _parse_datasequence_end(raw_dir, seq)
        timestamp_from = "datasequence_proto" if _finite(timestamp) else "missing"
        if not _finite(timestamp):
            flags.append("timestamp_missing")
            timestamp = None
    if seq is None:
        flags.append("sequence_missing")
    if scan is None:
        flags.append("scan_missing")
    if not pmeta:
        flags.append("scan_proto_missing")

    seq_ok = seq is not None and _finite(seq)
    time_ok = _finite(timestamp)
    seq_val = float(seq) if seq_ok else SEQ_REF
    ts_val = float(timestamp) if time_ok else TIME_REF
    f0 = env.get("f0") if env.get("has_type8") else None
    f1 = env.get("f1") if env.get("has_type8") else None
    env_ok = _finite(f0) and _finite(f1)

    if env_ok:
        range_b = _predict_range_b(f0, f1, ts_val, seq_val)
        method = "metadata_linear_model_v1"
        if not time_ok or not seq_ok:
            method += "_partial"
            residual_est = 0.0013  # temp-only model error on corpus
            range_conf = 0.55
        else:
            residual_est = _LOO_RANGE_RMS_M
            range_conf = 0.75
        # Flag extrapolation beyond the fitted metadata envelope.
        if not (_F0_RANGE[0] - 2.0 <= f0 <= _F0_RANGE[1] + 2.0):
            flags.append("type8_f0_outside_training_range")
            range_conf *= 0.6
        if not (_F1_RANGE[0] - 3.0 <= f1 <= _F1_RANGE[1] + 3.0):
            flags.append("type8_f1_outside_training_range")
            range_conf *= 0.6
        if time_ok and not (_TIME_RANGE[0] - 90 * 86400
                            <= timestamp <= _TIME_RANGE[1] + 90 * 86400):
            flags.append("timestamp_outside_training_range")
            range_conf *= 0.7
            residual_est *= 1.5
        if seq_ok and not (_SEQ_RANGE[0] - 5 <= seq <= _SEQ_RANGE[1] + 20):
            flags.append("sequence_outside_training_range")
            range_conf *= 0.7
    else:
        range_b = list(_FALLBACK_RANGE_B)
        method = "fallback_corpus_mean_range_b"
        residual_est = _FALLBACK_RANGE_RMS_M
        range_conf = 0.25
        flags.append("type8_metadata_missing")

    # beta_c0: scan-specific delta_beta is not present in metadata; use the
    # corpus-mean fallback.  This is deliberately low confidence.
    delta_beta = _DELTA_BETA_FALLBACK
    beta_c0 = float(BETA_C0 - delta_beta)
    beta_conf = 0.10
    beta_residual = _DELTA_BETA_RMS_RAD

    overall_conf = float(max(0.0, min(1.0, 0.5 * (range_conf + beta_conf))))
    result = {
        "range_a": float(RANGE_A),
        "range_b": [float(v) for v in range_b],
        "beta_c0": beta_c0,
        "delta_beta": float(delta_beta),
        "method": method,
        "residual_estimate": float(residual_est),
        "beta_residual_estimate": float(beta_residual),
        "confidence": overall_conf,
        "confidence_details": {
            "range_b": float(range_conf),
            "beta_c0": float(beta_conf),
            "notes": (
                "range_b from type8 f0/f1 + timestamp + sequence linear model "
                "(~0.55 mm LOO RMS); beta_c0 uses constant delta_beta fallback "
                "(~0.27 mrad RMS, not predictable from available metadata)"
            ),
        },
        "residual_details": {
            "range_b_rms_m": float(residual_est),
            "range_b_loo_rms_m": float(_LOO_RANGE_RMS_M),
            "range_b_loo_max_abs_m": float(_LOO_RANGE_MAX_ABS_M),
            "range_b_in_sample_rms_m": float(_IN_SAMPLE_RANGE_RMS_M),
            "range_b_default_scan1771_rms_m": float(_DEFAULT_RANGE_RMS_M),
            "range_b_fallback_rms_m": float(_FALLBACK_RANGE_RMS_M),
            "delta_beta_rms_rad": float(_DELTA_BETA_RMS_RAD),
            "delta_beta_zero_rms_rad": float(_DELTA_BETA_ZERO_RMS_RAD),
        },
        "metadata": {
            "bin_path": bin_path,
            "raw_dir": raw_dir,
            "scan": scan,
            "sequence": seq,
            "timestamp": timestamp,
            "timestamp_source": timestamp_from,
            "proto_path": proto_path,
            "type8_f0": f0,
            "type8_f1": f1,
            "type8_prefix": env.get("type8_prefix"),
            "type8_payload_len": env.get("type8_payload_len"),
        },
        "flags": flags,
    }
    # Keep a stable public alias: residual_estimate is range RMS (metres).
    return result
