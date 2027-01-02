"""Per-scanner and per-scan geometry calibration from the capture itself.

:func:`default_calibration` computes what
:func:`blk360tool.raw.decode_payloads` needs, using only values stored in the
capture and the capture's own measurements.  No target E57 is involved and no
number in this module was fitted.

There are two geometries:

``"mirror_model"`` (default)
    The mirror angle of each shot comes from the encoder at the time of the
    shot, so small changes of mirror speed are followed.  The stored angles
    of beam, mirror and mirror axis, the offset of the beam from that axis,
    the stored cyclic range error and the drift of the base reading during
    the scan are applied.  The scanner's own two mirror faces agree best with
    this one, and so does the newer of the two kinds of export we have.
``"single_offset"``
    An ideal mirror with one zero offset ``beta_c0`` and six range offsets
    per scan.  This reproduces the 33 reference exports to
    micrometres.

* **Mirror zero.**  The capture stores the scanner's mirror zero angle and a
  clock delay in encoder ticks.  With the mean mirror speed of the scan (the
  slope of a least-squares line through the fast encoder log)::

      beta_c0 = speed * delay - zero_angle

  The speed differs a little from scan to scan, and so does ``beta_c0``.

* **Range offsets.**  Once per mirror turn the beam hits the scanner's own
  base, just past straight down (beta between -1.9 and -1.6 rad).  The
  capture stores the true distance of that target for each of the two
  interleaved channels (parity), and a step per gain mode in units of 2048
  range ticks.  With ``mean_U`` the mean raw range of all samples of one
  mode and parity in that window, over the whole scan::

      B[2*mode + parity] = distance[parity]
                           - A * mean_U[mode, parity]
                           - A * 2048 * step[parity][mode]

* **Cyclic range error.**  The stored tables count from the raw range of the
  base, ``distance - A * 2048 * step`` after the offsets above
  (``cyclic_origin`` of the mirror model).

Smoothing of ranges is a separate option, see
:mod:`blk360tool.range_smoothing`.

The stored values come from the type-7 record at the start of
``dataentry_<scan>.bin``, or from the identical message in
``datasequence_<seq>.proto``.  How this was found and checked is described in
``docs/development/NOTES.md``; names are our own.
"""
from __future__ import annotations

import math
import os
import struct

import numpy as np

from . import raw
from .proto import parse_proto

__all__ = ["default_calibration", "calibrate_scan", "read_stored_constants",
           "mirror_zero", "base_target_means", "find_sequence_proto",
           "CALIBRATION_VERSION", "GEOMETRIES"]

#: Changes whenever the default calibration changes; part of cache keys.
CALIBRATION_VERSION = "stored-3"
GEOMETRIES = ("mirror_model", "single_offset")

TYPE_CONSTANTS = 7
SEQUENCE_FIELD = 14
#: Base target window, beta in radians.
BASE_WINDOW = (-1.9, -1.6)
#: Gain-mode steps are stored in units of this many range ticks.
TICKS_PER_STEP = 2048
#: A mode/parity group needs this many base samples ...
MIN_BASE_SAMPLES = 1000
#: ... and no more spread than this (metres; 0.018 at most in real scans).
MAX_BASE_SPREAD_M = 0.05
#: The base reading is followed through the scan in blocks of this many mirror
#: turns; blocks with fewer samples than the second number are left out.
DRIFT_TURNS = 32
MIN_DRIFT_SAMPLES = 1000

_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Stored constants
# ---------------------------------------------------------------------------

def _message(data, *path):
    """Return the raw value at a nested field path, or None."""
    for depth, field in enumerate(path):
        for f, wire, value in parse_proto(data):
            if f == field:
                break
        else:
            return None
        if depth < len(path) - 1 and wire != 2:
            return None
        data = value
    return data


def _floats(blob):
    if not isinstance(blob, bytes) or len(blob) % 4:
        raise ValueError("expected packed float32 values")
    return [float(v) for v in np.frombuffer(blob, dtype="<f4")]


def _parse_constants(blob):
    zero = _floats(_message(blob, 1, 1, 5))[0]
    delay = _message(blob, 1, 5, 3)
    distance, step = [], []
    for field in (11, 12):
        distance.append(_floats(_message(blob, 1, 2, field, 2))[0])
        step.append(_floats(_message(blob, 1, 2, field, 3))[:3])
    if not isinstance(delay, int) or not 0 < delay < 10_000_000:
        raise ValueError("implausible clock delay")
    if not math.isfinite(zero) or abs(zero) > _TWO_PI:
        raise ValueError("implausible mirror zero angle")
    if any(len(s) != 3 for s in step):
        raise ValueError("expected three gain-mode steps")
    flat = np.array(distance + step[0] + step[1])
    if not np.isfinite(flat).all() or np.abs(flat).max() > 1.0:
        raise ValueError("implausible base target distance")
    return {"mirror_zero": zero, "clock_delay": int(delay),
            "base_distance": distance, "mode_step": step,
            "mirror_model": _parse_mirror_model(blob, zero)}


def _parse_mirror_model(blob, zero):
    """Stored part of the mirror model, or None if any of it is missing."""
    try:
        angles = [_floats(_message(blob, 1, 1, k))[0] for k in (1, 2, 3, 4)]
        offset = [_floats(_message(blob, 1, 3, k))[0] for k in (2, 3)]
        delay = _message(blob, 1, 5, 5)
        tables = [{"x": _floats(_message(blob, 1, 2, field, 4)),
                   "y": _floats(_message(blob, 1, 2, field, 5))}
                  for field in (11, 12)]
    except (ValueError, IndexError, TypeError):
        return None
    ideal = (math.pi, 0.0, math.pi / 4.0, math.pi / 2.0)
    flat = angles + offset + [v for t in tables for v in t["x"] + t["y"]]
    ok = (isinstance(delay, int) and 0 < delay < 10_000_000
          and all(math.isfinite(v) for v in flat)
          and all(abs(a - b) < 0.02 for a, b in zip(angles, ideal))
          and all(abs(v) < 0.05 for v in offset)
          and all(len(t["x"]) == len(t["y"]) > 1 and t["x"][0] == 0.0
                  and abs(t["x"][-1] - 4.0) < 1e-6
                  and all(b > a for a, b in zip(t["x"], t["x"][1:]))
                  and max(map(abs, t["y"])) < 0.1 for t in tables))
    if not ok:
        return None
    return {"mirror_zero": zero, "shot_delay": int(delay),
            "beam_direction": angles[:2], "mirror_angle": angles[2],
            "axis_angle": angles[3], "beam_offset": offset,
            "cyclic_range": tables}


def _constants_record(bin_path):
    """Payload of the constants record before the scan data, or None."""
    try:
        with open(bin_path, "rb") as f:
            while True:
                head = f.read(8)
                if len(head) < 8 or head[0] in (2, 4, 9):
                    return None
                size = struct.unpack_from("<I", head, 4)[0]
                if head[0] == TYPE_CONSTANTS:
                    blob = f.read(size)
                    return blob if len(blob) == size else None
                f.seek(size, os.SEEK_CUR)
    except OSError:
        return None


def read_stored_constants(bin_path, sequence_proto=None):
    """Return the calibration constants stored in the capture, or None.

    Keys: ``mirror_zero`` (rad), ``clock_delay`` (encoder ticks),
    ``base_distance`` (metres, per parity), ``mode_step`` (per parity, three
    modes, units of 2048 range ticks), ``mirror_model`` (see
    :func:`blk360tool.raw.mirror_model_points`; None if incomplete) and
    ``source`` (``"scan"`` or ``"sequence"``).
    """
    blobs = [("scan", lambda: _constants_record(bin_path))]
    if sequence_proto:
        def from_sequence():
            with open(sequence_proto, "rb") as f:
                return _message(f.read(), SEQUENCE_FIELD)
        blobs.append(("sequence", from_sequence))
    for source, load in blobs:
        try:
            blob = load()
            if blob:
                return {**_parse_constants(blob), "source": source}
        except (OSError, ValueError, IndexError, TypeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def mirror_zero(encoder, constants):
    """``beta_c0`` in [0, 2 pi) from the encoder log and stored constants.

    Returns None when the log is too short to give a mirror speed.
    """
    enc = raw._split_encoder(encoder)
    ticks = np.asarray(enc["c2"], dtype=np.float64)
    angle = np.asarray(enc["a2u"], dtype=np.float64)
    if len(ticks) < 3 or abs(angle[-1] - angle[0]) < _TWO_PI:
        return None
    dt = ticks - ticks.mean()
    speed = float(np.dot(dt, angle - angle.mean()) / np.dot(dt, dt))
    return (speed * constants["clock_delay"] - constants["mirror_zero"]) % _TWO_PI


def base_target_means(payloads, encoder, beta_c0, grid=None):
    """Mean, spread (ticks) and count of the base target's raw range.

    Each result has six entries, ordered ``2*mode + parity``.
    """
    return _base_target(payloads, encoder, beta_c0, grid)[:3]


def _base_target(payloads, encoder, beta_c0, grid=None):
    """:func:`base_target_means` and sums per group and block of turns."""
    enc = raw._split_encoder(encoder)
    grid = grid or {}
    kw = {"r_grid": grid.get("rows") or raw.R_GRID,
          "c_grid": grid.get("cols") or raw.C_GRID}
    kw["step"] = grid.get("step") or _TWO_PI / kw["c_grid"]
    lo, width = BASE_WINDOW[0], BASE_WINDOW[1] - BASE_WINDOW[0]
    n = np.zeros(6)
    total = np.zeros(6)
    square = np.zeros(6)
    ref = 96000.0     # keeps the sums of squares small
    start = float(enc["a2u"][0])
    blocks = int((enc["a2u"][-1] - start) // (_TWO_PI * DRIFT_TURNS)) + 1
    by_block = np.zeros((3, 6 * blocks))     # count, range, clock
    clock0 = float(enc["c2"][0])
    for payload in payloads:
        p = raw._decode_payload(payload, enc, row_offset=0, beta_c0=beta_c0,
                                include_model=True, **kw)
        hit = np.mod(p["theta2"] - beta_c0 - lo, _TWO_PI) <= width
        hit &= ~p["sentinel"]
        group = (2 * p["mode"] + p["parity"])[hit]
        u = p["U"][hit] - ref
        n += np.bincount(group, minlength=6)
        total += np.bincount(group, u, minlength=6)
        square += np.bincount(group, u * u, minlength=6)
        block = ((p["theta2"][hit] - start)
                 // (_TWO_PI * DRIFT_TURNS)).astype(np.int64)
        cell = 6 * np.clip(block, 0, blocks - 1) + group
        for k, v in enumerate((None, u, p["T"][hit] - clock0)):
            by_block[k] += np.bincount(cell, v, minlength=6 * blocks)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / n
        spread = np.sqrt(np.maximum(square / n - mean * mean, 0.0))
    by_block = by_block.reshape(3, blocks, 6)
    by_block[1] += by_block[0] * ref
    by_block[2] += by_block[0] * clock0
    return mean + ref, spread, n.astype(np.int64), by_block


def _range_drift(mean, by_block, range_a):
    """Change of the range offset through the scan, or None.

    All groups drift alike (to 0.1-0.2 mm), so they are pooled after taking
    out their means over the scan.
    """
    count, total, clock = by_block
    shift = np.where(count > 0, total - count * np.nan_to_num(mean), 0.0)
    n = count.sum(axis=1)
    keep = n >= MIN_DRIFT_SAMPLES
    if keep.sum() < 2:
        return None
    n = n[keep]
    return {"ticks": (clock.sum(axis=1)[keep] / n).tolist(),
            "metres": (-range_a * shift.sum(axis=1)[keep] / n).tolist()}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def default_calibration(bin_path, payloads, encoder, grid, *,
                        calibration=None, sequence_proto=None,
                        geometry=None):
    """Complete a calibration from the capture's own data.

    Parameters
    ----------
    bin_path : str or os.PathLike
        ``dataentry_<scan>.bin``; read for the stored constants.
    payloads, encoder, grid
        Results of :func:`raw.type9_payloads`, :func:`raw.encoder_entries`
        and :func:`raw.scan_grid` for that file.
    calibration : dict or None
        Values the caller already has.  ``beta_c0`` and ``range_b`` are kept
        when given; the input is not modified.
    sequence_proto : str or None
        ``datasequence_<seq>.proto``, used when the scan file does not hold
        the constants.
    geometry : {"mirror_model", "single_offset"} or None
        See the module description.  None means the mirror model, unless the
        caller gives a ``beta_c0`` without a ``mirror_model``: such a value
        was fitted for the single-offset geometry.

    Returns
    -------
    (dict, list of str)
        The calibration with ``beta_c0``, ``delta_beta``, ``range_b``,
        ``beta_c0_method``, ``range_b_method``, ``geometry`` and (for the
        mirror model) ``mirror_model`` set, and warnings.  ``beta_c0`` is
        always set but only the single-offset geometry uses it.  Methods are ``"given"``, ``"stored"`` (computed as described above),
        ``"stored_partial"`` (some mode/parity groups estimated from the
        others) or ``"legacy_constant"`` (constants of one scan of another
        scanner: expect wrong geometry).
    """
    if geometry not in (None, *GEOMETRIES):
        raise ValueError(f"unknown geometry {geometry!r}: use one of "
                         + ", ".join(GEOMETRIES))
    cal = dict(calibration) if calibration else {}
    warnings = []
    need_beta = cal.get("beta_c0") is None
    need_range = cal.get("range_b") is None
    if geometry is None:
        geometry = cal.get("geometry") or (
            "mirror_model" if need_beta or cal.get("mirror_model")
            else "single_offset")
    cal["geometry"] = geometry
    if geometry == "single_offset":
        cal.pop("mirror_model", None)
    need_mirror = (geometry == "mirror_model"
                   and cal.get("mirror_model") is None)
    if not need_beta:
        cal.setdefault("beta_c0_method", "given")
    if not need_range:
        cal.setdefault("range_b_method", "given")
    if not (need_beta or need_range or need_mirror):
        return cal, warnings

    constants = read_stored_constants(bin_path, sequence_proto)
    if constants is None:
        warnings.append("the capture holds no readable scanner constants")

    if need_beta:
        beta = mirror_zero(encoder, constants) if constants else None
        if constants and beta is None:
            warnings.append("the encoder log is too short for a mirror speed")
        cal["beta_c0_method"] = "legacy_constant" if beta is None else "stored"
        if beta is None:
            beta = float(raw.BETA_C0)
            warnings.append(
                "mirror zero unknown: using a constant measured on one "
                "scanner; on any other scanner the point cloud will be "
                "distorted into cones")
        cal["beta_c0"] = float(beta)
        cal["delta_beta"] = float(
            (raw.BETA_C0 - beta + math.pi) % _TWO_PI - math.pi)

    range_a = (raw.RANGE_A if cal.get("range_a") is None
               else float(cal["range_a"]))
    base = None
    if (constants and cal["beta_c0_method"] != "legacy_constant"
            and len(payloads)):
        base = _base_target(payloads, encoder, cal["beta_c0"], grid)

    if need_mirror:
        model = constants["mirror_model"] if constants else None
        if model is None:
            cal["geometry"] = "single_offset"
            warnings.append(
                "the capture does not hold the full mirror model: using one "
                "mirror offset for the whole scan (errors of a few mm)")
        else:
            drift = _range_drift(base[0], base[3], range_a) if base else None
            cal["mirror_model"] = {**model, "range_drift": drift,
                                   "cyclic_origin": _base_range(constants,
                                                                range_a)}

    if need_range:
        offsets = None
        if base:
            offsets, problems = _range_offsets(base, constants, range_a)
            warnings += problems
            cal["range_b_method"] = "stored_partial" if problems else "stored"
        if offsets is None:
            offsets = np.asarray(raw.RANGE_B, dtype=np.float64)
            cal["range_b_method"] = "legacy_constant"
            warnings.append(
                "range offsets unknown: using constants measured on one scan; "
                "ranges can be wrong by about 1 cm on that scanner and by "
                "several cm on others")
        cal["range_b"] = [float(v) for v in offsets]

    cal.setdefault("method", "stored_constants" if "legacy_constant" not in
                   (cal["beta_c0_method"], cal["range_b_method"])
                   else "legacy_constants")
    return cal, warnings


def _base_range(constants, range_a):
    """Range at which each group sees the base: distance less the mode step."""
    return [constants["base_distance"][g & 1] - range_a * TICKS_PER_STEP
            * constants["mode_step"][g & 1][g >> 1] for g in range(6)]


def _range_offsets(base, constants, range_a):
    """Six range offsets from the base target, or (None, problems)."""
    mean, spread, count = base[:3]
    offsets = np.empty(6)
    for g in range(6):
        mode, parity = divmod(g, 2)
        offsets[g] = (constants["base_distance"][parity] - range_a
                      * (mean[g] + TICKS_PER_STEP
                         * constants["mode_step"][parity][mode]))
    good = (count >= MIN_BASE_SAMPLES) & (range_a * spread <= MAX_BASE_SPREAD_M)
    if good.all():
        return offsets, []
    if not good.any():
        return None, ["the scanner's base target was not seen in this scan"]
    # The offsets move together (their differences change by about 1 mm), so
    # a missing group follows the mean shift of the others.
    shift = float(np.mean(offsets[good] - raw.RANGE_B[good]))
    offsets[~good] = raw.RANGE_B[~good] + shift
    missing = ", ".join(str(int(g)) for g in np.flatnonzero(~good))
    return offsets, [f"range offsets of mode/parity groups {missing} are "
                     "estimated from the others (too few base target samples)"]


def find_sequence_proto(bin_path, raw_dir=None, seq=None):
    """Path of the ``datasequence_<seq>.proto`` belonging to a scan, or None."""
    bin_path = os.fspath(bin_path)
    if raw_dir is None:
        raw_dir = os.path.dirname(os.path.abspath(bin_path))
    if seq is None:
        try:
            from .colour import parse_dataentry_proto
            seq = parse_dataentry_proto(
                os.path.splitext(bin_path)[0] + ".proto").get("sequence")
        except Exception:
            return None
    if seq is None:
        return None
    path = os.path.join(os.fspath(raw_dir), f"datasequence_{int(seq)}.proto")
    return path if os.path.exists(path) else None


def calibrate_scan(bin_path, *, raw_dir=None, seq=None, calibration=None,
                   geometry=None):
    """:func:`default_calibration` for a ``dataentry_<scan>.bin`` on disk."""
    bin_path = os.fspath(bin_path)
    return default_calibration(
        bin_path, raw.type9_payloads(bin_path), raw.encoder_entries(bin_path),
        raw.scan_grid(os.path.splitext(bin_path)[0] + ".proto"),
        calibration=calibration, geometry=geometry,
        sequence_proto=find_sequence_proto(bin_path, raw_dir, seq))
