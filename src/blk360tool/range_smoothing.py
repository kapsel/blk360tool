"""Optional smoothing of ranges over neighbouring shots.

Single shots of the scanner scatter by 5-10 mm.  One of the two kinds of
export we have hides most of that by averaging each range with its
neighbours, without blurring edges.  This module does the same.  It changes
what was measured, so the low-level functions leave it off;
:func:`blk360tool.sequence.convert_sequence` has it on.  How the rules were found, and
what they leave unexplained, is described in ``docs/development/NOTES.md``.

* **Turns and rows.**  A mirror turn is the run of shots from beta = -1.6 rad
  (just past the scanner's own base) to the next; a shot's row is its number
  in that run.  Neighbours are found by turn and row, not by angle.

* **Smoothing.**  The new range of a shot is the weighted mean of the ranges
  around it, itself included.  A neighbour ``dt`` turns and ``dr`` rows away
  whose range differs by ``d`` has the weight::

      exp(-(dt^2 + dr^2) / (2 w^2)  -  d^2 / (2 (3 s)^2))

  ``s`` is the range noise expected at the signal strength of the shot itself
  (:data:`NOISE_MM`); ``w = max(0.205 s - 0.33, 2 |sin(beta)|)``, with ``s``
  in mm, is the width in turns and rows.  Neighbours up to ``2 w`` (rounded
  up) away in either direction take part.  Shots without a valid return never
  do.  Gain mode, channel and the neighbour's own signal do not matter.

* **Signal term.**  The raw range of the scanner's own base changes by up to
  a centimetre with signal strength.  With this term the range offset of a
  shot is taken from base samples of its own gain mode, channel *and* signal
  strength instead of from their common mean.  The export does this.  Surfaces
  confirm it between gain modes 1 and 2 and contradict it between 0 and 1 (see
  the notes), so it is not part of the default ranges.
"""
from __future__ import annotations

import math

import numpy as np

from . import raw

__all__ = ["NOISE_MM", "smooth_ranges", "signal_base_reading",
           "range_shifts"]

_TWO_PI = 2.0 * math.pi
#: A turn starts here, beta in radians.
TURN_START = -1.6
#: Expected range noise: (lowest signal strength, millimetres).
NOISE_MM = ((0, 15.0), (8, 12.8), (10, 12.2), (11, 11.0), (13, 10.8),
            (15, 10.6), (22, 10.4), (28, 10.0), (33, 8.0), (44, 7.6),
            (55, 7.4), (64, 7.2), (76, 7.0))
#: Base samples used for the signal term, beta in radians.
SIGNAL_BASE_WINDOW = (-1.9, -1.7)
#: Per gain mode: lowest signal strength used and number of bins.
SIGNAL_BINS = ((32, 20), (0, 20), (46, 10))
#: The signal term is renewed every this many turns ...
SIGNAL_BLOCK_TURNS = 50
#: ... from the base samples of this many turns before (at the start: of the
#: first ones).
SIGNAL_WINDOW_TURNS = 250
#: Fewer base samples per bin than this: keep the common mean.
MIN_BIN_SAMPLES = 10

_BLOCK = 1 << 18      # shots smoothed at a time


def _turns(beta):
    """Turn number of each shot, from 0, and the first shot of each turn."""
    turn = np.floor((beta - TURN_START) / _TWO_PI).astype(np.int64)
    turn = np.maximum.accumulate(turn - turn[0])
    return turn, np.searchsorted(turn, np.arange(turn[-1] + 2))


def smooth_ranges(ranges, signal, beta, valid):
    """Smooth ranges over neighbouring shots, keeping edges.

    Parameters
    ----------
    ranges : array of float
        Range of every shot in metres, in the order they were fired, with no
        shot left out.
    signal : array of int
        Signal strength, 0-255.
    beta : array of float
        Mirror angle in radians, increasing through the scan; straight down is
        ``-pi/2`` plus whole turns.
    valid : array of bool
        Shots that have a range.  The others stay as they are and do not
        influence their neighbours.

    Returns
    -------
    array of float
        Smoothed ranges, see the module description.
    """
    ranges = np.asarray(ranges, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    out = ranges.copy()
    todo = np.flatnonzero(valid)
    if len(todo) == 0:
        return out
    turn, start = _turns(beta)
    turns, count = len(start) - 1, len(ranges)
    levels, noise = np.array(NOISE_MM).T
    sigma = noise[np.searchsorted(levels, np.arange(256), side="right") - 1]
    level = np.clip(signal, 0, 255).astype(np.int64)
    for lo in range(0, len(todo), _BLOCK):
        i = todo[lo:lo + _BLOCK]
        s = sigma[level[i]]
        width = np.maximum(0.205 * s - 0.33, 2.0 * np.abs(np.sin(beta[i])))
        reach = np.ceil(2.0 * width).astype(np.int64)
        near = (0.5 / width ** 2).astype(np.float32)
        alike = (0.5 / (0.003 * s) ** 2).astype(np.float32)
        weight = np.ones(len(i), dtype=np.float32)
        total = np.zeros(len(i), dtype=np.float32)
        for ring in range(1, int(reach.max()) + 1):
            part = np.flatnonzero(reach >= ring)
            k = i[part]
            t, own, a, b = turn[k], ranges[k], near[part], alike[part]
            row = k - start[t]
            for dt in range(-ring, ring + 1):
                there = t + dt
                inside = (there >= 0) & (there < turns)
                first = start[np.clip(there, 0, turns - 1)] + row
                rows = (range(-ring, ring + 1) if abs(dt) == ring
                        else (-ring, ring))
                for dr in rows:
                    j = first + dr
                    use = inside & (j >= 0) & (j < count)
                    j = np.where(use, j, 0)
                    use &= valid[j]
                    d = np.where(use, ranges[j] - own, 0.0).astype(np.float32)
                    w = np.exp(-(dt * dt + dr * dr) * a - d * d * b) * use
                    weight[part] += w
                    total[part] += w * d
        out[i] = ranges[i] + total / weight
    return out


def _bins(signal, reading, bins):
    """Mean signal and reading of equal-count bins after sorting by signal.

    Samples of equal signal that straddle a border share their mean.
    """
    level, where = np.unique(signal, return_inverse=True)
    n = np.bincount(where)
    mean = np.bincount(where, reading) / n
    upto = np.concatenate([[0], np.cumsum(n)])
    edge = len(signal) * np.arange(bins + 1) // bins
    share = (np.minimum(upto[1:], edge[1:, None])
             - np.maximum(upto[:-1], edge[:-1, None])).clip(0)
    size = share.sum(axis=1)
    return share @ level / size, share @ mean / size


def signal_base_reading(ticks, signal, group, beta, returned):
    """Raw range of the scanner's base at each shot's signal strength.

    Parameters
    ----------
    ticks, signal, group, beta : arrays
        Raw range, signal strength, ``2*mode + parity`` and mirror angle of
        every shot, in the order they were fired.
    returned : array of bool
        False for shots without a return.

    Returns
    -------
    array of float
        The reading for every shot, in range ticks; NaN where its block of
        turns and group has too few base samples.
    """
    turn, _ = _turns(beta)
    level = np.clip(signal, 0, 255).astype(np.int64)
    angle = np.mod(beta - SIGNAL_BASE_WINDOW[0], _TWO_PI)
    base = np.flatnonzero(
        (angle <= SIGNAL_BASE_WINDOW[1] - SIGNAL_BASE_WINDOW[0])
        & returned & (level <= raw.S_VALID_MAX))
    blocks = int(turn[-1]) // SIGNAL_BLOCK_TURNS + 1
    table = np.full((6, blocks, 256), np.nan)
    for g in range(6):
        lowest, bins = SIGNAL_BINS[g // 2]
        k = base[(group[base] == g) & (level[base] >= lowest)]
        # The base is passed just before a turn starts and counts for it.
        belongs = turn[k] + 1
        x, y = level[k], np.asarray(ticks)[k].astype(np.float64)
        for b in range(blocks):
            first = max(0, b * SIGNAL_BLOCK_TURNS - SIGNAL_WINDOW_TURNS)
            i, j = np.searchsorted(belongs, [first,
                                             first + SIGNAL_WINDOW_TURNS])
            if j - i >= bins * MIN_BIN_SAMPLES:
                table[g, b] = np.interp(np.arange(256),
                                        *_bins(x[i:j], y[i:j], bins))
    return table[group, turn // SIGNAL_BLOCK_TURNS, level]


def range_shifts(payloads, encoder, calibration, *, smoothing=True,
                 signal=None):
    """Range changes to pass to :func:`raw.decode_payloads`.

    Parameters
    ----------
    payloads, encoder
        Results of :func:`raw.type9_payloads` and :func:`raw.encoder_entries`.
    calibration : dict
        Result of :func:`scanner_calibration.default_calibration`.
    smoothing : bool
        Smooth the ranges (:func:`smooth_ranges`).
    signal : bool or None
        Apply the signal term.  It needs the mirror model and range offsets
        computed from the capture.  None: where that is so.

    Returns
    -------
    (list of float32 arrays, dict)
        For every payload the metres to add to each of its shots, to be given
        to ``decode_payloads`` as ``range_shift``; and what was done:
        ``smoothing``, ``signal_term`` and ``warnings``.
    """
    enc = raw._split_encoder(encoder)
    range_a = calibration.get("range_a")
    range_a = raw.RANGE_A if range_a is None else float(range_a)
    range_b = np.asarray(calibration["range_b"], dtype=np.float64)
    model = calibration.get("mirror_model")
    origin = (model or {}).get("cyclic_origin")
    possible = (origin is not None and str(calibration.get(
        "range_b_method", "")).startswith("stored"))
    warnings = []
    if signal and not possible:
        warnings.append("the signal term needs the mirror model and range "
                        "offsets from the capture: left out")
    signal = possible and (signal is None or bool(signal))
    info = {"smoothing": bool(smoothing), "signal_term": signal,
            "warnings": warnings}
    parts = {k: [] for k in ("beta", "path", "ticks", "signal", "group",
                             "valid", "returned")}
    for payload in payloads:
        p = raw._decode_payload(payload, enc, row_offset=0, range_a=range_a,
                                range_b=range_b, include_model=True)
        t = p["T"].astype(np.float64)
        group = 2 * p["mode"] + p["parity"]
        r = range_a * p["U"] + range_b[group]
        if model is None:
            parts["beta"].append(p["theta2"] - calibration["beta_c0"])
            path = r
        else:
            parts["beta"].append(
                raw._angle_at(t - float(model["shot_delay"]), enc["c2"],
                              enc["a2u"]) + model["mirror_zero"])
            path = raw.mirror_model_range(t, r, p["parity"], model,
                                          range_a=range_a, mode=p["mode"])
        parts["path"].append(path)
        parts["ticks"].append(p["U"].astype(np.int32))
        parts["signal"].append(np.clip(p["S"], 0, 255).astype(np.uint8))
        parts["group"].append(group.astype(np.int8))
        parts["valid"].append(p["valid_s"] & ~p["sentinel"] & ~p["after"]
                              & (r >= raw.RANGE_MIN_M))
        parts["returned"].append(~p["sentinel"])
    if not parts["path"]:
        return [], info
    ends = np.cumsum([len(v) for v in parts["path"]])[:-1]
    a = {k: np.concatenate(v) for k, v in parts.items()}
    del parts
    new = a["path"]
    if signal:
        origin = np.asarray(origin, dtype=np.float64)
        beyond = range_a * (a["ticks"] - signal_base_reading(
            a["ticks"], a["signal"], a["group"], a["beta"], a["returned"]))
        new = origin[a["group"]] + beyond
        new += raw.cyclic_range(beyond, a["group"] & 1, model, range_a)
        unknown = np.isnan(new)
        new[unknown] = a["path"][unknown]
        share = np.mean(unknown[a["valid"]]) if a["valid"].any() else 0.0
        if share:
            warnings.append(f"signal term: too few samples of the base for "
                            f"{100 * share:.1f} % of the shots, which keep "
                            "the ordinary range offset")
    if smoothing:
        new = smooth_ranges(new, a["signal"], a["beta"], a["valid"])
    shift = np.where(a["valid"], new - a["path"], 0.0).astype(np.float32)
    return np.split(shift, ends), info
