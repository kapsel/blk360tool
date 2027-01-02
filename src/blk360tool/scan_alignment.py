"""Do the two halves of a scan agree, and if not, undo a tilted mirror.

While the head makes half a turn, the spinning mirror scans ahead of the head
and behind it.  The head turns about 3.6 degrees further than half a turn, so
two narrow strips of the scene are scanned twice: by the start of the scan
with one side of the mirror turn and by the end with the other side.  If the
scanner matches its stored calibration, both passes put every surface in the
same place.

:func:`check_alignment` compares the two passes, using the laser data only.
The mismatch is described by five numbers, in mrad, late minus early pass.
``el`` is the elevation; the upper sign is for the strip that the start of
the scan saw ahead of the head, the lower sign for the one behind:

=============  ============================  =================================
name           shift in the strips           cause in the scanner
=============  ============================  =================================
``roll``       sideways ``+-roll*sin(el)``   beam or mirror axis tilted about
                                             the forward direction
``side``       sideways ``+-side``           mirror not at 45 degrees
``turn``       sideways ``turn*cos(el)``     head angle does not close
``up``         up ``+-up``                   mirror angle zero
``up_slope``   up ``+-up_slope*sin(el)``     beam tilted forward or backward
=============  ============================  =================================

If the scanner itself moved between start and end, ``turn``, ``up`` and
``roll`` show that too.  The strips cannot tell a ``roll`` that comes from the
mirror from one that comes from a tilting scanner, and not which part the beam
has and which the axis.

:func:`tilted_calibration` removes a roll under one assumption: the mirror
and its axis lean as one piece while laser and cameras stay in place.  Then
one number, the tilt, is enough: a quarter of the roll.  :func:`photo_check`
tests this with the photos, which play no part in the estimate: a mirror tilt
moves the points of both halves up (or down) against the photos, a tilting
scanner does not.

How this was found and tested is in ``docs/development/NOTES.md``.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import raw

__all__ = ["check_alignment", "alignment_warning", "correction_problem",
           "tilted_calibration", "photo_check", "decode_aligned",
           "MISMATCH_LIMIT_MRAD"]

#: A component above this is reported.  The largest on 31 sound scans is 1.3
#: (``up_slope``), the largest roll 0.65.
MISMATCH_LIMIT_MRAD = 3.0
#: ... if it is also this many times its own uncertainty.
SIGNIFICANCE = 5.0
#: Scatter of the roll between scans of a sound scanner (standard deviation).
ROLL_SCATTER_MRAD = 0.35

COMPONENTS = ("roll", "side", "turn", "up", "up_slope")
#: Expected size of the components other than the roll (rad).  Keeps them
#: small where the strips hardly determine them (one strip, few elevations).
PRIOR = 1e-3

PIXEL = 2e-3               # images of the strips: rad per pixel
ELEVATION = (-1.03, 1.45)  # rad; below is the scanner's own base
END_WIDTH = 0.22           # rad of head turn decoded at each end
HALF_WIDTH = 0.24          # rad of azimuth shown on each side of a strip
MAX_LAG = 0.17             # rad of azimuth, coarse search
MAX_ROLL = 0.15            # rad, coarse search
MIN_OVERLAP = 0.026        # rad the head must turn beyond half a turn
TILE = (0.09, 0.06)        # rad: height and half width of a tile
MIN_TILES = 5
MIN_AGREE = 0.7            # share of tiles that must follow the fit


# ---------------------------------------------------------------------------
# Images of the strips
# ---------------------------------------------------------------------------

def _smooth(image, sigma):
    """Gaussian blur; zero outside the image."""
    shape = [int(k + 6 * sigma) for k in image.shape]
    shape = [2 ** math.ceil(math.log2(k)) for k in shape]
    f0, f1 = np.fft.fftfreq(shape[0]), np.fft.rfftfreq(shape[1])
    gain = (np.exp(-2.0 * (math.pi * sigma * f0) ** 2)[:, None]
            * np.exp(-2.0 * (math.pi * sigma * f1) ** 2))
    out = np.fft.irfft2(np.fft.rfft2(image, shape) * gain, shape)
    return out[:image.shape[0], :image.shape[1]]


def _detail(image, seen, fine, coarse):
    """Band-pass of the seen pixels: detail between two blur widths."""
    def blur(sigma):
        return _smooth(image * seen, sigma) / np.maximum(
            _smooth(seen, sigma), 1e-3)
    return np.where(seen > 0, blur(fine) - blur(coarse), 0.0)


def _strip_image(points, azimuth):
    """Detail of the log intensity around ``azimuth``, and the seen pixels.

    Rows are elevations, columns azimuths.
    """
    x, y, z = (np.asarray(points[k], dtype=np.float64) for k in "XYZ")
    a = (np.arctan2(y, x) - azimuth + math.pi) % (2 * math.pi) - math.pi
    near = np.abs(a) < HALF_WIDTH
    a, x, y, z = a[near], x[near], y[near], z[near]
    level = np.log(np.asarray(points["I"], dtype=np.float64)[near] + 0.02)
    rows = int(round((ELEVATION[1] - ELEVATION[0]) / PIXEL))
    cols = int(round(2 * HALF_WIDTH / PIXEL))
    i = np.floor((np.arctan2(z, np.hypot(x, y)) - ELEVATION[0])
                 / PIXEL).astype(np.int64)
    j = np.minimum(((a + HALF_WIDTH) / PIXEL).astype(np.int64), cols - 1)
    ok = (i >= 0) & (i < rows)
    cell = i[ok] * cols + j[ok]
    count = np.bincount(cell, minlength=rows * cols)
    mean = (np.bincount(cell, level[ok], rows * cols)
            / np.maximum(count, 1)).reshape(rows, cols)
    seen = (count > 0).reshape(rows, cols).astype(np.float64)
    if not seen.any():
        return mean, seen
    out = _detail(mean, seen, 0.8, 8.0)
    scale = max(1.4826 * float(np.median(np.abs(out[seen > 0]))), 0.01)
    return np.clip(out / scale, -4.0, 4.0) * seen, seen


def _row_elevations(rows):
    return ELEVATION[0] + (np.arange(rows) + 0.5) * PIXEL


# ---------------------------------------------------------------------------
# Coarse search: one roll for both strips
# ---------------------------------------------------------------------------

def _coarse_roll(strips):
    """Roll (rad) at which the strips match best, over a wide range.

    A roll shifts a row by ``roll * tan(elevation)`` in azimuth.  For every
    row the products of the two images are summed for all shifts; then the
    sums are collected along the shifts that each roll predicts.
    """
    lags = int(round(MAX_LAG / PIXEL))
    rolls = np.arange(-round(MAX_ROLL / 1e-3), round(MAX_ROLL / 1e-3) + 1) * 1e-3
    ups = np.arange(-4, 5)
    total = np.zeros((len(ups), len(rolls), 3))
    for sign, ((a, wa), (b, wb)) in zip((1.0, -1.0), strips):
        rows, n = a.shape[0], 512
        pick = np.arange(-lags, lags + 1)
        fa = [np.conj(np.fft.rfft(v, n, axis=1)) for v in (a, a * a, wa)]
        fb = [np.fft.rfft(v, n, axis=1) for v in (b, wb, b * b)]
        shift = (sign * rolls[:, None] * np.tan(_row_elevations(rows))) / PIXEL
        col = np.rint(shift).astype(np.int64) + lags
        ok = (col >= 0) & (col <= 2 * lags)
        col = np.where(ok, col, 0)
        row = np.broadcast_to(np.arange(rows), col.shape)
        for u, up in enumerate(ups):
            # late image moved down by sign*up pixels
            k = int(sign * up)
            for c in range(3):
                spectrum = fa[c] * np.roll(fb[c], -k, axis=0)
                if k > 0:
                    spectrum[-k:] = 0.0
                elif k < 0:
                    spectrum[:-k] = 0.0
                sums = np.fft.irfft(spectrum, n, axis=1)[:, pick]
                total[u, :, c] += (sums[row, col] * ok).sum(axis=1)
    score = total[..., 0] / np.sqrt(np.maximum(total[..., 1] * total[..., 2], 1.0))
    u, r = np.unravel_index(int(score.argmax()), score.shape)
    return float(rolls[r]), float(score[u, r])


# ---------------------------------------------------------------------------
# Fine measurement: tiles
# ---------------------------------------------------------------------------

def _correlation(a, wa, b, wb, max_up, max_side):
    """Normalised correlation of the common pixels for small shifts of b."""
    shape = [2 ** math.ceil(math.log2(n + m + 1))
             for n, m in zip(a.shape, (max_up, max_side))]
    fa, fa2, fwa = (np.conj(np.fft.rfft2(v, shape)) for v in (a, a * a, wa))
    fb, fb2, fwb = (np.fft.rfft2(v, shape) for v in (b, b * b, wb))

    def sums(p, q):
        return np.fft.irfft2(p * q, shape)
    n = np.maximum(sums(fwa, fwb), 1.0)
    sa, sb = sums(fa, fwb), sums(fwa, fb)
    cov = sums(fa, fb) - sa * sb / n
    var = ((sums(fa2, fwb) - sa * sa / n) * (sums(fwa, fb2) - sb * sb / n))
    out = cov / np.sqrt(np.maximum(var, 1e-6))
    out[n < 0.35 * max(min(wa.sum(), wb.sum()), 1.0)] = -1.0
    out = np.roll(out, (max_up, max_side), (0, 1))
    return out[:2 * max_up + 1, :2 * max_side + 1]


def _peak(c):
    """Highest correlation: row, column (with fractions), value, lead.

    ``lead`` is the distance to the best value elsewhere.  None at the border.
    """
    y, x = np.unravel_index(int(c.argmax()), c.shape)
    if not (0 < y < c.shape[0] - 1 and 0 < x < c.shape[1] - 1):
        return None

    def part(lo, mid, hi):
        return 0.5 * (lo - hi) / min(lo - 2.0 * mid + hi, -1e-9)
    dy, dx = (part(c[y - 1, x], c[y, x], c[y + 1, x]),
              part(c[y, x - 1], c[y, x], c[y, x + 1]))
    rest = c.copy()
    rest[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4] = -1.0
    return y + dy, x + dx, float(c[y, x]), float(c[y, x] - rest.max())


def _tiles(strips):
    """Shifts of the late pass, tile by tile.

    Columns: sign of the strip, elevation, sideways, up (rad), correlation.
    """
    out = []
    height = int(round(TILE[0] / PIXEL))
    half = int(round(TILE[1] / PIXEL))
    for sign, ((a, wa), (b, wb)) in zip((1.0, -1.0), strips):
        mid = a.shape[1] // 2
        cols = slice(mid - half, mid + half)
        for top in range(0, a.shape[0] - height + 1, height):
            part = (slice(top, top + height), cols)
            el = ELEVATION[0] + (top + height / 2) * PIXEL
            if math.cos(el) < 0.25 or (wa[part] * wb[part]).sum() < 150:
                continue
            peak = _peak(_correlation(a[part], wa[part], b[part], wb[part], 5, 8))
            if peak is None or peak[2] < 0.5 or peak[3] < 0.05:
                continue
            out.append((sign, el, (peak[1] - 8) * PIXEL * math.cos(el),
                        (peak[0] - 5) * PIXEL, peak[2]))
    return np.array(out, dtype=np.float64).reshape(-1, 5)


def _fit(tiles):
    """Robust fit of the five components (rad): values, errors, residuals."""
    sign, el, side, up = tiles[:, :4].T
    s, c, zero = np.sin(el), np.cos(el), np.zeros(len(el))
    design = np.vstack([np.stack([sign * s, sign, c, zero, zero], 1),
                        np.stack([zero, zero, zero, sign, sign * s], 1)])
    y = np.concatenate([side, up])
    weight = np.ones(len(y))
    x = np.zeros(5)
    for step in range(40):
        rest = y - design @ x
        # tiles are good to about 0.1 mrad at best
        scale = max(1.4826 * float(np.median(np.abs(rest))), 1e-4)
        if step:
            weight = 1.0 / (1.0 + (rest / (2.5 * scale)) ** 2) ** 2
        # A wide prior first: with the narrow one a real shift of several mrad
        # would look like noise and never be found.
        prior = 20.0 * PRIOR if step < 15 else PRIOR
        normal = (design.T @ (design * weight[:, None]) / scale ** 2
                  + np.diag([1e-3] + [1.0 / prior ** 2] * 4))
        x = np.linalg.solve(normal, design.T @ (weight * y) / scale ** 2)
    rest = y - design @ x
    error = np.sqrt(np.diag(np.linalg.inv(normal)))
    return x, error, np.hypot(*rest.reshape(2, -1))


def compare_strips(early, late, azimuth):
    """Compare two passes over the strips at ``azimuth`` and opposite.

    ``early`` and ``late`` are point dicts (``X, Y, Z, I``).  Returns the
    coarse roll (rad), its correlation, and the tiles as they are, without
    removing that roll.
    """
    strips = [(_strip_image(early, azimuth + k * math.pi),
               _strip_image(late, azimuth + k * math.pi)) for k in (0, 1)]
    roll, score = _coarse_roll(strips)
    return roll, score, _tiles(strips)


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def _payload_angles(payloads, encoder):
    """Head angle (rad) at the start of every payload and at the last end."""
    enc = raw._split_encoder(encoder)
    ticks = [int.from_bytes(p[0:5], "little") // 16 for p in payloads]
    if len(ticks) > 1:
        ticks.append(2 * ticks[-1] - ticks[-2])
    return np.interp(ticks, enc["c4"], enc["a4u"])


def tilted_calibration(calibration, tilt):
    """Copy of a calibration with the mirror unit tilted by ``tilt`` (rad).

    Mirror and mirror axis lean about the forward direction; the beam stays,
    so seen from the axis it leans the other way.
    """
    model = dict(calibration["mirror_model"])
    first, second = model["beam_direction"]
    model["beam_direction"] = [first, second - tilt]
    model["axis_angle"] = model["axis_angle"] + tilt
    return {**calibration, "mirror_model": model}


def check_alignment(payloads, encoder, grid, calibration):
    """Compare the two passes of a scan over the strips it sees twice.

    Parameters
    ----------
    payloads, encoder, grid
        Results of :func:`raw.type9_payloads`, :func:`raw.encoder_entries`
        and :func:`raw.scan_grid`.
    calibration : dict
        From :func:`scanner_calibration.default_calibration`, with a
        ``mirror_model``.

    Returns
    -------
    dict
        ``status``: ``"ok"``, ``"mismatch"`` or ``"unknown"`` (then
        ``reason`` says why).  If it could be measured: ``mismatch_mrad`` and
        ``uncertainty_mrad`` with the components of the module description,
        ``mirror_tilt_mrad`` and its uncertainty (the tilt that would explain
        the roll), ``tiles`` (number used), ``agree`` (share that follows the
        fit) and ``residual_mrad`` (their median distance from it).
    """
    def unknown(reason, **more):
        return {"status": "unknown", "reason": reason, **more}
    if not calibration.get("mirror_model"):
        return unknown("the capture does not hold the full mirror model")
    if len(payloads) < 3:
        return unknown("the scan is too short")
    angle = _payload_angles(payloads, encoder)
    turn = float(angle[-1] - angle[0])
    if turn < math.pi + MIN_OVERLAP:
        return unknown(f"the head turned {math.degrees(turn):.1f} degrees, "
                       "so too little of the scene was scanned twice")
    begin = int(np.searchsorted(angle, angle[0] + END_WIDTH)) + 1
    end = int(np.searchsorted(angle, angle[-1] - END_WIDTH)) - 1
    azimuth = float(angle[0]) + math.pi + (turn - math.pi) / 2.0

    def passes(cal):
        return [raw.decode_payloads(
            part, encoder, range_a=cal.get("range_a"),
            range_b=cal.get("range_b"), beta_c0=cal.get("beta_c0"),
            mirror_model=cal["mirror_model"], r_grid=grid["rows"],
            c_grid=grid["cols"], step=grid["step"])
            for part in (payloads[:begin], payloads[end:])]

    roll, score, tiles = compare_strips(*passes(calibration), azimuth)
    removed = 0.0
    if abs(roll) > 3e-3:
        # Too far for the tiles, and the rows of a tile move differently:
        # decode again with that roll taken out.
        removed = roll
        _, _, tiles = compare_strips(
            *passes(tilted_calibration(calibration, roll / 4.0)), azimuth)
    if len(tiles) < MIN_TILES:
        return unknown("no clear match in the strips that are scanned twice: "
                       "too little detail, or too much moved",
                       tiles=len(tiles))
    value, error, distance = _fit(tiles)
    value[0] += removed
    agree = float(np.mean(distance < 1.5e-3))
    error[0] = math.hypot(error[0], ROLL_SCATTER_MRAD * 1e-3)
    out = {
        "mismatch_mrad": {k: round(float(v) * 1e3, 2)
                          for k, v in zip(COMPONENTS, value)},
        "uncertainty_mrad": {k: round(float(v) * 1e3, 2)
                             for k, v in zip(COMPONENTS, error)},
        "mirror_tilt_mrad": round(float(value[0]) * 250.0, 2),
        "mirror_tilt_uncertainty_mrad": round(float(error[0]) * 250.0, 2),
        "tiles": len(tiles),
        "agree": round(agree, 2),
        "residual_mrad": round(float(np.median(distance)) * 1e3, 2),
    }
    if agree < MIN_AGREE:
        return unknown("the strips that are scanned twice match in too few "
                       "places; perhaps something moved", **out)
    if error[0] > 1.0e-3 * max(1.0, abs(value[0]) / 10e-3):
        return unknown("the strips that are scanned twice do not determine "
                       "the mismatch", **out)
    big = ((np.abs(value) > MISMATCH_LIMIT_MRAD * 1e-3)
           & (np.abs(value) > SIGNIFICANCE * error))
    return {"status": "mismatch" if big.any() else "ok", **out}


def alignment_warning(result):
    """One sentence for the user, or None if there is nothing to report."""
    if not result or result.get("status") != "mismatch":
        return None
    shift = result["mismatch_mrad"]
    roll = abs(shift["roll"])
    side = (roll + abs(shift["turn"])) * math.sqrt(0.5) + abs(shift["side"])
    up = abs(shift["up"]) + abs(shift["up_slope"]) * math.sqrt(0.5)
    far = math.hypot(side, up)
    text = ("the two halves of this scan do not match: 45 degrees below the "
            f"horizon the same surface is seen {far:.0f} mrad apart "
            f"({far * 0.5:.0f} cm at 5 m). ")
    if correction_problem(result) is None:
        return text + (
            "The scanner no longer matches its stored calibration (as if its "
            f"mirror were tilted by {abs(result['mirror_tilt_mrad']) / 17.4533:.2f}"
            " degrees), or it moved during the scan")
    return text + ("The scanner moved during the scan or no longer matches "
                   "its stored calibration")


# ---------------------------------------------------------------------------
# The correction
# ---------------------------------------------------------------------------

def correction_problem(result):
    """Why :func:`tilted_calibration` must not be applied, or None."""
    if not result or result.get("status") == "unknown":
        why = (result or {}).get("reason", "the check was not made")
        return f"the mismatch could not be measured: {why}"
    value, error = result["mismatch_mrad"], result["uncertainty_mrad"]
    roll = abs(value["roll"])
    if roll <= max(MISMATCH_LIMIT_MRAD, SIGNIFICANCE * error["roll"]):
        if result["status"] == "ok":
            return "the two halves agree"
        return "the mismatch is not the one a tilted mirror gives"
    for name in COMPONENTS[1:]:
        if abs(value[name]) > MISMATCH_LIMIT_MRAD:
            return ("the mismatch is not only the one a tilted mirror gives; "
                    "the scanner probably moved during the scan")
    return None


#: Below this tilt (mrad) photos cannot tell a tilted mirror from a movement:
#: on points that are right they ask for 0 with a scatter of 0.9 (largest 3.1).
PHOTO_MIN_TILT_MRAD = 6.0
#: Share of the tilt that the photos may still ask for.  It is near 0 if the
#: mirror is tilted and was 0.63 to 1.2 for a scanner that moved.
PHOTO_AGREE, PHOTO_DISAGREE = 0.4, 0.55


def _photo_detail(log_image, good):
    """Edge strength of a half-size image, without its slow changes."""
    flat = _detail(log_image, good.astype(np.float64), 1.0, 10.0)
    edge = np.hypot(*np.gradient(flat))
    if good.any():
        edge = np.minimum(edge, np.percentile(edge[good], 98))
    inner = _smooth(good.astype(np.float64), 1.0) > 0.98
    return np.where(inner, edge - _smooth(edge, 8.0), 0.0)


def _photo_tiles(points, photo, camera, bin_path, size=120, step=60, reach=20):
    """Azimuth, elevation and up shift (photo minus points, rad) per tile."""
    from . import colour
    planes = colour.decode_jpeg12(bin_path).astype(np.float32)
    height, width = planes.shape[1:]
    h, w = height // 2, width // 2
    gain = colour.vignette_gain(camera, width, height, per_channel=True)
    green = 0.5 * (planes[1] + planes[3]) * gain[:, :, 1]

    def half(image):
        return image[:2 * h, :2 * w].reshape(h, 2, w, 2).mean((1, 3))
    picture = _photo_detail(half(np.log(green + 20.0)),
                            half(planes.max(0) > 3900) < 0.3)
    xyz, level, distance = points
    pose, shift = colour.camera_pose(camera, photo["azimuth"])

    def project(p):
        return colour.project_points(p, pose, shift, camera["P"], width, height,
                                     distortion=camera.get("f4_distortion"))
    near = np.flatnonzero(xyz @ pose[2].astype(xyz.dtype) > 0.7 * distance)
    q = project(xyz[near])
    near, u, v = (k[q["inside"]] for k in (near, q["u"], q["v"]))
    r = distance[near]
    cell = (np.minimum((v / 2).astype(np.int64), h - 1) * w
            + np.minimum((u / 2).astype(np.int64), w - 1))
    first = np.full(h * w, np.inf)
    np.minimum.at(first, cell, r)
    front = r < first[cell] * 1.03 + 0.02
    near, cell = near[front], cell[front]
    count = np.bincount(cell, minlength=h * w)
    laser = (np.bincount(cell, level[near], h * w)
             / np.maximum(count, 1)).reshape(h, w)
    seen = (count > 0).reshape(h, w)
    sample = np.full(h * w, -1, dtype=np.int64)
    sample[cell] = near
    sample = sample.reshape(h, w)
    laser = _photo_detail(laser, seen)
    window = np.outer(np.hanning(size), np.hanning(size))
    out = []
    for top in range(0, h - size + 1, step):
        for left in range(0, w - size + 1, step):
            part = np.s_[top:top + size, left:left + size]
            if seen[part].mean() < 0.6:
                continue
            a, b = laser[part] * window, picture[part] * window
            norm = math.sqrt(float((a * a).sum() * (b * b).sum()))
            if norm <= 0:
                continue
            c = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)),
                              (size, size)) / norm
            peak = _peak(np.roll(c, (reach, reach), (0, 1))
                         [:2 * reach + 1, :2 * reach + 1])
            if peak is None or peak[2] < 0.28 or peak[3] < 0.06:
                continue
            mid = sample[top + size // 2 - 3:top + size // 2 + 4,
                         left + size // 2 - 3:left + size // 2 + 4]
            mid = mid[mid >= 0]
            if not len(mid):
                continue
            p = xyz[mid[len(mid) // 2]].astype(np.float64)
            dist = float(np.linalg.norm(p))
            az, el = math.atan2(p[1], p[0]), math.asin(p[2] / dist)
            side = np.array([-math.sin(az), math.cos(az), 0.0])
            up = np.array([-math.sin(el) * math.cos(az),
                           -math.sin(el) * math.sin(az), math.cos(el)])
            q = project(np.stack([p, p + 1e-3 * dist * side,
                                  p + 1e-3 * dist * up]))
            jac = np.array([q["u"][1:] - q["u"][0],
                            q["v"][1:] - q["v"][0]]) / 1e-3
            move = np.linalg.solve(jac, [2.0 * (peak[1] - reach),
                                         2.0 * (peak[0] - reach)])
            out.append((az, el, move[1]))
    return out


def _tilt_left(tiles, start, turn):
    """Tilt (rad) that the photo tiles still ask for.

    A lean of the whole scanner between photos and scan is allowed for, and
    so is a movement during the scan, at once or steadily, at whatever moment
    fits best.  Without that, a scanner that tips half way through the
    scan can pass for a tilted mirror.
    """
    az, el, up = np.array(tiles).T
    # When each direction was scanned, 0 to 1.  Ahead of the head and behind
    # it at the same moment, hence modulo half a turn.
    moment = np.mod(az - start, math.pi) / turn
    lean = np.stack([np.sin(az), -np.cos(az)], axis=1)
    best = None
    for late in [None, moment] + [moment > k / 10.0 for k in range(1, 10)]:
        design = np.column_stack([-np.cos(el), lean])
        if late is not None:
            design = np.column_stack([design, lean * late[:, None]])
        weight = np.ones(len(up))
        for _ in range(30):
            normal = (design.T @ (design * weight[:, None])
                      + 1e-6 * np.eye(design.shape[1]))
            x = np.linalg.solve(normal, design.T @ (weight * up))
            rest = up - design @ x
            scale = max(1.4826 * float(np.median(np.abs(rest))), 1e-4)
            weight = 1.0 / (1.0 + (rest / (2.5 * scale)) ** 2) ** 2
        cost = float(np.minimum(np.abs(rest), 8e-3).mean())
        if late is None:
            cost *= 0.9            # a movement must be worth assuming
        if best is None or cost < best[0]:
            best = cost, float(x[0])
    return best[1]


def photo_check(points, tilt, raw_dir, seq, head, *, items=None,
                max_photos=10):
    """Do the photos agree with points corrected by ``tilt`` (rad)?

    The photos are not used to find the tilt.  If the mirror is what tilted,
    the corrected points lie on the photos.  If the scanner moved instead,
    the correction has pushed the points of both halves up or down against
    the photos by ``tilt * cos(elevation)``.  ``head`` is the head angle of
    the first shot and how far the head turned (rad).

    Returns a dict with ``status``: ``"confirmed"``, ``"contradicted"`` or
    ``"undecided"`` (with ``reason``), ``left_mrad`` (tilt still wanted by the
    photos: 0 if the correction is right, ``-tilt`` if it should not have been
    made) and ``tiles``.
    """
    from . import colour
    if abs(tilt) * 1e3 < PHOTO_MIN_TILT_MRAD:
        return {"status": "undecided",
                "reason": "the tilt is too small to be seen in the photos"}
    raw_dir = os.fspath(raw_dir)
    if items is None:
        items = colour.inventory_raw(raw_dir)
    photos = []
    for photo, entries in colour.photo_batches(
            [d for d in items if d.get("sequence") == seq]):
        path = os.path.join(raw_dir, f"dataentry_{entries[0]['entry_id']}.bin")
        if os.path.exists(path):
            photos.append((photo, path))
    proto = os.path.join(raw_dir, f"datasequence_{seq}.proto")
    if not photos or not os.path.exists(proto):
        return {"status": "undecided", "reason": "no photos"}
    if len(photos) > max_photos:
        pick = np.linspace(0, len(photos) - 1, max_photos).round().astype(int)
        photos = [photos[i] for i in pick]
    cameras = colour.parse_datasequence_proto(proto)["cameras"]
    xyz = np.stack([points[k] for k in "XYZ"], axis=1).astype(np.float32)
    level = np.log(np.asarray(points["I"], dtype=np.float64) + 0.02)
    distance = np.sqrt((xyz * xyz).sum(axis=1))
    tiles = []
    for photo, path in photos:
        try:
            tiles += _photo_tiles((xyz, level, distance), photo,
                                  cameras[photo["cam_id"]], path)
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            return {"status": "undecided",
                    "reason": f"the photos could not be read ({exc})"}
    if len(tiles) < 20:
        return {"status": "undecided", "tiles": len(tiles),
                "reason": "too few details in common with the photos"}
    left = _tilt_left(tiles, *head)
    out = {"left_mrad": round(left * 1e3, 2), "tiles": len(tiles),
           "photos": len(photos)}
    share = abs(left / tilt)
    if share < PHOTO_AGREE:
        return {"status": "confirmed", **out}
    if share > PHOTO_DISAGREE:
        return {"status": "contradicted", **out}
    return {"status": "undecided", **out,
            "reason": "the photos fit a tilted mirror only in part"}


# ---------------------------------------------------------------------------
# For the converter
# ---------------------------------------------------------------------------

def decode_aligned(decode, payloads, encoder, grid, calibration, *,
                   stored_model=None, correct=False, raw_dir=None, seq=None):
    """Check a scan and decode it, corrected for a tilted mirror if asked.

    ``decode(calibration)`` returns the points.  ``stored_model`` is the
    mirror model for the check when the calibration has none (single-offset
    geometry).  Returns ``(points, report, warnings)``; the report is the
    result of :func:`check_alignment` and, with ``correct``, a
    ``"correction"`` entry.
    """
    checked = calibration
    if not calibration.get("mirror_model") and stored_model:
        checked = {**calibration, "mirror_model": stored_model}
    try:
        report = check_alignment(payloads, encoder, grid, checked)
    except Exception as exc:    # a diagnosis must not stop the conversion
        report = {"status": "unknown",
                  "reason": f"{type(exc).__name__}: {exc}"}
    found = alignment_warning(report)
    if not correct:
        if found and correction_problem(report) is None:
            found += ". The option correct_alignment estimates and removes this"
        return decode(calibration), report, [found] if found else []

    problem = correction_problem(report)
    if problem is None and checked is not calibration:
        problem = "the correction needs the mirror-model geometry"
    if problem:
        report["correction"] = {"applied": False, "reason": problem}
        notes = [found] if found else []
        if report["status"] != "ok":
            notes.append(f"alignment not corrected: {problem}")
        return decode(calibration), report, notes

    tilt = report["mirror_tilt_mrad"] * 1e-3
    points = decode(tilted_calibration(calibration, tilt))
    photos = {"status": "undecided", "reason": "no photos"}
    if raw_dir is not None and seq is not None:
        angle = _payload_angles(payloads, encoder)
        photos = photo_check(points, tilt, raw_dir, seq,
                             (float(angle[0]), float(angle[-1] - angle[0])))
    report["correction"] = {"applied": photos["status"] != "contradicted",
                            "mirror_tilt_mrad": report["mirror_tilt_mrad"],
                            "photos": photos}
    if photos["status"] == "contradicted":
        report["correction"]["reason"] = (
            "the photos do not fit a tilted mirror; the scanner probably "
            "moved during the scan")
        return decode(calibration), report, [
            found, "alignment not corrected: " + report["correction"]["reason"]]
    note = ("the two halves of this scan did not match; the points were "
            "corrected for a mirror tilt of "
            f"{abs(tilt) * 1e3:.1f} +- "
            f"{report['mirror_tilt_uncertainty_mrad']:.1f} mrad "
            f"({math.degrees(abs(tilt)):.2f} degrees) estimated from the scan")
    if photos["status"] == "confirmed":
        note += "; the photos confirm it"
    else:
        note += (f"; not confirmed by photos ({photos['reason']}), so it is "
                 "wrong if the scanner moved during the scan")
    return points, report, [note]
