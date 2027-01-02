"""Optional range smoothing (blk360tool.range_smoothing).

The synthetic tests need nothing.  One test compares with an export of other
software that smooths ranges; it runs when ``BLK360TOOL_SMOOTHED_EXPORT``
names the scan and the export (``dataentry_<scan>.bin`` and ``.e57``, separated
like PATH) and pye57 is installed.
"""
import math
import os

import numpy as np
import pytest

import blk360tool as b
from blk360tool import cli, pipeline, raw
from blk360tool import range_smoothing as rs
from blk360tool import sequence as sq
from test_scanner_calibration import SCENE_U, _capture, _inputs

TWO_PI = 2 * math.pi


def _scan(turns=14, per_turn=60, seed=0):
    """Mirror angles of turns with slightly unequal numbers of shots."""
    rng = np.random.default_rng(seed)
    beta = np.sort(np.concatenate([
        rs.TURN_START + TWO_PI * (t + (np.arange(k) + 0.5) / k)
        for t, k in enumerate(per_turn + rng.integers(-3, 4, turns))]))
    return rng, beta


def _by_the_book(ranges, signal, beta, valid):
    """The rule of the module description, one shot after the other."""
    turn = np.floor((beta - rs.TURN_START) / TWO_PI).astype(int)
    first = {t: np.flatnonzero(turn == t)[0] for t in set(turn)}
    out = ranges.copy()
    for i in np.flatnonzero(valid):
        s = [mm for lowest, mm in rs.NOISE_MM if signal[i] >= lowest][-1]
        width = max(0.205 * s - 0.33, 2 * abs(math.sin(beta[i])))
        reach = math.ceil(2 * width)
        top = bottom = 0.0
        for dt in range(-reach, reach + 1):
            for dr in range(-reach, reach + 1):
                if turn[i] + dt not in first:
                    continue
                j = first[turn[i] + dt] + i - first[turn[i]] + dr
                if not 0 <= j < len(ranges) or not valid[j]:
                    continue
                d = ranges[j] - ranges[i]
                w = math.exp(-(dt ** 2 + dr ** 2) / (2 * width ** 2)
                             - d ** 2 / (2 * (0.003 * s) ** 2))
                top, bottom = top + w * ranges[j], bottom + w
        out[i] = top / bottom
    return out


def test_smoothing_follows_the_description():
    rng, beta = _scan()
    n = len(beta)
    ranges = 2 + 0.3 * (np.arange(n) % 60 > 30) + rng.normal(0, 0.008, n)
    signal, valid = rng.integers(0, 256, n), rng.random(n) > 0.2
    signal[::3] %= 40
    got = rs.smooth_ranges(ranges, signal, beta, valid)
    assert np.abs(got - _by_the_book(ranges, signal, beta, valid)).max() < 1e-7
    assert np.array_equal(got[~valid], ranges[~valid])
    ranges[~valid] = np.nan                  # what is not valid has no say
    again = rs.smooth_ranges(ranges, signal, beta, valid)
    assert np.array_equal(again[valid], got[valid])


def test_smoothing_lowers_noise_and_keeps_edges():
    rng, beta = _scan(40, 200)
    turn = np.floor((beta - rs.TURN_START) / TWO_PI).astype(int)
    true = np.where(turn < 20, 2.0, 2.1)
    ranges = true + rng.normal(0, 0.007, len(beta))
    got = rs.smooth_ranges(ranges, np.full(len(beta), 50), beta,
                           np.ones(len(beta), bool))
    assert np.std(got - true) < 0.35 * np.std(ranges - true)
    edge = (turn == 19) | (turn == 20)
    assert np.abs(got - true)[edge].max() < 0.02
    assert abs(np.mean((got - true)[turn == 19])) < 0.0005


def test_shot_without_neighbours_stays():
    _, beta = _scan()
    valid = np.zeros(len(beta), bool)
    valid[200] = True
    ranges = np.full(len(beta), 3.25)
    got = rs.smooth_ranges(ranges, np.full(len(beta), 9), beta, valid)
    assert np.array_equal(got, ranges)
    assert np.array_equal(rs.smooth_ranges(ranges, ranges, beta, valid & 0),
                          ranges)


def test_blocks_do_not_matter(monkeypatch):
    rng, beta = _scan()
    args = (2 + rng.normal(0, 0.01, len(beta)),
            rng.integers(7, 200, len(beta)), beta, rng.random(len(beta)) > 0.1)
    whole = rs.smooth_ranges(*args)
    monkeypatch.setattr(rs, "_BLOCK", 100)
    assert np.array_equal(rs.smooth_ranges(*args), whole)


def test_bins_hold_equal_counts_and_share_ties():
    x, y = rs._bins(np.array([3, 1, 2, 2, 5, 9]), np.arange(6.0), 3)
    assert x == pytest.approx([1.5, 2.5, 7]) and y == pytest.approx(
        [(1 + 2.5) / 2, (2.5 + 0) / 2, 4.5])


def _path(pts):
    return np.sqrt(sum(pts[k].astype(float) ** 2 for k in "XYZ"))


def test_signal_term_takes_the_base_at_the_same_signal(tmp_path):
    """Equal dependence on signal at base and scene: none is left."""
    path = _capture(tmp_path, per_signal=3)
    pays, enc = _inputs(path)[1:3]
    cal, _ = b.calibrate_scan(path)
    shift, info = b.range_shifts(pays, enc, cal, smoothing=False)
    assert info == {"smoothing": False, "signal_term": True, "warnings": []}
    spread = []
    for change in (None, shift):
        p = raw.decode_payloads(pays, enc, range_b=cal["range_b"],
                                mirror_model=cal["mirror_model"],
                                range_shift=change, return_model=True)
        k = ((p["S"] >= 53) & (p["S"] <= 86) & (p["mode"] == 1)
             & (p["parity"] == 0) & (p["U"] > SCENE_U - 1))
        assert k.sum() > 1000
        # Same height, so the beam offset does not matter.
        k &= np.abs(p["Z"] / _path(p)) < 0.02
        spread.append(np.ptp(_path(p)[k]))
    assert spread[0] > 90 * raw.RANGE_A and spread[1] < 6 * raw.RANGE_A


def test_base_reading_needs_samples():
    _, beta = _scan(6, 200)
    n = len(beta)
    got = rs.signal_base_reading(np.full(n, 96000), np.full(n, 60),
                                 np.ones(n, int), beta, np.ones(n, bool))
    assert np.isnan(got).all()


def test_same_at_all_entry_points(tmp_path):
    """Off by default, but on in ``convert_sequence``."""
    path = _capture(tmp_path, per_signal=3)
    plain, report = b.convert_raw_capture(path)
    assert "ranges" not in report
    off, _ = b.convert_raw_capture(path, range_smoothing=False,
                                   signal_ranges=False)
    assert all(np.array_equal(plain[k], off[k]) for k in plain)
    got, report = b.convert_raw_capture(path, range_smoothing=True)
    assert report["ranges"] == {"smoothing": True, "signal_term": True}
    assert report.get("warnings") is None
    for k in ("row", "col", "I"):
        assert np.array_equal(got[k], plain[k])
    d = _path(got) - _path(plain)
    assert 1e-4 < np.median(np.abs(d)) < 0.05
    direct = b.decode_from_raw(path, range_smoothing=True)
    cap = sq.convert_sequence(str(tmp_path), 3, colour=False, preset="none")
    measured = sq.convert_sequence(str(tmp_path), 3, colour=False,
                                   preset="none", range_smoothing=False)
    for k in "XYZ":
        assert np.array_equal(direct[k], got[k])
        assert np.array_equal(cap.points[k], got[k])
        assert np.array_equal(measured.points[k], plain[k])
    alone, report = b.convert_raw_capture(path, range_smoothing=True,
                                          signal_ranges=False)
    assert report["ranges"] == {"smoothing": True, "signal_term": False}
    assert not np.array_equal(alone["X"], got["X"])
    _, report = b.convert_raw_capture(path, signal_ranges=True)
    assert report["ranges"] == {"smoothing": False, "signal_term": True}


def test_single_offset_smooths_without_signal_term(tmp_path):
    path = _capture(tmp_path)
    plain, _ = b.convert_raw_capture(path, geometry="single_offset")
    got, report = b.convert_raw_capture(path, geometry="single_offset",
                                        range_smoothing=True)
    assert report["ranges"] == {"smoothing": True, "signal_term": False}
    assert report.get("warnings") is None
    assert not np.array_equal(got["X"], plain["X"])
    _, report = b.convert_raw_capture(path, geometry="single_offset",
                                      range_smoothing=True,
                                      signal_ranges=True)
    assert any("signal term" in w for w in report["warnings"])


def test_few_base_samples_keep_the_ordinary_offset(tmp_path):
    """All signals are 30: modes 0 and 2 have nothing above their limits."""
    path = _capture(tmp_path)
    plain, _ = b.convert_raw_capture(path)
    got, report = b.convert_raw_capture(path, signal_ranges=True)
    assert any("too few samples" in w for w in report["warnings"])
    assert np.abs(_path(got) - _path(plain)).max() < 0.002


def test_workers_give_the_same_points(tmp_path):
    path = _capture(tmp_path, per_signal=3)
    pays, enc = _inputs(path)[1:3]
    cal, _ = b.calibrate_scan(path)
    shift, _ = b.range_shifts(pays, enc, cal)
    kw = {"range_b": cal["range_b"], "mirror_model": cal["mirror_model"],
          "range_shift": shift}
    one = b.decode_payloads(pays, enc, **kw)
    two = b.decode_payloads(pays, enc, workers=2, **kw)
    assert all(np.array_equal(one[k], two[k]) for k in "XYZ")
    with pytest.raises(ValueError, match="one array per payload"):
        b.decode_payloads(pays, enc, **{**kw, "range_shift": shift[:-1]})


@pytest.mark.parametrize("flags,want", [
    ([], (False, None)), (["--range-smoothing"], (True, None)),
    (["--range-smoothing", "--no-signal-ranges"], (True, False)),
    (["--signal-ranges"], (False, True))])
def test_command_line(tmp_path, monkeypatch, flags, want):
    path, seen = _capture(tmp_path), {}
    monkeypatch.setattr(pipeline, "convert_raw_to_e57",
                        lambda *a, **kw: seen.update(kw) or {})
    cli.main(["convert", path, "--raw-dir", str(tmp_path), "--no-colour",
              "--no-auto-calibrate", "--out", str(tmp_path / "o.e57"), *flags])
    assert (seen["range_smoothing"], seen["signal_ranges"]) == want


# -- real data ----------------------------------------------------------------

EXPORT = os.environ.get("BLK360TOOL_SMOOTHED_EXPORT", "").split(os.pathsep)


@pytest.mark.skipif(len(EXPORT) != 2, reason="set BLK360TOOL_SMOOTHED_EXPORT "
                    "to a scan and a smoothed export of it")
def test_against_a_smoothed_export():
    pye57 = pytest.importorskip("pye57")
    data = pye57.E57(EXPORT[1]).read_scan_raw(0)
    use = data["sphericalInvalidState"] == 0
    r, az, el = (data[f"spherical{k}"][use].astype(float)
                 for k in ("Range", "Azimuth", "Elevation"))
    az += math.pi                   # the export is turned by half a turn

    def cells(az, el):
        """Points alone in cells of 50 microradians."""
        key = (np.floor(np.mod(az, TWO_PI) / 5e-5).astype(np.int64) * 10 ** 5
               + np.floor((el + 2) / 5e-5).astype(np.int64))
        u, i, n = np.unique(key, return_index=True, return_counts=True)
        return u[n == 1], i[n == 1]

    theirs = cells(az, el)
    spread = []
    for smooth in (False, True):
        p = b.decode_from_raw(EXPORT[0], range_smoothing=smooth)
        x, y, z = (p[k].astype(float) for k in "XYZ")
        mine = np.sqrt(x * x + y * y + z * z)
        ours = cells(np.arctan2(y, x), np.arcsin(z / mine))
        _, i, j = np.intersect1d(ours[0], theirs[0], return_indices=True)
        assert len(i) > 2e6
        spread.append(np.median(np.abs(mine[ours[1][i]] - r[theirs[1][j]])))
    assert spread[0] > 0.003 and spread[1] < 0.00012
