"""Calibration from the capture itself (blk360tool.scanner_calibration).

The synthetic capture is built from known values.  Tests on real data run when
``BLK360TOOL_SCANNER_CAL_DATA`` names one or more folders (separated like
PATH) with ``dataentry_<scan>.bin`` files and their ``.proto`` side files;
``<folder>/../target/blk360_seqNNN_scanM.e57`` is used as reference if present.
"""
import glob
import math
import os
import re
import struct

import numpy as np
import pytest

import blk360tool as b
from blk360tool import raw
from blk360tool import scanner_calibration as sc

TWO_PI = 2 * math.pi
SPEED = TWO_PI / 3_330_432          # rad per encoder tick
ZERO, DELAY = 1.25, 230_825
DIST = (0.0300, 0.0375)
STEP = ((0.0, 0.011, 0.007), (0.0, 0.019, 0.018))
BASE_U = np.array([96500, 96530, 96420, 96440, 96390, 96410])
SCENE_U = 110_000
SHOT_DELAY = 230_700
ANGLES = (math.pi + 1e-3, 2e-3, math.pi / 4 - 5e-4, math.pi / 2 + 3e-3)
OFFSET = (0.006, 0.007)                 # beam from mirror axis: forward, up
TABLE_X = (0.0, 1.0, 2.0, 3.0, 4.0)
TABLE_Y = ((0.01, -0.01, 0.0, 0.005, 0.01), (0.0, 0.008, -0.004, 0.0, 0.0))


# -- synthetic capture ------------------------------------------------------

def _varint(v):
    out = bytearray()
    while v > 0x7F:
        out.append(v & 0x7F | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _blob(field, data):
    return _varint(field << 3 | 2) + _varint(len(data)) + data


def _f32(field, *values):
    return _blob(field, struct.pack(f"<{len(values)}f", *values))


def _constants(zero=ZERO, delay=DELAY, model=True):
    def channel(field, parity):
        out = (_varint(2 << 3 | 5) + struct.pack("<f", DIST[parity])
               + _f32(3, *STEP[parity]))
        if model:
            out += _f32(4, *TABLE_X) + _f32(5, *TABLE_Y[parity])
        return _blob(field, out)
    angles = b"".join(_f32(k + 1, a, 0.0) for k, a in enumerate(ANGLES))
    out = (_blob(1, (angles if model else b"") + _f32(5, zero, 0.0))
           + _blob(2, channel(11, 0) + channel(12, 1)))
    clock = _varint(3 << 3) + _varint(delay)
    if model:
        out += _blob(3, _f32(2, OFFSET[0], 0.0) + _f32(3, OFFSET[1], 0.0))
        clock += _varint(5 << 3) + _varint(SHOT_DELAY)
    return _blob(1, out + _blob(5, clock))


def _record(rec_type, payload):
    return bytes([rec_type, 8, 1, 1]) + struct.pack("<I", len(payload)) + payload


def _expected_c0(speed=SPEED, zero=ZERO, delay=DELAY):
    return (speed * delay - zero) % TWO_PI


def _payload(t0, step, n, c0, speed, theta0, modes, per_signal=0):
    """One type-9 payload of absolute tokens; the base fills beta -2..-1.5.

    With ``per_signal`` the signal strength runs from 50 to 89 and every step
    of it adds that many range ticks, on the base and in the scene.
    """
    slot = np.arange(n + 2)
    t = t0 + slot * step
    beta = np.mod(theta0 + speed * t - c0 + 2.0, TWO_PI) - 2.0
    mode = np.asarray(modes)[(slot // 2) % len(modes)]
    group = 2 * mode + (slot & 1)
    noise = np.where((slot // (2 * len(modes))) & 1, 9, -9)
    u = np.where(beta < -1.5, BASE_U[group] + noise, SCENE_U)
    s = np.full(n + 2, 30)
    if per_signal:
        s = 50 + (t0 // step + slot) // 12 * 7 % 40
        u = u + per_signal * (s - 50)
    head = ((int(u[0]) << 8 | int(s[0]))
            | int(mode[1]) << 37 | (int(u[1]) << 8 | int(s[1])) << 41
            | ((t0 + step) & 0xFFF) << 68)
    hdr = ((t0 * 16).to_bytes(5, "little") + b"\0"
           + bytes([int(mode[0]) << 5]) + head.to_bytes(10, "little"))
    v = (0x10 | mode[2:].astype(np.int64) << 5 | s[2:].astype(np.int64) << 8
         | u[2:].astype(np.int64) << 16)
    tokens = v.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :5]
    return hdr + tokens.tobytes()


def _capture(folder, *, speed=SPEED, zero=ZERO, constants=True, theta0=0.4,
             modes=(0, 1, 2), scan=7, seq=3, in_sequence=False,
             shift=0.0, model=True, per_signal=0):
    """Write a capture; ``shift`` turns encoder zero and stored zero together."""
    folder.mkdir(parents=True, exist_ok=True)
    c0 = _expected_c0(speed, zero - shift)
    step, n, count = 300, 8190, 20
    total = (n + 2) * step * count
    ticks = np.arange(0, total + 2 * 57_600, 57_600)
    fast = np.mod(theta0 + shift + speed * ticks, TWO_PI)
    blob = _record(6, struct.pack("<II", 1, 2))
    if constants:
        blob += _record(7, _constants(zero - shift, model=model))
    for i in range(0, len(ticks) - 1, 8):
        blob += _record(2, b"".join(
            struct.pack("<fII", a, t, 0)
            for a, t in zip(fast[i:i + 8], ticks[i:i + 8].tolist())))
    for t in (0, int(ticks[-1])):
        blob += _record(4, struct.pack("<fII", 0.1 + t * 1e-9, t, 0))
    for k in range(count):
        blob += _record(9, _payload(k * (n + 2) * step, step, n, c0, speed,
                                    theta0 + shift, modes, per_signal))
    path = folder / f"dataentry_{scan}.bin"
    path.write_bytes(blob)
    (folder / f"dataentry_{scan}.proto").write_bytes(
        b"".join(_varint(f << 3) + _varint(v) for f, v in
                 ((1, 2), (2, 1), (3, scan), (4, seq), (5, 1_700_000_000),
                  (6, len(blob)))))
    if in_sequence:
        (folder / f"datasequence_{seq}.proto").write_bytes(
            _varint(1 << 3) + _varint(seq) + _blob(14, _constants(zero)))
    return str(path)


def _true_offsets():
    return np.array([
        DIST[g & 1] - raw.RANGE_A * (BASE_U[g] + 2048 * STEP[g & 1][g >> 1])
        for g in range(6)])


def _inputs(path):
    return (path, raw.type9_payloads(path), raw.encoder_entries(path),
            raw.scan_grid(path[:-4] + ".proto"))


def _angle_error(a, c):
    return abs((a - c + math.pi) % TWO_PI - math.pi)


# -- synthetic tests ---------------------------------------------------------

def test_recovers_mirror_zero_and_offsets(tmp_path):
    cal, notes = sc.default_calibration(*_inputs(_capture(tmp_path)))
    assert notes == [] and cal["geometry"] == "mirror_model"
    assert (cal["beta_c0_method"], cal["range_b_method"]) == ("stored", "stored")
    assert cal["method"] == "stored_constants"
    assert _angle_error(cal["beta_c0"], _expected_c0()) < 1e-6
    assert _angle_error(raw.BETA_C0 - cal["delta_beta"], cal["beta_c0"]) < 1e-12
    # Distances are stored as float32; the base reading averages to whole ticks
    # up to the odd sample at the ends of the alternating +-9 tick pattern.
    assert np.abs(np.array(cal["range_b"]) - _true_offsets()).max() < 2e-5


@pytest.mark.parametrize("speed,zero", [(SPEED * 1.001, ZERO),
                                        (SPEED, -2.9), (SPEED, 3.0)])
def test_mirror_zero_follows_speed_and_stored_angle(tmp_path, speed, zero):
    path = _capture(tmp_path, speed=speed, zero=zero)
    cal, _ = sc.default_calibration(*_inputs(path))
    assert 0 <= cal["beta_c0"] < TWO_PI
    assert _angle_error(cal["beta_c0"], _expected_c0(speed, zero)) < 1e-6
    assert np.abs(np.array(cal["range_b"]) - _true_offsets()).max() < 2e-5


def test_given_values_are_kept(tmp_path):
    inputs = _inputs(_capture(tmp_path))
    given = {"beta_c0": 1.5, "range_b": [1, 2, 3, 4, 5, 6], "method": "mine"}
    cal, notes = sc.default_calibration(*inputs, calibration=given)
    assert notes == [] and cal["method"] == "mine"
    assert cal["beta_c0"] == 1.5 and cal["range_b"] == [1, 2, 3, 4, 5, 6]
    assert cal["beta_c0_method"] == cal["range_b_method"] == "given"
    # A given offset belongs to the geometry it was fitted for.
    assert cal["geometry"] == "single_offset" and "mirror_model" not in cal
    assert set(given) == {"beta_c0", "range_b", "method"}     # not modified

    cal, _ = sc.default_calibration(
        *inputs, calibration={"range_b": [1, 2, 3, 4, 5, 6]})
    assert cal["range_b_method"] == "given" and cal["beta_c0_method"] == "stored"
    assert _angle_error(cal["beta_c0"], _expected_c0()) < 1e-6


def test_constants_from_sequence_file(tmp_path):
    path = _capture(tmp_path, constants=False, in_sequence=True)
    assert sc.read_stored_constants(path) is None
    proto = sc.find_sequence_proto(path)
    assert sc.read_stored_constants(path, proto)["source"] == "sequence"
    cal, notes = sc.default_calibration(*_inputs(path), sequence_proto=proto)
    assert notes == [] and cal["method"] == "stored_constants"
    assert _angle_error(cal["beta_c0"], _expected_c0()) < 1e-6


def test_missing_constants_fall_back_with_warnings(tmp_path):
    path = _capture(tmp_path, constants=False)
    cal, notes = sc.default_calibration(*_inputs(path))
    assert cal["beta_c0"] == raw.BETA_C0
    assert cal["range_b"] == raw.RANGE_B.tolist()
    assert cal["beta_c0_method"] == cal["range_b_method"] == "legacy_constant"
    assert cal["method"] == "legacy_constants"
    assert any("cones" in n for n in notes)
    assert any("range offsets unknown" in n for n in notes)
    _, report = b.convert_raw_capture(path)
    assert report["calibration"]["beta_c0_method"] == "legacy_constant"
    assert any("cones" in w for w in report["warnings"])


@pytest.mark.parametrize("damage", [b"", b"\x0a\x03abc", b"\xff" * 40])
def test_damaged_constants_do_not_crash(tmp_path, damage):
    path = _capture(tmp_path, constants=False)
    data = open(path, "rb").read()
    with open(path, "wb") as f:
        f.write(_record(7, damage) + data)
    assert sc.read_stored_constants(path) is None
    assert sc.default_calibration(*_inputs(path))[1]


def test_unseen_gain_mode_is_estimated_from_the_others(tmp_path):
    cal, notes = sc.default_calibration(
        *_inputs(_capture(tmp_path, modes=(0, 1))))
    assert cal["range_b_method"] == "stored_partial"
    assert len(notes) == 1 and "groups 4, 5" in notes[0]
    off, true = np.array(cal["range_b"]), _true_offsets()
    assert np.abs(off[:4] - true[:4]).max() < 2e-5
    shift = np.mean(off[:4] - raw.RANGE_B[:4])
    assert off[4:] == pytest.approx(raw.RANGE_B[4:] + shift)


def test_field_of_view_uses_the_scan_mirror_zero(tmp_path):
    """Turning encoder zero and stored zero together changes nothing."""
    counts, xyz = [], []
    for k, shift in enumerate((0.0, 2.2)):
        pts, report = b.convert_raw_capture(
            _capture(tmp_path / str(k), shift=shift), geometry="single_offset")
        assert report.get("warnings") is None
        counts.append(len(pts["X"]))
        P = np.stack([pts["X"], pts["Y"], pts["Z"]], axis=1)
        r = np.linalg.norm(P.astype(float), axis=1)
        assert (P[:, 2] / r).min() >= raw.FOV_SIN_MIN - 1e-6
        assert (P[:, 2] / r).min() < raw.FOV_SIN_MIN + 0.01
        xyz.append(P)
    assert counts[0] > 1000 and abs(counts[0] - counts[1]) <= counts[0] * 0.001
    m = min(counts)
    assert np.abs(np.sort(xyz[0][:, 2])[:m]
                  - np.sort(xyz[1][:, 2])[:m]).max() < 0.02


def test_all_entry_points_use_the_scan_calibration(tmp_path, monkeypatch):
    path = _capture(tmp_path)
    cal, notes = b.calibrate_scan(path)
    assert notes == []
    payloads, enc = raw.type9_payloads(path), raw.encoder_entries(path)
    grid = raw.scan_grid(path[:-4] + ".proto")
    want = b.decode_payloads(payloads, enc, range_b=cal["range_b"],
                             mirror_model=cal["mirror_model"],
                             r_grid=grid["rows"])
    conv, report = b.convert_raw_capture(path)
    direct = b.decode_from_raw(path)
    for got in (conv, direct):
        for k in ("X", "Y", "Z"):
            assert np.array_equal(got[k], want[k]), k
    assert report["calibration_method"] == "stored_constants"
    assert report["calibration"]["beta_c0"] == cal["beta_c0"]
    assert report["calibration"]["geometry"] == "mirror_model"
    grid_a, cached = b.load_or_build_depth_grid_from_raw(
        str(tmp_path), 3, 7, width=64, cache_dir=str(tmp_path / "cache"))
    xyz = np.stack([want[k] for k in "XYZ"], axis=1).astype(float)
    grid_b = b.build_panorama_depth_grid(xyz, width=64)
    assert np.allclose(grid_a, grid_b)
    # The grid is stored, with nothing left behind, and read back.
    assert [p.name for p in (tmp_path / "cache").iterdir()] == [os.path.basename(cached)]
    monkeypatch.setattr(raw, "decode_payloads", None)
    grid_c, _ = b.load_or_build_depth_grid_from_raw(
        str(tmp_path), 3, 7, width=64, cache_dir=str(tmp_path / "cache"))
    assert np.array_equal(grid_a, grid_c)


def test_auto_calibration_without_target(tmp_path, monkeypatch):
    monkeypatch.setenv("BLK360TOOL_CACHE_DIR", str(tmp_path / "cache"))
    _capture(tmp_path / "raw")
    fit = b.auto_fit_calibration(str(tmp_path / "raw"), seq=3, scan=7,
                                 target_dir=str(tmp_path / "none"))
    assert fit["method"] == "stored_constants" and "warnings" not in fit
    assert _angle_error(fit["beta_c0"], _expected_c0()) < 1e-6


def _ray_trace(beta, head, path):
    """Beam, flat mirror and tilted axis by plain vector algebra."""
    m1, m2, m3, m4 = ANGLES
    beam = np.array([-1.0, math.pi - m1, m2])
    beam /= np.linalg.norm(beam)
    start = np.array([0.0, *OFFSET])
    normal = np.array([math.cos(m3), math.sin(m3) * math.cos(beta),
                       math.sin(m3) * math.sin(beta)])
    before = -(start @ normal) / (beam @ normal)
    hit = start + before * beam                       # on the mirror plane
    assert abs(hit @ normal) < 1e-15
    p = hit + (path - before) * (beam - 2 * (beam @ normal) * normal)
    e = m4 - math.pi / 2
    lean = np.array([[math.cos(e), 0, math.sin(e)], [0, 1, 0],
                     [-math.sin(e), 0, math.cos(e)]])
    left, up = np.array([math.sin(head), -math.cos(head), 0]), np.eye(3)[2]
    fwd = np.array([-math.cos(head), -math.sin(head), 0])
    return np.stack([left, fwd, up], axis=1) @ lean @ p


def test_mirror_model_against_ray_tracing(tmp_path):
    model = sc.read_stored_constants(_capture(tmp_path))["mirror_model"]
    rng = np.random.default_rng(0)
    beta, head = rng.uniform(-1, 4.1, 50), rng.uniform(0, 3.2, 50)
    path = rng.uniform(0.6, 30, 50)
    got = np.stack(raw.mirror_model_points(beta, head, path, model), axis=1)
    want = np.array([_ray_trace(*v) for v in zip(beta, head, path)])
    assert np.abs(got - want).max() < 1e-5          # stored as float32


def test_ideal_mirror_model_equals_single_offset(tmp_path):
    """Without errors, offset and speed changes both geometries agree."""
    path = _capture(tmp_path)
    cal, _ = b.calibrate_scan(path)
    model = {**cal["mirror_model"], "beam_direction": [math.pi, 0.0],
             "mirror_angle": math.pi / 4, "axis_angle": math.pi / 2,
             "beam_offset": [0.0, 0.0], "cyclic_range": None,
             "range_drift": None, "shot_delay": DELAY}
    args = raw.type9_payloads(path), raw.encoder_entries(path)
    one = b.decode_payloads(*args, range_b=cal["range_b"],
                            beta_c0=cal["beta_c0"])
    two = b.decode_payloads(*args, range_b=cal["range_b"], mirror_model=model)
    assert len(one["X"]) > 1000
    assert abs(len(one["X"]) - len(two["X"])) <= 50   # cells on the border
    cells = [p["row"] * 5400 + p["col"] for p in (one, two)]
    cells = [np.unique(c, return_index=True, return_counts=True) for c in cells]
    cells = [(u[n == 1], i[n == 1]) for u, i, n in cells]
    _, i, j = np.intersect1d(cells[0][0], cells[1][0], return_indices=True)
    for k in "XYZ":
        d = one[k][cells[0][1][i]] - two[k][cells[1][1][j]]
        assert np.abs(d).max() < 1e-4


def test_mirror_angle_follows_speed_changes():
    """The encoder is read at the shot, not averaged over the scan."""
    c = np.arange(0, 100) * 57_600.0
    a = np.cumsum(SPEED * 57_600 * (1 + 0.01 * np.sin(np.arange(100) / 9)))
    t = np.array([-1000.0, 1e6, 2.5e6, c[-1] + 500])
    got = raw._angle_at(t, c, a)
    assert got[1:3] == pytest.approx(np.interp(t[1:3], c, a), abs=1e-12)
    assert got[0] == pytest.approx(a[0] - 1000 * (a[1] - a[0]) / 57_600)
    assert got[3] == pytest.approx(a[-1] + 500 * (a[-1] - a[-2]) / 57_600)


def test_range_terms():
    unit = 2048 * raw.RANGE_A
    model = {"range_drift": {"ticks": [0.0, 100.0], "metres": [-.001, .003]},
             "cyclic_range": [{"x": TABLE_X, "y": y} for y in TABLE_Y]}
    got = raw.mirror_model_range(
        np.array([50.0, 50.0, 999.0]), np.array([1, 1, 7]) * unit - 0.001,
        np.array([0, 1, 1]), {**model, "range_drift": None})
    assert got[:2] - unit == pytest.approx(
        [-0.001 - 0.01 * unit, -0.001 + 0.008 * unit], abs=2e-5)
    only = raw.mirror_model_range(np.array([-5.0, 50.0, 999.0]), np.ones(3),
                                  np.zeros(3), {**model, "cyclic_range": None})
    assert only - 1 == pytest.approx([-.001, .001, .003])


def test_cyclic_range_counts_from_the_base(tmp_path):
    """The phase of the stored tables is zero at the raw range of the base."""
    cal, _ = b.calibrate_scan(_capture(tmp_path))
    model, unit = cal["mirror_model"], 2048 * raw.RANGE_A
    at_base = [DIST[g & 1] - unit * STEP[g & 1][g >> 1] for g in range(6)]
    assert model["cyclic_origin"] == pytest.approx(at_base, abs=1e-7)
    for g in range(6):
        ticks = np.arange(0, 9000, 500)
        r = at_base[g] + raw.RANGE_A * ticks
        got = raw.mirror_model_range(
            np.zeros(len(r)), r, np.full(len(r), g & 1),
            {**model, "range_drift": None}, mode=np.full(len(r), g >> 1))
        want = unit * np.interp(ticks / 2048 % 4, TABLE_X, TABLE_Y[g & 1])
        assert got - r == pytest.approx(want, abs=1e-7)


def test_incomplete_mirror_model_falls_back_to_one_offset(tmp_path):
    path = _capture(tmp_path, model=False)
    cal, notes = b.calibrate_scan(path)
    assert cal["geometry"] == "single_offset" and "mirror_model" not in cal
    assert cal["method"] == "stored_constants"
    assert len(notes) == 1 and "full mirror model" in notes[0]
    assert b.calibrate_scan(path, geometry="single_offset")[1] == []


def test_geometry_can_be_chosen(tmp_path):
    path = _capture(tmp_path)
    one, rep1 = b.convert_raw_capture(path, geometry="single_offset")
    two, rep2 = b.convert_raw_capture(path)
    assert rep1["calibration"]["geometry"] == "single_offset"
    assert rep2["calibration"]["geometry"] == "mirror_model"
    assert not np.array_equal(one["X"][:1000], two["X"][:1000])
    cal, _ = b.calibrate_scan(path)           # a saved calibration keeps its own
    again, rep3 = b.convert_raw_capture(path, calibration=cal)
    assert rep3["calibration"]["geometry"] == "mirror_model"
    assert np.array_equal(again["X"], two["X"])
    with pytest.raises(ValueError, match="unknown geometry"):
        b.convert_raw_capture(path, geometry="other")


def test_workers_give_the_same_points(tmp_path):
    path = _capture(tmp_path)
    cal, _ = b.calibrate_scan(path)
    args = raw.type9_payloads(path), raw.encoder_entries(path)
    kw = {"range_b": cal["range_b"], "mirror_model": cal["mirror_model"]}
    one = b.decode_payloads(*args, **kw)
    two = b.decode_payloads(*args, workers=2, **kw)
    assert all(np.array_equal(one[k], two[k]) for k in "XYZ")


# -- real data ----------------------------------------------------------------

def _real_scans():
    out = []
    for folder in filter(None, os.environ.get(
            "BLK360TOOL_SCANNER_CAL_DATA", "").split(os.pathsep)):
        for path in sorted(glob.glob(os.path.join(folder, "dataentry_*.bin"))):
            with open(path, "rb") as f:
                head = f.read(8)
            # Scans start with an 8-byte record of type 6.
            if head[:1] == b"\x06" and head[4:] == b"\x08\0\0\0":
                out.append(path)
    return out


REAL = _real_scans()
needs_data = pytest.mark.skipif(
    not REAL, reason="set BLK360TOOL_SCANNER_CAL_DATA to folders of scans")


def _scan_id(path):
    return int(re.search(r"(\d+)\.bin$", path).group(1))


def _overlap_mismatch(payloads, encoder, grid, cal, beta_c0):
    """Median relative range difference between start and end of a scan.

    The head turns a little more than half a turn, so both see the same scene
    with opposite mirror faces; a wrong mirror zero shows up twice.  None when
    the scan is too narrow for that.
    """
    cells = []
    for part in (payloads[:75], payloads[-75:]):
        p = raw.decode_payloads(part, encoder, beta_c0=beta_c0,
                                range_b=cal["range_b"], r_grid=10 ** 6,
                                step=grid["step"])
        P = np.stack([p[k] for k in "XYZ"], axis=1).astype(float)
        r = np.linalg.norm(P, axis=1)
        az = np.arctan2(P[:, 1], P[:, 0])
        el = np.arcsin(P[:, 2] / r)
        key = (np.floor((az + math.pi) / 0.01).astype(np.int64) * 1000
               + np.floor((el + math.pi / 2) / 0.01).astype(np.int64))
        order = np.lexsort((r, key))
        k, first, n = np.unique(key[order], return_index=True,
                                return_counts=True)
        enough = n >= 20
        cells.append((k[enough], r[order][first + n // 2][enough]))
    _, i, j = np.intersect1d(cells[0][0], cells[1][0], return_indices=True)
    if len(i) < 500:
        return None
    return float(np.median(np.abs(cells[0][1][i] / cells[1][1][j] - 1.0)))


@needs_data
@pytest.mark.parametrize("path", REAL, ids=_scan_id)
def test_real_scan(path):
    payloads, enc = raw.type9_payloads(path), raw.encoder_entries(path)
    if not payloads:
        pytest.skip("capture without points")
    full, notes = b.calibrate_scan(path)
    assert notes == [] and full["geometry"] == "mirror_model"
    # The older reference exports use one mirror offset per scan.
    cal, notes = b.calibrate_scan(path, geometry="single_offset")
    assert notes == [] and cal["method"] == "stored_constants"
    assert cal["range_b"] == full["range_b"]
    grid = raw.scan_grid(path[:-4] + ".proto")
    # No reference needed: both mirror faces must agree, and only at this zero.
    here = _overlap_mismatch(payloads, enc, grid, cal, cal["beta_c0"])
    for off in (-0.02, 0.02) if here is not None else ():
        assert here < 0.7 * _overlap_mismatch(payloads, enc, grid, cal,
                                              cal["beta_c0"] + off)

    target = glob.glob(os.path.join(os.path.dirname(path), "..", "target",
                                    f"blk360_seq*_scan{_scan_id(path)}.e57"))
    if not target:
        return
    ref = b.read_points(target[0])
    pts = b.decode_payloads(payloads, enc, beta_c0=cal["beta_c0"],
                            range_b=cal["range_b"], r_grid=grid["rows"],
                            c_grid=grid["cols"], step=grid["step"])
    ours = pts["row"] * 5400 + pts["col"]
    theirs = ref["row"].astype(np.int64) * 5400 + ref["col"]
    ku, ki, kn = np.unique(ours, return_index=True, return_counts=True)
    tu, ti, tn = np.unique(theirs, return_index=True, return_counts=True)
    ku, ki, tu, ti = ku[kn == 1], ki[kn == 1], tu[tn == 1], ti[tn == 1]
    worst = []
    for rows in (0, 1):       # a reference may not count an empty first row
        _, i, j = np.intersect1d(ku, tu + 5400 * rows, return_indices=True)
        d = np.sqrt(sum((pts[k][ki[i]].astype(float) - ref[k][ti[j]]) ** 2
                        for k in "XYZ"))
        worst.append(float(d.max()) if len(d) > 1e6 else math.inf)
    assert min(worst) < 2e-5
