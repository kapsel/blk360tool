"""Agreement of the two halves of a scan (blk360tool.scan_alignment).

A simulated scanner with a known defect scans a room with a pattern on its
walls.  The library decodes it with the calibration of a sound scanner.

Tests on real data run when ``BLK360TOOL_SCANNER_CAL_DATA`` names one or more
folders (separated like PATH) with ``dataentry_<scan>.bin`` files and their
side files.
"""
import math
import os

import numpy as np
import pytest

import blk360tool as b
from blk360tool import cli, pipeline, raw, sequence
from blk360tool import scan_alignment as sa
from blk360tool import scanner_calibration as sc

from test_scanner_calibration import REAL, _scan_id, needs_data

MODEL = {"beam_direction": [math.pi, 0.0], "mirror_angle": math.pi / 4,
         "axis_angle": math.pi / 2, "beam_offset": [0.0066, 0.0066],
         "mirror_zero": 0.0, "shot_delay": 0}
CAL = {"mirror_model": MODEL, "range_b": [0.0] * 6, "beta_c0": 0.0}
GRID = {"rows": 2800, "cols": 5400, "step": 2 * math.pi / 5400}
ROOM = np.array([[-3.1, -2.6, -1.5], [3.4, 4.2, 1.9]])   # corners (m)
TICKS = 1000                                             # per payload
TURNS = 8                                                # mirror, per payload
SPACING = 1.9e-3                                         # rad


class Scanner:
    """Replaces the decoder: shoots at the room instead of reading a file."""

    def __init__(self, turn=math.pi + math.radians(3.6), model=None,
                 move=None, pattern=1.0, seed=1):
        self.model = {**MODEL, **(model or {})}
        self.move = move            # rotation matrix of the late half
        self.pattern = pattern
        count = int(round(turn / (TURNS * SPACING)))
        self.payloads = [(16 * TICKS * k).to_bytes(5, "little")
                         for k in range(count)]
        end = TICKS * count
        self.encoder = {"a2": np.zeros(2), "a2u": np.zeros(2),
                        "c2": np.array([0.0, end]),
                        "a4": np.array([0.3, 0.3 + turn]),
                        "a4u": np.array([0.3, 0.3 + turn]),
                        "c4": np.array([0.0, end])}
        self.turn = turn
        rng = np.random.default_rng(seed)
        self.wave = rng.normal(size=(40, 3))
        self.wave *= (rng.uniform(15, 90, 40)
                      / np.linalg.norm(self.wave, axis=1))[:, None]
        self.phase = rng.uniform(0, 2 * math.pi, 40)

    def decode(self, payloads, encoder, *, mirror_model=None, **kwargs):
        start = int.from_bytes(payloads[0], "little") // 16 // TICKS
        late = start > len(self.payloads) / 2
        beta = np.arange(-math.pi / 3, 4 * math.pi / 3, SPACING)
        head = (0.3 + SPACING * (start * TURNS
                                 + np.arange(TURNS * len(payloads))))
        beta, head = (v.ravel() for v in np.meshgrid(beta, head))
        # Where the beam really goes: a straight line in the path length.
        ends = [np.stack(raw.mirror_model_points(beta, head, path, self.model), 1)
                for path in (np.zeros(len(beta)), np.ones(len(beta)))]
        if late and self.move is not None:
            ends = [p @ self.move.T for p in ends]
        ray = ends[1] - ends[0]
        with np.errstate(divide="ignore"):
            hits = np.stack([(side - ends[0]) / ray for side in ROOM])
        path = np.where(hits > 0, hits, np.inf).min(axis=(0, 2))
        point = ends[0] + path[:, None] * ray
        value = np.zeros(len(point))
        for wave, phase in zip(self.wave, self.phase):
            value += np.sin(point @ wave + phase)
        x, y, z = raw.mirror_model_points(beta, head, path, mirror_model)
        level = 0.3 * np.exp(0.1 * self.pattern * value)
        return {"X": x.astype(np.float32), "Y": y.astype(np.float32),
                "Z": z.astype(np.float32), "I": level.astype(np.float32)}


def _tilted(tilt):
    """The model of a scanner whose mirror unit really leans by ``tilt``."""
    return sa.tilted_calibration(CAL, tilt)["mirror_model"]


def _rotation(x, y, z):
    """Small turns about axes along the strips, across them, and upright."""
    out = np.eye(3)
    a = 0.3 + math.pi + math.radians(1.8)
    for angle, axis in ((x, (math.cos(a), math.sin(a), 0)),
                        (y, (-math.sin(a), math.cos(a), 0)), (z, (0, 0, 1))):
        k = np.cross(np.eye(3), axis).T
        out = out @ (np.eye(3) + math.sin(angle) * k
                     + (1 - math.cos(angle)) * k @ k)
    return out


@pytest.fixture
def use(monkeypatch):
    def install(scanner):
        monkeypatch.setattr(sa.raw, "decode_payloads", scanner.decode)
        return lambda cal=CAL: sa.check_alignment(
            scanner.payloads, scanner.encoder, GRID, cal)
    return install


# -- the check ----------------------------------------------------------------

def test_sound_scanner_is_quiet(use):
    result = use(Scanner())()
    assert result["status"] == "ok"
    assert max(map(abs, result["mismatch_mrad"].values())) < 0.8
    assert sa.alignment_warning(result) is None
    assert sa.correction_problem(result) == "the two halves agree"


@pytest.mark.parametrize("tilt", [1.5, -7.0, 16.0])
def test_tilted_mirror_is_measured(use, tilt):
    check = use(Scanner(model=_tilted(tilt * 1e-3)))
    result = check()
    assert result["status"] == "mismatch"
    assert result["mirror_tilt_mrad"] == pytest.approx(tilt, abs=0.15)
    assert result["mismatch_mrad"]["roll"] == pytest.approx(4 * tilt, abs=0.6)
    others = [abs(v) for k, v in result["mismatch_mrad"].items() if k != "roll"]
    assert max(others) < 1.0
    assert sa.correction_problem(result) is None
    assert "do not match" in sa.alignment_warning(result)
    # Taking out the tilt that was found puts the halves together.
    after = check(sa.tilted_calibration(
        CAL, result["mirror_tilt_mrad"] * 1e-3))
    assert after["status"] == "ok"


@pytest.mark.parametrize("model,name,value", [
    ({"mirror_angle": math.pi / 4 + 1.5e-3}, "side", -6.0),
    ({"beam_direction": [math.pi + 2e-3, 0.0]}, "up_slope", 4.0)])
def test_other_components(use, model, name, value):
    result = use(Scanner(model=model))()
    found = result["mismatch_mrad"]
    for key in sa.COMPONENTS:
        assert found[key] == pytest.approx(
            value if key == name else 0.0, abs=0.8)


def test_fit_finds_a_shift_that_few_tiles_show():
    """Few tiles, all of them shifted: not noise, although never expected."""
    el = np.linspace(-0.9, 0.8, 8)
    sign = np.repeat([1.0, -1.0], 4)
    noise = np.random.default_rng(3).normal(0, 2e-4, (2, 8))
    true = np.array([2e-3, 0.0, 4e-3, -6e-3, 0.0])
    tiles = np.stack([
        sign, el, sign * true[0] * np.sin(el) + true[2] * np.cos(el) + noise[0],
        sign * true[3] + noise[1], np.ones(8)], 1)
    value, error, rest = sa._fit(tiles)
    assert np.abs(value - true).max() < 1e-3 and rest.max() < 1e-3


def test_moved_scanner_is_reported_but_not_corrected(use):
    result = use(Scanner(move=_rotation(0.0, 0.006, 0.005)))()
    assert result["status"] == "mismatch"
    found = result["mismatch_mrad"]
    assert abs(found["up"]) == pytest.approx(6.0, abs=0.5)
    assert abs(found["turn"]) == pytest.approx(5.0, abs=0.8)
    assert "tilted mirror" in sa.correction_problem(result)
    assert "moved" in sa.alignment_warning(result)
    # ... nor when a tilt about the line through the strips comes with it
    result = use(Scanner(move=_rotation(0.02, 0.006, 0.0)))()
    assert abs(result["mismatch_mrad"]["roll"]) == pytest.approx(20.0, abs=1.0)
    assert "moved" in sa.correction_problem(result)


def test_scans_that_cannot_be_checked(use):
    short = use(Scanner(turn=math.radians(103)))()
    assert short["status"] == "unknown" and "103" in short["reason"]
    barely = use(Scanner(turn=math.radians(180.5)))()
    assert barely["status"] == "unknown"
    blank = use(Scanner(pattern=0.0))()
    assert blank["status"] == "unknown"
    for result in (short, barely, blank):
        assert sa.alignment_warning(result) is None
        assert "could not be measured" in sa.correction_problem(result)
    # Another scene in the second half: no match, no false alarm.
    one, two = Scanner(), Scanner(seed=5)

    class Changed(Scanner):
        def decode(self, payloads, encoder, **kwargs):
            late = payloads[0] != self.payloads[0]
            return (two if late else one).decode(payloads, encoder, **kwargs)
    assert use(Changed())()["status"] == "unknown"
    assert sa.check_alignment([], {}, GRID, CAL)["status"] == "unknown"
    assert "mirror model" in sa.check_alignment([], {}, GRID, {})["reason"]


# -- the correction -------------------------------------------------------------

def _run(use, monkeypatch, scanner, photos=None, **kwargs):
    use(scanner)
    if photos:
        monkeypatch.setattr(sa, "photo_check", lambda *a, **k: dict(photos))
    used = []

    def decode(cal):
        used.append(cal)
        return {"cal": cal}
    out = sa.decode_aligned(decode, scanner.payloads, scanner.encoder, GRID,
                            kwargs.pop("calibration", CAL), raw_dir=".", seq=1,
                            **kwargs)
    return (*out, used)


def test_default_only_warns(use, monkeypatch):
    points, report, notes, used = _run(
        use, monkeypatch, Scanner(model=_tilted(0.01)))
    assert used == [CAL] and points["cal"] is CAL
    assert report["status"] == "mismatch" and "correction" not in report
    assert len(notes) == 1 and "correct_alignment" in notes[0]


def test_correction_needs_agreement_of_the_photos(use, monkeypatch):
    bad = Scanner(model=_tilted(0.01))
    points, report, notes, used = _run(
        use, monkeypatch, bad, {"status": "confirmed"}, correct=True)
    assert report["correction"]["applied"] and len(used) == 1
    lean = points["cal"]["mirror_model"]["axis_angle"] - math.pi / 2
    assert lean == pytest.approx(0.01, abs=2e-4)
    assert points["cal"]["mirror_model"]["beam_direction"][1] == pytest.approx(
        -lean)
    assert CAL["mirror_model"]["axis_angle"] == math.pi / 2
    assert len(notes) == 1 and "photos confirm" in notes[0]

    points, report, notes, used = _run(
        use, monkeypatch, bad, {"status": "contradicted"}, correct=True)
    assert not report["correction"]["applied"] and points["cal"] is CAL
    assert any("not corrected" in n for n in notes)

    _, report, notes, _ = _run(
        use, monkeypatch, bad, {"status": "undecided", "reason": "no photos"},
        correct=True)
    assert report["correction"]["applied"] and "not confirmed" in notes[0]


def test_nothing_to_correct(use, monkeypatch):
    points, report, notes, _ = _run(use, monkeypatch, Scanner(), correct=True)
    assert points["cal"] is CAL and notes == []
    assert report["correction"] == {"applied": False,
                                    "reason": "the two halves agree"}
    # The single-offset geometry has no mirror to tilt, but can be checked.
    plain = {"range_b": [0.0] * 6, "beta_c0": 0.0}
    points, report, notes, _ = _run(
        use, monkeypatch, Scanner(model=_tilted(0.01)), correct=True,
        calibration=plain, stored_model=MODEL)
    assert points["cal"] is plain and report["status"] == "mismatch"
    assert "geometry" in report["correction"]["reason"] and len(notes) == 2


def test_a_failing_check_does_not_stop_the_conversion(monkeypatch):
    def fail(*args):
        raise ZeroDivisionError("x")
    monkeypatch.setattr(sa, "check_alignment", fail)
    points, report, notes = sa.decode_aligned(lambda cal: 1, [], {}, GRID, CAL)
    assert points == 1 and notes == []
    assert report["status"] == "unknown" and "ZeroDivision" in report["reason"]


def test_photo_check_without_photos(tmp_path):
    points = {k: np.ones(3, dtype=np.float32) for k in "XYZI"}
    head = (0.3, math.pi)
    small = sa.photo_check(points, 1e-3, tmp_path, 1, head)
    assert small["status"] == "undecided" and "small" in small["reason"]
    none = sa.photo_check(points, 1e-2, tmp_path, 1, head)
    assert none == {"status": "undecided", "reason": "no photos"}


@pytest.mark.parametrize("moment", [0.2, 0.5, 0.8, "steady"])
def test_photos_tell_a_movement_from_a_tilted_mirror(moment):
    """Up shifts of photo tiles for points corrected by ``tilt``."""
    tilt, start, turn = 0.01, 0.3, math.pi + 0.06
    rng = np.random.default_rng(2)
    az, el = rng.uniform(-math.pi, math.pi, 90), rng.uniform(-0.7, 0.7, 90)
    noise = rng.normal(0, 7e-4, 90)
    lean = 2e-3 * np.sin(az - 1.0)
    # The mirror was tilted: the corrected points are right.
    good = np.stack([az, el, lean + noise], 1)
    assert abs(sa._tilt_left(good, start, turn)) < 1e-3
    # The scanner tipped about the line through the strips: they are not.
    when = np.mod(az - start, math.pi) / turn
    late = when if moment == "steady" else (when > moment) * 1.0
    up = (lean + noise + tilt * np.cos(el)
          - 4 * tilt * late * np.sin(az - start))
    left = sa._tilt_left(np.stack([az, el, up], 1), start, turn)
    assert left == pytest.approx(-tilt, abs=2e-3)


def test_options_reach_the_converter(tmp_path, monkeypatch):
    args = cli.build_parser().parse_args(["convert", "x.bin"])
    assert args.check_alignment is True and args.correct_alignment is False
    args = cli.build_parser().parse_args(
        ["convert", "x.bin", "--no-check-alignment", "--correct-alignment"])
    assert args.check_alignment is False and args.correct_alignment is True

    seen, lines = {}, []

    def convert(path, **kwargs):
        seen.update(kwargs)
        points = {k: np.ones(2, dtype=np.float32) for k in "XYZI"}
        return points, {"warnings": ["the two halves of this scan do not match"]}
    monkeypatch.setattr(pipeline, "convert_raw_capture", convert)
    path = tmp_path / "dataentry_7.bin"
    path.write_bytes(b"")
    monkeypatch.setattr(sequence, "scan_entry", lambda *a, **k: (7, str(path)))
    sequence.convert_sequence(tmp_path, 1, colour=False, log=lines.append,
                              correct_alignment=True)
    assert seen["check_alignment"] is True and seen["correct_alignment"] is True
    assert any("do not match" in line for line in lines)


# -- real data ------------------------------------------------------------------

@needs_data
@pytest.mark.parametrize("path", REAL, ids=_scan_id)
def test_real_scan_alignment(path):
    """The reference scans are sound; scan 4504, of another scanner, has a tilted mirror."""
    payloads, encoder = raw.type9_payloads(path), raw.encoder_entries(path)
    if not payloads:
        pytest.skip("capture without points")
    grid = raw.scan_grid(path[:-4] + ".proto")
    cal, _ = sc.calibrate_scan(path)
    result = sa.check_alignment(payloads, encoder, grid, cal)
    tilt = result.get("mirror_tilt_mrad")
    if _scan_id(path) == 4504:
        assert result["status"] == "mismatch" and abs(tilt - 15.5) < 0.3
        assert sa.correction_problem(result) is None
        return
    assert result["status"] in ("ok", "unknown")
    if result["status"] == "ok":
        assert abs(tilt) < 0.3
        # The same scan from a scanner whose mirror leans by 4 mrad.
        result = sa.check_alignment(payloads, encoder, grid,
                                    sa.tilted_calibration(cal, -4e-3))
        assert result["status"] == "mismatch"
        assert result["mirror_tilt_mrad"] == pytest.approx(tilt + 4.0, abs=0.4)


@needs_data
def test_real_correction_is_confirmed_by_the_photos():
    from blk360tool import colour
    path = next((p for p in REAL if _scan_id(p) == 4504), None)
    if path is None or colour.jpeg12_backend() is None:
        pytest.skip("needs scan 4504 and a JPEG decoder")
    before, first = b.convert_raw_capture(path)
    after, second = b.convert_raw_capture(path, correct_alignment=True)
    assert any("do not match" in w for w in first["warnings"])
    correction = second["alignment"]["correction"]
    assert correction["applied"]
    assert correction["photos"]["status"] == "confirmed"
    assert abs(correction["photos"]["left_mrad"]) < 3.0
    for key in ("row", "col", "I"):
        assert np.array_equal(before[key], after[key])
    moved = np.sqrt(sum((before[k] - after[k]) ** 2 for k in "XYZ"))
    assert 0.03 < float(np.median(moved)) < 0.08
    tilt = correction["mirror_tilt_mrad"] * 1e-3
    seq = second["sequence"]
    angle = sa._payload_angles(raw.type9_payloads(path),
                               raw.encoder_entries(path))
    wrong = sa.photo_check(before, tilt, os.path.dirname(path), seq,
                           (angle[0], angle[-1] - angle[0]))
    assert wrong["status"] == "contradicted"
