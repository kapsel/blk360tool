"""Schema-less field inventory and the values other parsers skip.

Unit tests use synthetic bytes only.  The real-data tests run when
``BLK360TOOL_INVENTORY_DATA`` names one or more capture folders
(``os.pathsep`` separated) holding ``dataentry_*``/``datasequence_*`` files.
"""
import glob
import json
import os
import struct

import pytest

from blk360tool import colour
from blk360tool import proto_inventory as inv


def _varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _vi(field, value):
    return _varint(field << 3) + _varint(value)


def _ld(field, payload):
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _f32(field, value):
    return _varint((field << 3) | 5) + struct.pack("<f", value)


def _f64(field, value):
    return _varint((field << 3) | 1) + struct.pack("<d", value)


def _floats(*values):
    return struct.pack(f"<{len(values)}f", *values)


def _settings(exposures=3, emissivity=0.05, extra=True):
    out = _vi(1, 6) + _vi(2, 6)
    if exposures:
        out += _vi(3, exposures)
    if extra:
        out += _vi(7, 92)
    return (out + _vi(8, 1) + _vi(9, 1) + _f32(11, 4.0)
            + _ld(13, _vi(1, 2) + _f32(2, emissivity)))


def _image(entry, seq, camera, *, exposure=4000, settings=None):
    cam = (_vi(1, camera) + _vi(2, 2592) + _vi(3, 1944) + _f32(4, 1.25))
    if camera == 4:
        cam += _f32(6, 21.5) + _f32(7, 20.25)
    cam += _f32(8, 1.5) + _f32(9, 1.0) + _f32(10, 1.75) + _vi(11, exposure)
    block = (settings or _settings()) + _vi(4, 1000) + _ld(6, cam)
    return (_vi(1, 2) + _vi(2, 2) + _vi(3, entry) + _vi(4, seq)
            + _vi(5, 1700000000 + entry) + _vi(6, 1234) + _ld(7, block))


def _scan(entry, seq, *, code=2, turns=3, size=0):
    grid = (_vi(1, turns) if turns else b"") + _vi(2, 5400)
    grid += _f32(4, 3.25) + _f32(6, 6.2831855) + _vi(7, 1)
    return (_vi(1, code) + _vi(2, 1) + _vi(3, entry) + _vi(4, seq)
            + _vi(5, 1700000200) + _vi(6, size)
            + _ld(8, _vi(1, 1) + _vi(2, 1) + _ld(3, grid)))


def _imu(entry, seq):
    return (_vi(1, 2) + _vi(2, 3) + _vi(3, entry) + _vi(4, seq)
            + _vi(5, 1700000100) + _ld(9, _f64(1, 0.01) + _f64(2, -0.02)))


def _device(firmware=b"v1.0.0"):
    return (_ld(1, _ld(1, b"BLK360-1234567") + _ld(2, b"1234567")
                + _ld(3, b"850000"))
            + _ld(2, _ld(1, b"Linux test") + _ld(2, firmware)
                  + _ld(3, b"1.2.3") + _ld(9, b"1.0.0"))
            + _ld(3, _ld(1, b"D") + _ld(6, b"V1")))


_TABLE = bytes([14, 14, 15, 15, 16, 16, 15, 13])


def _sequence(seq, *, status=7, planned=1000, recorded=1000, emissivity=0.05,
              photos=True):
    def camera(cam, full=True):
        body = _ld(2, _floats(*([1.0, 0.25, 0.0, 0.0] * 4)))
        body += _ld(3, _floats(*([2.0, 0.0, -1.0, 0.0] * 4)))
        if full:
            body += _ld(6, _TABLE)
        return _ld(1, _vi(1, cam) + _ld(2, body))

    out = _vi(1, seq)
    out += _ld(2, _vi(1, 1700000000) + _vi(2, 250000000))
    out += _ld(3, _vi(1, 1700000230) + _vi(2, 500000000))
    if photos:
        out += _vi(6, 3) + _vi(7, 3) + _vi(8, 1) + _vi(9, 1)
    out += _vi(10, planned)
    if recorded:
        out += _vi(11, recorded)
    out += _vi(12, status)
    if photos:
        out += _ld(13, b"".join((camera(3), camera(2), camera(1),
                                 camera(4, full=False)))
                   + _vi(2, 2) + _ld(3, b"1234567")
                   + _ld(4, _vi(1, 1600000000)) + _ld(5, b"v0.9.0,TEST")
                   + _ld(6, _device(b"v0.9.0")) + _ld(7, b""))
    out += _ld(15, _device())
    if photos:
        out += _ld(16, _settings(emissivity=emissivity))
    return out + _ld(18, b"Setup001")


def _record(kind, payload, flags=b"\x08\x01\x01"):
    return bytes([kind]) + flags + struct.pack("<I", len(payload)) + payload


def _scan_bin(n=3, *, step=100_000_000, body=40):
    out = _record(6, struct.pack("<II", 230748, 2823))
    out += _record(8, struct.pack("<IIff", 230748, 2823, 24.25, 103.0),
                   b"\x08\x01\x02")
    out += _record(7, b"\x10\x01")
    out += _record(4, struct.pack("<fII", 0.5, 1, 0), b"\x08\x01\x02")
    for i in range(n):
        out += _record(9, ((i * step) << 4 | 8).to_bytes(5, "little")
                       + bytes(body + i))
    return out


def _unpacked(blob, n, body=40):
    payload = sum(5 + body + i for i in range(n))
    return len(blob) - payload + n * (8192 * 6 + 6)


def _capture(folder, *, seq=7, complete=True, emissivity=0.05, cut=0):
    """Small but complete synthetic sequence on disk."""
    blob = _scan_bin()
    total = _unpacked(blob, 3)
    files = {
        "dataentry_1.proto": _image(1, seq, 1, exposure=250),
        "dataentry_2.proto": _image(2, seq, 1, exposure=1000),
        "dataentry_3.proto": _image(3, seq, 4, exposure=1000),
        "dataentry_4.proto": _imu(4, seq),
        "dataentry_5.proto": _scan(5, seq, code=2 if complete else 4,
                                   size=len(blob)),
        "dataentry_5.bin": blob[:len(blob) - cut],
        "dataentry_9.proto": _image(9, seq + 1, 2),
        f"datasequence_{seq}.proto": _sequence(
            seq, status=7 if complete else 6, emissivity=emissivity,
            planned=total if complete else 2 * total, recorded=total),
    }
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return total


# -- classification ----------------------------------------------------------


def test_classify_blobs_kinds_and_alternatives():
    assert inv.classify_blobs([b"", b""]) == ("empty", [])
    assert inv.classify_blobs([b"v2.1.1", b"v2.1.0"])[0] == "string"
    kind, other = inv.classify_blobs([b"850000"])      # also valid wire data
    assert kind == "string" and "message" in other
    assert inv.classify_blobs([_vi(1, 5) + _f32(2, 0.5)])[0] == "message"
    assert inv.classify_blobs([_floats(1.0, 0.0, -0.25)])[0] == "float32"
    assert inv.classify_blobs([struct.pack("<2d", 0.1, -3.7)])[0] == "float64"


def test_classify_blobs_small_bytes_are_not_floats_or_shorts():
    # 13..17 in every byte: as float32 about 1e-30, as uint16 about 3600.
    kind, other = inv.classify_blobs([bytes([14, 14, 15, 15] * 8)])
    assert kind == "bytes"
    assert other == ["packed varints"]
    assert inv.classify_blobs([bytes([200, 255, 128, 250, 0xFF])]) == ("bytes", [])


def test_classify_blobs_judges_all_values_together():
    message = _vi(1, 5)
    assert inv.classify_blobs([message])[0] == "message"
    assert inv.classify_blobs([message, b"\xff\xff"])[0] == "bytes"
    # same field number with two wire types is not one message type
    assert inv.classify_blobs([_vi(1, 200), _f32(1, 1.0)])[0] != "message"


# -- survey ------------------------------------------------------------------


def test_survey_paths_ranges_and_constants():
    rows = {r["path"]: r for r in inv.survey_messages(
        [_image(1, 7, 1, exposure=250), _image(2, 7, 1, exposure=1000)])}
    exposure = rows["7.6.11"]
    assert (exposure["min"], exposure["max"]) == (250, 1000)
    assert exposure["count"] == exposure["sources"] == 2
    assert not exposure["constant"]
    assert rows["7.13.2"]["kind"] == "float32" and rows["7.13.2"]["constant"]
    assert rows["7"]["kind"] == "message" and rows["7"]["example"] is None


def test_survey_splits_lists_that_carry_ids():
    rows = {r["path"]: r for r in inv.survey_messages([_sequence(7)])}
    assert "13.1[3].2.6" in rows and "13.1[4].2.2" in rows
    assert "13.1[4].2.6" not in rows
    table = rows["13.1[1].2.6"]
    assert table["kind"] == "bytes"
    assert table["lengths"] == [len(_TABLE)]
    assert (table["min"], table["max"]) == (13, 16)


def test_survey_keeps_lists_without_ids_together():
    message = b"".join(_ld(1, _vi(1, n) + _f32(2, 0.5)) for n in (53, 53, 54))
    rows = {r["path"]: r for r in inv.survey_messages([message])}
    assert rows["1.1"]["count"] == 3 and rows["1.1"]["distinct"] == 2


def test_survey_fixed_width_integers_are_not_forced_to_floats():
    rows = inv.survey_messages([_varint(3 << 3 | 1) + struct.pack("<Q", 7)
                                + _f64(4, 0.5)])
    assert [(r["path"], r["kind"], r["example"]) for r in rows] == [
        ("3", "fixed64", 7), ("4", "float64", 0.5)]


def test_field_inventory_states(tmp_path):
    _capture(tmp_path)
    (tmp_path / "dataentry_6.proto").write_bytes(
        _image(6, 7, 2) + _vi(40, 1))                  # unknown field
    (tmp_path / "dataentry_8.proto").write_bytes(b"\x08")   # cut short
    got = inv.field_inventory(tmp_path)
    assert set(got) == {"photo", "thermal", "imu", "scan", "sequence",
                        "damaged"}
    assert got["damaged"] == ["dataentry_8.proto"]
    photo = {r["path"]: r for r in got["photo"]}
    assert [p for p, r in photo.items() if r["state"] == "new"] == ["40"]
    assert photo["7.6.4"]["state"] == "used"
    assert photo["7.4"]["state"] == "unread" and photo["7.4"]["name"]
    assert photo["7"]["state"] == "message"
    sequence = {r["path"]: r for r in got["sequence"]}
    assert sequence["13.1[2].2.6"]["name"] == sequence["13.1[1].2.6"]["name"]
    assert not [p for p, r in sequence.items() if r["state"] == "new"]


def test_coverage_table_is_well_formed():
    for group, table in inv.FIELDS.items():
        for path, (name, state, reader) in table.items():
            assert all(p.isdigit() for p in path.split(".")), (group, path)
            assert name and state in ("used", "read", "unread"), (group, path)
            assert (reader is None) == (state == "unread"), (group, path)


# -- extras ------------------------------------------------------------------


def test_entry_extras_image():
    got = inv.read_entry_extras(_image(3, 7, 4, exposure=1000))
    assert got["group"] == "thermal" and got["complete"] is True
    image = got["image"]
    assert image["exposures"] == 3 and image["exposure_ratio"] == 4.0
    assert image["metered_exposure_us"] == 1000
    assert image["scene_emissivity"] == pytest.approx(0.05)
    assert image["camera_temperature_a_c"] == 21.5
    assert image["entry_f7_7"] == 92
    single = inv.read_entry_extras(
        _image(1, 7, 2, settings=_settings(exposures=0, extra=False)))
    assert single["image"]["exposures"] == 1
    assert single["image"]["entry_f7_7"] is None


def test_entry_extras_scan_cut_short(tmp_path):
    path = tmp_path / "dataentry_5.proto"
    path.write_bytes(_scan(5, 7, code=4, turns=0))
    got = inv.read_entry_extras(path)
    assert got["group"] == "scan"
    assert got["completion_code"] == 4 and got["complete"] is False
    assert got["scan"]["turns"] == 0 and got["scan"]["shots_per_turn"] == 5400
    assert got["scan"]["end_head_angle"] == 3.25
    with pytest.raises(ValueError):
        inv.read_entry_extras(b"\x08")


def test_sequence_extras():
    got = inv.read_sequence_extras(_sequence(7))
    assert got["complete"] is True and got["scan_fraction"] == 1.0
    assert got["end_unix"] - got["start_unix"] == pytest.approx(230.25)
    assert got["sequence_f4_unix"] is None
    assert got["photos_planned"] == got["photos_recorded"] == 3
    assert got["device"]["component_versions"] == {3: "1.2.3", 9: "1.0.0"}
    assert got["device"]["hardware_revisions"] == {1: "D", 6: "V1"}
    calibration = got["camera_calibration"]
    assert calibration["time_unix"] == 1600000000
    assert calibration["device"]["firmware"] == "v0.9.0"
    assert calibration["column_tables"] == {c: list(_TABLE) for c in (1, 2, 3)}


def test_sequence_extras_without_photos_or_points():
    got = inv.read_sequence_extras(
        _sequence(12, status=3, recorded=0, photos=False))
    assert got["complete"] is False and got["scan_fraction"] == 0.0
    assert got["photos_planned"] is None
    assert got["image_settings"] is None and got["camera_calibration"] is None


def test_scan_container_summary(tmp_path):
    path = tmp_path / "dataentry_5.bin"
    blob = _scan_bin()
    path.write_bytes(blob)
    got = inv.scan_container_summary(path)
    assert got["trailing_bytes"] == 0 and got["size"] == len(blob)
    assert got["shots"] == 3 * 8192
    assert got["unpacked_bytes"] == _unpacked(blob, 3)
    assert got["point_seconds"] == pytest.approx(3.0)
    assert (got["temperature_c"], got["detector_reading"]) == (24.25, 103.0)
    assert got["record6"] == [230748, 2823]
    assert got["records"][9]["count"] == 3
    assert got["records"][8]["flags"] == ["080102"]
    path.write_bytes(blob[:-7])
    cut = inv.scan_container_summary(path)
    assert cut["trailing_bytes"] > 0 and cut["records"][9]["count"] == 2


def test_collect_extras_is_plain_and_warns(tmp_path):
    total = _capture(tmp_path)
    got = inv.collect_extras(tmp_path, 7)
    json.dumps(got)
    assert [e["entry_id"] for e in got["entries"]] == [1, 2, 3, 4, 5]
    assert got["scan_container"]["unpacked_bytes"] == total
    assert len(got["warnings"]) == 1 and "0.05" in got["warnings"][0]


def test_collect_extras_incomplete_and_damaged(tmp_path):
    _capture(tmp_path, complete=False, emissivity=0.95, cut=7)
    warnings = inv.collect_extras(tmp_path, 7)["warnings"]
    assert len(warnings) == 2
    assert "50%" in warnings[0] and "damaged" in warnings[1]
    missing = inv.collect_extras(tmp_path, 8)
    assert missing["sequence"] is None and missing["scan_container"] is None
    assert len(missing["entries"]) == 1


# -- real captures -----------------------------------------------------------

_DATA = [d for d in os.environ.get("BLK360TOOL_INVENTORY_DATA", "").split(
    os.pathsep) if d]


@pytest.mark.skipif(not _DATA, reason="set BLK360TOOL_INVENTORY_DATA")
@pytest.mark.parametrize("folder", _DATA)
def test_real_captures_have_no_unlisted_fields(folder):
    got = inv.field_inventory(folder)
    assert "sequence" in got and "damaged" not in got and "other" not in got
    new = [(g, r["path"]) for g, rows in got.items()
           for r in rows if r["state"] == "new"]
    assert new == []


@pytest.mark.skipif(not _DATA, reason="set BLK360TOOL_INVENTORY_DATA")
@pytest.mark.parametrize("folder", _DATA)
def test_real_captures_are_consistent(folder):
    """Relations between independent fields that the names rest on."""
    checked = 0
    for path in sorted(glob.glob(os.path.join(folder, "datasequence_*.proto"))):
        seq = int(os.path.basename(path)[len("datasequence_"):-len(".proto")])
        got = inv.collect_extras(folder, seq)
        info, entries = got["sequence"], got["entries"]
        photos = [e["image"] for e in entries if e["group"] == "photo"]
        thermal = [e["image"] for e in entries if e["group"] == "thermal"]
        assert (info["photos_recorded"] or 0) == len(photos)
        assert (info["thermal_recorded"] or 0) == len(thermal)
        assert not any("damaged" in w for w in got["warnings"])
        if info["complete"]:
            assert info["scan_fraction"] == 1.0
            assert info["photos_planned"] == info["photos_recorded"]
            assert all(e["complete"] for e in entries)
        for image in photos:
            ratio = image["exposure_us"] / image["metered_exposure_us"]
            steps = (0.25, 1.0, 4.0) if image["exposures"] == 3 else (1.0,)
            assert min(abs(ratio / s - 1.0) for s in steps) < 1e-3
            for key in ("exposures", "exposure_ratio", "scene_emissivity"):
                assert image[key] == info["image_settings"][key]
        cameras = colour.parse_datasequence_proto(path)["cameras"]
        tables = (info["camera_calibration"] or {}).get("column_tables", {})
        assert sorted(tables) == sorted(set(cameras) - {4})
        for table in tables.values():
            assert len(table) == 2592 and 10 <= min(table) <= max(table) <= 20
        checked += 1
    assert checked
