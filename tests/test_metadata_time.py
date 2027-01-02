"""Capture times are Unix UTC; E57 dateTimeValue is GPS time."""
import datetime

import pytest

from blk360tool import metadata as M
from blk360tool.proto import parse_proto, read_varint


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _v(field, n):
    return _varint(field << 3) + _varint(n)


def _b(field, data):
    return _varint(field << 3 | 2) + _varint(len(data)) + data


START = int(datetime.datetime(2026, 11, 4, 12, 0, tzinfo=datetime.timezone.utc).timestamp())


@pytest.fixture
def capture(tmp_path):
    (tmp_path / "datasequence_7.proto").write_bytes(
        _v(1, 7) + _b(2, _v(1, START) + _v(2, 500_000_000)) + _b(3, _v(1, START + 200)))
    (tmp_path / "dataentry_70.proto").write_bytes(
        _v(1, 2) + _v(2, 1) + _v(3, 70) + _v(4, 7) + _v(5, START + 150)
        + _b(8, _b(3, _v(1, 100) + _v(2, 5400))))
    return tmp_path


def test_times_are_unix_in_and_gps_in_the_e57(capture):
    meta = M.inspect_raw_metadata(str(capture), seq=7)
    assert meta["acquisitionStartUnix"] == START + 0.5
    assert meta["acquisitionStart"] == START + 0.5 - M.GPS_TO_UNIX_OFFSET
    assert meta["acquisitionEnd"] - meta["acquisitionStart"] == pytest.approx(199.5)
    assert meta["scan_timestamp_unix"] == START + 150


def test_default_name_shows_the_real_date(capture):
    assert "2026-11-04 12:00:00 UTC" in M.inspect_raw_metadata(str(capture), seq=7)["name"]


def test_truncated_files_raise_value_error(tmp_path):
    with pytest.raises(ValueError):
        read_varint(b"\x80", 0)
    with pytest.raises(ValueError):
        parse_proto(b"\x08")
    path = tmp_path / "datasequence_1.proto"
    path.write_bytes(b"\x08\x80")
    assert M._parse_sequence_extras(str(path))["start_unix"] is None


def test_emissivity_is_only_written_when_known(capture):
    known = M.build_e57_template(str(capture), seq=7,
                                 thermal_info={"frames": 1, "scene_emissivity": 0.95})
    unknown = M.build_e57_template(str(capture), seq=7, thermal_info={"frames": 1})
    assert b">0.95</blk360:sceneEmissivity>" in known or b">0.95</sceneEmissivity>" in known
    assert b"sceneEmissivity" not in unknown
