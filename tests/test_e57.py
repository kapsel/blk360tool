import os
import struct

import numpy as np

import blk360tool as b


def test_crc32c_check_value():
    # Standard CRC-32C test vector for ASCII "123456789".
    assert b.crc32c(b"123456789") == 0xE3069283


def test_default_template_has_libe57_compatible_layout():
    xml = b.default_xml_template().decode("utf-8")
    assert '<points type="CompressedVector" fileOffset="48"' in xml
    assert '<codecs type="Vector" allowHeterogeneousChildren="1">' in xml
    assert "<xMinimum" in xml and "<xMaximum" in xml
    assert "<returnMinimum" in xml and "<returnMaximum" in xml


def test_write_read_roundtrip_with_default_template(written_e57, sample_points):
    path, info = written_e57
    assert os.path.getsize(path) == info["file_size"]
    assert info["file_size"] % 1024 == 0

    back = b.read_points(str(path))
    for key in b.REQUIRED_KEYS:
        assert np.array_equal(sample_points[key], back[key]), key


def test_inspect_roundtrip_and_page_checksums(written_e57):
    path, _ = written_e57
    res = b.inspect_e57(str(path), decode=True, roundtrip=True, checksums=True)
    assert res["ok"], res["errors"]
    assert res["errors"] == []
    assert res["payload_roundtrip_identical"] is True
    assert res["page_checksums"]["ok"] is True
    assert res["page_checksums"]["mismatch_count"] == 0
    assert res["decoded"]["count"] == 600
    assert res["xml"]["recordCount"] == 600


def test_xml_bounds_updated(written_e57, sample_points):
    path, _ = written_e57
    xml = b.xml_summary(str(path))
    assert xml["recordCount"] == len(sample_points["X"])
    assert xml["rowMaximum"] == int(sample_points["row"].max())
    assert xml["columnMaximum"] == int(sample_points["col"].max())
    assert xml["prototype_field_names"] == [
        "cartesianX", "cartesianY", "cartesianZ", "intensity",
        "colorRed", "colorGreen", "colorBlue", "rowIndex", "columnIndex",
    ]
    bounds = xml["cartesianBounds"]
    assert float(bounds["x"][0]) == float(sample_points["X"].min())
    assert float(bounds["z"][1]) == float(sample_points["Z"].max())


def test_page_checksum_corruption_detected(written_e57, tmp_path):
    path, _ = written_e57
    raw = bytearray(path.read_bytes())
    raw[70] ^= 0x01  # data byte inside page 0
    bad = tmp_path / "bad.e57"
    bad.write_bytes(raw)

    ck = b.verify_page_checksums(str(bad))
    assert ck["ok"] is False
    assert ck["mismatch_count"] >= 1
    assert ck["first_mismatches"][0][0] == 0

    res = b.inspect_e57(str(bad), decode=False, checksums=True)
    assert res["ok"] is False
    assert any("CRC-32C" in e for e in res["errors"])


def test_page_checksum_bytes_big_endian(written_e57):
    path, _ = written_e57
    raw = path.read_bytes()
    stored = struct.unpack_from(">I", raw, 1020)[0]
    assert stored == b.crc32c(raw[:1020])


def test_payload_block_layout(written_e57, sample_points):
    path, _ = written_e57
    res = b.inspect_e57(str(path), decode=False)
    assert res["ok"], res["errors"]
    assert res["blocks"]["block_count"] == 1
    assert res["blocks"]["field_layout_ok"] is True
    assert res["blocks"]["trailing_bytes"] == 0
    import math
    assert res["field_widths"]["row_bits"] == math.ceil(
        math.log2(int(sample_points["row"].max()) + 1))
    assert res["field_widths"]["col_bits"] == math.ceil(
        math.log2(int(sample_points["col"].max()) + 1))
    assert res["bitstream_layout"]["row_matches_expected"] is True
    assert res["bitstream_layout"]["col_matches_expected"] is True


def test_roundtrip_e57_payload_identical(written_e57):
    path, _ = written_e57
    res = b.roundtrip_e57(str(path))
    assert res["payload_identical"] is True
    assert res["points_exact"] is True
    assert res["xml_semantic_equal"] is True


def test_explicit_xml_template_bytes(written_e57, tmp_path):
    src, _ = written_e57
    xml = b.clean_xml(str(src))
    out = tmp_path / "again.e57"
    pts = b.read_points(str(src))
    b.write_e57(str(out), pts, xml)
    assert b.clean_payload(str(out)).tobytes() == b.clean_payload(str(src)).tobytes()


def test_custom_and_default_scan_name(tmp_path):
    pts = b.synthetic_points(n=20, seed=9, anomalies=False)
    p1 = tmp_path / "my_capture.e57"
    b.write_points_e57(str(p1), pts)
    assert b.xml_summary(str(p1))["scan_name"] == "my_capture"
    p2 = tmp_path / "named.e57"
    b.write_points_e57(str(p2), pts, scan_name="BLK360 test scan")
    assert b.xml_summary(str(p2))["scan_name"] == "BLK360 test scan"
