import json
import os
import subprocess
import sys

import numpy as np

import blk360tool as b
from blk360tool import cli


def test_help_and_version(capsys):
    p = cli.build_parser()
    text = p.format_help()
    for cmd in ("inspect", "filter", "colour", "panorama", "thermal", "ply", "align",
                "verify-all", "stats", "export", "e2e", "compare", "roundtrip",
                "batch", "discover", "convert", "calibrate", "merge", "undistort"):
        assert cmd in text
    assert b.__version__ == "0.4.0"

    import pytest
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert b.__version__ in capsys.readouterr().out


def test_cli_inspect_and_filter_and_ply(written_e57, tmp_path, capsys):
    path, _ = written_e57

    rc = cli.main(["inspect", str(path), "--roundtrip", "--checksums", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["page_checksums"]["ok"] is True
    assert out["payload_roundtrip_identical"] is True

    filtered = tmp_path / "filtered.e57"
    rc = cli.main([
        "filter", str(path), "--range-min", "0.01", "--range-max", "15",
        "--drop-zero-intensity", "--duplicate-policy", "first",
        "--out", str(filtered), "--json",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["written"]["path"] == str(filtered)
    assert rep["readback_exact"] is True
    res = b.inspect_e57(str(filtered), decode=True, roundtrip=True, checksums=True)
    assert res["ok"], res["errors"]
    pts = b.read_points(str(filtered))
    r = b.point_range(pts)
    assert float(r.max()) <= 15.0 and float(r.min()) >= 0.01
    assert int((pts["I"] == 0).sum()) == 0

    ply = tmp_path / "out.ply"
    rc = cli.main(["ply", str(path), "--out", str(ply)])
    assert rc == 0
    raw = ply.read_bytes()
    assert raw.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex 600\n" in raw

    ply_a = tmp_path / "out_ascii.ply"
    rc = cli.main(["ply", str(path), "--out", str(ply_a), "--ascii", "--limit", "10"])
    assert rc == 0
    txt = ply_a.read_text()
    assert "element vertex 10" in txt
    assert txt.count("\n") > 10


def test_cli_stats_and_export_and_compare(written_e57, tmp_path, capsys):
    path, _ = written_e57

    rc = cli.main(["stats", "--decode-source", "synthetic:n=250,seed=4", "--json"])
    assert rc == 0
    st = json.loads(capsys.readouterr().out)
    assert st["count"] == 250

    exported = tmp_path / "exported.e57"
    rc = cli.main([
        "export", "--target", str(path), "--decode-source", f"target:{path}",
        "--out", str(exported), "--verify", "--json",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["readback_exact"] is True
    assert b.inspect_e57(str(exported), decode=True, roundtrip=True,
                          checksums=True)["ok"]

    rc = cli.main(["compare", str(exported), str(path), "--json"])
    assert rc == 0
    cmp = json.loads(capsys.readouterr().out)
    assert cmp["pass"]["exact_replay"] is True


def test_cli_missing_file_returns_error_code(tmp_path):
    rc = cli.main(["inspect", str(tmp_path / "missing.e57"), "--json"])
    assert rc != 0


def test_python_m_blk360tool_help():
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-m", "blk360tool", "--help"],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 0
    assert "colour" in proc.stdout and "thermal" in proc.stdout


def test_cli_filter_preset(written_e57, tmp_path, capsys):
    path, _ = written_e57
    out = tmp_path / "clean_preset.e57"
    rc = cli.main(["filter", str(path), "--preset", "clean", "--out",
                   str(out), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["preset"] == "clean"
    assert rep["readback_exact"] is True
    assert out.exists()


def test_cli_filter_preset_allows_explicit_override(written_e57, tmp_path, capsys):
    path, _ = written_e57
    out = tmp_path / "preset_override.e57"
    rc = cli.main(["filter", str(path), "--preset", "clean",
                   "--range-max", "5.0", "--out", str(out), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["preset"] == "clean"
    assert rep["config"]["range_max"] == 5.0
    pts = b.read_points(str(out))
    assert float(b.point_range(pts).max()) <= 5.0


def test_cli_sane_defaults():
    p = cli.build_parser()
    a = p.parse_args(["filter", "scan.e57"])
    assert a.preset == "clean"
    b_none = p.parse_args(["filter", "scan.e57", "--preset", "none"])
    assert b_none.preset == "none"
    a = p.parse_args(["colour", "scan.e57"])
    assert a.solve_gains is True and a.auto_neutral is True
    assert a.no_lens_distortion is False
    a = p.parse_args(["convert", "scan.bin", "--out", "out.e57"])
    assert a.preset == "clean"
    assert a.auto_calibrate is True
    assert a.solve_gains is True and a.auto_neutral is True
    assert a.colour is None and a.no_lens_distortion is False
    a = p.parse_args(["convert", "scan.bin", "--out", "out.e57", "--no-colour",
                      "--no-auto-calibrate", "--preset", "none"])
    assert a.colour is False and a.auto_calibrate is False and a.preset == "none"
    a = p.parse_args(["panorama", "--seq", "24", "--out", "pano.png"])
    assert a.auto_neutral is True and a.no_lens_distortion is False
    assert a.solve_gains is False and a.hdr is True and a.level is True
    a = p.parse_args(["panorama", "--seq", "24", "--solve-gains"])
    assert a.solve_gains is True
    a = p.parse_args(["inspect", "scan.e57"])
    assert a.checksums is True
    a = p.parse_args(["inspect", "scan.e57", "--no-checksums"])
    assert a.checksums is False
    a = p.parse_args(["undistort", "--out-dir", "out"])
    assert a.format == "jpg" and a.auto_scale is True
    a = p.parse_args(["undistort", "--out-dir", "out", "--no-auto-scale"])
    assert a.auto_scale is False
