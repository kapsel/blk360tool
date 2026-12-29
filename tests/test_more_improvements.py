import json
import os
import struct
import zlib

import numpy as np
import pytest

import blk360tool as b
from blk360tool import cli, colour, commands, core, e57read, image_io, raw


def test_atomic_and_streaming_e57_roundtrip(tmp_path):
    pts = b.synthetic_points(n=5000, seed=3, anomalies=False)
    chunks = [{k: pts[k][i:i + 777] for k in pts}
              for i in range(0, 5000, 777)]
    out = tmp_path / "stream.e57"
    info = b.write_points_e57_stream(str(out), chunks,
                                     scan_name="stream test")
    assert info["file_size"] == os.path.getsize(str(out))
    assert not list(tmp_path.glob("*.part"))
    back = b.read_points(str(out))
    for k in b.REQUIRED_KEYS:
        assert np.array_equal(back[k], pts[k]), k
    # Chunked reader matches full read.
    stream = b.read_points_stream(str(out), blocks_per_chunk=1)
    for k in b.REQUIRED_KEYS:
        assert np.array_equal(stream[k], pts[k]), k
    parts = list(b.iter_e57_points(str(out), blocks_per_chunk=1))
    assert len(parts) >= 2
    assert sum(len(p["X"]) for p in parts) == 5000
    # Atomic writer overwrites cleanly and leaves no temp files.
    b.write_points_e57(str(out), pts)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]


def test_raw_scan_grid_and_custom_grid_decode():
    from test_raw import _synthetic_payload
    g = raw.scan_grid()
    assert g["cols"] == 5400 and g["rows"] >= 2756
    assert abs(g["step"] - 2 * np.pi / 5400) < 1e-15
    payload = _synthetic_payload()
    enc = {
        "a2": np.array([raw.BETA_C0, raw.BETA_C0]),
        "c2": np.array([0.0, 2000.0]),
        "a2u": np.array([raw.BETA_C0, raw.BETA_C0]),
        "a4": np.array([1.2, 1.2]), "c4": np.array([0.0, 2000.0]),
        "a4u": np.array([1.2, 1.2]),
    }
    a = raw.decode_payloads([payload], enc)
    c = raw.decode_payloads([payload], enc, r_grid=3000, c_grid=5400,
                            step=2 * np.pi / 5400)
    for k in a:
        assert np.array_equal(a[k], c[k]), k


def test_calibration_file_loader_and_ml_score_out(written_e57, tmp_path):
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({"delta_beta": 0.0002,
                                    "range_b": [1, 2, 3, 4, 5, 6],
                                    "range_a": 0.0002,
                                    "method": "file"}))
    cal = commands._load_calibration_file(str(cal_file))
    assert len(cal["range_b"]) == 6
    assert abs(cal["beta_c0"] - (raw.BETA_C0 - 0.0002)) < 1e-12
    assert cal["method"] == "file"

    path, _ = written_e57
    score_path = tmp_path / "scores.npz"
    out_path = tmp_path / "target_like.e57"
    rc = cli.main([
        "filter", str(path), "--preset", "target-like",
        "--target-threshold", "1.1", "--target-score-out", str(score_path),
        "--out", str(out_path), "--json",
    ])
    assert rc == 0
    assert score_path.exists()
    z = np.load(score_path)
    assert {"row", "col", "score"} <= set(z.files)
    assert z["score"].shape == z["row"].shape


def test_cli_config_env_defaults_and_log_file(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"raw_dir": "myraw", "target_dir": "mytarget"}))
    monkeypatch.setenv("BLK360TOOL_CONFIG", str(cfg))
    monkeypatch.delenv("BLK360TOOL_RAW_DIR", raising=False)
    monkeypatch.delenv("BLK360TOOL_TARGET_DIR", raising=False)
    p = cli.build_parser()
    ns = p.parse_args(["convert", "x.bin", "--out", "x.e57"])
    assert ns.raw_dir == "myraw" and ns.target_dir == "mytarget"
    log = tmp_path / "run.log"
    rc = cli.main(["--quiet", "--log-file", str(log), "stats",
                   "--decode-source", "synthetic:n=20,seed=1", "--json"])
    assert rc == 0
    assert json.loads(log.read_text())["count"] == 20


def test_cache_command_and_html3d(written_e57, tmp_path, capsys):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "depth_abc.npz").write_bytes(b"x" * 10)
    (cache_dir / "calibration_abc.json").write_bytes(b"y" * 5)
    (cache_dir / "keep.txt").write_text("keep")
    rc = cli.main(["cache", "--dir", str(cache_dir), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["file_count"] == 3 and rep["total_bytes"] == 19
    rc = cli.main(["cache", "--dir", str(cache_dir), "--clean", "--json"])
    assert rc == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["removed"] == 2 and rep2["freed_bytes"] == 15
    assert (cache_dir / "keep.txt").exists()

    path, _ = written_e57
    html = tmp_path / "view.html"
    rc = cli.main(["html3d", str(path), "--out", str(html), "--max-points", "100"])
    assert rc == 0
    txt = html.read_text()
    assert "<canvas" in txt and "DATA=" in txt
    assert len(txt) > 1000


def test_write_png16_rgb_preserves_values(tmp_path):
    rgb = np.array([[[1000, 2000, 3000], [4000, 5000, 6000]]],
                   dtype=np.uint16)
    path = tmp_path / "p16.png"
    image_io.write_png16_rgb(str(path), rgb)
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    ihdr = idat = None
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + ln]
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat = data
        pos += 12 + ln
    assert ihdr[2] == 16 and ihdr[3] == 2
    dec = zlib.decompress(idat)
    # filter byte + big-endian uint16 samples
    assert dec[0] == 0
    vals = struct.unpack(">6H", dec[1:13])
    assert vals == (1000, 2000, 3000, 4000, 5000, 6000)


def test_occlusion_option_runs(written_e57):
    # Smoke test the occlusion flag on synthetic point colouring path.
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.8, 0, 0, 0], [0, 2.4, 0, 0],
                          [0.0, 0.0, -1.0, -1.0], [0, 0, -2.0, 0]]),
           "f4_distortion": None}
    img = np.full((4, 64, 64), 1000, dtype=np.uint16)
    xyz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0],
                    [0.1, 0.0, 1.5]])
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 64, "height": 64,
              "white_balance_r": 1.0, "white_balance_g": 1.0,
              "white_balance_b": 1.0}]
    rgb, w, gains = colour.blend_point_colours(
        xyz, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
        solve_gains=False, neutral=None, occlusion=True)
    assert rgb.shape == (3, 3)
    # Shallow point is visible; far point behind it at same pixel is hidden.
    assert w[0].sum() > 0
    assert w[1].sum() == 0
