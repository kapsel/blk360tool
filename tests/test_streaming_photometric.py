import json
import os

import numpy as np
import pytest

import blk360tool as b
from blk360tool import cli, colour, commands, e57read, image_io, pipeline as PL


def test_multi_scan_e57_write_read_inspect_stream_sample(tmp_path):
    p1 = b.synthetic_points(n=3000, seed=11, anomalies=False)
    p2 = b.synthetic_points(n=800, seed=12, anomalies=False)
    p2["X"] = p2["X"] + 3.5
    path = tmp_path / "multi.e57"
    info = b.write_points_e57_scans(
        str(path), [p1, p2], scan_names=["scan-a", "scan-b"],
        descriptions=["first", "second"])
    assert info["scans"] == 2
    scans = e57read.list_scans(str(path))
    assert [s["name"] for s in scans] == ["scan-a", "scan-b"]
    assert [s["record_count"] for s in scans] == [3000, 800]
    assert scans[0]["data_offset"] == 80 and scans[1]["file_offset"] > scans[0]["data_offset"]
    for i, pts in enumerate((p1, p2)):
        back = b.read_points(str(path), scan_index=i)
        for k in b.REQUIRED_KEYS:
            assert np.array_equal(back[k], pts[k]), k
        stream = e57read.read_points_stream(str(path), scan_index=i,
                                            blocks_per_chunk=1)
        for k in b.REQUIRED_KEYS:
            assert np.array_equal(stream[k], pts[k]), k
        parts = list(e57read.iter_read_points(str(path), scan_index=i,
                                              blocks_per_chunk=1))
        assert len(parts) >= (2 if i == 0 else 1)
    assert len(b.read_e57_scans(str(path))) == 2
    smp = e57read.sample_points(str(path), max_points=100, seed=5,
                                scan_index=1)
    assert len(smp["X"]) == 100 and smp["X"].dtype == np.float32
    full = b.read_points(str(path), scan_index=1)
    for k in b.REQUIRED_KEYS:
        assert set(smp[k].tolist()) <= set(full[k].tolist()) or k in ("row", "col")
    res = b.inspect_e57(str(path), decode=True, checksums=True)
    assert res["ok"], res["errors"]
    assert res["multi_scan"] is True and res["scan_count"] == 2
    assert [s["decoded"]["count"] for s in res["scans"]] == [3000, 800]


def test_streaming_merge_multi_scan_registration_and_ply_cli(tmp_path):
    p1 = b.synthetic_points(n=1000, seed=21, anomalies=False)
    p2 = b.synthetic_points(n=700, seed=22, anomalies=False)
    p2["X"] += 5.0
    p3 = b.synthetic_points(n=300, seed=23, anomalies=False)
    multi = tmp_path / "multi.e57"
    b.write_points_e57_scans(str(multi), [p1, p2], scan_names=["a", "b"])
    single = tmp_path / "single.e57"
    b.write_points_e57(str(single), p3, scan_name="c")
    out = tmp_path / "merged.e57"
    merged, rep = b.merge_point_clouds_streaming(
        [str(multi), str(single)], out_path=str(out), offset_rows=True)
    assert merged is None
    assert rep["streamed"] is True and rep["cloud_count"] == 3
    assert rep["total_points"] == 2000
    offs = [pc["row_offset"] for pc in rep["per_cloud"]]
    assert offs[0] == 0 and offs[1] > 0 and offs[2] > offs[1]
    back = b.read_points(str(out))
    assert len(back["X"]) == 2000
    xyz = np.concatenate([p1["X"], p2["X"], p3["X"]])
    assert np.allclose(back["X"], xyz)
    rows = np.concatenate([p1["row"] + offs[0],
                           p2["row"] + offs[1],
                           p3["row"] + offs[2]])
    assert np.array_equal(back["row"], rows)
    assert b.inspect_e57(str(out), decode=False, checksums=True)["ok"]
    assert e57read.verify_page_checksums(str(out))["ok"]

    # ICP-registration merge (streaming) with multi-scan input expansion.
    out2 = tmp_path / "merged_icp.e57"
    _, rep2 = b.register_and_merge_e57(
        [str(multi), str(single)], out_path=str(out2), icp=False,
        stream_output=True)
    assert rep2.get("streamed") is True
    assert rep2["total_points"] == 2000
    assert len(rep2["registration"]) == 3

    # Global pose-graph registration with streaming output.
    g1 = b.synthetic_points(n=400, seed=31, anomalies=False)
    g2 = g1.copy()
    g2["X"] = g2["X"] + 0.2
    outg = tmp_path / "global.e57"
    _, greps = b.merge_scans_global([g1, g2], out_path=str(outg),
                                    stream_output=True, max_points=300)
    assert greps.get("streamed") is True
    assert greps["total_points"] == 800
    assert len(b.read_points(str(outg))["X"]) == 800

    # CLI merge uses streaming by default when --out is given.
    out_cli = tmp_path / "cli.e57"
    rec = tmp_path / "cli_report.json"
    rc = cli.main(["merge", str(multi), str(single), "--out", str(out_cli),
                   "--report", str(rec)])
    assert rc == 0
    crep = json.loads(rec.read_text())
    assert crep["streamed"] is True and crep["total_points"] == 2000

    # Streaming PLY export with scan selection and limit.
    ply = tmp_path / "scan1.ply"
    rc = cli.main(["ply", str(multi), "--out", str(ply),
                   "--scan-index", "1", "--limit", "120"])
    assert rc == 0
    data = ply.read_bytes()
    assert data.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex 120\n" in data
    header_end = data.index(b"end_header\n") + len(b"end_header\n")
    assert len(data) == header_end + 120 * 19


def test_jpeg_decode_cache_offline_and_cache_clean(tmp_path, monkeypatch,
                                                   capsys):
    monkeypatch.setenv("BLK360TOOL_JPEG_BACKEND", "ffmpeg")   # the cache serves ffmpeg
    cache_dir = tmp_path / "cache"
    p0 = tmp_path / "a.bin"
    p1 = tmp_path / "b.bin"
    p0.write_bytes(b"\xff\xd8" + b"\x00" * 64)
    p1.write_bytes(b"\xff\xd8" + b"\x01" * 64)
    arr0 = np.arange(16, dtype=np.uint16).reshape(4, 2, 2)
    arr1 = arr0 + 2
    cp0 = colour._jpeg_cache_store(str(p0), arr0, cache_dir=str(cache_dir))
    cp1 = colour._jpeg_cache_store(str(p1), arr1, cache_dir=str(cache_dir))
    assert os.path.isfile(cp0) and os.path.isfile(cp1)
    assert os.path.basename(cp0).startswith("jpeg_")
    assert not list(cache_dir.glob("*.part"))

    def no_ffmpeg():
        raise FileNotFoundError("no ffmpeg")

    monkeypatch.setattr(colour, "find_ffmpeg", no_ffmpeg)
    got = colour.decode_jpeg12(str(p0), cache_dir=str(cache_dir))
    assert np.array_equal(got, arr0)
    batch = colour.decode_jpeg12_batch([str(p0), str(p1)], shape=(2, 2),
                                       cache_dir=str(cache_dir))
    assert np.array_equal(batch[0], arr0) and np.array_equal(batch[1], arr1)
    with pytest.raises(RuntimeError):
        colour.decode_jpeg12(str(p0), use_cache=False,
                             cache_dir=str(cache_dir))
    with pytest.raises(RuntimeError):
        colour.decode_jpeg12_batch([str(p0), str(p1)], shape=(2, 2),
                                   use_cache=False, cache_dir=str(cache_dir))

    # Cache command reports and cleans jpeg_ artifacts.
    rc = cli.main(["cache", "--dir", str(cache_dir), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["file_count"] == 2
    rc = cli.main(["cache", "--dir", str(cache_dir), "--clean", "--json"])
    assert rc == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["removed"] == 2
    assert not list(cache_dir.glob("jpeg_*.npz"))


def test_photometric_profile_fit_apply_and_target_matching(tmp_path):
    rng = np.random.default_rng(4)
    src = rng.integers(0, 210, size=(4000, 3), dtype=np.uint8)
    x = src.astype(np.float64)
    tgt = np.clip(np.round((x ** 0.92) / (255.0 ** 0.92) * 255.0
                           * 1.08 + np.array([4.0, -3.0, 7.0])),
                  0, 255).astype(np.uint8)
    prof = b.fit_photometric_profile(src, tgt, max_samples=3000)
    assert prof["kind"] == "photometric_profile_v1"
    assert prof["metrics"]["after"]["rmse_rgb"] < prof["metrics"]["before"]["rmse_rgb"]
    out = b.apply_photometric_profile(src, prof)
    assert out.shape == src.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - tgt.astype(int)).mean() < 2.0

    # Target points matched by row/col cells (not raw index order).
    perm = rng.permutation(500)
    tpts = {
        "row": np.arange(500, dtype=np.int64),
        "col": np.full(500, 7, dtype=np.int64),
        "R": tgt[perm, 0], "G": tgt[perm, 1], "B": tgt[perm, 2],
    }
    prof2 = b.fit_photometric_profile_to_target(
        src[perm], tpts, ours_row=np.arange(500), ours_col=np.full(500, 7))
    assert prof2["metrics"]["cell_matched"] == 500
    assert prof2["metrics"]["after"]["rmse_rgb"] < 3.0

    p = tmp_path / "profile.json"
    commands._write_profile_json(str(p), prof)
    loaded = commands._load_photometric_profile(str(p))
    assert loaded["kind"] == "photometric_profile_v1"
    assert np.array_equal(b.apply_photometric_profile(src[:20], loaded),
                          out[:20])

    graded = image_io.apply_colour_grade(src[:50], gamma=0.9, contrast=1.1,
                                         saturation=0.8, brightness=5)
    assert graded.shape == (50, 3)


def test_photometric_and_calibrate_cli_options():
    parser = cli.build_parser()
    ns = parser.parse_args([
        "colour", "x.e57", "--tune-photometric", "--photometric-out",
        "p.json", "--gamma", "0.9", "--contrast", "1.1",
        "--saturation", "0.9", "--brightness", "4",
        "--tone-map", "filmic", "--tone-exposure", "1.2"])
    assert ns.tune_photometric is True and ns.gamma == 0.9
    assert ns.tone_map == "filmic"
    ns = parser.parse_args([
        "convert", "x.bin", "--out", "x.e57", "--photometric-profile",
        "p.json", "--tune-photometric", "--gamma", "1.2"])
    assert ns.photometric_profile == "p.json" and ns.tune_photometric
    ns = parser.parse_args([
        "calibrate", "x.bin", "--refine", "--scan-index", "1",
        "--multi", "--no-refine"])
    assert ns.scan_index == 1 and ns.multi is True and ns.refine is False
    ns = parser.parse_args(["ply", "x.e57", "--scan-index", "2"])
    assert ns.scan_index == 2
    ns = parser.parse_args(["merge", "a.e57", "b.e57", "--no-stream"])
    assert ns.no_stream is True


def test_fit_calibration_multiscan_aggregates(monkeypatch, tmp_path):
    calls = []

    def fake_fit(bin_path, target_path=None, target_points=None, *,
                 scan_index=None, refine=False, scan_id=None,
                 refine_max_iter=3):
        calls.append((bin_path, target_path, scan_index, refine))
        k = 0 if scan_index in (None, 0) else 1
        rb = [(-22.0 - k) + i * 0.01 for i in range(6)]
        return {
            "range_a": 0.000228658 + k * 1e-9,
            "range_b": rb,
            "beta_c0": 2.7602 - k * 1e-4,
            "delta_beta": k * 1e-4,
            "range_residual_rms_m": 1e-7 if k == 0 else 2e-7,
            "beta_residual_rms_rad": 1e-8,
            "method": "target_refined" if refine else "target_fit",
            "target_scan_index": scan_index,
        }

    monkeypatch.setattr(PL, "fit_calibration_from_files", fake_fit)
    bundle = b.fit_calibration_multiscan(
        [("b0", "t0"), {"bin": "b1", "target": "t1", "scan_index": 1}],
        refine=True)
    assert bundle["count"] == 2
    assert len(bundle["scans"]) == 2
    assert bundle["delta_beta_mean"] == pytest.approx(5e-5)
    assert bundle["delta_beta_std"] == pytest.approx(5e-5)
    assert len(bundle["range_b_mean"]) == 6
    assert bundle["range_residual_rms_m_max"] == pytest.approx(2e-7)
    assert calls == [("b0", "t0", None, True), ("b1", "t1", 1, True)]


def test_choose_target_scan_index(tmp_path):
    p1 = b.synthetic_points(n=50, seed=1, anomalies=False)
    p2 = b.synthetic_points(n=60, seed=2, anomalies=False)
    path = tmp_path / "multi.e57"
    b.write_points_e57_scans(str(path), [p1, p2],
                             scan_names=["scan100", "scan200"])
    assert PL._choose_target_scan_index(str(path), "200") == 1
    assert PL._choose_target_scan_index(str(path), "999") == 0
