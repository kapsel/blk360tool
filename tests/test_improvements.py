import json
import os
import struct
import zlib

import numpy as np
import pytest

import blk360tool as b
from blk360tool import cli, colour, core, pipeline as PL, pano_extras as px
from blk360tool import raw as rawmod
from blk360tool.tools import find_ffmpeg


def test_proto_parser_shared_between_core_and_colour():
    blob = bytes([0x08, 0x96, 0x01, 0x12, 0x03, 1, 2, 3, 0x1D, 1, 2, 3, 4])
    assert core.parse_proto(blob) == colour._parse_pb(blob)
    with pytest.raises(ValueError):
        core.parse_proto(b"\x00")


def test_crc_and_corrupt_raw_payload_fuzz():
    assert b.crc32c(b"123456789") == 0xE3069283
    import random
    rng = random.Random(1234)
    for _ in range(200):
        n = rng.randrange(0, 80)
        payload = bytes(rng.randrange(256) for _ in range(n))
        try:
            hdr, L, V = rawmod.tokenize_payload(payload)
        except ValueError:
            continue
        assert len(hdr) == 17
        assert len(L) == len(V)
    # malformed short/truncated payloads must raise ValueError, not crash
    for bad in (b"", b"\x00" * 16, b"\x00" * 17 + b"\x00"):
        with pytest.raises(ValueError):
            rawmod.tokenize_payload(bad)


def test_invalid_state_collection_and_target_like_removes_pockets():
    c0 = rawmod.BETA_C0
    enc = {
        "a2": np.array([c0, c0]), "c2": np.array([0.0, 2000.0]),
        "a2u": np.array([c0, c0]), "a4": np.array([1.2, 1.2]),
        "c4": np.array([0.0, 2000.0]), "a4u": np.array([1.2, 1.2]),
    }
    # 3x3 grid points around a candidate centre.
    rows = np.array([10, 10, 10, 11, 11, 11, 12, 12, 12], dtype=np.int64)
    cols = np.array([20, 21, 22, 20, 21, 22, 20, 21, 22], dtype=np.int64)
    pts = {
        "X": np.ones(9, dtype=np.float32) * 2.0,
        "Y": np.zeros(9, dtype=np.float32),
        "Z": np.zeros(9, dtype=np.float32),
        "I": np.ones(9, dtype=np.float32) * 0.2,
        "R": np.zeros(9, dtype=np.uint8),
        "G": np.zeros(9, dtype=np.uint8),
        "B": np.zeros(9, dtype=np.uint8),
        "row": rows, "col": cols,
    }
    # Two invalid S=255 cells above the centre cell.
    out, rep = PL.apply_target_like_filter(
        pts, invalid_s_cells={"row": [10, 10], "col": [20, 22]})
    assert rep["invalid_state_used"] is True
    cell_set = set(zip(out["row"].tolist(), out["col"].tolist()))
    assert (11, 21) not in cell_set
    out2, rep2 = PL.apply_target_like_filter(pts)
    assert rep2["invalid_state_used"] is False
    # Model diagnostics / invalid-state extraction keys.
    p = _tiny_payload_for_contract()
    res = rawmod.decode_payloads([p], enc, return_model=True,
                                 collect_invalid_state=True)
    assert "S" in res and "valid_s" in res
    assert "s255_row" in res and "s255_col" in res
    fit = rawmod.fit_scan_calibration([p], enc, res, min_group_points=1)
    assert len(fit["group_counts"]) == 6
    assert isinstance(fit["partial"], bool)
    assert isinstance(fit["beta_residual_rms_rad"], float)


def _tiny_payload_for_contract():
    T0 = 500
    base = 615
    full40 = T0 * 16
    X = (T0 + base) & 0xFFF
    U = 100000
    S = 30
    state = (U << 8) | S
    H = (state & ((1 << 27) - 1))
    H |= (0 & 3) << 37
    H |= 1 << 39
    H |= (state & ((1 << 27) - 1)) << 41
    H |= X << 68
    return (full40.to_bytes(5, "little") + b"\x00" + bytes([0x10])
            + H.to_bytes(10, "little") + b"\x01\x00")


def _make_png_rows(w, h, rows_with_filters):
    raw_rows = b""
    for ft, row in rows_with_filters:
        raw_rows += bytes([ft]) + np.asarray(row, dtype=np.uint8).tobytes()
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw_rows)) + chunk(b"IEND", b""))


def test_png_reader_all_filter_types(tmp_path):
    w, h = 4, 5
    orig = np.arange(h * w * 3, dtype=np.int64).reshape(h, w * 3) % 251
    rows = []
    prev = np.zeros(w * 3, dtype=np.int64)
    for y in range(h):
        row = orig[y]
        ft = [0, 1, 2, 3, 4][y]
        enc = np.zeros(w * 3, dtype=np.int64)
        if ft == 0:
            enc = row.copy()
        elif ft == 1:
            enc = row.copy()
            enc[3:] = (row[3:] - row[:-3]) & 255
        elif ft == 2:
            enc = (row - prev) & 255
        elif ft == 3:
            for x in range(w * 3):
                left = row[x - 3] if x >= 3 else 0
                enc[x] = (row[x] - ((left + prev[x]) >> 1)) & 255
        else:
            for x in range(w * 3):
                a = row[x - 3] if x >= 3 else 0
                bb = prev[x]
                c = prev[x - 3] if x >= 3 else 0
                p0 = a + bb - c
                pa, pb, pc = abs(p0 - a), abs(p0 - bb), abs(p0 - c)
                pr = a if (pa <= pb and pa <= pc) else (bb if pb <= pc else c)
                enc[x] = (row[x] - pr) & 255
        rows.append((ft, enc))
        prev = row
    path = tmp_path / "filters.png"
    path.write_bytes(_make_png_rows(w, h, rows))
    got = colour.read_png_rgb(str(path))
    assert np.array_equal(got,
                          orig.reshape(h, w, 3).astype(np.uint8))


def test_ffmpeg_resolution_env_and_missing(tmp_path, monkeypatch):
    fake = tmp_path / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    fake.write_bytes(b"#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("BLK360TOOL_FFMPEG", str(fake))
    assert find_ffmpeg() == str(fake)
    monkeypatch.delenv("BLK360TOOL_FFMPEG", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("_MEIPASS", raising=False)
    assert find_ffmpeg(required=False) is None
    with pytest.raises(FileNotFoundError):
        find_ffmpeg()


def test_thermal_radiometric_fit_recovers_affine_offset():
    rng = np.random.default_rng(7)
    ref = rng.uniform(37000, 46000, size=2000)
    raw = (ref - 300.0) / 1.04  # ref = 1.04 * raw + 300
    gain, offset = px._estimate_thermal_radiometric(
        raw, ref, max_gain_dev=0.2, max_offset=1000.0)
    assert abs(gain - 1.04) < 0.01
    assert abs(offset - 300.0) < 50.0
    # Fewer than 8 overlap samples -> identity.
    assert px._estimate_thermal_radiometric([1, 2], [1, 2]) == (1.0, 0.0)


def test_tiled_panorama_matches_full_render(monkeypatch):
    cal = {
        "R": np.eye(3), "t": np.zeros(3),
        "P": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "vignette_grid": None,
    }
    W, H = 32, 16
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[..., 0] = 120
    img[..., 1] = 80
    img[..., 2] = 40
    metas = [{"cam_id": 1, "azimuth": 0.0}]
    cams = {1: cal}
    from blk360tool import panorama as pano_mod
    monkeypatch.setattr(
        pano_mod, "_prepare_panorama_photos",
        lambda *a, **k: (metas, [img], cams, None))
    seq = {"cameras": cams}
    kw = dict(width=W, height=H, solve_gains=False, neutral=None,
              Q=np.eye(3), head_sign=1.0)
    full, cov_f, rep_f = colour.render_panorama(seq, [{}], "unused", **kw)
    tiled, cov_t, rep_t = colour.render_panorama(
        seq, [{}], "unused", tile_rows=5, **kw)
    assert rep_f["tiled"] is False and rep_t["tiled"] is True
    assert np.array_equal(full, tiled)
    assert np.array_equal(cov_f, cov_t)
    kw_auto = dict(kw)
    kw_auto.pop("neutral", None)
    auto_f, _, _ = colour.render_panorama(
        seq, [{}], "unused", neutral="auto", **kw_auto)
    auto_t, _, _ = colour.render_panorama(
        seq, [{}], "unused", neutral="auto", tile_rows=5, **kw_auto)
    assert np.array_equal(auto_f, auto_t)


def _flat_panorama(monkeypatch, img, **kw):
    """Panorama of one photo with the given camera colours (H, W, 3)."""
    from blk360tool import panorama as pano_mod
    cams = {1: {"R": np.eye(3), "t": np.zeros(3), "P": np.eye(3),
                "vignette_grid": None}}
    monkeypatch.setattr(
        pano_mod, "_prepare_panorama_photos",
        lambda *a, **k: ([{"cam_id": 1, "azimuth": 0.0}], [img], cams, None))
    args = dict(width=128, height=64, Q=np.eye(3), head_sign=1.0, neutral="auto")
    args.update(kw)
    return colour.render_panorama({"cameras": cams}, [{}], "unused", **args)


def test_panorama_colours_are_finished_like_point_colours(monkeypatch):
    # A grey scene with a colour cast: dark, mid and bright patches.
    grey = np.repeat([200.0, 400.0, 400.0, 900.0], 8)[None, :, None]
    img = (np.ones((16, 1, 1)) * grey * [1.2, 1.0, 0.8]).astype(np.float32)
    rgb, cov, rep = _flat_panorama(monkeypatch, img)
    cam = img.reshape(-1, 3)
    gains = colour.auto_neutral_gains(cam)
    assert np.allclose(rep["neutral_used"], gains, rtol=0.02)
    assert rep["neutral_strength"] == 1.0 and rep["neutral_fallback"] == 0.0
    assert rep["exposure"] == pytest.approx(
        colour.auto_exposure(cam * gains), rel=0.02)
    seen = rgb[cov].astype(int)
    assert np.ptp(seen, axis=1).max() <= 2                 # the cast is gone
    want = 255 * float(colour.srgb_encode(colour.MID_GREY))
    assert abs(np.median(seen) - want) <= 2                # mid grey, sRGB


def test_panorama_colours_do_not_depend_on_size_or_crop(monkeypatch):
    ramp = np.linspace(100, 1500, 16)[:, None, None]
    img = (np.ones((1, 32, 1)) * ramp * [1.1, 1.0, 0.7]).astype(np.float32)
    _, _, full = _flat_panorama(monkeypatch, img)
    for kw in ({"width": 64, "height": 32}, {"lat_min": 50.0, "lat_max": 80.0},
               {"blend_mode": "dominant"}):
        _, _, rep = _flat_panorama(monkeypatch, img, **kw)
        assert rep["neutral_used"] == full["neutral_used"]
        assert rep["exposure"] == full["exposure"]


def test_panorama_is_seen_from_the_scanner_and_follows_the_rotation(monkeypatch):
    # Photo: red left, blue right, green only in the upper half.
    img = np.full((32, 32, 3), 100.0, dtype=np.float32)
    img[:, :16, 0] = 900
    img[:, 16:, 2] = 900
    img[:16, :, 1] = 900
    # The camera looks along z with x right and y down; the picture's frame has
    # x ahead (middle column), y left and z up.
    ahead = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rgb, cov, rep = _flat_panorama(monkeypatch, img, rotation=ahead,
                                   neutral=(1.0, 1.0, 1.0))
    assert rep["rotated"] is True and cov[32, 64]
    left, right = rgb[36, 56].astype(int), rgb[36, 72].astype(int)
    assert left[0] > left[2] + 50 and right[2] > right[0] + 50
    assert rgb[28, 56, 1] > int(rgb[36, 56, 1]) + 50


def test_cube_faces_and_stereographic_view_match_the_panorama_direction():
    dirs = px._pano_directions(256, 128).reshape(128, 256, 3)
    picture = np.round((dirs + 1) * 127.5).astype(np.uint8)
    faces = px.equirect_to_cubemap(picture, face_size=32)
    ahead = faces["+X"].astype(int)
    assert abs(ahead[16, 16] - [255, 127, 127]).max() <= 6
    assert ahead[16, 2, 1] > 200 and ahead[16, 29, 1] < 55       # +Y on the left
    assert ahead[2, 16, 2] > 200 and ahead[29, 16, 2] < 55       # +Z at the top
    view, _ = px.equirect_to_stereographic(picture, size=64, fov_deg=120.0)
    assert view[32, 4, 1] > 200 and view[32, 59, 1] < 55


def test_panorama_linear_output_keeps_the_fixed_scale(monkeypatch):
    monkeypatch.setattr(colour, "OUTPUT", "linear")
    img = np.full((16, 32, 3), 500.0, dtype=np.float32)
    rgb, cov, rep = _flat_panorama(monkeypatch, img, neutral=(1.0, 1.0, 1.0),
                                   scale=0.2)
    assert rep["exposure"] is None
    assert np.all(rgb[cov] == 100)


@pytest.mark.parametrize("mode", ["reinhard", "filmic"])
def test_panorama_tone_map_keeps_order_and_range(monkeypatch, mode):
    ramp = np.linspace(50, 4000, 32)[None, :, None]
    img = (np.ones((16, 1, 3)) * ramp).astype(np.float32)
    kw = dict(neutral=(1.0, 1.0, 1.0))
    plain, cov, _ = _flat_panorama(monkeypatch, img, **kw)
    mapped, _, _ = _flat_panorama(monkeypatch, img, tone_map=mode, **kw)
    plain, mapped = plain[cov][:, 1].astype(int), mapped[cov][:, 1].astype(int)
    means = [mapped[plain == level].mean() for level in np.unique(plain)]
    assert (np.diff(means) >= 0).all()                     # brighter stays brighter
    assert np.ptp(mapped) > 100


def test_gravity_assisted_registration_and_isolated_report():
    pts = b.synthetic_points(n=500, seed=8, anomalies=False)
    ca, sa = np.cos(0.1), np.sin(0.1)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
    R = b.rot_z(0.25) @ Rx
    t = np.array([0.3, 0.1, -0.2])
    moved = b.transform_points(pts, R, t)
    up = np.array([0.0, 0.0, 1.0])
    up_moved = R @ up
    rep = b.global_register_scans(
        [pts, moved], max_points=500, min_overlap=0.05,
        loop_closure=False, gravity_ups=[up, up_moved])
    assert rep["num_components"] == 1
    assert rep["params"]["gravity_ups_used"] is True
    assert all(e["gravity_used"] for e in rep["edges"])

    single = b.global_register_scans([pts], max_points=100)
    assert single["isolated_clouds"] == [0]
    assert single["warnings"]


def test_e57_large_roundtrip_and_scan_naming(tmp_path):
    pts = b.synthetic_points(n=20000, seed=12, anomalies=False)
    path = tmp_path / "large.e57"
    info = b.write_points_e57(str(path), pts, scan_name="Synthetic scan")
    assert info["file_size"] > 0
    got = b.read_points(str(path))
    assert np.array_equal(got["X"], pts["X"])
    assert np.array_equal(got["I"], pts["I"])
    res = b.inspect_e57(str(path), decode=True, roundtrip=True, checksums=True)
    assert res["ok"] and res["payload_roundtrip_identical"]
    xml_txt = b.read_e57_xml(str(path))
    if isinstance(xml_txt, bytes):
        xml_txt = xml_txt.decode("utf-8", "replace")
    assert "Synthetic scan" in xml_txt


def test_bundled_target_filter_model_pointonly():
    pts = b.synthetic_points(n=400, seed=21, anomalies=False)
    out, rep = b.apply_target_filter(pts)
    assert rep["approximate"] is True
    assert rep["model"] in ("target_filter_pointonly", "target_filter_full")
    assert rep["input_points"] == 400
    assert len(out["X"]) == rep["output_points"]
    scores = b.score_target_filter(pts)
    assert scores.shape == (400,) and float(scores.min()) >= 0.0


def test_decode_jpeg12_batch_uses_concat_and_falls_back(tmp_path, monkeypatch):
    from types import SimpleNamespace
    paths = []
    for k in range(3):
        p = tmp_path / f"img{k}.bin"
        p.write_bytes(b"\xff\xd8" + b"\x00" * 100)
        paths.append(str(p))
    shape = (2, 2)
    arr0 = (np.arange(16, dtype=np.uint16).reshape(4, 2, 2) % 17)
    arr1 = (arr0 + 3) % 17
    raw = []
    for a in (arr0, arr1):
        raw.append((a.astype("<u2") << 4).tobytes())
    calls = []

    def fake_run(cmd, capture_output=False):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=raw[0] + raw[1],
                               stderr=b"")

    monkeypatch.setenv("BLK360TOOL_JPEG_BACKEND", "ffmpeg")
    monkeypatch.setattr(colour, "find_ffmpeg", lambda: "/fake/ffmpeg")
    monkeypatch.setattr(colour.subprocess, "run", fake_run)
    out = colour.decode_jpeg12_batch(paths[:2], shape=shape, use_cache=False)
    assert len(calls) == 1
    assert calls[0][0] == "/fake/ffmpeg"
    assert "-f" in calls[0] and "concat" in calls[0]
    assert np.array_equal(out[0], arr0) and np.array_equal(out[1], arr1)

    # A failing batch falls back to per-file decode_jpeg12.
    monkeypatch.setattr(
        colour.subprocess, "run",
        lambda cmd, capture_output=False: SimpleNamespace(
            returncode=1, stdout=b"", stderr=b"bad"))
    monkeypatch.setattr(colour, "decode_jpeg12", lambda p: os.path.basename(p))
    fb = colour.decode_jpeg12_batch(paths[:2], shape=shape, use_cache=False)
    assert fb == ["img0.bin", "img1.bin"]
    # Tracking that decode_jpeg12_batch is re-exported at package root.
    assert b.decode_jpeg12_batch is colour.decode_jpeg12_batch


def test_crc32c_pages_vectorised_matches_scalar_and_mismatches(tmp_path):
    from blk360tool.e57write import crc32c_pages
    rng = np.random.default_rng(123)
    buf = bytearray(rng.integers(0, 256, size=4 * 1024, dtype=np.uint8).tobytes())
    vec = crc32c_pages(memoryview(buf))
    scalar = np.array([b.crc32c(memoryview(buf)[o:o + 1020])
                       for o in range(0, len(buf), 1024)], dtype=np.uint32)
    assert np.array_equal(vec, scalar)
    b.stamp_page_checksums(buf)
    for o in range(0, len(buf), 1024):
        assert int.from_bytes(buf[o + 1020:o + 1024], "big") == \
            b.crc32c(buf[o:o + 1020])
    path = tmp_path / "pages.e57"
    path.write_bytes(buf)
    ck = b.verify_page_checksums(str(path))
    assert ck["ok"] and ck["pages"] == 4 and ck["mismatch_count"] == 0

    bad = bytearray(buf)
    bad[1024 + 10] ^= 0x80  # data byte in page 1
    bad_path = tmp_path / "bad.e57"
    bad_path.write_bytes(bad)
    ck = b.verify_page_checksums(str(bad_path))
    assert not ck["ok"] and ck["mismatch_count"] == 1
    assert ck["first_mismatches"][0][0] == 1
    assert ck["first_mismatches"][0][3] == "mismatch"
    ck_limited = b.verify_page_checksums(str(bad_path), max_pages=1)
    assert ck_limited["checked_pages"] == 1 and ck_limited["ok"]

    short = tmp_path / "short.e57"
    short.write_bytes(bytes(1024 + 10))
    ck_short = b.verify_page_checksums(str(short))
    assert not ck_short["ok"] and not ck_short["size_aligned_1024"]
    assert ck_short["first_mismatches"][-1][3] == "short page"


def test_registration_prescreen_and_reports():
    from blk360tool.registration_global import _pair_prescreen
    keep, score = _pair_prescreen(
        {"diag": 1.0, "desc_hist": np.array([1.0, 0.0])},
        {"diag": 1.0, "desc_hist": np.array([0.0, 1.0])})
    assert keep is False and score == 0.0
    keep2, score2 = _pair_prescreen(
        {"diag": 1.0, "desc_hist": np.array([0.8, 0.2])},
        {"diag": 1.0, "desc_hist": np.array([0.5, 0.5])})
    assert keep2 is True and score2 == 0.7

    pts = b.synthetic_points(n=300, seed=3, anomalies=False)
    scaled = dict(pts)
    for k in ("X", "Y", "Z"):
        scaled[k] = pts[k].astype(np.float64) * 1e-4
    rep = b.global_register_scans([pts, scaled], max_points=300)
    assert rep["prescreened_pairs"] == 1
    assert rep["params"]["prescreen"] is True
    assert rep["num_components"] == 2
    assert rep["isolated_clouds"] == [0, 1]
    assert rep["edges"] == []


def test_module_splits_reexport_public_api():
    from blk360tool import (
        cli, colour, commands, core, filters, image_io, panorama,
        registration_global,
    )
    assert colour.render_panorama is panorama.render_panorama
    assert colour.build_panorama_depth_grid is \
        panorama.build_panorama_depth_grid
    assert colour.write_png_rgb is image_io.write_png_rgb
    assert colour.read_png_rgb is image_io.read_png_rgb
    assert colour.tone_map_rgb is image_io.tone_map_rgb
    assert core.apply_filters is filters.apply_filters
    assert core.normalize_points is filters.normalize_points
    assert core.point_stats is filters.point_stats
    assert core.REQUIRED_KEYS is filters.REQUIRED_KEYS
    assert cli.cmd_convert is commands.cmd_convert
    assert cli.add_filter_args is commands.add_filter_args
    assert hasattr(registration_global, "global_register_scans")


def test_lens_distortion_projection_inverse_and_undistort():
    c = np.array([1.0, -0.5, 0.002, -0.003, 0.5, 0.8, 0.0, 0.0, -2.0, 3.0])
    P = np.array([[1.8, 0.0, 0.0, 0.0],
                  [0.0, 2.4, 0.0, 0.0],
                  [0.02, -0.01, -1.0, -1.0],
                  [0.0, 0.0, -2.0, 0.0]])
    R = np.eye(3)
    t = np.zeros(3)
    pts = np.array([[0.0, 0.0, 1.0], [0.35, -0.25, 1.0],
                    [-0.4, 0.3, 1.2]], dtype=np.float64)
    base = b.project_points(pts, R, t, P, 1296, 972)
    dist = b.project_points(pts, R, t, P, 1296, 972, distortion=c)
    off = b.project_points(pts, R, t, P, 1296, 972, distortion=c,
                           apply_distortion=False)
    assert np.allclose(base["u"], off["u"])
    assert abs(dist["u"][0] - base["u"][0]) < 1e-9
    assert abs(dist["u"][1] - base["u"][1]) > 0.5
    # lens_bend_inverse undoes lens_bend.
    x = np.array([0.0, 0.2, -0.3, 0.4])
    y = np.array([0.0, -0.1, 0.25, 0.2])
    xd, yd = b.lens_bend(x, y, c)
    xu, yu = b.lens_bend_inverse(xd, yd, c)
    assert np.allclose(xu, x, atol=1e-7) and np.allclose(yu, y, atol=1e-7)

    # Rectify a synthetic 4-plane JPEG-like image; output keeps layout/dtype
    # and full-FOV auto-scale gives near-complete coverage.
    yy, xx = np.mgrid[0:60, 0:80]
    img = np.stack([(xx + yy * 2 + k * 10) * 20 + 100 for k in range(4)]).astype(np.uint16)
    cal = {"P": P, "f4_distortion": c}
    rect, cov = b.undistort_image(img, cal)
    assert rect.shape == img.shape and rect.dtype == np.uint16
    assert cov.shape == (60, 80) and float(cov.mean()) > 0.94
    rect_hwc, cov2 = b.undistort_image(img.transpose(1, 2, 0), cal)
    assert rect_hwc.shape == (60, 80, 4)
    assert np.array_equal(rect_hwc, rect.transpose(1, 2, 0))
    assert np.array_equal(cov2, cov)
