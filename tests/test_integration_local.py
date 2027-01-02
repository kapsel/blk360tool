"""Optional integration tests against a local capture dataset.

Skipped unless ``BLK360TOOL_LOCAL_TESTS=1`` and both ``raw/`` and ``target/``
exist at the repository root.  These tests exercise the real data without
being part of the offline CI suite.
"""
import os

import numpy as np
import pytest

import blk360tool as b
from blk360tool import colour as acl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
TARGET = os.path.join(ROOT, "target")
LOCAL = os.environ.get("BLK360TOOL_LOCAL_TESTS") == "1"
pytestmark = pytest.mark.skipif(
    not (LOCAL and os.path.isdir(RAW) and os.path.isdir(TARGET)),
    reason="set BLK360TOOL_LOCAL_TESTS=1 with local raw/ and target/ data",
)

NORMAL = os.path.join(TARGET, "blk360_seq024_scan1771.e57")
THERMAL = os.path.join(TARGET, "blk360_seq024_scan1771_thermal.e57")


def test_local_seq024_inspect_roundtrip_checksums(tmp_path):
    for path in (NORMAL, THERMAL):
        res = b.inspect_e57(path, decode=True, roundtrip=True, checksums=True)
        assert res["ok"], res["errors"]
        assert res["payload_roundtrip_identical"] is True
        assert res["page_checksums"]["ok"] is True
        assert res["field_widths"] == {"row_bits": 12, "col_bits": 13}
        assert res["blocks"]["trailing_bytes"] == 0
        assert res["xml"]["recordCount"] == res["decoded"]["count"]


def test_local_filter_and_write_roundtrip(tmp_path):
    pts = b.read_points(NORMAL)
    cfg = b.default_filter_config(
        range_min=0.01, range_max=7.51, drop_zero_intensity=True,
        far_cluster_gap=0.5, duplicate_policy="first",
    )
    fp, rep = b.apply_filters(pts, cfg)
    assert rep["input_count"] == 6476266
    assert rep["output_count"] == 6451162
    out = tmp_path / "clean.e57"
    b.write_points_e57(str(out), fp, xml_template_path=NORMAL)
    res = b.inspect_e57(str(out), decode=False, roundtrip=False, checksums=True)
    assert res["ok"], res["errors"]


def test_local_raw_type9_decode_matches_target():
    # The calibration comes from the capture alone; this reference uses one
    # mirror offset per scan.
    pts = b.decode_from_raw(os.path.join(RAW, "dataentry_1771.bin"),
                            geometry="single_offset")
    tgt = b.read_points(NORMAL)
    pc = pts["row"] * 5400 + pts["col"]
    tc = tgt["row"] * 5400 + tgt["col"]
    u_p, st_p, _ = np.unique(pc, return_index=True, return_counts=True)
    u_t, st_t, _ = np.unique(tc, return_index=True, return_counts=True)
    # Raw decode covers every target cell; target-side filter removes extras.
    assert len(np.setdiff1d(u_t, u_p)) == 0
    common, ip, it = np.intersect1d(u_p, u_t, return_indices=True)
    p_idx = st_p[ip]
    t_idx = st_t[it]
    xyz = np.stack([pts[k][p_idx] - tgt[k][t_idx] for k in ("X", "Y", "Z")])
    assert float(np.abs(xyz).max()) < 1e-4
    assert float(np.abs(pts["I"][p_idx] - tgt["I"][t_idx]).max()) < 1e-5


def test_local_colour_alignment_seams_and_thermal_coverage():
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    items = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 24]
    photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    thermal = [d for d in items if d["kind"] == "thermal" and d.get("photo")]

    pts = acl.read_e57_points(NORMAL)
    n = 200000
    xyz = np.stack([pts["X"][:n], pts["Y"][:n], pts["Z"][:n]], axis=1).astype(np.float64)
    target_rgb = np.stack([pts["R"][:n], pts["G"][:n], pts["B"][:n]], axis=1)
    rgb, weights, gains, metas = acl.recolour_points(
        xyz, seq, photos, RAW, Q=acl.Q_EXACT, mirror_u=True,
        feather=0.10, solve_gains=False,
    )
    coloured = weights.sum(1) > 0
    assert coloured.mean() > 0.9
    dom = np.argmax(weights, axis=1)
    # No camera sees the spot straight overhead; its black edge is no seam.
    seam = acl.seam_metric_grid(rgb[coloured], dom[coloured],
                                pts["row"][:n][coloured], pts["col"][:n][coloured])
    assert seam["n_boundary"] > 0 and seam["n_same"] > 0
    assert seam["ratio"] < 1.0
    err = np.abs(rgb.astype(int) - target_rgb.astype(int))[coloured]
    assert err.mean() < 30.0

    th_pts = acl.read_e57_points(THERMAL)
    tgt_col = ~((th_pts["R"][:n] == 96) & (th_pts["G"][:n] == 96)
                & (th_pts["B"][:n] == 96))
    th_rgb, seen = acl.thermal_colours(xyz, seq, thermal, RAW)
    assert abs(seen.mean() - tgt_col.mean()) < 0.05


def _photo_offset(xyz, target_rgb, seq, entry, step=4, reach=32):
    """Where the reference colours fit one photo best, as an offset from the
    projected position: (columns, rows, correlation there, correlation at 0),
    or None if the points cover too little of the photo to tell."""
    meta = entry["photo"]
    # the way the converter works by default: photo and camera both mirrored
    cal = acl.mirror_calibrations(seq["cameras"])[meta["cam_id"]]
    R, t = acl.camera_pose(cal, meta["azimuth"])
    pr = acl.project_points(xyz, R, t, cal["P"], 1296, 972,
                            distortion=cal["f4_distortion"])
    inner = (pr["inside"] & (np.abs(pr["u"] - 648) < 600) & (np.abs(pr["v"] - 486) < 440))
    ii = np.flatnonzero(inner)
    u, v = pr["u"][ii], pr["v"][ii]
    img = acl.decode_jpeg12(os.path.join(RAW, f"dataentry_{entry['entry_id']}.bin"))
    photo = np.log(img[1, :, ::-1].astype(np.float32) + 20)
    ref = np.log(target_rgb[ii].astype(float) @ [0.3, 0.6, 0.1] + 6)
    # only the detail: differences to the mean of a 48-pixel tile
    tile = (v // 48).astype(int) * 27 + (u // 48).astype(int)
    n = np.bincount(tile, minlength=27 * 21)
    if (n > 10).sum() < 300:                            # of 567 tiles
        return None
    n = np.maximum(n, 1)

    def detail(x):
        return x - (np.bincount(tile, x, 27 * 21) / n)[tile]

    a = detail(ref)
    best, at_zero = (0, 0, -1.0), None
    for dv in range(-reach, reach + 1, step):
        for du in range(-reach, reach + 1, step):
            b_ = detail(photo[(v + dv).astype(int), (u + du).astype(int)].astype(float))
            c = float((a * b_).sum() / np.sqrt((a * a).sum() * (b_ * b_).sum()))
            if (du, dv) == (0, 0):
                at_zero = c
            if c > best[2]:
                best = (du, dv, c)
    return best + (at_zero,)


def test_local_photos_land_on_the_right_points():
    """Up to 0.2.3 the photos were 20 to 50 pixels (about 20 mrad) off."""
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    items = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 24]
    batches = acl.photo_batches([d for d in items if d["kind"] == "photo"])
    pts = acl.read_e57_points(NORMAL)
    sub = np.random.default_rng(0).choice(len(pts["X"]), 600000, replace=False)
    xyz = np.stack([pts[k][sub] for k in "XYZ"], axis=1).astype(np.float64)
    rgb = np.stack([pts[k][sub] for k in "RGB"], axis=1)
    lit = rgb.max(axis=1) > 0
    # Every photo the points cover well enough. One of them (camera 3) peaks
    # elsewhere: something in the scene changed before the next photo, which
    # the reference took its colour from. So ask for most photos, not all.
    found = {1: [], 2: [], 3: []}
    for m, e in batches:
        o = _photo_offset(xyz[lit], rgb[lit], seq, e[0])
        if o is not None:
            found[m["cam_id"]].append(o)
    assert all(len(v) >= 4 for v in found.values()), found
    for cam, v in found.items():
        assert np.median([o[:2] for o in v], axis=0).tolist() == [0, 0], (cam, v)
        assert np.median([o[3] for o in v]) > 0.6, (cam, v)
    every = [o for v in found.values() for o in v]
    assert np.mean([o[:2] == (0, 0) for o in every]) >= 0.8, every


def test_local_thermal_pixels_match_the_reference():
    """Stored numbers only: points seen by one frame get the reference's colour."""
    import re
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    frames = [d for d in acl.inventory_raw(RAW)
              if d.get("sequence") == 24 and d["kind"] == "thermal"]
    pts = acl.read_e57_points(THERMAL)
    sub = np.random.default_rng(0).choice(len(pts["X"]), 100000, replace=False)
    xyz = np.stack([pts[k][sub] for k in "XYZ"], axis=1).astype(np.float64)
    want = np.stack([pts[k][sub] for k in "RGB"], axis=1).astype(int)
    xml = acl.read_e57_xml(THERMAL)
    xml = xml.decode() if isinstance(xml, bytes) else xml
    lo, hi = (float(re.search(rf"<(?:\w+:)?{k}[^>]*>([^<]+)<", xml).group(1))
              for k in ("rawLow", "rawHigh"))
    cal = seq["cameras"][4]
    count, match = np.zeros(len(xyz), int), np.zeros(len(xyz), bool)
    for d in frames:
        R, t = acl.camera_pose(cal, d["photo"]["azimuth"])
        pr = acl.project_points(xyz, R, t, cal["P"], 160, 120)
        fr = acl.decode_thermal(os.path.join(RAW, d["file"].replace(".proto", ".bin")))
        # the reference cuts the pixel index u - 0.5 to a whole number
        ui = np.clip(np.floor(pr["u"] - 0.5).astype(int), 0, 159)
        vi = np.clip(np.floor(pr["v"] + 0.5).astype(int), 0, 119)
        got = acl.thermal_palette(fr[vi, ui], lo, hi).astype(int)
        count += pr["inside"]
        match |= pr["inside"] & (np.abs(got - want).max(axis=1) <= 1)
    one = (count == 1) & ~(want == 96).all(axis=1)
    assert one.sum() > 10000
    assert match[one].mean() > 0.99


def test_local_raw_photo_panorama(tmp_path):
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    items = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 24]
    photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    rgb, cov, rep = b.render_panorama(
        seq, photos, RAW, width=512, height=256, solve_gains=True,
        gain_rays=12000,
    )
    assert rgb.shape == (256, 512, 3)
    assert rgb.dtype == np.uint8
    assert cov.shape == (256, 512)
    assert rep["coverage"] > 0.75
    assert rep["seam_metric"]["ratio"] < 1.0
    out = tmp_path / "pano.png"
    b.write_png_rgb(str(out), rgb)
    assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_local_raw_metadata_and_calibration_fit():
    meta = b.inspect_raw_metadata(RAW, seq=24, scan=1771)
    assert len(meta["serial"]) == 7 and meta["serial"].isdigit()
    assert meta["firmware"] == "2.1.1"
    assert abs(meta["acquisitionStart"] - 1477832813.560605) < 1e-3
    assert abs(meta["poseRotation"]["w"] - 0.9999703214) < 1e-5
    xml = b.build_e57_template(RAW, seq=24, scan=1771)
    assert b"sensorSerialNumber" in xml
    assert b"blk360:imu" in xml or b"imu" in xml
    fit = b.fit_calibration_from_files(
        os.path.join(RAW, "dataentry_1771.bin"), target_path=NORMAL)
    assert abs(fit["delta_beta"]) < 1e-5
    assert fit["range_residual_rms_m"] < 1e-5
    assert fit["n_matched"] == 6467241
    meta_cal = b.calibrate_from_raw_metadata(
        os.path.join(RAW, "dataentry_1771.bin"), raw_dir=RAW,
        seq=24, scan=1771)
    assert len(meta_cal["range_b"]) == 6
    assert meta_cal["residual_estimate"] < 0.005
    assert 0.0 <= meta_cal["confidence"] <= 1.0


def test_local_thermal_panorama_orientation_coverage(tmp_path):
    from blk360tool import pano_extras as px
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    items = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 24]
    thermal = [d for d in items if d["kind"] == "thermal" and d.get("photo")]
    rgb, cov, rep = px.render_thermal_panorama(
        seq, thermal, RAW, width=256, height=128, rule="feather")
    assert rgb.shape == (128, 256, 3)
    assert rep["coverage"] > 0.25
    assert rep["seam_metric"]["ratio"] < 1.5


def test_local_batch_jpeg_decode_matches_single():
    paths = [os.path.join(RAW, f"dataentry_{eid}.bin")
             for eid in (1676, 1677, 1678)]
    single = [acl.decode_jpeg12(p) for p in paths]
    batch = acl.decode_jpeg12_batch(paths)
    assert len(batch) == len(single) == 3
    for a, c in zip(batch, single):
        assert a.shape == (4, 972, 1296)
        assert np.array_equal(a, c)


def test_local_undistort_jpeg(tmp_path):
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    path = os.path.join(RAW, "dataentry_1677.bin")
    rect, cov = acl.undistort_jpeg12(path, seq["cameras"][2])
    assert rect.shape == (4, 972, 1296) and rect.dtype == np.uint16
    assert float(cov.mean()) > 0.98
    from blk360tool import cli
    rc = cli.main([
        "undistort", "--seq", "24", "--raw-dir", RAW,
        "--out-dir", str(tmp_path), "--max-photos", "1",
        "--format", "jpg",
    ])
    assert rc == 0
    outs = list(tmp_path.glob("*.jpg"))
    assert len(outs) == 1
    assert outs[0].read_bytes()[:2] == b"\xff\xd8"


def test_local_full_imu_and_extension_metadata():
    import xml.etree.ElementTree as ET
    meta = b.inspect_raw_metadata(RAW, seq=24, scan=1771)
    imu = meta["imu"]
    assert len(imu["rawSamples"]) == 394
    assert len(imu["stations"]) == 8
    fit = imu["fit"]
    assert fit is not None
    assert abs(fit["biasX"] - 0.042349332988923995) < 1e-9
    assert abs(fit["gravityMagnitude"] - 9.087238728804314) < 1e-9
    xml = b.build_e57_template(
        RAW, seq=24, scan=1771,
        colour_info={"coloured": 10, "points_total": 20,
                     "positions": [{"cam_id": 2, "azimuth": 1.0,
                                    "gain": [1.0, 1.0, 1.0],
                                    "visible_points": 5}]},
        thermal_info={"frames": 10, "coloured": 5, "points_total": 20},
        points_total=20)
    root = ET.fromstring(xml)
    tags = [el.tag.split("}")[-1] for el in root.iter()]
    assert "colour" in tags and "thermal" in tags and "raw" not in tags
    assert "fit" in tags and "stations" in tags and "rawSamples" in tags
    rs = [el for el in root.iter()
          if el.tag.split("}")[-1] == "rawSamples"][0]
    assert len(rs) == 394


def test_local_target_assisted_calibration_refinement():
    from blk360tool import raw as rawmod
    bpath = os.path.join(RAW, "dataentry_1771.bin")
    meta_cal = b.calibrate_from_raw_metadata(bpath, raw_dir=RAW,
                                             seq=24, scan=1771)
    tpts = b.read_points(NORMAL)
    pays = rawmod.type9_payloads(bpath)
    enc = rawmod.encoder_entries(bpath)
    ref = b.refine_scan_calibration(
        pays, enc, tpts, calibration=meta_cal, max_iter=1)
    assert ref["method"] == "target_refined"
    assert ref["refinement"]["iterations"] == 1
    assert ref["refinement"]["after_range_rms_m"] < 1e-5
    assert ref["range_residual_rms_m"] < meta_cal["residual_estimate"]
    assert len(ref["range_b"]) == 6
    assert abs(ref["beta_c0"] - 2.760228316466162) < 1e-5


def test_local_photometric_profile_tune_against_target():
    seq = acl.parse_datasequence_proto(os.path.join(RAW, "datasequence_24.proto"))
    items = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 24]
    photos = [d for d in items if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    pts = acl.read_e57_points(NORMAL)
    n = 2500
    xyz = np.stack([pts["X"][:n], pts["Y"][:n], pts["Z"][:n]],
                   axis=1).astype(np.float64)
    rgb, weights, gains, metas = acl.recolour_points(
        xyz, seq, photos, RAW, Q=acl.Q_EXACT, mirror_u=True,
        feather=0.10, solve_gains=False)
    prof = b.fit_photometric_profile_to_target(
        rgb, pts, ours_row=pts["row"][:n], ours_col=pts["col"][:n],
        max_samples=n)
    assert prof["metrics"]["cell_matched"] >= n // 2
    assert prof["metrics"]["after"]["rmse_rgb"] <= prof["metrics"]["before"]["rmse_rgb"]
    tuned = b.apply_photometric_profile(rgb, prof)
    seen = weights.sum(1) > 0
    tgt_rgb = np.stack([pts["R"][:n], pts["G"][:n], pts["B"][:n]], axis=1)
    e_before = np.abs(rgb.astype(int) - tgt_rgb.astype(int))[seen].mean()
    e_after = np.abs(tuned.astype(int) - tgt_rgb.astype(int))[seen].mean()
    assert e_after <= e_before + 1.0
