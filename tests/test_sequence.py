"""Sequence-level API and the colouring fast paths it relies on."""
import os
import shutil

import numpy as np
import pytest

import blk360tool as b
from blk360tool import colour as acl
from blk360tool import sequence as sq
from blk360tool.metadata import gravity_up, pose_quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
TARGET = os.path.join(ROOT, "target")
LOCAL = os.environ.get("BLK360TOOL_LOCAL_TESTS") == "1"
local = pytest.mark.skipif(
    not (LOCAL and os.path.isdir(RAW) and os.path.isdir(TARGET)),
    reason="set BLK360TOOL_LOCAL_TESTS=1 with local raw/ and target/ data")


# --------------------------------------------------------------------------- offline
def test_level_rotation_takes_gravity_up_to_z():
    for tx, ty in ((0.0, 0.0), (0.0064, 0.0022), (-0.05, 0.03)):
        R = sq.quaternion_matrix(*pose_quaternion(tx, ty))
        assert np.allclose(R @ R.T, np.eye(3))
        assert np.allclose(R @ np.array(gravity_up(tx, ty)), [0, 0, 1], atol=1e-12)


def _camera():
    W, H = 1296, 972
    P = np.eye(4)
    P[0, 0], P[1, 1] = 1.1, 1.45
    P[2, 0], P[2, 1] = 0.01, -0.02
    dist = np.array([-0.12, 0.03, 1e-3, -5e-4, -0.004, 0.01, 0.002, 0.0, 1e-4, 0.0])
    return W, H, P, dist


def test_projection_culling_matches_full_lens_model():
    W, H, P, dist = _camera()
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(20000, 3)) * 4.0
    got = acl.project_points(pts, np.eye(3), np.zeros(3), P, W, H, distortion=dist)
    # reference: lens model applied to every point in front of the camera
    z = pts[:, 2]
    good = z > 0.1
    zz = np.where(good, z, 1.0)
    xn, yn = acl.lens_bend(np.where(good, pts[:, 0] / zz, 0.0),
                           np.where(good, pts[:, 1] / zz, 0.0), dist)
    hw, hh = W / 2.0, H / 2.0
    u = hw + P[0, 0] * hw * xn + P[2, 0] * hw
    v = hh + P[1, 1] * hh * yn + P[2, 1] * hh
    inside = good & (u >= 0) & (u < W - 1e-3) & (v >= 0) & (v < H - 1e-3)
    # Far outside the frame the lens formula can fold a ray back into it;
    # culling drops exactly those.
    r = np.hypot(pts[:, 0] / zz, pts[:, 1] / zz)
    near = r < 1.5
    assert (inside & near).sum() > 1000
    assert np.array_equal(got["inside"], inside & near)
    ok = got["inside"]
    assert np.allclose(got["u"][ok], u[ok], atol=1e-6)
    assert np.allclose(got["v"][ok], v[ok], atol=1e-6)


def test_vignette_gain_is_cached_and_read_only():
    grid = np.random.default_rng(1).uniform(0.9, 1.6, (24, 32, 3))
    cal = {"vignette_grid": grid}
    a = acl.vignette_gain(cal, 64, 48)
    assert acl.vignette_gain({"vignette_grid": grid.copy()}, 64, 48) is a
    assert not a.flags.writeable
    assert np.allclose(acl.vignette_gain(cal, 64, 48, per_channel=True),
                       acl._vignette_gain(grid, 64, 48, False, False))
    assert acl.vignette_gain(cal, 64, 48, flip_x=True) is not a


def test_thermal_palette_constants():
    assert acl.THERMAL_RAW_LOW < acl.THERMAL_RAW_HIGH
    assert tuple(acl.thermal_palette([acl.THERMAL_RAW_LOW])[0]) == (0, 0, 0)


def test_missing_scan_is_a_sequence_error(tmp_path):
    with pytest.raises(sq.SequenceError):
        sq.scan_entry(str(tmp_path), 1)
    with pytest.raises(sq.SequenceError):
        sq.scan_entry(str(tmp_path / "nowhere"), 1)


# --------------------------------------------------------------------------- local data
def test_panorama_uses_the_scan_when_it_is_there(tmp_path, monkeypatch):
    from blk360tool import panorama as pano
    items = [{"sequence": 5, "kind": "scan", "entry_id": 7, "timestamp": 1},
             {"sequence": 5, "kind": "photo", "entry_id": 8, "photo": {"cam_id": 1}},
             {"sequence": 5, "kind": "photo", "entry_id": 9, "photo": {"cam_id": 1}}]
    monkeypatch.setattr(acl, "inventory_raw", lambda folder: items)
    monkeypatch.setattr(acl, "parse_datasequence_proto", lambda path: {})
    monkeypatch.setattr(pano, "load_or_build_depth_grid_from_raw",
                        lambda *a, **k: (np.full((4, 8), 3.0), None))
    calls = []
    monkeypatch.setattr(pano, "render_panorama", lambda seq, photos, raw, **kw: (
        calls.append((photos, kw)) or ("rgb", "covered", {"hdr": kw["hdr"]})))
    monkeypatch.setattr(sq, "level_rotation", lambda raw, seq: "tilt")
    with pytest.raises(sq.SequenceError, match="no photos"):
        sq.panorama(tmp_path, 5)
    (tmp_path / "dataentry_8.bin").write_bytes(b"")
    with pytest.raises(sq.SequenceError, match="no camera calibration"):
        sq.panorama(tmp_path, 5)
    (tmp_path / "datasequence_5.proto").write_bytes(b"")
    info = {}
    assert sq.panorama(tmp_path, 5, width=512, info=info) == ("rgb", "covered")
    photos, kw = calls[-1]
    assert [p["entry_id"] for p in photos] == [8]           # 9 is not there
    assert (kw["width"], kw["height"], kw["rotation"]) == (512, 256, "tilt")
    assert kw["neutral"] == "auto" and kw["hdr"] is True
    assert np.all(kw["depth_grid"] == sq.PANORAMA_DISTANCE)
    assert info == {"hdr": True, "scan_distances": False}
    (tmp_path / "dataentry_7.bin").write_bytes(b"")
    sq.panorama(tmp_path, 5, level=False, info=info)
    assert np.all(calls[-1][1]["depth_grid"] == 3.0) and info["scan_distances"]
    assert calls[-1][1]["rotation"] is None
    sq.panorama(tmp_path, 5, use_scan=False, info=info)
    assert not info["scan_distances"]

    def damaged(*args, **kwargs):
        raise ValueError("no scanlines")
    monkeypatch.setattr(pano, "load_or_build_depth_grid_from_raw", damaged)
    with pytest.warns(UserWarning, match="dataentry_7.bin.*no scanlines"):
        sq.panorama(tmp_path, 5, info=info)
    assert not info["scan_distances"]
    assert np.all(calls[-1][1]["depth_grid"] == sq.PANORAMA_DISTANCE)


@local
def test_convert_sequence_writes_colour_and_thermal(tmp_path):
    cap = sq.convert_sequence(RAW, 14, colour=True, thermal=True, auto_neutral=True)
    target = b.read_points(os.path.join(TARGET, "blk360_seq014_scan964.e57"))
    assert cap.scan == 964
    assert abs(len(cap) - len(target["X"])) / len(target["X"]) < 0.02
    assert cap.rgb.shape == cap.thermal_rgb.shape == (len(cap), 3)
    assert cap.colour_info["coloured"] > 0.8 * len(cap)
    for thermal in (False, True):
        out = tmp_path / f"s14_{thermal}.e57"
        sq.write_e57(cap, out, thermal=thermal, name="test")
        res = b.inspect_e57(str(out), decode=False, roundtrip=False, checksums=True)
        assert res["ok"], res["errors"]
        assert res["xml"]["recordCount"] == len(cap)


@local
def test_unblended_colours_come_from_one_photo():
    cap = sq.convert_sequence(RAW, 14, colour=False, range_max=3.0)
    sub = cap.xyz[::50]
    blended, _ = sq.paint_points(RAW, 14, sub, blend=True)
    single, cover = sq.paint_points(RAW, 14, sub, blend=False)
    assert cover.mean() > 0.8
    assert not np.array_equal(blended[cover], single[cover])


@local
def test_paint_points_on_a_sphere_and_level(tmp_path):
    # only the calibration, the photos and the IMU entry: no scan data
    entries = sq.photo_entries(RAW, 14)
    from blk360tool.metadata import _is_imu_item
    imu = [d for d in acl.inventory_raw(RAW) if d.get("sequence") == 14 and _is_imu_item(d)]
    assert imu
    names = ["datasequence_14.proto"]
    for d in entries:
        names += [f"dataentry_{d['entry_id']}.proto", f"dataentry_{d['entry_id']}.bin"]
    names += [d["file"] for d in imu]
    for n in names:
        shutil.copy(os.path.join(RAW, n), tmp_path / n)
    R = sq.level_rotation(str(tmp_path), 14)
    assert R is not None and np.allclose(R @ R.T, np.eye(3))
    w = 128
    az = -2 * np.pi * (np.arange(w) + 0.5) / w
    el = np.pi / 2 - np.pi * (np.arange(w // 2) + 0.5) / (w // 2)
    ce = np.cos(el)[:, None]
    xyz = np.stack([ce * np.cos(az), ce * np.sin(az),
                    np.repeat(np.sin(el)[:, None], w, 1)], -1).reshape(-1, 3) * 10
    rgb, covered = sq.paint_points(str(tmp_path), 14, xyz @ R)
    covered = covered.reshape(w // 2, w)
    assert covered[: w // 4].mean() > 0.99 and covered[-3:].mean() < 0.1
    assert rgb.shape == (len(xyz), 3)


@local
def test_jpeg_backends_agree(monkeypatch):
    pytest.importorskip("imagecodecs")
    if b.find_ffmpeg(required=False) is None:
        pytest.skip("ffmpeg not on PATH")
    path = os.path.join(RAW, f"dataentry_{sq.photo_entries(RAW, 14)[0]['entry_id']}.bin")
    a = acl.decode_jpeg12(path, use_cache=False)
    monkeypatch.setenv("BLK360TOOL_JPEG_BACKEND", "ffmpeg")
    f = acl.decode_jpeg12(path, use_cache=False)
    assert a.shape == f.shape and a.dtype == f.dtype
    assert np.abs(a.astype(int) - f.astype(int)).max() <= 1


@local
def test_local_panorama_has_the_colours_of_painted_points(tmp_path):
    info = {}
    rgb, covered = sq.panorama(RAW, 24, width=512, use_scan=False, info=info)
    assert rgb.shape == (256, 512, 3) and covered.mean() > 0.75
    lon = np.pi - (np.arange(512) + 0.5) / 512 * 2 * np.pi
    lat = np.pi / 2 - (np.arange(256) + 0.5) / 256 * np.pi
    level = np.stack([np.cos(lat)[:, None] * np.cos(lon),
                      np.cos(lat)[:, None] * np.sin(lon),
                      np.repeat(np.sin(lat)[:, None], 512, 1)], -1).reshape(-1, 3)
    points = level @ sq.level_rotation(RAW, 24) * sq.PANORAMA_DISTANCE
    painted, seen = sq.paint_points(RAW, 24, points, auto_neutral=True, hdr=True)
    both = covered & seen.reshape(256, 512)
    assert both.sum() > 0.98 * covered.sum()
    off = np.abs(rgb[both].astype(int) - painted.reshape(256, 512, 3)[both])
    assert np.median(off) <= 2 and off.mean() < 4
    near, _ = sq.panorama(RAW, 24, width=512, cache_dir=str(tmp_path), info=info)
    assert info["scan_distances"] and near.shape == rgb.shape
