import numpy as np
import pytest

import blk360tool as b


def test_q_exact_is_orthonormal_signed_permutation():
    Q = b.Q_EXACT
    assert np.allclose(Q @ Q.T, np.eye(3))
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12
    # Every entry is -1, 0 or 1.
    assert set(np.unique(Q).tolist()) <= {-1.0, 0.0, 1.0}


def test_thermal_palette_endpoints_and_shape():
    raw = np.array([0, 36067, 47296, 60000], dtype=np.uint16)
    rgb = b.thermal_palette(raw)
    assert rgb.shape == (4, 3)
    assert rgb.dtype == np.uint8
    assert rgb[0].tolist() == [0, 0, 0]
    assert rgb[1].tolist() == [0, 0, 0]
    assert rgb[2].tolist() == [255, 255, 219]
    assert rgb[3].tolist() == rgb[2].tolist()

    t = np.linspace(36067.0, 47296.0, 137)
    pal = b.thermal_palette(t)
    # Red channel rises from black through purple/red/orange to white.
    assert pal[-1, 0] > pal[0, 0]
    assert len(np.unique(pal, axis=0)) == 137


def test_thermal_unseen_mask():
    seen = np.array([True, False, True])
    assert b.thermal_unseen_mask(None, seen).tolist() == [False, True, False]


def test_hdr_merge_uses_unsaturated_exposure():
    # 4 planes, 1x4 pixels; exposure ratios 1:4:16.
    dark = np.zeros((4, 1, 4), dtype=np.uint16)
    mid = np.zeros((4, 1, 4), dtype=np.uint16)
    bright = np.zeros((4, 1, 4), dtype=np.uint16)
    # pixel 0: nothing saturated -> bright/16
    dark[:, 0, 0] = 100; mid[:, 0, 0] = 400; bright[:, 0, 0] = 1600
    # pixel 1: green clipped in bright, blue inflated there -> the whole pixel from mid
    dark[:, 0, 1] = 100; mid[:, 0, 1] = 400; bright[:, 0, 1] = [1600, 4039, 2500, 4039]
    # pixel 2: mid and bright clipped in one plane -> dark
    dark[:, 0, 2] = 900; mid[:, 0, 2] = [3600, 4039, 3600, 3600]; bright[:, 0, 2] = 4039
    # pixel 3: bright halfway into the fade (3000..3600) -> half bright, half mid
    dark[:, 0, 3] = 200; mid[:, 0, 3] = 800; bright[:, 0, 3] = [1000, 3300, 1000, 1000]
    merged = b.hdr_merge([dark, mid, bright])
    assert np.allclose(merged[:, 0, 0], 100.0)
    assert np.allclose(merged[:, 0, 1], 100.0)
    assert np.allclose(merged[:, 0, 2], 900.0)
    expect = 0.5 * np.array([1000, 3300, 1000, 1000]) / 16 + 0.5 * 800 / 4
    assert np.allclose(merged[:, 0, 3], expect)


def test_vignette_gain_is_multiplied_and_flippable():
    grid = np.full((24, 32, 3), 2.0, dtype=np.float32)
    grid[:, :16, :] = 2.0
    grid[:, 16:, :] = 4.0
    cal = {"vignette_grid": grid}

    g = b.vignette_gain(cal, width=64, height=48)
    assert g.shape == (48, 64, 3)
    assert np.allclose(g[:, :16], 2.0)
    assert np.allclose(g[:, 48:], 4.0)

    gm = b.vignette_gain(cal, width=64, height=48, flip_x=True)
    assert np.allclose(gm[:, :16], 4.0)
    assert np.allclose(gm[:, 48:], 2.0)

    raw = np.full((4, 48, 64), 10, dtype=np.uint16)
    rgb = b.camera_rgb_from_raw(raw, cal=cal, white_balance=(1.0, 1.0, 1.0))
    assert np.allclose(rgb[:, :16, :], 20.0)
    assert np.allclose(rgb[:, 48:, :], 40.0)

    copied = b.mirror_calibrations({1: cal})[1]
    assert copied is not cal
    assert np.array_equal(copied["vignette_grid"], grid)  # grid not mirrored


def _stored_camera(elevation=-35.0, tangential=0.004):
    """A photo camera as the capture stores it: 5 cm out from the head axis,
    looking outwards (along its own -z) and down, with small misalignments."""
    e = np.radians(elevation)
    look = np.array([-np.cos(e), np.sin(e), tangential])
    look /= np.linalg.norm(look)
    y = np.array([0.002, 0.003, 1.0])              # roughly sideways
    z = -look
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = [x, y, z]
    pose[3, :3] = 0.05 * look + [0.0, 0.0, 0.001]
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1] = 1.87, 2.49
    P[2] = [0.03, -0.025, -1.0, -1.0]
    P[3, 2] = -2.0
    dist = np.array([0.9, -0.6, -0.004, 0.006, 0.7, 0.7, 0.0, 0.0, -2.0, 1.0])
    return pose, P, dist


def _scan_point(head, azimuth):
    """Head frame (Y', Z', X') -> scan frame."""
    turned = np.array([head[2], head[0], head[1]])
    return b.rot_z(azimuth) @ turned


def test_stored_camera_pose_is_axes_and_position_in_the_head():
    pose, P, dist = _stored_camera()
    R, t, Pm = b.colour.camera_model(pose, P)
    assert np.isclose(np.linalg.det(R), -1.0)           # photos are stored mirrored
    cal = {"R": R, "t": t, "P": Pm, "f4_distortion": dist}
    W, H = 1296, 972
    for az in (0.0, 0.7, 4.0):
        R_wc, t_wc = b.camera_pose(cal, az)
        # 2 m in front of the camera on its optical axis: the principal point
        ahead = _scan_point(pose[3, :3] - 2.0 * pose[2, :3], az)
        # and off the axis, by hand
        x, y = 0.21, -0.17
        off = _scan_point(pose[3, :3] + 3.0 * (x * pose[0, :3] + y * pose[1, :3]
                                               - pose[2, :3]), az)
        behind = _scan_point(pose[3, :3] + 2.0 * pose[2, :3], az)
        pr = b.project_points(np.array([ahead, off, behind]), R_wc, t_wc, Pm, W, H,
                              distortion=dist)
        assert pr["inside"].tolist() == [True, True, False]
        assert np.allclose(pr["z"][:2], [2.0, 3.0])
        assert np.isclose(pr["u"][0], W / 2 * 1.03) and np.isclose(pr["v"][0], H / 2 * 0.975)
        xd, yd = b.lens_bend(np.array([x]), np.array([y]), dist)
        assert np.isclose(pr["u"][1], W / 2 * (1 + 1.87 * xd[0] + 0.03))
        assert np.isclose(pr["v"][1], H / 2 * (1 + 2.49 * yd[0] - 0.025))
    # level view: the camera looks a quarter turn behind the head azimuth
    aim = _scan_point(-pose[2, :3], 0.0)
    assert np.isclose(np.arctan2(aim[1], aim[0]), -np.pi / 2, atol=0.01) and aim[2] < 0


def test_frames_stored_upside_down_flip_rows_only():
    pose, P, _ = _stored_camera(elevation=0.0)
    up, down = b.colour.camera_model(pose, P), b.colour.camera_model(pose, P, flip_rows=True)
    assert np.isclose(np.linalg.det(down[0]), 1.0)
    pts = np.array([_scan_point(pose[3, :3] + 3.0 * (0.1 * pose[0, :3] + 0.2 * pose[1, :3]
                                                     - pose[2, :3]), 0.3)])
    a, c = (b.project_points(pts, *b.camera_pose({"R": R, "t": t}, 0.3), Pm, 160, 120)
            for R, t, Pm in (up, down))
    assert np.isclose(a["u"][0], c["u"][0]) and np.isclose(a["v"][0] + c["v"][0], 120.0)
    assert np.isclose(P[2, 1], -0.025)                  # the input is left alone


def test_mirrored_photos_with_mirrored_cameras_give_the_same_colours():
    pose, P, dist = _stored_camera()
    R, t, Pm = b.colour.camera_model(pose, P)
    rng = np.random.default_rng(5)
    grid = 1.0 + np.linspace(0.0, 1.0, 32)[None, :, None] * np.ones((24, 1, 3))
    cams = {1: {"R": R, "t": t, "P": Pm, "f4_distortion": dist, "vignette_grid": grid}}
    yy, xx = np.mgrid[0:243, 0:324]
    img = np.stack([500 + 2 * xx + yy, 400 + xx, 300 + 3 * yy, 420 + xx]).astype(np.uint16)
    d = rng.uniform([-0.25, -0.2], [0.25, 0.2], (500, 2))
    pts = np.array([_scan_point(pose[3, :3] + 2.0 * (x * pose[0, :3] + y * pose[1, :3]
                                                     - pose[2, :3]), 1.1) for x, y in d])
    metas = [{"cam_id": 1, "azimuth": 1.1, "width": 324, "height": 243}]
    kw = dict(solve_gains=False, neutral=None, exposure=2e-4)
    one = b.blend_point_colours(pts, metas, cams, [img], **kw)[0]
    two = b.blend_point_colours(pts, metas, b.mirror_calibrations(cams),
                                [img[:, :, ::-1]], **kw)[0]
    assert one.max() > 60 and np.ptp(one[:, 0]) > 20
    assert np.array_equal(one, two)
    back = b.mirror_calibrations(b.mirror_calibrations(cams))[1]
    assert np.allclose(back["R"], R) and np.allclose(back["P"], Pm)
    assert not back["_mirrored"]


def test_panorama_and_points_use_the_same_projection():
    from blk360tool.panorama import _pano_project_dirs
    pose, P, dist = _stored_camera()
    R, t, Pm = b.colour.camera_model(pose, P)
    cams = {1: {"R": R, "t": t, "P": Pm, "f4_distortion": dist}}
    rng = np.random.default_rng(3)
    d = rng.normal(size=(20000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    depth = rng.uniform(0.7, 8.0, 20000)
    for cal in (cams[1], b.mirror_calibrations(cams)[1]):
        idx, u, v = _pano_project_dirs(d.astype(np.float32), {"azimuth": 0.9}, cal, 1296, 972,
                                       b.Q_EXACT, -1.0, depths=depth)
        pr = b.project_points(d * depth[:, None], *b.camera_pose(cal, 0.9), Pm if cal is cams[1]
                              else cal["P"], 1296, 972, distortion=cal["f4_distortion"])
        both = np.intersect1d(idx, np.flatnonzero(pr["inside"]))
        k = np.searchsorted(idx, both)
        assert both.size > 500
        assert np.allclose(u[k] + 0.5, pr["u"][both], atol=0.01)
        assert np.allclose(v[k] + 0.5, pr["v"][both], atol=0.01)


def test_rays_far_outside_the_frame_do_not_fold_back_into_it():
    # a lens formula with a pole near r = 0.96, as one real camera has
    dist = np.array([-0.93, -0.535, 0.0027, -0.0021, 0.59, -1.075, 0.0, 0.0, -0.78, 0.22])
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1], P[2, 0], P[2, 1] = 1.88, 2.51, 0.023, 0.05
    r = np.linspace(0.0, 5.0, 2001)
    pts = np.stack([r, np.zeros_like(r), np.ones_like(r)], axis=1)
    raw = b.lens_bend(r, np.zeros_like(r), dist)[0]
    assert (np.abs(1.88 * raw[r > 1.0] + 0.023) < 1.0).any()       # the formula folds back
    pr = b.project_points(pts, np.eye(3), np.zeros(3), P, 1296, 972, distortion=dist)
    assert pr["inside"][r < 0.5].all() and not pr["inside"][r > 0.6].any()


def test_image_positions_are_pixel_edges_and_colours_come_from_centres(monkeypatch):
    monkeypatch.setattr(b.colour, "SHADING", False)
    monkeypatch.setattr(b.colour, "OUTPUT", "linear")
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}
    img = np.zeros((4, 100, 100), dtype=np.uint16)
    img[:, 50, 60] = 200
    # the centre of pixel (60, 50) is at u = 60.5, v = 50.5 of 100
    pts = np.array([[0.21, 0.01, 1.0], [0.21 - 0.02, 0.01, 1.0]])
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100}]
    rgb = b.blend_point_colours(pts, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
                                colour_matrix=np.eye(3), white_balance=(1.0, 1.0, 1.0),
                                scale=1.0, solve_gains=False, neutral=None)[0]
    assert rgb[0].tolist() == [200, 200, 200] and rgb[1].tolist() == [0, 0, 0]


def test_vignette_gain_uses_green_channel_unless_per_channel():
    grid = np.ones((24, 32, 3), dtype=np.float32)
    grid[..., 0] = 3.0
    grid[..., 1] = 2.0
    grid[..., 2] = 1.5
    cal = {"vignette_grid": grid}
    assert np.allclose(b.vignette_gain(cal, 64, 48), 2.0)
    g = b.vignette_gain(cal, 64, 48, per_channel=True)
    assert np.allclose(g[..., 0], 3.0) and np.allclose(g[..., 2], 1.5)


def test_camera_pose_and_projection():
    cal = {
        "R": np.eye(3),
        "t": np.zeros(3),
        "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
    }
    R_wc, t = b.camera_pose(cal, azimuth=0.0, Q=np.eye(3), head_sign=1.0)
    assert np.allclose(R_wc, np.eye(3))
    assert np.allclose(t, 0.0)

    pts = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.05], [0.2, 0.0, 1.0]])
    pr = b.project_points(pts, R_wc, t, cal["P"], width=100, height=100)
    assert pr["inside"].tolist() == [True, False, True]
    assert np.isclose(pr["u"][0], 50.0) and np.isclose(pr["v"][0], 50.0)
    assert np.isclose(pr["u"][2], 60.0)


def test_blend_point_colours_single_photo_and_weights(monkeypatch):
    monkeypatch.setattr(b.colour, "SHADING", False)
    monkeypatch.setattr(b.colour, "OUTPUT", "linear")
    cal = {
        "R": np.eye(3),
        "t": np.zeros(3),
        "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
    }
    img = np.zeros((4, 100, 100), dtype=np.uint16)
    img[0] = 100
    img[1] = 200
    img[2] = 50
    img[3] = 200          # second green plane
    points = np.array([[0.0, 0.0, 1.0], [0.45, 0.0, 1.0]])
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100,
              "exposure": 1}]

    rgb, weights, gains = b.blend_point_colours(
        points, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
        colour_matrix=np.eye(3), white_balance=(1.0, 1.0, 1.0),
        scale=1.0, feather=0.20, solve_gains=False, neutral=None,
    )
    assert rgb.shape == (2, 3)
    assert rgb[0].tolist() == [100, 200, 50]
    assert weights[0, 0] > weights[1, 0] > 0  # edge feather reduces weight
    assert np.allclose(gains, np.ones((1, 3)))


def test_seam_metrics_grid_and_array_order():
    # 10 points in a row; dominant photo changes at col 5.
    row = np.zeros(10, dtype=np.int64)
    col = np.arange(10, dtype=np.int64)
    dom = np.array([0] * 5 + [1] * 5)
    # Smooth ramp in colour: identical delta at boundary and inside photos.
    rgb = np.stack([col * 10, col * 10, col * 10], axis=1).astype(np.uint8)
    m = b.seam_metric_grid(rgb, dom, row, col)
    assert m["n_boundary"] == 1
    assert m["n_same"] == 8
    assert m["ratio"] == 1.0

    # Hard jump at the boundary increases the boundary/same ratio.
    rgb2 = rgb.copy()
    rgb2[5:] += 100
    m2 = b.seam_metric_grid(rgb2, dom, row, col)
    assert m2["ratio"] > 5.0

    weights = np.zeros((10, 2), dtype=np.float32)
    weights[np.arange(10), dom] = 1.0
    ma = b.seam_metric(rgb, weights)
    assert ma["n_boundary"] == 1
    assert ma["ratio"] == 1.0


def test_write_png_rgb_roundtrip_small(tmp_path):
    import struct, zlib
    rgb = np.array([[[255, 0, 10], [0, 128, 255]],
                    [[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    path = tmp_path / "p.png"
    b.write_png_rgb(str(path), rgb)
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + ln]
        crc = struct.unpack(">I", raw[pos + 8 + ln:pos + 12 + ln])[0]
        assert crc == (zlib.crc32(tag + data) & 0xFFFFFFFF)
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", data[:10])
            assert (w, h, bd, ct) == (2, 2, 8, 2)
        elif tag == b"IDAT":
            idat += data
        pos += 12 + ln
    decoded = zlib.decompress(idat)
    # filter byte 0 + 2 pixels * 3 bytes per row
    assert decoded == bytes([0, 255, 0, 10, 0, 128, 255,
                             0, 1, 2, 3, 4, 5, 6])


def test_adjust_rgb_and_png16(tmp_path):
    import struct
    rgb = np.array([[[10, 20, 30], [100, 150, 200]]], dtype=np.uint8)
    adj = b.adjust_rgb(rgb, gamma=1.0, contrast=1.0, saturation=1.0,
                       brightness=10.0)
    assert adj.shape == rgb.shape and adj.dtype == np.uint8
    assert np.array_equal(adj, np.clip(rgb.astype(int) + 10, 0, 255).astype(np.uint8))
    path = tmp_path / "p16.png"
    b.write_png_rgb(str(path), rgb, bit_depth=16)
    raw = path.read_bytes()
    pos = 8
    ihdr = None
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        if tag == b"IHDR":
            ihdr = raw[pos + 8:pos + 8 + ln]
        pos += 12 + ln
    assert ihdr[8] == 16


def test_cubemap_and_html_writer(tmp_path):
    H, W = 64, 128
    lon = np.linspace(-np.pi, np.pi, W)[None, :]
    lat = np.linspace(np.pi / 2, -np.pi / 2, H)[:, None]
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip((np.cos(lon) + 1) * 127, 0, 255)
    rgb[..., 1] = np.clip((np.sin(lon) + 1) * 127, 0, 255)
    rgb[..., 2] = np.clip((np.sin(lat) + 1) * 127, 0, 255)
    faces = b.equirect_to_cubemap(rgb, face_size=16)
    assert set(faces) == {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}
    for f in faces.values():
        assert f.shape == (16, 16, 3) and f.dtype == np.uint8
    img = tmp_path / "pano.png"
    b.write_png_rgb(str(img), rgb)
    html = tmp_path / "view.html"
    b.write_panorama_html(str(html), str(img), title="Test <pano>")
    txt = html.read_text()
    assert "Test &lt;pano&gt;" in txt
    assert "canvas" in txt.lower()
    assert "pano.png" in txt
    html2 = tmp_path / "embed.html"
    b.write_panorama_html(str(html2), str(img), embed=True)
    assert "data:image/png;base64," in html2.read_text()


def test_blend_point_colours_auto_neutral():
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}
    img = np.zeros((4, 100, 100), dtype=np.uint16)
    img[0] = 300; img[1] = 150; img[2] = 75
    points = np.array([[0.0, 0.0, 1.0], [0.4, 0.0, 1.0]])
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100,
              "exposure": 1}]
    rgb, weights, gains = b.blend_point_colours(
        points, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
        colour_matrix=np.eye(3), white_balance=(1.0, 1.0, 1.0),
        scale=1.0, feather=0.2, solve_gains=False, neutral="auto")
    assert rgb.shape == (2, 3)
    assert np.all(rgb > 0)


def test_tone_map_and_denoise_helpers():
    x = np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float32)
    r = b.tone_map_rgb(x, "reinhard")
    assert np.allclose(r, x / (1 + x))
    f = b.tone_map_rgb(x, "filmic")
    assert np.all((f >= 0) & (f <= 1))
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., 0] = 200; img[3:5, 3:5] = 10
    dn = b.denoise_rgb(img, amount=0.5)
    assert dn.shape == img.shape and dn.dtype == np.uint8


def test_stereographic_outputs():
    H, W = 64, 128
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[..., 0] = np.linspace(0, 255, W, dtype=np.uint8)[None, :]
    rgb[..., 1] = np.linspace(0, 255, H, dtype=np.uint8)[:, None]
    dst, cov = b.equirect_to_stereographic(rgb, size=48)
    assert dst.shape == (48, 48, 3) and dst.dtype == np.uint8
    assert cov.shape == (48, 48) and cov.any()
    src_cov = np.ones((H, W), dtype=bool)
    dst2, cov2 = b.equirect_to_stereographic(
        rgb, src_cov, out_width=64, out_height=32, fov_deg=120.0)
    assert dst2.shape == (32, 64, 3)


def test_recolour_scan_auto_neutral_is_the_same_for_every_chunk(monkeypatch):
    # Left half of the photo is reddish, right half bluish.  Auto neutral
    # gains must come from the whole scan, not from each chunk, or chunks
    # that see different parts of the scene get different colour casts.
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}
    img = np.zeros((4, 100, 100), dtype=np.uint16)
    img[:3, :, :50] = np.array([300, 150, 75])[:, None, None]
    img[:3, :, 50:] = np.array([75, 150, 300])[:, None, None]
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100,
              "exposure": 1}]
    import blk360tool.colour as col
    monkeypatch.setattr(col, "_prepare_photo_data",
                        lambda *a, **k: (metas, [img], {1: cal}, np.eye(3)))
    points = np.array([[-0.3, 0.0, 1.0], [-0.2, 0.1, 1.0],
                       [0.2, 0.0, 1.0], [0.3, -0.1, 1.0]])
    whole = col.recolour_scan(points, {}, [], ".", Q=np.eye(3), scale=0.5,
                              neutral="auto", chunk_size=100)[0]
    chunked = col.recolour_scan(points, {}, [], ".", Q=np.eye(3), scale=0.5,
                                neutral="auto", chunk_size=2)[0]
    assert np.array_equal(whole, chunked)
    w = whole.astype(int)
    assert w[3, 2] - w[3, 0] > w[0, 2] - w[0, 0]      # the halves keep their difference


def _pb_bytes(field, payload):
    def varint(n):
        out = bytearray()
        while True:
            byte = n & 0x7F
            n >>= 7
            out.append(byte | (0x80 if n else 0))
            if not n:
                return bytes(out)
    return varint(field << 3 | 2) + varint(len(payload)) + payload


def _pb_varint(field, value):
    return bytes([field << 3, value])


def test_parse_datasequence_scales_photo_camera_focal_only(tmp_path):
    M = np.eye(4, dtype="<f4").tobytes()
    P = np.diag([1.8, 2.4, 1.0, 1.0]).astype("<f4").tobytes()
    entries = b"".join(
        _pb_bytes(1, _pb_varint(1, cid) + _pb_bytes(2, _pb_bytes(2, M) + _pb_bytes(3, P)))
        for cid in (1, 2, 3, 4))
    path = tmp_path / "datasequence_7.proto"
    path.write_bytes(_pb_varint(1, 7) + _pb_bytes(13, entries))

    # the stored focal lengths are used as they are ...
    assert b.colour.PHOTO_FOCAL_SCALE == 1.0
    seq = b.parse_datasequence_proto(str(path))
    assert np.allclose(np.diag(seq["cameras"][1]["P"])[:2], [1.8, 2.4])
    assert np.allclose(seq["cameras"][1]["pose_stored"], np.eye(4))
    # ... unless a factor is asked for
    s = 1.05
    seq = b.parse_datasequence_proto(str(path), focal_scale=s)
    for cid in (1, 2, 3):
        cal = seq["cameras"][cid]
        assert np.allclose(np.diag(cal["P"])[:2], [1.8 * s, 2.4 * s])
        assert np.allclose(np.diag(cal["P_stored"])[:2], [1.8, 2.4])
        assert cal["P"][2, 2] == cal["P_stored"][2, 2]
    # the thermal camera keeps its stored focal length
    assert np.allclose(np.diag(seq["cameras"][4]["P"])[:2], [1.8, 2.4])

    raw = b.parse_datasequence_proto(str(path), focal_scale=1.0)
    assert np.allclose(raw["cameras"][1]["P"], raw["cameras"][1]["P_stored"])


def test_fit_highlights_keeps_hue_and_whitens_overexposure():
    out = np.array([[300.0, 150.0, 100.0],      # too bright in red only
                    [400.0, 420.0, 380.0],      # brighter than white overall
                    [120.0, 60.0, 30.0]])       # in range: unchanged
    fit = b.colour.fit_highlights(out)
    assert fit.max() <= 255.0 + 1e-3
    r, g, bl = fit[0]
    assert r > g > bl                           # still orange, not clipped to pink
    assert np.allclose(fit[1], 255.0)
    assert np.allclose(fit[2], out[2])


def test_neutral_clipped_greys_only_sensor_clipped_pixels():
    img = np.zeros((4, 1, 3), dtype=np.uint16)
    img[:3, 0, 0] = [1000, 1200, 900]           # well below saturation
    img[:3, 0, 1] = [4039, 4039, 4039]          # clipped
    img[:3, 0, 2] = [2000, 4039, 3000]          # green clipped
    rgb = img[:3].astype(np.float32).transpose(1, 2, 0) * np.array([1.1, 1.0, 1.9], np.float32)
    out = b.colour.neutral_clipped(rgb, img, {})
    assert np.allclose(out[0, 0], rgb[0, 0])
    assert np.allclose(out[0, 1], out[0, 1].max())
    assert np.allclose(out[0, 2], out[0, 2].max())
    # an HDR merge in mid-exposure units saturates 4x higher
    out = b.colour.neutral_clipped(rgb, img, {"_sat_scale": 4.0})
    assert np.allclose(out, rgb)


def test_tone_shoulder_leaves_midtones_and_compresses_highlights():
    out = np.array([[100.0, 100.0, 100.0], [255.0, 255.0, 255.0], [1000.0, 800.0, 600.0]])
    t = b.colour.tone_shoulder(out, knee=200.0)
    assert np.allclose(t[0], out[0])
    assert 200.0 < t[1, 0] < 255.0
    assert t[2] @ [0.2126, 0.7152, 0.0722] < 255.0     # luminance always fits
    assert t[2, 0] > t[2, 1] > t[2, 2]


def test_auto_neutral_gains_greys_white_surfaces_despite_a_coloured_one():
    cm = np.array([[0.9, -0.1, 0.0], [-0.05, 0.8, -0.1], [-0.1, 0.0, 0.85]])
    grey_cam = np.ones(3) @ np.linalg.inv(cm)          # camera colour the matrix turns grey
    cast = np.array([1.15, 1.0, 0.85])                 # the light's colour cast
    rng = np.random.default_rng(0)
    walls = grey_cam * cast * rng.uniform(600, 900, (800, 1))
    door = grey_cam * cast * np.array([0.5, 1.0, 0.6]) * rng.uniform(150, 400, (1200, 1))
    lamps = np.tile([4000.0, 1500.0, 6000.0], (40, 1))
    cam = np.vstack([walls, door, lamps]) * rng.normal(1.0, 0.01, (2040, 3))
    gains = b.colour.auto_neutral_gains(cam, cm, limit=np.inf)
    assert gains[1] == 1.0
    out = (walls * gains) @ cm
    ratio = out.mean(axis=0) / out.mean(axis=0)[1]
    assert np.allclose(ratio, 1.0, atol=0.02)          # the walls come out grey



def test_photo_shading_gain_shape_and_unknown_camera():
    g = b.colour.photo_shading_gain(2, 64, 48)
    assert g.shape == (48, 64, 3) and np.all(g > 0.5) and np.all(g < 2.0)
    assert np.allclose(b.colour.photo_shading_gain(9, 8, 6), 1.0)


def test_auto_neutral_gains_stay_near_the_prior():
    cam = np.tile([1.0, 1.0, 1.0], (100, 1)) * np.array([4.0, 1.0, 0.3])   # extreme cast
    g = b.colour.auto_neutral_gains(cam, None, prior=(0.9, 0.97), limit=0.15)
    assert np.isclose(g[0], 0.9 * np.exp(-0.15)) and np.isclose(g[2], 0.97 * np.exp(0.15))


def _f6_table(byte_values):
    """A calibration column table (one byte per sensor column)."""
    return np.asarray(byte_values, dtype=np.uint8)


def test_column_offsets_from_the_calibration_table():
    # 8 sensor columns -> 4 photo columns; pairs (14,14) (16,16) (15,15) (13,15)
    cal = {"column_table": _f6_table([14, 14, 16, 16, 15, 15, 13, 15])}
    f = b.colour.column_offsets(cal)
    assert np.allclose(f, [-0.75, 1.25, 0.25, -0.75])
    assert b.colour.column_offsets(cal, width=5) is None
    assert b.colour.column_offsets({}) is None
    img = np.full((4, 2, 4), 10, dtype=np.uint16)
    out = b.colour.remove_column_offsets(img, cal)
    assert np.allclose(out[0, 0], [10.75, 8.75, 9.75, 10.75])
    assert b.colour.remove_column_offsets(img[:, :, :3], cal) is not None


def test_mirrored_calibrations_use_the_vignetting_grid_at_the_stored_column(monkeypatch):
    monkeypatch.setattr(b.colour, "SHADING", False)
    monkeypatch.setattr(b.colour, "OUTPUT", "linear")
    grid = np.ones((24, 32, 3))
    grid[:, :16, 0] = 2.0          # left half of the stored image: red gain 2
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
           "vignette_grid": grid}
    img = np.full((4, 100, 100), 100, dtype=np.uint16)
    pts = np.array([[-0.5, 0.0, 1.0], [0.5, 0.0, 1.0]])     # left / right in the image
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100}]
    kw = dict(Q=np.eye(3), head_sign=1.0, colour_matrix=np.eye(3),
              white_balance=(1.0, 1.0, 1.0), scale=1.0, solve_gains=False, neutral=None)
    plain = b.blend_point_colours(pts, metas, {1: cal}, [img], **kw)[0]
    # the mirrored copy turns image and projection, so the points keep their
    # stored column and with it their gain
    mirrored = b.blend_point_colours(pts, metas, b.colour.mirror_calibrations({1: cal}),
                                     [img[:, :, ::-1]], **kw)[0]
    assert plain[0, 0] == 200 and plain[1, 0] == 100
    assert np.array_equal(mirrored, plain)
    assert np.all(plain[:, 1:] == 100)


def test_srgb_output_puts_the_median_at_mid_grey(monkeypatch):
    monkeypatch.setattr(b.colour, "SHADING", False)
    monkeypatch.setattr(b.colour, "OUTPUT", "srgb")
    cal = {"R": np.eye(3), "t": np.zeros(3),
           "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}
    img = np.full((4, 100, 100), 500, dtype=np.uint16)
    img[:, :, 50:] = 125                                    # right half 4x darker
    pts = np.array([[-0.2, 0.0, 1.0], [-0.1, 0.0, 1.0], [0.3, 0.0, 1.0]])
    metas = [{"cam_id": 1, "azimuth": 0.0, "width": 100, "height": 100}]
    info = {}
    rgb = b.blend_point_colours(pts, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
                                colour_matrix=np.eye(3), white_balance=(1.0, 1.0, 1.0),
                                solve_gains=False, neutral=None, info=info)[0]
    mid = round(255 * float(b.colour.srgb_encode(b.colour.MID_GREY)))
    assert np.all(np.abs(rgb[:2].astype(int) - mid) <= 1)       # the median grey
    dark = round(255 * float(b.colour.srgb_encode(b.colour.MID_GREY / 4)))
    assert np.all(np.abs(rgb[2].astype(int) - dark) <= 1)
    assert np.isclose(info["exposure"], b.colour.MID_GREY / 500.0)
    # a fixed exposure is used as given
    rgb2 = b.blend_point_colours(pts, metas, {1: cal}, [img], Q=np.eye(3), head_sign=1.0,
                                 colour_matrix=np.eye(3), white_balance=(1.0, 1.0, 1.0),
                                 solve_gains=False, neutral=None,
                                 exposure=info["exposure"] / 2)[0]
    assert rgb2[0, 0] < rgb[0, 0]


def test_auto_neutral_gains_are_partial_without_a_clear_grey(monkeypatch):
    monkeypatch.setattr(b.colour, "NEUTRAL_FALLBACK", None)
    cm = np.eye(3)
    rng = np.random.default_rng(1)
    # scattered colours, no surface near any single grey: low share -> weak correction
    cam = np.exp(rng.normal(0.0, 0.6, (2000, 3))) * 500
    info = {}
    g = b.colour.auto_neutral_gains(cam, cm, info=info)
    full = b.colour.auto_neutral_gains(cam, cm, full_share=0)
    assert info["neutral_strength"] < 1.0
    assert np.isclose(np.log(g[0]), info["neutral_strength"] * np.log(full[0]))
    # a clear white wall with a cast: full correction
    wall = np.tile([1.2, 1.0, 0.8], (2000, 1)) * rng.uniform(400, 800, (2000, 1))
    info = {}
    g = b.colour.auto_neutral_gains(wall, cm, info=info)
    assert info["neutral_strength"] == 1.0
    assert np.isclose(g[0], 1 / 1.2, rtol=0.01) and np.isclose(g[2], 1 / 0.8, rtol=0.01)


def test_auto_neutral_gains_fall_back_to_fixed_gains_without_grey(monkeypatch):
    cm = np.eye(3)
    rng = np.random.default_rng(1)
    fixed = np.asarray(b.colour.NEUTRAL_FALLBACK)
    # no grey at all: the fixed gains, apart from the little the estimate adds
    cam = np.exp(rng.normal(0.0, 0.6, (4000, 3))) * 500
    info = {}
    g = b.colour.auto_neutral_gains(cam, cm, info=info)
    full = b.colour.auto_neutral_gains(cam, cm, full_share=0)
    s = info["neutral_strength"]
    assert s < b.colour.NEUTRAL_FALLBACK_RANGE[0]
    assert np.isclose(info["neutral_fallback"], 1 - s)
    assert np.allclose(np.log([g[0], g[2]]),
                       s * np.log([full[0], full[2]]) + (1 - s) * np.log(fixed))
    # enough grey: the fallback must not change anything
    grey = np.exp(rng.normal(0.0, 0.01, (1600, 3))) * [600, 500, 400]
    cam = np.vstack([grey, np.exp(rng.normal(0.0, 0.6, (2400, 3))) * 500])
    info = {}
    with_fallback = b.colour.auto_neutral_gains(cam, cm, info=info)
    assert b.colour.NEUTRAL_FALLBACK_RANGE[1] < info["neutral_strength"] < 1.0
    assert info["neutral_fallback"] == 0.0
    monkeypatch.setattr(b.colour, "NEUTRAL_FALLBACK", None)
    assert with_fallback == b.colour.auto_neutral_gains(cam, cm)


def test_undecodable_photos_are_skipped(monkeypatch, tmp_path):
    import blk360tool.colour as col
    good = np.full((4, 6, 8), 100, dtype=np.uint16)

    def batch(paths):
        raise RuntimeError("one bad file")

    def single(path, **_kw):
        if path.endswith("dataentry_2.bin"):
            raise RuntimeError("corrupt")
        return good.copy()
    monkeypatch.setattr(col, "decode_jpeg12_batch", batch)
    monkeypatch.setattr(col, "decode_jpeg12", single)

    def entry(eid, az, exp):
        return {"entry_id": eid, "photo": {"cam_id": 1, "azimuth": az, "exposure": exp,
                                           "white_balance_r": 1.0, "white_balance_b": 1.0}}
    entries = [entry(1, 0.0, 100), entry(2, 0.0, 400), entry(3, 0.0, 1600),   # mid broken
               entry(4, 1.0, 400)]
    with pytest.warns(UserWarning, match="dataentry_2.bin"):
        metas, images = col._decode_photo_batches(entries, str(tmp_path), hdr=True)
    assert len(metas) == 2 and len(images) == 2
    # the broken bracket is merged from its dark and bright frames, in mid units
    assert metas[0]["_sat_scale"] == 4.0
    assert np.allclose(images[0], 100.0 / 16 * 4.0)        # bright frame / 16, x (400 / 100)
    entries[3]["entry_id"] = 2                                              # single, broken
    with pytest.warns(UserWarning):
        metas, images = col._decode_photo_batches(entries[3:], str(tmp_path), hdr=False)
    assert metas == [] and images == []


def _pb_fixed32(field, value):
    import struct
    return bytes([field << 3 | 5]) + struct.pack("<f", value)


def test_parse_dataentry_classifies_by_entry_type(tmp_path):
    # a scan that was cut short (completion code 4) is still a scan
    scan = tmp_path / "dataentry_480.proto"
    scan.write_bytes(_pb_varint(1, 4) + _pb_varint(2, 1) + _pb_varint(3, 100) + _pb_varint(4, 5))
    d = b.colour.parse_dataentry_proto(str(scan))
    assert d["kind"] == "scan" and d["complete"] is False and d["completion_code"] == 4

    cam = _pb_varint(1, 2) + _pb_fixed32(4, 1.5) + _pb_varint(11, 100)
    f7 = (_pb_varint(3, 3) + _pb_varint(4, 100) + _pb_bytes(6, cam) + _pb_varint(7, 92)
          + _pb_fixed32(11, 4.0) + _pb_bytes(13, _pb_varint(1, 2) + _pb_fixed32(2, 0.95)))
    photo = tmp_path / "dataentry_7.proto"
    photo.write_bytes(_pb_varint(1, 2) + _pb_varint(2, 2) + _pb_varint(3, 7) + _pb_varint(4, 5)
                      + _pb_bytes(7, f7))
    d = b.colour.parse_dataentry_proto(str(photo))
    assert d["kind"] == "photo" and d["complete"] is True
    p = d["photo"]
    assert p["cam_id"] == 2 and p["exposure"] == 100
    assert p["exposures_per_position"] == 3 and p["metered_exposure"] == 100
    assert p["exposure_ratio"] == 4.0
    assert p["scene_emissivity"] == 0.95 and p["emissivity_code"] == 2
    assert "fade" not in p and "roll_deg" not in p


def test_parse_datasequence_reads_the_column_table_as_bytes(tmp_path):
    table = (np.arange(2592) % 5 + 13).astype(np.uint8)
    M = np.eye(4, dtype="<f4").tobytes()
    cal = _pb_bytes(2, M) + _pb_bytes(3, M) + _pb_bytes(6, table.tobytes())
    path = tmp_path / "datasequence_7.proto"
    path.write_bytes(_pb_varint(1, 7) + _pb_bytes(13, _pb_bytes(1, _pb_varint(1, 1) + _pb_bytes(2, cal))))
    seq = b.parse_datasequence_proto(str(path))
    got = seq["cameras"][1]["column_table"]
    assert got.dtype == np.uint8 and np.array_equal(got, table)


def test_thermal_range_follows_the_scene():
    import blk360tool.colour as col
    rng = np.random.default_rng(0)
    cold = rng.uniform(27000, 29000, 10000)            # all below the old fixed range
    lo, hi = col.thermal_range(cold)
    assert 27000 <= lo < 27200 and 28800 < hi <= 29000
    rgb = col.thermal_palette(cold, lo, hi)
    assert (rgb.max(axis=1) == 0).mean() < 0.05       # not black
    assert col.thermal_range([]) == (col.THERMAL_RAW_LOW, col.THERMAL_RAW_HIGH)
    lo, hi = col.thermal_range(np.full(50, 30000.0))
    assert hi - lo == 100.0


def test_single_exposure_uses_the_metered_photo():
    import blk360tool.colour as col

    def entry(eid, exp, metered=None):
        return {"entry_id": eid, "photo": {"cam_id": 1, "azimuth": 0.0, "exposure": exp,
                                           "metered_exposure": metered}}
    # metered exposure is the brightest of the bracket here, not the middle one
    batches = col.photo_batches([entry(1, 100, 1600), entry(2, 400, 1600), entry(3, 1600, 1600)])
    assert [e["entry_id"] for e in batches[0][1]] == [3]
    batches = col.photo_batches([entry(1, 100), entry(2, 400), entry(3, 1600)])
    assert [e["entry_id"] for e in batches[0][1]] == [2]
