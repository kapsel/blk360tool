import numpy as np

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
    # 4 planes, 2x2; exposure ratios 1:4:16, saturation threshold 3800.
    dark = np.zeros((4, 2, 2), dtype=np.uint16)
    mid = np.zeros((4, 2, 2), dtype=np.uint16)
    bright = np.zeros((4, 2, 2), dtype=np.uint16)
    # plane 0: all exposures unsaturated -> bright/16 = 1600/16 = 100
    dark[0] = 100; mid[0] = 400; bright[0] = 1600
    # plane 1: bright saturated -> mid/4 = 400/4 = 100
    dark[1] = 100; mid[1] = 400; bright[1] = 4000
    # plane 2: bright and mid saturated -> dark/1 = 100
    dark[2] = 100; mid[2] = 4000; bright[2] = 4000
    # plane 3: bright 800 -> 800/16 = 50
    dark[3] = 50; mid[3] = 200; bright[3] = 800
    merged = b.hdr_merge([dark, mid, bright])
    assert merged[0].tolist() == [[100.0, 100.0], [100.0, 100.0]]
    assert merged[1].tolist() == [[100.0, 100.0], [100.0, 100.0]]
    assert merged[2].tolist() == [[100.0, 100.0], [100.0, 100.0]]
    assert merged[3].tolist() == [[50.0, 50.0], [50.0, 50.0]]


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


def test_blend_point_colours_single_photo_and_weights():
    cal = {
        "R": np.eye(3),
        "t": np.zeros(3),
        "P": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
    }
    img = np.zeros((4, 100, 100), dtype=np.uint16)
    img[0] = 100
    img[1] = 200
    img[2] = 50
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
    assert whole[0, 0] > whole[0, 2] and whole[3, 2] > whole[3, 0]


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

    seq = b.parse_datasequence_proto(str(path))
    s = b.colour.PHOTO_FOCAL_SCALE
    for cid in (1, 2, 3):
        cal = seq["cameras"][cid]
        assert np.allclose(np.diag(cal["P"])[:2], [1.8 * s, 2.4 * s])
        assert np.allclose(np.diag(cal["P_stored"])[:2], [1.8, 2.4])
        assert cal["P"][2, 2] == cal["P_stored"][2, 2]
    # the thermal camera keeps its stored focal length
    assert np.allclose(np.diag(seq["cameras"][4]["P"])[:2], [1.8, 2.4])

    raw = b.parse_datasequence_proto(str(path), focal_scale=1.0)
    assert np.allclose(raw["cameras"][1]["P"], raw["cameras"][1]["P_stored"])
