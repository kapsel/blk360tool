"""Colour / thermal helper library for the BLK360 raw->E57 reverse-engineering.

Derived black-box from capture bytes; see docs/development/NOTES.md.
Everything here is generic numpy / stdlib; JPEG 12-bit 4-channel decoding uses
ffmpeg's generic rawvideo output when available.

Key facts implemented here
--------------------------
dataentry_*.proto
  f1=1 scan, f2 scan id, f3 entry id, f4 sequence, f5 timestamp, f6 bin size,
  f8 scan geometry {f1 rows, f2 cols, f4 fov, f6 2pi}.
  f1=2 photo/thermal, f2=2, f3 entry id, f4 seq, f5 timestamp, f6 bytes,
  f7 {f1..f4, f6 {f1 camId, f2 w, f3 h, f4 azimuth (float), f6/f7 thermal
  raw range/temp, f8 whiteBalanceR, f9 1.0, f10 whiteBalanceB, f11 exposure},
  f8=1, f9=1, f11=4.0, f13 {f1=2, f2=0.05}.
  camId 1,2,3 = RGB cameras; camId 4 = FLIR Lepton thermal (160x120 uint16).

datasequence_*.proto
  f1 sequence, f13 calibration message:
    repeated f1 { f1 camId (3,2,1,4), f2 { f2 4x4 pose, f3 4x4 projection,
      f4 10 distortion floats, f5 16 flags, f6 2592 bytes, f7 32x24x3
      vignetting RGB gain grid (24 rows x 32 cols; header 32,24,1/31,1/23,0,0),
      f9 4x4 colour matrix (3x3 upper-left, row-vector convention) } }
    f15 device info, f18 setup name.

Pose convention (target X,Y,Z frame):
  p_cam = R_c @ Q @ Rz(-azimuth) @ p_world + t_c
  R_c, t_c from datasequence camera f2 (top-left 3x3, bottom row translation).
  Q is the fixed calibration-frame -> scan-frame rotation (axis convention);
  a fitted value for seq24 is Q_FIT (from visiblePoints counts).
  Projection: u = W/2 + (P[0,0]*W/2)*(x/z) + P[2,0]*W/2
              v = H/2 + (P[1,1]*H/2)*(y/z) + P[2,1]*H/2
  (for RGB H/W=972/1296; for thermal 120/160).

JPEG photos are 1296x972, 12-bit, 4 components; ffmpeg rawvideo gives
yuv444p16le-equivalent raw planes with 12-bit values in the top bits (>>4).
Three exposures per (camId, azimuth) have ratio 1:4:16.

Colour pipeline (target colour XML):
  linear = HDR/exposure merge of 3 JPEGs, white balance * (WB_R, 1, WB_B),
  target_rgb = linear @ colour_matrix_3x3 (row-vector), clipped to uint8.
  Vignetting gain grid f7 is a 32x24 RGB radial gain table.

Thermal:
  raw uint16 120x160 T-linear centi-K; map t = clip((v-rawLow)/(rawHigh-rawLow))
  through piecewise-linear palette anchors (black-purple-red-orange-yellow-white).
  Not seen by IR camera -> (96,96,96).
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

from .image_io import (
    _box_blur_rgb,
    _resize_rgb,
    _unsharp_rgb,
    adjust_rgb,
    denoise_rgb,
    make_contact_sheet,
    read_png_rgb,
    tone_map_rgb,
    write_png16_rgb,
    write_png_rgb,
)

# ---------------------------------------------------------------------------
# protobuf wire parser
# ---------------------------------------------------------------------------


from .proto import parse_proto as _parse_pb
from .tools import find_ffmpeg


def _fields(pb, field):
    return [v for f, w, v in pb if f == field]


def _first(pb, field, default=None):
    x = _fields(pb, field)
    return x[0] if x else default


def _scalar(pb, field, default=None):
    for f, w, v in pb:
        if f == field and w == 0:
            return v
    return default


def _f32s(blob):
    return np.frombuffer(blob, dtype="<f4").astype(float)


def _mat4(blob):
    return _f32s(blob).reshape(4, 4)


# ---------------------------------------------------------------------------
# raw metadata parsing
# ---------------------------------------------------------------------------


def parse_dataentry_proto(path):
    """Parse a raw/dataentry_*.proto (or counterpart) into a metadata dict."""
    with open(path, "rb") as f:
        pb = _parse_pb(f.read())
    kind_id = _scalar(pb, 1)
    out = {
        "file": os.path.basename(path),
        "kind_id": kind_id,
        "subtype": _scalar(pb, 2),
        "entry_id": _scalar(pb, 3),
        "sequence": _scalar(pb, 4),
        "timestamp": _scalar(pb, 5),
        "size": _scalar(pb, 6),
    }
    if kind_id == 1 or (kind_id == 2 and out["subtype"] == 1):
        out["kind"] = "scan"
        f8 = _first(pb, 8)
        if f8:
            p = _parse_pb(f8)
            f3 = _first(p, 3)
            q = _parse_pb(f3) if f3 else p
            out["scan"] = {
                "rows": _scalar(q, 1),
                "cols": _scalar(q, 2),
                "fov": struct.unpack("<f", _first(q, 4))[0] if _first(q, 4) else None,
                "twopi": struct.unpack("<f", _first(q, 6))[0] if _first(q, 6) else None,
                "flag": _scalar(q, 7),
                "f1": _scalar(p, 1),
                "f2": _scalar(p, 2),
            }
        return out

    # type 2 photo/thermal (also type 3 = IMU in seq24)
    out["kind"] = "imu" if kind_id == 3 else "photo"
    f7 = _first(pb, 7)
    if not f7:
        return out
    p = _parse_pb(f7)
    cam_blob = _first(p, 6)
    cam = _parse_pb(cam_blob) if cam_blob else []
    fl = {f: struct.unpack("<f", v)[0] for f, w, v in cam if w == 5}
    cd = {f: v for f, w, v in cam if w == 0}
    fade = _first(p, 13)
    fade_d = {}
    if fade:
        for f, w, v in _parse_pb(fade):
            if w == 0:
                fade_d[f] = v
            elif w == 5:
                fade_d[f] = struct.unpack("<f", v)[0]
    out["photo"] = {
        "cam_id": cd.get(1),
        "width": cd.get(2),
        "height": cd.get(3),
        "azimuth": fl.get(4),
        "thermal_a": fl.get(6),
        "thermal_b": fl.get(7),
        "white_balance_r": fl.get(8, 1.0),
        "white_balance_g": fl.get(9, 1.0),
        "white_balance_b": fl.get(10, 1.0),
        "exposure": cd.get(11),
        "roll_deg": _scalar(p, 7),
        "fade": fade_d,
    }
    if cd.get(1) == 4:
        out["kind"] = "thermal"
    return out


# The stored focal lengths of the three photo cameras are about 5% too short
# (field of view too wide): overlapping photos of one scan disagree by 1-2.5
# degrees, the same at every assumed distance. Fitted on our own scans by
# phase correlation of photo overlaps; see docs/development/NOTES.md (Dec 30).
PHOTO_FOCAL_SCALE = 1.05
PHOTO_CAMERAS = (1, 2, 3)


def parse_datasequence_proto(path, focal_scale=None):
    """Parse raw/datasequence_*.proto: sequence metadata + camera calibration.

    ``cal["P"]`` of the photo cameras has the focal terms multiplied by
    ``focal_scale`` (default ``PHOTO_FOCAL_SCALE``; 1.0 gives the stored
    values). The stored matrix is always kept in ``cal["P_stored"]``.
    """
    if focal_scale is None:
        focal_scale = PHOTO_FOCAL_SCALE
    with open(path, "rb") as f:
        pb = _parse_pb(f.read())
    out = {"sequence": _scalar(pb, 1), "cameras": {}}
    f15 = _first(pb, 15)
    if f15:
        p = _parse_pb(f15)
        dev = _parse_pb(_first(p, 1)) if _first(p, 1) else []
        meta = _parse_pb(_first(p, 2)) if _first(p, 2) else []
        out["device"] = {
            "name": _first(dev, 1, b"").decode(errors="replace"),
            "serial": _first(dev, 2, b"").decode(errors="replace"),
            "kernel": _first(meta, 1, b"").decode(errors="replace"),
            "firmware": _first(meta, 2, b"").decode(errors="replace"),
        }
    out["setup"] = _first(pb, 18, b"").decode(errors="replace") if _first(pb, 18) else None

    f13 = _first(pb, 13)
    if not f13:
        return out
    for f, w, v in _parse_pb(f13):
        if f != 1 or w != 2:
            continue
        ent = _parse_pb(v)
        cam_id = _scalar(ent, 1)
        f2 = _first(ent, 2)
        if not f2:
            continue
        sub = _parse_pb(f2)
        d = {ff: vv for ff, ww, vv in sub if ww == 2}
        if 2 not in d or 3 not in d:
            continue
        M = _mat4(d[2])
        P_stored = _mat4(d[3])
        P = P_stored.copy()
        if cam_id in PHOTO_CAMERAS:
            P[0, 0] *= focal_scale
            P[1, 1] *= focal_scale
        cal = {
            "R": M[:3, :3].copy(),
            "t": M[3, :3].copy(),
            "P": P,
            "P_stored": P_stored.copy(),
            "f4_distortion": _f32s(d[4]).copy() if 4 in d else None,
            "f5_flags": _f32s(d[5]).copy() if 5 in d else None,
            "f6_u16": np.frombuffer(d[6], dtype="<u2").copy() if 6 in d else None,
        }
        if 7 in d:
            raw = _f32s(d[7])
            # header: nx, ny, 1/(nx-1), 1/(ny-1), 0, 0; grid row(y) x col(x) x rgb
            cal["vignette_header"] = raw[:6].copy()
            cal["vignette_grid"] = raw[6:].reshape(24, 32, 3).copy()
        if 9 in d:
            cal["colour_matrix"] = _mat4(d[9])[:3, :3].copy()
            cal["colour_matrix4"] = _mat4(d[9])
        out["cameras"][cam_id] = cal
    return out


def inventory_raw(raw_dir):
    """Scan raw_dir and return list of metadata dicts sorted by entry_id."""
    items = []
    for fn in os.listdir(raw_dir):
        if fn.startswith("dataentry_") and fn.endswith(".proto"):
            items.append(parse_dataentry_proto(os.path.join(raw_dir, fn)))
    items.sort(key=lambda d: d.get("entry_id") or 10**9)
    return items


# ---------------------------------------------------------------------------
# E57 reader accessors
# ---------------------------------------------------------------------------

from .e57read import clean_xml as _clean_xml, read_points as _read_points


def read_e57_points(path, max_blocks=None):
    return _read_points(path, max_blocks=max_blocks)


def read_e57_xml(path):
    return _clean_xml(path)


# ---------------------------------------------------------------------------
# JPEG / thermal decoding
# ---------------------------------------------------------------------------


def _jpeg12_shape(n_words):
    n = int(n_words)
    if n == 4 * 972 * 1296:
        h, w = 972, 1296
    elif n == 4 * 160 * 120:
        h, w = 120, 160
    else:
        h = int(round((n / 4 / (4 / 3)) ** 0.5)) if n else 0
        w = n // (4 * h) if h else 0
        if h <= 0 or w <= 0 or n != 4 * h * w:
            raise RuntimeError(f"unexpected ffmpeg JPEG output size {n}")
    return h, w


def _decode_jpeg12_rgb_planes(buf, path="<jpeg>"):
    arr = np.frombuffer(buf, dtype="<u2")
    h, w = _jpeg12_shape(arr.size)
    return (arr.reshape(4, h, w) >> 4).astype(np.uint16)


_JPEG_CACHE_VERSION = "jpeg12-v1"


def _imagecodecs():
    """The ``imagecodecs`` module if installed and not disabled, else None.

    ``BLK360TOOL_JPEG_BACKEND=ffmpeg`` forces the ffmpeg decoder.
    """
    if os.environ.get("BLK360TOOL_JPEG_BACKEND", "").strip().lower() == "ffmpeg":
        return None
    try:
        import imagecodecs
    except ImportError:
        return None
    return imagecodecs if hasattr(imagecodecs, "jpeg8_decode") else None


def jpeg12_backend():
    """Decoder used for 12-bit RGB photos: ``"imagecodecs"`` (in-process
    libjpeg-turbo), ``"ffmpeg"`` (external binary) or None if neither is
    available.  The two agree to within one 12-bit level (IDCT rounding)."""
    if _imagecodecs() is not None:
        return "imagecodecs"
    return "ffmpeg" if find_ffmpeg(required=False) is not None else None


def _decode_jpeg12_imagecodecs(codecs, path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        arr = codecs.jpeg8_decode(data, colorspace="CMYK", outcolorspace="CMYK")
    except Exception as exc:
        raise RuntimeError(f"JPEG decode failed for {path}: {exc}") from exc
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise RuntimeError(f"unexpected JPEG layout {arr.shape} for {path}")
    return np.ascontiguousarray(np.moveaxis(arr, -1, 0).astype(np.uint16))


def _jpeg_cache_dir(cache_dir=None):
    if cache_dir is not None:
        return os.path.abspath(os.fspath(cache_dir))
    env = os.environ.get("BLK360TOOL_CACHE_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.join(tempfile.gettempdir(), "blk360tool-cache")


def _jpeg_cache_enabled(use_cache=None):
    if use_cache is not None:
        return bool(use_cache)
    if _imagecodecs() is not None:
        # In-process decoding is faster than loading a compressed cache entry.
        return False
    env = os.environ.get("BLK360TOOL_DISABLE_CACHE", "")
    if str(env).strip().lower() in ("1", "true", "yes", "on"):
        return False
    env = os.environ.get("BLK360TOOL_DISABLE_JPEG_CACHE", "")
    if str(env).strip().lower() in ("1", "true", "yes", "on"):
        return False
    return True


def _jpeg_cache_path(path, cache_dir=None):
    import hashlib
    path = os.fspath(path)
    try:
        st = os.stat(path)
        sig = (f"{_JPEG_CACHE_VERSION}|{os.path.abspath(path)}|"
               f"{st.st_size}|{st.st_mtime_ns}")
    except OSError:
        sig = f"{_JPEG_CACHE_VERSION}|{path}"
    if _imagecodecs() is not None:
        sig += "|imagecodecs"
    key = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return os.path.join(_jpeg_cache_dir(cache_dir), f"jpeg_{key}.npz")


def _jpeg_cache_load(path, cache_dir=None):
    from .tools import atomic_output  # noqa: F401
    cp = _jpeg_cache_path(path, cache_dir)
    if not os.path.isfile(cp):
        return None
    try:
        with np.load(cp, allow_pickle=False) as z:
            arr = np.asarray(z["planes"])
        if arr.ndim == 3 and arr.shape[0] == 4 and arr.dtype == np.uint16:
            return np.ascontiguousarray(arr)
    except Exception:
        pass
    return None


def _jpeg_cache_store(path, arr, cache_dir=None):
    from .tools import atomic_output
    cp = _jpeg_cache_path(path, cache_dir)
    try:
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        with atomic_output(cp) as tmp:
            with open(tmp, "wb") as f:
                np.savez_compressed(f, planes=np.asarray(arr, dtype=np.uint16))
    except OSError:
        pass
    return cp


def decode_jpeg12(path, *, use_cache=None, cache_dir=None):
    """Decode a 12-bit 4-component BLK360 JPEG to (4, H, W) uint16 values 0..4095.

    Uses ``imagecodecs`` (libjpeg-turbo, in-process) when it is installed,
    otherwise ffmpeg generic rawvideo (yuva444p16le) via stdout pipe (no temp
    files; output samples are 12-bit << 4).  Decoded planes are cached in the cache
    directory (``BLK360TOOL_CACHE_DIR`` or the system temp cache) keyed by
    path/size/mtime so repeated colouring/panorama/undistort runs avoid
    re-decoding unchanged JPEG files.  With ``imagecodecs`` the cache is off
    unless ``use_cache=True``: decoding is faster than reading it back.  Pass ``use_cache=False`` (or set
    ``BLK360TOOL_DISABLE_CACHE=1`` / ``BLK360TOOL_DISABLE_JPEG_CACHE=1``) to
    disable.  Thread-safe; for multiple photos prefer
    :func:`decode_jpeg12_batch`, which decodes a whole concat batch in one
    ffmpeg process.
    Returns uint16 planes (R,G,B,plane3) with values <=4095.
    """
    path = os.fspath(path)
    if os.path.getsize(path) == 38400:
        raise ValueError("thermal frame, not a JPEG")
    if _jpeg_cache_enabled(use_cache):
        cached = _jpeg_cache_load(path, cache_dir)
        if cached is not None:
            return cached
    codecs = _imagecodecs()
    if codecs is not None:
        arr = _decode_jpeg12_imagecodecs(codecs, path)
        if _jpeg_cache_enabled(use_cache):
            _jpeg_cache_store(path, arr, cache_dir)
        return arr
    try:
        ffmpeg = find_ffmpeg()
    except FileNotFoundError as exc:
        raise RuntimeError(str(exc)) from exc
    res = subprocess.run(
        [ffmpeg, "-v", "error", "-i", path, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "yuva444p16le", "pipe:1"],
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"ffmpeg JPEG decode failed for {path}: "
            + res.stderr.decode(errors="replace").strip()
        )
    try:
        arr = _decode_jpeg12_rgb_planes(res.stdout, path)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} for {path}") from exc
    if _jpeg_cache_enabled(use_cache):
        _jpeg_cache_store(path, arr, cache_dir)
    return arr


def _concat_quote(path):
    p = os.path.abspath(os.fspath(path))
    if os.name == "nt":
        p = p.replace("\\", "/")
    return p.replace("'", "'\\''")


def decode_jpeg12_batch(paths, *, shape=(972, 1296), batch_size=None,
                        use_cache=None, cache_dir=None):
    """Decode multiple 12-bit 4-component JPEGs with batched ffmpeg calls.

    Paths of equal dimensions are fed to ffmpeg's concat demuxer through a
    temporary list file, decoding all frames in one process per batch.
    Unchanged files are served from the JPEG decode cache when enabled (see
    :func:`decode_jpeg12`).  If a batch fails (e.g. one corrupt/non-JPEG
    entry) it falls back to per-file :func:`decode_jpeg12` so the error
    pinpoints the bad file.  Returns a list of ``(4, H, W)`` uint16 arrays in
    input order.
    """
    paths = [os.fspath(p) for p in paths]
    if not paths:
        return []
    cache_on = _jpeg_cache_enabled(use_cache)
    results = [None] * len(paths)
    missing = []
    missing_pos = []
    if cache_on:
        # Deduplicate cache hits and misses while preserving input order.
        keyed = {}
        for i, p in enumerate(paths):
            if p in keyed:
                results[i] = keyed[p]
                continue
            cached = _jpeg_cache_load(p, cache_dir)
            if cached is not None:
                keyed[p] = cached
                results[i] = cached
            else:
                missing.append(p)
                missing_pos.append(i)
    else:
        missing = list(paths)
        missing_pos = list(range(len(paths)))
    if missing:
        decoded = []
        if len(missing) == 1 or _imagecodecs() is not None:
            decoded = [decode_jpeg12(p, use_cache=cache_on, cache_dir=cache_dir)
                       for p in missing]
        else:
            try:
                ffmpeg = find_ffmpeg()
            except FileNotFoundError as exc:
                raise RuntimeError(str(exc)) from exc
            h, w = int(shape[0]), int(shape[1])
            expected_words = 4 * h * w
            chunk = len(missing) if batch_size is None else max(1, int(batch_size))
            for start in range(0, len(missing), chunk):
                part = missing[start:start + chunk]
                if len(part) == 1:
                    decoded.append(decode_jpeg12(part[0], use_cache=cache_on,
                                                 cache_dir=cache_dir))
                    continue
                tmp = tempfile.NamedTemporaryFile(
                    mode="w", suffix=".ffconcat", delete=False,
                    encoding="utf-8")
                try:
                    for p in part:
                        tmp.write(f"file '{_concat_quote(p)}'\n")
                    tmp.close()
                    res = subprocess.run(
                        [ffmpeg, "-v", "error", "-f", "concat", "-safe", "0",
                         "-i", tmp.name, "-f", "rawvideo",
                         "-pix_fmt", "yuva444p16le", "pipe:1"],
                        capture_output=True,
                    )
                finally:
                    try:
                        os.unlink(tmp.name)
                    except OSError:
                        pass
                if (res.returncode == 0
                        and len(res.stdout) == len(part) * expected_words * 2):
                    arr = np.frombuffer(res.stdout, dtype="<u2").reshape(
                        len(part), 4, h, w)
                    frame_list = [(arr[i] >> 4).astype(np.uint16)
                                  for i in range(len(part))]
                    decoded.extend(frame_list)
                    if cache_on:
                        for p, fr in zip(part, frame_list):
                            _jpeg_cache_store(p, fr, cache_dir)
                else:
                    # Per-file fallback yields a precise error for corrupt entries.
                    for p in part:
                        try:
                            decoded.append(decode_jpeg12(
                                p, use_cache=cache_on, cache_dir=cache_dir))
                        except TypeError:
                            decoded.append(decode_jpeg12(p))
        for pos, fr in zip(missing_pos, decoded):
            results[pos] = fr
    return results


def decode_thermal(path):
    """Read a 38400-byte thermal dataentry .bin -> (120, 160) uint16 LE."""
    raw = np.fromfile(path, dtype="<u2")
    if raw.size != 160 * 120:
        raise ValueError(f"expected 38400 B thermal frame, got {raw.size*2} B")
    return raw.reshape(120, 160)


def _invert_lens_bend(xd, yd, distortion, iters=10):
    """Numerically invert lens_bend for small arrays (used for auto-fit)."""
    if distortion is None:
        return np.asarray(xd, dtype=np.float64), np.asarray(yd, dtype=np.float64)
    x = np.asarray(xd, dtype=np.float64).copy()
    y = np.asarray(yd, dtype=np.float64).copy()
    eps = 1e-5
    for _ in range(int(iters)):
        bx, by = lens_bend(x, y, distortion)
        fx, fy = bx - xd, by - yd
        if float(np.max(np.abs(fx))) + float(np.max(np.abs(fy))) < 1e-12:
            break
        bx1, by1 = lens_bend(x + eps, y, distortion)
        bx2, by2 = lens_bend(x, y + eps, distortion)
        j11 = (bx1 - bx) / eps
        j12 = (bx2 - bx) / eps
        j21 = (by1 - by) / eps
        j22 = (by2 - by) / eps
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dx = (j22 * fx - j12 * fy) / det
        dy = (-j21 * fx + j11 * fy) / det
        x = x - dx
        y = y - dy
    return x, y


def undistort_image(img, cal, *, out_width=None, out_height=None, fill=0,
                    apply_distortion=True, auto_scale=True):
    """Undistort a decoded photo/image using calibrated lens distortion.

    ``img`` may be a ``(C, H, W)`` plane stack (as returned by
    :func:`decode_jpeg12`) or an ``(H, W, C)`` image.  The output has the same
    layout and dtype, defaulting to the input dimensions.  The mapping uses
    the forward lens model: each output (rectified pinhole) pixel is mapped
    to its source pixel via :func:`lens_bend` and bilinearly sampled.  With
    ``auto_scale`` the rectified focal scale is fitted from the source image
    corners so the full source FOV is retained without border cropping.

    Returns ``(rectified_image, coverage_mask)``.
    """
    arr = np.asarray(img)
    if arr.ndim != 3:
        raise ValueError("undistort_image expects a 3-D image array")
    # Detect layout: (C,H,W) if first axis is small and last is much larger;
    # otherwise assume (H,W,C).
    if arr.shape[0] <= 4 and arr.shape[2] > arr.shape[0]:
        channel_first = True
        planes = arr
        c, h, w = planes.shape
    else:
        channel_first = False
        c = arr.shape[2]
        h, w = arr.shape[:2]
        planes = arr.transpose(2, 0, 1)
    ow = int(out_width) if out_width is not None else w
    oh = int(out_height) if out_height is not None else h
    P = np.asarray(cal["P"], dtype=np.float64)
    fx, fy = float(P[0, 0]), float(P[1, 1])
    cx, cy = float(P[2, 0]), float(P[2, 1])
    dist = cal.get("f4_distortion") if apply_distortion else None
    sx = sy = 1.0
    if dist is not None and auto_scale:
        # Find the undistorted normalised coordinates for the four source
        # image corners, then choose the focal scale so the rectified output
        # corners match the source field of view.
        corn_u = np.array([0.0, w - 1.0, 0.0, w - 1.0], dtype=np.float64)
        corn_v = np.array([0.0, 0.0, h - 1.0, h - 1.0], dtype=np.float64)
        xd = (corn_u - w / 2.0 - cx * w / 2.0) / (fx * w / 2.0)
        yd = (corn_v - h / 2.0 - cy * h / 2.0) / (fy * h / 2.0)
        xu, yu = lens_bend(xd, yd, dist)
        rx = np.abs(xd) / np.maximum(np.abs(xu), 1e-9)
        ry = np.abs(yd) / np.maximum(np.abs(yu), 1e-9)
        sx = float(np.max(rx))
        sy = float(np.max(ry))
        if not np.isfinite(sx) or sx <= 0:
            sx = 1.0
        if not np.isfinite(sy) or sy <= 0:
            sy = 1.0
    hw_o, hh_o = ow / 2.0, oh / 2.0
    uu = np.arange(ow, dtype=np.float64)[None, :]
    vv = np.arange(oh, dtype=np.float64)[:, None]
    xn = (uu - hw_o - cx * hw_o) / (sx * fx * hw_o)
    yn = (vv - hh_o - cy * hh_o) / (sy * fy * hh_o)
    xn = np.broadcast_to(xn, (oh, ow)).copy()
    yn = np.broadcast_to(yn, (oh, ow)).copy()
    if dist is not None:
        xd, yd = lens_bend_inverse(xn, yn, dist)
    else:
        xd, yd = xn, yn
    hw, hh = w / 2.0, h / 2.0
    us = hw + fx * hw * xd + cx * hw
    vs = hh + fy * hh * yd + cy * hh
    inside = ((us >= 0.0) & (us <= w - 1.0)
              & (vs >= 0.0) & (vs <= h - 1.0))
    u0 = np.clip(np.floor(us).astype(np.int64), 0, max(w - 2, 0))
    v0 = np.clip(np.floor(vs).astype(np.int64), 0, max(h - 2, 0))
    u1 = np.clip(u0 + 1, 0, w - 1)
    v1 = np.clip(v0 + 1, 0, h - 1)
    fu = np.clip(us - u0, 0.0, 1.0).astype(np.float32)
    fv = np.clip(vs - v0, 0.0, 1.0).astype(np.float32)
    out = np.full((c, oh, ow), fill, dtype=planes.dtype)
    for k in range(c):
        src = planes[k].astype(np.float32)
        val = ((src[v0, u0] * (1 - fu) + src[v0, u1] * fu) * (1 - fv)
               + (src[v1, u0] * (1 - fu) + src[v1, u1] * fu) * fv)
        if np.issubdtype(planes.dtype, np.integer):
            info = np.iinfo(planes.dtype)
            val = np.clip(np.round(val), info.min, info.max)
        out[k, inside] = val[inside].astype(planes.dtype)
    if not channel_first:
        out = out.transpose(1, 2, 0)
    return out, inside


def undistort_jpeg12(path, cal, **kwargs):
    """Decode a raw 12-bit JPEG and return ``(rectified_4planes, coverage)``."""
    img = decode_jpeg12(path)
    return undistort_image(img, cal, **kwargs)


def hdr_merge(exposures, rel_exposures=None, saturation=2400, soft=800):
    """Merge bracketed 4-plane images ordered dark->mid->bright.

    exposures: list of (4,H,W) uint16 arrays; rel exposures default [1,4,16].
    Returns float32 (4,H,W) in units of the dark exposure.

    The exposure is chosen per pixel, not per plane: once any plane of a
    pixel nears saturation (the sensor clips at about 4039), the other planes
    of that pixel are no longer proportional to the light either, and red and
    blue already turn non-linear from about 2000-2500 (blue can read 5-9x the
    darker exposure instead of 4x), so the whole pixel comes from the next
    darker exposure.  The change is faded in over ``soft``
    levels below ``saturation`` of the pixel's brightest plane.
    """
    if rel_exposures is None:
        rel_exposures = [1.0, 4.0, 16.0]
    imgs = [e.astype(np.float32) / r for e, r in zip(exposures, rel_exposures)]
    out = imgs[0]
    for n in range(1, len(imgs)):
        top = exposures[n].max(axis=0).astype(np.float32)
        w = np.clip((float(saturation) - top) / float(soft), 0.0, 1.0)[None]
        out = out + (imgs[n] - out) * w
    return out


# ---------------------------------------------------------------------------
# calibration geometry
# ---------------------------------------------------------------------------

# Fitted calibration-frame -> scan-frame rotation for seq24 (see findings).
Q_FIT = np.array(
    [
        [0.03581, -0.99922, 0.01639],
        [-0.05264, -0.01826, -0.99845],
        [0.99797, 0.03489, -0.05325],
    ]
)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_pose(cal, azimuth, Q=None, head_sign=-1.0, use_translation=True):
    """Return world->camera rotation R_wc and translation t for a photo.

    p_cam = R_wc @ p_world + t.  Head rotates around scan Z by azimuth.
    """
    if Q is None:
        Q = Q_FIT
    R_wc = cal["R"] @ Q @ rot_z(head_sign * azimuth)
    t = cal["t"] if use_translation else np.zeros(3)
    return R_wc, t


def lens_bend(x, y, distortion):
    """Apply calibrated lens distortion to normalised camera coordinates.

    ``distortion`` is the 10-float CamParam ``f4_distortion`` array:
    ``[k1, k2, p1, p2, k3, kd1, kd2, kd3, p3, p4]`` (radial rational plus
    tangential terms).  Returns distorted ``(x, y)``.
    """
    if distortion is None:
        return x, y
    c = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if c.size < 10:
        c = np.concatenate([c, np.zeros(10 - c.size)])
    k1, k2, p1, p2, k3, kd1, kd2, kd3, p3, p4 = c[:10]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    denom = 1.0 + kd1 * r2 + kd2 * r4 + kd3 * r6
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom
    tang = 1.0 + p3 * r2 + p4 * r4
    xd = radial * x + (2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)) * tang
    yd = radial * y + (p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y) * tang
    return xd, yd


def lens_bend_inverse(x, y, distortion, iters=8):
    """Inverse of :func:`lens_bend` (undistorted ray -> distorted pixel).

    The calibration array stored in the raw sequence is used as a correction
    from pixel-style normalized coordinates to pinhole rays; projection uses
    this inverse mapping.  Solved with vectorised Newton iterations.
    """
    if distortion is None:
        return x, y
    xd = np.asarray(x, dtype=np.float64).copy()
    yd = np.asarray(y, dtype=np.float64).copy()
    x = xd.copy()
    y = yd.copy()
    c = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if c.size < 10:
        c = np.concatenate([c, np.zeros(10 - c.size)])
    k1, k2, p1, p2, k3, kd1, kd2, kd3, p3, p4 = c[:10]
    for _ in range(int(iters)):
        bx, by = lens_bend(x, y, distortion)
        fx = bx - xd
        fy = by - yd
        if float(np.max(np.abs(fx))) + float(np.max(np.abs(fy))) < 1e-10:
            break
        # Analytic derivatives of radial/tangential bend.
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        den = 1.0 + kd1 * r2 + kd2 * r4 + kd3 * r6
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        dnum = 2 * k1 + 4 * k2 * r2 + 6 * k3 * r4
        dden = 2 * kd1 + 4 * kd2 * r2 + 6 * kd3 * r4
        rad = num / den
        drad = (dnum * den - num * dden) / (den * den)
        tang = 1.0 + p3 * r2 + p4 * r4
        dtang = 2 * p3 + 4 * p4 * r2
        tx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        ty = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        # derivative components (x,y are symmetric under swapping x/y here)
        dr_dx = drad * (2 * x)
        dr_dy = drad * (2 * y)
        dt_dx = dtang * (2 * x)
        dt_dy = dtang * (2 * y)
        dtx_dx = 2 * p1 * y + p2 * (2 * x + 4 * x)
        dtx_dy = 2 * p1 * x + p2 * (2 * y)
        dty_dx = p1 * (2 * x) + 2 * p2 * y
        dty_dy = p1 * (2 * y + 4 * y) + 2 * p2 * x
        j11 = rad + x * dr_dx + dtx_dx * tang + tx * dt_dx
        j12 = x * dr_dy + dtx_dy * tang + tx * dt_dy
        j21 = y * dr_dx + dty_dx * tang + ty * dt_dx
        j22 = rad + y * dr_dy + dty_dy * tang + ty * dt_dy
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dx = (j22 * fx - j12 * fy) / det
        dy = (-j21 * fx + j11 * fy) / det
        x = x - dx
        y = y - dy
    return x, y


def _frame_ray_limits(P, width, height, distortion, margin=1.25):
    """Bounds on |x|, |y| of the undistorted rays that can reach the frame.

    The frame border is mapped through :func:`lens_bend` (pixel -> ray) and
    the largest ray coordinate seen is widened by ``margin``.
    """
    hw, hh = width / 2.0, height / 2.0
    fx, fy = P[0, 0] * hw, P[1, 1] * hh
    cx, cy = hw + P[2, 0] * hw, hh + P[2, 1] * hh
    t = np.linspace(0.0, 1.0, 129)
    us = np.concatenate([t * width, t * width, np.zeros_like(t), np.full_like(t, width)])
    vs = np.concatenate([np.zeros_like(t), np.full_like(t, height), t * height, t * height])
    xd = (us - cx) / (fx if abs(fx) > 1e-12 else 1e-12)
    yd = (vs - cy) / (fy if abs(fy) > 1e-12 else 1e-12)
    xr, yr = lens_bend(xd, yd, distortion)
    lim_x = margin * float(max(np.max(np.abs(xr)), np.max(np.abs(xd))))
    lim_y = margin * float(max(np.max(np.abs(yr)), np.max(np.abs(yd))))
    if not (np.isfinite(lim_x) and np.isfinite(lim_y)):
        return np.inf, np.inf
    return lim_x, lim_y


def project_points(points_xyz, R_wc, t, P, width, height, *,
                   distortion=None, apply_distortion=True):
    """Project (N,3) points; returns dict u,v,z,inside (with 0.1m z guard).

    When ``distortion`` (the CamParam ``f4_distortion`` array) is supplied,
    calibrated lens distortion is applied to normalised camera coordinates
    before mapping through P.  ``apply_distortion=False`` keeps the legacy
    pinhole-only projection for comparison.
    """
    p = points_xyz.astype(np.float64) @ R_wc.T + t
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    good = z > 0.1
    zz = np.where(good, z, 1.0)
    xn = np.where(good, x / zz, 0.0)
    yn = np.where(good, y / zz, 0.0)
    hw, hh = width / 2.0, height / 2.0
    if apply_distortion and distortion is not None:
        # The lens model is only worth evaluating near the frame.  Points whose
        # pinhole ray lies well beyond the rays of the frame border cannot
        # land inside it; they keep their pinhole coordinates (still outside).
        # The Newton solve can also fail to converge for a ray near the edge of
        # the lens model's valid range; such points are dropped, not guessed.
        lim_x, lim_y = _frame_ray_limits(P, width, height, distortion)
        near = good & (np.abs(xn) < lim_x) & (np.abs(yn) < lim_y)
        good = near
        if near.any():
            idx = np.flatnonzero(near)
            rx, ry = xn[idx], yn[idx]
            bx, by = lens_bend_inverse(rx, ry, distortion)
            fx, fy = lens_bend(bx, by, distortion)
            solved = np.hypot(fx - rx, fy - ry) < 1e-4
            xn = xn.copy()
            yn = yn.copy()
            xn[idx] = bx
            yn[idx] = by
            good = good.copy()
            good[idx[~solved]] = False
    u = hw + (P[0, 0] * hw) * xn + P[2, 0] * hw
    v = hh + (P[1, 1] * hh) * yn + P[2, 1] * hh
    inside = good & (u >= 0) & (u < width - 1e-3) & (v >= 0) & (v < height - 1e-3)
    return {"u": u, "v": v, "z": z, "inside": inside}


def sample_image_planes(img, u, v, bilinear=False):
    """Sample (C,H,W) array at float (u,v).  Returns (N,C)."""
    H, W = img.shape[1], img.shape[2]
    if bilinear:
        u0 = np.floor(u).astype(np.int32)
        v0 = np.floor(v).astype(np.int32)
        u1 = np.clip(u0 + 1, 0, W - 1)
        v1 = np.clip(v0 + 1, 0, H - 1)
        u0 = np.clip(u0, 0, W - 1)
        v0 = np.clip(v0, 0, H - 1)
        fu = (u - np.floor(u)).astype(np.float32)
        fv = (v - np.floor(v)).astype(np.float32)
        cols = []
        for c in range(img.shape[0]):
            a = img[c]
            val = (a[v0, u0] * (1 - fu) * (1 - fv) + a[v0, u1] * fu * (1 - fv)
                   + a[v1, u0] * (1 - fu) * fv + a[v1, u1] * fu * fv)
            cols.append(val)
        return np.stack(cols, axis=1)
    ui = np.clip(u.astype(np.int32), 0, W - 1)
    vi = np.clip(v.astype(np.int32), 0, H - 1)
    return np.stack([img[c][vi, ui] for c in range(img.shape[0])], axis=1)


_VIGNETTE_CACHE = {}
_VIGNETTE_CACHE_MAX = 8


def vignette_gain(cal, width, height, flip_x=False, flip_y=False,
                  per_channel=False):
    """Bilinear sample of the 32x24 RGB vignetting gain grid -> (H,W,3).

    By default only the grid's green channel is used, for all three colour
    channels: it corrects the brightness falloff without the grid's colour
    differences, which made neighbouring cameras disagree in colour where
    their photos overlap (see docs/development/NOTES.md, Dec 30).
    ``per_channel=True`` applies the red/green/blue grids separately.

    Results are cached by grid contents and size (a scan colours every photo
    once per chunk, all with the same few grids); the returned array is
    read-only.
    """
    grid = cal.get("vignette_grid")
    if grid is None:
        return np.ones((height, width, 3))
    g = np.ascontiguousarray(grid, dtype=np.float64)
    if not per_channel and g.ndim == 3 and g.shape[2] == 3:
        g = np.ascontiguousarray(np.repeat(g[:, :, 1:2], 3, axis=2))
    key = (g.shape, g.tobytes(), int(width), int(height), bool(flip_x), bool(flip_y))
    hit = _VIGNETTE_CACHE.get(key)
    if hit is not None:
        return hit
    out = _vignette_gain(g, width, height, flip_x, flip_y)
    out.setflags(write=False)
    if len(_VIGNETTE_CACHE) >= _VIGNETTE_CACHE_MAX:
        _VIGNETTE_CACHE.pop(next(iter(_VIGNETTE_CACHE)))
    _VIGNETTE_CACHE[key] = out
    return out


def _vignette_gain(grid, width, height, flip_x, flip_y):
    xs = (np.arange(width) + 0.5) / width
    ys = (np.arange(height) + 0.5) / height
    if flip_x:
        xs = 1.0 - xs
    if flip_y:
        ys = 1.0 - ys
    fx = xs * 31.0
    fy = ys * 23.0
    x0 = np.clip(np.floor(fx).astype(int), 0, 30)
    y0 = np.clip(np.floor(fy).astype(int), 0, 22)
    dx = (fx - x0)[None, :, None]
    dy = (fy - y0)[:, None, None]
    return (grid[y0[:, None], x0[None, :]] * (1 - dx) * (1 - dy)
            + grid[y0[:, None], x0[None, :] + 1] * dx * (1 - dy)
            + grid[y0[:, None] + 1, x0[None, :]] * (1 - dx) * dy
            + grid[y0[:, None] + 1, x0[None, :] + 1] * dx * dy)


# ---------------------------------------------------------------------------
# thermal palette
# ---------------------------------------------------------------------------

# Piecewise-linear palette fitted from target thermal unique colours
# (black-purple-red-orange-yellow-white).  t = (raw-rawLow)/(rawHigh-rawLow).
THERMAL_KNOTS = np.array([0.0, 0.18385039, 0.26779591, 0.49995707, 0.75011940, 1.0])
THERMAL_ANCHORS = np.array(
    [
        [0.0, 0.0, 0.0],
        [58.298, 14.266, 87.708],
        [88.015, 21.529, 115.214],
        [199.454, 49.690, 59.514],
        [249.575, 159.492, 29.512],
        [254.574, 254.543, 219.488],
    ]
)
NO_IR_RGB = np.array([96, 96, 96], dtype=np.uint8)
# Lepton T-linear raw values mapped to the ends of the palette.
THERMAL_RAW_LOW = 36067.0
THERMAL_RAW_HIGH = 47296.0


def thermal_palette(raw, raw_low=THERMAL_RAW_LOW, raw_high=THERMAL_RAW_HIGH):
    """Map uint16 Lepton T-linear values to target RGB (uint8)."""
    raw = np.asarray(raw, dtype=np.float64)
    t = np.clip((raw - raw_low) / (raw_high - raw_low), 0.0, 1.0)
    out = np.empty(raw.shape + (3,), dtype=np.uint8)
    for c in range(3):
        out[..., c] = np.clip(
            np.round(np.interp(t, THERMAL_KNOTS, THERMAL_ANCHORS[:, c])), 0, 255
        ).astype(np.uint8)
    return out


def thermal_unseen_mask(raw, frames_seen):
    """Return bool mask of points not seen by any thermal frame."""
    return ~frames_seen


# ---------------------------------------------------------------------------
# target-like colour pipeline + seam-free blending
# ---------------------------------------------------------------------------


def camera_rgb_from_raw(raw_planes, cal=None, white_balance=(1.0, 1.0, 1.0),
                        vignette_flip_x=False, vignette_flip_y=False):
    """Return corrected linear camera RGB (H,W,3) float32 from uint16 planes."""
    rgb = raw_planes[:3].astype(np.float32).transpose(1, 2, 0)
    if cal is not None and cal.get("vignette_grid") is not None:
        h, w = rgb.shape[:2]
        # multiply by gain (grid is the correction gain: ~1 centre, >1 corners)
        g = vignette_gain(cal, w, h, flip_x=vignette_flip_x, flip_y=vignette_flip_y)
        rgb = rgb * g
    rgb = rgb * np.asarray(white_balance, dtype=np.float32)[None, None, :]
    return rgb.astype(np.float32)


# Colour shading of the photo cameras, fitted on our own scans from where
# neighbouring photos overlap (docs/development/NOTES.md, Dec 30): per camera,
# log(R/G), log(B/G) and log(G) of a photo's error as a polynomial in image
# position x = 2u/W - 1, y = 2v/H - 1 (in the mirrored image the blend uses),
# terms 1, x, y, x^2, y^2, xy, r^4, x r^2, y r^2.
PHOTO_SHADING = {
    1: (
        (-0.02075, +0.00368, +0.05396),
        (+0.04189, -0.00818, -0.03079),
        (-0.00015, +0.01415, -0.00808),
        (-0.07801, +0.02414, -0.03499),
        (-0.14741, +0.06839, -0.05632),
        (+0.01243, +0.00200, +0.00860),
        (+0.03381, -0.01278, +0.01860),
        (-0.00024, -0.00589, +0.00354),
        (+0.00444, -0.00531, -0.01519),
    ),
    2: (
        (+0.00000, +0.00000, +0.00000),
        (+0.04000, -0.00847, -0.06828),
        (+0.00643, -0.00527, +0.00755),
        (-0.16949, +0.03660, -0.07174),
        (-0.09608, +0.07166, -0.05886),
        (+0.00306, +0.00257, -0.01897),
        (+0.02232, -0.02055, +0.02160),
        (-0.01178, +0.00744, +0.04755),
        (-0.00318, +0.00502, -0.00347),
    ),
    3: (
        (-0.01864, +0.01027, -0.03651),
        (+0.02509, -0.01609, +0.06509),
        (-0.01351, +0.01365, +0.00200),
        (-0.15709, +0.04286, +0.00354),
        (-0.17311, +0.07040, -0.06967),
        (-0.00083, +0.00348, -0.02266),
        (+0.04955, -0.01488, +0.01627),
        (-0.02138, +0.00673, -0.05235),
        (+0.00960, -0.00431, -0.00372),
    ),
}


def _shading_basis(x, y):
    r2 = x * x + y * y
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y, r2 * r2, x * r2, y * r2], -1)


_SHADING_CACHE = {}


def photo_shading_gain(cam_id, width, height):
    """(H, W, 3) gains that remove a photo camera's colour shading (1 if unknown)."""
    key = (int(cam_id), int(width), int(height))
    g = _SHADING_CACHE.get(key)
    if g is None:
        coef = PHOTO_SHADING.get(int(cam_id))
        if coef is None:
            g = np.ones((height, width, 3), dtype=np.float32)
        else:
            x = (2.0 * np.arange(width, dtype=np.float64) / width - 1.0)[None, :]
            y = (2.0 * np.arange(height, dtype=np.float64) / height - 1.0)[:, None]
            x, y = np.broadcast_arrays(x, y)
            f = _shading_basis(x, y) @ np.asarray(coef, dtype=np.float64)   # (H, W, 3)
            lg = -f[..., 2]
            g = np.exp(np.stack([lg - f[..., 0], lg, lg - f[..., 1]], -1)).astype(np.float32)
        if len(_SHADING_CACHE) > 8:
            _SHADING_CACHE.clear()
        _SHADING_CACHE[key] = g
    return g


HIGHLIGHTS = True
SHADING = True
RAW_SATURATION = 4000.0


def neutral_clipped(rgb, img, meta, saturation=RAW_SATURATION, soft=0.15):
    """Make sensor-clipped pixels neutral before the colour matrix.

    ``img`` holds the photo values before vignetting and white balance (for an
    HDR merge in mid-exposure units, with ``meta["_sat_scale"]`` the factor
    to the darkest exposure).  Pixels whose largest channel reaches
    ``saturation`` lose their (wrong) colour: they move to the brightest of
    their three channels, faded in over the top ``soft`` fraction.
    """
    level = float(saturation) * float(meta.get("_sat_scale", 1.0))
    m = img[:3].max(axis=0).astype(np.float32)
    t = np.clip((m - level * (1.0 - soft)) / (level * soft), 0.0, 1.0)
    if not t.any():
        return rgb
    top = rgb.max(axis=2, keepdims=True)
    return rgb + (top - rgb) * t[:, :, None]


TONE_KNEE = 200.0


# Typical auto-neutral gains (r, b) on our scans and how far a scene may move
# them (in log units, 0.15 = about 16%); see docs/development/NOTES.md, Dec 30.
NEUTRAL_PRIOR = (0.90, 0.97)
NEUTRAL_LIMIT = 0.15


def auto_neutral_gains(cam_rgb, colour_matrix=None, trim=0.05,
                       radii=(0.30, 0.20, 0.12, 0.08), min_share=0.02,
                       prior=None, limit=None):
    """Gains (r, 1, b) that make the scene's near-white surfaces grey in the output.

    ``cam_rgb`` are white-balanced camera colours, before the row-vector
    ``colour_matrix``.  The matrix does not map camera grey to output grey
    (for the BLK360 (1,1,1) comes out about 5% red and 2% blue heavy), so
    colours are compared with the camera colour that the matrix turns grey.

    The starting point is the median colour of the brightest quarter (a grey
    world over the whole scene is pulled off by a big coloured surface, such
    as a green door).  The estimate is then refined, in steps with a shrinking chroma radius, from
    the brighter half of the colours that lie near the current estimate of
    grey (walls, ceilings, paper), so coloured surfaces stop steering it.
    The brightest and darkest ``trim`` fraction (clipped lamps, black) is
    always left out.  When too few near-grey colours are found the previous
    estimate is kept.

    No scene statistic is right everywhere (cream tiles look like white
    walls, sunlit streets are meant to look warm), so the result may move at
    most ``limit`` (log units) from ``prior``, the typical gains on our scans.
    """
    if prior is None:
        prior = NEUTRAL_PRIOR
    if limit is None:
        limit = NEUTRAL_LIMIT
    cam_rgb = np.asarray(cam_rgb, dtype=np.float64).reshape(-1, 3)
    target = np.ones(3)
    if colour_matrix is not None:
        try:
            t = np.ones(3) @ np.linalg.inv(np.asarray(colour_matrix, dtype=np.float64))
            if np.all(t > 0):
                target = t / t[1]
        except np.linalg.LinAlgError:
            pass
    c = cam_rgb / target
    c = c[np.all(c > 1e-6, axis=1)]
    if len(c) == 0:
        return [1.0, 1.0, 1.0]
    lum = c.sum(axis=1)
    if trim and len(c) >= 20:
        lo, hi = np.quantile(lum, [float(trim), 1.0 - float(trim)])
        keep = (lum >= lo) & (lum <= hi)
        if keep.any():
            c, lum = c[keep], lum[keep]
    chroma = np.log(c[:, [0, 2]]) - np.log(c[:, [1]])
    # start from the brightest quarter, where white surfaces usually are
    est = np.median(chroma[lum >= np.quantile(lum, 0.75)], axis=0)
    bright = lum >= np.median(lum)
    for radius in radii:
        near = bright & (np.abs(chroma - est).max(axis=1) < radius)
        if near.sum() < max(10, min_share * len(c)):
            break
        est = np.median(chroma[near], axis=0)
    gains = np.exp(-est)
    if limit is not None and prior is not None:
        lp = np.log(np.asarray(prior, dtype=np.float64))
        gains = np.exp(lp + np.clip(np.log(gains) - lp, -float(limit), float(limit)))
    return [float(np.clip(gains[0], 0.35, 2.8)), 1.0, float(np.clip(gains[1], 0.35, 2.8))]


def tone_shoulder(out, knee=TONE_KNEE, white=255.0):
    """Compress luminance above ``knee`` smoothly towards ``white``, keeping hue.

    Values below the knee are unchanged; above it the curve approaches white
    exponentially, so an HDR merge's brighter-than-white detail (lamps,
    windows, sunlit walls) stays visible instead of flattening to white.
    """
    out = np.asarray(out, dtype=np.float32)
    lum = out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    r = float(white) - float(knee)
    if r <= 0 or not (lum > knee).any():
        return out
    new = np.where(lum > knee, knee + r * (1.0 - np.exp(-(lum - knee) / r)), lum)
    return out * (new / np.maximum(lum, 1e-6))[..., None]


def fit_highlights(out, limit=255.0):
    """Bring colours above ``limit`` into range without changing their hue.

    A colour whose brightest channel exceeds ``limit`` is desaturated towards
    its luminance until it fits; one brighter than ``limit`` overall becomes
    white.  Plain per-channel clipping instead turns such colours magenta,
    yellow or cyan.
    """
    out = np.asarray(out, dtype=np.float32)
    mx = out.max(axis=-1, keepdims=True)
    over = mx > limit
    if not over.any():
        return out
    lum = out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    lum = np.minimum(lum[..., None], limit)
    t = np.clip((limit - lum) / np.maximum(mx - lum, 1e-6), 0.0, 1.0)
    return np.where(over, lum + (out - lum) * t, out)


def apply_colour_matrix(cam_rgb, colour_matrix, scale, neutral=(0.86, 1.0, 1.024)):
    """Apply row-vector colour matrix and global neutral gains, clip to uint8."""
    x = cam_rgb * np.asarray(neutral, dtype=np.float32)[None, None, :]
    out = (x @ colour_matrix.astype(np.float32)) * float(scale)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _edge_feather(u, v, width, height, margin=0.12):
    """Smooth 0..1 feather from image border (margin fraction of shorter side)."""
    m = margin * min(width, height)
    dx = np.minimum(u, width - 1 - u)
    dy = np.minimum(v, height - 1 - v)
    d = np.minimum(dx, dy)
    return np.clip(d / max(m, 1e-6), 0.0, 1.0).astype(np.float32)


def _solve_photo_gains(obs, n_photos, n_channels=3, iters=30):
    """Solve per-photo per-channel gains from overlapping observations.

    Minimises weighted colour differences between photos seeing the same
    point.  Photos are split into connected components of the overlap graph;
    each component's gains are normalised to geometric mean 1, and photos
    with no overlap keep gain 1.  This avoids a single isolated photo being
    driven to a huge gain by the gauge constraint.
    """
    gains = np.ones((n_photos, n_channels), dtype=np.float64)
    if not obs:
        return gains
    by_pt = {}
    for photo_idx, pt_idx, col, w in obs:
        by_pt.setdefault(int(pt_idx), []).append((int(photo_idx), col, float(w)))
    # union-find over photos that share at least one point
    parent = list(range(n_photos))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for recs in by_pt.values():
        if len(recs) < 2:
            continue
        p0 = recs[0][0]
        for r in recs[1:]:
            union(p0, r[0])
    comps = {}
    for i in range(n_photos):
        comps.setdefault(find(i), []).append(i)
    for ch in range(n_channels):
        A_full = np.zeros((n_photos, n_photos))
        for recs in by_pt.values():
            if len(recs) < 2:
                continue
            wsum = sum(r[2] for r in recs) + 1e-9
            for i in range(len(recs)):
                pi, ci, wi = recs[i]
                for j in range(i + 1, len(recs)):
                    pj, cj, wj = recs[j]
                    wij = wi * wj / wsum
                    a, b = ci[ch], cj[ch]
                    A_full[pi, pi] += wij * a * a
                    A_full[pj, pj] += wij * b * b
                    A_full[pi, pj] -= wij * a * b
                    A_full[pj, pi] -= wij * a * b
        for members in comps.values():
            m = len(members)
            if m < 2:
                continue
            A = A_full[np.ix_(members, members)]
            scale = float(np.max(np.diag(A))) + 1e-9
            M = A / scale + 1e-8 * np.eye(m)
            # gauge: mean gain = 1 -> sum g = m (replace first row)
            G = M.copy()
            G[0, :] = 1.0
            rhs = np.zeros(m)
            rhs[0] = float(m)
            try:
                g = np.linalg.solve(G, rhs)
            except np.linalg.LinAlgError:
                g = np.ones(m)
            g = np.clip(g, 0.1, 10.0)
            gm = float(np.exp(np.mean(np.log(np.maximum(g, 1e-9)))))
            if gm > 1e-9:
                g = g / gm
            g = np.clip(g, 0.25, 4.0)
            gains[members, ch] = g
    return gains

def apply_photometric_profile(rgb, profile):
    """Apply a fitted/stored photometric profile to uint8 RGB (N,3) or image.

    Profile keys (all optional): ``gamma``, ``exposure``, ``white_balance``
    (3), ``matrix`` (3x3 row-vector), ``offset`` (3), ``contrast``,
    ``saturation`` and ``brightness``.  Unseen/black pixels are preserved by
    the caller if desired (this function transforms all pixels).
    """
    if profile is None:
        return np.asarray(rgb, dtype=np.uint8).copy()
    arr = np.asarray(rgb)
    shape = arr.shape
    if arr.ndim == 3:
        x = arr.reshape(-1, 3).astype(np.float32)
    elif arr.ndim == 2 and arr.shape[1] == 3:
        x = arr.astype(np.float32)
    else:
        raise ValueError(f"rgb must be (N,3) or (H,W,3), got {arr.shape}")
    gamma = profile.get("gamma")
    if gamma is not None and abs(float(gamma) - 1.0) > 1e-9:
        x = np.power(np.clip(x / 255.0, 0.0, 1.0), float(gamma)) * 255.0
    exposure = profile.get("exposure")
    if exposure is not None and abs(float(exposure) - 1.0) > 1e-9:
        x = x * float(exposure)
    wb = profile.get("white_balance")
    if wb is not None:
        x = x * np.asarray(wb, dtype=np.float32)[None, :]
    gain = profile.get("gain")
    if gain is not None:
        x = x * np.asarray(gain, dtype=np.float32)[None, :]
    mat = profile.get("matrix")
    off = profile.get("offset")
    if mat is not None or off is not None:
        if mat is None:
            mat = np.eye(3)
        m = np.asarray(mat, dtype=np.float32)
        if m.shape != (3, 3):
            raise ValueError(f"photometric matrix must be 3x3, got {m.shape}")
        x = x @ m
        if off is not None:
            x = x + np.asarray(off, dtype=np.float32)[None, :]
    contrast = profile.get("contrast")
    saturation = profile.get("saturation")
    brightness = profile.get("brightness")
    if (contrast is not None and abs(float(contrast) - 1.0) > 1e-9) or \
       (saturation is not None and abs(float(saturation) - 1.0) > 1e-9) or \
       (brightness is not None and abs(float(brightness)) > 1e-9):
        v = np.clip(x / 255.0, 0.0, 1.0)
        if contrast is not None and abs(float(contrast) - 1.0) > 1e-9:
            v = (v - 0.5) * float(contrast) + 0.5
        if saturation is not None and abs(float(saturation) - 1.0) > 1e-9:
            lum = (0.2126 * v[:, 0] + 0.7152 * v[:, 1]
                   + 0.0722 * v[:, 2])[:, None]
            v = lum + (v - lum) * float(saturation)
        if brightness is not None and abs(float(brightness)) > 1e-9:
            v = v + float(brightness) / 255.0
        x = np.clip(v, 0.0, 1.0) * 255.0
    out = np.clip(np.round(x), 0, 255).astype(np.uint8)
    return out.reshape(shape)


def _fit_affine_rgb(src, tgt):
    """Least-squares RGB affine transform x @ M + b (clipped evaluation)."""
    X = np.concatenate([src.astype(np.float64),
                        np.ones((len(src), 1), dtype=np.float64)], axis=1)
    Y = tgt.astype(np.float64)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    M = coef[:3, :]
    b = coef[3, :]
    pred = np.clip(np.round(X @ coef), 0, 255).astype(np.uint8)
    err = pred.astype(np.float64) - Y
    metrics = {
        "mean_abs_rgb": float(np.abs(err).mean()) if err.size else 0.0,
        "rmse_rgb": float(np.sqrt((err ** 2).mean())) if err.size else 0.0,
        "mean_abs_channels": [float(np.abs(err[:, c]).mean())
                              for c in range(3)] if err.size else [0.0, 0.0, 0.0],
        "exact_fraction": float((np.abs(err).max(axis=1) == 0).mean())
        if err.size else 0.0,
    }
    return M, b, metrics


def fit_photometric_profile(ours_rgb, target_rgb, *, mask=None,
                            max_samples=200000, seed=0, fit_gamma=True,
                            gamma_grid=None):
    """Fit an RGB photometric grade to match target colours.

    ``ours_rgb`` and ``target_rgb`` are matched (N,3) uint8/float arrays.
    Fits an optional gamma plus a 3x3 row-vector colour matrix and per-channel
    offset by least squares (with clipping evaluation), and returns a JSON-
    serialisable profile dict containing the fitted parameters and before/
    after error metrics.  Intended for black-box photometric calibration
    against a reference E57; it does not alter geometry.
    """
    a = np.asarray(ours_rgb)
    t = np.asarray(target_rgb)
    if a.shape != t.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(
            f"ours_rgb and target_rgb must be matching (N,3) arrays, got "
            f"{a.shape} and {t.shape}")
    if mask is None:
        valid = (t.max(axis=1) > 0)
    else:
        valid = np.asarray(mask, dtype=bool) & (t.max(axis=1) > 0)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        raise ValueError("no valid matched RGB samples for photometric fit")
    rng = np.random.default_rng(int(seed))
    if max_samples and len(idx) > int(max_samples):
        idx = rng.choice(idx, int(max_samples), replace=False)
    src = np.clip(np.round(a[idx].astype(np.float64)), 0, 255)
    tgt = np.clip(np.round(t[idx].astype(np.float64)), 0, 255)
    best = None
    gammas = [1.0]
    if fit_gamma:
        gammas = list(gamma_grid or
                      [0.65, 0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.3, 1.45, 1.6])
    if 1.0 not in gammas:
        gammas.append(1.0)
    for g in gammas:
        g = float(g)
        if abs(g - 1.0) > 1e-9:
            xg = np.power(np.clip(src / 255.0, 0.0, 1.0), g) * 255.0
        else:
            xg = src
        M, b, met = _fit_affine_rgb(xg, tgt)
        score = met["rmse_rgb"]
        if best is None or score < best[0]:
            best = (score, g, M, b, met)
    _, gamma, M, b, metrics_after = best
    before = np.clip(np.round(src), 0, 255).astype(np.uint8)
    err_before = before.astype(np.float64) - tgt
    metrics_before = {
        "mean_abs_rgb": float(np.abs(err_before).mean()),
        "rmse_rgb": float(np.sqrt((err_before ** 2).mean())),
        "mean_abs_channels": [float(np.abs(err_before[:, c]).mean())
                              for c in range(3)],
        "exact_fraction": float((np.abs(err_before).max(axis=1) == 0).mean()),
    }
    profile = {
        "kind": "photometric_profile_v1",
        "gamma": float(gamma),
        "exposure": 1.0,
        "white_balance": [1.0, 1.0, 1.0],
        "gain": [1.0, 1.0, 1.0],
        "matrix": M.tolist(),
        "offset": b.tolist(),
        "metrics": {
            "samples": int(len(idx)),
            "before": metrics_before,
            "after": metrics_after,
            "fit_gamma": bool(fit_gamma),
        },
    }
    return profile


def _cell_keys(row, col):
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    span = int(int(col.max()) if len(col) else 0) + 1
    if span <= 0:
        span = 1
    return row * span + col, (int(row.max()) if len(row) else 0) + 1, span


def fit_photometric_profile_to_target(ours_rgb, target_points, *,
                                      ours_row=None, ours_col=None, mask=None,
                                      max_samples=200000, seed=0,
                                      fit_gamma=True):
    """Match points by scan cell and fit a photometric profile vs target."""
    ours = np.asarray(ours_rgb)
    tgt_all = np.stack([np.asarray(target_points["R"]),
                        np.asarray(target_points["G"]),
                        np.asarray(target_points["B"])], axis=1)
    if ours_row is not None and ours_col is not None \
            and "row" in target_points and "col" in target_points:
        okey, _rspan, _cspan = _cell_keys(ours_row, ours_col)
        tkey, _trow, _tcol = _cell_keys(target_points["row"],
                                        target_points["col"])
        # Use a common span based on both coordinates.
        span = max(int(np.asarray(ours_col).max()) if len(ours_col) else 0,
                   int(np.asarray(target_points["col"]).max())
                   if len(target_points["col"]) else 0) + 1
        okey = (np.asarray(ours_row, dtype=np.int64) * span
                + np.asarray(ours_col, dtype=np.int64))
        tkey = (np.asarray(target_points["row"], dtype=np.int64) * span
                + np.asarray(target_points["col"], dtype=np.int64))
        uo, io = np.unique(okey, return_index=True)
        ut, it = np.unique(tkey, return_index=True)
        common, a, b = np.intersect1d(uo, ut, return_indices=True)
        if len(common) == 0:
            raise ValueError("no matching row/col cells between ours and target")
        ours_m = ours[io[a]]
        tgt_m = tgt_all[it[b]]
        cell_matched = int(len(common))
    else:
        n = min(len(ours), len(tgt_all))
        ours_m = ours[:n]
        tgt_m = tgt_all[:n]
        cell_matched = int(n)
    profile = fit_photometric_profile(
        ours_m, tgt_m, mask=mask, max_samples=max_samples, seed=seed,
        fit_gamma=fit_gamma)
    profile["metrics"]["cell_matched"] = cell_matched
    return profile


def blend_point_colours(points_xyz, photo_items, cal_cameras, images, *,
                        Q=None, head_sign=-1.0, colour_matrix=None,
                        white_balance=None, scale=0.15, feather=0.12,
                        solve_gains=True, angle_power=1.0, fixed_gains=None,
                        neutral=None, apply_distortion=True, info=None,
                        occlusion=False, occlusion_tol=0.08,
                        photometric_profile=None, blend=True):
    """Seam-free weighted blending of photos onto scan points.

    With ``blend=False`` every point takes its colour from the one photo
    with the highest weight (no blending across photo boundaries).

    points_xyz: (N,3) float array (scanner frame).
    photo_items: list of dicts with keys cam_id, azimuth, width, height,
                 exposure (from parse_dataentry_proto).
    cal_cameras: {cam_id: camera_calib dict from parse_datasequence_proto}.
    images: list of arrays (C,H,W) uint16/float, same order as photo_items.
    Returns (rgb_uint8 (N,3), weights (N,n_photos) float32, gains).
    """
    N = len(points_xyz)
    nP = len(photo_items)
    # First pass: observations for each point/photo.
    obs_dense = []  # list per photo: (point_idx, rgb, weight)
    weights = np.zeros((N, nP), dtype=np.float32)
    samples = np.zeros((nP, N, 3), dtype=np.float32)
    for pi, (meta, img) in enumerate(zip(photo_items, images)):
        cid = meta["cam_id"]
        cal = cal_cameras[cid]
        H, W = img.shape[1], img.shape[2]
        R_wc, t = camera_pose(cal, meta["azimuth"], Q=Q, head_sign=head_sign)
        pr = project_points(points_xyz, R_wc, t, cal["P"], W, H,
                            distortion=cal.get("f4_distortion"),
                            apply_distortion=apply_distortion)
        ins = pr["inside"]
        u, v = pr["u"], pr["v"]
        if occlusion and ins.any():
            # Simple per-photo z-buffer over the projected scan points.
            ii = np.flatnonzero(ins)
            ui = np.clip(np.floor(u[ii]).astype(np.int64), 0, W - 1)
            vi = np.clip(np.floor(v[ii]).astype(np.int64), 0, H - 1)
            flat = vi * W + ui
            zbuf = np.full(W * H, np.inf, dtype=np.float64)
            np.minimum.at(zbuf, flat, pr["z"][ii])
            keep = pr["z"][ii] <= zbuf[flat] + float(occlusion_tol)
            vis = np.zeros_like(ins)
            vis[ii[keep]] = True
            ins = vis
        idx = np.nonzero(ins)[0]
        if idx.size == 0:
            continue
        rgb = (img[:3].astype(np.float32).transpose(1, 2, 0))
        if cal.get("vignette_grid") is not None:
            g = vignette_gain(cal, W, H)
            rgb = rgb * g
        if SHADING:
            rgb = rgb * photo_shading_gain(meta["cam_id"], W, H)
        wb = white_balance if white_balance is not None else (
            meta.get("white_balance_r", 1.0),
            meta.get("white_balance_g", 1.0),
            meta.get("white_balance_b", 1.0),
        )
        rgb = rgb * np.asarray(wb, dtype=np.float32)[None, None, :]
        if HIGHLIGHTS:
            rgb = neutral_clipped(rgb, img, meta)
        pcol = sample_image_planes(rgb.transpose(2, 0, 1), u[idx], v[idx], bilinear=True)
        o = np.array([(W / 2.0), (H / 2.0)])
        # angular weight: distance from principal point / half-diagonal
        r2 = ((u[idx] - W / 2.0) / (W / 2.0)) ** 2 + ((v[idx] - H / 2.0) / (H / 2.0)) ** 2
        ang_w = np.clip(1.0 - 0.5 * r2, 0.05, 1.0)
        edge_w = _edge_feather(u[idx], v[idx], W, H, margin=feather)
        w = (ang_w ** angle_power) * (0.05 + 0.95 * edge_w)
        weights[idx, pi] = w
        samples[pi, idx] = pcol
        obs_dense.append((idx, pcol, w))

    # Solve per-photo per-channel gains from overlapping points.
    gains = np.ones((nP, 3), dtype=np.float64)
    if fixed_gains is not None:
        gains = np.asarray(fixed_gains, dtype=np.float64).copy()
        if gains.shape != (nP, 3):
            raise ValueError(f"fixed_gains shape {gains.shape} != {(nP, 3)}")
    elif solve_gains:
        # Build observation tuples on a subset of overlapping points (cap work).
        obs = []
        have = weights > 0
        overlap = have.sum(1) > 1
        idxs = np.nonzero(overlap)[0]
        if idxs.size > 200000:
            rng = np.random.default_rng(0)
            idxs = rng.choice(idxs, 200000, replace=False)
        for pt in idxs:
            for pi in range(nP):
                if weights[pt, pi] > 0:
                    obs.append((pi, pt, samples[pi, pt].astype(np.float64), float(weights[pt, pi])))
        gains = _solve_photo_gains(obs, nP, 3)

    if not blend and N and nP:
        best = np.argmax(weights, axis=1)
        rows = np.arange(N)
        top = weights[rows, best]
        weights = np.zeros_like(weights)
        weights[rows, best] = top

    # Weighted blend in linear camera RGB.
    num = np.zeros((N, 3), dtype=np.float32)
    den = np.zeros((N,), dtype=np.float32)
    for pi in range(nP):
        w = weights[:, pi]
        if not np.any(w > 0):
            continue
        g = gains[pi].astype(np.float32)
        num += (w[:, None] * samples[pi]) * g[None, :]
        den += w
    cam_rgb = num / np.maximum(den, 1e-6)[:, None]
    if isinstance(neutral, str) and neutral == "auto":
        neutral = auto_neutral_gains(cam_rgb[den > 1e-6], colour_matrix)
    neutral_used = ([1.0, 1.0, 1.0] if neutral is None
                    else [float(x) for x in neutral])
    if info is not None:
        info["neutral_used"] = neutral_used
    if neutral is not None:
        cam_rgb = cam_rgb * np.asarray(neutral, dtype=np.float32)[None, :]
    if colour_matrix is None:
        # default identity
        colour_matrix = np.eye(3)
    out = (cam_rgb @ colour_matrix.astype(np.float32)) * scale
    if HIGHLIGHTS:
        if TONE_KNEE:
            out = tone_shoulder(out)
        out = fit_highlights(out)
    rgb8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if photometric_profile is not None:
        rgb8 = apply_photometric_profile(rgb8, photometric_profile)
        if info is not None:
            info["photometric_profile_applied"] = True
    # points with no photo -> 0
    rgb8[den <= 0] = 0
    return rgb8, weights, gains


def seam_metric(rgb, weights):
    """Measure colour discontinuity across photo-boundary transitions in grid.

    rgb: (N,3); weights: (N,n_photos).  Uses dominant-photo label; points with
    no photo are skipped.  Returns dict(mean_abs_delta_boundary,
    mean_abs_delta_same, ratio).
    """
    dom = np.argmax(weights, axis=1)
    has = weights.sum(1) > 0
    # compare consecutive points in point-cloud order (row-major scan grid)
    same_photo = (dom[1:] == dom[:-1]) & has[1:] & has[:-1]
    diff_photo = (dom[1:] != dom[:-1]) & has[1:] & has[:-1]
    d = np.abs(rgb[1:].astype(np.float32) - rgb[:-1].astype(np.float32)).mean(1)
    a = float(d[same_photo].mean()) if same_photo.any() else 0.0
    b = float(d[diff_photo].mean()) if diff_photo.any() else 0.0
    return {
        "mean_abs_delta_boundary": b,
        "mean_abs_delta_same": a,
        "ratio": (b / a) if a > 1e-9 else 0.0,
        "n_boundary": int(diff_photo.sum()),
        "n_same": int(same_photo.sum()),
    }



def seam_metric_grid(rgb, dom, row, col, col_span=10000):
    """Grid-aware seam metric: compare adjacent cells in the same row.

    rgb: (N,3); dom: (N,) dominant-photo index (-1 = uncoloured);
    row, col: integer grid indices.  Only pairs with same row and
    col difference 1 are used, avoiding row-wrap and gap artifacts of
    array-order metrics on full scans.
    """
    rgb = np.asarray(rgb)
    dom = np.asarray(dom)
    row = np.asarray(row).astype(np.int64)
    col = np.asarray(col).astype(np.int64)
    valid = dom >= 0
    keys = row * col_span + col
    order = np.argsort(keys, kind="stable")
    ks = keys[order]; rs = row[order]; cs = col[order]
    ds = dom[order]; rgbs = rgb[order]
    pair = (rs[1:] == rs[:-1]) & ((cs[1:] - cs[:-1]) == 1) & valid[order][1:] & valid[order][:-1]
    if not pair.any():
        return {"mean_abs_delta_boundary": 0.0, "mean_abs_delta_same": 0.0,
                "ratio": 0.0, "n_boundary": 0, "n_same": 0}
    d = np.abs(rgbs[1:].astype(np.float32) - rgbs[:-1].astype(np.float32)).mean(1)
    same = pair & (ds[1:] == ds[:-1])
    diff = pair & (ds[1:] != ds[:-1])
    a = float(d[same].mean()) if same.any() else 0.0
    b = float(d[diff].mean()) if diff.any() else 0.0
    return {
        "mean_abs_delta_boundary": b,
        "mean_abs_delta_same": a,
        "ratio": (b / a) if a > 1e-9 else 0.0,
        "n_boundary": int(diff.sum()),
        "n_same": int(same.sum()),
    }


# ---------------------------------------------------------------------------
# high-level scan colouring (photos / thermal)
# ---------------------------------------------------------------------------

# Exact calibration-frame -> scan-frame axis convention (signed permutation).
Q_EXACT = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
# Thermal frame rotation (fitted to seq24 raw thermal vs target palette index).
Q_THERMAL = np.array(
    [[0.06526247370850974, -0.9972449014414384, 0.03526210536116511],
     [0.023558684725522618, 0.03686741091622544, 0.9990424327256263],
     [-0.9975899948874033, -0.06436925167647994, 0.025899836662814743]]
)


def mirror_calibrations(cameras):
    """Copy camera calibrations for sampling the stored (x-mirrored) JPEGs.

    The stored JPEGs are mirrored relative to the calibrated image x-axis and
    the projector samples with u -> W-1-u.  The vignetting grid is already in
    the stored pixels' orientation and is left as it is: mirroring it made
    overlapping photos disagree more in brightness (docs/development/NOTES.md,
    Dec 30).  Kept so callers get independent copies.
    """
    return {cid: dict(cal) for cid, cal in cameras.items()}


def photo_batches(entries, hdr=False):
    """Group RGB photo entries by (cam_id, azimuth) -> list of (meta, entries).

    With hdr=False each batch is the mid-exposure photo for that position;
    with hdr=True the batch is the full dark->bright bracket (sorted by
    exposure) for HDR merging.
    """
    groups = {}
    for d in entries:
        p = d.get("photo")
        if not p or p.get("cam_id") not in (1, 2, 3):
            continue
        key = (p["cam_id"], round(float(p["azimuth"]), 6))
        groups.setdefault(key, []).append(d)
    batches = []
    for key in sorted(groups):
        lst = sorted(groups[key], key=lambda d: d["photo"]["exposure"])
        if hdr and len(lst) >= 2:
            batches.append((lst[0]["photo"], lst))
        else:
            mid = lst[len(lst) // 2]
            batches.append((mid["photo"], [mid]))
    return batches


def recolour_points(points_xyz, seq, photo_entries, raw_dir, *, Q=None,
                    hdr=False, mirror_u=True, feather=0.10, solve_gains=False,
                    scale=0.16, angle_power=1.0, max_photos=None, neutral=None,
                    apply_distortion=True, occlusion=False,
                    occlusion_tol=0.08, photometric_profile=None):
    """Project RGB photos onto points and blend seam-free.

    Returns (rgb_uint8, weights, gains, metas).  Points not seen -> RGB 0.
    """
    if Q is None:
        Q = Q_EXACT
    batches = photo_batches(photo_entries, hdr=hdr)
    if max_photos is not None:
        batches = batches[:max_photos]
    metas = [b[0] for b in batches]
    images = []
    for meta, entries in batches:
        if len(entries) == 1:
            img = decode_jpeg12(os.path.join(raw_dir, f"dataentry_{entries[0]['entry_id']}.bin"))
        else:
            imgs = [decode_jpeg12(os.path.join(raw_dir, f"dataentry_{e['entry_id']}.bin"))
                    for e in entries]
            exps = [float(e["photo"]["exposure"]) for e in entries]
            rel = [x / exps[0] for x in exps]
            img = hdr_merge(imgs, rel_exposures=rel) * rel[len(rel) // 2]
            metas[len(images)] = dict(meta, _sat_scale=rel[len(rel) // 2])
        if mirror_u:
            img = np.ascontiguousarray(img[:, :, ::-1])
        images.append(img)
    cams = mirror_calibrations(seq["cameras"]) if mirror_u else seq["cameras"]
    cm = None
    for cid in (3, 2, 1):
        cal = seq["cameras"].get(cid)
        if cal is not None and cal.get("colour_matrix") is not None:
            cm = cal["colour_matrix"]
            break
    rgb, weights, gains = blend_point_colours(
        points_xyz, metas, cams, images, Q=Q, colour_matrix=cm,
        scale=scale, feather=feather, solve_gains=solve_gains,
        angle_power=angle_power,
        neutral=neutral if neutral is not None else (0.8601, 1.0, 1.0242),
        apply_distortion=apply_distortion,
        occlusion=occlusion, occlusion_tol=occlusion_tol,
        photometric_profile=photometric_profile,
    )
    return rgb, weights, gains, metas



def _decode_photo_batches(photo_entries, raw_dir, *, hdr=False,
                          mirror_u=True, max_photos=None, decode_workers=None,
                          decode_batch_size=32):
    """Decode/HDR-merge/flip photo batches using batched ffmpeg decoding.

    Unique JPEG paths are decoded in chunks via :func:`decode_jpeg12_batch`
    (one ffmpeg concat process per chunk) and chunks run concurrently up to
    ``decode_workers``.  Returns ``(metas, images)`` in batch order.
    """
    batches = photo_batches(photo_entries, hdr=hdr)
    if max_photos is not None:
        batches = batches[:int(max_photos)]
    metas = [b[0] for b in batches]
    if not batches:
        return metas, []
    # Collect unique JPEG paths once (HDR brackets reuse no files, but a
    # deduplication dict keeps callers passing duplicate entries cheap).
    path_of_entry = {}
    unique_paths = []
    for _meta, entries in batches:
        for e in entries:
            p = os.path.join(raw_dir, f"dataentry_{e['entry_id']}.bin")
            path_of_entry[e["entry_id"]] = p
            if p not in unique_paths:
                unique_paths.append(p)
    w = decode_workers
    if w is None:
        w = min(4, os.cpu_count() or 2)
    w = max(1, int(w))
    bs = max(1, int(decode_batch_size))
    chunks = [unique_paths[i:i + bs]
              for i in range(0, len(unique_paths), bs)]
    if w == 1 or len(chunks) == 1:
        chunk_results = [decode_jpeg12_batch(c) for c in chunks]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(w, len(chunks))) as ex:
            chunk_results = list(ex.map(decode_jpeg12_batch, chunks))
    decoded = {}
    for chunk, arrs in zip(chunks, chunk_results):
        for p, arr in zip(chunk, arrs):
            decoded[p] = arr
    images = []
    for _meta, entries in batches:
        if len(entries) == 1:
            img = decoded[path_of_entry[entries[0]["entry_id"]]]
        else:
            imgs = [decoded[path_of_entry[e["entry_id"]]] for e in entries]
            exps = [float(e["photo"]["exposure"]) for e in entries]
            rel = [x / exps[0] for x in exps]
            img = hdr_merge(imgs, rel_exposures=rel) * rel[len(rel) // 2]
            metas[len(images)] = dict(_meta, _sat_scale=rel[len(rel) // 2])
        if mirror_u:
            img = np.ascontiguousarray(img[:, :, ::-1])
        images.append(img)
    return metas, images


def _prepare_photo_data(photo_entries, seq, raw_dir, *, Q=None, hdr=False,
                        mirror_u=True, max_photos=None, decode_workers=None):
    """Decode/merge/flip photos once -> (metas, images, cams, colour_matrix)."""
    if Q is None:
        Q = Q_EXACT
    metas, images = _decode_photo_batches(
        photo_entries, raw_dir, hdr=hdr, mirror_u=mirror_u,
        max_photos=max_photos, decode_workers=decode_workers)
    cams = mirror_calibrations(seq["cameras"]) if mirror_u else seq["cameras"]
    cm = None
    for cid in (3, 2, 1):
        cal = seq["cameras"].get(cid)
        if cal is not None and cal.get("colour_matrix") is not None:
            cm = cal["colour_matrix"]
            break
    return metas, images, cams, cm


def _seam_accumulate(rgb, weights, acc):
    dom = np.argmax(weights, axis=1)
    has = weights.sum(1) > 0
    if len(rgb) < 2:
        return acc
    same = (dom[1:] == dom[:-1]) & has[1:] & has[:-1]
    diff = (dom[1:] != dom[:-1]) & has[1:] & has[:-1]
    d = np.abs(rgb[1:].astype(np.float32) - rgb[:-1].astype(np.float32)).mean(1)
    acc["same_sum"] += float(d[same].sum())
    acc["same_n"] += int(same.sum())
    acc["bnd_sum"] += float(d[diff].sum())
    acc["bnd_n"] += int(diff.sum())
    return acc


def _seam_finalize(acc):
    a = acc["same_sum"] / acc["same_n"] if acc["same_n"] else 0.0
    b = acc["bnd_sum"] / acc["bnd_n"] if acc["bnd_n"] else 0.0
    return {
        "mean_abs_delta_boundary": b,
        "mean_abs_delta_same": a,
        "ratio": (b / a) if a > 1e-9 else 0.0,
        "n_boundary": acc["bnd_n"],
        "n_same": acc["same_n"],
    }


def recolour_scan(points_xyz, seq, photo_entries, raw_dir, *, Q=None,
                  hdr=False, mirror_u=True, feather=0.10, solve_gains=False,
                  scale=0.16, angle_power=1.0, max_photos=None,
                  chunk_size=300000, gain_sample=200000, neutral=None,
                  apply_distortion=True, info=None, occlusion=False,
                  occlusion_tol=0.08, photometric_profile=None, blend=True):
    """Memory-safe chunked photo colouring for full scans.

    Returns (rgb, coloured_mask, gains, metas, seam_metric_dict, dom).
    Photos are decoded once; gains are solved on a random sample and then
    reused for every chunk so there are no chunk-boundary colour seams.
    """
    if Q is None:
        Q = Q_EXACT
    if neutral is None:
        neutral = (0.8601, 1.0, 1.0242)
    metas, images, cams, cm = _prepare_photo_data(
        photo_entries, seq, raw_dir, Q=Q, hdr=hdr, mirror_u=mirror_u,
        max_photos=max_photos)
    N = len(points_xyz)
    # Solve gains on a sample of overlapping points.
    gains = np.ones((len(metas), 3), dtype=np.float64)
    if solve_gains and N > 0:
        rng = np.random.default_rng(0)
        n_s = min(gain_sample, N)
        sub = rng.choice(N, n_s, replace=False) if n_s < N else np.arange(N)
        _, _, gains = blend_point_colours(
            points_xyz[sub], metas, cams, images, Q=Q, colour_matrix=cm,
            scale=scale, feather=feather, solve_gains=True,
            angle_power=angle_power, neutral=neutral,
            apply_distortion=apply_distortion, info=info,
            occlusion=occlusion, occlusion_tol=occlusion_tol)
    # "auto" neutral gains are fixed once for the whole scan from a random
    # sample: solving them per chunk gave every chunk its own colour cast,
    # seen as hard horizontal bands at chunk boundaries.
    if isinstance(neutral, str) and neutral == "auto" and N > 0:
        rng = np.random.default_rng(1)
        n_s = min(gain_sample, N)
        sub = rng.choice(N, n_s, replace=False) if n_s < N else np.arange(N)
        probe = {}
        blend_point_colours(
            points_xyz[sub], metas, cams, images, Q=Q, colour_matrix=cm,
            scale=scale, feather=feather, solve_gains=False,
            angle_power=angle_power, fixed_gains=gains, neutral="auto",
            apply_distortion=apply_distortion, info=probe,
            occlusion=occlusion, occlusion_tol=occlusion_tol, blend=blend)
        neutral = tuple(probe.get("neutral_used", (1.0, 1.0, 1.0)))
    rgb = np.zeros((N, 3), dtype=np.uint8)
    coloured = np.zeros(N, dtype=bool)
    dom = np.full(N, -1, dtype=np.int16)
    acc = {"same_sum": 0.0, "same_n": 0, "bnd_sum": 0.0, "bnd_n": 0}
    for start in range(0, N, int(chunk_size)):
        stop = min(N, start + int(chunk_size))
        chunk = points_xyz[start:stop]
        rgb_c, w_c, _ = blend_point_colours(
            chunk, metas, cams, images, Q=Q, colour_matrix=cm,
            scale=scale, feather=feather, solve_gains=False,
            angle_power=angle_power, fixed_gains=gains, neutral=neutral,
            apply_distortion=apply_distortion, info=info,
            occlusion=occlusion, occlusion_tol=occlusion_tol,
            photometric_profile=photometric_profile, blend=blend)
        rgb[start:stop] = rgb_c
        has_c = w_c.sum(1) > 0
        coloured[start:stop] = has_c
        dom_c = np.argmax(w_c, axis=1).astype(np.int16)
        dom_c[~has_c] = -1
        dom[start:stop] = dom_c
        _seam_accumulate(rgb_c, w_c, acc)
    if info is not None:
        info["gains"] = np.asarray(gains).tolist()
        info["metas"] = metas
    return rgb, coloured, gains, metas, _seam_finalize(acc), dom

def thermal_colours(points_xyz, seq, thermal_entries, raw_dir, *, Q=None,
                    mirror_u=False, rule="minr2"):
    """Project Lepton thermal frames and map palette -> (rgb, seen_mask)."""
    if Q is None:
        Q = Q_THERMAL
    cal = seq["cameras"][4]
    N = len(points_xyz)
    rgb = np.full((N, 3), NO_IR_RGB, dtype=np.uint8)
    best = np.full(N, np.inf, dtype=np.float32)
    seen = np.zeros(N, dtype=bool)
    for d in thermal_entries:
        p = d.get("photo")
        if not p:
            continue
        fr = decode_thermal(os.path.join(raw_dir, f"dataentry_{d['entry_id']}.bin"))
        R_wc, t = camera_pose(cal, p["azimuth"], Q=Q)
        pr = project_points(points_xyz, R_wc, t, cal["P"], 160, 120,
                            distortion=cal.get("f4_distortion"))
        ii = np.nonzero(pr["inside"])[0]
        if ii.size == 0:
            continue
        u = pr["u"][ii]
        v = pr["v"][ii]
        if mirror_u:
            u = 159.0 - u
        r2 = ((u - 80.0) / 80.0) ** 2 + ((v - 60.0) / 60.0) ** 2
        if rule == "first":
            keep = ~seen[ii]
        else:
            keep = r2 < best[ii]
        if not keep.any():
            continue
        jj = ii[keep]
        ui = np.clip(u[keep].astype(int), 0, 159)
        vi = np.clip(v[keep].astype(int), 0, 119)
        raw = fr[vi, ui].astype(np.float64)
        rgb[jj] = thermal_palette(raw)
        best[jj] = r2[keep]
        seen[jj] = True
    return rgb, seen


def alignment_correlation(points_xyz, target_rgb, seq, photo_entries, raw_dir, *,
                          Q=None, mirror_u=True, apply_distortion=True):
    """Mean weighted correlation between projected photo grey and target grey.

    Returns dict(mean_corr, n_photos, per_photo).  Uses target RGB only as a
    verification reference (not needed to render colours).
    """
    if Q is None:
        Q = Q_EXACT
    batches = photo_batches(photo_entries, hdr=False)
    cams = mirror_calibrations(seq["cameras"]) if mirror_u else seq["cameras"]
    tgt_g = target_rgb.mean(axis=1).astype(np.float32)
    per = []
    for meta, entries in batches:
        d = entries[0]
        cid = meta["cam_id"]
        cal = cams[cid]
        img = decode_jpeg12(os.path.join(raw_dir, f"dataentry_{d['entry_id']}.bin"))
        H, W = img.shape[1], img.shape[2]
        R_wc, t = camera_pose(cal, meta["azimuth"], Q=Q)
        pr = project_points(points_xyz, R_wc, t, cal["P"], W, H,
                            distortion=cal.get("f4_distortion"),
                            apply_distortion=apply_distortion)
        ins = pr["inside"]
        if ins.sum() < 50:
            continue
        rgb = img[:3].astype(np.float32).transpose(1, 2, 0)
        if cal.get("vignette_grid") is not None:
            rgb = rgb * vignette_gain(cal, W, H)
        wb = (meta.get("white_balance_r", 1.0), meta.get("white_balance_g", 1.0),
              meta.get("white_balance_b", 1.0))
        rgb = rgb * np.asarray(wb, dtype=np.float32)[None, None, :]
        ii = np.nonzero(ins)[0]
        u = pr["u"][ii]
        if mirror_u:
            u = W - 1 - u
        col = sample_image_planes(rgb.transpose(2, 0, 1), u, pr["v"][ii], bilinear=True)
        g1 = col.mean(1)
        g2 = tgt_g[ii]
        if g1.std() < 1e-3 or g2.std() < 1e-3:
            continue
        c = float(np.corrcoef(g1, g2)[0, 1])
        per.append({"cam_id": int(cid), "azimuth": float(meta["azimuth"]),
                    "n": int(len(ii)), "corr": c})
    if not per:
        return {"mean_corr": 0.0, "n_photos": 0, "per_photo": []}
    ns = np.array([p["n"] for p in per], dtype=float)
    cs = np.array([p["corr"] for p in per], dtype=float)
    return {"mean_corr": float(np.average(cs, weights=ns)), "n_photos": len(per),
            "per_photo": per}


# ---------------------------------------------------------------------------
# Equirectangular panorama stitching from raw RGB photos
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Lazy re-exports of panorama helpers (split into blk360tool.panorama)
# ---------------------------------------------------------------------------
_PANORAMA_EXPORTS = {
    "_sample_rgb_bilinear", "_pano_zmin", "build_panorama_depth_grid",
    "build_panorama_depth_grid_from_e57",
    "load_or_build_depth_grid_from_raw", "_sample_depth_dirs",
    "_pano_project_dirs", "_prepare_panorama_photos", "_pano_weights",
    "_solve_panorama_gains", "_pano_seam_metric", "render_panorama",
}


def __getattr__(name):
    if name in _PANORAMA_EXPORTS:
        from . import panorama as _pano
        return getattr(_pano, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "parse_dataentry_proto", "parse_datasequence_proto", "inventory_raw",
    "read_e57_points", "read_e57_xml", "decode_jpeg12", "jpeg12_backend",
    "decode_jpeg12_batch", "decode_thermal", "undistort_image",
    "undistort_jpeg12",
    "hdr_merge", "Q_FIT", "rot_z", "camera_pose", "lens_bend",
    "lens_bend_inverse", "project_points",
    "sample_image_planes", "vignette_gain", "THERMAL_KNOTS",
    "THERMAL_ANCHORS", "NO_IR_RGB", "THERMAL_RAW_LOW", "THERMAL_RAW_HIGH",
    "thermal_palette",
    "camera_rgb_from_raw", "apply_colour_matrix", "blend_point_colours",
    "apply_photometric_profile", "fit_photometric_profile",
    "fit_photometric_profile_to_target", "seam_metric", "Q_EXACT", "Q_THERMAL", "mirror_calibrations",
    "photo_batches", "recolour_points", "recolour_scan", "thermal_colours",
    "alignment_correlation", "seam_metric_grid",
    "render_panorama", "write_png_rgb", "read_png_rgb", "make_contact_sheet",
    "build_panorama_depth_grid", "build_panorama_depth_grid_from_e57",
    "load_or_build_depth_grid_from_raw", "adjust_rgb", "tone_map_rgb", "denoise_rgb",
]
