"""Image I/O and tone/colour post-processing helpers.

PNG read/write, contact sheets, tone mapping, denoising and unsharp masking;
split out of :mod:`blk360tool.colour` (re-exported there for compatibility).
"""
from __future__ import annotations

import os
import struct
import subprocess
import zlib

import numpy as np

from .tools import atomic_output, find_ffmpeg

__all__ = [
    "write_png_rgb", "write_png16_rgb", "write_jpeg_rgb", "adjust_rgb", "read_png_rgb",
    "_resize_rgb", "make_contact_sheet", "_box_blur_rgb", "tone_map_rgb",
    "denoise_rgb", "_unsharp_rgb", "apply_colour_grade",
]


def write_png_rgb(path, rgb, bit_depth=8):
    """Write an (H, W, 3) RGB array as a PNG (stdlib zlib only)."""
    if bit_depth not in (8, 16):
        raise ValueError("bit_depth must be 8 or 16")
    if bit_depth == 8:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    else:
        if np.asarray(rgb).dtype == np.uint8:
            arr = (np.asarray(rgb, dtype=np.uint16) * 257).astype(">u2")
        else:
            arr = np.clip(np.asarray(rgb, dtype=np.float64) * 257.0,
                          0, 65535).astype(">u2")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("write_png_rgb expects an (H, W, 3) array")
    h, w, _ = arr.shape

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    rows = bytearray()
    for y in range(h):
        rows.append(0)
        rows.extend(arr[y].tobytes())
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 6))
    png += chunk(b"IEND", b"")
    with atomic_output(path) as tmp:
        with open(tmp, "wb") as f:
            f.write(png)
    return path


def write_png16_rgb(path, rgb16):
    """Write an (H,W,3) uint16 RGB array as 16-bit PNG without rescaling."""
    arr = np.ascontiguousarray(rgb16, dtype=">u2")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("write_png16_rgb expects an (H, W, 3) array")
    h, w, _ = arr.shape

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    rows = bytearray()
    for y in range(h):
        rows.append(0)
        rows.extend(arr[y].tobytes())
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 6))
    png += chunk(b"IEND", b"")
    with atomic_output(path) as tmp:
        with open(tmp, "wb") as f:
            f.write(png)
    return path


def write_jpeg_rgb(path, rgb, *, quality=2):
    """Write an (H,W,3) uint8 RGB array as JPEG using ffmpeg via stdin."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("write_jpeg_rgb expects an (H, W, 3) array")
    h, w, _ = arr.shape
    ffmpeg = find_ffmpeg()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with atomic_output(path) as tmp:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "pipe:0",
             "-frames:v", "1", "-q:v", str(int(quality)),
             "-f", "mjpeg", tmp],
            input=arr.tobytes(), check=True,
        )
    return path


def adjust_rgb(rgb, *, gamma=1.0, contrast=1.0, saturation=1.0,
               brightness=0.0):
    """Apply simple tone controls to a uint8 (H,W,3) image."""
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    if gamma is not None and abs(float(gamma) - 1.0) > 1e-9:
        x = np.power(np.clip(x, 0.0, 1.0), float(gamma))
    if contrast is not None and abs(float(contrast) - 1.0) > 1e-9:
        x = (x - 0.5) * float(contrast) + 0.5
    if saturation is not None and abs(float(saturation) - 1.0) > 1e-9:
        lum = (0.2126 * x[..., 0] + 0.7152 * x[..., 1]
               + 0.0722 * x[..., 2])[..., None]
        x = lum + (x - lum) * float(saturation)
    if brightness:
        x = x + float(brightness) / 255.0
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def read_png_rgb(path):
    """Read a basic 8-bit RGB PNG (used for panorama contact sheets)."""
    raw = open(path, "rb").read()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    pos = 8
    w = h = bd = ct = None
    idat = bytearray()
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", data[:10])
        elif tag == b"IDAT":
            idat.extend(data)
        elif tag == b"IEND":
            break
    if bd != 8 or ct != 2:
        raise ValueError(f"unsupported PNG format bit_depth={bd} color_type={ct}")
    dec = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8)
    stride = w * 3
    dec = dec.reshape(h, stride + 1)
    out = np.empty((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(h):
        ft = int(dec[y, 0])
        row = dec[y, 1:].astype(np.int32)
        if ft == 0:
            cur = row
        elif ft == 1:
            # Sub: each byte depends on the byte 3 earlier; cumulative sum
            # over the 3 channels (one pixel) vectorises the recurrence.
            cur = np.cumsum(row.reshape(w, 3), axis=0).reshape(stride) & 255
        elif ft == 2:
            cur = (row + prev) & 255
        elif ft in (3, 4):
            cur = np.empty(stride, dtype=np.int64)
            up = prev.reshape(w, 3)
            rowp = row.reshape(w, 3)
            curp = cur.reshape(w, 3)
            left = np.zeros(3, dtype=np.int64)
            if ft == 3:
                for x in range(w):
                    curp[x] = (rowp[x] + ((left + up[x]) >> 1)) & 255
                    left = curp[x]
            else:
                upleft = np.zeros(3, dtype=np.int64)
                for x in range(w):
                    a = left
                    b = up[x]
                    c = upleft
                    p0 = a + b - c
                    pa = np.abs(p0 - a)
                    pb = np.abs(p0 - b)
                    pc = np.abs(p0 - c)
                    pr = np.where((pa <= pb) & (pa <= pc), a,
                                  np.where(pb <= pc, b, c))
                    curp[x] = (rowp[x] + pr) & 255
                    left = curp[x]
                    upleft = b
            cur = cur.astype(np.int32)
        else:
            raise ValueError(f"unsupported PNG filter {ft}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    return out.reshape(h, w, 3)


def _resize_rgb(rgb, new_w, new_h):
    h, w = rgb.shape[:2]
    ys = np.clip(((np.arange(new_h) + 0.5) / new_h * h - 0.5), 0, h - 1)
    xs = np.clip(((np.arange(new_w) + 0.5) / new_w * w - 0.5), 0, w - 1)
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, h - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    fy = (ys - y0).astype(np.float32)[:, None, None]
    fx = (xs - x0).astype(np.float32)[None, :, None]
    a = rgb[y0[:, None], x0[None, :]].astype(np.float32)
    b = rgb[y0[:, None], x1[None, :]].astype(np.float32)
    c = rgb[y1[:, None], x0[None, :]].astype(np.float32)
    d = rgb[y1[:, None], x1[None, :]].astype(np.float32)
    out = ((a * (1 - fx) + b * fx) * (1 - fy)
           + (c * (1 - fx) + d * fx) * fy)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def make_contact_sheet(image_paths, out_path, *, cols=4, thumb_width=512,
                       gap=8, background=(20, 20, 20)):
    """Tile several panorama PNGs into one labelled contact-sheet PNG."""
    imgs = [read_png_rgb(p) for p in image_paths]
    if not imgs:
        raise ValueError("no images for contact sheet")
    th = max(1, int(round(thumb_width * imgs[0].shape[0] / imgs[0].shape[1])))
    thumbs = [_resize_rgb(im, thumb_width, th) for im in imgs]
    rows = (len(thumbs) + cols - 1) // cols
    H = rows * th + (rows + 1) * gap
    W = cols * thumb_width + (cols + 1) * gap
    sheet = np.empty((H, W, 3), dtype=np.uint8)
    sheet[:] = np.asarray(background, dtype=np.uint8)
    for i, im in enumerate(thumbs):
        r, c = divmod(i, cols)
        y = gap + r * (th + gap)
        x = gap + c * (thumb_width + gap)
        sheet[y:y + th, x:x + thumb_width] = im
    write_png_rgb(out_path, sheet)
    return out_path


def _box_blur_rgb(arr, mask=None, passes=2):
    """Separable 3x3 box blur of float (H,W,3) array, optionally masked."""
    x = arr.astype(np.float32)
    if mask is None:
        m = np.ones(x.shape[:2], dtype=np.float32)
    else:
        m = mask.astype(np.float32)
    if mask is not None:
        x = x * m[..., None]
    for _ in range(max(1, int(passes))):
        xp = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
        mp = np.pad(m, ((1, 1), (1, 1)), mode="edge")
        xs = (xp[:-2, :-2] + 2 * xp[:-2, 1:-1] + xp[:-2, 2:]
              + 2 * xp[1:-1, :-2] + 4 * xp[1:-1, 1:-1] + 2 * xp[1:-1, 2:]
              + xp[2:, :-2] + 2 * xp[2:, 1:-1] + xp[2:, 2:]) / 16.0
        ms = (mp[:-2, :-2] + 2 * mp[:-2, 1:-1] + mp[:-2, 2:]
              + 2 * mp[1:-1, :-2] + 4 * mp[1:-1, 1:-1] + 2 * mp[1:-1, 2:]
              + mp[2:, :-2] + 2 * mp[2:, 1:-1] + mp[2:, 2:]) / 16.0
        if mask is not None:
            xs = xs / np.maximum(ms, 1e-6)[..., None]
            x = xs * m[..., None]
        else:
            x = xs
    if mask is not None:
        x = np.where(m[..., None] > 0, x, 0.0)
    return x


def tone_map_rgb(rgb_float, mode="none", exposure=1.0):
    """Apply tone mapping to float RGB in [0,1]-ish (returns float32)."""
    if mode in (None, "none"):
        return rgb_float
    x = np.maximum(np.asarray(rgb_float, dtype=np.float32) * float(exposure), 0.0)
    if mode == "reinhard":
        return x / (1.0 + x)
    if mode == "filmic":
        # Narkowicz ACES fitted curve
        num = x * (2.51 * x + 0.03)
        den = x * (2.43 * x + 0.59) + 0.14
        return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)
    raise ValueError("tone_map must be none, reinhard or filmic")


def apply_colour_grade(rgb, *, gamma=1.0, contrast=1.0, saturation=1.0,
                       brightness=0.0, tone_map="none", tone_exposure=1.0):
    """Apply optional tone mapping and RGB grade controls to uint8 RGB.

    Works on either an ``(H, W, 3)`` image or an ``(N, 3)`` point-colour
    array.  Tone mapping is applied in normalized space first, then gamma/
    contrast/saturation/brightness via :func:`adjust_rgb`.
    """
    arr = np.asarray(rgb)
    if tone_map not in (None, "none"):
        f = tone_map_rgb(arr.astype(np.float32) / 255.0, mode=tone_map,
                         exposure=float(tone_exposure))
        arr = np.clip(np.round(f * 255.0), 0, 255).astype(np.uint8)
    if (abs(float(gamma) - 1.0) > 1e-9
            or abs(float(contrast) - 1.0) > 1e-9
            or abs(float(saturation) - 1.0) > 1e-9
            or abs(float(brightness)) > 1e-9):
        arr = adjust_rgb(arr, gamma=gamma, contrast=contrast,
                         saturation=saturation, brightness=brightness)
    return arr


def denoise_rgb(rgb, amount=0.5, passes=1):
    """Edge-aware-ish mild denoise (blends bilateral-weighted neighbourhood)."""
    if amount <= 0:
        return rgb
    arr = rgb.astype(np.float32)
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    num = np.zeros_like(arr)
    den = np.zeros(arr.shape[:2] + (1,), dtype=np.float32)
    center = arr
    sigma = 28.0
    for dy in range(3):
        for dx in range(3):
            nb = p[dy:dy + arr.shape[0], dx:dx + arr.shape[1]]
            w = np.exp(-np.sum((nb - center) ** 2, axis=2, keepdims=True)
                       / (2.0 * sigma * sigma))
            num += nb * w
            den += w
    blur = num / np.maximum(den, 1e-6)
    out = arr * (1.0 - float(amount)) + blur * float(amount)
    for _ in range(max(0, int(passes) - 1)):
        out = 0.5 * out + 0.5 * (
            np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")[:-2, 1:-1]
            + np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")[2:, 1:-1]
            + np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")[1:-1, :-2]
            + np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")[1:-1, 2:]) / 4.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _unsharp_rgb(rgb, amount=0.35):
    """Mild 3x3 Gaussian unsharp mask on a uint8 (H,W,3) panorama."""
    if amount <= 0:
        return rgb
    arr = rgb.astype(np.float32)
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
            + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) / 16.0
    out = arr + float(amount) * (arr - blur)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


