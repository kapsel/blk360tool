"""Panorama extras: cubemap/stereographic conversion, HTML viewer, thermal panorama.

Conventions shared with :mod:`blk360tool.colour`:

* Equirectangular orientation is the same as ``colour.render_panorama``:
  scanner-frame directions, +Z up, longitude ``atan2(Y, X)`` spanning
  ``-pi..pi`` left-to-right, latitude ``asin(Z)`` spanning ``+pi/2..-pi/2``
  top-to-bottom.  Pixel centres are at ``(i + 0.5) / W`` and
  ``(j + 0.5) / H``.
* Cube faces use the standard right-handed OpenGL-style orientation with
  image +u to the right and image +v downwards, so for face normal ``n``,
  right ``r`` and down ``d`` the ray is normalised ``n + u*r + v*d`` with
  ``r x d = n``.
* Stereographic views use the same world frame: image +x points to the
  viewer's right, image +y points down, and the centre ray is
  ``(center_lon, center_lat)`` in radians.
* Thermal panoramas reuse camera 4's calibration and pose exactly as
  ``colour.thermal_colours`` does.
"""
from __future__ import annotations

import base64
import html
import json
import math
import os
import struct
import urllib.parse

import numpy as np

from .colour import (
    Q_THERMAL,
    _edge_feather,
    _pano_seam_metric,
    _sample_depth_dirs,
    camera_pose,
    decode_thermal,
    parse_datasequence_proto,
    project_points,
    thermal_palette,
)

__all__ = [
    "equirect_to_cubemap",
    "equirect_to_stereographic",
    "write_panorama_html",
    "write_pointcloud_html",
    "_estimate_thermal_radiometric",
    "render_thermal_panorama",
]

# The range of one reference scan (seq 24), kept for callers; by default the
# thermal panorama, like colour.thermal_colours, spans the robust range of its
# own values (colour.thermal_range).  The per-frame dataentry fields
# thermal_a/thermal_b are camera temperatures, not palette bounds.
THERMAL_RAW_LOW = 36067.0
THERMAL_RAW_HIGH = 47296.0


# ---------------------------------------------------------------------------
# Equirectangular -> cubemap
# ---------------------------------------------------------------------------

# (normal, right, down); r x d = n, image row increases down.
_CUBE_FACE_BASIS = {
    "+X": ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    "-X": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "+Y": ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    "-Y": ((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    "+Z": ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    "-Z": ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
}


def _sample_equirect_bilinear(arr, x, y):
    """Bilinearly sample ``arr`` (H,W) or (H,W,C) at pixel coords x, y.

    ``x`` wraps horizontally (longitude seam) and ``y`` clamps to the first /
    last row (poles).  Returns float32 array (N) or (N, C) for 1-D x, y.
    """
    h, w = arr.shape[:2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = np.floor(x).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    x0m = np.mod(x0, w)
    x1m = np.mod(x0 + 1, w)

    yc = np.clip(y, 0.0, h - 1.0)
    y0 = np.clip(np.floor(yc).astype(np.int64), 0, h - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fy = (yc - y0).astype(np.float32)

    a = np.asarray(arr)
    c00 = a[y0, x0m].astype(np.float32)
    c10 = a[y0, x1m].astype(np.float32)
    c01 = a[y1, x0m].astype(np.float32)
    c11 = a[y1, x1m].astype(np.float32)
    if a.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bot * fy


def equirect_to_cubemap(rgb, coverage=None, face_size=1024):
    """Convert an equirectangular uint8 panorama to six cube faces.

    Parameters
    ----------
    rgb : ndarray
        ``(H, W, 3)`` uint8 equirectangular RGB image.
    coverage : ndarray, optional
        ``(H, W)`` boolean/float coverage mask.  Covered rays are sampled
        bilinearly; rays whose sampled coverage is below 0.5 are set to black.
        If omitted, every ray is considered covered.
    face_size : int
        Output face edge length in pixels.

    Returns
    -------
    dict[str, ndarray]
        Keys ``"+X", "-X", "+Y", "-Y", "+Z", "-Z"``; each value is a
        ``(face_size, face_size, 3)`` uint8 RGB array.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must be an (H, W, 3) array")
    h, w = arr.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("rgb must have non-zero dimensions")
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    size = int(face_size)
    if size < 1:
        raise ValueError("face_size must be >= 1")

    cov = None
    if coverage is not None:
        cov = np.asarray(coverage)
        if cov.shape != (h, w):
            raise ValueError(
                f"coverage shape {cov.shape} does not match image {(h, w)}"
            )
        cov = (cov > 0.5).astype(np.float32) if cov.dtype == bool else cov.astype(np.float32)

    # Pixel-centre coordinates in [-1, 1) for this face.
    lin = (np.arange(size, dtype=np.float64) + 0.5) * (2.0 / size) - 1.0
    gu, gv = np.meshgrid(lin, lin)  # u right, v down
    uf = gu.ravel()
    vf = gv.ravel()

    faces = {}
    for name, (n, r, d) in _CUBE_FACE_BASIS.items():
        nv = np.asarray(n, dtype=np.float64)
        rv = np.asarray(r, dtype=np.float64)
        dv = np.asarray(d, dtype=np.float64)
        vec = (nv[None, :]
               + uf[:, None] * rv[None, :]
               + vf[:, None] * dv[None, :])
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        x, y, z = vec[:, 0], vec[:, 1], vec[:, 2]
        lon = np.arctan2(y, x)
        lat = np.arcsin(np.clip(z, -1.0, 1.0))
        ex = (math.pi - lon) / (2.0 * math.pi) * w - 0.5
        ey = (math.pi / 2.0 - lat) / math.pi * h - 0.5
        sampled = _sample_equirect_bilinear(arr, ex, ey).reshape(size, size, 3)
        if cov is not None:
            cs = _sample_equirect_bilinear(cov, ex, ey).reshape(size, size)
            sampled = np.where((cs >= 0.5)[..., None], sampled, 0.0)
        faces[name] = np.clip(np.round(sampled), 0, 255).astype(np.uint8)
    return faces


# ---------------------------------------------------------------------------
# Equirectangular -> stereographic projection
# ---------------------------------------------------------------------------


def equirect_to_stereographic(rgb, coverage=None, size=1024, fov_deg=180.0,
                              center_lon=0.0, center_lat=0.0,
                              out_width=None, out_height=None):
    """Reproject an equirectangular uint8 panorama to a stereographic view.

    The output centre ray looks along ``(center_lon, center_lat)`` in the
    ``render_panorama`` world frame (+Z up, ``lon=atan2(Y,X)``,
    ``lat=asin(Z)``).  Image +x is screen-right and image +y is screen-down,
    so the view is a proper right-handed perspective (not mirrored) and
    matches the cube-face orientation.

    Stereographic radial mapping: if ``r_px`` is the output pixel distance
    from the image centre and ``R = min(out_width, out_height) / 2``, the
    angular distance from the centre ray is::

        theta = 2 * atan((r_px / R) * tan(fov_deg / 4))

    Thus ``fov_deg`` is the full angular extent across the shorter output
    dimension (the inscribed circle); ``fov_deg=180`` puts a 90-degree
    half-angle at that edge.  Corners see larger angles.  Sampling is
    bilinear in the equirectangular source with longitude wrapping and
    latitude clamping.

    Parameters
    ----------
    rgb : ndarray
        ``(H, W, 3)`` uint8 equirectangular RGB image.
    coverage : ndarray, optional
        ``(H, W)`` boolean/float source coverage mask.  If provided, sampled
        coverage below 0.5 is marked uncovered; uncovered output pixels are
        black and ``dst_coverage`` is False.  If omitted, ``dst_coverage`` is
        all True.
    size : int
        Default output edge length.  When both ``out_width`` and
        ``out_height`` are omitted the output is ``size x size``.
    fov_deg : float
        Full angular extent in degrees across the shorter output dimension.
        Must satisfy ``0 < fov_deg < 360``.
    center_lon, center_lat : float
        View-centre longitude and latitude in radians.
    out_width, out_height : int, optional
        Explicit output dimensions.  A missing dimension falls back to
        ``size`` (e.g. ``size=1024, out_width=2048`` gives 2048x1024).

    Returns
    -------
    (dst_rgb, dst_coverage)
        ``dst_rgb`` is ``(out_height, out_width, 3)`` uint8;
        ``dst_coverage`` is ``(out_height, out_width)`` bool.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must be an (H, W, 3) array")
    h, w = arr.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("rgb must have non-zero dimensions")
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    cov = None
    if coverage is not None:
        cov = np.asarray(coverage)
        if cov.shape != (h, w):
            raise ValueError(
                f"coverage shape {cov.shape} does not match image {(h, w)}"
            )
        cov = ((cov > 0.5).astype(np.float32) if cov.dtype == bool
               else cov.astype(np.float32))

    fov = float(fov_deg)
    if not (0.0 < fov < 360.0):
        raise ValueError("fov_deg must satisfy 0 < fov_deg < 360")
    wout = int(out_width) if out_width is not None else int(size)
    hout = int(out_height) if out_height is not None else int(size)
    if wout < 1 or hout < 1:
        raise ValueError("output dimensions must be positive")

    lon0 = float(center_lon)
    lat0 = float(center_lat)

    # Output pixel offsets from the image centre (pixel centres at +0.5).
    dx = (np.arange(wout, dtype=np.float64) + 0.5) - wout / 2.0
    dy = (np.arange(hout, dtype=np.float64) + 0.5) - hout / 2.0
    dx, dy = np.meshgrid(dx, dy)
    r_px = np.hypot(dx, dy)
    radius_ref = min(wout, hout) / 2.0
    t = (r_px / radius_ref) * math.tan(math.radians(fov) / 4.0)
    # Avoid overflow / inf for extreme fov values near 360.
    denom = 1.0 + t * t
    sin_theta = (2.0 * t) / denom
    cos_theta = (1.0 - t * t) / denom
    scale = np.where(r_px > 0.0, sin_theta / np.maximum(r_px, 1e-300), 0.0)
    xc = dx * scale          # local screen-right component
    yc = dy * scale          # local screen-down component
    zc = cos_theta           # local forward component

    clat, slat = math.cos(lat0), math.sin(lat0)
    clon, slon = math.cos(lon0), math.sin(lon0)
    nvec = np.array([clat * clon, clat * slon, slat], dtype=np.float64)
    # Screen-right when looking outward along nvec with world +Z up.
    rvec = np.array([slon, -clon, 0.0], dtype=np.float64)
    # Screen-down satisfies r x d = n.
    dvec = np.cross(nvec, rvec)

    dirx = xc * rvec[0] + yc * dvec[0] + zc * nvec[0]
    diry = xc * rvec[1] + yc * dvec[1] + zc * nvec[1]
    dirz = xc * rvec[2] + yc * dvec[2] + zc * nvec[2]
    lon = np.arctan2(diry, dirx)
    lat = np.arcsin(np.clip(dirz, -1.0, 1.0))
    ex = (math.pi - lon) / (2.0 * math.pi) * w - 0.5
    ey = (math.pi / 2.0 - lat) / math.pi * h - 0.5

    sampled = _sample_equirect_bilinear(
        arr, ex.ravel(), ey.ravel()
    ).reshape(hout, wout, 3)
    if cov is not None:
        cs = _sample_equirect_bilinear(
            cov, ex.ravel(), ey.ravel()
        ).reshape(hout, wout)
        covered = cs >= 0.5
        sampled = np.where(covered[..., None], sampled, 0.0)
        dst_coverage = covered
    else:
        dst_coverage = np.ones((hout, wout), dtype=bool)
    dst_rgb = np.clip(np.round(sampled), 0, 255).astype(np.uint8)
    return dst_rgb, dst_coverage


# ---------------------------------------------------------------------------
# Self-contained interactive HTML panorama viewer
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE_HTML__</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: #0b0d10; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #eef1f5; }
  #stage { position: fixed; inset: 0; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab;
           touch-action: none; user-select: none; -webkit-user-select: none; }
  canvas.dragging { cursor: grabbing; }
  .hud { position: fixed; left: 14px; bottom: 12px; padding: 6px 10px;
         border-radius: 8px; background: rgba(11,13,16,.62);
         backdrop-filter: blur(6px); font-size: 13px; line-height: 1.35;
         pointer-events: none; max-width: min(70vw, 720px); }
  .hud .title { font-weight: 600; }
  .hud .hint { opacity: .78; }
  #reset { position: fixed; top: 12px; right: 12px; padding: 8px 12px;
           border: 1px solid rgba(255,255,255,.25); border-radius: 8px;
           background: rgba(11,13,16,.62); color: inherit; font: inherit;
           font-size: 13px; cursor: pointer; backdrop-filter: blur(6px); }
  #reset:hover { background: rgba(40,46,56,.86); }
  #reset:active { transform: translateY(1px); }
</style>
</head>
<body>
<div id="stage"><canvas id="view" aria-label="__TITLE_HTML__"></canvas></div>
<div class="hud"><div class="title">__TITLE_HTML__</div>
<div class="hint">Drag to look around &middot; wheel or pinch to zoom &middot; double-click / Reset view</div></div>
<button id="reset" type="button" title="Reset view">Reset view</button>
<script>
(function () {
  "use strict";
  var IMAGE_SRC = __SRC_JSON__;
  var PANO_W = __WIDTH__;
  var PANO_H = __HEIGHT__;
  var INITIAL_ZOOM = 2.2;
  var MIN_ZOOM = 0.5;
  var MAX_ZOOM = 12.0;
  var stage = document.getElementById("stage");
  var canvas = document.getElementById("view");
  var ctx = canvas.getContext("2d");
  var img = new Image();
  var ready = false;
  var aspect = (PANO_W > 0 && PANO_H > 0) ? PANO_W / PANO_H : 2.0;
  var yaw = 0.0;
  var pitch = 0.0;
  var zoom = INITIAL_ZOOM;
  var pointers = new Map();
  var lastX = 0, lastY = 0;
  var pinchDist = 0;
  var dpr = 1;
  var viewW = 1, viewH = 1;

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  function maxPitch() {
    var imgW = viewW * zoom;
    var imgH = imgW / aspect;
    if (imgH <= 0) return 0;
    return Math.max(0.0, (Math.PI / 2.0) * (1.0 - viewH / imgH));
  }

  function clampPitch() {
    var m = maxPitch();
    pitch = clamp(pitch, -m, m);
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = stage.getBoundingClientRect();
    viewW = Math.max(1, rect.width);
    viewH = Math.max(1, rect.height);
    var cw = Math.max(1, Math.round(viewW * dpr));
    var ch = Math.max(1, Math.round(viewH * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    clampPitch();
    draw();
  }

  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, viewW, viewH);
    ctx.fillStyle = "#0b0d10";
    ctx.fillRect(0, 0, viewW, viewH);
    if (!ready) {
      ctx.fillStyle = "rgba(238,241,245,.72)";
      ctx.font = "14px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Loading panorama...", viewW / 2, viewH / 2);
      return;
    }
    var imgW = viewW * zoom;
    var imgH = imgW / aspect;
    var yTop = viewH / 2.0 - imgH / 2.0 + (pitch / Math.PI) * imgH;
    var xBase = viewW / 2.0 - imgW / 2.0 - (yaw / (2.0 * Math.PI)) * imgW;
    var x0 = xBase % imgW;
    if (x0 > 0) x0 -= imgW;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    for (var x = x0; x < viewW; x += imgW) {
      ctx.drawImage(img, x, yTop, imgW, imgH);
    }
  }

  function reset() {
    yaw = 0.0;
    pitch = 0.0;
    zoom = INITIAL_ZOOM;
    clampPitch();
    draw();
  }

  function pointerDistance() {
    var pts = Array.from(pointers.values());
    if (pts.length < 2) return 0;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }

  canvas.addEventListener("pointerdown", function (e) {
    e.preventDefault();
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 1) {
      lastX = e.clientX; lastY = e.clientY;
      canvas.classList.add("dragging");
    } else if (pointers.size === 2) {
      pinchDist = pointerDistance();
    }
  });

  canvas.addEventListener("pointermove", function (e) {
    if (!pointers.has(e.pointerId)) return;
    e.preventDefault();
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size >= 2) {
      var d = pointerDistance();
      if (pinchDist > 0 && d > 0) {
        zoom = clamp(zoom * (d / pinchDist), MIN_ZOOM, MAX_ZOOM);
        clampPitch();
        draw();
      }
      pinchDist = d;
      return;
    }
    var dx = e.clientX - lastX;
    var dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    var imgW = viewW * zoom;
    var imgH = imgW / aspect;
    if (imgW > 0 && imgH > 0) {
      yaw -= (dx / imgW) * Math.PI * 2.0;
      pitch += (dy / imgH) * Math.PI;
      clampPitch();
      draw();
    }
  });

  function endPointer(e) {
    pointers.delete(e.pointerId);
    if (pointers.size === 1) {
      var p = pointers.values().next().value;
      lastX = p.x; lastY = p.y;
      pinchDist = 0;
    } else if (pointers.size === 0) {
      canvas.classList.remove("dragging");
      pinchDist = 0;
    }
  }
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);

  canvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    var factor = Math.exp(-e.deltaY * 0.0015);
    zoom = clamp(zoom * factor, MIN_ZOOM, MAX_ZOOM);
    clampPitch();
    draw();
  }, { passive: false });

  canvas.addEventListener("dblclick", function (e) {
    e.preventDefault();
    reset();
  });

  document.getElementById("reset").addEventListener("click", reset);
  window.addEventListener("resize", resize);
  if (window.ResizeObserver) new ResizeObserver(resize).observe(stage);

  img.addEventListener("load", function () {
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      aspect = img.naturalWidth / img.naturalHeight;
    }
    ready = true;
    clampPitch();
    draw();
  });
  img.addEventListener("error", function () {
    ready = false;
    draw();
    ctx.fillStyle = "rgba(238,241,245,.88)";
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Could not load panorama image", viewW / 2, viewH / 2);
  });
  img.src = IMAGE_SRC;
  resize();
})();
</script>
</body>
</html>
"""


def write_panorama_html(html_path, image_path, title="BLK360 panorama", *,
                        embed=False, width=4096, height=2048):
    """Write a self-contained interactive equirectangular HTML viewer.

    The viewer uses only inline CSS/JS and a Canvas 2D pan/zoom display (no
    external network dependencies).  It supports mouse/touch drag to look
    around, wheel/pinch zoom, double-click reset and a Reset view button.

    Parameters
    ----------
    html_path : str or PathLike
        Output HTML file.
    image_path : str or PathLike
        Panorama image.  When ``embed=True`` its bytes are embedded as a
        base64 data URI; otherwise a path relative to the HTML directory is
        used.
    title : str
        Page title and overlay label.
    embed : bool
        Embed the image as a data URI instead of linking it.
    width, height : int
        Panorama pixel dimensions (used as fallback aspect ratio and metadata).

    Returns
    -------
    str
        The HTML path written.
    """
    html_path = os.fspath(html_path)
    image_path = os.fspath(image_path)
    w = int(width)
    h = int(height)
    if w < 1 or h < 1:
        raise ValueError("width and height must be positive")

    if embed:
        ext = os.path.splitext(image_path)[1].lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(ext, "application/octet-stream")
        with open(image_path, "rb") as f:
            data = f.read()
        src = "data:%s;base64,%s" % (
            mime, base64.b64encode(data).decode("ascii")
        )
    else:
        html_abs = os.path.abspath(html_path)
        html_dir = os.path.dirname(html_abs) or os.getcwd()
        img_abs = os.path.abspath(image_path)
        rel = os.path.relpath(img_abs, html_dir).replace(os.sep, "/")
        src = urllib.parse.quote(rel, safe="/._-~")

    out = _HTML_TEMPLATE
    out = out.replace("__TITLE_HTML__", html.escape(str(title), quote=True))
    out = out.replace("__SRC_JSON__", json.dumps(src))
    out = out.replace("__WIDTH__", str(w))
    out = out.replace("__HEIGHT__", str(h))

    parent = os.path.dirname(os.path.abspath(html_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(out)
    return html_path


def write_pointcloud_html(out_path, points, *, max_points=50000, title="Point cloud"):
    """Write a self-contained lightweight 3D HTML canvas point-cloud viewer."""
    import numpy as np
    X = np.asarray(points["X"], dtype=np.float32)
    Y = np.asarray(points["Y"], dtype=np.float32)
    Z = np.asarray(points["Z"], dtype=np.float32)
    n = len(X)
    if n == 0:
        raise ValueError("no points for viewer")
    step = max(1, int(np.ceil(n / max(1, int(max_points)))))
    idx = np.arange(0, n, step)[:int(max_points)]
    X, Y, Z = X[idx], Y[idx], Z[idx]
    R = np.asarray(points.get("R", np.zeros(n, np.uint8)), dtype=np.uint8)[idx]
    G = np.asarray(points.get("G", np.zeros(n, np.uint8)), dtype=np.uint8)[idx]
    B = np.asarray(points.get("B", np.zeros(n, np.uint8)), dtype=np.uint8)[idx]
    if not (np.any(R) or np.any(G) or np.any(B)):
        I = np.asarray(points.get("I", np.ones(n, np.float32)), dtype=np.float32)[idx]
        v = np.clip(I * 255, 0, 255).astype(np.uint8)
        R = G = B = v
    xyz = np.stack([X, Y, Z], axis=1).astype("<f4").tobytes()
    rgb = np.stack([R, G, B], axis=1).astype(np.uint8).tobytes()
    import base64, html as _html, json as _json
    data = {
        "n": int(len(X)),
        "xyz": base64.b64encode(xyz).decode("ascii"),
        "rgb": base64.b64encode(rgb).decode("ascii"),
        "title": str(title),
    }
    page = """<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>body{margin:0;background:#0b0d10;color:#ddd;font-family:sans-serif;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;cursor:grab}#hud{position:fixed;left:12px;top:10px;font-size:13px;opacity:.8}</style>
</head><body><div id="hud">__TITLE__ — drag to orbit, wheel to zoom, __N__ points</div><canvas id="c"></canvas>
<script>
const DATA=__DATA__;
function b64(s){const bin=atob(s);const a=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)a[i]=bin.charCodeAt(i);return a.buffer;}
const xyz=new Float32Array(b64(DATA.xyz)); const rgb=new Uint8Array(b64(DATA.rgb)); const n=DATA.n;
const canvas=document.getElementById('c'), ctx=canvas.getContext('2d');
let yaw=0.6,pitch=0.35,scale=1,dist=1, drag=false,px=0,py=0;
function fit(){canvas.width=innerWidth*devicePixelRatio;canvas.height=innerHeight*devicePixelRatio;draw();}
function draw(){
 const w=canvas.width,h=canvas.height; ctx.fillStyle='#0b0d10'; ctx.fillRect(0,0,w,h);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 let zmin=1e30,zmax=-1e30; const pts=[];
 for(let i=0;i<n;i++){
  const x=xyz[3*i],y=xyz[3*i+1],z=xyz[3*i+2];
  const x1=cy*x-sy*y, y1=sy*x+cy*y;
  const y2=cp*y1-sp*z, z2=sp*y1+cp*z;
  if(z2<zmin)zmin=z2; if(z2>zmax)zmax=z2; pts.push([x1,y2,z2,i]);
 }
 const zm=(zmin+zmax)/2, span=Math.max(zmax-zmin,1e-6)*dist, f=Math.min(w,h)*0.85/span*scale;
 for(const [x,y,z,i] of pts){const sx=w/2+ (x)*f, sy=h/2-(y)*f; const r=Math.max(1,Math.round(f*0.004+0.7));
  ctx.fillStyle='rgb('+rgb[3*i]+','+rgb[3*i+1]+','+rgb[3*i+2]+')'; ctx.fillRect(sx,sy,r,r);}
}
canvas.addEventListener('pointerdown',e=>{drag=true;px=e.clientX;py=e.clientY;canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener('pointerup',e=>{drag=false;});
canvas.addEventListener('pointermove',e=>{if(!drag)return; yaw+=(e.clientX-px)*0.008; pitch+=(e.clientY-py)*0.008; pitch=Math.max(-1.5,Math.min(1.5,pitch)); px=e.clientX;py=e.clientY; draw();});
canvas.addEventListener('wheel',e=>{e.preventDefault(); dist*=Math.exp(e.deltaY*0.001); draw();},{passive:false});
addEventListener('resize',fit); fit();
</script></body></html>"""
    page = page.replace("__TITLE__", _html.escape(str(title))).replace("__N__", str(len(X)))
    page = page.replace("__DATA__", _json.dumps(data))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    from .tools import atomic_output
    with atomic_output(out_path) as tmp:
        with open(tmp, "w") as f:
            f.write(page)
    return out_path


# ---------------------------------------------------------------------------
# Thermal equirectangular panorama
# ---------------------------------------------------------------------------


def _pano_directions(width, height, rotation=None):
    """Scanner-frame unit ray directions of ``render_panorama``'s pixels."""
    w, h = int(width), int(height)
    if w < 2 or h < 2:
        raise ValueError("panorama dimensions too small")
    lon = (math.pi
           - (np.arange(w, dtype=np.float32) + 0.5) / w * (2.0 * math.pi))
    lat = (math.pi / 2.0
           - (np.arange(h, dtype=np.float32) + 0.5) / h * math.pi)
    cl = np.cos(lat)[:, None]
    sl = np.sin(lat)[:, None]
    dirs = np.empty((h * w, 3), dtype=np.float32)
    dirs[:, 0] = (cl * np.cos(lon)[None, :]).ravel()
    dirs[:, 1] = (cl * np.sin(lon)[None, :]).ravel()
    dirs[:, 2] = np.broadcast_to(sl, (h, w)).ravel()
    return dirs if rotation is None else dirs @ np.asarray(rotation, dtype=np.float32)


def _estimate_thermal_radiometric(raw_values, ref_values, *,
                                  max_gain_dev=0.05, max_offset=8000.0):
    """Estimate affine gain/offset aligning a frame's raw values to the mosaic.

    Robustly ignores outliers with a median/MAD trim, regularises gain toward
    1 and clamps to ``1 +/- max_gain_dev``.  Returns ``(gain, offset)``.
    """
    raw_values = np.asarray(raw_values, dtype=np.float64)
    ref_values = np.asarray(ref_values, dtype=np.float64)
    ok = np.isfinite(raw_values) & np.isfinite(ref_values)
    if int(ok.sum()) < 8:
        return 1.0, 0.0
    x = raw_values[ok]
    y = ref_values[ok]
    # Robustly centre using medians, then trim the largest residual quartile.
    xm = float(np.median(x))
    ym = float(np.median(y))
    d = (x - xm) - (y - ym)
    mad = float(np.median(np.abs(d - np.median(d))))
    if mad > 0:
        keep = np.abs(d - np.median(d)) <= 3.5 * 1.4826 * mad
        if int(keep.sum()) >= 8:
            x = x[keep]
            y = y[keep]
            xm = float(np.median(x))
            ym = float(np.median(y))
    xc = x - xm
    yc = y - ym
    var = float(xc @ xc)
    if var > 1e-9:
        gain = float(xc @ yc) / var
        gain = float(np.clip(gain, 1.0 - max_gain_dev,
                             1.0 + max_gain_dev))
    else:
        gain = 1.0
    offset = ym - gain * xm
    offset = float(np.clip(offset, -max_offset, max_offset))
    return gain, offset


def render_thermal_panorama(seq, thermal_entries, raw_dir, *, width=1024,
                            height=512, Q=None, mirror_u=False, rule="feather",
                            raw_low=None, raw_high=None, background=(0, 0, 0),
                            depth_grid=None, radiometric=True, rotation=None):
    """Stitch Lepton thermal frames into an equirectangular palette panorama.

    Each panorama ray is projected into the thermal camera 4 frames using the
    same calibration, pose (``camera_pose(..., Q=Q)``) and pixel mapping as
    ``colour.thermal_colours``.  Ray projection ignores the small camera
    translation (rays are treated as directions at infinity, as in
    ``colour.render_panorama``).

    Parameters
    ----------
    seq : dict or path
        Output of ``colour.parse_datasequence_proto`` (or a path to a
        ``datasequence_*.proto`` file).  Camera 4 calibration is used.
    thermal_entries : iterable of dict
        Inventory items with ``kind == "thermal"`` from ``inventory_raw``.
    raw_dir : str
        Directory containing ``dataentry_<entry_id>.bin`` thermal frames.
    width, height : int
        Output equirectangular size (default 1024x512).
    Q : ndarray, optional
        3x3 axis-convention rotation; defaults to ``colour.Q_THERMAL`` (same
        as ``colour.thermal_colours``).
    mirror_u : bool
        Mirror thermal image x coordinates (``u -> 160 - u``) like
        ``colour.thermal_colours``.
    rule : str
        Frame selection / overlap rule:

        * ``"minr2"`` (default) or ``"nearest"``: select the valid frame
          sample with minimum normalised radial distance from the optical
          centre, matching ``colour.thermal_colours``.
        * ``"first"``: first valid frame in ``thermal_entries`` order.
        * ``"feather"``, ``"blend"`` or ``"smooth"``: blend overlapping raw
          thermal values with radial + image-edge feather weights before
          applying the palette.
    raw_low, raw_high : float, optional
        Lepton raw range passed to ``colour.thermal_palette``.  Defaults to
        ``colour.thermal_range`` of the panorama's values (2nd..98th
        percentile), consistent with ``colour.thermal_colours``.
    background : tuple of 3 ints or None
        RGB fill for uncovered pixels (``None`` leaves zeros).
    rotation : ndarray, optional
        3x3 rotation, scanner frame to picture frame, as in
        ``render_panorama``.

    Returns
    -------
    (rgb, coverage, report)
        ``rgb`` is ``(height, width, 3)`` uint8; ``coverage`` is
        ``(height, width)`` bool; ``report`` contains dimensions, frames
        used/decoded, coverage statistics, palette range, rule and an
        optional dominant-frame seam metric.
    """
    if isinstance(seq, (str, os.PathLike)):
        seq = parse_datasequence_proto(os.fspath(seq))
    if not isinstance(seq, dict) or "cameras" not in seq:
        raise ValueError("seq must be a parse_datasequence_proto dict or path")
    cams = seq.get("cameras", {})
    if 4 not in cams:
        raise ValueError("sequence has no thermal camera 4 calibration")
    cal = cams[4]

    q_was_default = Q is None
    if Q is None:
        Q = Q_THERMAL

    # Without a given range the palette spans the robust range of the
    # panorama's own values (colour.thermal_range), chosen below.
    auto_low, auto_high = raw_low is None, raw_high is None
    if raw_low is not None and raw_high is not None:
        raw_low = float(raw_low)
        raw_high = float(raw_high)
        if not raw_high > raw_low:
            raise ValueError("raw_high must be greater than raw_low")

    r = str(rule).lower()
    if r in ("minr2", "nearest"):
        mode = "minr2"
    elif r == "first":
        mode = "first"
    elif r in ("feather", "blend", "smooth"):
        mode = "blend"
    else:
        raise ValueError(
            "rule must be one of: minr2, nearest, first, feather, blend, smooth"
        )

    w, h = int(width), int(height)
    dirs = _pano_directions(w, h, rotation)
    depths = (_sample_depth_dirs(depth_grid, dirs)
              if depth_grid is not None else None)
    npix = w * h
    entries = list(thermal_entries)

    if mode == "blend":
        accum = np.zeros(npix, dtype=np.float32)
        wsum = np.zeros(npix, dtype=np.float32)
        bestw = np.zeros(npix, dtype=np.float32)
        dom = np.full(npix, -1, dtype=np.int16)
    else:
        accum = None
        wsum = None
        bestw = None
        raw_out = np.zeros(npix, dtype=np.float32)
        dom = np.full(npix, -1, dtype=np.int16)
        if mode == "minr2":
            best = np.full(npix, np.inf, dtype=np.float32)
        else:
            seen = np.zeros(npix, dtype=bool)

    frame_stats = []
    skipped = 0
    frame_idx = 0

    for d in entries:
        p = d.get("photo") if isinstance(d, dict) else None
        if not p:
            skipped += 1
            continue
        cid = p.get("cam_id")
        if cid is not None and int(cid) != 4:
            skipped += 1
            continue
        entry_id = d.get("entry_id")
        az = float(p.get("azimuth", 0.0))
        fr = decode_thermal(
            os.path.join(raw_dir, f"dataentry_{entry_id}.bin")
        ).astype(np.float32)
        R_wc, t_wc = camera_pose(cal, az, Q=Q)
        if depths is not None:
            pts3 = dirs.astype(np.float64) * depths[:, None].astype(np.float64)
            pr = project_points(pts3, R_wc, t_wc, cal["P"], 160.0, 120.0)
        else:
            # Panorama rays are directions at infinity: ignore camera translation.
            pr = project_points(
                dirs, R_wc, np.zeros(3, dtype=np.float64), cal["P"], 160.0, 120.0
            )
        ii = np.flatnonzero(pr["inside"])
        stat = {
            "frame_index": frame_idx,
            "entry_id": int(entry_id) if entry_id is not None else None,
            "azimuth": az,
            "valid_pixels": 0,
            "selected_pixels": 0,
            "mean_r2": None,
            "used": False,
        }
        if ii.size:
            u = pr["u"][ii].astype(np.float64)
            v = pr["v"][ii].astype(np.float64)
            if mirror_u:
                u = 160.0 - u
            r2 = ((u - 80.0) / 80.0) ** 2 + ((v - 60.0) / 60.0) ** 2
            ui = np.clip(np.floor(u).astype(np.int32), 0, 159)
            vi = np.clip(np.floor(v).astype(np.int32), 0, 119)
            raw = fr[vi, ui].astype(np.float32)

            # Radiometric frame-to-frame correction from overlap with frames
            # already placed in the mosaic.  Corrected values are used for both
            # blending and palette mapping so seams do not jump in brightness.
            gain_i, offset_i = 1.0, 0.0
            if radiometric:
                if mode == "blend":
                    has_ref = wsum[ii] > 0
                    ref_vals = (accum[ii][has_ref]
                                / np.maximum(wsum[ii][has_ref], 1e-9))
                    sample_vals = raw[has_ref]
                elif mode == "minr2":
                    has_ref = np.isfinite(best[ii])
                    ref_vals = raw_out[ii][has_ref]
                    sample_vals = raw[has_ref]
                else:
                    has_ref = seen[ii]
                    ref_vals = raw_out[ii][has_ref]
                    sample_vals = raw[has_ref]
                if int(has_ref.sum()) >= 8:
                    gain_i, offset_i = _estimate_thermal_radiometric(
                        sample_vals, ref_vals)
                    raw = (raw * np.float32(gain_i)
                           + np.float32(offset_i))
            stat["radiometric_gain"] = float(gain_i)
            stat["radiometric_offset"] = float(offset_i)

            if mode == "minr2":
                keep = r2 < best[ii]
                if keep.any():
                    jj = ii[keep]
                    raw_out[jj] = raw[keep]
                    best[jj] = r2[keep].astype(np.float32)
                    dom[jj] = frame_idx
                    stat["selected_pixels"] = int(keep.sum())
                    stat["used"] = True
            elif mode == "first":
                keep = ~seen[ii]
                if keep.any():
                    jj = ii[keep]
                    raw_out[jj] = raw[keep]
                    seen[jj] = True
                    dom[jj] = frame_idx
                    stat["selected_pixels"] = int(keep.sum())
                    stat["used"] = True
            else:
                edge = _edge_feather(u, v, 160.0, 120.0, margin=0.18)
                radial = np.clip(1.0 - 0.45 * r2, 0.02, 1.0)
                wt = ((0.05 + 0.95 * edge) * radial).astype(np.float32)
                wt = np.maximum(wt, 1e-4)
                wsum[ii] += wt
                accum[ii] += raw * wt
                better = wt > bestw[ii]
                if better.any():
                    bi = ii[better]
                    bestw[bi] = wt[better]
                    dom[bi] = frame_idx
                stat["selected_pixels"] = int(ii.size)
                stat["used"] = int(ii.size) > 0

            stat["valid_pixels"] = int(ii.size)
            stat["mean_r2"] = float(r2.mean())

        frame_stats.append(stat)
        frame_idx += 1

    if mode == "blend":
        mask = wsum > 0
        raw_values = np.zeros(npix, dtype=np.float32)
        if mask.any():
            raw_values[mask] = accum[mask] / np.maximum(wsum[mask], 1e-9)
    elif mode == "minr2":
        mask = np.isfinite(best)
        raw_values = raw_out
    else:
        mask = seen
        raw_values = raw_out

    if auto_low or auto_high:
        from .colour import thermal_range
        lo, hi = thermal_range(raw_values[mask])
        raw_low = lo if auto_low else float(raw_low)
        raw_high = hi if auto_high else float(raw_high)
        if not raw_high > raw_low:
            raise ValueError("raw_high must be greater than raw_low")
    rgb = np.zeros((npix, 3), dtype=np.uint8)
    if mask.any():
        rgb[mask] = thermal_palette(
            raw_values[mask], raw_low=raw_low, raw_high=raw_high
        )
    if background is not None and (~mask).any():
        rgb[~mask] = np.asarray(background, dtype=np.uint8)
    rgb = rgb.reshape(h, w, 3)
    coverage = mask.reshape(h, w)
    domg = dom.reshape(h, w)
    seam = _pano_seam_metric(rgb, domg)

    used_ids = [
        st["entry_id"] for st in frame_stats
        if st["used"] and st["entry_id"] is not None
    ]
    report = {
        "width": w,
        "height": h,
        "rule": str(rule),
        "mode": mode,
        "frames_available": len(entries),
        "frames_decoded": len(frame_stats),
        "frames_used": len(used_ids),
        "photos_used": len(used_ids),
        "frame_entry_ids": used_ids,
        "skipped_entries": int(skipped),
        "frames": frame_stats,
        "coverage": float(mask.mean()),
        "covered_pixels": int(mask.sum()),
        "uncovered_pixels": int((~mask).sum()),
        "raw_low": raw_low,
        "raw_high": raw_high,
        "radiometric_correction": bool(radiometric),
        "radiometric_gains": [st.get("radiometric_gain", 1.0)
                              for st in frame_stats],
        "radiometric_offsets": [st.get("radiometric_offset", 0.0)
                                for st in frame_stats],
        "mirror_u": bool(mirror_u),
        "Q": "Q_THERMAL" if q_was_default else "custom",
        "depth_parallax": bool(depth_grid is not None),
        "background": list(background) if background is not None else None,
        "seam_metric": seam,
    }
    return rgb, coverage, report
