"""Panorama stitching, spherical depth grids and panorama post-processing.

Split out of :mod:`blk360tool.colour` (re-exported there for compatibility).
"""
from __future__ import annotations

import math
import os
import tempfile
import warnings

import numpy as np

from . import colour as _col
from .e57read import read_points as _read_points
from .image_io import (
    _box_blur_rgb,
    _unsharp_rgb,
    adjust_rgb,
    denoise_rgb,
    tone_map_rgb,
)

__all__ = [
    "_sample_rgb_bilinear", "_pano_zmin", "build_panorama_depth_grid",
    "build_panorama_depth_grid_from_e57",
    "load_or_build_depth_grid_from_raw", "_sample_depth_dirs",
    "_pano_project_dirs", "_prepare_panorama_photos", "_pano_weights",
    "_solve_panorama_gains", "_pano_seam_metric", "render_panorama",
]


def _sample_rgb_bilinear(rgb, u, v):
    """Bilinear sample float32 (H,W,3) at float arrays u,v -> (N,3)."""
    h, w = rgb.shape[:2]
    u0 = np.clip(np.floor(u).astype(np.int64), 0, w - 1)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, h - 1)
    u1 = np.clip(u0 + 1, 0, w - 1)
    v1 = np.clip(v0 + 1, 0, h - 1)
    fu = np.clip(u - u0, 0.0, 1.0).astype(np.float32)[:, None]
    fv = np.clip(v - v0, 0.0, 1.0).astype(np.float32)[:, None]
    c00 = rgb[v0, u0]; c10 = rgb[v0, u1]
    c01 = rgb[v1, u0]; c11 = rgb[v1, u1]
    return ((c00 * (1.0 - fu) + c10 * fu) * (1.0 - fv)
            + (c01 * (1.0 - fu) + c11 * fu) * fv)


def _pano_zmin(cal, width, height):
    """Conservative cosine cutoff for a camera's rectangular field of view."""
    P = cal["P"]
    hw, hh = width / 2.0, height / 2.0
    us = np.array([0.0, width - 1.0])
    vs = np.array([0.0, height - 1.0])
    xn = np.abs((us - hw) - P[2, 0] * hw) / abs(P[0, 0] * hw)
    yn = np.abs((vs - hh) - P[2, 1] * hh) / abs(P[1, 1] * hh)
    rmax = math.sqrt(float(np.max(xn) ** 2 + np.max(yn) ** 2))
    # Use a small safety margin; directions are unit length.
    return (1.0 / math.sqrt(1.0 + rmax * rmax)) * 0.94


def build_panorama_depth_grid(points_xyz, width=2048):
    """Build a spherical depth map (range per panorama direction) from points.

    Points are binned by scanner-frame longitude/latitude; empty bins are
    filled by iterative neighbour diffusion so every panorama ray gets a
    smooth scene depth estimate.  Returns a (width//2, width) float32 array.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if len(pts) == 0:
        return None
    W = int(width)
    H = max(2, W // 2)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    good = np.isfinite(r) & (r > 0.1) & (r < 60.0)
    if not good.any():
        return None
    x, y, z, r = x[good], y[good], z[good], r[good]
    lon = np.arctan2(y, x)
    lat = np.arcsin(np.clip(z / r, -1.0, 1.0))
    ix = np.clip(((lon + math.pi) / (2.0 * math.pi) * W).astype(np.int64), 0, W - 1)
    iy = np.clip(((math.pi / 2.0 - lat) / math.pi * H).astype(np.int64), 0, H - 1)
    sum_r = np.zeros(H * W, dtype=np.float64)
    cnt = np.zeros(H * W, dtype=np.float64)
    flat = iy * W + ix
    np.add.at(sum_r, flat, r)
    np.add.at(cnt, flat, 1.0)
    grid = np.full(H * W, np.nan, dtype=np.float32)
    has = cnt > 0
    grid[has] = (sum_r[has] / cnt[has]).astype(np.float32)
    grid = grid.reshape(H, W)
    # Iteratively diffuse nearest-valid depth into empty bins.
    for _ in range(64):
        miss = ~np.isfinite(grid)
        if not miss.any():
            break
        num = np.zeros((H, W), dtype=np.float32)
        den = np.zeros((H, W), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ys = slice(max(dy, 0), H + min(dy, 0))
            xs = slice(max(dx, 0), W + min(dx, 0))
            yd = slice(max(-dy, 0), H + min(-dy, 0))
            xd = slice(max(-dx, 0), W + min(-dx, 0))
            src = grid[ys, xs]
            m = np.isfinite(src)
            num[yd, xd] += np.where(m, src, 0.0)
            den[yd, xd] += m.astype(np.float32)
        fill = miss & (den > 0)
        if not fill.any():
            break
        grid[fill] = num[fill] / den[fill]
    if np.isnan(grid).all():
        return None
    fill_val = float(np.nanmedian(grid))
    grid[~np.isfinite(grid)] = fill_val
    return grid


def build_panorama_depth_grid_from_e57(e57_path, width=2048):
    """Build a spherical depth grid directly from an existing E57 scan."""
    pts = _read_points(os.fspath(e57_path))
    xyz = np.stack([np.asarray(pts["X"], dtype=np.float64),
                    np.asarray(pts["Y"], dtype=np.float64),
                    np.asarray(pts["Z"], dtype=np.float64)], axis=1)
    return build_panorama_depth_grid(xyz, width=width)


def load_or_build_depth_grid_from_raw(raw_dir, seq, scan, width=2048,
                                      cache_dir=None, calibration=None):
    """Decode a raw scan and cache its spherical depth grid (npz).

    The cache key includes the bin file size/mtime and requested width, so
    stale entries are rebuilt automatically.  Returns ``(grid, cache_path)``.
    """
    bin_path = os.path.join(os.fspath(raw_dir), f"dataentry_{int(scan)}.bin")
    if cache_dir is None:
        cache_dir = os.environ.get(
            "BLK360TOOL_CACHE_DIR",
            os.path.join(tempfile.gettempdir(), "blk360tool-cache"))
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(bin_path)
    from .scanner_calibration import (CALIBRATION_VERSION, default_calibration,
                                      find_sequence_proto)
    cal_tag = CALIBRATION_VERSION + (
        repr(sorted(calibration.items())) if calibration else "")
    tag = (f"{os.path.abspath(bin_path)}|{st.st_size}|{st.st_mtime_ns}|"
           f"{int(width)}|{cal_tag}")
    import hashlib
    key = hashlib.sha256(tag.encode()).hexdigest()[:16]
    cache_path = os.path.join(cache_dir, f"depth_{key}.npz")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as z:
                if str(z["tag"]) == tag:
                    return z["grid"].astype(np.float32), cache_path
        except Exception:
            pass
    from . import raw as rawmod
    pays = rawmod.type9_payloads(bin_path)
    enc = rawmod.encoder_entries(bin_path)
    grid = rawmod.scan_grid(os.path.splitext(bin_path)[0] + ".proto")
    cal, notes = default_calibration(
        bin_path, pays, enc, grid, calibration=calibration,
        sequence_proto=find_sequence_proto(bin_path, raw_dir, seq))
    for note in notes:
        warnings.warn(f"{os.path.basename(bin_path)}: {note}", stacklevel=2)
    spts = rawmod.decode_payloads(
        pays, enc, range_a=cal.get("range_a"), range_b=cal.get("range_b"),
        beta_c0=cal.get("beta_c0"), mirror_model=cal.get("mirror_model"),
        r_grid=grid["rows"],
        c_grid=grid["cols"], step=grid["step"])
    xyz = np.stack([spts["X"], spts["Y"], spts["Z"]],
                   axis=1).astype(np.float64)
    grid = build_panorama_depth_grid(xyz, width=width)
    if grid is not None:
        try:
            from .tools import atomic_output
            # an open file: given a name, numpy would add ".npz" to it
            with atomic_output(cache_path) as tmp, open(tmp, "wb") as f:
                np.savez(f, grid=grid.astype(np.float32), tag=tag)
        except Exception:
            cache_path = None
    return grid, cache_path


def _sample_depth_dirs(depth_grid, dirs):
    """Bilinear-sample a spherical depth grid along unit direction rows."""
    if depth_grid is None:
        return None
    d = dirs
    lon = np.arctan2(d[:, 1], d[:, 0])
    lat = np.arcsin(np.clip(d[:, 2], -1.0, 1.0))
    Hd, Wd = depth_grid.shape
    x = (lon + math.pi) / (2.0 * math.pi) * Wd - 0.5
    y = (math.pi / 2.0 - lat) / math.pi * Hd - 0.5
    x = np.mod(x, Wd)
    y = np.clip(y, 0.0, Hd - 1.0)
    x0 = np.floor(x).astype(np.int64) % Wd
    x1 = (x0 + 1) % Wd
    y0 = np.clip(np.floor(y).astype(np.int64), 0, Hd - 1)
    y1 = np.clip(y0 + 1, 0, Hd - 1)
    fx = (x - np.floor(x)).astype(np.float32)
    fy = (y - np.floor(y)).astype(np.float32)
    return ((depth_grid[y0, x0] * (1 - fx) + depth_grid[y0, x1] * fx) * (1 - fy)
            + (depth_grid[y1, x0] * (1 - fx) + depth_grid[y1, x1] * fx) * fy)


def _pano_project_dirs(dirs, meta, cal, width, height, Q, head_sign,
                       zmin=None, depths=None, apply_distortion=True):
    """Project world directions (or depth-mapped scene points) into a camera.

    Returns (ray_idx, u, v) for directions inside the image rectangle; ``u``,
    ``v`` are array indices (pixel centres at whole numbers).
    When ``depths`` is given, each ray is placed at the scene point
    ``dirs * depth`` so camera translation (parallax) is handled correctly.
    """
    R_wc, t_wc = _col.camera_pose(cal, float(meta["azimuth"]), Q=Q,
                             head_sign=head_sign)
    Rf = R_wc.astype(np.float32)
    d = dirs
    zdir = d[:, 0] * Rf[2, 0] + d[:, 1] * Rf[2, 1] + d[:, 2] * Rf[2, 2]
    cut = (zmin * 0.80) if zmin is not None else 0.05
    cand = np.flatnonzero(zdir > cut)
    if cand.size == 0:
        return cand, None, None
    dc = d[cand]
    if depths is not None:
        P = dc * depths[cand].astype(np.float32)[:, None]
        p = P @ Rf.T + t_wc.astype(np.float32)[None, :]
        x, y, zc = p[:, 0], p[:, 1], p[:, 2]
    else:
        x = dc[:, 0] * Rf[0, 0] + dc[:, 1] * Rf[0, 1] + dc[:, 2] * Rf[0, 2]
        y = dc[:, 0] * Rf[1, 0] + dc[:, 1] * Rf[1, 1] + dc[:, 2] * Rf[1, 2]
        zc = zdir[cand]
    good = zc > 0.05
    if not good.any():
        return cand[:0], None, None
    if not good.all():
        cand = cand[good]; x = x[good]; y = y[good]; zc = zc[good]
    Pmat = cal["P"]
    hw, hh = width / 2.0, height / 2.0
    xn = x / zc
    yn = y / zc
    near = True
    if apply_distortion and cal.get("f4_distortion") is not None:
        xn, yn, near = _col.distort_rays(xn, yn, Pmat, width, height,
                                         cal["f4_distortion"])
    u = hw + (float(Pmat[0, 0]) * hw) * xn + float(Pmat[2, 0]) * hw
    v = hh + (float(Pmat[1, 1]) * hh) * yn + float(Pmat[2, 1]) * hh
    inside = (near & (u >= 0.0) & (u < width - 1e-3)
              & (v >= 0.0) & (v < height - 1e-3))
    return cand[inside], u[inside] - 0.5, v[inside] - 0.5

def _prepare_panorama_photos(photo_entries, seq, raw_dir, *, hdr=False,
                             mirror_u=True, max_photos=None, Q=None,
                             decode_workers=None):
    """Decode/merge/correct RGB photos into linear-camera-RGB float arrays."""
    if Q is None:
        Q = _col.Q_EXACT
    metas, images = _col._decode_photo_batches(
        photo_entries, raw_dir, hdr=hdr, mirror_u=mirror_u,
        max_photos=max_photos, decode_workers=decode_workers)
    cams = _col.mirror_calibrations(seq["cameras"]) if mirror_u else seq["cameras"]
    cm = None
    for cid in (3, 2, 1):
        cal = seq["cameras"].get(cid)
        if cal is not None and cal.get("colour_matrix") is not None:
            cm = cal["colour_matrix"]
            break
    rgbs = []
    for meta, img in zip(metas, images):
        rgb = _col.correct_photo(img, cams[meta["cam_id"]], meta)
        rgbs.append(np.ascontiguousarray(rgb, dtype=np.float32))
    return metas, rgbs, cams, cm


def _pano_weights(u, v, width, height, feather=0.15, angle_power=1.0):
    r2 = (((u - width / 2.0) / (width / 2.0)) ** 2
          + ((v - height / 2.0) / (height / 2.0)) ** 2)
    ang_w = np.clip(1.0 - 0.5 * r2, 0.05, 1.0) ** angle_power
    edge_w = _col._edge_feather(u, v, width, height, margin=feather)
    return (ang_w * (0.05 + 0.95 * edge_w)).astype(np.float32)


def _solve_panorama_gains(metas, rgbs, cams, Q, head_sign, *,
                          n_rays=30000, feather=0.15, angle_power=1.0,
                          seed=0, depth_grid=None, apply_distortion=True):
    """Solve per-photo RGB gains from overlapping panorama directions.

    Uses pairwise log-colour difference equations over rays seen by multiple
    photos, robustly trimmed, with a mean-log-gain gauge per connected set.
    """
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(int(n_rays), 3)).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    by_ray = [[] for _ in range(len(dirs))]
    depths = _sample_depth_dirs(depth_grid, dirs) if depth_grid is not None else None
    for pi, (meta, rgb) in enumerate(zip(metas, rgbs)):
        cal = cams[meta["cam_id"]]
        h, w = rgb.shape[:2]
        ridx, u, v = _pano_project_dirs(dirs, meta, cal, w, h, Q, head_sign,
                                        depths=depths,
                                        apply_distortion=apply_distortion)
        if ridx.size == 0:
            continue
        cols = _sample_rgb_bilinear(rgb, u, v)
        weights = _pano_weights(u, v, w, h, feather=feather,
                                angle_power=angle_power)
        for j in range(len(ridx)):
            by_ray[int(ridx[j])].append((pi, cols[j].astype(np.float64),
                                         float(weights[j])))
    nP = len(metas)
    # Collect pair equations (i, j, weight, log ratio rgb) once.
    pairs = []
    for recs in by_ray:
        if len(recs) < 2:
            continue
        for a in range(len(recs)):
            pa, ca, wa = recs[a]
            for b in range(a + 1, len(recs)):
                pb, cb, wb = recs[b]
                # Ignore near-black pixels; they carry unstable ratios.
                m = np.maximum(ca, cb)
                if float(m.max()) < 1.0:
                    continue
                wgt = wa * wb * float(np.clip(0.5 * m.mean(), 0.05, 2.0))
                d = np.log(np.maximum(cb, 1e-3)) - np.log(np.maximum(ca, 1e-3))
                pairs.append((pa, pb, wgt, d))
    gains = np.ones((nP, 3), dtype=np.float64)
    if not pairs:
        return gains, 0

    def solve_for(ch, weights_arr=None):
        A = np.zeros((nP, nP), dtype=np.float64)
        rhs = np.zeros(nP, dtype=np.float64)
        for k, (pa, pb, w0, d) in enumerate(pairs):
            w = w0 if weights_arr is None else w0 * weights_arr[k]
            dv = float(np.clip(d[ch], -2.5, 2.5))
            A[pa, pa] += w
            A[pb, pb] += w
            A[pa, pb] -= w
            A[pb, pa] -= w
            rhs[pa] += w * dv
            rhs[pb] -= w * dv
        active = np.diag(A) > 1e-12
        if not active.any():
            return np.ones(nP)
        idx = np.nonzero(active)[0]
        Aa = A[np.ix_(idx, idx)]
        ra = rhs[idx]
        scale = float(np.max(np.diag(Aa))) + 1e-12
        # Tiny gauge regularization; mean(log gain) = 0 after solve.
        Aa = Aa + (1e-7 * scale) * np.eye(len(idx))
        logg = np.zeros(nP, dtype=np.float64)
        try:
            la = np.linalg.solve(Aa, ra)
        except np.linalg.LinAlgError:
            la = np.zeros(len(idx))
        # Split disconnected components so each gets its own gauge.
        seen = np.zeros(len(idx), dtype=bool)
        # adjacency from A off-diagonal
        for start in range(len(idx)):
            if seen[start]:
                continue
            stack = [start]; seen[start] = True; comp = []
            while stack:
                u = stack.pop(); comp.append(u)
                nbrs = np.where((np.abs(Aa[u]) > 1e-14) & (~seen))[0]
                for vv in nbrs:
                    seen[vv] = True; stack.append(int(vv))
            comp = np.asarray(comp, dtype=int)
            if len(comp) < 2:
                la[comp] = 0.0
            else:
                la[comp] -= la[comp].mean()
        logg[idx] = np.clip(la, math.log(0.25), math.log(4.0))
        return np.exp(logg)

    for ch in range(3):
        g = solve_for(ch)
        # One robust reweighting pass using residual of pair log ratios.
        resid = np.array([
            abs(float(np.clip(d[ch], -2.5, 2.5))
                - (math.log(g[pa]) - math.log(g[pb])))
            for pa, pb, w0, d in pairs
        ])
        rw = 1.0 / (1.0 + (resid / 0.20) ** 2)
        gains[:, ch] = solve_for(ch, rw)
    return gains, len(pairs)

def _pano_seam_metric(rgb, dom):
    """Colour jump across dominant-photo boundaries vs same-photo neighbours."""
    valid = dom >= 0
    dh = np.abs(rgb[:, 1:].astype(np.float32) - rgb[:, :-1].astype(np.float32)).mean(2)
    vh = valid[:, 1:] & valid[:, :-1]
    bh = dh[vh & (dom[:, 1:] != dom[:, :-1])]
    sh = dh[vh & (dom[:, 1:] == dom[:, :-1])]
    dv = np.abs(rgb[1:, :].astype(np.float32) - rgb[:-1, :].astype(np.float32)).mean(2)
    vv = valid[1:, :] & valid[:-1, :]
    bv = dv[vv & (dom[1:, :] != dom[:-1, :])]
    sv = dv[vv & (dom[1:, :] == dom[:-1, :])]
    b = np.concatenate([bh, bv]) if len(bh) + len(bv) else np.zeros(0)
    sm = np.concatenate([sh, sv]) if len(sh) + len(sv) else np.zeros(0)
    a = float(sm.mean()) if sm.size else 0.0
    c = float(b.mean()) if b.size else 0.0
    return {
        "mean_abs_delta_boundary": c,
        "mean_abs_delta_same": a,
        "ratio": (c / a) if a > 1e-9 else 0.0,
        "n_boundary": int(b.size),
        "n_same": int(sm.size),
    }


# Grid (columns, rows) over the full sphere on which the white balance and the
# output exposure of a panorama are measured.
_TONE_GRID = (720, 360)


def render_panorama(seq, photo_entries, raw_dir, *, width=4096, height=2048,
                    Q=None, hdr=False, mirror_u=True, feather=0.15,
                    angle_power=1.0, solve_gains=False, scale=0.16,
                    max_photos=None, neutral=None, gain_rays=30000,
                    head_sign=-1.0, background=(0, 0, 0), depth_grid=None,
                    sharpen=0.0, blend_mode="feather", gamma=1.0,
                    contrast=1.0, saturation=1.0, brightness=0.0,
                    lat_min=-90.0, lat_max=90.0, tone_map="none",
                    tone_exposure=1.0, denoise=0.0, denoise_passes=1,
                    tile_rows=None, apply_distortion=True, rotation=None):
    """Stitch all sequence photos into an equirectangular RGB panorama.

    The picture shows the scene as seen from the scanner (not mirrored): +Z is
    up, longitude ``atan2(Y, X)`` runs pi..-pi left-to-right (clockwise seen
    from above), latitude +pi/2..-pi/2 top-to-bottom.  The directions are
    scanner-frame directions, or those of the frame that ``rotation`` (3x3,
    scanner frame to picture frame, e.g. ``sequence.level_rotation``) gives.
    Photos are HDR-merged (if ``hdr=True``), vignette and
    white-balance corrected, optionally gain-matched over their overlaps and
    blended with angular/edge feathering for seamless transitions.

    Colours are finished as for points (``colour.blend_point_colours``):
    white balance (``neutral="auto"`` estimates it with
    ``colour.auto_neutral_gains``), colour matrix, exposure from the scene's
    median luminance, highlight handling and the sRGB curve.  White balance
    and exposure are measured on a fixed grid over the full sphere, so they do
    not depend on the output size, the tiling or the latitude range.
    ``tone_map`` replaces the highlight handling.  ``scale`` is used only with
    ``colour.OUTPUT = "linear"``.

    Returns (rgb_uint8 (H,W,3), coverage_bool (H,W), report_dict).
    """
    if Q is None:
        Q = _col.Q_EXACT
    if neutral is None:
        neutral = (0.8601, 1.0, 1.0242)
    if isinstance(neutral, str) and neutral != "auto":
        raise ValueError("neutral must be None, 'auto', or an RGB triple")
    if blend_mode not in ("feather", "top2", "dominant", "multiband"):
        raise ValueError("blend_mode must be feather, top2, dominant or multiband")
    metas, rgbs, cams, cm = _prepare_panorama_photos(
        photo_entries, seq, raw_dir, hdr=hdr, mirror_u=mirror_u,
        max_photos=max_photos, Q=Q)
    if not metas:
        raise ValueError("no RGB photos available for panorama")
    nP = len(metas)
    gains = np.ones((nP, 3), dtype=np.float64)
    n_obs = 0
    if solve_gains:
        gains, n_obs = _solve_panorama_gains(
            metas, rgbs, cams, Q, head_sign, n_rays=gain_rays,
            feather=feather, angle_power=angle_power,
            depth_grid=depth_grid, apply_distortion=apply_distortion)

    W = int(width)
    H = int(height)
    if W < 16 or H < 8:
        raise ValueError("panorama dimensions too small")
    if not (-90.0 <= lat_min < lat_max <= 90.0):
        raise ValueError("require -90 <= lat_min < lat_max <= 90")
    if tile_rows is not None and blend_mode == "multiband":
        raise ValueError("tile_rows is not supported for multiband blending")
    lat_top = math.radians(float(lat_max))
    lat_bot = math.radians(float(lat_min))
    Npix = H * W

    def _grid_dirs(y0, y1, cols, rows, top, bottom):
        """Directions of rows y0..y1 of a cols x rows longitude/latitude grid."""
        lon = (math.pi
               - (np.arange(cols, dtype=np.float32) + 0.5) / cols * (2.0 * math.pi))
        lat = (top
               - (np.arange(y0, y1, dtype=np.float32) + 0.5) / rows
               * (top - bottom))
        cl = np.cos(lat)[:, None]
        sl = np.sin(lat)[:, None]
        d = np.empty(((y1 - y0) * cols, 3), dtype=np.float32)
        d[:, 0] = (cl * np.cos(lon)[None, :]).ravel()
        d[:, 1] = (cl * np.sin(lon)[None, :]).ravel()
        d[:, 2] = np.broadcast_to(sl, (y1 - y0, cols)).ravel()
        return d if rotation is None else d @ np.asarray(rotation, dtype=np.float32)

    def _blend_photos(dirs, rows, cols, blend_mode):
        """Blend all photos over a rows x cols block of directions.

        Returns (camera RGB (N,3), coverage mask, dominant photo index)."""
        nb = len(dirs)
        depths = _sample_depth_dirs(depth_grid, dirs) if depth_grid is not None else None
        accum = np.zeros((nb, 3), dtype=np.float32)
        wsum = np.zeros(nb, dtype=np.float32)
        if blend_mode != "feather":
            secondw = np.zeros(nb, dtype=np.float32)
            second_c = np.zeros((nb, 3), dtype=np.float32)
        dom = np.full(nb, -1, dtype=np.int16)
        bestw = np.zeros(nb, dtype=np.float32)
        best_c = np.zeros((nb, 3), dtype=np.float32)
        for pi, (meta, rgb) in enumerate(zip(metas, rgbs)):
            cal = cams[meta["cam_id"]]
            h, w = rgb.shape[:2]
            zmin = _pano_zmin(cal, w, h)
            idx, u, v = _pano_project_dirs(dirs, meta, cal, w, h, Q,
                                           head_sign, zmin=zmin,
                                           depths=depths,
                                           apply_distortion=apply_distortion)
            if idx.size == 0:
                continue
            cols = _sample_rgb_bilinear(rgb, u, v)
            cols *= gains[pi].astype(np.float32)[None, :]
            weights = _pano_weights(u, v, w, h, feather=feather,
                                    angle_power=angle_power)
            wsum[idx] += weights
            if blend_mode in ("feather", "multiband"):
                accum[idx] += cols * weights[:, None]
            obw = bestw[idx]
            obc = best_c[idx]
            better = weights > obw
            if better.any():
                bi = idx[better]
                if blend_mode == "top2":
                    secondw[bi] = obw[better]
                    second_c[bi] = obc[better]
                bestw[bi] = weights[better]
                best_c[bi] = cols[better]
                dom[bi] = pi
            if blend_mode in ("top2", "multiband"):
                nb_mask = ~better
                if nb_mask.any():
                    ni = idx[nb_mask]
                    sw = secondw[ni]
                    cand = weights[nb_mask] > sw
                    if cand.any():
                        ni2 = ni[cand]
                        secondw[ni2] = weights[nb_mask][cand]
                        second_c[ni2] = cols[nb_mask][cand]
            if blend_mode == "dominant":
                accum[idx] += cols * weights[:, None]
        bmask = wsum > 0
        cam = np.zeros((nb, 3), dtype=np.float32)
        if bmask.any():
            if blend_mode == "feather":
                cam[bmask] = accum[bmask] / wsum[bmask][:, None]
            elif blend_mode == "dominant":
                cam[bmask] = best_c[bmask]
            else:
                den = np.maximum(bestw[bmask] + secondw[bmask], 1e-9)[:, None]
                cam[bmask] = (best_c[bmask] * bestw[bmask][:, None]
                              + second_c[bmask] * secondw[bmask][:, None]) / den
        if blend_mode == "multiband" and bmask.any():
            cam_wide_f = np.zeros((nb, 3), dtype=np.float32)
            cam_wide_f[bmask] = accum[bmask] / wsum[bmask][:, None]
            mask2 = bmask.reshape(rows, cols)
            wide_low = _box_blur_rgb(
                cam_wide_f.reshape(rows, cols, 3), mask2, passes=2)
            narrow_low = _box_blur_rgb(
                cam.reshape(rows, cols, 3), mask2, passes=2)
            mb = wide_low + (cam.reshape(rows, cols, 3) - narrow_low)
            cam = mb.reshape(nb, 3)
        return cam, bmask, dom

    use_tiles = (tile_rows is not None or
                 (blend_mode != "multiband" and Npix > 4_000_000))
    if use_tiles:
        rows_per = (int(tile_rows) if tile_rows is not None else 256)
        if rows_per <= 0:
            raise ValueError("tile_rows must be positive")
        bands = [(y, min(H, y + rows_per)) for y in range(0, H, rows_per)]
    else:
        bands = [(0, H)]

    rgb = np.zeros((Npix, 3), dtype=np.uint8)
    coverage = np.zeros((H, W), dtype=bool)
    domg = np.full((H, W), -1, dtype=np.int16)
    if cm is None:
        cm = np.eye(3)
    cm32 = np.asarray(cm, dtype=np.float32)

    # White balance and exposure, once for the whole panorama.
    srgb = _col.OUTPUT == "srgb"
    tone_info = {}
    exposure = None
    if srgb or isinstance(neutral, str):
        gw, gh = _TONE_GRID
        cam_s, mask_s, _dom = _blend_photos(
            _grid_dirs(0, gh, gw, gh, math.pi / 2.0, -math.pi / 2.0),
            gh, gw, "feather")
        cam_s = cam_s[mask_s]
    if isinstance(neutral, str):
        neutral_used = _col.auto_neutral_gains(cam_s, cm, info=tone_info)
    else:
        neutral_used = [float(x) for x in neutral]
    neutral_arr = np.asarray(neutral_used, dtype=np.float32)
    if srgb:
        exposure = _col.auto_exposure((cam_s * neutral_arr[None, :]) @ cm32)

    for y0, y1 in bands:
        cam_b, mask_b, dom_b = _blend_photos(
            _grid_dirs(y0, y1, W, H, lat_top, lat_bot), y1 - y0, W, blend_mode)
        nb = (y1 - y0) * W
        if mask_b.any():
            cam_sel = (cam_b[mask_b] * neutral_arr[None, :])
            lin = cam_sel @ cm32
            out = np.zeros((nb, 3), dtype=np.uint8)
            if srgb and tone_map in (None, "none"):
                out[mask_b] = _col.encode_output(lin, exposure)
            elif srgb:
                lin = tone_map_rgb(lin * exposure, mode=tone_map,
                                   exposure=tone_exposure)
                out[mask_b] = _col.encode_output(lin, 1.0, highlights=False)
            else:
                lin = tone_map_rgb(lin * float(scale) / 255.0, mode=tone_map,
                                   exposure=tone_exposure)
                out[mask_b] = np.clip(np.round(lin * 255.0), 0, 255).astype(np.uint8)
            if background is not None and (~mask_b).any():
                out[~mask_b] = np.asarray(background, dtype=np.uint8)
            rgb[y0 * W:y1 * W] = out
        else:
            if background is not None:
                rgb[y0 * W:y1 * W] = np.asarray(background, dtype=np.uint8)
        coverage[y0:y1] = mask_b.reshape(y1 - y0, W)
        domg[y0:y1] = dom_b.reshape(y1 - y0, W)
        mask = coverage.reshape(-1)

    rgb = rgb.reshape(H, W, 3)
    if (gamma != 1.0 or contrast != 1.0 or saturation != 1.0
            or brightness != 0.0):
        rgb = adjust_rgb(rgb, gamma=gamma, contrast=contrast,
                         saturation=saturation, brightness=brightness)
    if denoise and denoise > 0:
        rgb = denoise_rgb(rgb, amount=denoise, passes=denoise_passes)
    if sharpen and sharpen > 0:
        rgb = _unsharp_rgb(rgb, sharpen)
    seam = _pano_seam_metric(rgb, domg)
    report = {
        "width": W,
        "height": H,
        "tiled": bool(use_tiles),
        "tile_rows": (int(tile_rows) if tile_rows is not None
                      else (256 if use_tiles else H)),
        "photos_used": nP,
        "coverage": float(mask.mean()),
        "coloured_pixels": int(mask.sum()),
        "uncovered_pixels": int((~mask).sum()),
        "solve_gains": bool(solve_gains),
        "depth_parallax": bool(depth_grid is not None),
        "lens_distortion": bool(apply_distortion),
        "gain_overlap_observations": int(n_obs),
        "hdr": bool(hdr),
        "mirror_u": bool(mirror_u),
        "rotated": rotation is not None,
        "feather": float(feather),
        "blend_mode": blend_mode,
        "neutral_used": neutral_used,
        **tone_info,
        "output_encoding": _col.OUTPUT,
        "exposure": exposure,
        "scale": float(scale),
        "sharpen": float(sharpen),
        "denoise": float(denoise),
        "tone_map": {"mode": str(tone_map), "exposure": float(tone_exposure)},
        "tone": {"gamma": float(gamma), "contrast": float(contrast),
                 "saturation": float(saturation), "brightness": float(brightness)},
        "lat_range": [float(lat_min), float(lat_max)],
        "seam_metric": seam,
        "gains": np.asarray(gains).tolist(),
    }
    return rgb, coverage, report

