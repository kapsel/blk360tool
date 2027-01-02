"""High-level raw capture pipeline: decode, filter, colour, metadata, export."""
from __future__ import annotations

import os
import re
import sys
import time

import numpy as np

from . import core
from . import colour as acl


FILTER_PRESETS = {
    "none": {},
    "clean": {
        "range_min": 0.01,
        "drop_zero_intensity": True,
        "far_cluster_gap": 0.5,
        "duplicate_policy": "first",
    },
    "strict": {
        "range_min": 0.1,
        "range_max": 30.0,
        "drop_zero_intensity": True,
        "far_cluster_gap": 0.5,
        "range_mad_k": 6.0,
        "voxel_radius": 0.01,
        "voxel_min_neighbors": 2,
        "duplicate_policy": "first",
    },
    "range": {
        "range_min": 0.6,
        "range_max": 60.0,
    },
    "target-like": {
        "range_min": 0.6,
        "drop_zero_intensity": True,
        "duplicate_policy": "none",
    },
}


def filter_preset_config(name, **overrides):
    """Return a filter config for a named preset (range/clean/strict/target-like)."""
    if name is None:
        cfg = core.default_filter_config()
    elif name in FILTER_PRESETS:
        cfg = core.default_filter_config(**FILTER_PRESETS[name])
    else:
        raise ValueError(f"unknown filter preset {name!r}; "
                         f"choose from {sorted(FILTER_PRESETS)}")
    if name == "target-like":
        cfg.update(overrides)
        return cfg
    cfg.update(overrides)
    return cfg


def _apply_target_like_heuristic(points, *, range_roughness=0.15,
                             intensity_roughness=0.5,
                             gap_neighbor_fraction=0.25,
                             invalid_s_cells=None):
    """Approximate target-style edge/roughness mask (optional, not exact).

    The target E57 has an additional export-side filter not encoded in raw
    fields.  This surrogate removes grid cells in a 3x3 neighbourhood that

    * have a large range spread (> ``range_roughness`` m) or intensity spread
      (> ``intensity_roughness``, normalised 0..1),
    * sit at the edge of raw validity gaps (valid-neighbour fraction below
      ``gap_neighbor_fraction``), or
    * are adjacent to two or more raw invalid-state (S=255) cells, when the
      caller supplies ``invalid_s_cells`` (from raw decoding).

    On scan 1771 the S=255 pocket rule alone predicts holes with ~99.9%
    precision (31k/31k), and the roughness/gap rule raises hole recall; it
    remains an approximate surrogate, not an exact replay.  Standard raw
    decoding keeps the exact raw validity rule.
    """
    pts = core.normalize_points(points)
    n = len(pts["X"])
    if n == 0:
        return pts, {"removed": 0, "before": 0, "after": 0,
                     "invalid_state_used": False}
    row = pts["row"].astype(np.int64)
    col = pts["col"].astype(np.int64)
    r0, c0 = int(row.min()), int(col.min())
    r1, c1 = int(row.max()), int(col.max())
    H = r1 - r0 + 3
    W = c1 - c0 + 3
    if H * W > 500_000_000:
        raise ValueError("target-like grid too large")
    rr = row - r0 + 1
    cc = col - c0 + 1
    cell = rr * W + cc
    uniq, first = np.unique(cell, return_index=True)
    R = np.full(H * W, np.nan, dtype=np.float32)
    I = np.full(H * W, np.nan, dtype=np.float32)
    rng = core.point_range(pts)
    R[uniq] = rng[first]
    I[uniq] = pts["I"][first]
    R = R.reshape(H, W)
    I = I.reshape(H, W)
    valid = np.isfinite(R)

    Rpad = np.pad(R, 1, mode="constant", constant_values=np.nan)
    Ipad = np.pad(I, 1, mode="constant", constant_values=np.nan)
    vpad = np.pad(valid.astype(np.int16), 1, mode="constant",
                  constant_values=0)
    rmin = np.full((H, W), np.inf, dtype=np.float32)
    rm = np.full((H, W), -np.inf, dtype=np.float32)
    imin = np.full((H, W), np.inf, dtype=np.float32)
    im = np.full((H, W), -np.inf, dtype=np.float32)
    nvalid = np.zeros((H, W), dtype=np.int16)
    for dr in range(3):
        for dc in range(3):
            rsh = Rpad[dr:dr + H, dc:dc + W]
            ish = Ipad[dr:dr + H, dc:dc + W]
            rmin = np.fmin(rmin, rsh)
            rm = np.fmax(rm, rsh)
            imin = np.fmin(imin, ish)
            im = np.fmax(im, ish)
            nvalid += vpad[dr:dr + H, dc:dc + W].astype(np.int16)
    rmax = np.nan_to_num(rm - rmin, nan=0.0, posinf=0.0, neginf=0.0)
    imax = np.nan_to_num(im - imin, nan=0.0, posinf=0.0, neginf=0.0)
    nfrac = nvalid.astype(np.float32) / 9.0

    removed_cell = ((rmax > float(range_roughness))
                    | (imax > float(intensity_roughness))
                    | (nfrac < float(gap_neighbor_fraction)))
    invalid_used = False
    if invalid_s_cells is not None:
        if isinstance(invalid_s_cells, dict):
            ir = np.asarray(invalid_s_cells.get("row", []), dtype=np.int64)
            ic = np.asarray(invalid_s_cells.get("col", []), dtype=np.int64)
        else:
            ir, ic = invalid_s_cells
            ir = np.asarray(ir, dtype=np.int64)
            ic = np.asarray(ic, dtype=np.int64)
        if len(ir):
            s255 = np.zeros((H, W), dtype=bool)
            ok = ((ir >= r0) & (ir <= r1) & (ic >= c0) & (ic <= c1))
            s255[ir[ok] - r0 + 1, ic[ok] - c0 + 1] = True
            spad = np.pad(s255.astype(np.int16), 1, mode="constant",
                          constant_values=0)
            n255 = np.zeros((H, W), dtype=np.int16)
            for dr in range(3):
                for dc in range(3):
                    n255 += spad[dr:dr + H, dc:dc + W].astype(np.int16)
            n255 -= s255.astype(np.int16)
            removed_cell |= (n255 >= 2)
            invalid_used = True
    keep_cell = ~removed_cell & valid
    # Keep duplicate points in an active cell.
    cell_ok = np.zeros(H * W, dtype=bool)
    cell_ok[uniq] = keep_cell.reshape(-1)[uniq]
    keep = cell_ok[cell]
    out = core._subset(pts, keep)
    return out, {"before": int(n), "after": int(keep.sum()),
                 "removed": int(n - keep.sum()),
                 "range_roughness": float(range_roughness),
                 "intensity_roughness": float(intensity_roughness),
                 "gap_neighbor_fraction": float(gap_neighbor_fraction),
                 "invalid_state_used": bool(invalid_used)}


def apply_target_like_filter(points, *, range_roughness=0.15,
                             intensity_roughness=0.5,
                             gap_neighbor_fraction=0.25,
                             invalid_s_cells=None, model=None, threshold=None,
                             payloads=None, encoder=None,
                             return_scores=False):
    """Approximate target-side hole/edge filter (optional, not exact).

    Uses the bundled NumPy MLP surrogate in
    :mod:`blk360tool.target_filter`.  When raw ``payloads`` and ``encoder``
    are supplied (or ``raw_grid_features`` via the model API) the accurate
    ``full`` model uses raw state-grid pocket features; otherwise the
    point-cloud-only ``pointonly`` fallback is used.  The legacy
    ``invalid_s_cells`` pocket heuristic is kept for callers that supply only
    a sparse invalid-state cell list.

    Returns ``(filtered_points, report)`` with ``approximate=True`` and
    legacy ``before``/``after``/``removed`` counts alongside the model report.
    """
    pts = core.normalize_points(points)
    n = len(pts["X"])
    if invalid_s_cells is not None and payloads is None and encoder is None:
        return _apply_target_like_heuristic(
            pts, range_roughness=range_roughness,
            intensity_roughness=intensity_roughness,
            gap_neighbor_fraction=gap_neighbor_fraction,
            invalid_s_cells=invalid_s_cells)
    from .target_filter import apply_target_filter
    res = apply_target_filter(
        pts, model=model, threshold=threshold,
        payloads=payloads, encoder=encoder, return_scores=return_scores)
    if return_scores:
        out, report, scores = res
    else:
        out, report = res
        scores = None
    report = dict(report)
    report.setdefault("before", int(n))
    report.setdefault("after", int(len(out["X"])))
    report.setdefault("removed", int(n - len(out["X"])))
    report["invalid_state_used"] = bool(
        report.get("used_raw_state_features", False))
    if return_scores:
        return out, report, scores
    return out, report


def apply_filter_preset(points, preset=None, config=None,
                        invalid_s_cells=None, payloads=None, encoder=None,
                        target_threshold=None, target_score_out=None,
                        **overrides):
    """Apply a preset/config filter; returns (filtered_points, report)."""
    cfg = filter_preset_config(preset, **overrides)
    if config:
        cfg.update(config)
    rep = {"preset": preset, "config": dict(cfg)}
    pts = core.normalize_points(points)
    n0 = len(pts["X"])
    if preset == "target-like":
        want_scores = target_score_out is not None
        if want_scores:
            pts_in = pts
            pts, trep, scores = apply_target_like_filter(
                pts_in, invalid_s_cells=invalid_s_cells,
                payloads=payloads, encoder=encoder,
                threshold=target_threshold, return_scores=True)
            import numpy as _np
            row = _np.asarray(pts_in["row"], dtype=_np.int64)
            col = _np.asarray(pts_in["col"], dtype=_np.int64)
            cell = row * 5400 + col
            u, idx = _np.unique(cell, return_index=True)
            uri, uci = _np.divmod(u, 5400)
            _np.savez_compressed(target_score_out, row=uri, col=uci,
                                 score=scores[idx].astype(_np.float32))
            trep = dict(trep)
            trep["score_out"] = target_score_out
        else:
            pts, trep = apply_target_like_filter(
                pts, invalid_s_cells=invalid_s_cells,
                payloads=payloads, encoder=encoder,
                threshold=target_threshold)
        rep["target_like"] = trep
    pts, frep = core.apply_filters(pts, cfg)
    rep.update(frep)
    rep["preset"] = preset
    rep["input_count"] = int(n0)
    rep["output_count"] = int(len(pts["X"]))
    rep["removed_total"] = int(n0 - len(pts["X"]))
    return pts, rep


def find_target_e57(seq, scan, target_dir="target"):
    """Return matching target E57 path for (seq, scan) if present."""
    if seq is None or scan is None:
        return None
    p = os.path.join(target_dir, f"blk360_seq{int(seq):03d}_scan{int(scan)}.e57")
    return p if os.path.exists(p) else None


def auto_fit_calibration(raw_dir, seq=None, scan=None, target_dir="target",
                         allow_metadata=True, refine=False, scan_index=None):
    """Fit scan calibration to a target E57 if available, else compute it.

    Without a target the calibration comes from the capture itself, see
    :mod:`blk360tool.scanner_calibration`.  Only when the capture lacks the
    stored constants is it estimated with the older metadata model, which was
    fitted to one scanner.

    Returns a calibration dict (``range_a``, ``range_b``, ``beta_c0``,
    ``delta_beta``, residual/method info) or None if neither raw capture nor
    metadata can be found.
    """
    items = [d for d in acl.inventory_raw(raw_dir)
             if d.get("kind") == "scan"
             and (seq is None or d.get("sequence") == int(seq))]
    if scan is None:
        if not items:
            return None
        scan = int(items[0]["entry_id"])
        if seq is None:
            seq = items[0].get("sequence")
    bin_path = os.path.join(raw_dir, f"dataentry_{scan}.bin")
    if not os.path.exists(bin_path):
        return None
    target = find_target_e57(seq, scan, target_dir) if seq is not None else None
    from .scanner_calibration import CALIBRATION_VERSION, calibrate_scan
    # Cache calibration per scan in cache dir (keyed by source mtime/size and
    # whether an exact target fit was available).
    import hashlib, json, tempfile
    cache_dir = os.environ.get(
        "BLK360TOOL_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), "blk360tool-cache"))
    try:
        bin_stat = os.stat(bin_path)
        tgt_part = ""
        if target is not None:
            ts = os.stat(target)
            tgt_part = f"|{target}|{ts.st_size}|{ts.st_mtime_ns}"
        sig = (f"{os.path.abspath(bin_path)}|{bin_stat.st_size}|"
               f"{bin_stat.st_mtime_ns}{tgt_part}|refine={bool(refine)}|"
               f"scan_index={scan_index}|v3|{CALIBRATION_VERSION}")
        key = hashlib.sha256(sig.encode()).hexdigest()[:16]
        cache_path = os.path.join(cache_dir, f"calibration_{key}.json")
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get("signature") == sig:
                fit = cached.get("fit")
                if isinstance(fit, dict):
                    fit["bin"] = bin_path
                    if target is not None:
                        fit["target"] = target
                    fit["cached"] = True
                    return fit
    except OSError:
        cache_path = None
        sig = None
    if target is not None:
        fit = fit_calibration_from_files(
            bin_path, target_path=target, scan_index=scan_index,
            refine=refine)
        if fit.get("method") != "target_refined":
            fit["method"] = "target_fit"
        fit.setdefault("confidence", 1.0)
        fit.setdefault("residual_estimate", fit.get("range_residual_rms_m"))
        fit["target"] = target
        fit["bin"] = bin_path
    elif allow_metadata:
        try:
            fit, notes = calibrate_scan(bin_path, raw_dir=raw_dir, seq=seq)
            if fit["method"] == "legacy_constants":
                from .auto_calibration import calibrate_from_raw_metadata
                fit = calibrate_from_raw_metadata(bin_path, raw_dir=raw_dir,
                                                  seq=seq, scan=scan)
                fit["method"] = "raw_metadata"
            if notes:
                fit["warnings"] = notes
            fit["bin"] = bin_path
        except Exception:
            return None
    else:
        return None
    if cache_path is not None and sig is not None:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"signature": sig, "fit": fit}, f, indent=2,
                          default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        except OSError:
            pass
    return fit


def _choose_target_scan_index(target_path, scan_id=None):
    """Pick a data3D scan index from a possibly multi-scan target E57."""
    try:
        scans = core.list_scans(target_path)
    except Exception:
        return 0
    if not scans:
        return 0
    if scan_id is not None:
        sid = str(scan_id)
        for sc in scans:
            name = str(sc.get("name") or "")
            if name == sid or f"scan{sid}" in name or f"_{sid}" in name:
                return int(sc.get("index", 0))
    return int(scans[0].get("index", 0))


def fit_calibration_from_files(bin_path, target_path=None, target_points=None,
                               *, scan_index=None, refine=False,
                               scan_id=None, refine_max_iter=3):
    """Fit (optionally refine) per-scan raw range/elevation calibration.

    Supports multi-scan target E57 files via ``scan_index``; when omitted and
    the target has multiple scans, the scan whose name mentions the raw scan
    id (parsed from ``dataentry_<id>.bin``) is selected, else scan 0.
    With ``refine=True`` the fit is passed through
    :func:`blk360tool.raw.refine_scan_calibration` which iteratively re-decodes,
    rejects range outliers and jointly refines range_a/range_b/beta_c0.
    """
    from .raw import (type9_payloads, encoder_entries,
                      fit_scan_calibration, refine_scan_calibration,
                      scan_grid)
    if target_points is None:
        if target_path is None:
            raise ValueError("provide target_path or target_points")
        if scan_index is None:
            m = re.search(r"dataentry_(\d+)", os.path.basename(str(bin_path)))
            sid = scan_id if scan_id is not None else (m.group(1) if m else None)
            scan_index = _choose_target_scan_index(target_path, sid)
        target_points = core.read_points(target_path, scan_index=int(scan_index))
    pays = type9_payloads(bin_path)
    enc = encoder_entries(bin_path)
    grid = scan_grid(os.path.splitext(bin_path)[0] + ".proto")
    # Start from the scan's own calibration: it decides which cells are in
    # the field of view and stands in for groups the target does not cover.
    from .scanner_calibration import default_calibration, find_sequence_proto
    base, _ = default_calibration(
        bin_path, pays, enc, grid,
        sequence_proto=find_sequence_proto(bin_path),
        geometry="single_offset")
    start = {"base_range_b": base["range_b"], "base_beta_c0": base["beta_c0"]}
    if refine:
        fit = refine_scan_calibration(
            pays, enc, target_points, max_iter=refine_max_iter, **start,
            r_grid=grid["rows"], c_grid=grid["cols"], step=grid["step"])
    else:
        fit = fit_scan_calibration(
            pays, enc, target_points, r_grid=grid["rows"],
            c_grid=grid["cols"], step=grid["step"], **start)
    if scan_index is not None:
        fit["target_scan_index"] = int(scan_index)
    if target_path is not None:
        fit["target"] = target_path
    return fit


def fit_calibration_multiscan(pairs, *, refine=True, scan_id=None):
    """Fit/refine calibration for multiple raw/target scan pairs and aggregate.

    ``pairs`` is an iterable of ``(bin_path, target_path)`` tuples,
    ``(bin_path, target_path, scan_index)`` tuples, or dicts with keys
    ``bin``/``bin_path``, ``target``/``target_path`` and optional
    ``scan_index``.  Returns a calibration bundle with per-scan entries and
    aggregate statistics (mean/std of range_b, delta_beta, range_a and
    residual RMS) suitable for JSON export.
    """
    entries = []
    for item in pairs:
        if isinstance(item, dict):
            bin_path = item.get("bin") or item.get("bin_path")
            target_path = item.get("target") or item.get("target_path")
            scan_index = item.get("scan_index")
        else:
            item = tuple(item)
            if len(item) == 2:
                bin_path, target_path = item
                scan_index = None
            elif len(item) >= 3:
                bin_path, target_path, scan_index = item[:3]
            else:
                raise ValueError(f"bad calibration pair: {item!r}")
        if not bin_path or not target_path:
            raise ValueError("each pair needs bin_path and target_path")
        fit = fit_calibration_from_files(
            bin_path, target_path=target_path,
            scan_index=scan_index, refine=refine, scan_id=scan_id)
        entry = {
            "bin": str(bin_path),
            "target": str(target_path),
            "scan_index": fit.get("target_scan_index"),
            **fit,
        }
        entries.append(entry)
    if not entries:
        raise ValueError("fit_calibration_multiscan needs at least one pair")
    rb = np.asarray([e["range_b"] for e in entries], dtype=np.float64)
    db = np.asarray([e.get("delta_beta", 0.0) for e in entries],
                    dtype=np.float64)
    ra = np.asarray([e.get("range_a", 0.0) for e in entries],
                    dtype=np.float64)
    rr = np.asarray([e.get("range_residual_rms_m", 0.0) for e in entries],
                    dtype=np.float64)
    br = np.asarray([e.get("beta_residual_rms_rad", 0.0) for e in entries],
                    dtype=np.float64)
    return {
        "method": "target_fit_multiscan_refined" if refine else "target_fit_multiscan",
        "count": len(entries),
        "scans": entries,
        "range_a_mean": float(ra.mean()),
        "range_a_std": float(ra.std()),
        "range_b_mean": rb.mean(axis=0).tolist(),
        "range_b_std": rb.std(axis=0).tolist(),
        "delta_beta_mean": float(db.mean()),
        "delta_beta_std": float(db.std()),
        "range_residual_rms_m_mean": float(rr.mean()),
        "range_residual_rms_m_max": float(rr.max()),
        "beta_residual_rms_rad_mean": float(br.mean()),
    }


def _guess_scan_meta(bin_path):
    proto = os.path.splitext(bin_path)[0] + ".proto"
    if os.path.exists(proto):
        meta = core.parse_dataentry_proto(proto)
        return meta.get("seq"), meta.get("scan") or meta.get("entry_id")
    return None, None


def _sequence_items(raw_dir, seq, items=None):
    if items is None:
        items = acl.inventory_raw(raw_dir)
    return [d for d in items if d.get("sequence") == int(seq)]


def thermal_point_colours(xyz, seq, raw_dir, *, items=None):
    """Colour (N,3) scanner-frame points from the sequence's thermal frames.

    Returns ``(rgb uint8 (N,3), info dict)``; unseen points get
    :data:`blk360tool.colour.NO_IR_RGB`.
    """
    seq_proto = acl.parse_datasequence_proto(
        os.path.join(raw_dir, f"datasequence_{int(seq)}.proto"))
    entries = [d for d in _sequence_items(raw_dir, seq, items)
               if d.get("kind") == "thermal" and d.get("photo")]
    rng_info = {}
    rgb, seen = acl.thermal_colours(xyz, seq_proto, entries, raw_dir, info=rng_info)
    info = {
        "mode": "thermal", "frames": len(entries),
        "coloured": int(seen.sum()),
        "points_total": int(len(xyz)),
        "raw_low": rng_info.get("raw_low", acl.THERMAL_RAW_LOW),
        "raw_high": rng_info.get("raw_high", acl.THERMAL_RAW_HIGH),
        "no_ir_colour": list(acl.NO_IR_RGB),
    }
    # the emissivity the thermal camera was set to, as stored with the frames
    emis = [d["photo"].get("scene_emissivity") for d in entries]
    emis = [e for e in emis if e is not None]
    if emis:
        info["scene_emissivity"] = float(np.median(emis))
    return rgb, info


def photo_point_colours(xyz, seq, raw_dir, *, items=None, hdr=False,
                        solve_gains=False, auto_neutral=False,
                        apply_distortion=True, occlusion=False,
                        occlusion_tol=0.08, blend=True, coverage=None):
    """Colour (N,3) scanner-frame points from the sequence's RGB photos.

    ``blend=False`` takes each point's colour from its single best photo
    instead of blending overlapping photos.  If ``coverage`` is a list, the
    bool mask of points seen by at least one photo is appended to it.
    Returns ``(rgb uint8 (N,3), info dict)``; unseen points are black.
    """
    seq_proto = acl.parse_datasequence_proto(
        os.path.join(raw_dir, f"datasequence_{int(seq)}.proto"))
    photos = [d for d in _sequence_items(raw_dir, seq, items)
              if d["kind"] == "photo" and d.get("photo")
              and d["photo"].get("cam_id") in (1, 2, 3)]
    cinfo = {}
    rgb, coloured, gains, metas, seam, dom = acl.recolour_scan(
        xyz, seq_proto, photos, raw_dir, hdr=hdr,
        solve_gains=solve_gains,
        neutral="auto" if auto_neutral else None,
        apply_distortion=apply_distortion, info=cinfo,
        occlusion=occlusion, occlusion_tol=occlusion_tol, blend=blend)
    if coverage is not None:
        coverage.append(coloured)
    visible = (np.bincount(dom[dom >= 0], minlength=len(metas))
               if len(dom) else np.zeros(len(metas), dtype=np.int64))
    positions = []
    for i, meta in enumerate(metas):
        positions.append({
            "cam_id": int(meta.get("cam_id", 0)),
            "azimuth": float(meta.get("azimuth", 0.0)),
            "gain": (np.asarray(gains[i]).tolist()
                     if i < len(gains) else [1.0, 1.0, 1.0]),
            "white_balance_r": float(meta.get("white_balance_r", 1.0)),
            "white_balance_b": float(meta.get("white_balance_b", 1.0)),
            "visible_points": int(visible[i]) if i < len(visible) else 0,
        })
    info = {
        "mode": "rgb", "photos": len(metas),
        "coloured": int(coloured.sum()),
        "points_total": int(len(xyz)),
        "seam_metric": seam,
        "gains": np.asarray(gains).tolist(),
        "positions": positions,
        "neutral_used": cinfo.get("neutral_used", [1.0, 1.0, 1.0]),
        "neutral_grey_cluster_share": cinfo.get("neutral_grey_cluster_share", 0.0),
        "neutral_strength": cinfo.get("neutral_strength", 0.0),
        "neutral_fallback": cinfo.get("neutral_fallback", 0.0),
        "scan_brightness_scale": cinfo.get("exposure", 1.0),
        "output_encoding": acl.OUTPUT,
        "photo_pairs": int(len(positions)),
        "occlusion": bool(occlusion),
        "blend": bool(blend),
    }
    return rgb, info


def convert_raw_capture(bin_path, *, seq=None, scan=None, raw_dir=None,
                        filters=None, preset=None, colour=False, thermal=False,
                        hdr=False, solve_gains=False, calibration=None,
                        fit_to=None, drop_isolated=False, progress=False,
                        auto_neutral=False, apply_distortion=True,
                        occlusion=False, occlusion_tol=0.08,
                        photometric_profile=None, tune_to_target=None,
                        grade=None, geometry=None, check_alignment=True,
                        correct_alignment=False, range_smoothing=False,
                        signal_ranges=None):
    """Decode/filter/colour a raw dataentry bin -> (points, report).

    What is missing from ``calibration`` is computed from the capture itself.
    ``geometry`` is ``"mirror_model"`` (the default) or ``"single_offset"``;
    see :mod:`blk360tool.scanner_calibration`.

    ``check_alignment`` compares the two halves of the scan where they
    overlap and warns when they do not match; the points stay as they are.
    ``correct_alignment`` also estimates the mirror tilt behind such a
    mismatch and removes it, if it is well determined and the photos do not
    contradict it.  See :mod:`blk360tool.scan_alignment`; the result is in
    ``report["alignment"]``.

    ``range_smoothing`` averages each range with similar neighbours (off by
    default).  ``signal_ranges`` makes the range offset follow the signal
    strength; None means together with the smoothing, where the capture allows
    it.  Both on comes close to one kind of reference export, see
    :mod:`blk360tool.range_smoothing`.
    """
    t0 = time.time()
    from .raw import (type9_payloads, encoder_entries, decode_payloads,
                      scan_grid)
    if raw_dir is None:
        raw_dir = os.path.dirname(os.path.abspath(bin_path))
    gseq, gscan = _guess_scan_meta(bin_path)
    if seq is None:
        seq = gseq
    if scan is None:
        scan = gscan
    cal = dict(calibration) if calibration else {}
    if fit_to:
        fit = fit_calibration_from_files(bin_path, target_path=fit_to)
        fit.setdefault("method", "target_fit")
        cal.update(fit)
    pays = type9_payloads(bin_path)
    enc = encoder_entries(bin_path)
    prog = None
    if progress:
        def prog(i, n):
            if i == 1 or i % 100 == 0 or i == n:
                print(f"decode {i}/{n} payloads", file=sys.stderr, flush=True)
    grid = scan_grid(os.path.splitext(bin_path)[0] + ".proto")
    from .scanner_calibration import (default_calibration, find_sequence_proto,
                                      read_stored_constants)
    sequence_proto = find_sequence_proto(bin_path, raw_dir, seq)
    cal, cal_notes = default_calibration(
        bin_path, pays, enc, grid, calibration=cal, geometry=geometry,
        sequence_proto=sequence_proto)
    shift = ranges_done = None
    if range_smoothing or signal_ranges:
        from .range_smoothing import range_shifts
        if progress:
            print("smoothing ranges" if range_smoothing
                  else "correcting ranges for signal strength",
                  file=sys.stderr, flush=True)
        shift, ranges_done = range_shifts(
            pays, enc, cal, smoothing=range_smoothing, signal=signal_ranges)
        cal_notes = cal_notes + ranges_done.pop("warnings")

    def decode(with_cal):
        return decode_payloads(
            pays, enc, drop_isolated=drop_isolated,
            range_a=with_cal.get("range_a"), range_b=with_cal.get("range_b"),
            beta_c0=with_cal.get("beta_c0"), progress=prog,
            mirror_model=with_cal.get("mirror_model"), range_shift=shift,
            r_grid=grid["rows"], c_grid=grid["cols"], step=grid["step"],
        )
    alignment = None
    if check_alignment or correct_alignment:
        from .scan_alignment import decode_aligned
        stored = None
        if not cal.get("mirror_model"):
            constants = read_stored_constants(bin_path, sequence_proto)
            stored = constants and constants["mirror_model"]
        pts, alignment, notes = decode_aligned(
            decode, pays, enc, grid, cal, stored_model=stored,
            correct=correct_alignment, raw_dir=raw_dir, seq=seq)
        cal_notes = cal_notes + notes
    else:
        pts = decode(cal)
    report = {
        "bin": bin_path, "sequence": int(seq) if seq is not None else None,
        "scan": int(scan) if scan is not None else None,
        "decoded_points": int(len(pts["X"])),
        "calibration_fit": bool(fit_to or calibration),
    }
    if alignment is not None:
        report["alignment"] = alignment
    if ranges_done:
        report["ranges"] = ranges_done
    if cal:
        keys = ("method", "geometry", "range_a", "range_b", "range_b_method",
                "beta_c0", "beta_c0_method", "delta_beta",
                "range_residual_rms_m", "beta_residual_rms_rad", "n_matched",
                "residual_estimate", "beta_residual_estimate",
                "confidence", "partial", "groups_defaulted", "warnings")
        report["calibration"] = {
            k: (cal[k].tolist() if isinstance(cal.get(k), np.ndarray) else cal.get(k))
            for k in keys if k in cal
        }
        warnings = list(cal.get("warnings") or []) + cal_notes
        if cal.get("method") == "raw_metadata":
            warnings.append(
                "calibration estimated from raw metadata: range accuracy ~"
                f"{float(cal.get('residual_estimate', 0.0)) * 1000:.2f} mm RMS; "
                f"elevation delta_beta uncertain (~"
                f"{float(cal.get('beta_residual_estimate', 0.0)) * 1000:.2f} mrad RMS)")
        if cal.get("partial"):
            warnings.append(
                "calibration fit has defaulted mode/parity groups: "
                f"{cal.get('groups_defaulted')}")
        report["calibration_method"] = cal.get("method")
        if warnings:
            report.setdefault("warnings", []).extend(warnings)
    if filters or preset:
        pts, frep = apply_filter_preset(
            pts, preset=preset, config=filters,
            payloads=pays, encoder=enc)
        report["filter"] = frep
    if colour or thermal:
        if seq is None:
            raise ValueError("sequence unknown; pass seq=... for colouring")
        xyz = np.stack([pts["X"], pts["Y"], pts["Z"]], axis=1).astype(np.float64)
        if thermal:
            rgb, report["colour"] = thermal_point_colours(xyz, seq, raw_dir)
        else:
            rgb, report["colour"] = photo_point_colours(
                xyz, seq, raw_dir, hdr=hdr, solve_gains=solve_gains,
                auto_neutral=auto_neutral, apply_distortion=apply_distortion,
                occlusion=occlusion, occlusion_tol=occlusion_tol)
        if tune_to_target:
            from . import core as _core
            tpts = _core.read_points(tune_to_target)
            prof = acl.fit_photometric_profile_to_target(
                rgb, tpts, ours_row=pts["row"], ours_col=pts["col"])
            report["photometric_tuning"] = prof
            rgb = acl.apply_photometric_profile(rgb, prof)
            photometric_profile = prof
        if photometric_profile is not None:
            rgb = acl.apply_photometric_profile(rgb, photometric_profile)
            report["photometric_profile"] = {
                k: photometric_profile.get(k)
                for k in ("kind", "gamma", "exposure", "white_balance",
                          "gain", "matrix", "offset", "contrast",
                          "saturation", "brightness", "metrics")
                if k in photometric_profile
            }
        if grade:
            from .image_io import apply_colour_grade
            rgb = apply_colour_grade(rgb, **grade)
            report["colour_grade"] = {
                k: grade.get(k) for k in
                ("gamma", "contrast", "saturation", "brightness",
                 "tone_map", "tone_exposure") if k in grade}
        pts["R"] = rgb[:, 0].astype(np.uint8)
        pts["G"] = rgb[:, 1].astype(np.uint8)
        pts["B"] = rgb[:, 2].astype(np.uint8)
    report["elapsed_s"] = round(time.time() - t0, 2)
    return pts, report


def convert_raw_to_e57(bin_path, out_path, *, xml_template_path=None,
                       metadata=True, scan_name=None, description=None,
                       **kwargs):
    """One-command raw capture -> finished E57 (decode, filter, colour, write)."""
    pts, report = convert_raw_capture(bin_path, **kwargs)
    template = None
    if xml_template_path:
        template = core.clean_xml(xml_template_path)
    elif metadata:
        try:
            from .metadata import build_e57_template
            coin = report.get("colour") or {}
            ckind = coin.get("mode")
            template = build_e57_template(
                raw_dir=kwargs.get("raw_dir") or os.path.dirname(os.path.abspath(bin_path)),
                seq=report.get("sequence"), scan=report.get("scan"),
                name=scan_name,
                colour_info=coin if ckind == "rgb" else None,
                thermal_info=coin if ckind == "thermal" else None,
                points_total=int(len(pts["X"])),
            )
        except Exception as exc:
            report["metadata_warning"] = f"{type(exc).__name__}: {exc}"
            template = None
    if os.path.dirname(os.path.abspath(out_path)):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    info = core.write_points_e57(out_path, pts, xml_template_bytes=template,
                                 scan_name=scan_name, description=description)
    report["scan_name"] = scan_name
    report["output"] = out_path
    report["output_points"] = int(len(pts["X"]))
    report["write_info"] = info
    report["output_bytes"] = int(os.path.getsize(out_path))
    return report
