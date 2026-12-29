"""Point-cloud statistics, normalization and configurable filtering.

Split out of :mod:`blk360tool.core` (re-exported there for compatibility).
"""
from __future__ import annotations

import numpy as np

REQUIRED_KEYS = ("X", "Y", "Z", "I", "R", "G", "B", "row", "col")

__all__ = [
    "REQUIRED_KEYS", "normalize_points", "point_range", "find_range_clusters",
    "point_stats", "default_filter_config", "apply_duplicate_policy",
    "apply_filters", "_subset", "_voxel_radius_mask", "_grid_key",
]


def normalize_points(points: dict) -> dict:
    """Validate and coerce a point dict to the canonical dtypes."""
    missing = [k for k in REQUIRED_KEYS if k not in points]
    if missing:
        raise KeyError(f"points missing keys: {missing}")
    out = {}
    for k in ("X", "Y", "Z", "I"):
        out[k] = np.ascontiguousarray(points[k], dtype="<f4")
    for k in ("R", "G", "B"):
        out[k] = np.ascontiguousarray(points[k], dtype=np.uint8)
    for k in ("row", "col"):
        out[k] = np.ascontiguousarray(points[k], dtype=np.int64)
    n = len(out["X"])
    for k in REQUIRED_KEYS:
        if len(out[k]) != n:
            raise ValueError(f"field {k} length {len(out[k])} != {n}")
    return out


# ---------------------------------------------------------------------------
# 4. Point-cloud statistics and filters
# ---------------------------------------------------------------------------


def point_range(points: dict) -> np.ndarray:
    return np.sqrt(
        points["X"].astype(np.float64) ** 2
        + points["Y"].astype(np.float64) ** 2
        + points["Z"].astype(np.float64) ** 2
    )


def _grid_key(row, col, base):
    return row.astype(np.int64) * np.int64(base) + col.astype(np.int64)


def find_range_clusters(r: np.ndarray, gap: float = 0.5,
                        min_points: int = 1) -> list:
    """Split sorted ranges into clusters separated by gaps > `gap`."""
    if len(r) == 0:
        return []
    rs = np.sort(r)
    splits = np.nonzero(np.diff(rs) > gap)[0] + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(rs)]])
    out = []
    for s, e in zip(starts, ends):
        cnt = int(e - s)
        if cnt >= min_points:
            out.append({"min": float(rs[s]), "max": float(rs[e - 1]),
                        "count": cnt})
    out.sort(key=lambda c: c["min"])
    return out


def point_stats(points: dict, row_max: int | None = None,
                col_max: int | None = None,
                include_clusters: bool = True,
                cluster_gap: float = 0.5) -> dict:
    """Range/intensity/duplicate/grid statistics for a point cloud."""
    n = len(points["X"])
    X, Y, Z, I = points["X"], points["Y"], points["Z"], points["I"]
    row, col = points["row"], points["col"]
    R, G, B = points["R"], points["G"], points["B"]
    finite = (np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
              & np.isfinite(I) & np.isfinite(row) & np.isfinite(col))
    r = point_range(points)
    finite_r = finite & np.isfinite(r)

    if row_max is None:
        row_max = int(row.max()) if n else 0
    if col_max is None:
        col_max = int(col.max()) if n else 0

    base = int(col_max) + 1
    if n:
        key = _grid_key(row, col, base)
        uniq, counts = np.unique(key, return_counts=True)
        unique_cells = int(len(uniq))
        colliding_keys = int((counts > 1).sum())
        max_mult = int(counts.max())
        dup_points = int(n - unique_cells)
        rows_occ = int(len(np.unique(row)))
        cols_occ = int(len(np.unique(col)))
    else:
        unique_cells = colliding_keys = max_mult = dup_points = 0
        rows_occ = cols_occ = 0

    total_cells = int(row_max + 1) * int(col_max + 1)
    bounds_ok = ((row >= 0) & (row <= row_max) & (col >= 0) & (col <= col_max))

    range_buckets = {
        "lt_0.01m": int((r < 0.01).sum()),
        "0.01_3.76m": int(((r >= 0.01) & (r < 3.76)).sum()),
        "3.76_7.51m": int(((r >= 3.76) & (r < 7.51)).sum()),
        "7.51_15m": int(((r >= 7.51) & (r < 15.0)).sum()),
        "15_22m": int(((r >= 15.0) & (r < 22.0)).sum()),
        "22_50m": int(((r >= 22.0) & (r < 50.0)).sum()),
        "50_75m": int(((r >= 50.0) & (r < 75.0)).sum()),
        "ge_75m": int((r >= 75.0).sum()),
    }
    iq = [0, 0.001, 0.01, 0.05, 0.5, 0.99, 1.0]
    rq = [0, 0.001, 0.01, 0.5, 0.9, 0.99, 0.999, 1.0]
    stats = {
        "count": int(n),
        "finite_count": int(finite.sum()),
        "nonfinite_count": int((~finite).sum()),
        "range_m": {
            "min": float(r.min()) if n else None,
            "max": float(r.max()) if n else None,
            "mean": float(r.mean()) if n else None,
            "median": float(np.median(r)) if n else None,
            "quantiles": {str(q): float(v) for q, v in zip(rq, np.quantile(r, rq))} if n else {},
            "buckets": range_buckets,
            "zero_or_negative": int((r <= 0).sum()),
        },
        "intensity": {
            "min": float(I.min()) if n else None,
            "max": float(I.max()) if n else None,
            "mean": float(I.mean()) if n else None,
            "quantiles": {str(q): float(v) for q, v in zip(iq, np.quantile(I, iq))} if n else {},
            "zero": int((I == 0).sum()),
            "le_1e-6": int((I <= 1e-6).sum()),
            "lt_0.01": int((I < 0.01).sum()),
            "lt_0.05": int((I < 0.05).sum()),
            "lt_0.1": int((I < 0.1).sum()),
            "nonfinite": int((~np.isfinite(I)).sum()),
            "negative": int((I < 0).sum()),
        },
        "colour": {
            "r_min": int(R.min()) if n else None, "r_max": int(R.max()) if n else None,
            "g_min": int(G.min()) if n else None, "g_max": int(G.max()) if n else None,
            "b_min": int(B.min()) if n else None, "b_max": int(B.max()) if n else None,
            "all_black": int(((R == 0) & (G == 0) & (B == 0)).sum()),
        },
        "grid": {
            "row_min": int(row.min()) if n else None,
            "row_max": int(row.max()) if n else None,
            "col_min": int(col.min()) if n else None,
            "col_max": int(col.max()) if n else None,
            "row_max_expected": int(row_max),
            "col_max_expected": int(col_max),
            "out_of_bounds": int((~bounds_ok).sum()),
            "total_cells": total_cells,
            "occupied_cells": unique_cells,
            "empty_cells": int(total_cells - unique_cells),
            "occupancy": float(unique_cells / total_cells) if total_cells else None,
            "rows_occupied": rows_occ,
            "cols_occupied": cols_occ,
            "rows_total": int(row_max + 1),
            "cols_total": int(col_max + 1),
        },
        "duplicates": {
            "unique_cells": unique_cells,
            "duplicate_points": dup_points,
            "colliding_cells": colliding_keys,
            "max_multiplicity": max_mult,
            "duplicate_fraction": float(dup_points / n) if n else None,
        },
    }
    if include_clusters:
        clusters = find_range_clusters(r[finite_r], gap=cluster_gap)
        stats["range_clusters"] = {
            "gap": cluster_gap,
            "cluster_count": len(clusters),
            "clusters": clusters[:50],
            "total_clusters": len(clusters),
        }
    return stats


def default_filter_config(**overrides) -> dict:
    cfg = {
        "require_finite": True,
        "row_bounds": None,          # (min,max) inclusive
        "col_bounds": None,
        "range_min": None,           # metres, keep r >= range_min
        "range_max": None,           # metres, keep r <= range_max
        "intensity_min": None,       # keep I >= intensity_min
        "intensity_max": None,       # keep I <= intensity_max
        "drop_zero_intensity": False,
        "far_cluster_gap": None,     # reject range clusters beyond gap from main
        "far_cluster_min_points": 1,
        "range_mad_k": None,         # robust range outlier rejection
        "voxel_radius": None,        # radius outlier removal (metres)
        "voxel_min_neighbors": 2,
        "duplicate_policy": "none",  # none|first|last|mean|drop_all
    }
    cfg.update(overrides)
    return cfg


def _subset(points: dict, mask: np.ndarray) -> dict:
    return {k: points[k][mask] for k in REQUIRED_KEYS}


def _voxel_radius_mask(X, Y, Z, radius: float, min_neighbors: int):
    """Approximate radius outlier removal via a voxel grid.

    Points are binned into voxels of side `radius`; the neighbour count of
    a point is the total number of points in its 3x3x3 voxel
    neighbourhood.  Keep points with count >= min_neighbors.
    """
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=bool)
    xyz = np.stack([X, Y, Z], axis=1).astype(np.float64)
    mins = xyz.min(axis=0)
    ijk = np.floor((xyz - mins) / radius).astype(np.int64)
    maxc = ijk.max(axis=0)
    B = int(maxc.max()) + 3
    if B ** 3 >= (1 << 62):
        raise ValueError("voxel grid too large for int64 encoding; use larger radius")
    keys = (ijk[:, 0] * B + ijk[:, 1]) * B + ijk[:, 2]
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    neigh = np.zeros(len(uk), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = dx * B * B + dy * B + dz
                nk = uk + off
                pos = np.searchsorted(uk, nk)
                valid = pos < len(uk)
                posc = np.where(valid, pos, 0)
                match = valid & (uk[posc] == nk)
                if match.any():
                    neigh[match] += cnt[posc[match]]
    per_point = neigh[inv]
    return per_point >= min_neighbors


def apply_duplicate_policy(points: dict, policy: str,
                           col_max: int | None = None):
    """Apply duplicate (row,col) handling; returns (new_points, report)."""
    n = len(points["X"])
    if policy in (None, "none", "keep") or n == 0:
        return points, {"policy": policy or "none", "removed": 0,
                        "before": n, "after": n}
    row, col = points["row"], points["col"]
    base = int(col_max if col_max is not None else (col.max() if n else 0)) + 1
    key = _grid_key(row, col, base)
    # np.unique returns sorted unique keys and first-occurrence indices.
    uk, first_idx, inv, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True)
    if policy == "first":
        order = np.sort(first_idx)
        mask = np.zeros(n, dtype=bool)
        mask[order] = True
        out = _subset(points, mask)
        removed = n - len(out["X"])
    elif policy == "last":
        # last occurrence: reverse, take first, map back
        rev_first = np.unique(key[::-1], return_index=True)[1]
        idx = n - 1 - rev_first
        order = np.sort(idx)
        mask = np.zeros(n, dtype=bool)
        mask[order] = True
        out = _subset(points, mask)
        removed = n - len(out["X"])
    elif policy == "drop_all":
        keep_cell = counts == 1
        mask = keep_cell[inv]
        out = _subset(points, mask)
        removed = n - len(out["X"])
    elif policy == "mean":
        # Preserve order of first occurrence of each unique key.
        order = np.argsort(first_idx)
        uk_sorted = uk[order]
        # counts/inv are keyed by uk order; map point -> position in order
        rank = np.empty(len(uk), dtype=np.int64)
        rank[order] = np.arange(len(uk))
        # Accumulate means in sorted-by-first-occurrence order.
        n_u = len(uk)
        out = {}
        for k in ("X", "Y", "Z", "I"):
            s = np.bincount(inv, weights=points[k].astype(np.float64), minlength=n_u)
            out[k] = (s / counts)[order].astype("<f4")
        for k in ("R", "G", "B"):
            s = np.bincount(inv, weights=points[k].astype(np.float64), minlength=n_u)
            out[k] = np.clip(np.rint(s / counts), 0, 255).astype(np.uint8)[order]
        out["row"] = (uk_sorted // base).astype(np.int64)
        out["col"] = (uk_sorted % base).astype(np.int64)
        out = normalize_points(out)
        removed = n - len(out["X"])
    else:
        raise ValueError(f"unknown duplicate_policy: {policy!r}")
    return out, {"policy": policy, "removed": int(removed),
                 "before": int(n), "after": int(len(out["X"]))}


def apply_filters(points: dict, config: dict | None = None,
                  compute_stats: bool = False) -> tuple:
    """Apply configurable filters to a point cloud.

    Returns (filtered_points, report).  Every stage records input/output
    counts and removed points.  Stages run in a fixed order:
    validity/bounds -> range -> intensity -> far clusters -> range MAD ->
    voxel radius outlier -> duplicate policy.
    """
    cfg = default_filter_config()
    if config:
        cfg.update(config)
    pts = normalize_points(points)
    n0 = len(pts["X"])
    report = {"config": dict(cfg), "stages": [], "input_count": int(n0)}
    if compute_stats:
        report["stats_before"] = point_stats(pts)

    def stage(name, mask, detail=None):
        nonlocal pts
        before = len(pts["X"])
        mask = np.asarray(mask, dtype=bool)
        pts = _subset(pts, mask)
        after = len(pts["X"])
        rec = {"stage": name, "before": int(before), "after": int(after),
               "removed": int(before - after)}
        if detail:
            rec.update(detail)
        report["stages"].append(rec)

    # 1. finite + optional grid bounds
    X, Y, Z, I = pts["X"], pts["Y"], pts["Z"], pts["I"]
    mask = np.ones(len(X), dtype=bool)
    if cfg["require_finite"]:
        mask &= (np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
                 & np.isfinite(I) & np.isfinite(pts["row"]) & np.isfinite(pts["col"]))
    if cfg["row_bounds"] is not None:
        lo, hi = cfg["row_bounds"]
        mask &= (pts["row"] >= lo) & (pts["row"] <= hi)
    if cfg["col_bounds"] is not None:
        lo, hi = cfg["col_bounds"]
        mask &= (pts["col"] >= lo) & (pts["col"] <= hi)
    stage("finite_and_bounds", mask)

    # 2. range
    if len(pts["X"]):
        r = point_range(pts)
        mask = np.ones(len(r), dtype=bool)
        detail = {}
        if cfg["range_min"] is not None:
            mask &= r >= float(cfg["range_min"])
            detail["range_min"] = cfg["range_min"]
        if cfg["range_max"] is not None:
            mask &= r <= float(cfg["range_max"])
            detail["range_max"] = cfg["range_max"]
        if cfg["range_min"] is not None or cfg["range_max"] is not None:
            stage("range", mask, detail)

    # 3. intensity
    if len(pts["X"]):
        I = pts["I"]
        mask = np.ones(len(I), dtype=bool)
        detail = {}
        if cfg["intensity_min"] is not None:
            mask &= I >= float(cfg["intensity_min"])
            detail["intensity_min"] = cfg["intensity_min"]
        if cfg["intensity_max"] is not None:
            mask &= I <= float(cfg["intensity_max"])
            detail["intensity_max"] = cfg["intensity_max"]
        if cfg["drop_zero_intensity"]:
            mask &= I != 0
            detail["drop_zero_intensity"] = True
        if detail:
            stage("intensity", mask, detail)

    # 4. far range-cluster rejection
    if cfg["far_cluster_gap"] is not None and len(pts["X"]):
        r = point_range(pts)
        rs = np.sort(r)
        gap = float(cfg["far_cluster_gap"])
        splits = np.nonzero(np.diff(rs) > gap)[0] + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(rs)]])
        # Determine segment id for every point without sorting indices:
        # use searchsorted on cluster lower edges (rs[starts]).
        lower = rs[starts]
        upper = rs[ends - 1]
        counts = ends - starts
        # main = cluster containing the median range (largest tie-break)
        med = float(np.median(r))
        main_candidates = np.nonzero((lower <= med) & (med <= upper))[0]
        if len(main_candidates):
            main = int(main_candidates[0])
        else:
            main = int(np.argmax(counts))
        seg_id = np.searchsorted(lower, r, side="right") - 1
        seg_id = np.clip(seg_id, 0, len(lower) - 1)
        keep = seg_id == main
        clusters = [
            {"min": float(lower[i]), "max": float(upper[i]),
             "count": int(counts[i]), "is_main": i == main}
            for i in range(len(lower)) if counts[i] >= cfg["far_cluster_min_points"]
        ]
        stage("far_clusters", keep, {
            "gap": gap, "main_cluster": {"min": float(lower[main]),
                                         "max": float(upper[main]),
                                         "count": int(counts[main])},
            "clusters": clusters[:50], "total_clusters": len(lower),
        })

    # 5. robust range MAD outlier
    if cfg["range_mad_k"] is not None and len(pts["X"]):
        r = point_range(pts)
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med)))
        k = float(cfg["range_mad_k"])
        if mad > 0:
            keep = np.abs(r - med) <= k * 1.4826 * mad
        else:
            keep = np.ones(len(r), dtype=bool)
        stage("range_mad", keep, {"k": k, "median": med, "mad": mad})

    # 6. voxel radius outlier removal
    if cfg["voxel_radius"] is not None and len(pts["X"]):
        keep = _voxel_radius_mask(pts["X"], pts["Y"], pts["Z"],
                                  float(cfg["voxel_radius"]),
                                  int(cfg["voxel_min_neighbors"]))
        stage("voxel_radius", keep, {
            "radius": float(cfg["voxel_radius"]),
            "min_neighbors": int(cfg["voxel_min_neighbors"]),
        })

    # 7. duplicates
    if cfg["duplicate_policy"] not in (None, "none", "keep"):
        before = len(pts["X"])
        pts, drep = apply_duplicate_policy(pts, cfg["duplicate_policy"])
        report["stages"].append({
            "stage": "duplicates", "before": int(before),
            "after": int(len(pts["X"])),
            "removed": int(before - len(pts["X"])),
            **drep,
        })

    report["output_count"] = int(len(pts["X"]))
    report["removed_total"] = int(n0 - len(pts["X"]))
    if compute_stats:
        report["stats_after"] = point_stats(pts)
    return pts, report


