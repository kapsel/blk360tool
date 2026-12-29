"""Rigid point-cloud registration and merging (NumPy + stdlib only).

Includes local Kabsch/SVD rigid fitting, trimmed voxel-grid ICP, pairwise
merging, and automatic global multi-scan registration with pose-graph
optimization, spanning-tree initialization and loop-closure constraints.

Conventions
-----------
All rigid transforms use the active convention

    x' = R @ x + t          (row form: x_row' = x_row @ R.T + t)

where ``R`` is a 3x3 proper rotation (det = +1) and ``t`` is a length-3
translation.  A 4x4 homogeneous matrix has ``R`` in ``[:3, :3]`` and ``t``
in ``[:3, 3]``; :func:`make_transform` builds one and :func:`apply_transform`
applies one.

No SciPy dependency is used: Kabsch alignment is done with ``numpy.linalg.svd``
and nearest-neighbour lookup in ICP uses a sparse voxel hash grid.
"""
from __future__ import annotations

import itertools
import math
import os
from typing import Iterable, Sequence

import numpy as np

from . import core as _core

try:  # Support both ``import blk360tool.registration`` and direct module use.
    from .core import REQUIRED_KEYS, write_points_e57
except ImportError:  # pragma: no cover - only when loaded as a standalone file
    REQUIRED_KEYS = ("X", "Y", "Z", "I", "R", "G", "B", "row", "col")

    def write_points_e57(*args, **kwargs):  # pragma: no cover
        return _core.write_points_e57(*args, **kwargs)


__all__ = [
    "make_transform",
    "apply_transform",
    "transform_points",
    "fit_rigid_transform",
    "icp_register",
    "merge_point_clouds",
    "merge_point_clouds_streaming",
    "register_and_merge_e57",
    "global_register_scans",
    "merge_scans_global",
]


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------


def _is_rt_pair(obj) -> bool:
    """Return True if ``obj`` looks like an ``(R, t)`` pair."""
    if not isinstance(obj, (tuple, list)) or len(obj) != 2:
        return False
    try:
        a = np.asarray(obj[0], dtype=np.float64)
        b = np.asarray(obj[1], dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return a.shape in ((3, 3), (4, 4)) and b.shape in ((3,), (1, 3), (3, 1))


def _as_rigid(R=None, t=None):
    """Normalize R/t (or a 4x4 matrix passed as R) to (3x3 float64, (3,) float64)."""
    if t is None and _is_rt_pair(R):
        # Allow passing an (R, t) pair where R is expected.
        R, t = R
    if R is None:
        Rm = np.eye(3, dtype=np.float64)
    else:
        Ra = np.asarray(R, dtype=np.float64)
        if Ra.shape == (4, 4):
            if t is not None:
                raise ValueError("pass either a 4x4 matrix or R/t, not both")
            Rm = Ra[:3, :3].copy()
            tv = Ra[:3, 3].copy()
            return Rm, tv
        if Ra.shape != (3, 3):
            raise ValueError(f"R must be 3x3 or 4x4, got shape {Ra.shape}")
        Rm = Ra.astype(np.float64, copy=True)
    if t is None:
        tv = np.zeros(3, dtype=np.float64)
    else:
        tv = np.asarray(t, dtype=np.float64).reshape(-1)
        if tv.shape != (3,):
            raise ValueError(f"t must have 3 elements, got shape {tv.shape}")
    return Rm, tv


def make_transform(R=None, t=None) -> np.ndarray:
    """Build a 4x4 homogeneous rigid transform from ``R`` (3x3) and ``t`` (3,).

    ``R=None`` means identity; ``t=None`` means zero.  A 4x4 ``R`` with
    ``t=None`` is accepted and returned as a float64 copy.
    """
    Rm, tv = _as_rigid(R, t)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = tv
    return T


def transform_points(points_or_xyz, R=None, t=None):
    """Apply a rigid transform to a point dict or an array of XYZ coordinates.

    Parameters
    ----------
    points_or_xyz:
        * A point dict containing at least ``X``, ``Y`` and ``Z`` arrays.  A
          copy of the dict is returned; all other keys (``I``, ``R``, ``G``,
          ``B``, ``row``, ``col``, ...) are copied unchanged.  Floating XYZ
          arrays keep their dtype (e.g. float32 stays float32); integer XYZ
          is promoted to float64.
        * An array-like of shape ``(N, 3)`` (or a single ``(3,)`` point),
          returned as a float64 ndarray.
    R:
        * 3x3 rotation matrix, or
        * a 4x4 homogeneous transform (then ``t`` must be None), or
        * an ``(R, t)`` pair, or
        * None (identity rotation).
    t:
        Translation vector of length 3, or None (zero translation).

    Returns
    -------
    Transformed copy in the same container type as the input (dict or ndarray).
    """
    Rm, tv = _as_rigid(R, t)

    if isinstance(points_or_xyz, dict):
        pts = points_or_xyz
        missing = [k for k in ("X", "Y", "Z") if k not in pts]
        if missing:
            raise KeyError(f"points missing coordinate keys: {missing}")
        out = {k: np.array(v, copy=True) for k, v in pts.items()}
        length = len(out["X"])
        if len(out["Y"]) != length or len(out["Z"]) != length:
            raise ValueError("X, Y and Z must have the same length")
        xyz = np.empty((length, 3), dtype=np.float64)
        xyz[:, 0] = np.asarray(out["X"], dtype=np.float64)
        xyz[:, 1] = np.asarray(out["Y"], dtype=np.float64)
        xyz[:, 2] = np.asarray(out["Z"], dtype=np.float64)
        new_xyz = xyz @ Rm.T + tv
        for i, key in enumerate(("X", "Y", "Z")):
            orig_dtype = np.asarray(out[key]).dtype
            if np.issubdtype(orig_dtype, np.floating):
                out[key] = new_xyz[:, i].astype(orig_dtype, copy=False)
            else:
                out[key] = new_xyz[:, i].astype(np.float64, copy=False)
        return out

    arr = np.asarray(points_or_xyz, dtype=np.float64)
    if arr.shape == (3,):
        return (arr @ Rm.T + tv).astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"XYZ array must have shape (N,3) or (3,), got {arr.shape}")
    return (arr @ Rm.T + tv).astype(np.float64, copy=False)


def apply_transform(xyz, transform):
    """Apply a 4x4 homogeneous transform (or an ``(R, t)`` pair) to XYZ.

    ``xyz`` may be an ``(N, 3)`` array, a single ``(3,)`` point, or a point
    dict.  See :func:`transform_points`.
    """
    if _is_rt_pair(transform):
        R, t = transform
        return transform_points(xyz, R=R, t=t)
    T = np.asarray(transform, dtype=np.float64)
    if T.shape == (3, 3):
        return transform_points(xyz, R=T, t=None)
    if T.shape != (4, 4):
        raise ValueError(f"transform must be 4x4 or (R,t), got shape {T.shape}")
    return transform_points(xyz, R=T[:3, :3], t=T[:3, 3])


def _xyz_array(xyz) -> np.ndarray:
    """Return an (N,3) float64 view/copy from an array or point dict."""
    if isinstance(xyz, dict):
        out = np.empty((len(xyz["X"]), 3), dtype=np.float64)
        out[:, 0] = np.asarray(xyz["X"], dtype=np.float64)
        out[:, 1] = np.asarray(xyz["Y"], dtype=np.float64)
        out[:, 2] = np.asarray(xyz["Z"], dtype=np.float64)
        return out
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"XYZ array must have shape (N,3), got {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# Kabsch/SVD rigid fit
# ---------------------------------------------------------------------------


def fit_rigid_transform(source_xyz, target_xyz):
    """Fit the rigid transform mapping paired ``source`` points onto ``target``.

    Uses Kabsch/SVD to minimize ``sum ||R @ s_i + t - q_i||^2`` with a proper
    rotation (``det(R) = +1``).  Non-finite paired rows are ignored.

    Returns
    -------
    (R, t, rms):
        ``R`` is 3x3 float64, ``t`` is (3,) float64, ``rms`` is the root
        mean squared residual over the used pairs (float).
    """
    src = _xyz_array(source_xyz)
    tgt = _xyz_array(target_xyz)
    if src.shape != tgt.shape:
        raise ValueError(f"source/target shape mismatch: {src.shape} vs {tgt.shape}")
    finite = np.isfinite(src).all(axis=1) & np.isfinite(tgt).all(axis=1)
    src = src[finite]
    tgt = tgt[finite]
    if len(src) < 3:
        raise ValueError("fit_rigid_transform needs at least 3 finite point pairs")

    sc = src.mean(axis=0)
    tc = tgt.mean(axis=0)
    A = src - sc
    B = tgt - tc
    H = A.T @ B
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0:
        d = 1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = tc - R @ sc
    residual = (src @ R.T + t) - tgt
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return R.astype(np.float64), t.astype(np.float64), rms


# ---------------------------------------------------------------------------
# Voxel-grid nearest neighbour search (NumPy only)
# ---------------------------------------------------------------------------


class _VoxelGrid:
    """Sparse uniform voxel grid for approximate-bounded exact NN queries.

    A query searches the 3x3x3 block of cells around its own cell.  With a cell
    size at least as large as the expected point spacing this contains the
    exact nearest neighbour for every point within one cell size; queries with
    no target in that neighbourhood return ``inf`` (treated as outliers).
    """

    def __init__(self, points: np.ndarray, cell_size: float):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if len(self.points) == 0:
            raise ValueError("cannot build grid from empty point set")
        cell_size = float(cell_size)
        if not np.isfinite(cell_size) or cell_size <= 0:
            cell_size = 1.0
        self.cell_size = cell_size
        self.origin = self.points.min(axis=0)
        cells = np.floor((self.points - self.origin) / cell_size).astype(np.int64)
        self.dims = cells.max(axis=0) + 1
        strides = np.array(
            [self.dims[1] * self.dims[2], self.dims[2], 1], dtype=np.int64
        )
        self.strides = strides
        linear = cells @ strides
        order = np.argsort(linear, kind="stable")
        self.order = order
        self.points_sorted = self.points[order]
        sorted_keys = linear[order]
        unique_keys, starts, counts = np.unique(
            sorted_keys, return_index=True, return_counts=True
        )
        self.unique_keys = unique_keys.astype(np.int64, copy=False)
        self.starts = starts.astype(np.int64, copy=False)
        self.counts = counts.astype(np.int64, copy=False)

    def nearest(self, queries: np.ndarray):
        """Return (distances, target_indices) for Nx3 float64 queries.

        ``distances`` is ``inf`` and ``target_indices`` is ``-1`` when no
        target point lies in the surrounding 3x3x3 cell block.
        """
        q = np.ascontiguousarray(queries, dtype=np.float64)
        nq = len(q)
        best_d2 = np.full(nq, np.inf, dtype=np.float64)
        best_idx = np.full(nq, -1, dtype=np.int64)
        if nq == 0:
            return np.empty(0, dtype=np.float64), best_idx

        cells = np.floor((q - self.origin) / self.cell_size).astype(np.int64)
        dims = self.dims
        keys_all = self.unique_keys
        nkeys = len(keys_all)
        # If the grid dimensions are degenerate, cells can be outside but
        # still adjacent to an inside cell, so always check bounds per offset.

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nc0 = cells[:, 0] + dx
                    nc1 = cells[:, 1] + dy
                    nc2 = cells[:, 2] + dz
                    valid = (
                        (nc0 >= 0) & (nc0 < dims[0])
                        & (nc1 >= 0) & (nc1 < dims[1])
                        & (nc2 >= 0) & (nc2 < dims[2])
                    )
                    if not valid.any():
                        continue
                    qidx = np.nonzero(valid)[0]
                    keys = (nc0[qidx] * self.strides[0]
                            + nc1[qidx] * self.strides[1]
                            + nc2[qidx])
                    pos = np.searchsorted(keys_all, keys)
                    inrange = pos < nkeys
                    if not inrange.any():
                        continue
                    pos_in = pos[inrange]
                    found_local = keys_all[pos_in] == keys[inrange]
                    if not found_local.any():
                        continue
                    qfound = qidx[inrange][found_local]
                    cell_ids = pos_in[found_local]
                    counts = self.counts[cell_ids]
                    starts = self.starts[cell_ids]
                    total = int(counts.sum())
                    if total == 0:
                        continue
                    cum = np.cumsum(counts)
                    before = cum - counts
                    qrep = np.repeat(qfound, counts)
                    start_rep = np.repeat(starts, counts)
                    within = np.arange(total, dtype=np.int64) - np.repeat(before, counts)
                    sorted_idx = start_rep + within
                    diff = self.points_sorted[sorted_idx] - q[qrep]
                    d2 = np.einsum("ij,ij->i", diff, diff)
                    np.minimum.at(best_d2, qrep, d2)
                    # Update indices for pairs achieving the current minimum.
                    better = d2 <= best_d2[qrep]
                    if better.any():
                        # For ties, the later candidate wins; distance is equal.
                        best_idx[qrep[better]] = self.order[sorted_idx[better]]

        dist = np.sqrt(best_d2)
        return dist, best_idx


def _estimate_spacing(points: np.ndarray, seed: int = 0,
                      sample_n: int = 512) -> float:
    """Estimate median nearest-neighbour spacing from a deterministic sample.

    Uses chunked brute-force distances from up to ``sample_n`` sampled points
    to the full set (self excluded).  Falls back to a bounding-box estimate if
    the cloud has fewer than 2 distinct points.
    """
    n = len(points)
    if n < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    if n <= sample_n:
        sample_idx = np.arange(n, dtype=np.int64)
    else:
        sample_idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    sample = points[sample_idx]
    sq_norms_all = np.einsum("ij,ij->i", points, points)
    nearest = []
    chunk = 64
    for start in range(0, len(sample), chunk):
        idx = sample_idx[start:start + chunk]
        s = sample[start:start + chunk]
        # Squared distances, chunk x n
        d2 = (np.einsum("ij,ij->i", s, s)[:, None] + sq_norms_all[None, :]
              - 2.0 * (s @ points.T))
        d2 = np.maximum(d2, 0.0)
        rows = np.arange(len(idx))
        d2[rows, idx] = np.inf  # exclude self
        # Ignore exact duplicates when estimating positive spacing.
        d2[d2 <= 1e-24] = np.inf
        mins = d2.min(axis=1)
        nearest.append(mins)
    mins = np.concatenate(nearest)
    mins = mins[np.isfinite(mins)]
    if len(mins) > 0:
        spacing = float(np.sqrt(np.median(mins)))
        if spacing > 0:
            return spacing
    extent = points.max(axis=0) - points.min(axis=0)
    diag = float(np.linalg.norm(extent))
    return max(diag / max(n ** (1.0 / 3.0), 1.0), 1e-6)


def _subsample_indices(n: int, max_points: int | None, rng) -> np.ndarray:
    """Deterministic sorted subset of indices, capped at ``max_points``."""
    if max_points is not None and max_points > 0 and n > max_points:
        idx = rng.choice(n, size=int(max_points), replace=False)
        return np.sort(idx.astype(np.int64))
    return np.arange(n, dtype=np.int64)


def _rotation_angle(R: np.ndarray) -> float:
    """Geodesic angle of a 3x3 rotation matrix (radians)."""
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


# ---------------------------------------------------------------------------
# Coarse-to-fine trimmed ICP
# ---------------------------------------------------------------------------


def icp_register(source_xyz, target_xyz, *, max_points: int = 20000,
                 max_iter: int = 30, max_dist: float | None = None,
                 init_R=None, init_t=None, seed: int = 0) -> dict:
    """Register ``source`` onto ``target`` with robust coarse-to-fine ICP.

    Steps
    -----
    1. Filter non-finite rows, deterministically subsample both clouds to at
       most ``max_points`` (seeded RNG), estimate target point spacing and
       build a sparse voxel hash grid.
    2. Start from ``init_R``/``init_t`` (identity by default).  If ``init_t``
       is None, translate source so its centroid matches the target centroid.
    3. Iterate ICP in four coarse-to-fine stages: cell size factor 6.0 / 3.0
       / 1.5 / 1.0 times the estimated spacing and trimmed-distance percentile
       90 / 90 / 80 / 70.  For every transformed source point, find its
       nearest target point in the 3x3x3 voxel neighbourhood, reject pairs
       above the trimmed distance percentile (and above ``max_dist`` if
       given), and solve the absolute rigid transform with Kabsch/SVD.
    4. Stop when the rotation/translation change is below tolerance or
       ``max_iter`` is reached.

    Returns
    -------
    dict with at least:
        ``R`` (3x3), ``t`` (3,), ``transform`` (4x4), ``rms`` (inlier RMS
        distance after the final transform), ``inlier_count``, ``iterations``.
        Extra keys: ``converged``, ``cell_size``, ``source_count``,
        ``target_count``.
    """
    src_all = _xyz_array(source_xyz)
    tgt_all = _xyz_array(target_xyz)
    if len(src_all) < 3 or len(tgt_all) < 3:
        raise ValueError("icp_register needs at least 3 points in each cloud")

    src_finite = np.isfinite(src_all).all(axis=1)
    tgt_finite = np.isfinite(tgt_all).all(axis=1)
    src_all = src_all[src_finite]
    tgt_all = tgt_all[tgt_finite]
    if len(src_all) < 3 or len(tgt_all) < 3:
        raise ValueError("icp_register needs at least 3 finite points in each cloud")

    rng = np.random.default_rng(seed)
    src_idx = _subsample_indices(len(src_all), max_points, rng)
    tgt_idx = _subsample_indices(len(tgt_all), max_points, rng)
    src = src_all[src_idx]
    tgt = tgt_all[tgt_idx]

    spacing = _estimate_spacing(tgt, seed=seed + 1)
    if not np.isfinite(spacing) or spacing <= 0:
        spacing = 1.0

    R, t = _as_rigid(init_R, init_t)
    if init_t is None:
        # Centroid alignment as the initial coarse translation.
        t = tgt.mean(axis=0) - R @ src.mean(axis=0)

    scale = max(float(np.linalg.norm(tgt.max(axis=0) - tgt.min(axis=0))), 1.0)
    # Coarse-to-fine stages: (voxel cell factor, trim percentile).  Early
    # stages use a larger neighbourhood to tolerate initial offset/rotation;
    # later stages tighten the cell size and trim more mismatched pairs.
    stages = [(6.0, 90.0), (3.0, 90.0), (1.5, 80.0), (1.0, 70.0)]
    max_iter = max(int(max_iter), 1)
    n_stages = len(stages)
    per_stage = [max_iter // n_stages] * n_stages
    for i in range(max_iter - sum(per_stage)):
        per_stage[i % n_stages] += 1

    iterations = 0
    converged = False
    current = src @ R.T + t
    final_trim_pct = stages[-1][1]
    final_rms = 0.0
    final_inliers = 0

    for stage_i, ((cell_factor, trim_pct), n_stage) in enumerate(zip(stages, per_stage)):
        if n_stage <= 0:
            continue
        grid = _VoxelGrid(tgt, spacing * cell_factor)
        for _ in range(n_stage):
            if iterations >= max_iter:
                break
            iterations += 1
            dist, nn_idx = grid.nearest(current)
            valid = (nn_idx >= 0) & np.isfinite(dist)
            n_valid = int(valid.sum())
            if n_valid < 3:
                final_trim_pct = trim_pct
                break
            v_idx = np.nonzero(valid)[0]
            v_dist = dist[v_idx]
            # Trimmed distance percentile over currently found pairs.
            threshold = float(np.percentile(v_dist, trim_pct))
            if max_dist is not None:
                threshold = min(threshold, float(max_dist))
            keep = v_dist <= threshold
            if int(keep.sum()) < 3:
                # For very small overlaps keep the closest 3 pairs.
                order = np.argsort(v_dist, kind="stable")[:3]
                keep = np.zeros(len(v_idx), dtype=bool)
                keep[order] = True
            pair_src_idx = v_idx[keep]
            pair_tgt_idx = nn_idx[pair_src_idx]
            R_new, t_new, _ = fit_rigid_transform(
                src[pair_src_idx], tgt[pair_tgt_idx]
            )
            d_t = float(np.linalg.norm(t_new - t))
            d_angle = _rotation_angle(R_new.T @ R)
            OLD_R, OLD_t = R, t
            R, t = R_new, t_new
            current = src @ R.T + t
            final_trim_pct = trim_pct
            final_rms = float(np.sqrt(np.mean(v_dist[keep] ** 2)))
            final_inliers = int(keep.sum())
            if d_t <= 1e-5 * scale and d_angle <= 1e-5:
                converged = True
                break
        if converged or iterations >= max_iter:
            break

    # Final evaluation with the fine grid and the final stage's trim rule.
    grid = _VoxelGrid(tgt, spacing)
    current = src @ R.T + t
    dist, nn_idx = grid.nearest(current)
    valid = (nn_idx >= 0) & np.isfinite(dist)
    if valid.any():
        v_idx = np.nonzero(valid)[0]
        v_dist = dist[v_idx]
        threshold = float(np.percentile(v_dist, final_trim_pct))
        if max_dist is not None:
            threshold = min(threshold, float(max_dist))
        keep = v_dist <= threshold
        if int(keep.sum()) >= 1:
            final_rms = float(np.sqrt(np.mean(v_dist[keep] ** 2)))
            final_inliers = int(keep.sum())
    else:
        final_rms = float("inf")
        final_inliers = 0

    return {
        "R": R,
        "t": t,
        "transform": make_transform(R, t),
        "rms": final_rms,
        "inlier_count": final_inliers,
        "iterations": int(iterations),
        "converged": bool(converged),
        "cell_size": float(spacing),
        "source_count": int(len(src)),
        "target_count": int(len(tgt)),
    }


# ---------------------------------------------------------------------------
# Merging and E57 pipeline
# ---------------------------------------------------------------------------


def _bounds_dict(pts: dict) -> dict | None:
    if len(pts["X"]) == 0:
        return None
    b = {}
    for key, name in (("X", "x"), ("Y", "y"), ("Z", "z")):
        a = np.asarray(pts[key], dtype=np.float64)
        finite = a[np.isfinite(a)]
        if len(finite) == 0:
            b[name] = [None, None]
        else:
            b[name] = [float(finite.min()), float(finite.max())]
    return b


def merge_point_clouds(point_sets: Sequence[dict], transforms=None,
                       out_path: str | None = None,
                       xml_template_path: str | None = None,
                       *, offset_rows: bool = True,
                       offset_cols: bool = False):
    """Concatenate point dicts, optionally transforming and writing E57.

    Parameters
    ----------
    point_sets:
        Sequence of point dicts with keys ``X,Y,Z,I,R,G,B,row,col``.
    transforms:
        Optional sequence with one entry per cloud: a 4x4 matrix, an
        ``(R, t)`` pair, or None (identity).  The first entry is normally
        identity.  Transforms are applied to geometry only; colours, intensity
        and row/col indices are copied (zero RGB values are preserved as-is,
        never treated as missing).
    out_path:
        If given, write the merged cloud to an E57 with
        :func:`blk360tool.core.write_points_e57` (using ``xml_template_path``
        when provided).
    xml_template_path:
        Optional E57 XML template path passed to ``write_points_e57``.
    offset_rows:
        When True (default), each cloud after the first gets its row indices
        shifted by ``previous_max_row + 1`` so row indices do not collide
        between scans.  When False, original row indices are kept.
    offset_cols:
        When True, column indices are shifted cumulatively in the same way
        (default False: columns keep their original values).

    Returns
    -------
    (merged, report):
        ``merged`` has the canonical keys ``X,Y,Z,I,R,G,B,row,col`` with
        dtypes preserved from the inputs (NumPy concatenate dtype promotion
        if inputs differ).  ``report`` contains per-cloud counts, bounds,
        applied transforms, row/col offsets, merged bounds, and output path.
    """
    clouds = list(point_sets)
    if not clouds:
        raise ValueError("merge_point_clouds needs at least one point cloud")
    n_clouds = len(clouds)

    if transforms is None:
        transforms_list = [None] * n_clouds
    else:
        transforms_list = list(transforms)
        if len(transforms_list) != n_clouds:
            raise ValueError(
                f"transforms length {len(transforms_list)} != number of clouds {n_clouds}"
            )

    parts = {k: [] for k in REQUIRED_KEYS}
    per_cloud = []
    row_cursor = 0
    col_cursor = 0
    row_offset = 0
    col_offset = 0

    for i, (cloud, tf) in enumerate(zip(clouds, transforms_list)):
        missing = [k for k in REQUIRED_KEYS if k not in cloud]
        if missing:
            raise KeyError(f"cloud {i} missing keys: {missing}")
        if tf is None:
            Rm, tv = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            T = make_transform(Rm, tv)
            moved = {k: np.array(cloud[k], copy=True) for k in REQUIRED_KEYS}
        else:
            if _is_rt_pair(tf):
                Rm, tv = _as_rigid(tf[0], tf[1])
            else:
                Ta = np.asarray(tf, dtype=np.float64)
                if Ta.shape != (4, 4):
                    raise ValueError(f"transform {i} must be 4x4 or (R,t), got {Ta.shape}")
                Rm = Ta[:3, :3].copy()
                tv = Ta[:3, 3].copy()
            T = make_transform(Rm, tv)
            moved_full = transform_points(cloud, R=Rm, t=tv)
            moved = {k: moved_full[k] for k in REQUIRED_KEYS}

        n = len(moved["X"])
        for k in REQUIRED_KEYS:
            if len(moved[k]) != n:
                raise ValueError(f"cloud {i} field {k} length mismatch")

        applied_row_offset = int(row_offset) if offset_rows else 0
        applied_col_offset = int(col_offset) if offset_cols else 0
        if offset_rows and n > 0:
            rows = np.asarray(moved["row"], dtype=np.int64) + applied_row_offset
            moved["row"] = rows.astype(np.asarray(moved["row"]).dtype, copy=False) \
                if np.issubdtype(np.asarray(moved["row"]).dtype, np.integer) else rows
            row_offset = int(rows.max()) + 1
        elif offset_rows:
            moved["row"] = np.asarray(moved["row"], dtype=np.int64)

        if offset_cols and n > 0:
            cols = np.asarray(moved["col"], dtype=np.int64) + applied_col_offset
            moved["col"] = cols.astype(np.asarray(moved["col"]).dtype, copy=False) \
                if np.issubdtype(np.asarray(moved["col"]).dtype, np.integer) else cols
            col_offset = int(cols.max()) + 1
        elif offset_cols:
            moved["col"] = np.asarray(moved["col"], dtype=np.int64)

        for k in REQUIRED_KEYS:
            parts[k].append(moved[k])

        per_cloud.append({
            "index": i,
            "count": int(n),
            "bounds": _bounds_dict(moved),
            "transform": T.tolist(),
            "row_offset": applied_row_offset,
            "col_offset": applied_col_offset,
            "row_range": ([int(moved["row"].min()), int(moved["row"].max())]
                          if n > 0 else None),
            "col_range": ([int(moved["col"].min()), int(moved["col"].max())]
                          if n > 0 else None),
            "dtypes": {k: str(np.asarray(moved[k]).dtype) for k in REQUIRED_KEYS},
        })

    merged = {}
    for k in REQUIRED_KEYS:
        if parts[k]:
            merged[k] = np.concatenate(parts[k])
        else:
            merged[k] = np.empty(0)

    report = {
        "cloud_count": int(n_clouds),
        "total_points": int(len(merged["X"])),
        "per_cloud": per_cloud,
        "merged_bounds": _bounds_dict(merged),
        "merged_dtypes": {k: str(np.asarray(merged[k]).dtype) for k in REQUIRED_KEYS},
        "offset_rows": bool(offset_rows),
        "offset_cols": bool(offset_cols),
        "out_path": str(out_path) if out_path is not None else None,
    }
    if out_path is not None:
        write_info = write_points_e57(
            out_path, merged, xml_template_path=xml_template_path
        )
        report["write"] = write_info
    return merged, report


def _is_path_item(item) -> bool:
    return isinstance(item, (str, os.PathLike))


def _expand_source_descriptors(items):
    """Expand E57 paths (including multi-scan files) into merge descriptors."""
    from .e57read import list_scans
    descs = []
    source_map = []
    labels = []
    for si, item in enumerate(items):
        if (isinstance(item, (tuple, list)) and len(item) == 2
                and _is_path_item(item[0])):
            path = os.fspath(item[0])
            idx = int(item[1])
            descs.append({"kind": "e57", "path": path, "scan_index": idx})
            source_map.append(si)
            labels.append(f"{path}#{idx}")
        elif _is_path_item(item):
            path = os.fspath(item)
            try:
                scans = list_scans(path)
            except Exception:
                scans = []
            if len(scans) > 1:
                for k in range(len(scans)):
                    descs.append({"kind": "e57", "path": path,
                                  "scan_index": k})
                    source_map.append(si)
                    labels.append(f"{path}#{k}")
            else:
                descs.append({"kind": "e57", "path": path, "scan_index": 0})
                source_map.append(si)
                labels.append(path)
        elif isinstance(item, dict):
            descs.append({"kind": "dict", "pts": item})
            source_map.append(si)
            labels.append(f"cloud{si}")
        else:
            descs.append({"kind": "array",
                          "xyz": np.asarray(item, dtype=np.float64)})
            source_map.append(si)
            labels.append(f"cloud{si}")
    return descs, source_map, labels


def _expand_transforms(transforms, source_map, n_sources, n_clouds):
    if transforms is None:
        return [None] * n_clouds
    tlist = list(transforms)
    if len(tlist) == n_clouds:
        return tlist
    if len(tlist) == n_sources:
        return [tlist[si] for si in source_map]
    raise ValueError(
        f"transforms length {len(tlist)} != number of clouds {n_clouds}"
        + (f" or inputs {n_sources}" if n_sources != n_clouds else ""))


def _rigid_from_transform(tf, index):
    if tf is None:
        Rm = np.eye(3, dtype=np.float64)
        tv = np.zeros(3, dtype=np.float64)
    elif _is_rt_pair(tf):
        Rm, tv = _as_rigid(tf[0], tf[1])
    else:
        Ta = np.asarray(tf, dtype=np.float64)
        if Ta.shape != (4, 4):
            raise ValueError(
                f"transform {index} must be 4x4 or (R,t), got {Ta.shape}")
        Rm = Ta[:3, :3].copy()
        tv = Ta[:3, 3].copy()
    return Rm, tv, make_transform(Rm, tv)


def _canonical_stream_dict(pts):
    """Fill missing canonical fields without copying present arrays."""
    n = len(pts["X"])
    out = {}
    for k in ("X", "Y", "Z", "I", "R", "G", "B", "row", "col"):
        if k in pts:
            out[k] = np.asarray(pts[k])
    if "I" not in out:
        out["I"] = np.zeros(n, dtype=np.float32)
    for k in ("R", "G", "B"):
        if k not in out:
            out[k] = np.zeros(n, dtype=np.uint8)
    if "row" not in out:
        out["row"] = np.arange(n, dtype=np.int64)
    if "col" not in out:
        out["col"] = np.zeros(n, dtype=np.int64)
    return out


def _descriptor_stats(desc, blocks_per_chunk=16):
    """First-pass lightweight stats for offset calculation/reporting."""
    kind = desc["kind"]
    if kind == "e57":
        from .e57read import list_scans
        scans = list_scans(desc["path"])
        sc = scans[desc["scan_index"]]
        rc = sc.get("record_count")
        rmax = sc.get("row_max")
        cmax = sc.get("col_max")
        if rc is None or rmax is None or cmax is None:
            count = 0
            rmax = 0
            cmax = 0
            for chunk in _iter_descriptor_chunks(desc, blocks_per_chunk):
                m = len(chunk["X"])
                if m:
                    count += m
                    rmax = max(rmax, int(np.asarray(chunk["row"]).max()))
                    cmax = max(cmax, int(np.asarray(chunk["col"]).max()))
            return {"count": count, "row_max": rmax, "col_max": cmax}
        return {"count": int(rc), "row_max": int(rmax),
                "col_max": int(cmax)}
    if kind == "dict":
        pts = _canonical_stream_dict(desc["pts"])
        n = len(pts["X"])
        return {
            "count": int(n),
            "row_max": int(np.asarray(pts["row"]).max()) if n else 0,
            "col_max": int(np.asarray(pts["col"]).max()) if n else 0,
        }
    xyz = desc["xyz"]
    n = len(xyz)
    return {"count": int(n), "row_max": max(0, n - 1), "col_max": 0}


def _iter_descriptor_chunks(desc, blocks_per_chunk=16):
    kind = desc["kind"]
    if kind == "e57":
        from .e57read import iter_read_points
        yield from iter_read_points(
            desc["path"], blocks_per_chunk=blocks_per_chunk,
            scan_index=desc["scan_index"])
    elif kind == "dict":
        pts = _canonical_stream_dict(desc["pts"])
        yield {k: np.asarray(v).copy() for k, v in pts.items()}
    else:
        xyz = np.asarray(desc["xyz"], dtype=np.float64)
        n = len(xyz)
        yield {
            "X": xyz[:, 0].astype(np.float64),
            "Y": xyz[:, 1].astype(np.float64),
            "Z": xyz[:, 2].astype(np.float64),
            "I": np.zeros(n, dtype=np.float32),
            "R": np.zeros(n, dtype=np.uint8),
            "G": np.zeros(n, dtype=np.uint8),
            "B": np.zeros(n, dtype=np.uint8),
            "row": np.arange(n, dtype=np.int64),
            "col": np.zeros(n, dtype=np.int64),
        }


def merge_point_clouds_streaming(sources, transforms=None,
                                 out_path: str | None = None,
                                 xml_template_path: str | None = None, *,
                                 offset_rows: bool = True,
                                 offset_cols: bool = False,
                                 blocks_per_chunk: int = 16,
                                 scan_names=None):
    """Merge E57 paths/point clouds with bounded memory (streaming).

    E57 inputs are streamed block-by-block and are never materialised as a
    full concatenated cloud.  Multi-scan E57 inputs expand into one merged
    cloud per data3D scan.  If ``out_path`` is provided the output is written
    with :func:`write_points_e57_stream`; otherwise the merged arrays are
    returned in memory as ``merged``.

    Returns ``(merged_or_none, report)``.
    """
    src_list = list(sources)
    if not src_list:
        raise ValueError("merge_point_clouds_streaming needs at least one cloud")
    descs, source_map, labels = _expand_source_descriptors(src_list)
    tf_list = _expand_transforms(transforms, source_map, len(src_list),
                                 len(descs))
    stats = [_descriptor_stats(d) for d in descs]
    row_offset = 0
    col_offset = 0
    offsets = []
    for i, st in enumerate(stats):
        arow = int(row_offset) if offset_rows else 0
        acol = int(col_offset) if offset_cols else 0
        offsets.append((arow, acol))
        if offset_rows:
            row_offset = int(st["row_max"]) + arow + 1
        if offset_cols:
            col_offset = int(st["col_max"]) + acol + 1

    per_cloud = [None] * len(descs)
    acc_bounds = {"x": [math.inf, -math.inf], "y": [math.inf, -math.inf],
                  "z": [math.inf, -math.inf]}
    acc_count = 0
    acc_dtypes = {}

    def chunk_generator():
        nonlocal acc_count
        for i, desc in enumerate(descs):
            Rm, tv, T = _rigid_from_transform(tf_list[i], i)
            arow, acol = offsets[i]
            count = 0
            bmin = [math.inf, math.inf, math.inf]
            bmax = [-math.inf, -math.inf, -math.inf]
            row_vals = []
            col_vals = []
            dtypes = {}
            for chunk in _iter_descriptor_chunks(desc, blocks_per_chunk):
                m = len(chunk["X"])
                if m == 0:
                    continue
                moved = {k: np.array(v, copy=True) for k, v in chunk.items()}
                if tf_list[i] is not None:
                    moved = transform_points(moved, R=Rm, t=tv)
                if offset_rows:
                    rows = np.asarray(moved["row"], dtype=np.int64) + arow
                    orig_dt = np.asarray(moved["row"]).dtype
                    moved["row"] = (rows.astype(orig_dt, copy=False)
                                    if np.issubdtype(orig_dt, np.integer)
                                    else rows)
                if offset_cols:
                    cols = np.asarray(moved["col"], dtype=np.int64) + acol
                    orig_dt = np.asarray(moved["col"]).dtype
                    moved["col"] = (cols.astype(orig_dt, copy=False)
                                    if np.issubdtype(orig_dt, np.integer)
                                    else cols)
                for j, key in enumerate(("X", "Y", "Z")):
                    a = np.asarray(moved[key], dtype=np.float64)
                    fin = a[np.isfinite(a)]
                    if len(fin):
                        bmin[j] = min(bmin[j], float(fin.min()))
                        bmax[j] = max(bmax[j], float(fin.max()))
                        ax = ("x", "y", "z")[j]
                        acc_bounds[ax][0] = min(acc_bounds[ax][0], float(fin.min()))
                        acc_bounds[ax][1] = max(acc_bounds[ax][1], float(fin.max()))
                row_vals.append(moved["row"])
                col_vals.append(moved["col"])
                count += m
                for k in ("X", "Y", "Z", "I", "R", "G", "B", "row", "col"):
                    dtypes.setdefault(k, str(np.asarray(moved[k]).dtype))
                acc_count += m
                yield moved
            rv = np.concatenate(row_vals) if row_vals else np.zeros(0, np.int64)
            cv = np.concatenate(col_vals) if col_vals else np.zeros(0, np.int64)
            bounds = None if count == 0 else {
                "x": [bmin[0] if math.isfinite(bmin[0]) else None,
                      bmax[0] if math.isfinite(bmax[0]) else None],
                "y": [bmin[1] if math.isfinite(bmin[1]) else None,
                      bmax[1] if math.isfinite(bmax[1]) else None],
                "z": [bmin[2] if math.isfinite(bmin[2]) else None,
                      bmax[2] if math.isfinite(bmax[2]) else None],
            }
            per_cloud[i] = {
                "index": i,
                "source_index": int(source_map[i]),
                "source_label": labels[i],
                "count": int(count),
                "bounds": bounds,
                "transform": T.tolist(),
                "row_offset": int(arow),
                "col_offset": int(acol),
                "row_range": ([int(rv.min()), int(rv.max())] if len(rv) else None),
                "col_range": ([int(cv.min()), int(cv.max())] if len(cv) else None),
                "dtypes": dtypes,
                "scan_index": (desc.get("scan_index")
                               if desc["kind"] == "e57" else None),
            }
            acc_dtypes.update(dtypes)

    merged = None
    write_info = None
    if out_path is not None:
        from .e57write import default_xml_template
        from .core import clean_xml
        if xml_template_path is None:
            template = default_xml_template()
            if scan_names is None:
                stem = os.path.splitext(os.path.basename(str(out_path)))[0]
                scan_names = stem or "scan"
        else:
            template = clean_xml(xml_template_path)
        total_known = sum(int(st["count"]) for st in stats)
        write_info = _core.write_points_e57_stream(
            out_path, chunk_generator(), xml_template_bytes=template,
            scan_name=scan_names, record_count=total_known)
    else:
        parts = {k: [] for k in REQUIRED_KEYS}
        for ch in chunk_generator():
            for k in REQUIRED_KEYS:
                parts[k].append(ch[k])
        merged = {k: (np.concatenate(parts[k]) if parts[k]
                      else np.zeros(0)) for k in REQUIRED_KEYS}

    bounds = None if acc_count == 0 else {
        "x": [acc_bounds["x"][0] if math.isfinite(acc_bounds["x"][0]) else None,
              acc_bounds["x"][1] if math.isfinite(acc_bounds["x"][1]) else None],
        "y": [acc_bounds["y"][0] if math.isfinite(acc_bounds["y"][0]) else None,
              acc_bounds["y"][1] if math.isfinite(acc_bounds["y"][1]) else None],
        "z": [acc_bounds["z"][0] if math.isfinite(acc_bounds["z"][0]) else None,
              acc_bounds["z"][1] if math.isfinite(acc_bounds["z"][1]) else None],
    }
    report = {
        "cloud_count": int(len(descs)),
        "total_points": int(acc_count),
        "per_cloud": per_cloud,
        "merged_bounds": bounds,
        "merged_dtypes": acc_dtypes,
        "offset_rows": bool(offset_rows),
        "offset_cols": bool(offset_cols),
        "out_path": str(out_path) if out_path is not None else None,
        "streamed": True,
        "multi_scan_inputs": any(d["kind"] == "e57"
                                 and (d.get("scan_index") or 0) > 0
                                 for d in descs),
    }
    if write_info is not None:
        report["write"] = write_info
    return merged, report


def register_and_merge_e57(paths, out_path: str | None = None, *,
                           icp: bool = True, max_points: int = 20000,
                           xml_template_path: str | None = None,
                           offset_rows: bool = True,
                           stream_output: bool = False,
                           seed: int = 0,
                           blocks_per_chunk: int = 16):
    """Read E57 clouds (or scan samples), ICP-register, merge and write.

    Multi-scan E57 inputs expand to one cloud per data3D scan.  For
    registration only a deterministic sample of each scan is streamed into
    memory (``sample_points``); when ``stream_output`` is True the merged
    output E57 is written block-by-block without materialising the full
    concatenated cloud.  If ``icp=False`` clouds are concatenated untransformed.
    """
    path_list = [p if isinstance(p, (tuple, list)) else str(p)
                 for p in paths]
    if not path_list:
        raise ValueError("register_and_merge_e57 needs at least one E57 path")
    from .e57read import sample_points, list_scans
    descs, source_map, labels = _expand_source_descriptors(path_list)
    samples = []
    xyzs = []
    for i, desc in enumerate(descs):
        if desc["kind"] == "e57":
            try:
                nscans = len(list_scans(desc["path"]))
            except Exception:
                nscans = 1
            pts = sample_points(desc["path"], max_points=max_points,
                                seed=seed + 17 * i,
                                scan_index=(desc["scan_index"]
                                            if nscans > 1 else 0),
                                blocks_per_chunk=blocks_per_chunk)
            samples.append(pts)
            xyzs.append(_xyz_array(pts))
        else:
            pts = (_canonical_stream_dict(desc["pts"])
                   if desc["kind"] == "dict" else None)
            samples.append(pts)
            if pts is not None:
                xyzs.append(_xyz_array(pts))
            else:
                xyzs.append(np.asarray(desc["xyz"], dtype=np.float64))
    target_xyz = xyzs[0]
    transforms = []
    registration = []
    rms_list = []
    for i in range(len(descs)):
        if i == 0 or not icp:
            R = np.eye(3, dtype=np.float64)
            t = np.zeros(3, dtype=np.float64)
            info = {
                "index": i,
                "source_index": int(source_map[i]),
                "source_label": labels[i],
                "rms": 0.0,
                "inlier_count": int(len(xyzs[i])) if i == 0 else 0,
                "iterations": 0,
                "converged": True if i == 0 or not icp else False,
                "R": R.tolist(),
                "t": t.tolist(),
                "transform": make_transform(R, t).tolist(),
            }
            rms = 0.0
        else:
            res = icp_register(xyzs[i], target_xyz, max_points=max_points)
            R = res["R"]
            t = res["t"]
            rms = float(res["rms"])
            info = {
                "index": i,
                "source_index": int(source_map[i]),
                "source_label": labels[i],
                "rms": rms,
                "inlier_count": int(res["inlier_count"]),
                "iterations": int(res["iterations"]),
                "converged": bool(res["converged"]),
                "cell_size": float(res["cell_size"]),
                "R": R.tolist(),
                "t": t.tolist(),
                "transform": res["transform"].tolist(),
            }
        transforms.append(make_transform(R, t))
        registration.append(info)
        rms_list.append(rms)

    if stream_output and out_path is not None:
        merged = None
        descs2, source_map2, labels2 = _expand_source_descriptors(path_list)
        tfs = [None] * len(descs2)
        if len(transforms) == len(descs2):
            tfs = transforms
        else:
            for j, si in enumerate(source_map2):
                if si < len(transforms):
                    tfs[j] = transforms[si]
        merged, merge_report = merge_point_clouds_streaming(
            path_list, transforms=tfs, out_path=out_path,
            xml_template_path=xml_template_path, offset_rows=offset_rows,
            blocks_per_chunk=blocks_per_chunk,
        )
    else:
        clouds = []
        for i, desc in enumerate(descs):
            if desc["kind"] == "e57":
                clouds.append(_core.read_points(desc["path"],
                                                scan_index=desc["scan_index"]))
            elif desc["kind"] == "dict":
                clouds.append(_canonical_stream_dict(desc["pts"]))
            else:
                xyz = np.asarray(desc["xyz"], dtype=np.float64)
                n = len(xyz)
                clouds.append({
                    "X": xyz[:, 0].copy(), "Y": xyz[:, 1].copy(),
                    "Z": xyz[:, 2].copy(),
                    "I": np.zeros(n, dtype=np.float32),
                    "R": np.zeros(n, dtype=np.uint8),
                    "G": np.zeros(n, dtype=np.uint8),
                    "B": np.zeros(n, dtype=np.uint8),
                    "row": np.arange(n, dtype=np.int64),
                    "col": np.zeros(n, dtype=np.int64),
                })
        merged, merge_report = merge_point_clouds(
            clouds,
            transforms=transforms,
            out_path=out_path,
            xml_template_path=xml_template_path,
            offset_rows=offset_rows,
        )
    report = dict(merge_report)
    report.update({
        "paths": path_list,
        "expanded_sources": labels,
        "icp": bool(icp),
        "transforms": [T.tolist() for T in transforms],
        "rms": rms_list,
        "registration": registration,
    })
    return merged, report



# ---------------------------------------------------------------------------
# Global multi-scan registration, pose graph and loop closure
# ---------------------------------------------------------------------------


# Global overlap-graph/pose-graph registration lives in registration_global.py;
# re-export the public entry points here for backward compatibility.
from .registration_global import (  # noqa: E402
    global_register_scans,
    merge_scans_global,
)
