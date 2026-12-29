"""Global multi-scan registration: overlap graph, pose graph, loop closure.

Pose-graph and loop-closure logic split from :mod:`blk360tool.registration`
(shared rigid transforms and ICP helpers are imported from there).
"""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

from . import core as _core
from .registration import (
    REQUIRED_KEYS,
    _VoxelGrid,
    _canonical_stream_dict,
    _estimate_spacing,
    _expand_source_descriptors,
    _subsample_indices,
    _xyz_array,
    fit_rigid_transform,
    icp_register,
    make_transform,
    merge_point_clouds,
    merge_point_clouds_streaming,
)

__all__ = [
    "global_register_scans",
    "merge_scans_global",
]


def _pose_inv(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid transform."""
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula for a tiny/moderate rotation vector."""
    w = np.asarray(w, dtype=np.float64)
    theta = float(np.linalg.norm(w))
    K = _skew(w)
    if theta < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    return (np.eye(3)
            + (math.sin(theta) / theta) * K
            + ((1.0 - math.cos(theta)) / (theta * theta)) * (K @ K))


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a 3x3 rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    theta = math.acos(c)
    vee = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ], dtype=np.float64)
    if theta < 1e-8:
        return 0.5 * vee
    if math.pi - theta < 1e-5:
        # Near pi: extract axis from (R + I)/2.
        A = 0.5 * (R + np.eye(3))
        vals, vecs = np.linalg.eigh(A)
        axis = vecs[:, int(np.argmax(vals))]
        if float(np.dot(axis, vee)) < 0:
            axis = -axis
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return axis * theta
    return (theta / (2.0 * math.sin(theta))) * vee


def _so3_grid(n: int = 120) -> list[np.ndarray]:
    """Deterministic, roughly uniform set of rotation matrices covering SO(3)."""
    n = max(int(n), 1)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    phi2 = 0.7548776662466927
    out = []
    for k in range(n):
        u = (k + 0.5) / n
        v = (k * phi) % 1.0
        w = (k * phi2) % 1.0
        qx = math.sqrt(1.0 - u) * math.sin(2.0 * math.pi * v)
        qy = math.sqrt(1.0 - u) * math.cos(2.0 * math.pi * v)
        qz = math.sqrt(u) * math.sin(2.0 * math.pi * w)
        qw = math.sqrt(u) * math.cos(2.0 * math.pi * w)
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),
             2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz),
             2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw),
             1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float64)
        out.append(R)
    return out


def _signed_permutation_matrices() -> list[np.ndarray]:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            S = np.zeros((3, 3), dtype=np.float64)
            for col in range(3):
                S[perm[col], col] = signs[col]
            mats.append(S)
    return mats


_SIGNED_PERMS = _signed_permutation_matrices()


def _dedupe_rotations(rotations) -> list[np.ndarray]:
    out = []
    for R in rotations:
        R = np.asarray(R, dtype=np.float64)
        if not np.isfinite(R).all():
            continue
        if any(float(np.max(np.abs(R - Q))) < 1e-4 for Q in out):
            continue
        out.append(R)
    return out


def _pca_rotation_candidates(Vs: np.ndarray, Vt: np.ndarray) -> list[np.ndarray]:
    """Proper rotations aligning two covariance eigenvector bases (signed perms)."""
    cands = []
    for S in _SIGNED_PERMS:
        R = Vt @ S @ Vs.T
        if np.linalg.det(R) > 0.5:
            cands.append(R)
    return _dedupe_rotations(cands)


def _yaw_rotations(n: int = 8) -> list[np.ndarray]:
    out = []
    for k in range(n):
        a = 2.0 * math.pi * k / max(n, 1)
        c, s = math.cos(a), math.sin(a)
        out.append(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                           dtype=np.float64))
    return out


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("gravity vector must be non-zero")
    return v / n


def _rotation_between(a, b):
    """Minimal proper rotation taking unit vector a to unit vector b."""
    a = _unit(a)
    b = _unit(b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-10:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        # Antiparallel: choose any orthogonal axis.
        axis = np.array([1.0, 0.0, 0.0])
        if abs(float(a[0])) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis - a * float(np.dot(axis, a))
        axis = _unit(axis)
        return _so3_exp(axis * math.pi)
    K = _skew(v)
    return np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))


def _gravity_rotation_candidates(up_src, up_tgt, n_yaw: int = 16):
    """Proper rotations mapping source gravity up to target gravity up.

    Gravity fixes two rotational degrees of freedom; the remaining heading is
    sampled uniformly around the target up axis.
    """
    us = _unit(up_src)
    ut = _unit(up_tgt)
    base = _rotation_between(us, ut)
    out = []
    n = max(int(n_yaw), 1)
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        R_yaw = _so3_exp(ut * ang)
        out.append(R_yaw @ base)
    return _dedupe_rotations(out)


def _coarse_rotation_scores(rotations, src_centered: np.ndarray,
                            tgt_centered: np.ndarray,
                            tau_coarse: float) -> list[tuple[float, float]]:
    """Score candidate rotations on small centred point sets.

    Returns ``(trimmed_mean_distance, -fraction_within_tau)`` per rotation;
    lower is better.  Smallest 20% of nearest-neighbour distances are averaged
    so partial overlaps (down to ~15-20%) still rank well.
    """
    ns = len(src_centered)
    nt = len(tgt_centered)
    min_n = min(ns, nt)
    k = max(3, min(min_n, int(round(0.2 * min_n))))
    tgt_sq = np.einsum("ij,ij->i", tgt_centered, tgt_centered)
    scores = []
    for R in rotations:
        a = src_centered @ R.T
        a_sq = np.einsum("ij,ij->i", a, a)
        d2 = a_sq[:, None] + tgt_sq[None, :] - 2.0 * (a @ tgt_centered.T)
        np.maximum(d2, 0.0, out=d2)
        d = np.sqrt(d2.min(axis=1))
        if k < len(d):
            trimmed = float(np.partition(d, k - 1)[:k].mean())
        else:
            trimmed = float(d.mean())
        frac = float(np.mean(d <= tau_coarse))
        scores.append((trimmed, -frac))
    return scores


def _edge_metrics(source_tf: np.ndarray, target_sample: np.ndarray,
                  source_sample: np.ndarray, tau: float) -> dict:
    """Evaluate a candidate alignment using voxel-grid NN distances."""
    grid_t = _VoxelGrid(target_sample, max(tau, 1e-9))
    d, idx = grid_t.nearest(source_tf)
    inliers = np.isfinite(d) & (d <= tau)
    cnt = int(inliers.sum())
    rms = float(np.sqrt(np.mean(d[inliers] ** 2))) if cnt else float("inf")
    n_src = len(source_sample)
    n_tgt = len(target_sample)
    source_overlap = float(cnt / max(1, n_src))
    # Number of distinct target points actually matched (rejects many-to-one
    # collapses where a small dense blob lies on a large sparse surface).
    unique_targets = int(len(np.unique(idx[inliers]))) if cnt else 0
    one_to_one = min(cnt, unique_targets)
    overlap = float(min(1.0, one_to_one / max(1, min(n_src, n_tgt))))
    # Reverse coverage: fraction of target points with a source neighbour.
    grid_s = _VoxelGrid(source_tf, max(tau, 1e-9))
    d2, idx2 = grid_s.nearest(target_sample)
    rev_in = np.isfinite(d2) & (d2 <= tau)
    rev_cnt = int(rev_in.sum())
    target_coverage = float(rev_cnt / max(1, n_tgt))
    unique_sources = int(len(np.unique(idx2[rev_in]))) if rev_cnt else 0
    return {
        "inlier_count": cnt,
        "unique_target_count": unique_targets,
        "unique_source_count": unique_sources,
        "reverse_inlier_count": rev_cnt,
        "rms": rms,
        "overlap": overlap,
        "source_overlap": source_overlap,
        "target_coverage": target_coverage,
        "tau": float(tau),
    }


def _pair_edge_quality(overlap: float, rms: float, tau: float) -> float:
    if not np.isfinite(rms):
        return 0.0
    return float(overlap / (1.0 + rms / max(tau, 1e-9)))


def _local_distance_descriptors(sample: np.ndarray, index: int,
                                n_anchor: int = 400,
                                k: int = 6) -> dict:
    """Rotation/translation-invariant local distance descriptors.

    For a deterministic subset of anchor points, stores sorted distances to
    the k nearest other sample points.  Exact shared points in overlapping
    scans have identical descriptors (distance 0), which provides strong seed
    correspondences even when cloud centroids are far apart.
    """
    n = len(sample)
    n_anchor = min(max(int(n_anchor), 3), n)
    rng = np.random.default_rng(
        (int(index) * 7919 + n_anchor * 104729 + k * 1299709 + 43) % (2 ** 32))
    aidx = np.sort(rng.choice(n, size=n_anchor, replace=False)).astype(np.int64)
    anchors = sample[aidx]
    kk = min(int(k), max(n - 1, 1))
    desc = np.empty((len(aidx), kk), dtype=np.float64)
    sample_sq = np.einsum("ij,ij->i", sample, sample)
    chunk = 48
    for start in range(0, len(aidx), chunk):
        idx_chunk = aidx[start:start + chunk]
        aa = anchors[start:start + chunk]
        d2 = (np.einsum("ij,ij->i", aa, aa)[:, None]
              + sample_sq[None, :] - 2.0 * (aa @ sample.T))
        np.maximum(d2, 0.0, out=d2)
        rows = np.arange(len(idx_chunk))
        d2[rows, idx_chunk] = np.inf
        d2[d2 <= 1e-24] = np.inf
        part = np.partition(d2, kk - 1, axis=1)[:, :kk]
        part.sort(axis=1)
        desc[start:start + chunk] = np.sqrt(part)
    scale = float(np.median(desc[:, 0])) if len(desc) else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return {
        "anchor_idx": aidx,
        "anchor_pts": anchors,
        "desc": desc,
        "scale": scale,
    }


def _build_cloud_meta(xyz_list, max_points: int, seed: int) -> list[dict]:
    meta = []
    for i, xyz in enumerate(xyz_list):
        xyz = np.asarray(xyz, dtype=np.float64)
        finite = np.isfinite(xyz).all(axis=1)
        xf = xyz[finite]
        if len(xf) < 3:
            raise ValueError(f"cloud {i} has fewer than 3 finite points")
        rng = np.random.default_rng(
            (int(seed) * 1000003 + i * 10007 + 17) % (2 ** 32))
        sidx = _subsample_indices(len(xf), max_points, rng)
        samp = xf[sidx]
        centroid = samp.mean(axis=0)
        bmin = samp.min(axis=0)
        bmax = samp.max(axis=0)
        diag = float(np.linalg.norm(bmax - bmin))
        if diag <= 0:
            diag = 1.0
        spacing = _estimate_spacing(samp, seed=seed + 31 * i + 1)
        # Coarse subset for orientation/translation scoring and RANSAC checks.
        crng = np.random.default_rng(
            (int(seed) * 2000003 + i * 10009 + 23) % (2 ** 32))
        cidx = _subsample_indices(len(samp), min(256, len(samp)), crng)
        coarse = samp[cidx]
        vrng = np.random.default_rng(
            (int(seed) * 3000017 + i * 10037 + 29) % (2 ** 32))
        vidx = _subsample_indices(len(samp), min(96, len(samp)), vrng)
        val_sample = samp[vidx]
        coarse_spacing = _estimate_spacing(coarse, seed=seed + 37 * i + 2)
        Xc = samp - centroid
        cov = (Xc.T @ Xc) / max(1, len(samp) - 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        evecs = vecs[:, order]
        desc_info = _local_distance_descriptors(samp, i)
        # Cheap rotation/translation-invariant digest for candidate-prescreen
        # pruning: 2-D histogram of normalised NN distance and distance ratio.
        dd = np.asarray(desc_info["desc"], dtype=np.float64)
        dscale = max(float(desc_info["scale"]), 1e-9)
        if len(dd) and dd.shape[1] >= 2:
            f1 = np.clip(dd[:, 0] / dscale, 0.0, 2.0)
            f2 = np.clip(dd[:, 1] / np.maximum(dd[:, 0], 1e-12), 0.0, 4.0)
            hist, _, _ = np.histogram2d(
                f1, f2, bins=(16, 16), range=((0.0, 2.0), (0.0, 4.0)))
            hist = hist.astype(np.float64)
            hsum = float(hist.sum())
            desc_hist = (hist / hsum).reshape(-1) if hsum > 0 else hist.reshape(-1)
        else:
            desc_hist = np.zeros(256, dtype=np.float64)
        meta.append({
            "index": i,
            "count": int(len(xyz)),
            "finite_count": int(len(xf)),
            "sample": samp,
            "centroid": centroid,
            "bbox_min": bmin,
            "bbox_max": bmax,
            "diag": diag,
            "spacing": float(spacing),
            "coarse": coarse,
            "coarse_centered": coarse - centroid,
            "coarse_spacing": float(coarse_spacing),
            "val_sample": val_sample,
            "evecs": evecs,
            "desc_anchor_idx": desc_info["anchor_idx"],
            "desc_anchor_pts": desc_info["anchor_pts"],
            "desc": desc_info["desc"],
            "desc_scale": desc_info["scale"],
            "desc_hist": desc_hist,
        })
    return meta


def _validation_pose_score(R: np.ndarray, t: np.ndarray,
                           src_val: np.ndarray,
                           tgt_val: np.ndarray) -> float:
    a = src_val @ R.T + t
    tgt_sq = np.einsum("ij,ij->i", tgt_val, tgt_val)
    a_sq = np.einsum("ij,ij->i", a, a)
    d2 = a_sq[:, None] + tgt_sq[None, :] - 2.0 * (a @ tgt_val.T)
    np.maximum(d2, 0.0, out=d2)
    d = np.sqrt(d2.min(axis=1))
    k = max(3, min(len(d), int(round(0.2 * min(len(src_val), len(tgt_val))))))
    if k < len(d):
        return float(np.partition(d, k - 1)[:k].mean())
    return float(d.mean())


def _descriptor_pose_candidates(ms: dict, mt: dict, pair_seed: int,
                                max_trials: int = 80,
                                max_return: int = 2):
    """Use local distance-descriptor matches + RANSAC to seed full poses.

    Returns ``(poses, support_data)`` where ``poses`` is a list of
    ``(R, t, support)`` and ``support_data`` holds the strong match arrays for
    scoring other candidate poses by descriptor consistency.
    Especially effective for partially overlapping scans that share exact or
    near-exact points but have shifted centroids (spatial crops / chains).
    """
    ds = ms["desc"]
    dt = mt["desc"]
    if len(ds) < 3 or len(dt) < 3:
        return [], None
    ds_sq = np.einsum("ij,ij->i", ds, ds)
    dt_sq = np.einsum("ij,ij->i", dt, dt)
    dmat = ds_sq[:, None] + dt_sq[None, :] - 2.0 * (ds @ dt.T)
    np.maximum(dmat, 0.0, out=dmat)
    dmat = np.sqrt(dmat)
    nn_s = dmat.argmin(axis=1)
    nn_t = dmat.argmin(axis=0)
    matches = []
    for a in range(len(ds)):
        b = int(nn_s[a])
        if int(nn_t[b]) == a:
            matches.append((float(dmat[a, b]), a, b))
    if len(matches) < 3:
        return [], None
    matches.sort(key=lambda x: x[0])
    scale = max(ms["desc_scale"], mt["desc_scale"], 1e-9)
    strong = [m for m in matches if m[0] <= max(1e-9, 0.15 * scale)]
    if len(strong) < 3:
        return [], None
    strong = strong[:80]
    src_all = np.array([ms["desc_anchor_pts"][a] for _d, a, _b in strong])
    tgt_all = np.array([mt["desc_anchor_pts"][b] for _d, _a, b in strong])
    src_val = ms["val_sample"]
    tgt_val = mt["val_sample"]
    diag = max(ms["diag"], mt["diag"], 1e-9)
    tol = 0.04 * diag
    support_tol = max(0.015 * diag, 1e-6)
    support_data = {
        "src": src_all,
        "tgt": tgt_all,
        "tol": support_tol,
    }

    def support_of(R, t):
        pred = src_all @ R.T + t
        d = np.linalg.norm(pred - tgt_all, axis=1)
        return int(np.sum(d <= support_tol))

    candidates = []  # (score, R, t)

    # Direct Kabsch on all strong matches.
    if len(src_all) >= 3:
        R, t, rms = fit_rigid_transform(src_all, tgt_all)
        sc = _validation_pose_score(R, t, src_val, tgt_val)
        candidates.append((sc, R, t))

    # Deterministic RANSAC triplets.
    rng = np.random.default_rng(pair_seed)
    n_match = len(src_all)
    if n_match >= 3:
        for _ in range(int(max_trials)):
            if n_match == 3:
                idx = np.array([0, 1, 2])
            else:
                idx = rng.choice(n_match, size=3, replace=False)
            s3 = src_all[idx]
            t3 = tgt_all[idx]
            # Triangle congruence check (reject non-rigidly-consistent triplets).
            ds3 = np.sort(np.linalg.norm(s3[[0, 0, 1]] - s3[[1, 2, 2]], axis=1))
            dt3 = np.sort(np.linalg.norm(t3[[0, 0, 1]] - t3[[1, 2, 2]], axis=1))
            if float(np.max(np.abs(ds3 - dt3))) > tol:
                continue
            R, t, rms = fit_rigid_transform(s3, t3)
            if rms > tol:
                continue
            sc = _validation_pose_score(R, t, src_val, tgt_val)
            candidates.append((sc, R, t))

    if not candidates:
        return [], None
    scored = [(sc, R, t, support_of(R, t)) for sc, R, t in candidates]
    # Prefer poses supported by the most descriptor matches; validation score
    # breaks ties.
    scored.sort(key=lambda item: (-item[3], item[0]))
    out = []
    for sc, R, t, sup in scored:
        # Skip near-duplicate poses.
        dup = False
        for _s, R2, t2, _sup in out:
            if (float(np.linalg.norm(_so3_log(R.T @ R2))) < 0.03
                    and float(np.linalg.norm(t - t2)) < 0.02 * diag):
                dup = True
                break
        if dup:
            continue
        out.append((sc, R, t, sup))
        if len(out) >= max_return:
            break
    return [(R, t, sup) for _sc, R, t, sup in out], support_data


def _pair_prescreen(ms: dict, mt: dict, *,
                    min_scale_ratio: float = 0.005,
                    min_desc_overlap: float = 0.02):
    """Cheap intrinsic-volume/descriptor prescreen for a candidate pair.

    Rejects only grossly incompatible pairs: clouds whose bounding diagonals
    differ by >200x, or whose normalised local-descriptor histograms barely
    overlap (histogram intersection < 2%).  Returns ``(keep, score)`` where
    ``score`` is the descriptor-histogram intersection (higher = more
    compatible).  Pairs passing this screen still go through full descriptor
    pose seeding / PCA/yaw/SO(3) hypothesis search and ICP.
    """
    diag_i = max(float(ms.get("diag", 1.0)), 1e-12)
    diag_j = max(float(mt.get("diag", 1.0)), 1e-12)
    scale_ratio = min(diag_i, diag_j) / max(diag_i, diag_j)
    hi = np.asarray(ms.get("desc_hist", []), dtype=np.float64)
    hj = np.asarray(mt.get("desc_hist", []), dtype=np.float64)
    if hi.size and hi.size == hj.size and float(hi.sum()) > 0 and float(hj.sum()) > 0:
        score = float(np.minimum(hi, hj).sum())
    else:
        score = 1.0
    keep = (scale_ratio >= float(min_scale_ratio)
            and score >= float(min_desc_overlap))
    return keep, score


def _find_pair_edge(i: int, j: int, meta: list[dict], *, min_overlap: float,
                    max_rms: float | None, icp_max_dist: float | None,
                    max_points: int, seed: int,
                    up_src=None, up_tgt=None) -> dict | None:
    """Try to register source cloud j onto target cloud i.

    Returns an edge dict (transform maps j local -> i local) or None.  Uses a
    cheap coarse-rotation search (identity, PCA principal-axis alignments,
    yaw grid, then an SO(3) fallback) followed by local ICP on the best few
    hypotheses.
    """
    mt = meta[i]
    ms = meta[j]
    tgt = mt["sample"]
    src = ms["sample"]
    tau_edge = max(
        3.0 * max(mt["spacing"], ms["spacing"]),
        0.003 * max(mt["diag"], ms["diag"]),
        1e-6,
    )
    tau_coarse = max(
        2.5 * max(mt["coarse_spacing"], ms["coarse_spacing"]),
        0.06 * max(mt["diag"], ms["diag"]),
        1e-6,
    )
    pair_seed = (int(seed) * 1000003 + i * 9176 + j * 1009 + 7) % (2 ** 32)

    gravity_used = up_src is not None and up_tgt is not None
    if gravity_used:
        # IMU gravity constrains roll/pitch; only heading (yaw) is unknown.
        rots_a = _gravity_rotation_candidates(up_src, up_tgt, n_yaw=16)
        rots_a = ([np.eye(3)] + rots_a) if len(rots_a) < 16 else rots_a
    else:
        pca_rots = _pca_rotation_candidates(ms["evecs"], mt["evecs"])
        rots_a = _dedupe_rotations(
            [np.eye(3)] + pca_rots + _yaw_rotations(8)
        )
    scores_a = _coarse_rotation_scores(
        rots_a, ms["coarse_centered"], mt["coarse_centered"], tau_coarse
    )
    order_a = sorted(range(len(rots_a)),
                     key=lambda k: (scores_a[k][0], scores_a[k][1]))

    tried_rots: list[np.ndarray] = []
    best_accepted = None
    attempt_counter = 0

    def is_strong(edge) -> bool:
        if edge is None:
            return False
        return (
            edge["overlap"] >= max(0.50, 1.5 * float(min_overlap))
            and edge["rms"] <= 0.15 * tau_edge
        )

    desc_poses, desc_support = _descriptor_pose_candidates(ms, mt, pair_seed)

    def descriptor_support_for(R, t) -> int:
        if desc_support is None:
            return 0
        pred = desc_support["src"] @ R.T + t
        d = np.linalg.norm(pred - desc_support["tgt"], axis=1)
        return int(np.sum(d <= desc_support["tol"]))

    def pose_edge(R, t, icp_rms: float, iterations: int) -> tuple[dict, bool]:
        tf = src @ R.T + t
        met = _edge_metrics(tf, tgt, src, tau_edge)
        accepted = (
            met["inlier_count"] >= 3
            and met["overlap"] >= float(min_overlap)
            and (max_rms is None or met["rms"] <= float(max_rms))
        )
        support = descriptor_support_for(R, t)
        quality = _pair_edge_quality(met["overlap"], met["rms"], tau_edge)
        # Descriptor-consistent correspondences strongly disambiguate surfaces
        # with translational symmetry / partial overlaps.
        quality += 0.05 * min(support, 20)
        base_weight = (max(met["overlap"], 0.05)
                       / max(met["rms"], 0.25 * tau_edge, 1e-9))
        edge = {
            "source": int(j),
            "target": int(i),
            "R": R,
            "t": t,
            "transform": make_transform(R, t),
            "overlap": met["overlap"],
            "source_overlap": met["source_overlap"],
            "target_coverage": met["target_coverage"],
            "inlier_count": met["inlier_count"],
            "rms": met["rms"],
            "icp_rms": float(icp_rms),
            "tau": tau_edge,
            "quality": quality,
            "descriptor_support": int(support),
            "weight": float(base_weight * (1.0 + 0.5 * min(support, 20))),
            "iterations": int(iterations),
            "gravity_used": bool(gravity_used),
            "accepted": bool(accepted),
        }
        return edge, accepted

    def evaluate(R0, init_t=None, known_support: int | None = None):
        nonlocal best_accepted, attempt_counter
        attempt_idx = attempt_counter
        attempt_counter += 1
        choices = []
        # When seeded with an explicit translation (e.g. descriptor RANSAC),
        # keep the seed pose as a candidate: trimmed ICP can drift when a
        # substantial fraction of the clouds does not overlap.
        if init_t is not None:
            e_seed, acc_seed = pose_edge(R0, np.asarray(init_t, dtype=np.float64),
                                         float("inf"), 0)
            choices.append((e_seed, acc_seed))
        res = icp_register(
            src, tgt, max_points=max_points, max_iter=30,
            max_dist=icp_max_dist, init_R=R0, init_t=init_t,
            seed=(pair_seed + 97 * attempt_idx) % (2 ** 32),
        )
        e_icp, acc_icp = pose_edge(res["R"], res["t"], float(res["rms"]),
                                   int(res["iterations"]))
        choices.append((e_icp, acc_icp))
        accepted_choices = [(e, a) for e, a in choices if a]
        if accepted_choices:
            edge, accepted = max(accepted_choices, key=lambda ea: ea[0]["quality"])
        else:
            edge, accepted = choices[-1]
        if accepted and (best_accepted is None
                         or edge["quality"] > best_accepted["quality"]):
            best_accepted = edge
        return edge, accepted

    # Stage 0: local-distance-descriptor pose seeds (handles shifted centroids
    # and partial spatial overlaps with shared geometry).
    for R0, t0, sup0 in desc_poses[:2]:
        tried_rots.append(R0)
        edge0, accepted0 = evaluate(R0, init_t=t0, known_support=sup0)
        if accepted0 and edge0["descriptor_support"] >= 6:
            return edge0
        if is_strong(best_accepted):
            return best_accepted

    # Stage A: identity / PCA / yaw hypotheses.
    n_a = min(2, len(order_a))
    for rank_idx in range(n_a):
        r_idx = order_a[rank_idx]
        R0 = rots_a[r_idx]
        if any(float(np.max(np.abs(R0 - Q))) < 0.02 for Q in tried_rots):
            continue
        tried_rots.append(R0)
        evaluate(R0)
        if is_strong(best_accepted):
            return best_accepted

    # Stage B: broad deterministic SO(3) coverage only when Stage A/descriptor
    # seeds did not yield a convincing edge.
    need_stage_b = (
        best_accepted is None
        or best_accepted["overlap"] < max(0.35, 1.5 * float(min_overlap))
        or best_accepted["rms"] > 0.75 * tau_edge
    )
    if need_stage_b:
        if gravity_used:
            # Denser heading grid; no unconstrained SO(3) search needed.
            cand_rots = _gravity_rotation_candidates(up_src, up_tgt, n_yaw=64)
        else:
            cand_rots = _so3_grid(120)
        rots_b = []
        for R in cand_rots:
            if any(float(np.max(np.abs(R - Q))) < 0.05 for Q in tried_rots):
                continue
            rots_b.append(R)
        scores_b = _coarse_rotation_scores(
            rots_b, ms["coarse_centered"], mt["coarse_centered"], tau_coarse
        )
        order_b = sorted(range(len(rots_b)),
                         key=lambda k: (scores_b[k][0], scores_b[k][1]))
        for rank_idx in range(min(2, len(order_b))):
            R0 = rots_b[order_b[rank_idx]]
            evaluate(R0)

    return best_accepted


def _optimize_pose_graph(nodes: list[int], edges: list[dict],
                         poses: dict[int, np.ndarray], root: int,
                         scale: float) -> tuple[dict[int, np.ndarray], int]:
    """Gauss-Newton pose-graph optimization over 4x4 poses (numpy only).

    Root pose is fixed.  Rotation is perturbed as ``R <- R @ exp(w)`` and
    translation as ``t <- t + d``; finite-difference Jacobians are used because
    the graph is tiny.  Levenberg-Marquardt damping keeps updates stable.
    """
    node_list = sorted(nodes)
    movable = [n for n in node_list if n != root]
    if not movable or not edges:
        return poses, 0
    nvars = 6 * len(movable)
    root_scale = max(float(scale), 1e-6)

    edge_data = []
    for e in edges:
        T = np.asarray(e["transform"], dtype=np.float64)
        edge_data.append((e["target"], e["source"], T[:3, :3], T[:3, 3],
                          math.sqrt(max(float(e["weight"]), 1e-12))))

    def pose_pairs(pose_dict):
        return {n: (pose_dict[n][:3, :3], pose_dict[n][:3, 3])
                for n in node_list}

    def residuals(pairs) -> np.ndarray:
        chunks = []
        for tgt, src, Rm, tm, w in edge_data:
            Rt, tt = pairs[tgt]
            Rs, ts = pairs[src]
            R_pred = Rt.T @ Rs
            R_err = Rm.T @ R_pred
            rot = _so3_log(R_err)
            t_pred = Rt.T @ (ts - tt)
            t_res = t_pred - tm
            chunks.append(np.concatenate(
                [rot * root_scale * w, t_res * w]))
        return np.concatenate(chunks) if chunks else np.zeros(0)

    def retract(pose_dict, delta):
        new = {}
        for n in node_list:
            T = pose_dict[n]
            if n == root:
                new[n] = T
                continue
            k = movable.index(n) * 6
            w = delta[k:k + 3]
            d = delta[k + 3:k + 6]
            Tn = np.eye(4, dtype=np.float64)
            Tn[:3, :3] = T[:3, :3] @ _so3_exp(w)
            Tn[:3, 3] = T[:3, 3] + d
            new[n] = Tn
        return new

    eps = 1e-6
    eps_t = 1e-6 * root_scale
    poses = {n: np.array(poses[n], dtype=np.float64, copy=True) for n in node_list}
    pairs = pose_pairs(poses)
    r0 = residuals(pairs)
    cost = 0.5 * float(r0 @ r0)
    if cost < 1e-20:
        return poses, 0
    lam = 1e-6
    n_iter = 0
    for n_iter in range(1, 31):
        J = np.zeros((len(r0), nvars), dtype=np.float64)
        for p, node in enumerate(movable):
            k = p * 6
            for c in range(3):
                delta = np.zeros(nvars, dtype=np.float64)
                delta[k + c] = eps
                rp = residuals(pose_pairs(retract(poses, delta)))
                J[:, k + c] = (rp - r0) / eps
            for c in range(3):
                delta = np.zeros(nvars, dtype=np.float64)
                delta[k + 3 + c] = eps_t
                rp = residuals(pose_pairs(retract(poses, delta)))
                J[:, k + 3 + c] = (rp - r0) / eps_t
        A = J.T @ J
        g = J.T @ r0
        accepted = False
        new_poses = poses
        new_r = r0
        new_cost = cost
        for _ in range(10):
            try:
                delta = np.linalg.solve(A + lam * np.eye(nvars), -g)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(A + lam * np.eye(nvars), -g,
                                        rcond=None)[0]
            cand = retract(poses, delta)
            r_new = residuals(pose_pairs(cand))
            cost_new = 0.5 * float(r_new @ r_new)
            if np.isfinite(cost_new) and cost_new < cost:
                new_poses = cand
                new_r = r_new
                new_cost = cost_new
                lam = max(lam * 0.5, 1e-9)
                accepted = True
                break
            lam *= 10.0
        if not accepted:
            break
        poses = new_poses
        r0 = new_r
        cost = new_cost
        if float(np.linalg.norm(delta)) < 1e-9:
            break
    return poses, int(n_iter)


def _coerce_cloud_item(item):
    """Return (point dict or None, xyz float64 Nx3) from path/dict/array."""
    if isinstance(item, (str, os.PathLike)):
        pts = _core.read_points(os.fspath(item))
        return pts, _xyz_array(pts)
    if isinstance(item, dict):
        return item, _xyz_array(item)
    xyz = _xyz_array(item)
    return None, xyz.copy()


def _canonical_cloud_dict(pts, xyz: np.ndarray, index: int) -> dict:
    """Build a 9-field canonical point dict for merging an input cloud."""
    n = len(xyz)
    out = {}
    if pts is not None and all(k in pts for k in ("X", "Y", "Z")):
        for k in ("X", "Y", "Z"):
            out[k] = np.asarray(pts[k])[:n]
    else:
        out["X"] = xyz[:, 0].copy()
        out["Y"] = xyz[:, 1].copy()
        out["Z"] = xyz[:, 2].copy()
    defaults = {
        "I": (0.0, np.float32),
        "R": (0, np.uint8),
        "G": (0, np.uint8),
        "B": (0, np.uint8),
        "row": (0, np.int64),
        "col": (0, np.int64),
    }
    for k, (fill, dt) in defaults.items():
        if pts is not None and k in pts:
            out[k] = np.asarray(pts[k])[:n]
        elif k in ("row", "col"):
            out[k] = np.arange(n, dtype=np.int64) if k == "row" \
                else np.zeros(n, dtype=np.int64)
        else:
            out[k] = np.full(n, fill, dtype=dt)
    return out


def _edge_report(edge: dict, poses: dict[int, np.ndarray],
                 tree_edges: set[int]) -> dict:
    T = np.asarray(edge["transform"], dtype=np.float64)
    Rm = T[:3, :3]
    tm = T[:3, 3]
    Tt = poses[edge["target"]]
    Ts = poses[edge["source"]]
    R_pred = Tt[:3, :3].T @ Ts[:3, :3]
    t_pred = Tt[:3, :3].T @ (Ts[:3, 3] - Tt[:3, 3])
    rot_res = _so3_log(Rm.T @ R_pred)
    t_res = t_pred - tm
    return {
        "source": int(edge["source"]),
        "target": int(edge["target"]),
        "transform": T.tolist(),
        "R": Rm.tolist(),
        "t": tm.tolist(),
        "overlap": float(edge["overlap"]),
        "source_overlap": float(edge["source_overlap"]),
        "target_coverage": float(edge["target_coverage"]),
        "inlier_count": int(edge["inlier_count"]),
        "rms": float(edge["rms"]),
        "icp_rms": float(edge["icp_rms"]),
        "quality": float(edge["quality"]),
        "descriptor_support": int(edge.get("descriptor_support", 0)),
        "weight": float(edge["weight"]),
        "iterations": int(edge.get("iterations", 0)),
        "gravity_used": bool(edge.get("gravity_used", False)),
        "in_tree": bool(edge.get("_edge_id") in tree_edges),
        "loop_outlier": bool(edge.get("_loop_outlier", False)),
        "used_in_pose_graph": bool(edge.get("_used_in_pose_graph", False)),
        "residual_rotation_deg": float(math.degrees(np.linalg.norm(rot_res))),
        "residual_translation": float(np.linalg.norm(t_res)),
        "residual_rotation_vector": rot_res.tolist(),
        "residual_translation_vector": t_res.tolist(),
    }


def _global_register_loaded(point_dicts, xyzs, *, max_points: int = 8000,
                            min_overlap: float = 0.15,
                            max_rms: float | None = None,
                            icp_max_dist: float | None = None,
                            loop_closure: bool = True,
                            seed: int = 0, gravity_ups=None) -> dict:
    n = len(xyzs)
    if n == 0:
        raise ValueError("global_register_scans needs at least one cloud")
    max_points = max(int(max_points), 3)
    meta = _build_cloud_meta(xyzs, max_points, seed)
    grav = None
    if gravity_ups is not None:
        grav = [_unit(v) if v is not None else None for v in gravity_ups]
        if len(grav) != n:
            raise ValueError("gravity_ups must have one entry per cloud")

    # 1. Discover and locally register candidate overlapping pairs.
    # A cheap intrinsic-volume + descriptor-histogram prescreen prunes
    # obviously unrelated pairs before descriptor RANSAC/ICP/pose search.
    accepted_edges = []
    candidate_pairs = 0
    prescreened_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            candidate_pairs += 1
            up_i = grav[i] if grav is not None else None
            up_j = grav[j] if grav is not None else None
            if len(meta[i]["sample"]) < 3 or len(meta[j]["sample"]) < 3:
                prescreened_pairs += 1
                continue
            keep_pair, _prescore = _pair_prescreen(meta[i], meta[j])
            if not keep_pair:
                prescreened_pairs += 1
                continue
            edge = _find_pair_edge(
                i, j, meta, min_overlap=min_overlap, max_rms=max_rms,
                icp_max_dist=icp_max_dist, max_points=max_points, seed=seed,
                up_src=up_j, up_tgt=up_i,
            )
            if edge is not None:
                edge["_edge_id"] = len(accepted_edges)
                accepted_edges.append(edge)

    # 2. Connected components (union-find on accepted edges).
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for e in accepted_edges:
        union(e["target"], e["source"])
    comp_map: dict[int, list[int]] = {}
    for i in range(n):
        comp_map.setdefault(find(i), []).append(i)
    comp_groups = sorted((sorted(v) for v in comp_map.values()),
                         key=lambda c: c[0])
    cloud_component = {}
    for cid, clouds in enumerate(comp_groups):
        for c in clouds:
            cloud_component[c] = cid

    # 3. Per component: spanning tree init + optional pose-graph optimization.
    all_poses: dict[int, np.ndarray] = {}
    tree_edge_ids: set[int] = set()
    components_report = []
    optimization_info = {}
    for cid, clouds in enumerate(comp_groups):
        root = clouds[0]
        comp_set = set(clouds)
        comp_edges = [e for e in accepted_edges
                      if e["target"] in comp_set and e["source"] in comp_set]
        # Maximum-quality spanning tree via Kruskal (global edge ordering),
        # then orient/accumulate poses from the component root.
        tree_parent = {c: c for c in clouds}

        def tree_find(a):
            while tree_parent[a] != a:
                tree_parent[a] = tree_parent[tree_parent[a]]
                a = tree_parent[a]
            return a

        comp_tree_ids = set()
        sorted_edges = sorted(
            comp_edges,
            key=lambda e: (-float(e["quality"]), -float(e["overlap"]),
                           float(e["rms"]), int(e["_edge_id"])),
        )
        for e in sorted_edges:
            ra = tree_find(e["target"])
            rb = tree_find(e["source"])
            if ra == rb:
                continue
            tree_parent[rb] = ra
            comp_tree_ids.add(int(e["_edge_id"]))
        adj: dict[int, list[tuple[int, np.ndarray, int]]] = {
            c: [] for c in clouds
        }
        for e in comp_edges:
            if int(e["_edge_id"]) not in comp_tree_ids:
                continue
            T = np.asarray(e["transform"], dtype=np.float64)
            tgt = e["target"]
            src = e["source"]
            adj[tgt].append((src, T, int(e["_edge_id"])))
            adj[src].append((tgt, _pose_inv(T), int(e["_edge_id"])))
        comp_poses = {root: np.eye(4, dtype=np.float64)}
        visited = {root}
        queue = [root]
        qi = 0
        while qi < len(queue):
            cur = queue[qi]
            qi += 1
            for nb, step, _eid in adj[cur]:
                if nb in visited:
                    continue
                visited.add(nb)
                comp_poses[nb] = comp_poses[cur] @ step
                queue.append(nb)
        # Handle any unexpected unvisited nodes (should not happen).
        for c in clouds:
            if c not in comp_poses:
                comp_poses[c] = np.eye(4, dtype=np.float64)
        tree_edge_ids.update(comp_tree_ids)

        scale = max(meta[c]["diag"] for c in clouds)
        # Test non-tree loop edges against the spanning-tree poses and drop
        # grossly inconsistent ones (e.g. false overlaps on symmetric walls).
        opt_edges = []
        for e in comp_edges:
            T = np.asarray(e["transform"], dtype=np.float64)
            if int(e["_edge_id"]) in comp_tree_ids:
                e["_loop_outlier"] = False
                ee = dict(e)
                ee["transform"] = T
                opt_edges.append(ee)
                continue
            Rm = T[:3, :3]
            tm = T[:3, 3]
            Tt = comp_poses[e["target"]]
            Ts = comp_poses[e["source"]]
            R_pred = Tt[:3, :3].T @ Ts[:3, :3]
            t_pred = Tt[:3, :3].T @ (Ts[:3, 3] - Tt[:3, 3])
            rot_res = _so3_log(Rm.T @ R_pred)
            t_res = t_pred - tm
            mismatch = math.hypot(float(np.linalg.norm(rot_res)) * 0.5 * scale,
                                  float(np.linalg.norm(t_res)))
            is_outlier = mismatch > 0.2 * scale
            e["_loop_outlier"] = bool(is_outlier)
            if not is_outlier:
                ee = dict(e)
                ee["transform"] = T
                opt_edges.append(ee)

        opt_iters = 0
        if loop_closure and len(opt_edges) > len(comp_tree_ids):
            comp_poses, opt_iters = _optimize_pose_graph(
                clouds, opt_edges, comp_poses, root, scale)
        used_ids = set()
        if loop_closure:
            used_ids = {int(e["_edge_id"]) for e in opt_edges}
        else:
            used_ids = set(int(x) for x in comp_tree_ids)
        for e in comp_edges:
            e["_used_in_pose_graph"] = int(e["_edge_id"]) in used_ids
        for c in clouds:
            all_poses[c] = comp_poses[c]
        optimization_info[cid] = int(opt_iters)
        components_report.append({
            "index": cid,
            "clouds": list(clouds),
            "root": int(root),
            "size": len(clouds),
            "isolated": len(clouds) == 1,
            "edge_indices": [int(e["_edge_id"]) for e in comp_edges],
            "tree_edge_indices": sorted(int(x) for x in comp_tree_ids),
            "loop_edge_indices": sorted(int(e["_edge_id"]) for e in comp_edges
                                        if e["_edge_id"] not in comp_tree_ids),
            "optimization_iterations": int(opt_iters),
        })

    # 4. Per-edge residuals after global solve and per-cloud RMS.
    edges_report = []
    incident = {i: [] for i in range(n)}
    accepted_incident = {i: [] for i in range(n)}
    for e in accepted_edges:
        er = _edge_report(e, all_poses, tree_edge_ids)
        edges_report.append(er)
        accepted_incident[e["target"]].append(e)
        accepted_incident[e["source"]].append(e)
        if e.get("_used_in_pose_graph", False):
            incident[e["target"]].append(e)
            incident[e["source"]].append(e)

    per_cloud_rms = []
    for i in range(n):
        inc = incident[i]
        if inc:
            wsum = sum(max(int(e["inlier_count"]), 1) for e in inc)
            rms_i = sum(float(e["rms"]) * max(int(e["inlier_count"]), 1)
                        for e in inc) / max(wsum, 1)
        else:
            rms_i = 0.0
        per_cloud_rms.append(float(rms_i))

    pose_list = [all_poses[i].tolist() for i in range(n)]
    per_cloud_report = []
    for i in range(n):
        per_cloud_report.append({
            "index": i,
            "count": int(meta[i]["count"]),
            "finite_count": int(meta[i]["finite_count"]),
            "sampled_count": int(len(meta[i]["sample"])),
            "component": int(cloud_component[i]),
            "root": bool(i == comp_groups[cloud_component[i]][0]),
            "transform": pose_list[i],
            "rms": float(per_cloud_rms[i]),
            "incident_edges": int(len(accepted_incident[i])),
            "used_edges": int(len(incident[i])),
        })

    overlap_graph = {
        "nodes": list(range(n)),
        "edges": [
            {
                "source": int(e["source"]),
                "target": int(e["target"]),
                "overlap": float(e["overlap"]),
                "rms": float(e["rms"]),
                "inlier_count": int(e["inlier_count"]),
                "quality": float(e["quality"]),
                "weight": float(e["weight"]),
            }
            for e in accepted_edges
        ],
    }

    isolated_clouds = [i for i in range(n)
                       if cloud_component[i] is not None
                       and len(comp_groups[cloud_component[i]]) == 1]
    warnings = []
    if isolated_clouds:
        warnings.append(
            f"{len(isolated_clouds)} cloud(s) had no accepted overlap: "
            f"{isolated_clouds}")
    if len(components_report) > 1:
        warnings.append(
            f"registration produced {len(components_report)} disconnected "
            f"component(s); inspect components/isolated_clouds")
    return {
        "poses": pose_list,
        "transforms": pose_list,
        "R": [all_poses[i][:3, :3].tolist() for i in range(n)],
        "t": [all_poses[i][:3, 3].tolist() for i in range(n)],
        "rms": per_cloud_rms,
        "per_cloud": per_cloud_report,
        "edges": edges_report,
        "overlap_graph": overlap_graph,
        "components": components_report,
        "num_components": len(components_report),
        "isolated_clouds": isolated_clouds,
        "warnings": warnings,
        "candidate_pairs": int(candidate_pairs),
        "prescreened_pairs": int(prescreened_pairs),
        "params": {
            "max_points": int(max_points),
            "min_overlap": float(min_overlap),
            "max_rms": None if max_rms is None else float(max_rms),
            "icp_max_dist": None if icp_max_dist is None else float(icp_max_dist),
            "loop_closure": bool(loop_closure),
            "seed": int(seed),
            "gravity_ups_used": bool(grav is not None),
            "prescreen": True,
        },
    }


def global_register_scans(point_sets_or_paths, *, max_points: int = 8000,
                          min_overlap: float = 0.15,
                          max_rms: float | None = None,
                          icp_max_dist: float | None = None,
                          loop_closure: bool = True,
                          seed: int = 0, gravity_ups=None) -> dict:
    """Automatically register multiple scans via overlapping pairs and a pose graph.

    Parameters
    ----------
    point_sets_or_paths:
        Iterable of E57 paths, point dicts (with X,Y,Z), or Nx3 XYZ arrays.
        Clouds do not need to be pre-aligned; each pair is matched
        automatically with local distance-descriptor RANSAC pose seeds plus
        coarse orientation hypotheses (identity, PCA principal-axis signed
        permutations, yaw grid and deterministic SO(3) fallback) followed by
        local :func:`icp_register`.  Local descriptor matches also break
        ambiguity for shifted-centroid partial overlaps and are recorded per
        edge as ``descriptor_support``.
    max_points:
        Per-cloud deterministic subsample used for pairwise registration.
    min_overlap:
        Minimum accepted overlap/inlier fraction for an edge (inliers within
        the adaptive distance threshold divided by the smaller cloud sample
        count, capped at 1).
    max_rms:
        Optional maximum accepted inlier RMS (metres) for an edge.
    icp_max_dist:
        Optional ``max_dist`` passed to each local :func:`icp_register`.
    loop_closure:
        If True (default), run pose-graph Gauss-Newton over all accepted edges
        (tree + loop-closure constraints).  If False, use only the
        maximum-quality BFS spanning tree per component (no loop closure).
    seed:
        Deterministic seed for subsampling and pairwise ICP.

    Returns
    -------
    dict (JSON-friendly where arrays are nested lists):
        ``poses`` / ``transforms``: per-cloud 4x4 local->global transform,
        root cloud of each component is identity.
        ``R`` / ``t``: per-cloud rotation/translation components.
        ``edges``: accepted pair edges mapping ``source`` local -> ``target``
        local, with overlap, inlier_count, rms, weights, tree flag, and
        post-solve rotation/translation residuals.
        ``overlap_graph``: compact accepted-edge graph.
        ``components`` / ``num_components``: connected components; isolated
        clouds appear as size-1 components (not pretended connected).
        ``rms`` / ``per_cloud``: per-cloud RMS (inlier-count-weighted mean of
        incident edge RMS over edges used in the pose graph; 0.0 for isolated
        clouds) and metadata (``incident_edges`` / ``used_edges``).
        Edge entries also carry ``descriptor_support``, ``in_tree``,
        ``loop_outlier`` and ``used_in_pose_graph``: non-tree loop edges that
        are grossly inconsistent with the maximum-quality spanning tree are
        flagged as loop outliers and excluded from optimization.
    """
    items = list(point_sets_or_paths)
    if not items:
        raise ValueError("global_register_scans needs at least one cloud")
    descs, source_map, labels = _expand_source_descriptors(items)
    pts_list = []
    xyz_list = []
    for i, desc in enumerate(descs):
        if desc["kind"] == "e57":
            from .e57read import sample_points
            pts = sample_points(desc["path"], max_points=max_points,
                                seed=seed + 17 * i,
                                scan_index=desc["scan_index"])
            pts_list.append(pts)
            xyz_list.append(_xyz_array(pts))
        elif desc["kind"] == "dict":
            pts = _canonical_stream_dict(desc["pts"])
            pts_list.append(pts)
            xyz_list.append(_xyz_array(pts))
        else:
            xyz = np.asarray(desc["xyz"], dtype=np.float64)
            pts_list.append(None)
            xyz_list.append(xyz)
    rep = _global_register_loaded(
        pts_list, xyz_list, max_points=max_points, min_overlap=min_overlap,
        max_rms=max_rms, icp_max_dist=icp_max_dist,
        loop_closure=loop_closure, seed=seed, gravity_ups=gravity_ups,
    )
    rep["expanded_sources"] = labels
    rep["source_map"] = source_map
    return rep


def merge_scans_global(paths_or_clouds, out_path: str | None = None, *,
                       xml_template_path: str | None = None,
                       stream_output: bool = False,
                       blocks_per_chunk: int = 16,
                       **kwargs):
    """Globally register scans, apply poses, and merge.

    ``paths_or_clouds`` may mix E57 paths (including multi-scan files, which
    expand to one cloud per data3D scan), point dicts and Nx3 arrays.  Paths
    are sampled block-by-block for registration.  With ``stream_output=True``
    and an ``out_path``, the merged E57 is written in a streaming pass
    without loading full clouds; otherwise the merged point dict is returned.
    Extra keyword arguments are passed to :func:`global_register_scans`; the
    merge options ``offset_rows`` and ``offset_cols`` may also be supplied.
    """
    items = list(paths_or_clouds)
    if not items:
        raise ValueError("merge_scans_global needs at least one cloud")
    merge_kwargs = {}
    for key in ("offset_rows", "offset_cols"):
        if key in kwargs:
            merge_kwargs[key] = kwargs.pop(key)
    descs, source_map, labels = _expand_source_descriptors(items)
    max_points = int(kwargs.get("max_points", 8000))
    seed = int(kwargs.get("seed", 0))
    sample_pts = []
    xyzs = []
    for i, desc in enumerate(descs):
        if desc["kind"] == "e57":
            from .e57read import sample_points
            pts = sample_points(desc["path"], max_points=max_points,
                                seed=seed + 17 * i,
                                scan_index=desc["scan_index"],
                                blocks_per_chunk=blocks_per_chunk)
            sample_pts.append(pts)
            xyzs.append(_xyz_array(pts))
        elif desc["kind"] == "dict":
            pts = _canonical_stream_dict(desc["pts"])
            sample_pts.append(pts)
            xyzs.append(_xyz_array(pts))
        else:
            xyz = np.asarray(desc["xyz"], dtype=np.float64)
            sample_pts.append(None)
            xyzs.append(xyz)
    global_report = _global_register_loaded(
        sample_pts, xyzs, **kwargs
    )
    transforms = [np.asarray(T, dtype=np.float64)
                  for T in global_report["transforms"]]
    merged = None
    if stream_output and out_path is not None:
        merged, merge_report = merge_point_clouds_streaming(
            items, transforms=transforms, out_path=out_path,
            xml_template_path=xml_template_path,
            blocks_per_chunk=blocks_per_chunk, **merge_kwargs,
        )
    else:
        clouds = []
        for i, desc in enumerate(descs):
            if desc["kind"] == "e57":
                pts = _core.read_points(desc["path"],
                                        scan_index=desc["scan_index"])
                clouds.append(_canonical_cloud_dict(
                    pts, _xyz_array(pts), i))
            elif desc["kind"] == "dict":
                clouds.append(_canonical_cloud_dict(
                    desc["pts"], _xyz_array(desc["pts"]), i))
            else:
                clouds.append(_canonical_cloud_dict(
                    None, np.asarray(desc["xyz"], dtype=np.float64), i))
        merged, merge_report = merge_point_clouds(
            clouds, transforms=transforms, out_path=out_path,
            xml_template_path=xml_template_path, **merge_kwargs,
        )
    report = dict(merge_report)
    for idx, pc in enumerate(report.get("per_cloud", [])):
        if idx < len(global_report["per_cloud"]):
            gp = global_report["per_cloud"][idx]
            pc["rms"] = gp["rms"]
            pc["component"] = gp["component"]
            pc["incident_edges"] = gp["incident_edges"]
            pc["global_transform"] = gp["transform"]
    report["global"] = global_report
    report["expanded_sources"] = labels
    report["poses"] = global_report["poses"]
    report["transforms"] = global_report["transforms"]
    report["components"] = global_report["components"]
    report["num_components"] = global_report["num_components"]
    report["edges"] = global_report["edges"]
    report["overlap_graph"] = global_report["overlap_graph"]
    report["rms"] = global_report["rms"]
    report["isolated_clouds"] = global_report.get("isolated_clouds", [])
    report["warnings"] = global_report.get("warnings", [])
    return merged, report
