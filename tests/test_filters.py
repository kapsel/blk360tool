import numpy as np

import blk360tool as b


def test_synthetic_anomaly_filter_invariants():
    sp = b.synthetic_points(n=1000, seed=1, anomalies=True)
    assert len(sp["X"]) == 1019  # 1000 + 5+7+6+1 injected anomalies

    cfg = b.default_filter_config(
        range_min=0.01, range_max=25.0, drop_zero_intensity=True,
        far_cluster_gap=0.5, duplicate_policy="first",
    )
    fp, rep = b.apply_filters(sp, cfg)
    assert rep["input_count"] == 1019
    assert rep["output_count"] == len(fp["X"])
    assert rep["removed_total"] > 0
    assert rep["removed_total"] == 1019 - len(fp["X"])

    r = b.point_range(fp)
    assert float(r.max()) <= 25.0
    assert float(r.min()) >= 0.01
    assert int((fp["I"] == 0).sum()) == 0

    st = b.point_stats(fp)
    assert st["duplicates"]["duplicate_points"] == 0


def _duplicate_points():
    n = 100
    rng = np.random.default_rng(0)
    row = np.arange(n, dtype=np.int64)
    col = np.zeros(n, dtype=np.int64)
    row[1] = row[2] = row[3] = 5
    col[1] = col[2] = col[3] = 5
    row[10] = row[11] = 7
    col[10] = col[11] = 7
    return b.normalize_points({
        "X": rng.normal(size=n).astype("<f4"),
        "Y": rng.normal(size=n).astype("<f4"),
        "Z": rng.normal(size=n).astype("<f4"),
        "I": rng.uniform(0, 1, size=n).astype("<f4"),
        "R": rng.integers(0, 256, n, dtype=np.uint8),
        "G": rng.integers(0, 256, n, dtype=np.uint8),
        "B": rng.integers(0, 256, n, dtype=np.uint8),
        "row": row,
        "col": col,
    })


def test_duplicate_policies_exact_counts():
    dp = _duplicate_points()
    expected = {"none": 100, "first": 97, "last": 97, "mean": 97, "drop_all": 95}
    for policy, count in expected.items():
        out, rep = b.apply_duplicate_policy(dp, policy)
        assert len(out["X"]) == count, policy
        assert rep["removed"] == 100 - count


def test_duplicate_mean_averages_values():
    dp = _duplicate_points()
    out, _ = b.apply_duplicate_policy(dp, "mean")
    # (5,5) had points 1,2,3: row/col preserved, mean position
    mask = (out["row"] == 5) & (out["col"] == 5)
    assert mask.sum() == 1
    assert np.isclose(out["X"][mask][0], dp["X"][[1, 2, 3]].mean(), atol=1e-5)


def test_voxel_radius_outlier_removal_exact():
    g = np.mgrid[0:10, 0:10, 0:10].reshape(3, -1).T.astype(np.float64) * 0.1
    X = np.concatenate([g[:, 0], [10.0]]).astype("<f4")
    Y = np.concatenate([g[:, 1], [10.0]]).astype("<f4")
    Z = np.concatenate([g[:, 2], [10.0]]).astype("<f4")
    n = len(X)
    dense = b.normalize_points({
        "X": X, "Y": Y, "Z": Z,
        "I": np.ones(n, dtype="<f4"),
        "R": np.zeros(n, np.uint8), "G": np.zeros(n, np.uint8),
        "B": np.zeros(n, np.uint8),
        "row": np.arange(n, dtype=np.int64),
        "col": np.zeros(n, dtype=np.int64),
    })
    out, rep = b.apply_filters(
        dense, b.default_filter_config(voxel_radius=0.15, voxel_min_neighbors=2)
    )
    assert len(out["X"]) == 1000
    assert 10.0 not in set(float(v) for v in out["X"])
    assert rep["stages"][-1]["stage"] == "voxel_radius"
    assert rep["stages"][-1]["removed"] == 1


def test_range_mad_and_far_cluster_filters():
    pts = b.synthetic_points(n=200, seed=3, anomalies=False)
    # Push a handful of points far away in Z to form a separate cluster.
    pts["Z"][:10] = 50.0
    out, rep = b.apply_filters(
        pts, b.default_filter_config(far_cluster_gap=0.5)
    )
    names = {s["stage"]: s for s in rep["stages"]}
    assert "far_clusters" in names
    assert names["far_clusters"]["removed"] >= 10
    assert float(b.point_range(out).max()) < 50.0

    far, _ = b.apply_filters(
        out, b.default_filter_config(range_mad_k=3.0, require_finite=True)
    )
    assert len(far["X"]) <= len(out["X"])
    med = float(np.median(b.point_range(out)))
    assert float(b.point_range(far).max()) >= med


def test_point_stats_and_compare_exact_replay():
    sp = b.synthetic_points(n=300, seed=2, anomalies=False)
    st = b.point_stats(sp)
    assert st["count"] == 300
    assert st["finite_count"] == 300
    assert "buckets" in st["range_m"]
    assert st["grid"]["total_cells"] == (int(sp["row"].max()) + 1) * (int(sp["col"].max()) + 1)

    cmp = b.compare_points(sp, sp)
    assert cmp["pass"]["exact_replay"] is True
    assert cmp["pass"]["direct_rgb_exact"] is True
