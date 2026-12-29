import numpy as np
import blk360tool as b


def test_transform_and_fit_rigid_and_merge(tmp_path):
    pts = b.synthetic_points(n=400, seed=11, anomalies=False)
    xyz = np.stack([pts["X"], pts["Y"], pts["Z"]], axis=1).astype(np.float64)
    R = b.rot_z(0.08)
    t = np.array([0.2, -0.1, 0.05])
    src = xyz
    dst = src @ R.T + t
    R2, t2, rms = b.fit_rigid_transform(src, dst)
    assert rms < 1e-4
    assert np.allclose(R2, R, atol=1e-4)
    assert np.allclose(t2, t, atol=1e-4)
    moved = b.transform_points(pts, R, t)
    assert np.allclose(moved["X"], dst[:, 0], atol=1e-4)
    assert np.array_equal(moved["R"], pts["R"])
    icp = b.icp_register(src, dst, max_points=400, max_iter=10)
    assert "R" in icp and "t" in icp and icp["rms"] < 0.05
    merged, rep = b.merge_point_clouds(
        [pts, pts], out_path=str(tmp_path / "merged.e57"))
    assert len(merged["X"]) == 800
    assert rep["per_cloud"][0]["count"] == 400
    assert b.inspect_e57(str(tmp_path / "merged.e57"), decode=False)["ok"]


def test_global_register_two_clouds_synthetic():
    pts = b.synthetic_points(n=600, seed=5, anomalies=False)
    R = b.rot_z(0.15)
    t = np.array([0.5, -0.2, 0.1])
    import copy
    moved = b.transform_points(pts, R, t)
    rep = b.global_register_scans([pts, moved], max_points=600,
                                  min_overlap=0.05, loop_closure=False)
    assert rep["num_components"] == 1
    assert len(rep["poses"]) == 2
    merged, mrep = b.merge_scans_global([pts, moved], max_points=600,
                                        min_overlap=0.05, loop_closure=False)
    assert len(merged["X"]) == 1200
