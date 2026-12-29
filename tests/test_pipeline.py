import numpy as np
import pytest

import blk360tool as b
from blk360tool import pipeline as PL


def test_filter_presets_have_expected_fields():
    clean = PL.filter_preset_config("clean")
    assert clean["far_cluster_gap"] == 0.5
    assert clean["duplicate_policy"] == "first"
    strict = PL.filter_preset_config("strict")
    assert strict["range_max"] == 30.0
    assert strict["voxel_radius"] is not None
    with pytest.raises(ValueError):
        PL.filter_preset_config("nope")


def test_apply_filter_preset_clean_on_synthetic():
    pts = b.synthetic_points(n=500, seed=3, anomalies=True)
    out, rep = PL.apply_filter_preset(pts, preset="clean")
    assert rep["preset"] == "clean"
    assert rep["output_count"] == len(out["X"])
    assert rep["input_count"] == len(pts["X"])
    assert rep["output_count"] <= 500
    assert "stages" in rep


def test_target_like_heuristic_runs():
    pts = b.synthetic_points(n=300, seed=4, anomalies=False)
    out, rep = PL.apply_target_like_filter(pts, range_roughness=1.0,
                                           intensity_roughness=1.0)
    assert rep["before"] == 300
    assert rep["after"] == len(out["X"])
    assert set(out) >= set(b.REQUIRED_KEYS)


def test_range_preset_keeps_0_6_to_60m_inclusive():
    cfg = PL.filter_preset_config("range")
    assert cfg["range_min"] == 0.6
    assert cfg["range_max"] == 60.0
    pts = b.synthetic_points(n=5, seed=13, anomalies=False)
    pts["X"] = np.array([0.3, 0.6, 10.0, 60.0, 61.0], dtype=np.float32)
    pts["Y"] = np.zeros(5, dtype=np.float32)
    pts["Z"] = np.zeros(5, dtype=np.float32)
    out, rep = PL.apply_filter_preset(pts, preset="range")
    assert rep["preset"] == "range"
    assert np.allclose(out["X"], [0.6, 10.0, 60.0], atol=1e-6)
    assert rep["output_count"] == 3
    assert rep["removed_total"] == 2
    stages = {st["stage"]: st for st in rep["stages"]}
    assert stages["range"]["removed"] == 2
