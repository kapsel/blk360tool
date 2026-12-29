"""Optional external-reader interoperability checks (skipped if pye57 absent)."""
import numpy as np
import pytest

import blk360tool as b


def test_pye57_reads_written_e57(tmp_path):
    pye57 = pytest.importorskip("pye57")
    pts = b.synthetic_points(n=300, seed=7, anomalies=False)
    path = tmp_path / "interop.e57"
    b.write_points_e57(str(path), pts, scan_name="interop")
    e57 = pye57.E57(str(path))
    data = e57.read_scan_raw(0)
    assert len(data["cartesianX"]) == 300
    assert np.allclose(data["cartesianX"], pts["X"], atol=1e-5)
    e57.close()
