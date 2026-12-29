import numpy as np
import pytest

import blk360tool as b


@pytest.fixture
def sample_points():
    return b.synthetic_points(n=600, seed=7, anomalies=False)


@pytest.fixture
def written_e57(tmp_path, sample_points):
    path = tmp_path / "sample.e57"
    info = b.write_points_e57(str(path), sample_points)
    return path, info
