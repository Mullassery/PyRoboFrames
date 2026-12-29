"""PointCloud reads NumPy files of points and refuses what is not points."""

import numpy as np
import pytest

from pyroboframes._core import PointCloudPy


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(6, 3), (2, 3, 3)])
@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_points_round_trip(tmp_path, dtype, shape, version):
    points = np.linspace(-1.5, 20, 18, dtype=dtype).reshape(shape)
    path = tmp_path / "cloud.npy"
    with open(path, "wb") as f:
        np.lib.format.write_array(f, points, version=version)
    cloud = PointCloudPy.load(str(path))
    assert cloud.len == 6
    np.testing.assert_allclose(np.asarray(cloud.points()), points.reshape(-1, 3), rtol=1e-6)


@pytest.mark.parametrize(
    "array, reason",
    [
        (np.zeros((4, 5), np.float32), "intrinsics"),
        (np.zeros((4, 3), np.int16), "float32"),
        (np.asfortranarray(np.ones((4, 3), np.float32)), "Fortran"),
    ],
)
def test_other_arrays_are_refused(tmp_path, array, reason):
    path = tmp_path / "x.npy"
    np.save(path, array)
    with pytest.raises(ValueError, match=reason):
        PointCloudPy.load(str(path))


def test_a_cut_off_file_is_refused(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, np.ones((4, 3), np.float32))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="does not fit"):
        PointCloudPy.load(str(path))
