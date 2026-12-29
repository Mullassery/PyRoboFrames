"""``to_robotics_dataframe`` returns what the file holds, episode by episode."""

import numpy as np
import pytest

STATE = np.arange(10, dtype=np.float32).reshape(5, 2)


def _check(frame, topic):
    table = frame[topic]
    np.testing.assert_allclose(table.column("data[1]"), STATE[:, 1])
    assert list(table.column("episode_index")) == [0, 0, 0, 1, 1]
    assert list(table.log_time) == [0, 20_000_000, 40_000_000, 60_000_000, 80_000_000]
    assert frame.metadata["assumed_fps"] == 50


def test_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    from pyroboframes.hdf5 import HDF5Dataset

    path = str(tmp_path / "a.h5")
    with h5py.File(path, "w") as f:
        f["demo_0/obs/state"] = STATE[:3]
        f["demo_1/obs/state"] = STATE[3:]
    _check(HDF5Dataset.from_path(path).to_robotics_dataframe(fps=50), "obs.state")


def test_netcdf(tmp_path):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from pyroboframes.netcdf import NetCDFDataset

    path = str(tmp_path / "a.nc")
    xr.Dataset({"state": (("time", "joint"), STATE)}).to_netcdf(path)
    dataset = NetCDFDataset.from_path(path, episode_breaks=np.array([3]))
    _check(dataset.to_robotics_dataframe(fps=50), "state")


def test_features_of_unequal_length_are_an_error():
    from pyroboframes.dataframe import RoboticsDataFrame

    with pytest.raises(ValueError, match="'b' has 4 frames"):
        RoboticsDataFrame.from_arrays({"a": STATE, "b": STATE[:4]}, [5], 30.0)
