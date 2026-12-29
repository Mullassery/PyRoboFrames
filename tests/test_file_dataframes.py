"""``to_robotics_dataframe`` returns what the file holds, episode by episode."""

import numpy as np
import pytest

STATE = np.arange(10, dtype=np.float32).reshape(5, 2)


def _check(frame, topic):
    table = frame[topic]
    np.testing.assert_allclose(table.column("data[1]"), STATE[:, 1])
    assert list(table.column("episode_index")) == [0, 0, 0, 1, 1]
    assert list(table.log_time) == [0, 20_000_000, 40_000_000, 60_000_000, 80_000_000]
    assert frame.metadata["fps"] == 50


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


def _written_fps(out):
    import json

    return json.loads((out / "meta" / "info.json").read_text())["fps"]


@pytest.mark.parametrize("stated, asked, expected", [(20, None, 20), (20, 50, 50), (None, None, 30)])
def test_hdf5_step_rate(tmp_path, stated, asked, expected):
    import json

    h5py = pytest.importorskip("h5py")
    from pyroboframes.hdf5 import HDF5Dataset, convert_hdf5

    path = str(tmp_path / "a.h5")
    with h5py.File(path, "w") as f:
        f["data/demo_0/actions"] = STATE
        if stated:
            f["data"].attrs["env_args"] = json.dumps({"env_kwargs": {"control_freq": stated}})
    report = convert_hdf5(path, str(tmp_path / "out"), fps=asked)
    assert _written_fps(tmp_path / "out") == expected
    assert any("30 fps assumed" in w for w in report.warnings) == (expected == 30)
    assert HDF5Dataset(path).to_robotics_dataframe(fps=asked).metadata["fps"] == expected


DATES = np.datetime64("2026-01-01", "ns") + np.array([0, 20, 40, 5000, 5020]) * np.timedelta64(1, "ms")


@pytest.mark.parametrize(
    "times, units, asked, expected",
    [
        (DATES, None, None, 50),  # the 5 s pause is between episodes
        (np.arange(5) * 0.1, "s", None, 10),
        (np.arange(5) * 0.1, "s", 25, 25),
        (np.arange(5), None, None, 30),  # no unit: could be anything
    ],
)
def test_netcdf_step_rate(tmp_path, times, units, asked, expected):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    from pyroboframes.netcdf import NetCDFDataset, convert_netcdf

    path = str(tmp_path / "a.nc")
    data = xr.Dataset({"state": (("time", "joint"), STATE)}, coords={"time": times})
    if units:
        data["time"].attrs["units"] = units
    data.to_netcdf(path)
    breaks = np.array([3])
    report = convert_netcdf(path, str(tmp_path / "out"), episode_breaks=breaks, fps=asked)
    assert _written_fps(tmp_path / "out") == pytest.approx(expected)
    assert any("30 fps assumed" in w for w in report.warnings) == (expected == 30)
    frame = NetCDFDataset(path, episode_breaks=breaks).to_robotics_dataframe(fps=asked)
    assert frame.metadata["fps"] == pytest.approx(expected)


def test_impossible_step_rate_is_refused(tmp_path):
    h5py = pytest.importorskip("h5py")
    from pyroboframes.hdf5 import convert_hdf5

    path = str(tmp_path / "a.h5")
    with h5py.File(path, "w") as f:
        f["demo_0/actions"] = STATE
    with pytest.raises(ValueError, match="fps must be"):
        convert_hdf5(path, str(tmp_path / "out"), fps=0)
