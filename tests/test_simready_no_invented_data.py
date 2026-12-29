"""SimReady conversion must report missing recordings, never fill them in."""

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from pyroboframes.simready import _joint_position, convert_simready


def _stage(path, positions=None):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(2)
    robot = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(robot)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/elbow").GetPrim()
    if positions is not None:
        attr = joint.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float)
        for t, value in enumerate(positions):
            attr.Set(value, t)
    UsdGeom.Camera.Define(stage, "/Robot/wrist_cam")
    stage.GetRootLayer().Save()
    return stage, joint  # the prim is only valid while the stage is alive


def test_joint_position_is_none_without_recorded_state(tmp_path):
    _stage_ref, joint = _stage(tmp_path / "a.usda")
    assert _joint_position(joint, 0) is None


def test_stage_without_recordings_is_an_error_naming_what_is_missing(tmp_path):
    _stage(tmp_path / "a.usda")
    with pytest.raises(ValueError, match="/Robot/elbow.*/Robot/wrist_cam"):
        convert_simready(str(tmp_path / "a.usda"), str(tmp_path / "out"))


def test_recorded_joint_state_is_read(tmp_path):
    _stage_ref, joint = _stage(tmp_path / "a.usda", positions=[1.5, 2.5, 3.5])
    values = [_joint_position(joint, t) for t in range(3)]
    np.testing.assert_allclose(values, [1.5, 2.5, 3.5])
    report = convert_simready(str(tmp_path / "a.usda"), str(tmp_path / "out"))
    assert report.features_extracted == ["observation.state"]
    assert any("wrist_cam" in w for w in report.warnings)


def test_inspect_and_loader_describe_a_real_stage(tmp_path):
    from pyroboframes._format_registry import SimReadyLoader
    from pyroboframes.simready import SimReadyDataset

    path = str(tmp_path / "a.usda")
    _stage(path)
    info = SimReadyDataset.from_path(path).inspect()
    assert info["articulations"] == ["/Robot"]
    assert info["joints"] == ["/Robot/elbow"]
    assert info["cameras"] == ["/Robot/wrist_cam"]
    assert info["time_codes_in_range"] == [0.0, 1.0, 2.0]

    loader = SimReadyLoader(path)
    assert loader.get_episode_count() == 1
    assert loader.get_metadata()["cameras"] == 1
    assert loader.load_episode(0)["joints"] == ["/Robot/elbow"]
    with pytest.raises(IndexError):
        loader.load_episode(1)


def test_inspect_a_stage_without_a_time_range(tmp_path):
    from pyroboframes.simready import SimReadyDataset

    path = str(tmp_path / "static.usda")
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.Xform.Define(stage, "/Prop")
    stage.GetRootLayer().Save()
    assert SimReadyDataset.from_path(path).inspect()["time_codes_in_range"] == [0.0]


def _rated_stage(path, **rates):
    stage, _joint = _stage(path, positions=[1.5, 2.5, 3.5])
    if "playback" in rates:
        stage.SetFramesPerSecond(rates["playback"])
    if "time_codes" in rates:
        stage.SetTimeCodesPerSecond(rates["time_codes"])
    stage.GetRootLayer().Save()
    return str(path)


@pytest.mark.parametrize(
    "rates, asked, expected",
    [
        ({"playback": 25}, None, 25),
        ({"playback": 30, "time_codes": 60}, None, 60),
        ({"time_codes": 60}, 50, 50),
        ({}, None, 24),  # what USD defines for a file that states no rate
    ],
)
def test_frame_rate_comes_from_the_file_or_the_caller(tmp_path, rates, asked, expected):
    import json

    from pyroboframes.simready import SimReadyDataset

    path = _rated_stage(tmp_path / "a.usda", **rates)
    report = convert_simready(path, str(tmp_path / "out"), fps=asked)
    assert json.loads((tmp_path / "out/meta/info.json").read_text())["fps"] == expected
    assert SimReadyDataset.from_path(path, fps=asked).inspect()["fps"] == expected
    assert any("frame rate" in w for w in report.warnings) == (not rates and asked is None)


def test_impossible_frame_rate_is_refused(tmp_path):
    path = _rated_stage(tmp_path / "a.usda")
    with pytest.raises(ValueError, match="fps must be"):
        convert_simready(path, str(tmp_path / "out"), fps=0)
    assert not (tmp_path / "out").exists()


def test_dataframe_holds_the_recorded_joints(tmp_path):
    from pyroboframes.simready import SimReadyDataset

    path = _rated_stage(tmp_path / "a.usda", time_codes=50)
    frame = SimReadyDataset.from_path(path).to_robotics_dataframe()
    topic = frame["observation.state"]
    np.testing.assert_allclose(topic.column("data[0]"), [1.5, 2.5, 3.5])
    assert list(topic.column("log_time")) == [0, 20_000_000, 40_000_000]
    assert frame.metadata["fps"] == 50


def _robots(path, robots):
    """A stage with a robot per ``{prim path: joints}``; a joint is its positions, or None."""
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(2)
    stage.SetTimeCodesPerSecond(50)
    for robot, joints in robots.items():
        UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(stage, robot).GetPrim())
        for i, positions in enumerate(joints):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"{robot}/joint_{i}").GetPrim()
            if positions is not None:
                name = "state:angular:physics:position"
                attr = joint.CreateAttribute(name, Sdf.ValueTypeNames.Float)
                for t, value in enumerate(positions):
                    attr.Set(value, t)
    stage.GetRootLayer().Save()
    return str(path)


def test_each_robot_gets_its_own_feature(tmp_path):
    import pyarrow.parquet as pq
    from pyroboframes import RoboFrameDataset
    from pyroboframes.simready import SimReadyDataset

    # Different joint counts: the robots cannot share one column.
    path = _robots(
        tmp_path / "a.usda",
        {"/robot_1": [[1, 2, 3]], "/robot_2": [[4, 5, 6], [7, 8, 9]]},
    )
    report = convert_simready(path, str(tmp_path / "out"))
    assert report.features_extracted == ["observation.state.robot_1", "observation.state.robot_2"]

    table = pq.read_table(next((tmp_path / "out/data").rglob("*.parquet")))
    assert table["observation.state.robot_1"].to_pylist() == [[1], [2], [3]]
    assert table["observation.state.robot_2"].to_pylist() == [[4, 7], [5, 8], [6, 9]]
    assert "frames=3" in repr(RoboFrameDataset.from_path(str(tmp_path / "out")))

    frame = SimReadyDataset.from_path(path).to_robotics_dataframe()
    np.testing.assert_allclose(frame["observation.state.robot_2"].column("data[1]"), [7, 8, 9])


def test_robots_with_the_same_name_are_told_apart_by_path(tmp_path):
    path = _robots(tmp_path / "a.usda", {"/left/arm": [[1, 2, 3]], "/right/arm": [[4, 5, 6]]})
    report = convert_simready(path, str(tmp_path / "out"))
    assert report.features_extracted == [
        "observation.state.left.arm",
        "observation.state.right.arm",
    ]


def test_a_robot_without_recordings_does_not_rename_or_hide_the_other(tmp_path):
    path = _robots(tmp_path / "a.usda", {"/robot_1": [[1, 2, 3]], "/robot_2": [None]})
    report = convert_simready(path, str(tmp_path / "out"))
    assert report.features_extracted == ["observation.state.robot_1"]
    assert any("observation.state.robot_2 was not written" in w for w in report.warnings)


def test_a_fixed_joint_does_not_hide_the_moving_ones(tmp_path):
    path = _robots(tmp_path / "a.usda", {"/robot": [[1, 2, 3]]})
    stage = Usd.Stage.Open(path)
    UsdPhysics.FixedJoint.Define(stage, "/robot/mount")
    stage.GetRootLayer().Save()
    report = convert_simready(path, str(tmp_path / "out"))
    assert report.features_extracted == ["observation.state"]
    assert not report.warnings
