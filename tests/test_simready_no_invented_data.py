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
