"""IMU, GPS, depth, thermal and LiDAR messages, and restarts within one recording."""

import base64
import json

import numpy as np
import pytest

pytest.importorskip("mcap")
from mcap.writer import Writer

from pyroboframes import load_dataset
from pyroboframes.roboreco import convert_roboreco_mcap


def _float_image(pixels, unit):
    pixels = np.asarray(pixels, "<f4")
    return {
        "data": base64.b64encode(pixels.tobytes()).decode(),
        "width": pixels.shape[1],
        "height": pixels.shape[0],
        "encoding": "32FC1",
        "unit": unit,
    }


def _record(path, steps):
    """``steps``: (sim time, robot x, {sensor: data}) in recording order."""
    with open(path, "wb") as fh:
        writer = Writer(fh)
        writer.start()
        schema = writer.register_schema("s", "jsonschema", b"{}")
        channels = {}

        def send(topic, log_time, body):
            if topic not in channels:
                channels[topic] = writer.register_channel(topic, "json", schema)
            body = {"provenance": {"scenario_id": "s"}, **body}
            writer.add_message(channels[topic], log_time, json.dumps(body).encode(), log_time)

        send("/roboreco/session", 0, {})
        for i, (t, x, sensors) in enumerate(steps):
            robot = {
                "entity_id": "r",
                "name": "bot",
                "entity_type": "robot",
                "pose": {"position": [x, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
                "dynamic": {"linear_velocity": [0, 0, 0]},
            }
            log_time = 1_000 + i
            send("/roboreco/world/state", log_time, {"sim_time_s": t, "data": {"entities": [robot]}})
            for name, data in sensors.items():
                send(f"/roboreco/sensors/bot/{name}", log_time, {"sim_time_s": t, "data": data})
        writer.finish()


def _imu(z):
    return {"accel": [0, 0, z], "gyro": [1, 2, 3], "quaternion_xyzw": [0, 0, 0, 1]}


def _convert(tmp_path, steps):
    _record(tmp_path / "r.mcap", steps)
    report = convert_roboreco_mcap(str(tmp_path / "r.mcap"), str(tmp_path / "ds"))
    return report, load_dataset(str(tmp_path / "ds"))


def test_every_fixed_size_sensor_becomes_a_column(tmp_path):
    depth = np.arange(6, dtype=np.float32).reshape(2, 3)
    first = {
        "gps": {"lat": 12.9715987, "lon": 77.5945627, "alt": 900.0, "cep_m": 2.0},
        "depth": {"depth": _float_image(depth, "m")},
        "thermal": {"thermal": _float_image(depth + 20, "degC"), "ambient_temp_c": 20},
        "lidar": {"points": [[1, 2, 3]], "ranges": [3.7, None]},
    }
    report, loader = _convert(tmp_path, [(0.0, 0, first), (0.1, 1, {"imu": _imu(9.8)}), (0.2, 2, {})])
    assert report["skipped_sensors"] == ["bot/lidar"]
    rows = loader.load_episode(0)
    imu = rows["observation.imu.imu"]
    assert np.isnan(imu[0]).all(), "no reading yet"
    np.testing.assert_allclose(imu[2], [0, 0, 9.8, 1, 2, 3, 0, 0, 0, 1], rtol=1e-6)
    np.testing.assert_allclose(rows["observation.gps.gps"][2, :2], [12.9715987, 77.5945627], atol=1e-9)
    np.testing.assert_array_equal(rows["observation.depth.depth"][0].reshape(2, 3), depth)
    np.testing.assert_array_equal(rows["observation.thermal.thermal"][1].reshape(2, 3), depth + 20)
    info = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())
    assert info["features"]["observation.depth.depth"]["shape"] == [2, 3]


def test_a_restart_does_not_mix_episodes(tmp_path):
    steps = [
        (0.0, 0, {"imu": _imu(1)}),
        (0.1, 5, {"imu": _imu(2)}),
        (0.0, 0, {}),
        (0.1, 1, {"imu": _imu(4)}),
    ]
    report, loader = _convert(tmp_path, steps)
    assert report["episodes"] == 2
    one, two = loader.load_episode(0), loader.load_episode(1)
    np.testing.assert_array_equal(one["observation.imu.imu"][:, 2], [1, 2])
    assert np.isnan(two["observation.imu.imu"][0]).all()
    assert two["observation.imu.imu"][1, 2] == 4
    np.testing.assert_array_equal(one["action"][:, 0], [0, 5])
    np.testing.assert_array_equal(two["action"][:, 0], [0, 1])
    np.testing.assert_array_equal(two["frame_index"].ravel(), [0, 1])
