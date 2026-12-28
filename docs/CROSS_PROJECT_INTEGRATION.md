# Working with the other robotics packages

The packages exchange files. None of them imports another, so each installs and works alone.

| From | File | To |
|---|---|---|
| PyRoboSimulator | roboreco-v1 MCAP recording | `convert_roboreco_mcap` |
| PyRoboReplay | roboreco-v1 MCAP recording of an incident | `convert_roboreco_mcap` |
| `convert_roboreco_mcap` | LeRobot v3.0 directory | PyRoboVision `GroundTruthDataset`, PyRoboStudio, any LeRobot trainer |
| `RoboFrameDataset`, `load_dataset` | the same directory | your training loop |

## Convert a recording

```python
import pyroboframes as prf
from pyroboframes.roboreco import convert_roboreco_mcap

report = convert_roboreco_mcap("episode.mcap", "dataset/")
print(report["frames"], report["episodes"], report["skipped_sensors"])

ds = prf.RoboFrameDataset.from_path("dataset/")
for batch in ds.loader(batch_size=32):
    ...
```

Install the readers with `pip install "pyroboframes[roboreco]"`. Camera frames become H.264 video
when ffmpeg is on `PATH`, and raw pixels in the Parquet file otherwise.

## What the dataset carries

| Column | Meaning |
|---|---|
| `observation.state`, `action` | robot pose and twist; position change since the previous frame |
| `observation.images.<camera>` | camera frames |
| `observation.imu.<sensor>`, `observation.gps.<sensor>` | sensor readings, NaN before the first one |
| `observation.depth.<sensor>`, `observation.thermal.<sensor>` | float32 images, stored flat |
| `annotations.obj3d.<entity>` | true position of each entity |
| `annotations.gt.<entity>` or `annotations.gt.<camera>.<entity>` | true 2D box, NaN while hidden |
| `observation.timestamp_ns` | simulation time |

LiDAR scans vary in size, so they stay in the recording and are listed in `skipped_sensors`.

`meta/info.json` adds `dataset_provenance_sync` (scenario, seed, simulator version, data origin) and
`recording_clock`: wall time of a row is `epoch_anchor_ns + observation.timestamp_ns`, the clock
PyRoboStudio and PyRoboReplay use for the same recording.

## Check the whole chain

PyRoboStudio's `scripts/ecosystem/handoff_check.py` runs the real packages against each other, from a
simulator run to the fleet.
