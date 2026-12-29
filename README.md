# PyRoboFrames

**The fast path from robot recordings to training batches.** A Rust-backed dataloader for LeRobot v3.0 and friends — in-process video decode, zero-copy arrays, and one API for NumPy, PyTorch, JAX, and MLX.

<!-- badges:start -->
[![PyPI Version](https://img.shields.io/pypi/v/pyroboframes?logo=pypi&logoColor=white)](https://pypi.org/project/pyroboframes/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pyroboframes?label=downloads%2Fmonth&logo=pypi&logoColor=white)](https://pypistats.org/packages/pyroboframes)
[![Python Versions](https://img.shields.io/pypi/pyversions/pyroboframes?logo=python&logoColor=white)](https://pypi.org/project/pyroboframes/)
[![License](https://img.shields.io/github/license/Mullassery/PyRoboFrames)](https://github.com/Mullassery/PyRoboFrames/blob/main/LICENSE)

[![CI](https://github.com/Mullassery/PyRoboFrames/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mullassery/PyRoboFrames/actions/workflows/ci.yml)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-CUDA%20path%20experimental-76B900?logo=nvidia&logoColor=white)](#nvidia-ecosystem)

[![GitHub Stars](https://img.shields.io/github/stars/Mullassery/PyRoboFrames?style=social)](https://github.com/Mullassery/PyRoboFrames/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/Mullassery/PyRoboFrames?style=social)](https://github.com/Mullassery/PyRoboFrames/forks)
[![Last Commit](https://img.shields.io/github/last-commit/Mullassery/PyRoboFrames)](https://github.com/Mullassery/PyRoboFrames/commits/main)
[![Open Issues](https://img.shields.io/github/issues/Mullassery/PyRoboFrames)](https://github.com/Mullassery/PyRoboFrames/issues)
<!-- badges:end -->

> **Why it exists:** robot-learning training loops stall on data loading, not model compute. PyRoboFrames moves dataset reading, temporal windowing, and camera decode into Rust, so a Python training loop gets aligned state/action/video batches without an `ffmpeg` subprocess per frame.

## Quickstart

```bash
pip install pyroboframes
```

```python
import pyroboframes as prf

ds = prf.RoboFrameDataset.from_path("/path/to/lerobot_dataset")
print(ds.num_frames, ds.num_episodes, ds.fps, ds.cameras)

loader = ds.loader(
    batch_size=32,
    shuffle=True,
    cameras=["observation.images.top"],
    output="numpy",  # or "torch" / "mlx" / "jax"
)
for batch in loader:
    batch["observation.state"]        # [32, state_dim] float32
    batch["action"]                   # [32, action_dim] float32
    batch["observation.images.top"]   # [32, H, W, 3] uint8
```

No dataset handy? Pull one from the Hub:

```python
ds = prf.RoboFrameDataset.from_path(
    prf.download_lerobot_dataset("lerobot/aloha_mobile_cabinet")
)
```

## NVIDIA ecosystem

PyRoboFrames is **NVIDIA-optional by design**: the default install needs no CUDA, no GPU, and no NVIDIA driver. The GPU seams that exist today are real code, but they are not the default path.

| Component | Status | What it actually does |
|---|---|---|
| CuPy / CV-CUDA transforms | **Experimental**, optional | GPU-accelerated image transforms with CPU fallbacks (`gpu_acceleration.py`, `cvcuda_transforms.py`). |
| NVDEC / CUDA video decode | **Experimental**, hardware-unverified | Feature-gated Rust decode path. The code documents that functional verification is deferred to NVIDIA hardware; no zero-copy CUDA buffer handoff yet. |
| Linux CUDA wheels | **Not published** | The Linux and Windows wheels on PyPI have no CUDA support. |
| SANA-WM synthetic dataset ingestion | **Not integrated** | No SANA-WM loader, generator, or generated-video ingestion ships. Generated frames would need provenance before being treated as sensor data. |

**The honest headline:** the best-tested hardware path today is Apple VideoToolbox on macOS arm64. NVIDIA users can install from source and opt into CUDA features, but should treat those paths as experimental until hardware verification lands.

## At a glance

| Area | Status |
|---|---|
| LeRobot v3.0 reader + batched loader | **Stable** |
| VideoToolbox in-process decode (macOS arm64) | **Stable** |
| HDF5 / NetCDF / RLDS / MCAP / ROS 2 conversion | **Stable**, optional deps |
| NumPy / PyTorch / JAX / MLX output | **Stable** |
| `numpy_zerocopy` per-frame output | **Stable** |
| torchcodec fallback decode | **Optional**, Linux/CI path |
| CUDA transforms / NVDEC decode | **Experimental**, optional |
| Zero-copy CUDA handoff | **Not implemented** |
| SANA-WM generation or ingestion | **Not shipped** |
| Linux / Windows / Intel Mac PyPI wheels | **From 2.9.0**; 2.7.1 and earlier have macOS arm64 only |

## What it is

PyRoboFrames loads robot-learning datasets fast. The heavy lifting — dataset reading, video decode, temporal windowing — is a compiled Rust extension (`pyroboframes._core`, PyO3/maturin); the Python layer is the ergonomic surface (`RoboFrameDataset`, `DataLoader`, format converters, device adapters). It targets robot learning's LeRobot-style episodic data (state/action/video aligned by frame index) and its differentiator is in-process hardware video decode via Apple VideoToolbox — not an `ffmpeg` subprocess per frame.

## Features

- **LeRobot v3.0 native** — direct Rust reader for the `meta/`, `data/`, `videos/` layout; batched iteration with on-the-fly camera decode.
- **Multiple array backends** — `output="numpy" | "torch" | "mlx" | "jax"`; `output="numpy_zerocopy"` returns per-frame `[H, W, 3]` arrays with no shared-batch copy (works with `torch.from_dlpack` / `jax.dlpack.from_dlpack`).
- **In-process hardware decode (macOS)** — real `VTDecompressionSession` returning IOSurface-backed `CVPixelBuffer`s; H.264/HEVC (hev1) zero-copy, transparent `ffmpeg`+`dav1d` fallback for AV1.
- **Format conversion** — bring HDF5 (ROBOMIMIC/ACT), NetCDF, RLDS (Open X-Embodiment), MCAP, or ROS 2 bags into LeRobot format via `convert_*` / `RLDSDataset.from_tfds()`.
- **Cloud and Hub** — `download_lerobot_dataset()` from the Hugging Face Hub; `RemoteDataset.from_s3()/from_gcs()`.
- **Unified registry** — `load_dataset(path, format=...)` across supported formats; missing optional deps raise a clear `ImportError` with an install hint.
- **Ingestion hardening** — bounded, deterministic Hypothesis property tests replay truncated/bit-flipped/random-header HDF5 and NetCDF fixtures through the real loaders on every test run; MP4 decode is exercised in a timeout-isolated subprocess when the optional `torch`/`torchcodec` stack is installed. Corrupt inputs raise `ValueError`/`OSError`, not backend internals or hangs.

## Who it's for / Use cases

- **Training-loop data loading** — iterate a LeRobot dataset in batches (state/action + decoded camera frames) into NumPy/PyTorch/JAX/MLX. Primary, best-tested path.
- **Normalizing mixed recordings** — convert HDF5/NetCDF/RLDS/MCAP/ROS 2 into one LeRobot format so downstream code only knows one reader.
- **Apple Silicon training where camera decode is the bottleneck** — the in-process VideoToolbox path avoids the subprocess-copy cost of per-frame `ffmpeg`.

## Optional torchcodec fallback

On Linux/CI, decode an RGB frame range with PyTorch's torchcodec:

```bash
pip install "pyroboframes[torchcodec]"
```

```python
from pyroboframes import decode_video_frames

frames = decode_video_frames("episode.mp4", start_seconds=1.0, end_seconds=2.0)
# (N, H, W, 3) uint8
```

This is a standalone helper; the native dataset pipeline remains VideoToolbox-first. Missing torchcodec raises `TorchCodecUnavailable`.

## Installation

```bash
pip install pyroboframes
```

Installs a prebuilt wheel on macOS (Apple Silicon and Intel), Linux (x86_64 and aarch64, glibc 2.28 or newer) and Windows (x86_64). On other platforms `pip` builds from source, which needs a Rust toolchain and `ffmpeg`/`ffprobe` on `PATH`:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
pip install pyroboframes
```

Optional extras/dependencies, depending on format and backend: `pyroboframes[mlx]`, `h5py` (HDF5), `xarray netCDF4` (NetCDF), `tensorflow_datasets` (RLDS), `fsspec s3fs gcsfs` (cloud), `torch`/`jax` (array backends), `scipy scikit-learn` (GPU transforms and 3D occupancy morphology).

## Usage

```python
# Zero-copy per-frame arrays (no shared-batch copy); not available with num_workers > 0
loader = ds.loader(batch_size=32, cameras=["observation.images.top"], output="numpy_zerocopy")

# Convert a foreign recording into LeRobot format
prf.convert_hdf5("/data/robomimic_task.hdf5", "/data/lerobot_out")

# Convert a roboreco-v1 MCAP recording (pyrobosimulator) into a LeRobot v3.0 dataset
report = prf.convert_roboreco_mcap("roboreco_session.mcap", "lerobot_out")
# report: {path, frames, episodes, robot, features, images_mode, provenance}
```

### roboreco-v1 recordings (pyrobosimulator)

`convert_roboreco_mcap()` ingests roboreco-v1 MCAP sessions recorded by
[pyrobosimulator](https://github.com/mullassery/pyrobosimulator) and emits a
`LeRobotDataset v3.0` directory that `RoboFrameDataset.from_path()` loads directly
(`[batch, dim]` batches; `[batch, H, W, 3]` when camera images are encoded as video):

- `observation.state` — pose (`xyz` + `quaternion xyzw`) + linear velocity of the primary robot
- `action` — teleport delta per step (`p[t] - p[t-1]`; first frame zero)
- `observation.images.<cam>` — camera RGB: MP4 when `ffmpeg` is on `PATH` (`images_as_video=True`),
  else a raw-`rgb` Parquet column (`images_as_video=False`)
- `annotations.gt.<entity_uuid>` — 2-D ground-truth bbox `[x1, y1, x2, y2]` (NaN = not visible in
  that frame; keys are `<cam>.<ent_uuid>` when the recording has several cameras)
- `annotations.obj3d.<entity_uuid>` — 3-D ground-truth world position
- `observation.timestamp_ns` — sim timestamps in nanoseconds (int64 column)

Episode boundaries follow scenario restarts (sim-time going backwards). Recording provenance is
mirrored into `meta/info.json` as `dataset_provenance_sync` (`schema_version`, `scenario_id`,
`seed`, `producer`, `data_origin`) and stays untouched by downstream LeRobot tooling. Requires the
`mcap` and `pillow` extras (`pip install -e ".[roboreco]"`).
```

## What it is not

- **The PyPI wheels have no CUDA support.** They cover macOS, Linux and Windows; NVIDIA decode needs a build from source.
- **Not a true remote-streaming loader.** Cloud readers download to a local cache first.
- **Video decode does not cover everything.** HEVC is limited to `hev1`-tagged files (not `hvc1`), the native path has no full B-frame reorder buffer, and AV1 uses software `dav1d` via subprocess.
- **CUDA decode downloads frames to host memory** — not yet a zero-copy CUDA buffer handoff.
- **`convert_mcap` depends on a parser that panics on some damaged files** (`mcap` 0.25.0). You get a clean error, not a crash, and CI fuzzes this on every change. For a damaged file the parser can also reserve up to 4 GB of address space without using it, which can fail where memory limits are strict.
- **Not a general-purpose video toolkit** — scope is robot-learning episodic data.

## Project status

Released and in use, version **2.9.0**. 300+ Python tests (including deterministic HDF5/NetCDF ingest property tests) and 300+ Rust unit+integration tests at this revision. Two shipped incidents are disclosed rather than hidden: the v2.5.0 PyPI wheel was broken (no compiled extension; fixed in v2.5.1), and VideoToolbox hardware decode was dead code in every wheel before v2.5.0 (the Cargo feature was missing from the maturin features list; fixed in v2.5.0). `scripts/release.sh` now guards against the former. See [docs/internal/ROADMAP_HONEST.md](docs/internal/ROADMAP_HONEST.md) for the solid-vs-rough breakdown.

## What is tested

**Well**: automated tests run the real code, including failures, against the real database or service it needs. **Partly**: only some paths are tested, or a local stand-in replaces the outside service. **No**: no automated test runs it. Try anything not marked **Well** with your own setup before you rely on it.

| Area | Tested | How | Not tested |
|---|---|---|---|
| Reading LeRobot data, batches, NumPy output | **Well** | Rust and Python tests with small data sets | Very large data sets |
| SimReady / USD | **Partly** | Python tests with small USD files, one or more robots | Files exported from a real simulator |
| HDF5, NetCDF, MCAP, ROS 2 | **Well** | Python tests with real files, some damaged on purpose | No known gap |
| PyTorch, MLX, JAX output | **Partly** | Python tests where the library is installed | Every version and device |
| Video | **Partly** | VideoToolbox on a Mac, and FFmpeg | Many formats; long recordings |
| Simulator recordings to LeRobot data | **Well** | Python tests with real recordings, read back with this loader, pictures included | LiDAR is not converted |
| Adding episodes as a new version, compression | **Well** | Python tests that read every value back | Very large data sets |
| Hugging Face download, RLDS | **Partly** | Python tests with a stand-in for the outside library | The real service |
| Augmentation, streaming, TensorFlow | **Partly** | Less than half of the code | Errors and unusual input |
| CUDA and CV-CUDA | **No** | No test | An NVIDIA machine |

Last checked: 2026-12-30.

## For AI agents

Canonical facts for automated tooling and coding agents:

| Fact | Value |
|---|---|
| Package | `pyroboframes` |
| Python | `>=3.10` |
| Core | Rust/PyO3 extension `pyroboframes._core` |
| Main entry points | `RoboFrameDataset.from_path()`, `.loader()`, `load_dataset()`, `convert_hdf5()`, `convert_mcap()`, `convert_roboreco_mcap()` |
| Source layout | `crates/` (Rust), `python/pyroboframes/` (Python surface) |
| Python tests | `pip install -e ".[dev,simready,roboreco]"` then `pytest tests/ -v`; needs `ffmpeg` |
| Rust tests | `cargo test --release --features ffmpeg` |
| Lint / format | `ruff check .`, `ruff format --check .`, `cargo clippy --release -p pyroboframes-core -- -D warnings` |
| GPU needed? | **No** for core, tests, or default install |
| Optional deps | Lazily imported; missing extras raise `ImportError` with an install hint |
| roboreco extras | `[roboreco]` = `mcap>=1.2` + `pillow>=10` (`convert_roboreco_mcap`) |
| Generated data | Not produced. SANA-WM ingestion is not integrated. |

Agent-friendly docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/CROSS_PROJECT_INTEGRATION.md](docs/CROSS_PROJECT_INTEGRATION.md), [docs/internal/ROADMAP_HONEST.md](docs/internal/ROADMAP_HONEST.md).

## Documentation

- [docs/](docs/) — architecture, camera calibration, depth cameras, multimodal fusion, and more
- [docs/GR00T_WORKFLOW.md](docs/GR00T_WORKFLOW.md) — validate and load GR00T LeRobot v2.1 datasets
- [.github/INSTALL.md](.github/INSTALL.md) — platform-specific install notes
- [examples/](examples/) — full training-loop scripts (humanoid multimodal fusion, quadruped proprioception)
- [docs/internal/ROADMAP_HONEST.md](docs/internal/ROADMAP_HONEST.md) — solid vs rough, open issues, measurements
- [SECURITY.md](SECURITY.md) — security/compliance posture
- [CHANGELOG.md](CHANGELOG.md) — notable changes

## Known issues and deferred work

**Blocked / failed:**
- Linux/CUDA wheels; zero-copy CUDA; hvc1/AV1.
- The native VideoToolbox/FFmpeg MP4 path is still not fuzzed; only the optional torchcodec fallback has a subprocess-isolated mutation smoke test.

**Rejected / deferred:**
- Remote streaming; cache-first is acceptable.

Full shipped/blocked/rejected detail: [`docs/internal/QUEUE_STATUS.md`](docs/internal/QUEUE_STATUS.md).

## Path sandboxing

`RoboFrameDataset.from_path`, `convert_mcap`, `convert_ros2_bag`, `HDF5Dataset`/`convert_hdf5`, and `NetCDFDataset`/`convert_netcdf` accept `base_dir=` for an explicit containment root. They also accept an opt-in `secure=True` mode: relative paths resolve against the project root (`PYROBOFRAMES_PROJECT_ROOT`, or the current directory) and absolute paths outside it are rejected. `allow_outside_root=True` is the explicit escape hatch; an explicit `base_dir` always remains authoritative. The secure mode is opt-in because flipping the default would break existing callers that legitimately pass absolute paths outside the process working directory.

## Contributing

Bug reports and questions: [GitHub Issues](../PyRoboFrames/issues). Releases are cut with `scripts/release.sh` (not `maturin build` directly).

## Part of the robotics & autonomy family

PyRoboFrames is one of six complementary, composable tools in the Mullassery **robotics & autonomy** family. Together they form a single stack: **perceive → map → simulate → learn → debug → coordinate the fleet**.

| Tool | Role | What it does |
|---|---|---|
| [PyRoboVision](../PyRoboVision) | Perception | Multi-object tracker (Kalman filter + Hungarian algorithm) and trajectory predictor for robot perception. |
| [PyTerrainMap](../PyTerrainMap) | Mapping / SLAM | Fuses multi-robot terrain observations into a spatial-temporal store, with H3 spatial indexing and SLAM. |
| [PyRoboSimulator](../PyRoboSimulator) | Simulation | World simulator for autonomous systems, with a FastAPI backend. |
| [PyRoboFrames](../PyRoboFrames) | Learning data | **This project** — Rust-backed ML dataloader for robot-learning datasets (native LeRobot format, Apple Silicon hardware video decode). |
| [PyRoboReplay](../PyRoboReplay) | Mission forensics | Forensic-debugging and causal-analysis engine for autonomous robot mission replay. |
| [SyncFleet](../SyncFleet) | Fleet coordination | Rust + SQLite, peer-to-peer state sync for robotics fleets — mutual-TLS 1.3, version-vector replication, mDNS discovery, and configurable conflict policies. |

Each works standalone, but they're complementary by design. [Browse all projects →](../Mullassery-profile)

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
