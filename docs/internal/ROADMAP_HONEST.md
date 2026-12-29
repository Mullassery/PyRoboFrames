# PyRoboFrames — Honest Status

**Current Version:** v2.5.1
**Last Updated:** 2026-09-20
**Status:** Beta. Core LeRobot loading + native macOS video decode are solid and tested;
other formats and distributed/streaming features are real but less battle-tested.

This file exists to say plainly what works, what's rough, and what's aspirational —
`README.md` documents the intended public API; this file is the "have we actually
verified this" companion.

---

## 🟢 Solid (real implementation, real test coverage)

- **LeRobot v3.0 dataset reading** — native Rust core (`crates/pyroboframes-core`).
  Episode indexing, temporal windowing, train/val split, per-feature stats, batch
  loading with worker threads. Extensively covered by `cargo test` (324 unit tests) and
  `pytest` (`tests/test_loader.py`, `test_dataset_loaders.py`, etc. — 331 tests total).
- **VideoToolbox hardware decode (macOS/Apple Silicon)** — a real, in-process
  `VTDecompressionSession`: MP4 demux + `CMSampleBuffer` construction in Rust, decoded
  frames come back as a real IOSurface-backed `CVPixelBuffer`. Not a shell-out to the
  `ffmpeg` CLI (a subprocess boundary can only hand back copied bytes; this stays
  in-process). Handles both H.264 (`avc1`) and HEVC tagged `hev1` (see scope limits).
  Verified on real Apple Silicon hardware: `crates/pyroboframes-core/src/videotoolbox_native.rs`'s
  test module generates real H.264 *and* HEVC clips via `ffmpeg`, decodes each through the
  real `VTDecompressionSession` path, confirms genuine IOSurface backing, and cross-validates
  hardware-decoded pixels against `ffmpeg`'s software decode of the same bitstream.
  **This path was dead code in every published build until v2.5.0** — `pyproject.toml`'s
  `[tool.maturin] features` never included `videotoolbox`, so every wheel actually shipped
  fell back to the `ffmpeg` CLI subprocess decoder on macOS despite this file's test
  coverage; `otool -L` on the built `.so` showed no CoreMedia/CoreVideo/VideoToolbox
  frameworks linked. Fixed by adding it to the feature list — verify yourself with
  `otool -L $(python -c "import pyroboframes,os;print(os.path.join(os.path.dirname(pyroboframes.__file__),'_core.abi3.so'))")`.
  **Known scope limits:**
  - HEVC tagged `hvc1` (a common alternative tag — some encoders default to it over `hev1`)
    isn't supported: the `mp4` crate (0.14.0, its newest published version) doesn't
    recognize `hvc1` sample entries at the track-discovery level at all, before any of
    this module's own code runs. Re-mux/re-encode with `-tag:v hev1` as a workaround.
  - No general B-frame reorder buffer: each `decode_at` call decodes samples in decode
    order from the nearest preceding keyframe through the target sample, then returns
    whichever decoded frame's presentation timestamp is closest to the target. Correct for
    the no-B-frames case and isolated single-frame lookups, not a full streaming-playback
    reorder buffer. A *related* bug existed until v2.5.0 and is now fixed: `decode_at`
    matched the caller's timestamp against raw decode-order sample position instead of
    presentation time, so on any clip where the encoder delays the whole PTS timeline (the
    normal case whenever B-frames are used — visible as the first sample's presentation
    time being nonzero) it could silently return the *wrong or duplicate* frame for nearby
    timestamps. This wasn't caught earlier because it was untested (see the dead-code note
    above) and the existing test fixtures explicitly disabled B-frames
    (`-profile:v baseline`/`-bf 0`) to sidestep the reorder-buffer limitation, which also
    hid this timestamp bug. Regression test:
    `native_decode_handles_pts_offset_from_bframe_reordering`.
- **FFmpeg / NVDEC fallback decode paths** — cross-platform, real (shells out to the
  `ffmpeg` CLI), used when `videotoolbox` isn't available or on Linux.
- **MCAP / ROS2 bag → Parquet conversion** — native Rust, real (not a stub); covered by
  `cargo test` (`mcap::tests`, `rosbag::tests`).
- **HDF5 / NetCDF / RLDS → LeRobot conversion** — real readers using `h5py` / `xarray`+
  `netCDF4` / `tensorflow_datasets` respectively (all optional dependencies; a clear
  `ImportError` is raised if missing, not a silent no-op). Covered by
  `tests/test_hdf5.py`, `test_netcdf.py`, `test_dataset_loaders.py` (RLDS tests
  `importorskip` if `tensorflow_datasets` isn't installed).
- **S3 / GCS dataset access** — real, via `fsspec` + `s3fs`/`gcsfs`. Downloads to a local
  cache directory and reads from there — **this is on-demand local caching, not a true
  zero-copy remote stream.** Construction and error-path tested
  (`tests/test_distributed.py`); a full download round-trip against a real bucket isn't
  exercised by the offline test suite (no test infrastructure for that).
- **Multi-framework array output** — NumPy (default), PyTorch (`device="cpu"/"cuda"/"mps"`),
  MLX, JAX. `pyroboframes.backend`/`transforms`/`unified_outputs` resolve a fallback
  chain (CV-CUDA → MLX → Torch → NumPy) so the same script degrades gracefully across
  hardware.
- **Distributed loading (PyTorch)** — `DistributedSampler`/`DistributedLoader` do real
  episode sharding with no overlap across ranks; unit-tested directly
  (`test_shard_episodes_*`).
- **Quality scoring / augmentation / versioning** — real, dependency-free NumPy/Arrow
  implementations, each with direct test coverage.
- **Masking** (`masking.py`) — **fixed 2026-10-11.** Coverage tracking,
  forward/backward/linear/nearest interpolation, and zero-fill are now real
  implementations over the topic-based `RoboticsDataFrame`, covered by
  `tests/test_masking.py`. See the entry in the "Known gaps" section below for the history
  and for the still-open `filtering.py` sibling.

## 🟡 Real but thinner coverage

- **Ray distributed loading (`RayDistributedLoader`)** — real integration code, but only
  its import/construction path is tested in this repo's offline suite (no `ray` cluster
  in CI). If you rely on this, test it against your own cluster before trusting it.
- **Streaming ingestion (MQTT/Kafka)** — real `MQTTStreamer`/`KafkaStreamer` with a
  thread-safe message buffer and time-windowed alignment; not exercised against a live
  broker in the test suite.
- **3D occupancy grid / LiDAR processing** (`occupancy_3d.py`) — real NumPy
  implementations; the surface-normal computation silently falls back to zero-vectors
  without `scikit-learn` installed (a `UserWarning` is emitted — check for it if you
  depend on real normals, don't just check the return shape).
- **GPU-acceleration transforms** (`gpu_acceleration.py`) — real CuPy/MLX/NumPy paths;
  the `scipy`-backed resize/filter paths work against the package's current
  `numpy>=1.24` floor (no ceiling — see the Dependencies section below; the old
  `scipy<1.13`-under-`numpy==1.24` restriction described here previously was already
  stale as of the caps being removed in v2.5.0).

## 🔴 Known gaps / not done

- **FIXED (2026-10-25): `filtering.py` now filters the real episode index.**
  `EpisodeFilter`/`EpisodeFilterBuilder` accept a `RoboFrameDataset` (via its
  real `episodes` index) or an explicit sequence of episode-metadata
  mappings. They no longer call the nonexistent `num_episodes`/
  `slice(episode_index=...)`/`to_pyarrow()` API. Unknown metadata fields now
  raise `ValueError` instead of silently matching every episode. New
  `tests/test_filtering.py` covers chaining, ranges, membership, reset, the
  builder, dataset-with-`.episodes`, and the clear-error path.
- **FIXED (2026-10-11): `masking.py` was dead code / two no-ops.** Every function called a
  nonexistent episode API, and `interpolate_missing`/`fill_with_zeros` literally returned
  their input unchanged with a "placeholder" comment — despite `docs/MISSING_FEATURES.md`
  marking sparse/masked data as `DONE`. Rewritten against the real topic-based
  `RoboticsDataFrame`; real coverage, interpolation, and zero-fill with
  `tests/test_masking.py` (10 tests). The public API changed from the never-working
  episode-index signature to topic-aware signatures (e.g.
  `MaskedDataFrame.coverage_by_column(topic=None)`,
  `interpolate_missing(df, columns=["topic.column"])`) — nothing could have depended on the
  old signatures since they only ever raised.

- **FIXED (2026-09-29), native VideoToolbox path only: `decode_batch` now actually reuses
  GOP decode state.** `Decoder::decode_batch`'s default trait method still just calls
  `.decode()` once per timestamp (unchanged, still the right default for backends that
  can't do better) — but `VideoToolboxDecoder`'s native path (`crates/pyroboframes-core/src/videotoolbox_native.rs`,
  `NativeVideoToolboxFile::decode_batch_at`) now overrides it for real: requests are
  processed in ascending decode-order, and whenever the next request's target sample is at
  or after the last sample decoded so far in this batch, decoding resumes from there
  instead of walking back to that GOP's keyframe and re-submitting already-decoded samples
  to `VTDecompressionSession` again. Verified two ways: (1) correctness — a real 20-frame,
  2-GOP H.264 test clip decoded via `decode_batch_at` is pixel-identical to calling
  `decode_at` individually per frame, including out-of-order and duplicate-timestamp
  requests; (2) the actual efficiency claim — the batch path submits each of the 20 real
  samples to VideoToolbox exactly once, vs. 110 real submissions (re-decoding each GOP's
  prefix on every request) for the naive per-frame loop over the same 20 timestamps on the
  same clip — a real 5.5x reduction in redundant hardware-decode work on this small test
  clip, and the reduction grows with real-world GOP size (LeRobot-style datasets commonly
  use 30-60+ frame GOPs, where the naive path's redundant work grows roughly quadratically
  with GOP size). This is a synthetic-clip measurement of the underlying redundant-decode
  elimination, not a rerun of the full `lerobot/pusht` frames/sec benchmark below — that
  would need a fresh real-dataset run (blocked on the AV1 gap right below: `pusht` itself
  ships AV1, so re-running the original 59 vs 852 frames/s comparison needs either a
  locally re-encoded H.264 copy, as the original benchmark used, or real AV1 decode
  support) — a natural next step for whoever picks that up.
  - **FIXED (2026-10-05): the ffmpeg-subprocess fallback decoders now also do real
    GOP-reuse batch decoding.** Both `macos_ffmpeg_fallback::VideoToolboxDecoder` (used
    when the native `videotoolbox` feature isn't compiled in, but `ffmpeg` is) and
    `linux::FfmpegDecoder` (the cross-platform CLI decoder) now override `decode_batch`:
    one `ffprobe` metadata-only pass builds a real frame/keyframe index (`probe_frame_index`),
    the batch's covering keyframe-to-last-request span is computed the same way the native
    path's `keyframe_walkback` does, and that whole span is decoded in exactly one
    `ffmpeg` subprocess (`decode_rgb24_sequential`) instead of one independent
    accurate-output-seek subprocess per requested timestamp (what the previous default-trait
    behavior, and `decode_rgb24`'s per-call re-decode-from-the-start-of-the-file semantics,
    actually did -- worse than the native path's prior gap, since every single-frame
    `ffmpeg` invocation re-decoded from frame 0 every time, not just from the nearest
    keyframe). **Verified two ways, for both decoders**: (1) correctness -- a real 20-frame,
    2-GOP (GOP size 10) H.264 test clip decoded via `decode_batch` is pixel-identical to
    calling `decode()` individually per frame; (2) the real efficiency claim, counted via an
    actual `ffmpeg_invocations` counter field incremented at the real `Command::new("ffmpeg")`
    call sites (not inferred from timing): `decode_batch` over all 20 timestamps needs exactly
    1 `ffmpeg` subprocess invocation, vs. 20 for the naive per-frame loop over the same clip.
    See `decode::tests::decode_batch_matches_per_frame_decode_and_reduces_ffmpeg_invocations`
    and `decode::tests::macos_fallback_decode_batch_matches_per_frame_decode_and_reduces_ffmpeg_invocations`.
- **FIXED (2026-09-29): AV1-encoded video, which every current real-world LeRobot v3.0
  dataset on the Hub ships by default, can now actually be opened.** Checked three real,
  unrelated public datasets — `lerobot/pusht`, `lerobot/xarm_lift_medium`,
  `lerobot/aloha_sim_insertion_human` — all three are `av01`; this wasn't a rare edge case,
  it meant the video-decode path, as shipped, couldn't open any current real dataset's
  video without the caller re-encoding it to H.264 first. The native `VTDecompressionSession`
  path (`crates/pyroboframes-core/src/videotoolbox_native.rs`) is fundamentally H.264/HEVC-
  specific — NAL-unit parsing, AVCC/HVCC `CMFormatDescription` construction — and does not
  gain AV1 support; instead, `macos::VideoToolboxDecoder`
  (`crates/pyroboframes-core/src/decode.rs`) now probes the real codec via `ffprobe` and,
  for AV1 files specifically, transparently falls back to a real `ffmpeg` subprocess decode
  (this project's real, working AV1 decoder is `dav1d`, already compiled into the target
  `ffmpeg` builds). H.264/HEVC files are completely unaffected and keep the fast, zero-copy
  native path; AV1 frames land in `FrameBuffer::Owned` (a real copy through the ffmpeg
  pipe) instead of `FrameBuffer::IOSurface`. **Real hardware AV1 decode was tried and does
  not work even on an Apple M5** (verified empirically: `ffmpeg -hwaccel videotoolbox` on a
  real AV1 file fails with "Your platform doesn't support hardware accelerated AV1
  decoding," regardless of the "M3+" expectation) — software decode via `dav1d` is what's
  actually used, and is what's verified below. Requires the `ffmpeg` feature, which the
  real published wheel already enables alongside `videotoolbox` (`pyproject.toml`).
  - **Verified**: a real `libsvtav1`-encoded test clip, decoded through the actual public
    `VideoToolboxDecoder`/`Decoder` API (not a direct call into fallback internals), produces
    pixel-identical output to ffmpeg's own reference decode of the same timestamp, and
    `decode_batch` (which falls back to real per-timestamp decode for AV1 -- no GOP-reuse
    optimization for this path, since that's specific to driving `VTDecompressionSession`
    directly) produces distinct, correct frames across multiple real timestamps.
  - **Still not done**: real hardware AV1 decode (should newer Apple Silicon or a future
    ffmpeg/VideoToolbox pairing actually expose it) and GOP-reuse for the AV1 fallback path
    specifically -- both real, valuable follow-ups, not attempted here. The original
    59 vs. 852 frames/s `lerobot/pusht` benchmark (see the GOP-reuse entry above) hasn't
    been rerun against real un-re-encoded AV1 input; software AV1 decode via subprocess is
    expected to be markedly slower than the native H.264 zero-copy path, not a performance
    win, just a "can open the file at all" fix.
- ~~**True zero-copy array handoff (DLPack, skipping NumPy entirely)**~~ **FIXED
  (2026-10-05), as a new opt-in `output="numpy_zerocopy"` mode.** The default
  `output="numpy"` path's remaining copy (decode buffer → shared `[batch, H, W, 3]`
  array) was correctly diagnosed here as structurally required *as long as the contract
  is one packed array per batch* -- numpy needs contiguous memory, and the source frames
  are independent per-decode buffers. Fixing it for real meant changing that contract:
  `output="numpy_zerocopy"` (`Loader.__next__` in `crates/pyroboframes-py/src/lib.rs`)
  returns each camera's frames as a Python `list` of individually-owned `[H, W, 3]`
  arrays instead of one packed 4D array (nested one level deeper, `list[list[...]]`, for
  the windowed/`delta_timestamps` case). Each frame's `Vec<u8>` (from
  `Frame::to_rgb24_bytes()`) is handed to NumPy via `rust-numpy`'s
  `into_pyarray_bound`/`PyArray::from_owned_array_bound`, which transfers ownership of
  the existing heap allocation into a NumPy-owned capsule rather than copying bytes --
  confirmed via source inspection of the `numpy` crate (`IntoPyArray for Vec<T>`,
  `from_owned_array_bound`'s doc comment: "uses the internal `Vec` ... as the base
  object") and empirically (each returned array's `.base` is a distinct `PySliceContainer`
  object per frame, not a NumPy-allocated buffer or a shared view -- see
  `tests::test_output_numpy_zerocopy_matches_packed_array_and_owns_its_memory`'s
  `base_ids` check). Since NumPy arrays implement `__dlpack__`/`__dlpack_device__`
  (verified: NumPy 2.0.2, `hasattr(arr, '__dlpack__')` is `True`), any
  `torch.from_dlpack`/`jax.dlpack.from_dlpack` consumer gets the same zero-copy property
  transitively, without this crate needing to implement the DLPack C-level protocol
  itself. Verified pixel-identical to the packed-array path for both the non-windowed and
  windowed cases (`tests/test_loader.py`). **Trade-off, stated plainly**: no single
  stacked tensor is produced -- combining `batch_size` independent buffers into one
  contiguous tensor is a real copy no matter which framework performs it, so this mode
  defers that cost to the caller (e.g. an explicit `torch.stack(...)`) instead of paying
  it unconditionally on every batch. **Not implemented for the `num_workers>0` prefetch
  path** (`PrefetchLoader`/`pyroboframes_core::pipeline`), which assembles packed arrays
  via a separate Rust-side background-assembler architecture; passing
  `output="numpy_zerocopy"` with `num_workers>=1` now fails clearly at construction time
  with an explanatory error instead of a confusing downstream one.
- **HEVC decode for `hvc1`-tagged files** in the native VideoToolbox path (see the scope
  limits under VideoToolbox above — `hev1`-tagged HEVC works).
- **Only macOS (Apple Silicon) wheels are published to PyPI.** A new
  `.github/workflows/release.yml` builds Linux x86_64/aarch64, macOS arm64/x86_64,
  and Windows x86_64 wheels plus an sdist on tags and attaches them to the
  GitHub release, but PyPI publishing is still macOS-only until a tagged release
  is run and the artifacts are verified.
- **FIXED in 2.8.0: `mcap_convert`'s fuzz smoke test counts in CI again.** Earlier state (updated 2026-09-19, superseding
  the "CI is red" note below from 2026-09-11) — but the underlying risk to real callers is
  now mitigated, not open. Timeline: the original OOM abort (unbounded allocation in `mcap`
  0.9's parser) was fixed by upgrading to `mcap` 0.25 (`7f0f344`); upgrading also fixed an
  unrelated `parquet` Thrift-decoder panic on a truncated footer by bumping `arrow`/`parquet`
  55→59. That surfaced a **third, different** bug: a `usize`-overflow panic inside `mcap`
  0.25.0's own reader on a malformed length field — a genuine upstream bug with no newer
  `mcap` release available and no public API to bound record-length parsing (`f4cd27e`).
  `mcap::convert()` now wraps its read loop in `catch_unwind`, so real callers get a clean
  `Err` instead of a process abort (verified against the exact crash input). `cargo-fuzz`'s
  harness deliberately calls `process::abort()` on any panic before `catch_unwind` can run,
  so this specific fuzz target's smoke test will keep failing until the bug is fixed
  upstream in [foxglove/mcap](https://github.com/foxglove/mcap) — that's the fuzzer working
  as intended, not a regression. CI (`8447c70`) now treats only this one target's failure as
  a known, warned-but-non-blocking exception; a crash in any of the other 4 targets still
  fails the job. Before `8447c70`, a `set -e` bug meant this target's failure was silently
  masking the other 4 targets from ever running at all — that's fixed too.
- **Fuzz testing covers MCAP/rosbag/Parquet/ROS2 CDR plus bounded HDF5/NetCDF properties;
  native MP4 decode is still unfuzzed.** `crates/pyroboframes-core/fuzz/` (added
  v2.5.0) has 5 targets against adversarially malformed bytes: MCAP, rosbag, Parquet
  data-shard, Parquet episodes, and ROS2 CDR decode (the MCAP target's own OOM crash
  above is exactly the kind of bug this suite exists to catch — it caught one). The
  Python suite now also mutates real HDF5/NetCDF fixtures (truncation, bit flips, random
  headers) with a fixed seed and small case count, asserting clean `ValueError`/`OSError`
  failures and enforcing a wall-clock timeout. MP4 gets a subprocess-isolated torchcodec
  mutation test when the optional stack is installed (otherwise a documented skip); the
  native VideoToolbox/FFmpeg path remains a gap. Path traversal is handled —
  `RoboFrameDataset.from_path`, `convert_mcap`, `convert_ros2_bag`,
  `HDF5Dataset`/`convert_hdf5`, and `NetCDFDataset`/`convert_netcdf` accept an opt-in
  `base_dir` and `secure=True` project-root sandbox with an explicit
  `allow_outside_root=True` escape hatch — see `SECURITY.md`.

## Fixed this release (v2.5.1)

- **The `2.5.0` package published to PyPI was completely non-functional** — a `maturin
  develop` (editable-install) artifact got uploaded instead of a real `maturin build`
  wheel; the file contained no compiled extension and no Python source, just a `.pth`
  pointing at the maintainer's local machine. Every `pip install pyroboframes` resolving
  to `2.5.0` was broken for every user. Fixed and republished as `2.5.1`; see
  `CHANGELOG.md` and `scripts/release.sh` (new — verifies a built wheel actually looks
  like a real package before it's ever uploaded).

## Fixed in v2.5.0

- **VideoToolbox hardware decode shipped as dead code in every prior release** — the
  `videotoolbox` Cargo feature was missing from `pyproject.toml`'s `[tool.maturin]`
  feature list, so every published wheel silently used the `ffmpeg` CLI fallback on macOS
  instead of the real `VTDecompressionSession` path this doc has described as "verified on
  real Apple Silicon hardware" all along (true of the code and its `cargo test` coverage,
  never true of what actually shipped). Fixed; see the VideoToolbox entry above.
- **HEVC decode added** to the native VideoToolbox path (`hev1`-tagged files; see scope
  limits above) — the `mp4` crate's `hvcC` box parser only reads `configurationVersion`
  and discards the VPS/SPS/PPS arrays, so `crates/pyroboframes-core/src/videotoolbox_native.rs::hevc_hvcc`
  is a from-scratch `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15) reader.
- **`decode_at` timestamp bug** (real-world B-frame clips could decode the wrong/duplicate
  frame) — see the VideoToolbox entry above.
- Path traversal, batch-copy perf, and numpy-cap fixes — see `CHANGELOG.md`.

## Fixed in v2.4.0

A round of correctness fixes surfaced during a fresh audit pass — see `CHANGELOG.md` for
full detail. Highlights: `RoboFrameDataset.num_episodes`/`.fps`/`.cameras` were PyO3
*properties*, but several call sites across the public API (`DatasetValidator`,
`EpisodeCache`, `EpisodeFilter`, `MaskedDataFrame`, `DatasetVersion`, every
`distributed.py` entry point, `EpisodeScorer`) called them as *methods*, which crashed
with `TypeError` on first use against a real dataset. `DatasetValidator.validate()`
crashed on every episode (`.dataset.path()` didn't exist — added a real `path` getter).
`transforms.Resize(interpolation="nearest")` crashed on the Torch backend and, once
fixed, was found to also violate its own documented dtype-preservation contract. Also
removed ~700 lines of dead code (`cli_workflow.py`, `server_workflow.py`, two `examples/mcp_*.py`
scripts, an unpackaged top-level `pyroboframes/` directory) that returned hardcoded fake
data and had zero real callers — leftover from an unrelated project template, along with
the README boilerplate from the same source.

---

## Hardware Support

Prebuilt wheels:
- ✅ macOS (Apple Silicon, arm64) — `videotoolbox` feature enabled
- ❌ macOS (Intel) — not published; should build from source with the `ffmpeg` feature
- ❌ Linux (x86_64/aarch64) — not published; build from source (`ffmpeg` feature)
- ❌ Windows — not supported/tested

## Dependencies

Not hard-pinned — floor only (see `pyproject.toml` for the authoritative list):
```
numpy>=1.24
pyarrow>=14
```
Earlier releases pinned `numpy==1.24`/`pyarrow==14` exactly, believed necessary for the
compiled extension's ABI. That was relaxed to a floor in `2804b06`; verified here against
numpy 2.4.6 + pyarrow 25.0.1 (plus modern scipy/scikit-learn/pandas) — full test suite
green (302 passed, 0 failed). `pip install pyroboframes` resolves a mutually-compatible
pair on its own; the only failure mode is manually pinning an old `pyarrow` (pre-numpy-2
ABI) against a numpy>=2 install yourself.

Optional extras (`mlx`, `dev`) and format-specific optional imports (`h5py`, `xarray`,
`netCDF4`, `tensorflow_datasets`, `fsspec`+`s3fs`/`gcsfs`, `torch`, `jax`, `scipy`,
`scikit-learn`) are not hard dependencies — install what you need.

## Technical Debt

Verified 2026-09-20 (clippy/fmt) and 2026-09-21 (cargo audit, ruff) by actually running
the commands below, not by inspection.

- **PARTLY FIXED: CI now runs `cargo clippy -- -D warnings` on `pyroboframes-core`.** At the time of
  this audit, CI never ran `cargo clippy` or `cargo fmt --check`, despite both `CONTRIBUTING.md`
  and `SECURITY.md` telling contributors to run them before opening a PR.
  `.github/workflows/ci.yml` has no lint job at all — only build/test/fuzz-build. Because
  nothing enforces it, real lint debt has accumulated silently:
  `cargo clippy --release --features ffmpeg --all-targets -- -D warnings` fails outright
  with 22 errors in `pyroboframes-core`'s lib and 31 in its lib tests (21 overlap) as of
  this pass, plus more across `phase4_integration_test.rs`/`phase5_integration_test.rs`/
  `phase7_integration_test.rs`/`phase8_integration_test.rs`/`cross_project_integration_test.rs`/
  `integration_test.rs` — roughly 47 distinct warnings crate-wide. Concrete examples:
  - `crates/pyroboframes-core/src/quality.rs:92-97` — manual min/max clamp instead of
    `.clamp(0.0, 1.0)` (clippy: `manual_clamp` — also notes `.clamp()` differs from
    chained `.min().max()` on NaN input, so this isn't purely stylistic).
  - `crates/pyroboframes-core/src/quality.rs:114` — `or_insert_with(Vec::new)` instead of
    `or_default()`.
  - `crates/pyroboframes-core/src/streaming.rs:110-111` — manual `div_ceil` reimplementation.
  - `crates/pyroboframes-core/src/streaming.rs:318` — `assert!(progress >= 50.0 &&
    progress <= 51.0)` instead of a range check.
  - `crates/pyroboframes-core/src/distributed.rs:425` — `assert!(x == false)` instead of
    `assert!(!x)`.
  - `crates/pyroboframes-core/src/feedback.rs:486` — `.get(0).unwrap()` on a `VecDeque`
    instead of `.front()`.
  - `crates/pyroboframes-core/src/intelligence.rs:339,354` and `crates/pyroboframes-core/src/mcp.rs:180`
    — `assert!(x.len() > 0)` instead of `assert!(!x.is_empty())`.
  - Four missing `Default` impls (`ResourceMonitor`, `QualityAssessor`, `DecisionEngine`,
    `DatasetSelector`), several unused variables/imports, two "comparison against
    type::MIN/MAX always true/false" warnings, and a "items after a test module" warning —
    see `cargo clippy --all-targets` output for exact locations, not reproduced in full here.
  This did not block the pass above because it was flagged as documentation/disclosure,
  not a fix-it-now item — plain `cargo clippy` (no `-D warnings`) and `cargo fmt --all --check`
  both pass cleanly, and none of these are correctness bugs in the paths this project's own
  tests exercise. Fixing all of them and then actually adding a `clippy`/`fmt` CI job is real,
  scoped work for a dedicated follow-up session (adding the gate now, before the debt is
  paid down, would immediately turn CI red).
  Re-verified 2026-09-21: still ~47 (22 lib + 31 lib test, 21 overlap), unchanged from the
  2026-09-20 count above — nothing new accumulated between passes.
- **`cargo audit` now runs in CI** (`.github/workflows/ci.yml`'s `security-audit` job,
  added 2026-09-21 with real network access to crates.io's advisory database — the
  2026-09-20 pass above couldn't reach it). It found 2 real vulnerabilities and 3
  unmaintained/unsound warnings in this repo's actual `Cargo.lock`: **RUSTSEC-2025-0020**
  and **RUSTSEC-2026-0177** (both in `pyo3` 0.22.6 — a `PyString::from_object` buffer-
  overflow risk and a missing `Sync` bound on `PyCFunction::new_closure` closures, fixed
  upstream in `pyo3` >=0.24.1 and >=0.29.0 respectively), plus **RUSTSEC-2024-0436**
  (`paste` 1.0.15, unmaintained), **RUSTSEC-2026-0253** and **RUSTSEC-2026-0002** (`lru`
  0.12.5, two unsound-but-not-CVE'd issues around `pop()` panic safety and `IterMut`).
  Fixing the two real vulnerabilities means a `pyo3` major-version migration across the
  entire `pyroboframes-py` binding layer — real, scoped work, not done here. The CI job is
  intentionally non-blocking (`|| true`) until that migration lands, so it surfaces
  results in every run's log without turning CI red today.
- **`ruff check .` reports 446 issues across `python/` and `tests/`, not previously
  audited or documented anywhere in this repo.** No `ruff`/lint CI job exists (only
  `Makefile`'s `make lint` mentions it) and `ruff` isn't in the `dev` extra's checked
  path, so this is silent debt exactly like the clippy findings above. Breakdown (top
  categories): 82 `UP006` (non-PEP585 type hints, e.g. `List[int]` vs `list[int]`), 72
  `F401` (unused imports), 70 `UP045` (non-PEP604 `Optional[X]` vs `X | None`), 52 `I001`
  (unsorted imports), 26 `BLE001` (blind `except:`), 26 `UP035` (deprecated typing
  imports), plus smaller counts of ~20 other rule categories. 312 of the 446 are
  `ruff --fix`-able, but running that unreviewed across the whole package is real,
  scoped cleanup work (and `BLE001`/blind-except findings need actual judgment about
  whether the broad catches are intentional, not a mechanical fix) — not done in this
  pass. Flagged here as documentation/disclosure, matching how the clippy debt above is
  handled.
- **`crates/pyroboframes-core/fuzz/` covers MCAP, rosbag, Parquet (2 targets), and ROS2
  CDR — not MP4, HDF5, or NetCDF.** Those three parsers still assume trusted input; see
  "Known gaps / not done" above.
- No `TODO`/`FIXME`/`XXX` markers found in `crates/` or `python/` as a live gap tracker —
  this project appears to track work in this file and `CHANGELOG.md` instead, which is a
  reasonable substitute as long as both stay current (see the dated corrections above).
