# CascadeTree Phase 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Split implementation between Antigravity CLI (`agy-delegate`) in orchestrator mode (Neon `gemini-pro-orchestrator-neon` for heavy work, Helium `gemini-helium-high` for sidekick tasks) and Claude Code CLI (`claude-delegate`, `opus` with `effort=high`). Do not use Devin CLI. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the Phase 0 CascadeTree core engine (`device`, `ingest`, `tree`, `eval`, and `cli`) so we can run the SoccerTrack v2 3-way ablation, shortcut red-team check, and non-football generality test before building any Phase 1 UI.

**Architecture:** Encode raw video windows or images once through a pluggable frozen `Encoder` (SigLIP 2 or V-JEPA 2) on AMD ROCm, NVIDIA CUDA, MPS, or CPU, cache `float16` vectors in a local SQLite + NumPy `FeatureStore`, and train calibrated per-node decision heads in under 2 seconds with neighbor-window lookahead (`t+1`, `t+2`), soft probability routing, and temporal NMS deduplication.

**Tech Stack:** Python 3.11+, PyTorch (ROCm / CUDA / MPS / CPU), NumPy, scikit-learn, PyYAML, OpenCV (`opencv-python-headless`) or `av`, `transformers`, `pytest`.

## Global Constraints

- **License & Open Source:** Apache-2.0. Keep all code clean, modular, and self-hosted.
- **Data Privacy (Hard Rule):** NEVER read, copy, reference, or commit anything from `/workspace/saff-plus-matches/` (strictly private; Match 3 `Jerash FC vs Jubbah Club.mp4` is a frozen holdout). Use only open-access SoccerTrack v2, public CC-BY media, or deterministic synthetic fixtures.
- **Multi-Device Support:** Every CLI and Python entrypoint supports `--device auto|rocm|cuda|mps|cpu` (explicitly tested for AMD RX 7900 XT ROCm detection via `torch.version.hip`, NVIDIA CUDA via `torch.version.cuda`, MPS, and CPU fallback).
- **Leak-Free Evaluation:** Splits must be strictly video-level (`set(train_videos).isdisjoint(val_videos)` and `isdisjoint(test_videos)`). Random window splitting is forbidden.
- **Continuous GitHub Commits & Pushes:** Commit after every passing task and push to GitHub so work is never lost.
- **CPU Politeness on This Box:** Keep local box CPU threads bounded (`--threads 2` or `4`) while other background jobs run on the shared 8-core Xeon.

---

## File Structure

- `pyproject.toml` - Package metadata, dependencies, `cascadetree` console script entrypoint, pytest config.
- `src/cascadetree/__init__.py` - Package version and public exports.
- `src/cascadetree/device.py` - Device resolver (`auto|rocm|cuda|mps|cpu`) with ROCm (`torch.version.hip`) vs CUDA detection and dtype helper.
- `src/cascadetree/ingest/slicer.py` - `WindowSpec`, raw video sliding-window frame extractor, and image folder loader.
- `src/cascadetree/ingest/encoders.py` - `Encoder` protocol, `DummyEncoder`, `SigLIP2Encoder` (mean + temporal diff pooling), and `VJEPA2Encoder` (GPU).
- `src/cascadetree/ingest/croppers.py` - `Cropper` protocol, `TrackBBoxCropper` (dual-view ROI), and `MaskSubjectCropper` (red-team shortcut ablation).
- `src/cascadetree/ingest/store.py` - `FeatureStore` backed by SQLite metadata + `float16` NumPy memmap with safe same-video offset lookahead (`offsets=[0, 1, 2]`).
- `src/cascadetree/tree/schema.py` - YAML/JSON `TreeConfig` and `NodeSpec` parser and DAG validator.
- `src/cascadetree/tree/heads.py` - `NodeHead` protocol, `CalibratedLogRegHead`, `CalibratedMLPHead`, and head factory.
- `src/cascadetree/tree/nms.py` - `temporal_nms` for deduplicating overlapping window detections within `+/- tolerance_sec`.
- `src/cascadetree/tree/cascade.py` - `CascadeTreeModel` supporting `flat`, `hard`, and `soft` routing modes, training, and inference.
- `src/cascadetree/eval/splits.py` - Strict `VideoSplitter` enforcing zero video overlap across train/val/test.
- `src/cascadetree/eval/metrics.py` - Temporal event matcher (`+/- 1.0s`), Stage 1 recall/precision, per-node & end-to-end Macro F1.
- `src/cascadetree/eval/active_learning.py` - Uncertainty (margin/entropy) vs random label-efficiency curve runner (`50 / 150 / 500` labels).
- `src/cascadetree/eval/benchmark.py` - Phase 0 3-way ablation (`flat` vs `hard` vs `soft`) + subject-masking shortcut ablation + JSON report writer.
- `src/cascadetree/cli.py` - `cascadetree` CLI (`device-info`, `ingest`, `train`, `predict`, `eval`).
- `tests/test_device.py`, `tests/test_ingest.py`, `tests/test_tree.py`, `tests/test_eval.py`, `tests/test_cli.py`.

---

### Task 1: Project Scaffold and Multi-Backend Device Resolver (`rocm|cuda|mps|cpu`)

**Files:**
- Create: `pyproject.toml`
- Create: `src/cascadetree/__init__.py`
- Create: `src/cascadetree/device.py`
- Create: `tests/test_device.py`

**Interfaces:**
- Produces:
  - `DeviceInfo(backend: Literal["rocm", "cuda", "mps", "cpu"], torch_device: str, dtype: str, name: str)`
  - `resolve_device(requested: str = "auto") -> DeviceInfo`

- [ ] **Step 1: Create `pyproject.toml` and `src/cascadetree/__init__.py`**

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "cascadetree"
version = "0.1.0"
description = "Open-source cascading decision-tree engine for raw video and images"
readme = "README.md"
license = {text = "Apache-2.0"}
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "scikit-learn>=1.4",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
vision = ["torch>=2.3", "transformers>=4.46", "opencv-python-headless>=4.9", "pillow>=10.0"]
dev = ["pytest>=8.0"]

[project.scripts]
cascadetree = "cascadetree.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Write the failing test in `tests/test_device.py`**

```python
import pytest
from cascadetree.device import resolve_device


def test_resolve_cpu_explicit():
    info = resolve_device("cpu")
    assert info.backend == "cpu"
    assert info.torch_device == "cpu"
    assert info.dtype == "float32"


def test_resolve_rocm_detection(monkeypatch):
    class FakeVersion:
        hip = "6.2.41133"
        cuda = None

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_name(idx=0):
            return "AMD Radeon RX 7900 XT"

    class FakeTorch:
        version = FakeVersion()
        cuda = FakeCuda()

    info = resolve_device("rocm", _torch=FakeTorch)
    assert info.backend == "rocm"
    assert info.torch_device == "cuda"
    assert info.dtype == "bfloat16"
    assert "7900 XT" in info.name


def test_resolve_rocm_missing_raises(monkeypatch):
    class FakeVersion:
        hip = None
        cuda = None

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        version = FakeVersion()
        cuda = FakeCuda()

    with pytest.raises(RuntimeError, match="ROCm"):
        resolve_device("rocm", _torch=FakeTorch)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_device.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'cascadetree'`

- [ ] **Step 4: Implement `src/cascadetree/device.py`**

Implement `DeviceInfo` dataclass and `resolve_device(requested: str = "auto", _torch=None) -> DeviceInfo` supporting `auto`, `rocm`, `cuda`, `mps`, and `cpu`. In `auto` mode check `rocm` (`torch.version.hip` + `torch.cuda.is_available()`), then `cuda` (`torch.version.cuda` + `torch.cuda.is_available()`), then `mps`, then `cpu`. Raise a `RuntimeError` with the ROCm wheel install URL when `rocm` is explicitly requested without ROCm PyTorch.

- [ ] **Step 5: Run tests and commit**

Run: `pytest tests/test_device.py -v`
Expected: PASS (all 3 tests)

```bash
git add pyproject.toml src/cascadetree/__init__.py src/cascadetree/device.py tests/test_device.py
git commit -m "feat: scaffold cascadetree package and multi-backend device resolver (ROCm/CUDA/MPS/CPU)"
```

---

### Task 2: FeatureStore and Ingest Slicer + Pluggable Encoders

**Files:**
- Create: `src/cascadetree/ingest/__init__.py`
- Create: `src/cascadetree/ingest/slicer.py`
- Create: `src/cascadetree/ingest/encoders.py`
- Create: `src/cascadetree/ingest/store.py`
- Create: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `resolve_device` from `cascadetree.device`
- Produces:
  - `WindowSpec(window_sec: float = 2.0, stride_sec: float = 0.5, fps_sample: float = 2.0)`
  - `WindowRecord(window_id: str, video_id: str, t_start_ms: int, t_end_ms: int, seq_idx: int, has_roi: bool)`
  - `Encoder` protocol: `encoder_id: str`, `embedding_dim: int`, `encode_clip(frames: np.ndarray) -> np.ndarray`
  - `DummyEncoder(dim: int = 32)`, `SigLIP2Encoder(device: str = "auto")`, `VJEPA2Encoder(device: str = "auto")`
  - `FeatureStore(root_dir: Path)`: `put_windows(encoder_id: str, records: list[WindowRecord], embeddings: np.ndarray) -> None`, `get_window_matrix(encoder_id: str, window_ids: list[str], offsets: tuple[int, ...] = (0,)) -> np.ndarray`

- [ ] **Step 1: Write failing tests in `tests/test_ingest.py`**

```python
import numpy as np
from pathlib import Path
from cascadetree.ingest.encoders import DummyEncoder
from cascadetree.ingest.store import FeatureStore, WindowRecord


def test_feature_store_roundtrip_and_clamped_offsets(tmp_path: Path):
    store = FeatureStore(tmp_path)
    enc = DummyEncoder(dim=16)
    records = [
        WindowRecord(f"v1_{i}", "v1", i * 500, i * 500 + 2000, i, False)
        for i in range(4)
    ]
    embs = np.stack([enc.encode_clip(np.full((4, 8, 8, 3), i, dtype=np.uint8)) for i in range(4)])
    store.put_windows(enc.encoder_id, records, embs)

    # Offset +2 on last window (seq_idx=3) must clamp to seq_idx=3 within v1
    mat = store.get_window_matrix(enc.encoder_id, ["v1_0", "v1_3"], offsets=(0, 1, 2))
    assert mat.shape == (2, 16 * 3)
    np.testing.assert_allclose(mat[1, 16:32], mat[1, 32:48], rtol=1e-2, atol=1e-2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `slicer.py`, `encoders.py`, and `store.py`**

Implement:
- `slicer.py`: `WindowSpec`, `iter_video_windows(video_path, spec)` using OpenCV with per-window `decode_error` handling, and `iter_image_folder(folder_path)`.
- `encoders.py`: `Encoder` protocol, `DummyEncoder`, `SigLIP2Encoder` (`google/siglip2-base-patch16-384` with `[mean_emb || diff_emb]` temporal pooling and `resolve_device`), and `VJEPA2Encoder` (lazy-loaded GPU encoder).
- `store.py`: SQLite `meta.sqlite` + `float16` `.npy` memmap cache, plus `get_window_matrix` that resolves `(video_id, seq_idx + offset)` clamped to `[0, max_seq_idx]` strictly inside the same `video_id`.

- [ ] **Step 4: Run tests and commit**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS

```bash
git add src/cascadetree/ingest tests/test_ingest.py
git commit -m "feat: add ingest slicer, pluggable encoders, and SQLite/memmap FeatureStore"
```

---

### Task 3: Dual-View ROI Cropper and Red-Team Subject-Masking Cropper

**Files:**
- Create: `src/cascadetree/ingest/croppers.py`
- Modify: `tests/test_ingest.py`

**Interfaces:**
- Produces:
  - `Cropper` protocol: `crop_id: str`, `extract_roi(frames: np.ndarray, bbox_xyxy: tuple[int, int, int, int] | None) -> np.ndarray | None`
  - `TrackBBoxCropper(pad_ratio: float = 0.25)` - crops padded square around subject bbox
  - `MaskSubjectCropper(pad_ratio: float = 0.25)` - zeros out the subject bbox in the full frame for the shortcut red-team ablation

- [ ] **Step 1: Add failing cropper tests to `tests/test_ingest.py`**

```python
def test_track_bbox_and_mask_subject_croppers():
    from cascadetree.ingest.croppers import TrackBBoxCropper, MaskSubjectCropper

    frames = np.full((2, 100, 100, 3), 200, dtype=np.uint8)
    bbox = (40, 40, 60, 60)

    roi = TrackBBoxCropper(pad_ratio=0.0).extract_roi(frames, bbox)
    assert roi is not None and roi.shape == (2, 20, 20, 3)

    masked = MaskSubjectCropper(pad_ratio=0.0).extract_roi(frames, bbox)
    assert masked is not None and masked.shape == frames.shape
    assert int(masked[:, 45, 45, :].sum()) == 0
    assert int(masked[:, 5, 5, :].mean()) == 200
```

- [ ] **Step 2: Run test to verify failure, implement `croppers.py`, re-run and commit**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS

```bash
git add src/cascadetree/ingest/croppers.py tests/test_ingest.py
git commit -m "feat: add TrackBBoxCropper and red-team MaskSubjectCropper"
```

---

### Task 4: Declarative Decision Tree, Calibrated Heads, Soft Routing, and Temporal NMS

**Files:**
- Create: `src/cascadetree/tree/__init__.py`
- Create: `src/cascadetree/tree/schema.py`
- Create: `src/cascadetree/tree/heads.py`
- Create: `src/cascadetree/tree/nms.py`
- Create: `src/cascadetree/tree/cascade.py`
- Create: `tests/test_tree.py`

**Interfaces:**
- Consumes: `FeatureStore` from `cascadetree.ingest.store`
- Produces:
  - `TreeConfig.from_yaml(path: Path) -> TreeConfig`
  - `CascadeTreeModel(config: TreeConfig, routing: Literal["flat", "hard", "soft"] = "soft")`
  - `CascadeTreeModel.fit(store: FeatureStore, labels_by_node: dict[str, dict[str, str]]) -> None`
  - `CascadeTreeModel.predict(store: FeatureStore, window_ids: list[str]) -> list[Prediction]`
  - `temporal_nms(events: list[EventPrediction], tolerance_sec: float = 1.0) -> list[EventPrediction]`

- [ ] **Step 1: Write failing tests in `tests/test_tree.py`**

```python
import numpy as np
from cascadetree.tree.nms import EventPrediction, temporal_nms


def test_temporal_nms_deduplicates_overlapping_events():
    events = [
        EventPrediction("v1", "pass_short", 10.0, 0.72),
        EventPrediction("v1", "pass_short", 10.5, 0.91),
        EventPrediction("v1", "pass_short", 11.0, 0.65),
        EventPrediction("v1", "pass_short", 15.0, 0.88),
        EventPrediction("v1", "shot", 10.5, 0.80),
    ]
    kept = temporal_nms(events, tolerance_sec=1.0)
    assert [(e.label, e.t_sec) for e in kept] == [
        ("pass_short", 10.5),
        ("pass_short", 15.0),
        ("shot", 10.5),
    ]
```

Also add a synthetic end-to-end test verifying `flat`, `hard`, and `soft` modes train and predict cleanly on cached `FeatureStore` vectors, and that `soft` routing emits `joint_prob = p_parent * p_child`.

- [ ] **Step 2: Run test to verify failure, implement `schema.py`, `heads.py`, `nms.py`, and `cascade.py`**

- `heads.py`: `CalibratedLogRegHead` (`LogisticRegression(class_weight="balanced")` + Platt/sigmoid calibration when sample count allows) and `CalibratedMLPHead` (PyTorch 2-layer MLP respecting `resolve_device`).
- `cascade.py`: Validates DAG has no cycles, trains each node on its labeled subset using its configured `offsets`, and supports `flat`, `hard`, and `soft` routing plus `temporal_nms`.

- [ ] **Step 3: Run tests and commit**

Run: `pytest tests/test_tree.py -v`
Expected: PASS

```bash
git add src/cascadetree/tree tests/test_tree.py
git commit -m "feat: implement declarative decision tree, calibrated heads, soft routing, and temporal NMS"
```

---

### Task 5: Leak-Free Eval Harness, Active Learning Curves, and Phase 0 Benchmark Runner

**Files:**
- Create: `src/cascadetree/eval/__init__.py`
- Create: `src/cascadetree/eval/splits.py`
- Create: `src/cascadetree/eval/metrics.py`
- Create: `src/cascadetree/eval/active_learning.py`
- Create: `src/cascadetree/eval/benchmark.py`
- Create: `tests/test_eval.py`

**Interfaces:**
- Consumes: `FeatureStore`, `CascadeTreeModel`, `temporal_nms`
- Produces:
  - `VideoSplitter.split(video_ids: list[str], train_n: int, val_n: int, test_n: int, seed: int = 42) -> SplitAssignment`
  - `evaluate_events(preds: list[EventPrediction], gt: list[GroundTruthEvent], tolerance_sec: float = 1.0) -> EvalReport`
  - `run_phase0_benchmark(...) -> dict` (writes deterministic JSON report with git SHA, split IDs, Stage 1 recall, Macro F1 for A/B/C at 50/150/500 labels, latency, and shortcut-masking delta)

- [ ] **Step 1: Write failing tests in `tests/test_eval.py`**

```python
import pytest
from cascadetree.eval.splits import VideoSplitter, assert_no_video_leakage


def test_video_splitter_enforces_disjoint_matches():
    vids = [f"match_{i}" for i in range(10)]
    split = VideoSplitter.split(vids, train_n=6, val_n=2, test_n=2, seed=42)
    assert len(split.train) == 6 and len(split.val) == 2 and len(split.test) == 2
    assert_no_video_leakage(split)


def test_leakage_assertion_fails_on_overlap():
    from cascadetree.eval.splits import SplitAssignment

    bad = SplitAssignment(train=["m1", "m2"], val=["m2"], test=["m3"])
    with pytest.raises(ValueError, match="leakage"):
        assert_no_video_leakage(bad)
```

- [ ] **Step 2: Run test to verify failure, implement `splits.py`, `metrics.py`, `active_learning.py`, and `benchmark.py`**

- [ ] **Step 3: Run tests and commit**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

```bash
git add src/cascadetree/eval tests/test_eval.py
git commit -m "feat: add leak-free video splitter, temporal event metrics, active learning, and Phase 0 benchmark"
```

---

### Task 6: CLI Entrypoint, README (ROCm / CUDA / CPU Setup), and Full Test Verification

**Files:**
- Create: `src/cascadetree/cli.py`
- Create: `README.md`
- Create: `tests/test_cli.py`

**Interfaces:**
- Produces: `cascadetree device-info`, `cascadetree ingest`, `cascadetree train`, `cascadetree predict`, `cascadetree eval` (all accepting `--device auto|rocm|cuda|mps|cpu`)

- [ ] **Step 1: Write failing CLI test in `tests/test_cli.py`**

```python
import subprocess, sys


def test_cli_device_info_cpu():
    res = subprocess.run(
        [sys.executable, "-m", "cascadetree.cli", "device-info", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cpu" in res.stdout.lower()
```

- [ ] **Step 2: Implement `src/cascadetree/cli.py` and `README.md`**

`README.md` documents quickstart installation for AMD ROCm (RX 7900 XT), NVIDIA CUDA, and CPU-only machines.

- [ ] **Step 3: Run full test suite and commit + push**

Run: `pytest -v`
Expected: ALL tests PASS

```bash
git add src/cascadetree/cli.py README.md tests/test_cli.py
git commit -m "feat: add cascadetree CLI and multi-backend README"
git push
```
