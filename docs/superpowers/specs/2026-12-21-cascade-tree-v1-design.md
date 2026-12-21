# CascadeTree v1 System Architecture Specification

**Date:** 2026-12-21
**Author:** LLM Systems Architect (Ahmed's AI & LLM Lab, Dal Data)
**Status:** Draft for Review (Phase 0 + v1 Core)
**License Target:** Apache-2.0 (open source)

---

## 1. Goal and Scope

CascadeTree is an open-source, self-hosted engine for building custom multimodal **cascading decision-tree classifiers** over raw continuous video and static images. A user drops in raw video (for example, a football match or a cafe camera feed) or a folder of images, defines a branching tree of questions (such as `on_ball_action -> pass -> short/medium/long -> successful/unsuccessful`), labels a small set of auto-surfaced clips, and gets a fast, locally runnable model.

### Explicit v1 Scope
- **Modalities in v1:** Raw continuous video (auto-sliced into overlapping windows) and static images.
- **Out of scope for v1:** Text-only classification (already well served by SetFit), audio/pose-only pipelines, hosted multi-tenant SaaS, and fine-tuning full foundation backbones.
- **Hardware target:** Must run end-to-end on CPU-only machines (including our 8-core Xeon / 15 GB RAM box) using a fast CPU encoder profile, and scale cleanly to GPU backbones (V-JEPA 2) through the same `Encoder` interface with a one-line config change.

### Phased Delivery Gate
**Phase 0 (Validation & Core Engine) must pass all Go/No-Go gates before any Phase 1 UI is built.**
- **Phase 0:** `ingest`, `tree`, and `eval` modules + CLI + SoccerTrack v2 benchmark + non-football sanity test + red-team shortcut ablation.
- **Phase 1:** `labeler` keyboard-first local web UI + active-learning loop + optional VLM cold-start pre-labeler.

---

## 2. Architecture Overview

The system separates expensive representation extraction from fast, iterative decision-tree training:

```text
Raw Video / Images
       |
       v
[1. ingest]  Sliding-window slicer (2.0s window, 0.5s stride) or optional ROI/trigger cropper
       |      -> Pluggable Frozen Encoder (SigLIP 2 CPU / V-JEPA 2 GPU)
       |      -> Local FeatureStore (SQLite metadata + float16 NumPy memmap cache)
       v
[2. tree]    Declarative YAML/JSON Decision DAG
       |      -> Per-node calibrated heads trained in 0.5-2.0s on cached vectors
       |      -> Neighbor-window lookahead (t+1, t+2) for delayed outcomes
       |      -> Soft probability routing + Temporal NMS deduplication (+/- 1.0s)
       v
[3. eval]    Strict video-level splits (never splitting overlapping windows)
       |      -> Stage 1 recall gate, end-to-end Macro F1, latency/cost vs VLM baseline
       |      -> Red-team subject-masking shortcut ablation + non-football test
       v
[4. labeler] (Phase 1) Local keyboard-first web UI (1/2/3 hotkeys)
              -> Uncertainty-sampled active learning queue + optional VLM pre-labels
```

### Key Architectural Decisions

1. **Encode once, train trees in seconds:** Running the frozen backbone is the only expensive step. Caching embeddings by `(video_id, t_start_ms, t_end_ms, encoder_id, crop_mode)` means adding a new branch, tweaking thresholds, or retraining a node takes under 2 seconds on CPU.
2. **Temporal lookahead without re-slicing:** Because every window is indexed sequentially by timestamp, any downstream node (such as `pass_outcome`) can concatenate or pool cached vectors from `[t, t+1, t+2]` to observe what happens 2 to 4 seconds after the trigger moment at zero extra encoding cost.
3. **Soft routing instead of hard Stage 1 cuts:** Each node outputs calibrated class probabilities (`p`). Child nodes receive `p_parent * p_child` (joint path probability) during inference, and borderline clips near the Stage 1 decision boundary are routed to the active-learning queue instead of being silently dropped.
4. **Optional dual-view ROI fusion for wide shots:** For wide broadcast or security cameras where the subject is 1 to 3% of the frame, an optional `Cropper` plugin (for example, SoccerTrack tracks, a lightweight YOLO detector, or our existing `/workspace/football-step1-step4-experiment` ball/player trigger) produces a cropped view whose embedding is concatenated with the full-frame embedding (`[e_full || e_roi]`).

---

## 3. Module Contracts and Interfaces

Each module lives in its own Python package under `src/cascadetree/` with zero circular dependencies.

### 3.1 `src/cascadetree/ingest/`
**Responsibility:** Decode video/images, slice into windows, optionally crop ROIs, encode with a frozen backbone, and persist to the local feature store.

- **`WindowSpec` (dataclass):** `window_sec: float = 2.0`, `stride_sec: float = 0.5`, `fps_sample: float = 2.0` (4 frames per 2s window for image encoders; 16 frames for V-JEPA 2).
- **`Encoder` (Protocol):**
  - `encoder_id: str`
  - `embedding_dim: int`
  - `encode_clip(frames: np.ndarray) -> np.ndarray` (returns L2-normalized `float32` vector of shape `(embedding_dim,)`)
  - `encode_image(image: np.ndarray) -> np.ndarray`
  - **Built-in v1 implementations:**
    1. `SigLIP2Encoder`: `google/siglip2-base-patch16-384` (Apache-2.0, 768-d). Pools sampled clip frames via `[mean_emb || diff_emb]` (where `diff_emb = mean(f_{i+1} - f_i)` captures motion direction/change, giving a 1536-d vector). Supports text-prompt zero-shot scoring for cold-start pre-labeling. Runs on CPU (PyTorch/ONNX) and GPU.
    2. `VJEPA2Encoder`: Meta `vjepa2` (MIT). Native 16-frame spatio-temporal clip representation with attentive probe support. Selected via config when CUDA GPU is available.
    3. `DummyEncoder`: Deterministic fast synthetic encoder for unit tests and CI.
- **`Cropper` (Protocol, optional):**
  - `crop_id: str`
  - `extract_roi(frames: np.ndarray, meta: dict) -> np.ndarray | None`
  - Default `None` (full frame only). Phase 0 includes `TrackBBoxCropper` (consumes SoccerTrack v2 ball/player coordinates) and `MaskSubjectCropper` (blacks out the subject bounding box for the red-team shortcut ablation).
- **`FeatureStore`:**
  - Storage layout: `<project_dir>/store/meta.sqlite` + `<project_dir>/store/embeddings/<encoder_id>.npy` (float16 memmap).
  - SQLite table `windows(window_id PK, video_id, split, t_start_ms, t_end_ms, seq_idx, row_idx, has_roi)`.
  - Methods: `put_windows(...)`, `get_window_matrix(window_ids, offsets=(0,)) -> np.ndarray`, `list_videos()`.

### 3.2 `src/cascadetree/tree/`
**Responsibility:** Parse declarative decision DAG specs, train per-node calibrated heads on cached embeddings, run soft-routed inference, and deduplicate overlapping temporal detections.

- **Declarative Tree Config (`tree.yaml`):**
```yaml
name: football_on_ball_v1
encoder: siglip2-base-patch16-384
window:
  window_sec: 2.0
  stride_sec: 0.5
nodes:
  - id: stage1_action
    parent: null
    classes: ["no_action", "on_ball_action"]
    offsets: [0]
    head: calibrated_logreg
    routing_threshold: 0.35
  - id: stage2_type
    parent: stage1_action
    parent_class: "on_ball_action"
    classes: ["pass", "drive", "shot", "other"]
    offsets: [0, 1]
    head: calibrated_mlp
    routing_threshold: 0.25
  - id: stage3_pass_length
    parent: stage2_type
    parent_class: "pass"
    classes: ["short", "medium", "long"]
    offsets: [0, 1, 2]
    head: calibrated_logreg
```
- **`NodeHead` (Protocol):**
  - `fit(X: np.ndarray, y: np.ndarray) -> None`
  - `predict_proba(X: np.ndarray) -> np.ndarray`
  - **Built-in heads:**
    - `calibrated_logreg`: L2-regularized LogisticRegression with temperature/Platt calibration (`scikit-learn`). Fast (<0.5s), strong under 50 to 150 labels.
    - `calibrated_mlp`: 2-layer LayerNorm + GELU + Dropout MLP with temperature scaling for non-linear boundaries at 150 to 500+ labels.
    - `attentive_probe`: Lightweight 1-block cross-attention probe for multi-frame / V-JEPA 2 token features (GPU profile).
- **Routing Modes (for Phase 0 ablation):**
  - `flat`: Single multi-class head predicting all leaf labels directly (Baseline A).
  - `hard`: Child nodes run only when parent `argmax == parent_class` (Baseline B).
  - `soft` (Default): Child nodes run when `p_parent >= routing_threshold`, emitting `joint_prob = p_parent * p_child` (Candidate C).
- **Temporal Deduplication (`temporal_nms`):**
  - Groups overlapping window predictions of the same leaf class within `tolerance_sec = 1.0` (configurable), keeping the peak-probability timestamp so one 2-second pass is emitted as one event, not four.

### 3.3 `src/cascadetree/eval/`
**Responsibility:** Leak-free evaluation, active-learning curve benchmarking, baseline comparison, and red-team shortcut tests.

- **Strict Video-Level Splitting:**
  - `VideoSplitter` assigns splits exclusively by `video_id` (e.g. SoccerTrack v2: 6 train / 2 val / 2 held-out test matches).
  - Hard assertion: `assert set(train_videos).isdisjoint(val_videos)` and `assert set(train_videos).isdisjoint(test_videos)`. Window-level random splitting is explicitly disallowed in the harness.
- **Event Matching & Metrics:**
  - Temporal event matching with `+/- 1.0s` tolerance after `temporal_nms`.
  - Reports: Stage 1 Recall & Precision at fixed FP/min budget, per-node Macro F1, end-to-end Cascade Macro F1, wall-clock encode time, head train time, and inference ms/window.
- **Phase 0 Benchmark Matrix:**
  - **Models:** (A) Flat multi-class probe, (B) Hard-threshold 3-stage cascade, (C) Soft-routed 3-stage cascade with `t+1`/`t+2` lookahead, plus (D) Zero-shot VLM baseline on a stratified sample of held-out windows.
  - **Label efficiency curves:** Simulated active learning (entropy / margin sampling) vs random sampling at `N = 50, 150, 500` labeled clips per node.
  - **Red-team checks:**
    1. **Subject-masking shortcut ablation:** Re-evaluate on held-out test clips where the ball/subject box is masked out. If F1 drops by less than 15 points, flag background-shortcut leakage.
    2. **Non-football domain test:** Run the exact same `ingest -> tree -> eval` pipeline on a non-football image/video dataset (e.g., an open-access action or object hierarchy) with zero code changes to prove domain generality.

### 3.4 `src/cascadetree/labeler/` (Phase 1, gated on Phase 0 pass)
**Responsibility:** Local FastAPI + static HTML/JS keyboard-first labeling server.
- Loads uncertain windows ranked by `ActiveLearner` (margin or entropy sampling on soft-routed probabilities).
- Hotkeys `1-9` assign class, `Space` replays 2s clip, `u` undoes last label.
- Optional `VLMPreLabeler` plugin suggests initial labels (using SigLIP 2 text prompts or an API VLM) so the human only confirms or corrects.
- Writes labels directly to `meta.sqlite` and triggers an async 1-second head retrain to refresh the active-learning queue.

---

## 4. Phase 0 Go / No-Go Gates

Phase 1 (Labeler UI) does **not** begin until Phase 0 passes all four verified gates on the held-out test split:

1. **Stage 1 Recall Gate:** Stage 1 (`on_ball_action`) achieves **>= 90% recall** at a fixed false-positive budget on the 2 held-out SoccerTrack v2 test matches.
2. **Cascade Advantage Gate:** Soft-routed cascade with lookahead (C) beats both the flat probe (A) and hard cascade (B) on **end-to-end Macro F1 at 150 labels/node**.
3. **Latency & Cost Gate:** End-to-end inference (after one-time encoding) is **>= 10x faster and cheaper per match** than the zero-shot VLM baseline.
4. **Shortcut & Generality Gate:** Subject-masking ablation shows genuine reliance on the action region (no pure grass/jersey memorization), and the non-football test runs end-to-end with zero engine code changes.

---

## 5. Compute, Storage, and Cost Budget

- **CPU Box (8-core Xeon, 15 GB RAM):**
  - Feature cache size: 1 full 90-min match at 0.5s stride = 10,800 windows. At 1536-d `float16`, that is **~33 MB per match** on disk (10 matches = ~330 MB).
  - Head training (1,000 labeled windows, `calibrated_logreg`): **< 1.0 second** on CPU.
  - Cascade inference over 10,800 cached windows: **< 0.5 seconds** on CPU.
  - Bottleneck: One-time SigLIP 2 encoding on CPU (~150-300 ms per frame). For Phase 0 on CPU, we encode sampled frames at 2 fps (`fps_sample=2.0`) on targeted match segments first, and support batching or GPU execution (`VJEPA2Encoder` / `SigLIP2Encoder` on CUDA) for full 900-minute runs.
- **API Cost:** $0 for core engine (`ingest`, `tree`, `eval`). Only the Phase 0 zero-shot VLM comparison baseline (run on a bounded stratified sample of 200 test windows) incurs minor API cost.

---

## 6. Error Handling and Reliability Guardrails

- **Corrupt or unreadable video frames:** `ingest` logs skipped timestamps to `meta.sqlite` (`status='decode_error'`) instead of crashing a full-match job; jobs are resumable by `(video_id, seq_idx)`.
- **Missing neighbor windows at video boundaries:** `get_window_matrix(offsets=[0, 1, 2])` clamps out-of-range offsets to the nearest valid window within the same `video_id` and never crosses into another video.
- **Class imbalance / rare leaves:** All node heads support `class_weight="balanced"` and fail loudly with a clear message if a node has fewer than 2 classes or fewer than 5 samples per class in training.
- **Reproducibility:** Every eval run writes a deterministic JSON report (`results/phase0/<run_id>.json`) recording git commit hash, split video IDs, encoder ID, tree YAML hash, random seed, and all measured metrics.

---

## 7. Delegation and Repository Layout

Repository root: `/workspace/cascade-tree` (local git repo; never push or publish without Ahmed's explicit approval).

```text
cascade-tree/
  docs/superpowers/specs/2026-12-21-cascade-tree-v1-design.md
  docs/superpowers/plans/
  pyproject.toml
  src/cascadetree/
    __init__.py
    ingest/       # slicer.py, encoders.py, croppers.py, store.py
    tree/         # schema.py, heads.py, cascade.py, nms.py
    eval/         # splits.py, metrics.py, active_learning.py, benchmark.py
    cli.py
  tests/
    test_ingest.py
    test_tree.py
    test_eval.py
```

Heavy implementation and test suites will be split between **Antigravity CLI (`agy-delegate`)** in orchestrator mode (**Neon** `gemini-pro-orchestrator-neon` for heavy work, **Helium** `gemini-helium-high` for sidekick tasks) and **Claude Code CLI (`claude-delegate`)** using **Opus (`opus`, `effort=high`)**, supervised and diff-reviewed before landing each task.

---

## 8. Data Privacy and Repository Hygiene

- This repository is open source (Apache-2.0). Never read, copy, reference, or commit any files, frames, clips, embeddings, or exports from `/workspace/saff-plus-matches/` (strictly private; Match 3 `Jerash FC vs Jubbah Club.mp4` is a frozen holdout for Ahmed's research paper and must never be touched).
- All benchmarks, tests, and example configs in this repo must use only open-access datasets (such as SoccerTrack v2), public CC-BY media, or deterministic synthetic fixtures.

---

## 9. Multi-Backend Compute Device Selection (AMD ROCm, NVIDIA CUDA, MPS, CPU)

All encoding, head training, and inference entrypoints accept `--device auto|rocm|cuda|mps|cpu` (and `device:` in `tree.yaml`):

- **`rocm` (AMD GPUs, including Ahmed's Radeon RX 7900 XT / RDNA 3 `gfx1100`, 20 GB VRAM):**
  - Uses PyTorch built with ROCm (`torch.version.hip is not None` and `torch.cuda.is_available()`).
  - Resolves to `torch.device("cuda")` (PyTorch's HIP backend exposes ROCm devices under the `"cuda"` device string), logs the AMD device name and ROCm/HIP version clearly, and uses `torch.bfloat16` or `torch.float16` autocast for fast V-JEPA 2 and SigLIP 2 encoding.
  - Fails fast with an actionable install hint (`pip install torch --index-url https://download.pytorch.org/whl/rocm6.2`) if `--device rocm` is explicitly requested on a non-ROCm PyTorch build.
- **`cuda` (NVIDIA GPUs):**
  - Requires `torch.cuda.is_available()` and `torch.version.cuda is not None` (and `torch.version.hip is None`).
  - Uses `torch.device("cuda")` with `float16`/`bfloat16` autocast.
- **`mps` (Apple Silicon):**
  - Uses `torch.device("mps")` when `torch.backends.mps.is_available()`.
- **`cpu` (Universal fallback):**
  - Uses `torch.device("cpu")` in `float32`, respecting `OMP_NUM_THREADS` / `--threads`.
- **`auto` (Default):**
  - Priority order: `rocm` -> `cuda` -> `mps` -> `cpu`.
