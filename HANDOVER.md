# CascadeTree Handover Log

Last updated: 2026-12-22 16:50 (Asia/Riyadh, UTC+3)
Repository: `https://github.com/ashayyan/cascade-tree`
Local path: `/workspace/cascade-tree`
Active branch: `master` (SoccerTrack v2 benchmark work is on `feat/soccertrack-benchmark`)

This file is the running engineering log for any human or AI agent picking up `CascadeTree`. Update it after every shipped milestone.

---

## 1. Project Overview

`CascadeTree` is an Apache-2.0 multimodal cascading decision-tree engine for raw continuous video and static images.

Core pipeline:
1. Slice continuous video into overlapping temporal windows (default `2.0s` window, `0.5s` stride) or load static frames.
2. Encode each window once with a pluggable frozen backbone (`SigLIP2Encoder`, `VJEPA2Encoder`, or offline `DummyEncoder`).
3. Cache `float16` embeddings locally in SQLite + NumPy memmap (`FeatureStore`).
4. Train calibrated per-node heads (`CalibratedNodeHead`) in seconds with neighbor-window lookahead (`t`, `t+1`, ..., `t+k`).
5. Route probabilities softly along a validated DAG (`joint_prob = p_parent * p_child`), compare against hard gating and a flat multiclass baseline, and deduplicate overlapping temporal peaks with `+/- 1.0s` temporal NMS (`temporal_nms`).

---

## 2. Hard Guardrails and Environment Rules

- **Data privacy (strict):** Never read, copy, reference, or commit anything from `/workspace/saff-plus-matches/`. Match 3 (`Jerash FC vs Jubbah Club.mp4`) is a frozen paper holdout. Use only open-access datasets (e.g., `atomscott/soccertrack-v2` with `HF_TOKEN`, `aisuko/ucf101-subset`, or synthetic fixtures).
- **Compute and multi-GPU support:** Ahmed's local desktop GPU is an **AMD Radeon RX 7900 XT** (20 GB VRAM, RDNA 3 / `gfx1100`). Every CLI/encoder path supports `--device auto|rocm|cuda|mps|cpu` (`rocm` detected via `torch.version.hip` + `torch.cuda.is_available()`, `bfloat16` autocast, with an actionable ROCm PyTorch wheel hint if missing).
- **Box CPU throttling:** Keep `OMP_NUM_THREADS=2` when running pytest or CPU workloads on the shared 8-core / 15 GB RAM box.
- **Delegation routing:** Heavy coding is delegated via `/home/box/.config/delegate-skills/config.json`:
  - Core architecture (`tree/`, `ingest/store.py`): Claude Code CLI (`opus`, `effort=high`).
  - Heavy data/vision/eval pipelines (`ingest/slicer.py`, `encoders.py`, `croppers.py`, `eval/`): Antigravity CLI orchestrator mode, Neon (`gemini-pro-orchestrator-neon`).
  - Sidekick tasks (`device.py`, `cli.py`, `README.md`, small fixes): Antigravity CLI, Helium (`gemini-helium-high`).
  - Devin CLI is not used. Old Devin-generated commits were archived on local branch `archive/devin-phase0` and excluded from `master`.

---

## 3. Repository Structure

```text
cascade-tree/
├── HANDOVER.md                                              # This handover log
├── README.md                                                # Install, ROCm/CUDA/CPU setup, CLI quickstart
├── pyproject.toml                                           # Package metadata (cascadetree v0.1.0, Apache-2.0)
├── docs/superpowers/
│   ├── specs/2026-12-21-cascade-tree-v1-design.md           # Full v1 architecture + privacy + ROCm spec
│   └── plans/2026-12-21-cascade-tree-phase0-plan.md         # 6-task Phase 0 TDD plan
├── src/cascadetree/
│   ├── __init__.py                                          # Exports __version__, DeviceInfo, resolve_device
│   ├── device.py                                            # Multi-backend device resolver (rocm|cuda|mps|cpu)
│   ├── cli.py                                               # CLI: device, validate-spec, ingest, train, predict, demo
│   ├── ingest/
│   │   ├── __init__.py
│   │   ├── slicer.py                                        # WindowSpec, compute_windows, extract_window_frames
│   │   ├── encoders.py                                      # BaseEncoder, DummyEncoder, SigLIP2Encoder, VJEPA2Encoder
│   │   ├── croppers.py                                      # FullFrameCropper, GridCropper, BBoxCropper, mask_subject_box
│   │   └── store.py                                         # SQLite + float16 memmap FeatureStore with lookahead
│   ├── tree/
│   │   ├── __init__.py
│   │   ├── schema.py                                        # NodeSpec, TreeSpec, YAML loader, DAG & cycle checks
│   │   ├── heads.py                                         # CalibratedNodeHead, concat_lookahead
│   │   ├── nms.py                                           # PredictedEvent, temporal_nms (+/- 1.0s)
│   │   └── cascade.py                                       # CascadeTree (soft/hard routing), FlatBaselineClassifier
│   └── eval/
│       ├── __init__.py
│       ├── splits.py                                        # Strict video-level VideoSplitter, assert_no_video_leakage
│       ├── metrics.py                                       # Greedy 1-to-1 temporal event matching, Macro/Micro F1, FP budget
│       ├── active_learning.py                               # Margin/entropy/least-confidence ranking + AL curves
│       └── benchmark.py                                     # Shortcut ablation delta, Phase 0 Go/No-Go gates, JSON report
└── tests/
    ├── test_device.py                                       # 23 tests
    ├── test_ingest.py                                       # 32 tests
    ├── test_store.py                                        # 25 tests
    ├── test_tree.py                                         # 53 tests
    ├── test_eval.py                                         # 15 tests
    ├── test_cli.py                                          # 10 tests (including real synthetic .mp4 ingest)
    └── test_phase0_e2e.py                                   # 5 tests (6/2/2 split ablation, red-team shortcut, non-football)
```

---

## 4. What Was Shipped and Verified (Milestone Log)

### Milestone 1: Clean Phase 0 Rebuild + Real Video Ingest (2026-12-21 to 2026-12-22)

Key commits on `master` (oldest to newest):
- `4830f59` — Design spec (with Section 8 privacy guardrail and Section 9 ROCm/CUDA/MPS/CPU compute selection) and 6-task Phase 0 TDD plan.
- `5d03813` — Updated delegation routing to Antigravity (Neon/Helium) + Claude Code (Opus high).
- `3a00bec` — Task 1: package scaffold and `device.py` (`resolve_device` for `rocm|cuda|mps|cpu`) via Antigravity Helium.
- `694bce7` — Task 2b: SQLite + `float16` memmap `FeatureStore` with neighbor-window lookahead via Claude Code Opus (high).
- `f6c002f` — Tasks 2a + 3: `slicer.py`, `encoders.py` (lazy-loaded `SigLIP2Encoder`, `VJEPA2Encoder`, `DummyEncoder`), and `croppers.py` (including `mask_subject_box`) via Antigravity Neon.
- `17d968f` — Task 4: `tree/` DAG validation, `CalibratedNodeHead`, soft/hard routing, `FlatBaselineClassifier`, and `temporal_nms` via Claude Code Opus (high).
- `ee60e55` — Task 5: merged `feat/eval-harness-v2` (built via Antigravity Neon) with strict video-level splits, `+/- 1.0s` event metrics, active-learning simulation, and Phase 0 benchmark gates.
- `f399198` — Task 6: `cascadetree` CLI (`device`, `validate-spec`, `ingest`, `train`, `predict`, `demo`), `README.md`, and CLI tests via Antigravity Helium.
- `39c33dd` — Fixed `PredictedEvent.time_s` compatibility in `eval/metrics.py` and added `tests/test_phase0_e2e.py` (6/2/2 soft vs hard vs flat ablation, red-team shortcut-leakage catch, non-football CCTV/warehouse tree).
- `7ddefd8` — Removed deprecated `C=1.0` kwarg in `tree/heads.py` to clear `scikit-learn 1.10` `FutureWarning`.
- `6904fce` — Upgraded `cascadetree ingest` to support real `.mp4` video files via `--video <path>` with `cv2` probing, frame extraction, and `--backbone siglip2|vjepa2|dummy --device auto|rocm|cuda|mps|cpu` via Antigravity Neon.

Verification evidence:
- `OMP_NUM_THREADS=2 .venv/bin/pytest tests/ -W error::FutureWarning -q` -> **163 passed, 0 failed, 0 warnings** (3.12s).
- Live SigLIP 2 smoke test on CPU (`torch 2.16.0+cpu`, `transformers 5.27.1`, `cv2 5.1.0`): `SigLIP2Encoder(model_id='google/siglip2-base-patch16-224', device='cpu')` returned `(1, 768) float32`, `norm=1.0`.
- CLI smoke checks: `.venv/bin/cascadetree device --device cpu` and `.venv/bin/cascadetree demo` both exited `0` with valid JSON.

### Milestone 2: SoccerTrack v2 loader + Phase 0 benchmark runner (branch `feat/soccertrack-benchmark`, 2026-12-22)

Uncommitted work found in `/workspace/cascade-tree-soccertrack` was reviewed, verified, and pushed to branch `feat/soccertrack-benchmark` (not merged into `master`).

Added:
- `src/cascadetree/eval/soccertrack.py`: SoccerTrack v2 BAS event loader (list or dict JSON, ms to seconds), GSR subject-box loader, match discovery by stem, the official 6/2/2 match split, and a seeded match-level fallback split for partial downloads. Leakage checks run on every split.
- `examples/soccertrack_v2_tree.yaml`: 3-node tree (on_ball_action, action_family, pass_subtype with 2-window lookahead).
- `scripts/run_phase0_benchmark.py`: one-command runner with `--dataset synthetic|soccertrack-v2|ucf101-subset`, `--backbone dummy|siglip2|vjepa2`, `--device auto|rocm|cuda|mps|cpu`, and JSON/Markdown Go/No-Go reports. A missing dataset exits 2 with download instructions.
- `tests/test_soccertrack_benchmark.py` and `pythonpath = ["src"]` in `pyproject.toml`.

Verification evidence (checked 2026-12-22 16:50 Riyadh):
- `OMP_NUM_THREADS=2 /workspace/cascade-tree/.venv/bin/pytest tests/ -W error::FutureWarning -q` gave 188 passed, 0 failed.
- `--dataset synthetic --backbone dummy --device cpu` exited 0 with verdict GO (pipeline check only, not evidence on real video).
- `--dataset soccertrack-v2` on an empty folder exited 2 with the Hugging Face download hint.
- No SAFF+ paths are referenced, and no token values are stored.

Still open:
- The real-data run needs SoccerTrack v2 downloaded (gated dataset, needs `HF_TOKEN`). No real-data Go/No-Go result exists yet.
- The non-football generality check on `aisuko/ucf101-subset` has not been run on real data.
- Review and merge `feat/soccertrack-benchmark` into `master` when Ahmed agrees.

---

## 5. How to Resume (Quickstart for Next Agent)

```bash
cd /workspace/cascade-tree
OMP_NUM_THREADS=2 .venv/bin/pytest tests/ -W error::FutureWarning -q
.venv/bin/cascadetree device --device cpu
.venv/bin/cascadetree demo
```

On Ahmed's AMD Radeon RX 7900 XT machine:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
pip install -e ".[vision]"
cascadetree device --device rocm
cascadetree ingest --video path/to/match.mp4 --store ./store --video-id m1 --backbone siglip2 --device rocm
```

---

## 6. Open Next Steps (What Remains)

1. **Real-data Phase 0 Go/No-Go benchmark (SoccerTrack v2):**
   - `atomscott/soccertrack-v2` (CC BY 4.0) is gated on Hugging Face and requires `HF_TOKEN` after accepting dataset terms.
   - Add the SoccerTrack v2 `bas/` + `gsr/` loader and official 6/2/2 match split (`train: 117092, 118575, 118576, 118577, 118578, 128058`; `val: 117093, 132877`; `test: 128057, 132831`) plus a one-command `--device rocm` Phase 0 runner.
2. **Real-data non-football generality check:**
   - Run a lightweight 2-stage tree on `aisuko/ucf101-subset` (Apache-2.0, 171 MB, 405 MP4 clips) to verify non-football performance on real SigLIP 2 embeddings.
3. **Phase 1 (only after Phase 0 Go/No-Go gates pass on real data):**
   - Build the interactive active-learning labeler UI and model export workflow.
