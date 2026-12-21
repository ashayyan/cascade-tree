# CascadeTree Handover Log

> **For incoming AI agents and contributors:** Read this file first before touching code. Update the Change Log and Current Status sections after every shipped milestone, then commit and push to GitHub.

**Repository:** `https://github.com/ashayyan/cascade-tree`
**Local Path:** `/workspace/cascade-tree`
**Owner:** Ahmed Ashour Hayyan (Riyadh, Dal Data)
**License:** Apache-2.0 (Open Source)
**Last Updated:** 2026-12-22 02:10 UTC+3

---

## 1. Project Summary

CascadeTree is an open-source, self-hosted engine for building custom **cascading decision-tree classifiers** over raw continuous video and static images.

Core workflow:
1. Drop in raw continuous video (e.g., a football match or camera feed) or a folder of images.
2. `ingest` slices video into overlapping windows (default 2.0s window, 0.5s stride), runs a frozen foundation backbone **once** (`SigLIP 2` or `V-JEPA 2`), and caches `float16` embeddings in a local SQLite + NumPy memmap `FeatureStore` (~33 MB per 90-minute match).
3. `tree` defines a declarative YAML/JSON decision DAG where every node trains a calibrated lightweight head in under 2 seconds on cached vectors, supports neighbor-window lookahead (`t+1`, `t+2`) for delayed outcomes, passes soft probabilities down the tree, and deduplicates overlapping detections with temporal NMS (`+/- 1.0s`).
4. `eval` enforces strict video-level train/val/test splits (never splitting overlapping windows from the same video), active-learning curves (`50 / 150 / 500` labels), latency/cost comparisons vs a zero-shot VLM baseline, and a subject-masking shortcut red-team ablation.
5. `labeler` (Phase 1, gated on Phase 0 real-data pass): keyboard-first local web UI with active-learning uncertainty sampling and optional VLM pre-labels.

Key reference docs:
- Architecture spec: `docs/superpowers/specs/2026-12-21-cascade-tree-v1-design.md`
- Phase 0 TDD plan: `docs/superpowers/plans/2026-12-21-cascade-tree-phase0-plan.md`

---

## 2. Hard Rules and Guardrails

1. **Data Privacy (Strict):** NEVER read, copy, reference, or commit anything from `/workspace/saff-plus-matches/` (private; Match 3 `Jerash FC vs Jubbah Club.mp4` is a frozen holdout for Ahmed's research paper). Only use open-access datasets (e.g., SoccerTrack v2, `aisuko/ucf101-subset`, `mteb/HMDB51`), public CC-BY media, or deterministic synthetic fixtures.
2. **Multi-Backend Compute:** Every CLI and Python entrypoint must support `--device auto|rocm|cuda|mps|cpu`. Ahmed's local GPU is an **AMD Radeon RX 7900 XT** (20 GB VRAM, RDNA 3 / `gfx1100`), which uses **PyTorch ROCm** (`torch.version.hip is not None`, `torch.cuda.is_available() == True`). Never assume NVIDIA-only CUDA.
3. **Delegation Routing:** Split heavy implementation between:
   - **Claude Code CLI (`claude-delegate`):** `opus`, `effort=high` for complex core architecture modules.
   - **Antigravity CLI (`agy-delegate`, orchestrator mode):** **Neon** (`gemini-pro-orchestrator-neon`) for heavy data/eval pipelines, **Helium** (`gemini-helium-high`) for sidekick tasks/CLI/tests.
   - Do **not** use Devin CLI unless Ahmed explicitly asks.
4. **Continuous GitHub Sync:** Commit after every passing milestone, update this `HANDOVER.md`, and `git push origin master`.
5. **Superpowers Workflow:** Follow `using-superpowers`, `brainstorming`, `writing-plans`, `test-driven-development`, and `verification-before-completion`.

---

## 3. Current Status (as of 2026-12-22)

- **Branch:** `master` (clean rebuild with zero Devin code; old Devin branch archived locally at `archive/devin-phase0`, not pushed).
- **Test Suite:** **163/163 passing, 0 warnings** (`OMP_NUM_THREADS=2 .venv/bin/pytest tests/ -q` and `-W error::FutureWarning`).
- **Live Backbone Check:** Verified `SigLIP2Encoder` live on CPU with `google/siglip2-base-patch16-224` (`(1, 768) float32`, unit-normalized) and `cascadetree ingest --video ...` CLI command.
- **Repository Structure:**
  - `src/cascadetree/device.py` - Multi-backend device resolver (`auto|rocm|cuda|mps|cpu`) with ROCm RX 7900 XT detection and wheel install hint.
  - `src/cascadetree/ingest/` - `slicer.py`, `encoders.py` (`DummyEncoder`, `SigLIP2Encoder`, `VJEPA2Encoder`), `croppers.py` (`TrackBBoxCropper`, `MaskSubjectCropper`), `store.py` (SQLite + `float16` NumPy memmap `FeatureStore`).
  - `src/cascadetree/tree/` - `schema.py`, `heads.py` (`CalibratedLogRegHead`, `CalibratedMLPHead`), `cascade.py` (`flat`, `hard`, `soft` routing + neighbor lookahead), `nms.py` (`temporal_nms`).
  - `src/cascadetree/eval/` - `splits.py` (strict video-level `VideoSplitter`), `metrics.py` (`+/- 1.0s` temporal matching, Stage 1 FP-budget recall), `active_learning.py` (margin/entropy/least-confidence curves), `benchmark.py` (Phase 0 3-way ablation + shortcut delta + JSON report).
  - `src/cascadetree/cli.py` - `cascadetree device|demo|ingest|train|predict|eval`.
  - `tests/` - `test_device.py`, `test_store.py`, `test_ingest.py`, `test_tree.py`, `test_eval.py`, `test_cli.py`, `test_phase0_e2e.py`.

---

## 4. Next Steps (Exact Queue for Next Agent)

1. **Real-Data Phase 0 Go/No-Go Benchmark (in progress / next up):**
   - Build the SoccerTrack v2 (`atomscott/soccertrack-v2`, CC BY 4.0, gated on Hugging Face) `bas/` + `gsr/` dataset loader and one-command `--device rocm` Phase 0 benchmark runner using the official 6/2/2 match-level split (`train: 117092, 118575, 118576, 118577, 118578, 128058`; `val: 117093, 132877`; `test: 128057, 132831`).
   - Run a fast CPU non-football generality check on open-access `aisuko/ucf101-subset` (Apache-2.0, 171 MB) or `mteb/HMDB51` to verify zero-code-change domain generality.
   - Verify all four Phase 0 Go/No-Go gates before starting Phase 1:
     1. Stage 1 recall >= 90% at fixed FP/min budget on held-out test matches.
     2. Soft-routed cascade + lookahead (C) beats flat (A) and hard cascade (B) on Macro F1 at 150 labels/node.
     3. >= 10x lower latency/cost per match than zero-shot VLM baseline.
     4. Subject-masking shortcut ablation confirms >= 0.15 F1 drop (no pure background/grass memorization) + non-football generality pass.
2. **Phase 1 (Gated on Phase 0 Pass):**
   - Write Phase 1 implementation plan (`docs/superpowers/plans/`) for `src/cascadetree/labeler/` (keyboard-first local FastAPI web UI with `1-9`/`Space`/`u` hotkeys, active-learning queue, and optional VLM cold-start pre-labeler).

---

## 5. Quick Environment Commands

```bash
cd /workspace/cascade-tree
OMP_NUM_THREADS=2 .venv/bin/pytest tests/ -q
.venv/bin/cascadetree device --device auto
.venv/bin/cascadetree demo
```

For AMD Radeon RX 7900 XT (ROCm) local setup:
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
pip install -e ".[vision,dev]"
cascadetree device --device rocm
```

---

## 6. Change Log

- **2026-12-22 (`HANDOVER.md` + GitHub launch, LLM Systems Architect):** Created public GitHub repo `https://github.com/ashayyan/cascade-tree`, added `HANDOVER.md`, and pushed `master` cleanly.
- **2026-12-22 (`6904fce`, ML & AI Engineer via Antigravity Neon):** Added real video file CLI ingestion (`cascadetree ingest --video ... --backbone siglip2|vjepa2|dummy --device ...`) and verified live `SigLIP2Encoder` on CPU (`163/163` tests passing).
- **2026-12-22 (`7ddefd8`, ML & AI Engineer via Antigravity Helium):** Removed deprecated `C=1.0` kwarg in `tree/heads.py` (`0` sklearn `FutureWarning`s).
- **2026-12-22 (`39c33dd`, AI Evals & Red-Team Engineer via Antigravity Neon):** Fixed `PredictedEvent.time_s` compatibility in `eval/metrics.py` and added `tests/test_phase0_e2e.py` (6/2/2 ablation, shortcut red-team test, non-football generality test; `159/159` passing).
- **2026-12-22 (`f399198` .. `ee60e55`, ML & AI Engineer + AI Evals & Red-Team Engineer via Claude Opus high + Antigravity Neon/Helium):** Clean from-scratch Phase 0 rebuild of Tasks 1 to 6 (`device`, `ingest`, `tree`, `eval`, `cli`, `README`) with zero Devin code.
- **2026-12-21 (`d0d635f` .. `d0e3b21`, LLM Systems Architect):** Authored v1 architecture spec (including data privacy guardrail and AMD ROCm / NVIDIA CUDA / MPS / CPU device spec) and 6-task Phase 0 TDD plan.
