# CascadeTree

CascadeTree is an open-source (Apache-2.0) cascading decision-tree engine for raw video and images.

It separates feature extraction from labeling and training:

1. Encode each sliding video window once with a frozen vision or video encoder.
2. Cache metadata in SQLite and embeddings as float16 NumPy memmaps in a local `FeatureStore`.
3. Train calibrated, per-node classifiers arranged as a YAML-defined decision tree, run soft or hard routing, and deduplicate detections with temporal NMS.

## Install

```bash
uv venv
source .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
# Vision encoders (PyTorch, transformers, OpenCV, Pillow)
pip install -e ".[vision]"

# Test runner
pip install -e ".[dev]"
```

## GPU and CPU setup

CascadeTree supports AMD ROCm, NVIDIA CUDA, Apple MPS, and CPU fallback. Auto-detection checks `rocm`, then `cuda`, then `mps`, then `cpu`.

### AMD ROCm (Radeon RX 7900 XT)

Install the PyTorch ROCm wheel before installing or running vision encoders:

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
pip install -e ".[vision]"
```

Verify detection:

```bash
cascadetree device --device rocm
```

### NVIDIA CUDA

Install PyTorch with CUDA support for your driver version, then:

```bash
pip install -e ".[vision]"
cascadetree device --device cuda
```

### Apple MPS

On Apple Silicon macOS with PyTorch installed:

```bash
pip install -e ".[vision]"
cascadetree device --device mps
```

### CPU fallback

No GPU or PyTorch installation is required for the core tree engine, `FeatureStore`, `dummy` encoder, or CLI tests:

```bash
cascadetree device --device cpu
```

To inspect whichever backend auto-selection picks:

```bash
cascadetree device --device auto
```

## CLI quickstart

Run the end-to-end synthetic smoke pipeline:

```bash
cascadetree demo
```

Validate a YAML tree specification:

```bash
cascadetree validate-spec tree.yaml
```

Ingest synthetic windows with the offline `dummy` backbone into a local store:

```bash
cascadetree ingest \
  --store ./store \
  --video-id match_01 \
  --duration 10.0 \
  --window-s 2.0 \
  --stride-s 0.5 \
  --backbone dummy \
  --device auto \
  --dim 64
```

Train a `CascadeTree` from labels stored in `./store`:

```bash
cascadetree train \
  --store ./store \
  --spec tree.yaml \
  --out ./model.joblib \
  --mode soft
```

Predict events on a cached video with temporal NMS:

```bash
cascadetree predict \
  --store ./store \
  --spec tree.yaml \
  --model ./model.joblib \
  --video-id match_01 \
  --mode soft \
  --nms-tolerance 1.0
```

## Running tests

```bash
OMP_NUM_THREADS=2 pytest
```

## License

Apache-2.0
