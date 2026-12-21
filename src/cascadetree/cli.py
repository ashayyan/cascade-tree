"""Command-line interface for CascadeTree."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

from cascadetree.device import resolve_device
from cascadetree.ingest import (
    DummyEncoder,
    FeatureStore,
    build_encoder,
    compute_windows,
    extract_window_frames,
)
from cascadetree.tree import CascadeTree, load_tree_spec, tree_spec_from_dict

_DEVICE_CHOICES = ("auto", "rocm", "cuda", "mps", "cpu")
_BACKBONE_CHOICES = ("dummy", "siglip2", "vjepa2")
_MODE_CHOICES = ("soft", "hard")


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2))


def _make_synthetic_frames(
    video_id: str,
    num_windows: int,
    *,
    num_frames: int = 2,
    height: int = 16,
    width: int = 16,
) -> list[np.ndarray]:
    """Generate deterministic RGB uint8 window arrays for offline dummy ingestion."""
    digest = hashlib.sha256(video_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    windows: list[np.ndarray] = []
    for idx in range(num_windows):
        base = rng.integers(0, 256, size=(num_frames, height, width, 3), dtype=np.uint8)
        # Shift intensity slightly by window index so consecutive windows differ smoothly.
        offset = np.uint8((idx * 17) % 256)
        windows.append(((base.astype(np.uint16) + offset) % 256).astype(np.uint8))
    return windows


def _make_demo_frames(num_windows: int) -> tuple[list[np.ndarray], list[str], list[str]]:
    """Create clearly separable synthetic windows and 2-level labels for the demo."""
    rng = np.random.default_rng(42)
    frames: list[np.ndarray] = []
    root_labels: list[str] = []
    child_labels: list[str] = []

    for idx in range(num_windows):
        noise = rng.integers(0, 20, size=(2, 16, 16, 3), dtype=np.uint8)
        if 3 <= idx <= 6:
            # Event type A: bright red-dominant signal with upward motion.
            clip = noise.copy()
            clip[0, :, :, 0] = np.clip(clip[0, :, :, 0].astype(np.int16) + 180, 0, 255)
            clip[1, :, :, 0] = np.clip(clip[1, :, :, 0].astype(np.int16) + 230, 0, 255)
            root_labels.append("event")
            child_labels.append("type_a")
        elif 10 <= idx <= 13:
            # Event type B: bright blue-dominant signal with downward motion.
            clip = noise.copy()
            clip[0, :, :, 2] = np.clip(clip[0, :, :, 2].astype(np.int16) + 230, 0, 255)
            clip[1, :, :, 2] = np.clip(clip[1, :, :, 2].astype(np.int16) + 180, 0, 255)
            root_labels.append("event")
            child_labels.append("type_b")
        else:
            # Background: dim green-tinted frame.
            clip = noise.copy()
            clip[:, :, :, 1] = np.clip(clip[:, :, :, 1].astype(np.int16) + 35, 0, 255)
            root_labels.append("none")
            child_labels.append("")
        frames.append(clip)

    return frames, root_labels, child_labels


def _cmd_device(args: argparse.Namespace) -> int:
    info = resolve_device(args.device)
    _print_json(asdict(info))
    return 0


def _cmd_validate_spec(args: argparse.Namespace) -> int:
    spec = load_tree_spec(args.spec_path)
    _print_json(
        {
            "name": spec.name,
            "version": spec.version,
            "backbone": spec.backbone,
            "root_id": spec.root_id,
            "num_nodes": len(spec.nodes),
            "topological_order": [node.id for node in spec.topological_order()],
        }
    )
    return 0


def _probe_video(video_path: Path) -> tuple[float, float]:
    """Probe a video file's duration (seconds) and FPS via OpenCV."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required to ingest video files. "
            "Install opencv-python-headless or cascadetree[vision]."
        ) from exc

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not video_path.is_file():
        raise RuntimeError(f"Video path is not a file: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open or read video file: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            raise RuntimeError(
                f"Failed to determine valid FPS for video file: {video_path} (got {fps!r})."
            )
        if not math.isfinite(frame_count) or frame_count <= 0.0:
            raise RuntimeError(
                f"Failed to determine valid frame count for video file: {video_path} "
                f"(got {frame_count!r})."
            )
        duration_s = frame_count / fps
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise RuntimeError(
                f"Failed to determine valid duration for video file: {video_path} "
                f"(got {duration_s!r})."
            )
        return duration_s, fps
    finally:
        cap.release()


def _cmd_ingest(args: argparse.Namespace) -> int:
    store_dir = Path(args.store)

    if args.video is not None:
        video_path = Path(args.video)
        if args.num_frames < 1:
            raise ValueError(f"--num-frames must be >= 1, got {args.num_frames!r}.")

        duration_s, fps = _probe_video(video_path)
        windows = compute_windows(
            duration_s=duration_s,
            window_s=args.window_s,
            stride_s=args.stride_s,
        )
        frames = [
            extract_window_frames(video_path, window, num_frames=args.num_frames)
            for window in windows
        ]

        encoder_kwargs: dict[str, Any] = {}
        if args.backbone == "dummy":
            encoder_kwargs["dim"] = args.dim
        elif args.model_id is not None:
            encoder_kwargs["model_id"] = args.model_id
        encoder = build_encoder(args.backbone, device=args.device, **encoder_kwargs)
        embeddings = encoder.encode_windows(frames)

        device_info = getattr(encoder, "device_info", None)
        resolved_device = (
            device_info.backend if device_info is not None else resolve_device(args.device).backend
        )

        window_tuples = [(w.window_idx, w.start_s, w.end_s) for w in windows]
        with FeatureStore(store_dir) as store:
            store.register_video(args.video_id, str(video_path), duration_s, fps)
            store.save_embeddings(args.video_id, encoder.name, window_tuples, embeddings)

        _print_json(
            {
                "video_id": args.video_id,
                "video_path": str(video_path),
                "backbone": encoder.name,
                "device": resolved_device,
                "duration_s": duration_s,
                "fps": fps,
                "num_windows": len(windows),
                "embedding_dim": int(embeddings.shape[1]),
                "store_dir": str(store_dir),
            }
        )
        return 0

    if args.backbone != "dummy":
        raise RuntimeError(
            f"Backbone {args.backbone!r} requires real decoded video frames. "
            "Pass --video <path.mp4> to ingest a real video, or use --backbone dummy "
            "for offline synthetic ingestion."
        )

    windows = compute_windows(
        duration_s=args.duration,
        window_s=args.window_s,
        stride_s=args.stride_s,
    )
    frames = _make_synthetic_frames(args.video_id, len(windows))
    encoder = build_encoder("dummy", device=args.device, dim=args.dim)
    embeddings = encoder.encode_windows(frames)

    window_tuples = [(w.window_idx, w.start_s, w.end_s) for w in windows]
    with FeatureStore(store_dir) as store:
        store.register_video(args.video_id, f"synthetic://{args.video_id}", args.duration, 0.0)
        store.save_embeddings(args.video_id, encoder.name, window_tuples, embeddings)

    _print_json(
        {
            "video_id": args.video_id,
            "backbone": encoder.name,
            "num_windows": len(windows),
            "embedding_dim": int(embeddings.shape[1]),
            "store_dir": str(store_dir),
        }
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    spec = load_tree_spec(args.spec)
    node_datasets: dict[str, tuple[np.ndarray, list[str]]] = {}

    with FeatureStore(args.store) as store:
        for node in spec.topological_order():
            X, y, _ = store.build_node_dataset(
                node.id,
                backbone=spec.backbone,
                lookahead=node.lookahead_windows,
            )
            if y:
                node_datasets[node.id] = (X, y)

    if not node_datasets:
        raise ValueError(
            f"No labeled windows found in {args.store!r} for backbone {spec.backbone!r}."
        )

    tree = CascadeTree(spec).fit(node_datasets)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tree, out_path)

    nodes_trained = [node.id for node in spec.topological_order() if node.id in tree.heads]
    _print_json(
        {
            "nodes_trained": nodes_trained,
            "out": str(out_path),
        }
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    spec = load_tree_spec(args.spec)
    model = joblib.load(args.model)
    if not isinstance(model, CascadeTree):
        raise TypeError(f"{args.model} does not contain a CascadeTree model.")

    with FeatureStore(args.store) as store:
        windows = store.list_windows(args.video_id, spec.backbone)
        if not windows:
            _print_json([])
            return 0
        raw_embeddings = store.load_embeddings(args.video_id, spec.backbone)
        row_idxs = [w["row_idx"] for w in windows]
        X = np.asarray(raw_embeddings[row_idxs], dtype=np.float32)
        window_times = [float(w["start_s"]) for w in windows]

    if args.mode == "soft":
        probs = model.predict_soft(X, video_id=args.video_id, window_times=window_times)
    else:
        probs = model.predict_hard(X)

    events = model.extract_events(
        probs,
        video_id=args.video_id,
        window_times=window_times,
        nms_tolerance_s=args.nms_tolerance,
    )
    _print_json([asdict(event) for event in events])
    return 0


def _run_demo(work_dir: Path) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    video_id = "demo_video"
    duration_s = 10.0
    window_s = 2.0
    stride_s = 0.5

    windows = compute_windows(duration_s=duration_s, window_s=window_s, stride_s=stride_s)
    frames, root_labels, child_labels = _make_demo_frames(len(windows))
    encoder = DummyEncoder(dim=32, seed=0)
    embeddings = encoder.encode_windows(frames)

    spec = tree_spec_from_dict(
        {
            "name": "demo_tree",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": window_s,
            "stride_s": stride_s,
            "nodes": [
                {
                    "id": "event_present",
                    "type": "binary",
                    "classes": ["none", "event"],
                    "threshold": 0.5,
                    "lookahead_windows": 1,
                },
                {
                    "id": "event_type",
                    "type": "binary",
                    "classes": ["type_a", "type_b"],
                    "parent": "event_present",
                    "parent_trigger": "event",
                    "threshold": 0.3,
                    "lookahead_windows": 0,
                },
            ],
        }
    )

    window_tuples = [(w.window_idx, w.start_s, w.end_s) for w in windows]
    with FeatureStore(work_dir) as store:
        store.register_video(video_id, f"synthetic://{video_id}", duration_s, 0.0)
        store.save_embeddings(video_id, spec.backbone, window_tuples, embeddings)

        for w, label in zip(windows, root_labels):
            store.save_label(video_id, w.window_idx, "event_present", label, source="demo")
        for w, label in zip(windows, child_labels):
            if label:
                store.save_label(video_id, w.window_idx, "event_type", label, source="demo")

        node_datasets: dict[str, tuple[np.ndarray, list[str]]] = {}
        for node in spec.topological_order():
            X_node, y_node, _ = store.build_node_dataset(
                node.id,
                backbone=spec.backbone,
                lookahead=node.lookahead_windows,
            )
            node_datasets[node.id] = (X_node, y_node)

        loaded_windows = store.list_windows(video_id, spec.backbone)
        raw_emb = store.load_embeddings(video_id, spec.backbone)
        X_video = np.asarray(raw_emb[[w["row_idx"] for w in loaded_windows]], dtype=np.float32)
        window_times = [float(w["start_s"]) for w in loaded_windows]

    tree = CascadeTree(spec).fit(node_datasets)
    probs = tree.predict_soft(X_video, video_id=video_id, window_times=window_times)
    events = tree.extract_events(probs, video_id=video_id, window_times=window_times, nms_tolerance_s=1.0)

    return {
        "work_dir": str(work_dir),
        "video_id": video_id,
        "backbone": spec.backbone,
        "num_windows": len(windows),
        "embedding_dim": int(embeddings.shape[1]),
        "nodes_trained": [node.id for node in spec.topological_order() if node.id in tree.heads],
        "num_events": len(events),
        "events": [asdict(event) for event in events],
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.work_dir:
        result = _run_demo(Path(args.work_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="cascadetree_demo_") as tmp:
            result = _run_demo(Path(tmp))
    _print_json(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``cascadetree`` CLI."""
    parser = argparse.ArgumentParser(
        prog="cascadetree",
        description="Cascading decision-tree engine for video and image streams.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    device_parser = subparsers.add_parser(
        "device",
        help="Resolve and display the active compute backend.",
    )
    device_parser.add_argument(
        "--device",
        default="auto",
        choices=_DEVICE_CHOICES,
        help="Compute backend selector (default: auto).",
    )
    device_parser.set_defaults(func=_cmd_device)

    validate_parser = subparsers.add_parser(
        "validate-spec",
        help="Validate a YAML tree specification and print its topology.",
    )
    validate_parser.add_argument("spec_path", help="Path to the YAML tree spec file.")
    validate_parser.set_defaults(func=_cmd_validate_spec)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Compute windows, encode embeddings, and store them in FeatureStore.",
    )
    ingest_parser.add_argument("--store", required=True, help="FeatureStore directory.")
    ingest_parser.add_argument("--video-id", required=True, help="Unique video identifier.")
    source_group = ingest_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--video",
        default=None,
        type=Path,
        help="Path to a video file to decode and ingest.",
    )
    source_group.add_argument(
        "--duration",
        default=None,
        type=float,
        help="Synthetic video duration in seconds (for --backbone dummy).",
    )
    ingest_parser.add_argument(
        "--window-s", default=2.0, type=float, help="Window length in seconds (default: 2.0)."
    )
    ingest_parser.add_argument(
        "--stride-s", default=0.5, type=float, help="Window stride in seconds (default: 0.5)."
    )
    ingest_parser.add_argument(
        "--num-frames",
        default=4,
        type=int,
        help="Number of frames to sample per window when using --video (default: 4).",
    )
    ingest_parser.add_argument(
        "--backbone",
        default="dummy",
        choices=_BACKBONE_CHOICES,
        help="Encoder backbone (default: dummy).",
    )
    ingest_parser.add_argument(
        "--model-id",
        default=None,
        type=str,
        help="Optional HuggingFace model ID override for siglip2/vjepa2 encoders.",
    )
    ingest_parser.add_argument(
        "--device",
        default="auto",
        choices=_DEVICE_CHOICES,
        help="Compute backend selector (default: auto).",
    )
    ingest_parser.add_argument(
        "--dim",
        default=64,
        type=int,
        help="Embedding dimension for the dummy encoder (default: 64).",
    )
    ingest_parser.set_defaults(func=_cmd_ingest)

    train_parser = subparsers.add_parser(
        "train",
        help="Fit a CascadeTree from labels in FeatureStore.",
    )
    train_parser.add_argument("--store", required=True, help="FeatureStore directory.")
    train_parser.add_argument("--spec", required=True, help="Path to the YAML tree spec.")
    train_parser.add_argument("--out", required=True, help="Output path for the model artifact.")
    train_parser.add_argument(
        "--mode",
        default="soft",
        choices=_MODE_CHOICES,
        help="Default routing mode (default: soft).",
    )
    train_parser.set_defaults(func=_cmd_train)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Run a trained CascadeTree on cached embeddings and emit NMS events.",
    )
    predict_parser.add_argument("--store", required=True, help="FeatureStore directory.")
    predict_parser.add_argument("--spec", required=True, help="Path to the YAML tree spec.")
    predict_parser.add_argument("--model", required=True, help="Path to the trained model artifact.")
    predict_parser.add_argument("--video-id", required=True, help="Video identifier to score.")
    predict_parser.add_argument(
        "--mode",
        default="soft",
        choices=_MODE_CHOICES,
        help="Routing mode: soft or hard (default: soft).",
    )
    predict_parser.add_argument(
        "--nms-tolerance",
        default=1.0,
        type=float,
        help="Temporal NMS tolerance in seconds (default: 1.0).",
    )
    predict_parser.set_defaults(func=_cmd_predict)

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run a fast end-to-end synthetic smoke pipeline.",
    )
    demo_parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional directory for demo artifacts (uses a temp dir if omitted).",
    )
    demo_parser.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the ``cascadetree`` command."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1

    try:
        return int(args.func(args))
    except (FileNotFoundError, OSError, ValueError, RuntimeError, TypeError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
