#!/usr/bin/env python
"""One-command Phase 0 Go/No-Go benchmark for CascadeTree.

Datasets:
  synthetic       Deterministic 6/2/2 match-level fixture (offline, seconds on CPU).
  soccertrack-v2  SoccerTrack v2 videos + BAS (+ GSR) from --data-dir (official split).
  ucf101-subset   Non-football generality check on train/val/test class folders.

Compares Flat (A) vs Hard cascade (B) vs Soft cascade with lookahead (C), measures
Stage 1 recall under a false-positive budget, latency vs an *assumed* VLM baseline,
and a subject-masking shortcut ablation, then evaluates the four Phase 0 gates.

Exit codes: 0 = GO / check passed, 1 = NO-GO / check failed (report still written),
2 = usage or data error.

Examples:
  python scripts/run_phase0_benchmark.py --dataset synthetic
  HF_TOKEN=... python scripts/run_phase0_benchmark.py --dataset soccertrack-v2 \\
      --data-dir data/soccertrack-v2 --device rocm --output-md phase0.md
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "src" / "cascadetree").is_dir():
    # Run against this checkout's sources even if another one is pip-installed.
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from cascadetree.device import DeviceInfo, resolve_device  # noqa: E402
from cascadetree.eval import (  # noqa: E402
    SOCCERTRACK_V2_CLASS_MAP,
    EventPrediction,
    GroundTruthEvent,
    ShortcutAblationResult,
    SoccerTrackDataError,
    SplitAssignment,
    VideoSplitter,
    assert_no_video_leakage,
    compute_shortcut_delta,
    discover_soccertrack_matches,
    evaluate_events,
    evaluate_phase0_gates,
    evaluate_stage1_at_fp_budget,
    load_bas_events,
    load_gsr_subject_boxes,
    resolve_soccertrack_split,
)
from cascadetree.eval.benchmark import _get_git_sha  # noqa: E402
from cascadetree.ingest import (  # noqa: E402
    BaseEncoder,
    CropBox,
    FeatureStore,
    WindowSpec,
    build_encoder,
    compute_windows,
    extract_window_frames,
    mask_subject_box,
)
from cascadetree.tree import (  # noqa: E402
    DEFAULT_NEGATIVE_LABELS,
    CascadeTree,
    FlatBaselineClassifier,
    PredictedEvent,
    TreeSpec,
    load_tree_spec,
    temporal_nms,
    tree_spec_from_dict,
)

EXIT_GO = 0
EXIT_NO_GO = 1
EXIT_DATA_ERROR = 2

DEFAULT_SPEC = _REPO_ROOT / "examples" / "soccertrack_v2_tree.yaml"
UCF101_URL = "https://huggingface.co/datasets/aisuko/ucf101-subset"
_VIDEO_SUFFIXES = (".mp4", ".avi", ".mkv", ".mov", ".webm")
_ENCODE_CHUNK = 32


class DataError(RuntimeError):
    """Dataset missing or malformed; reported with exit code 2."""


def _log(message: str) -> None:
    print(f"[phase0] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Tree helpers
# ---------------------------------------------------------------------------


def _is_negative(label: str) -> bool:
    return label.lower() in DEFAULT_NEGATIVE_LABELS


def _root_positive(spec: TreeSpec) -> str:
    root = spec.nodes[spec.root_id]
    positives = [c for c in root.classes if not _is_negative(c)]
    if len(positives) != 1:
        raise ValueError(
            f"Root node {root.id!r} must have exactly one non-negative class, got {root.classes}."
        )
    return positives[0]


def _leaf_classes(spec: TreeSpec) -> frozenset[str]:
    """Classes that no child node refines, excluding negatives and the root trigger."""
    triggers = {(n.parent, n.parent_trigger) for n in spec.nodes.values() if n.parent}
    return frozenset(
        c
        for node in spec.nodes.values()
        if node.id != spec.root_id
        for c in node.classes
        if not _is_negative(c) and (node.id, c) not in triggers
    )


def _node_labels_for_leaf(spec: TreeSpec, leaf: str) -> dict[str, str]:
    """Labels along the path to ``leaf``; unknown leaves are Stage 1 positives only."""
    for node in spec.topological_order():
        if node.id != spec.root_id and leaf in node.classes:
            labels = {node.id: leaf}
            current = node
            while current.parent is not None:
                labels[current.parent] = str(current.parent_trigger)
                current = spec.nodes[current.parent]
            return labels
    return {spec.root_id: _root_positive(spec)}


def _balanced_subsample(labels: Sequence[str], budget: int | None, rng: np.random.Generator) -> list[int]:
    """Round-robin across classes (shuffled within each) up to ``budget`` rows."""
    if budget is None or budget >= len(labels):
        return list(range(len(labels)))
    by_class: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        by_class.setdefault(label, []).append(i)
    queues = [list(rng.permutation(idxs)) for _, idxs in sorted(by_class.items())]
    chosen: list[int] = []
    while len(chosen) < budget:
        for queue in queues:
            if queue and len(chosen) < budget:
                chosen.append(int(queue.pop(0)))
    return sorted(chosen)


# ---------------------------------------------------------------------------
# Shared A/B/C benchmark core
# ---------------------------------------------------------------------------


@dataclass
class VideoRecord:
    """Window labels and ground truth for one video already embedded in the store."""

    video_id: str
    duration_s: float
    window_times: list[float]
    node_labels: dict[str, list[str | None]]
    flat_labels: list[str | None]
    gt_stage1: list[GroundTruthEvent]
    gt_leaf: list[GroundTruthEvent]


def _records_from_events(
    spec: TreeSpec,
    video_id: str,
    duration_s: float,
    windows: Sequence[WindowSpec],
    events: Sequence[GroundTruthEvent],
) -> VideoRecord:
    """Label each event's window ``floor(t / stride)``; other windows covering it are ignored."""
    n = len(windows)
    positive = _root_positive(spec)
    leaves = _leaf_classes(spec)
    node_labels: dict[str, list[str | None]] = {node_id: [None] * n for node_id in spec.nodes}
    node_labels[spec.root_id] = ["none"] * n
    flat: list[str | None] = ["none"] * n
    assigned: set[int] = set()
    covering: set[int] = set()

    for event in sorted(events, key=lambda e: e.t_sec):
        idx = min(int(math.floor(event.t_sec / spec.stride_s + 1e-9)), n - 1)
        for j in range(max(0, idx - math.ceil(spec.window_s / spec.stride_s)), min(n, idx + 2)):
            if windows[j].start_s <= event.t_sec <= windows[j].end_s:
                covering.add(j)
        if idx in assigned:  # Keep the first event when two share a window.
            continue
        assigned.add(idx)
        for node_id, label in _node_labels_for_leaf(spec, event.label).items():
            node_labels[node_id][idx] = label
        flat[idx] = event.label

    for j in covering - assigned:
        node_labels[spec.root_id][j] = None
        flat[j] = None

    return VideoRecord(
        video_id=video_id,
        duration_s=float(duration_s),
        window_times=[float(w.start_s) for w in windows],
        node_labels=node_labels,
        flat_labels=flat,
        gt_stage1=[GroundTruthEvent(video_id, positive, e.t_sec) for e in events],
        gt_leaf=[e for e in events if e.label in leaves],
    )


def _video_matrix(store: FeatureStore, video_id: str, key: str) -> np.ndarray:
    windows = store.list_windows(video_id, key)
    raw = store.load_embeddings(video_id, key)
    return np.asarray(raw[[w["row_idx"] for w in windows]], dtype=np.float32)


def _leaf_events(
    tree: CascadeTree,
    probs: Mapping[str, Any],
    video_id: str,
    times: list[float],
    leaves: frozenset[str],
    nms_tolerance_s: float,
) -> list[PredictedEvent]:
    targets = [node_id for node_id in probs if node_id != tree.spec.root_id]
    if not targets:
        return []
    events = tree.extract_events(
        probs, video_id=video_id, window_times=times, nms_tolerance_s=nms_tolerance_s, target_nodes=targets
    )
    return [e for e in events if e.label in leaves]


def run_cascade_benchmark(
    store: FeatureStore,
    spec: TreeSpec,
    key: str,
    records: Mapping[str, VideoRecord],
    split: SplitAssignment,
    *,
    labels_per_node: int | None,
    seed: int,
    masked_key: str | None,
    masked_skip_reason: str,
    max_fp_per_min: float,
    tolerance_s: float = 1.0,
    flat_threshold: float = 0.40,
) -> dict[str, Any]:
    """Train A/B/C on ``split.train`` and evaluate them on ``split.test``."""
    assert_no_video_leakage(split)
    leaves = _leaf_classes(spec)
    positive = _root_positive(spec)

    # Only training videos get labels in the store, so test labels cannot leak.
    for vid in split.train:
        for node_id, labels in records[vid].node_labels.items():
            for idx, label in enumerate(labels):
                if label is not None:
                    store.save_label(vid, idx, node_id, label, source="phase0_benchmark")

    rng = np.random.default_rng(seed)
    node_datasets: dict[str, tuple[np.ndarray, list[str]]] = {}
    labels_used: dict[str, int] = {}
    selected: set[tuple[str, int]] = set()
    for node in spec.topological_order():
        X, y, meta = store.build_node_dataset(
            node.id, backbone=key, video_ids=list(split.train), lookahead=node.lookahead_windows
        )
        if len(set(y)) < 2:
            _log(f"node {node.id!r}: fewer than 2 classes in training labels, skipped")
            continue
        keep = _balanced_subsample(y, labels_per_node, rng)
        node_datasets[node.id] = (X[keep], [y[i] for i in keep])
        labels_used[node.id] = len(keep)
        selected.update((meta[i]["video_id"], int(meta[i]["window_idx"])) for i in keep)
    if spec.root_id not in node_datasets:
        raise DataError(f"Root node {spec.root_id!r} needs at least 2 classes among training labels.")
    tree = CascadeTree(spec).fit(node_datasets)

    # Baseline A sees exactly the windows any cascade node was trained on.
    flat_X: list[np.ndarray] = []
    flat_y: list[str] = []
    for vid in split.train:
        X_vid = _video_matrix(store, vid, key)
        for idx, label in enumerate(records[vid].flat_labels):
            if label is not None and (vid, idx) in selected:
                flat_X.append(X_vid[idx])
                flat_y.append(label)
    flat = FlatBaselineClassifier().fit(np.stack(flat_X), flat_y)

    events: dict[str, list[PredictedEvent]] = {"flat": [], "hard": [], "soft": [], "stage1": []}
    gt_leaf: list[GroundTruthEvent] = []
    gt_stage1: list[GroundTruthEvent] = []
    test_windows = 0
    soft_elapsed = 0.0
    test_X: dict[str, np.ndarray] = {}
    for vid in split.test:
        rec = records[vid]
        times = rec.window_times
        X_vid = test_X[vid] = _video_matrix(store, vid, key)
        gt_leaf.extend(rec.gt_leaf)
        gt_stage1.extend(rec.gt_stage1)
        test_windows += len(times)

        t0 = time.perf_counter()
        soft = tree.predict_soft(X_vid, video_id=vid, window_times=times)
        events["stage1"].extend(
            tree.extract_events(soft, video_id=vid, window_times=times, nms_tolerance_s=tolerance_s, target_nodes=[spec.root_id])
        )
        events["soft"].extend(_leaf_events(tree, soft, vid, times, leaves, tolerance_s))
        soft_elapsed += time.perf_counter() - t0

        events["hard"].extend(_leaf_events(tree, tree.predict_hard(X_vid), vid, times, leaves, tolerance_s))
        raw_flat = [
            PredictedEvent(vid, "flat", cls, float(times[t]), float(arr[t]), int(t))
            for cls, arr in flat.predict_proba(X_vid).items()
            if cls in leaves
            for t in np.flatnonzero(arr > flat_threshold)
        ]
        events["flat"].extend(temporal_nms(raw_flat, tolerance_s=tolerance_s))

    total_minutes = sum(records[v].duration_s for v in split.test) / 60.0
    stage1 = evaluate_stage1_at_fp_budget(
        events["stage1"],
        gt_stage1,
        total_minutes=total_minutes,
        max_fp_per_min=max_fp_per_min,
        tolerance_sec=tolerance_s,
        positive_label=positive,
    )
    reports = {mode: evaluate_events(events[mode], gt_leaf, tolerance_sec=tolerance_s) for mode in ("flat", "hard", "soft")}
    soft_f1 = reports["soft"].macro_f1

    if masked_key is not None:
        masked_events: list[PredictedEvent] = []
        for vid in split.test:
            times = records[vid].window_times
            probs = tree.predict_soft(_video_matrix(store, vid, masked_key), video_id=vid, window_times=times)
            masked_events.extend(_leaf_events(tree, probs, vid, times, leaves, tolerance_s))
        masked_f1 = evaluate_events(masked_events, gt_leaf, tolerance_sec=tolerance_s).macro_f1
        shortcut = compute_shortcut_delta(soft_f1, masked_f1)
        shortcut_info = {"status": "ran", "reason": ""}
    else:
        # Without the ablation the gate cannot be verified, so it must not pass.
        shortcut = compute_shortcut_delta(soft_f1, soft_f1)
        shortcut_info = {"status": "skipped", "reason": masked_skip_reason}

    return {
        "tree": tree,
        "nodes_trained": [n.id for n in spec.topological_order() if n.id in tree.heads],
        "labels_used_per_node": labels_used,
        "flat_train_windows": len(flat_y),
        "stage1_metrics": stage1,
        "eval_reports": reports,
        "macro_f1": {mode: float(r.macro_f1) for mode, r in reports.items()},
        "shortcut": shortcut,
        "shortcut_info": shortcut_info,
        "cascade_latency_ms_per_window": 1000.0 * soft_elapsed / max(test_windows, 1),
        "num_test_windows": test_windows,
        "num_test_events": {"stage1": len(gt_stage1), "leaf": len(gt_leaf)},
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _device_dict(info: DeviceInfo) -> dict[str, str]:
    return {"backend": info.backend, "torch_device": info.torch_device, "dtype": info.dtype, "name": info.name}


def build_phase0_report(
    *,
    args: argparse.Namespace,
    spec: TreeSpec,
    spec_text: str,
    spec_backbone: str,
    device: DeviceInfo,
    split: SplitAssignment,
    split_source: str,
    result: Mapping[str, Any],
    non_football: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    latency_ms = float(result["cascade_latency_ms_per_window"])
    n_windows = int(result["num_test_windows"])
    vlm_latency_ms = float(args.vlm_latency_ms)
    vlm_cost = float(args.vlm_cost_usd) * n_windows
    shortcut: ShortcutAblationResult = result["shortcut"]
    gates = evaluate_phase0_gates(
        stage1_recall=result["stage1_metrics"].recall,
        flat_f1_150=result["macro_f1"]["flat"],
        hard_f1_150=result["macro_f1"]["hard"],
        soft_f1_150=result["macro_f1"]["soft"],
        cascade_latency_ms=latency_ms,
        vlm_latency_ms=vlm_latency_ms,
        cascade_cost_usd=0.0,
        vlm_cost_usd=vlm_cost,
        shortcut=shortcut,
        non_football_passed=bool(non_football.get("passed", False)),
    )
    report: dict[str, Any] = {
        "dataset": args.dataset,
        "verdict": "GO" if gates.all_passed else "NO-GO",
        "backbone": args.backbone,
        "spec_backbone": spec_backbone,
        "spec_path": str(args.spec),
        "tree_config_sha256": hashlib.sha256(spec_text.encode("utf-8")).hexdigest(),
        "tree_name": spec.name,
        "device": _device_dict(device),
        "git_sha": _get_git_sha(),
        "seed": int(args.seed),
        "split": split.to_dict(),
        "split_source": split_source,
        "labels_per_node": args.labels_per_node,
        "labels_used_per_node": dict(result["labels_used_per_node"]),
        "flat_train_windows": int(result["flat_train_windows"]),
        "nodes_trained": list(result["nodes_trained"]),
        "num_test_windows": n_windows,
        "num_test_events": dict(result["num_test_events"]),
        "stage1_metrics": result["stage1_metrics"].to_dict(),
        "macro_f1": dict(result["macro_f1"]),
        "eval_reports": {mode: r.to_dict() for mode, r in result["eval_reports"].items()},
        "latency_and_cost": {
            "cascade_latency_ms_per_window": latency_ms,
            "vlm_latency_ms_per_window": vlm_latency_ms,
            "latency_speedup": vlm_latency_ms / max(latency_ms, 1e-9),
            "cascade_cost_usd": 0.0,
            "vlm_cost_usd": vlm_cost,
            "vlm_baseline_source": "assumed",
            "note": "Cascade latency is measured after one-time encoding; VLM figures are "
            "--vlm-latency-ms / --vlm-cost-usd assumptions, not measurements.",
        },
        "shortcut_ablation": {**shortcut.to_dict(), **result["shortcut_info"]},
        "non_football_result": dict(non_football),
        "gates": gates.to_dict(),
    }
    if extra:
        report.update(extra)
    return report


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def render_phase0_markdown(report: Mapping[str, Any]) -> str:
    gates = report["gates"]
    s1 = report["stage1_metrics"]
    f1 = report["macro_f1"]
    lat = report["latency_and_cost"]
    sc = report["shortcut_ablation"]
    nf = report["non_football_result"]

    def mark(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    shortcut_text = (
        f"masked F1 drop={_fmt(sc['f1_drop'])} (need >= {_fmt(sc['min_required_drop'])})"
        if sc["status"] == "ran"
        else f"ablation skipped: {sc['reason']}"
    )
    lines = [
        f"# Phase 0 Go/No-Go report: {report['verdict']}",
        "",
        f"- Dataset: `{report['dataset']}` (split: {report['split_source']}, "
        f"{len(report['split']['train'])}/{len(report['split']['val'])}/{len(report['split']['test'])} train/val/test)",
        f"- Backbone: `{report['backbone']}` on `{report['device']['backend']}` ({report['device']['name']})",
        f"- Tree: `{report['tree_name']}` sha256 `{report['tree_config_sha256'][:12]}`, git `{report['git_sha'][:12]}`",
        f"- Labels per node: {report['labels_used_per_node']} (budget {report['labels_per_node']})",
        f"- Test: {report['num_test_windows']} windows, {report['num_test_events']['leaf']} leaf events",
        "",
        "## Gates",
        "",
        "| # | Gate | Result | Evidence |",
        "|---|------|--------|----------|",
        f"| 1 | Stage 1 recall >= 0.90 at <= {s1['max_fp_per_min']:g} FP/min | {mark(gates['stage1_recall_passed'])} "
        f"| recall={_fmt(s1['recall'])}, precision={_fmt(s1['precision'])}, FP/min={_fmt(s1['fp_per_min'])} |",
        f"| 2 | Cascade advantage: Soft C > Flat A and Hard B (macro F1) | {mark(gates['cascade_advantage_passed'])} "
        f"| soft={_fmt(f1['soft'])}, flat={_fmt(f1['flat'])}, hard={_fmt(f1['hard'])} |",
        f"| 3 | Latency and cost >= 10x vs VLM baseline | {mark(gates['latency_cost_passed'])} "
        f"| {lat['cascade_latency_ms_per_window']:.3f} ms/window vs {lat['vlm_latency_ms_per_window']:g} ms "
        f"({lat['latency_speedup']:.0f}x), ${lat['cascade_cost_usd']:.2f} vs ${lat['vlm_cost_usd']:.2f} |",
        f"| 4 | Shortcut and generality | {mark(gates['shortcut_and_generality_passed'])} "
        f"| {shortcut_text}; non-football passed={nf.get('passed', False)} |",
        "",
    ]
    if gates["reasons"]:
        lines += ["## Failure reasons", ""] + [f"- {r}" for r in gates["reasons"]] + [""]
    lines += [
        "## Caveats",
        "",
        "- VLM baseline latency/cost are assumed inputs, not measurements.",
    ]
    if report["dataset"] == "synthetic":
        lines.append("- Synthetic fixtures validate the pipeline only; they are not evidence about real football video.")
    if report["split_source"] != "official" and report["dataset"] == "soccertrack-v2":
        lines.append("- Only a subset of matches was available; results are not comparable to the official split.")
    if nf.get("reason"):
        lines.append(f"- Non-football check: {nf['reason']}")
    return "\n".join(lines) + "\n"


def _write_outputs(report: Mapping[str, Any], markdown: str, args: argparse.Namespace) -> None:
    text = json.dumps(report, indent=2, sort_keys=True, default=float)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    if args.output_md:
        path = Path(args.output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

_SYN_BOX = CropBox(x1=2, y1=2, x2=14, y2=14, label="player_ball")
_SYN_FAMILY_COLORS = {
    "pass": ((15, 20, 155), (15, 20, 235)),
    "shot": ((155, 20, 15), (235, 20, 15)),
    "drive": ((150, 150, 15), (230, 230, 15)),
    "set_piece": ((150, 15, 150), (230, 15, 230)),
    "defensive": ((15, 150, 150), (15, 230, 230)),
}
# window_idx -> leaf. Events are 4 windows apart so pass follow-through (t+1, t+2) never overlaps.
_SYN_SCHEDULE = {
    2: "drive", 6: "short_pass", 10: "shot", 14: "high_or_cross", 18: "set_piece",
    22: "defensive", 26: "drive", 30: "short_pass", 34: "defensive", 38: "high_or_cross",
    42: "shot", 46: "set_piece", 50: "short_pass", 54: "high_or_cross",
}
# Passes whose kick looks partly like a shot; more so on test matches (distribution shift).
_SYN_BORDERLINE = frozenset({30, 38})
_SYN_DURATION_S = 60.0


def _syn_pitch(rng: np.random.Generator) -> np.ndarray:
    clip = rng.integers(0, 8, size=(2, 16, 16, 3), dtype=np.int16)
    clip += np.array([8, 36, 8], dtype=np.int16)
    return clip.astype(np.uint8)


def _syn_paint(clip: np.ndarray, colors: tuple[Sequence[float], Sequence[float]], rng: np.random.Generator) -> None:
    b = _SYN_BOX
    for f, color in enumerate(colors):
        noise = rng.integers(-6, 7, size=(b.y2 - b.y1, b.x2 - b.x1, 3), dtype=np.int16)
        patch = np.asarray(color, dtype=np.int16).reshape(1, 1, 3) + noise
        clip[f, b.y1 : b.y2, b.x1 : b.x2] = np.clip(patch, 0, 255).astype(np.uint8)


def _syn_followthrough(clip: np.ndarray, subtype: str, rng: np.random.Generator) -> None:
    b = _SYN_BOX
    mid_y, mid_x = (b.y1 + b.y2) // 2, (b.x1 + b.x2) // 2
    if subtype == "short_pass":
        ys, xs, color = slice(b.y1, mid_y), slice(mid_x, b.x2), (15, 220, 20)
    else:
        ys, xs, color = slice(mid_y, b.y2), slice(b.x1, mid_x), (220, 195, 15)
    noise = rng.integers(-5, 6, size=(ys.stop - ys.start, xs.stop - xs.start, 3), dtype=np.int16)
    patch = np.clip(np.asarray(color, dtype=np.int16).reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)
    clip[:, ys, xs] = patch


def _check_synthetic_spec(spec: TreeSpec) -> None:
    for leaf in set(_SYN_SCHEDULE.values()):
        path = _node_labels_for_leaf(spec, leaf)
        if len(path) < 2:
            raise ValueError(
                f"--dataset synthetic needs a spec with leaf class {leaf!r} (as in {DEFAULT_SPEC.name})."
            )
    family_node = next(n for n in spec.nodes.values() if "pass" in n.classes and n.id != spec.root_id)
    missing = set(_SYN_FAMILY_COLORS) - set(family_node.classes)
    if missing:
        raise ValueError(f"--dataset synthetic needs action families {sorted(missing)} in node {family_node.id!r}.")


def _syn_match(spec: TreeSpec, match_idx: int, video_id: str, borderline_weight: float):
    rng = np.random.default_rng(1000 + match_idx)
    windows = compute_windows(_SYN_DURATION_S, spec.window_s, spec.stride_s)
    frames = [_syn_pitch(rng) for _ in windows]
    pass_colors = np.asarray(_SYN_FAMILY_COLORS["pass"], dtype=float)
    shot_colors = np.asarray(_SYN_FAMILY_COLORS["shot"], dtype=float)
    events: list[GroundTruthEvent] = []
    for idx, leaf in sorted(_SYN_SCHEDULE.items()):
        family_label = "pass" if leaf in ("short_pass", "high_or_cross") else leaf
        if idx in _SYN_BORDERLINE and family_label == "pass":
            blend = np.rint((1.0 - borderline_weight) * pass_colors + borderline_weight * shot_colors)
            colors = (tuple(blend[0]), tuple(blend[1]))
        else:
            colors = _SYN_FAMILY_COLORS[family_label]
        _syn_paint(frames[idx], colors, rng)
        if family_label == "pass":
            for offset in (1, 2):
                if idx + offset < len(frames):
                    _syn_followthrough(frames[idx + offset], leaf, rng)
        events.append(GroundTruthEvent(video_id, leaf, windows[idx].start_s))
    record = _records_from_events(spec, video_id, _SYN_DURATION_S, windows, events)
    return windows, frames, record


def _syn_non_football(store_dir: Path, seed: int) -> dict[str, Any]:
    """2-stage static-camera anomaly tree, as a zero-code-change generality check."""
    spec = tree_spec_from_dict(
        {
            "name": "synthetic_cctv_anomaly", "version": "1.0", "backbone": "dummy",
            "window_s": 1.0, "stride_s": 1.0,
            "nodes": [
                {"id": "anomaly_present", "type": "binary", "classes": ["none", "anomaly_present"], "threshold": 0.5},
                {"id": "anomaly_type", "type": "binary", "classes": ["equipment_fault", "intrusion"],
                 "parent": "anomaly_present", "parent_trigger": "anomaly_present", "threshold": 0.4},
            ],
        }
    )
    cams = [f"cam_{i:02d}" for i in range(6)]
    split = VideoSplitter.split(cams, train_n=4, val_n=1, test_n=1, seed=seed)
    encoder = build_encoder("dummy", dim=32, seed=3)
    duration = 24.0
    records: dict[str, VideoRecord] = {}
    with FeatureStore(store_dir) as store:
        for i, cam in enumerate(cams):
            rng = np.random.default_rng(3000 + i)
            windows = compute_windows(duration, spec.window_s, spec.stride_s)
            events: list[GroundTruthEvent] = []
            frames = []
            for w in windows:
                frame = rng.integers(35, 55, size=(16, 16, 3), dtype=np.uint8)
                if w.window_idx in (3, 10, 17):
                    frame[4:12, 4:12] = (240, 160, 15)
                    events.append(GroundTruthEvent(cam, "equipment_fault", w.start_s))
                elif w.window_idx in (6, 13, 20):
                    frame[8:16, 2:10] = (15, 60, 245)
                    events.append(GroundTruthEvent(cam, "intrusion", w.start_s))
                frames.append(frame)
            store.register_video(cam, f"synthetic://{cam}", duration, 1.0)
            store.save_embeddings(cam, "dummy", [(w.window_idx, w.start_s, w.end_s) for w in windows], encoder.encode_windows(frames))
            records[cam] = _records_from_events(spec, cam, duration, windows, events)
        result = run_cascade_benchmark(
            store, spec, "dummy", records, split, labels_per_node=None, seed=seed,
            masked_key=None, masked_skip_reason="not applicable", max_fp_per_min=10.0,
        )
    recall = float(result["stage1_metrics"].recall)
    f1 = float(result["macro_f1"]["soft"])
    return {
        "dataset": "synthetic-cctv",
        "passed": bool(recall >= 0.90 and f1 >= 0.70),
        "stage1_recall": recall,
        "leaf_macro_f1": f1,
        "criteria": "stage1_recall >= 0.90 and leaf_macro_f1 >= 0.70",
    }


def run_synthetic(args: argparse.Namespace, spec: TreeSpec, spec_text: str, device: DeviceInfo, encoder: BaseEncoder, work_dir: Path) -> dict[str, Any]:
    _check_synthetic_spec(spec)
    spec_backbone = spec.backbone
    key = encoder.name
    spec = replace(spec, backbone=key)
    match_ids = [f"synthetic_match_{i:02d}" for i in range(10)]
    split = VideoSplitter.split(match_ids, train_n=6, val_n=2, test_n=2, seed=args.seed)
    masked_key = f"{key}__masked"

    records: dict[str, VideoRecord] = {}
    with FeatureStore(work_dir / "football") as store:
        for i, mid in enumerate(match_ids):
            # Test-match borderline passes look more shot-like than any seen in training.
            windows, frames, record = _syn_match(spec, i, mid, 0.52 if mid in split.test else 0.35)
            tuples = [(w.window_idx, w.start_s, w.end_s) for w in windows]
            store.register_video(mid, f"synthetic://{mid}", _SYN_DURATION_S, 0.0)
            store.save_embeddings(mid, key, tuples, encoder.encode_windows(frames))
            if mid in split.test:
                masked = [np.stack([mask_subject_box(f, _SYN_BOX) for f in clip]) for clip in frames]
                store.save_embeddings(mid, masked_key, tuples, encoder.encode_windows(masked))
            records[mid] = record
        result = run_cascade_benchmark(
            store, spec, key, records, split, labels_per_node=args.labels_per_node, seed=args.seed,
            masked_key=masked_key, masked_skip_reason="", max_fp_per_min=args.max_fp_per_min,
        )
    non_football = _syn_non_football(work_dir / "non_football", args.seed)
    return build_phase0_report(
        args=args, spec=spec, spec_text=spec_text, spec_backbone=spec_backbone, device=device,
        split=split, split_source="video_splitter_synthetic", result=result, non_football=non_football,
    )


# ---------------------------------------------------------------------------
# Real video ingestion (SoccerTrack v2, UCF101)
# ---------------------------------------------------------------------------


def _frame_indices(window: WindowSpec, num_frames: int, fps: float, frame_count: int) -> list[int]:
    """Frame numbers sampled by ``extract_window_frames`` for ``window``."""
    if num_frames == 1:
        stamps = [0.5 * (window.start_s + window.end_s)]
    else:
        stamps = [float(t) for t in np.linspace(window.start_s, window.end_s, num_frames, endpoint=True)]
    return [max(0, min(frame_count - 1, int(round(t * fps)))) for t in stamps]


def _ingest_video(
    store: FeatureStore,
    video_id: str,
    video_path: Path,
    spec: TreeSpec,
    encoder: BaseEncoder,
    key: str,
    num_frames: int,
    masked_key: str | None = None,
    boxes: Mapping[int, list[tuple[int, int, int, int]]] | None = None,
    frame_offset: int = 0,
) -> tuple[float, list[WindowSpec]]:
    """Encode every window (and its subject-masked twin) unless already cached."""
    from cascadetree.cli import _probe_video

    duration_s, fps = _probe_video(video_path)
    windows = compute_windows(duration_s, spec.window_s, spec.stride_s)
    frame_count = max(1, int(round(duration_s * fps)))
    tuples = [(w.window_idx, w.start_s, w.end_s) for w in windows]
    store.register_video(video_id, str(video_path), duration_s, fps)

    def cached(k: str) -> bool:
        return len(store.list_windows(video_id, k)) == len(windows)

    need_plain = not cached(key)
    need_masked = masked_key is not None and not cached(masked_key)
    if not (need_plain or need_masked):
        _log(f"{video_id}: using cached embeddings ({len(windows)} windows)")
        return duration_s, windows

    _log(f"{video_id}: encoding {len(windows)} windows with {encoder.name}")
    plain: list[np.ndarray] = []
    masked: list[np.ndarray] = []
    for start in range(0, len(windows), _ENCODE_CHUNK):
        chunk = windows[start : start + _ENCODE_CHUNK]
        clips = [extract_window_frames(video_path, w, num_frames=num_frames) for w in chunk]
        if need_plain:
            plain.append(encoder.encode_windows(clips))
        if need_masked:
            masked_clips = []
            for w, clip in zip(chunk, clips):
                frames = []
                for frame, idx in zip(clip, _frame_indices(w, num_frames, fps, frame_count)):
                    for x1, y1, x2, y2 in (boxes or {}).get(idx + frame_offset, ()):
                        frame = mask_subject_box(frame, CropBox(x1, y1, x2, y2))
                    frames.append(frame)
                masked_clips.append(np.stack(frames))
            masked.append(encoder.encode_windows(masked_clips))
    if need_plain:
        store.save_embeddings(video_id, key, tuples, np.concatenate(plain))
    if need_masked:
        store.save_embeddings(video_id, str(masked_key), tuples, np.concatenate(masked))
    return duration_s, windows


def _embedding_key(args: argparse.Namespace, encoder: BaseEncoder) -> str:
    key = f"{encoder.name}-nf{args.num_frames}"
    return f"{key}-{args.model_id}" if args.model_id else key


def _load_non_football(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "passed": False,
            "status": "not_run",
            "reason": "run --dataset ucf101-subset first and pass its report via --non-football-json",
        }
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    result = dict(data.get("non_football_result", data))
    result.setdefault("passed", False)
    result["source"] = str(path)
    return result


def run_soccertrack(args: argparse.Namespace, spec: TreeSpec, spec_text: str, device: DeviceInfo, encoder: BaseEncoder, store_dir: Path) -> dict[str, Any]:
    matches = discover_soccertrack_matches(args.data_dir)
    split, split_source = resolve_soccertrack_split(matches, seed=args.seed)
    if split_source != "official":
        _log(f"only {len(matches)} half/match files found; using a subset split (not the official 6/2/2)")
    spec_backbone = spec.backbone
    key = _embedding_key(args, encoder)
    spec = replace(spec, backbone=key)
    masked_key = f"{key}__masked"

    missing_gsr = sorted(v for v in split.test if "gsr" not in matches[v])
    use_masked = not missing_gsr
    skip_reason = "" if use_masked else f"no GSR boxes for test videos {missing_gsr}"

    records: dict[str, VideoRecord] = {}
    with FeatureStore(store_dir) as store:
        # Validation matches are reserved and never encoded or trained on.
        for vid in list(split.train) + list(split.test):
            paths = matches[vid]
            is_test = vid in split.test
            boxes = load_gsr_subject_boxes(paths["gsr"]) if (is_test and use_masked) else None
            duration_s, windows = _ingest_video(
                store, vid, paths["video"], spec, encoder, key, args.num_frames,
                masked_key=masked_key if (is_test and use_masked) else None,
                boxes=boxes, frame_offset=args.gsr_frame_offset,
            )
            events = load_bas_events(paths["bas"], vid, class_map=SOCCERTRACK_V2_CLASS_MAP)
            records[vid] = _records_from_events(spec, vid, duration_s, windows, events)
        result = run_cascade_benchmark(
            store, spec, key, records, split, labels_per_node=args.labels_per_node, seed=args.seed,
            masked_key=masked_key if use_masked else None, masked_skip_reason=skip_reason,
            max_fp_per_min=args.max_fp_per_min,
        )
    return build_phase0_report(
        args=args, spec=spec, spec_text=spec_text, spec_backbone=spec_backbone, device=device,
        split=split, split_source=split_source, result=result,
        non_football=_load_non_football(args.non_football_json),
        extra={"data_dir": str(args.data_dir), "store_dir": str(store_dir)},
    )


# ---------------------------------------------------------------------------
# UCF101 subset (non-football generality)
# ---------------------------------------------------------------------------


def _ucf_clips(data_dir: Path) -> dict[str, dict[str, list[Path]]]:
    hint = (
        f"Expected {data_dir}/{{train,val,test}}/<ClassName>/<clip>.mp4|.avi. "
        f"Download the Apache-2.0 subset from {UCF101_URL} "
        f"(e.g. `huggingface-cli download aisuko/ucf101-subset --repo-type dataset --local-dir {data_dir}`)."
    )
    if not data_dir.is_dir():
        raise DataError(f"UCF101 subset directory {data_dir} does not exist. {hint}")
    clips: dict[str, dict[str, list[Path]]] = {}
    for part in ("train", "val", "test"):
        part_dir = data_dir / part
        by_class: dict[str, list[Path]] = {}
        if part_dir.is_dir():
            for class_dir in sorted(p for p in part_dir.iterdir() if p.is_dir()):
                files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in _VIDEO_SUFFIXES)
                if files:
                    by_class[class_dir.name] = files
        clips[part] = by_class
    if not clips["train"] or not clips["test"]:
        raise DataError(f"No UCF101 train/test clips found under {data_dir}. {hint}")
    return clips


def _ucf_group(path: Path) -> str | None:
    found = re.match(r"v_(.+)_g(\d+)_c\d+", path.stem)
    return f"{found.group(1)}_g{found.group(2)}" if found else None


def run_ucf101(args: argparse.Namespace, device: DeviceInfo, encoder: BaseEncoder, store_dir: Path) -> dict[str, Any]:
    clips = _ucf_clips(Path(args.data_dir))
    classes = sorted(clips["train"])
    if args.ucf_target_classes:
        targets = [c.strip() for c in args.ucf_target_classes.split(",") if c.strip()]
        unknown = sorted(set(targets) - set(classes))
        if unknown:
            raise DataError(f"--ucf-target-classes {unknown} not found in train classes {classes}.")
    else:
        targets = classes[: math.ceil(len(classes) / 2)]
    if len(targets) < 2 or len(targets) == len(classes):
        raise DataError(
            f"Need >= 2 target classes and >= 1 background class, got targets={targets} of {classes}."
        )
    spec = tree_spec_from_dict(
        {
            "name": "ucf101_generality", "version": "1.0", "backbone": _embedding_key(args, encoder),
            "window_s": 2.0, "stride_s": 1.0,
            "nodes": [
                {"id": "action_present", "type": "binary", "classes": ["none", "action_present"], "threshold": 0.5},
                {"id": "action_class", "type": "multiclass", "classes": targets,
                 "parent": "action_present", "parent_trigger": "action_present", "threshold": 0.3},
            ],
        }
    )
    key = spec.backbone

    group_parts: dict[str, set[str]] = {}
    for part, by_class in clips.items():
        for files in by_class.values():
            for f in files:
                group = _ucf_group(f)
                if group:
                    group_parts.setdefault(group, set()).add(part)
    leaked_groups = sorted(g for g, parts in group_parts.items() if len(parts) > 1)

    test_clips: list[tuple[str, str, float]] = []  # (video_id, class, duration_s)
    train_ids: list[str] = []
    with FeatureStore(store_dir) as store:
        for part in ("train", "test"):
            for cls, files in clips[part].items():
                for f in files:
                    vid = f"{part}__{cls}__{f.stem}"
                    duration_s, windows = _ingest_video(store, vid, f, spec, encoder, key, args.num_frames)
                    if part == "train":
                        train_ids.append(vid)
                        for w in windows:
                            store.save_label(vid, w.window_idx, "action_present", "action_present" if cls in targets else "none")
                            if cls in targets:
                                store.save_label(vid, w.window_idx, "action_class", cls)
                    else:
                        test_clips.append((vid, cls, duration_s))
        node_datasets = {}
        for node in spec.topological_order():
            X, y, _ = store.build_node_dataset(node.id, backbone=key, video_ids=train_ids)
            if len(set(y)) < 2:
                raise DataError(f"UCF101 node {node.id!r} needs >= 2 classes in train, got {sorted(set(y))}.")
            node_datasets[node.id] = (X, y)
        tree = CascadeTree(spec).fit(node_datasets)

        s1_preds: list[EventPrediction] = []
        leaf_preds: list[EventPrediction] = []
        gt_s1: list[GroundTruthEvent] = []
        gt_leaf: list[GroundTruthEvent] = []
        for vid, cls, _ in test_clips:
            probs = tree.predict_soft(_video_matrix(store, vid, key))
            p_action = float(np.mean(probs["action_present"]["action_present"]))
            s1_preds.append(EventPrediction(vid, "action_present", 0.0, p_action))
            if p_action > spec.nodes["action_present"].threshold:
                means = {c: float(np.mean(p)) for c, p in probs["action_class"].items()}
                best = max(sorted(means), key=lambda c: means[c])
                leaf_preds.append(EventPrediction(vid, best, 0.0, means[best]))
            if cls in targets:
                gt_s1.append(GroundTruthEvent(vid, "action_present", 0.0))
                gt_leaf.append(GroundTruthEvent(vid, cls, 0.0))

    total_minutes = sum(d for _, _, d in test_clips) / 60.0
    stage1 = evaluate_stage1_at_fp_budget(
        s1_preds, gt_s1, total_minutes=total_minutes, max_fp_per_min=args.max_fp_per_min,
        positive_label="action_present",
    )
    leaf_report = evaluate_events(leaf_preds, gt_leaf, tolerance_sec=1.0)
    passed = bool(stage1.recall >= 0.90 and leaf_report.macro_f1 >= args.min_generality_f1)
    result = {
        "dataset": "ucf101-subset",
        "passed": passed,
        "stage1_recall": float(stage1.recall),
        "stage1_metrics": stage1.to_dict(),
        "leaf_macro_f1": float(leaf_report.macro_f1),
        "leaf_report": leaf_report.to_dict(),
        "criteria": f"stage1_recall >= 0.90 and leaf_macro_f1 >= {args.min_generality_f1:g}",
        "target_classes": targets,
        "background_classes": [c for c in classes if c not in targets],
        "num_train_clips": len(train_ids),
        "num_test_clips": len(test_clips),
        "group_leakage": leaked_groups,
        "evaluation": "clip-level (window probabilities averaged per clip)",
    }
    return {
        "dataset": "ucf101-subset",
        "verdict": "PASS" if passed else "FAIL",
        "backbone": args.backbone,
        "device": _device_dict(device),
        "git_sha": _get_git_sha(),
        "seed": int(args.seed),
        "data_dir": str(args.data_dir),
        "non_football_result": result,
    }


def render_ucf_markdown(report: Mapping[str, Any]) -> str:
    r = report["non_football_result"]
    lines = [
        f"# Non-football generality check: {report['verdict']}",
        "",
        f"- Dataset: `ucf101-subset` at `{report['data_dir']}`",
        f"- Backbone: `{report['backbone']}` on `{report['device']['backend']}`",
        f"- Tree: action_present -> action_class over {r['target_classes']} "
        f"(background: {r['background_classes']})",
        f"- Clips: {r['num_train_clips']} train / {r['num_test_clips']} test ({r['evaluation']})",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Stage 1 recall | {_fmt(r['stage1_recall'])} |",
        f"| Leaf macro F1 | {_fmt(r['leaf_macro_f1'])} |",
        f"| Criteria | {r['criteria']} |",
        "",
    ]
    if r["group_leakage"]:
        lines.append(f"- WARNING: UCF101 groups shared across splits: {r['group_leakage']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the CascadeTree Phase 0 Go/No-Go benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 GO/passed, 1 NO-GO/failed, 2 usage or data error.",
    )
    parser.add_argument("--dataset", choices=("synthetic", "soccertrack-v2", "ucf101-subset"), default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root (required for real datasets).")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="Tree spec YAML (default: %(default)s).")
    parser.add_argument(
        "--backbone", choices=("dummy", "siglip2", "vjepa2"), default=None,
        help="Encoder (default: dummy for synthetic, siglip2 for real datasets).",
    )
    parser.add_argument("--model-id", default=None, help="Optional Hugging Face model id override.")
    parser.add_argument("--device", choices=("auto", "rocm", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--store-dir", type=Path, default=None, help="FeatureStore cache for real datasets (default: ./phase0_store/<dataset>).")
    parser.add_argument("--num-frames", type=int, default=4, help="Frames sampled per window (default: %(default)s).")
    parser.add_argument("--labels-per-node", type=int, default=150, help="Training label budget per node (default: %(default)s).")
    parser.add_argument("--max-fp-per-min", type=float, default=10.0, help="Stage 1 false-positive budget (default: %(default)s).")
    parser.add_argument("--vlm-latency-ms", type=float, default=1000.0, help="Assumed VLM latency per window in ms (default: %(default)s).")
    parser.add_argument("--vlm-cost-usd", type=float, default=0.001, help="Assumed VLM API cost per window in USD (default: %(default)s).")
    parser.add_argument("--non-football-json", type=Path, default=None, help="ucf101-subset report used for gate 4 (soccertrack-v2).")
    parser.add_argument("--gsr-frame-offset", type=int, default=0, help="Added to decoded frame numbers before GSR lookup (e.g. 1 for 1-based GSR frames).")
    parser.add_argument("--ucf-target-classes", default=None, help="Comma-separated UCF classes treated as actions (default: first half, sorted).")
    parser.add_argument("--min-generality-f1", type=float, default=0.70, help="Leaf macro F1 needed by the ucf101-subset check (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dataset != "synthetic" and args.data_dir is None:
        parser.error(f"--data-dir is required for --dataset {args.dataset}")
    if args.backbone is None:
        args.backbone = "dummy" if args.dataset == "synthetic" else "siglip2"
    if args.num_frames < 1:
        parser.error("--num-frames must be >= 1")
    if args.labels_per_node is not None and args.labels_per_node < 2:
        parser.error("--labels-per-node must be >= 2")

    try:
        device = resolve_device(args.device)
        encoder_kwargs: dict[str, Any] = {"dim": 32, "seed": 0} if args.backbone == "dummy" else {}
        if args.model_id and args.backbone != "dummy":
            encoder_kwargs["model_id"] = args.model_id
        encoder = build_encoder(args.backbone, device=args.device, **encoder_kwargs)
        store_dir = args.store_dir or Path.cwd() / "phase0_store" / args.dataset
        _log(f"dataset={args.dataset} backbone={args.backbone} device={device.backend} ({device.name})")

        report: dict[str, Any]
        if args.dataset == "ucf101-subset":
            report = run_ucf101(args, device, encoder, store_dir)
            _write_outputs(report, render_ucf_markdown(report), args)
            return EXIT_GO if report["non_football_result"]["passed"] else EXIT_NO_GO

        spec_text = Path(args.spec).read_text(encoding="utf-8")
        spec = load_tree_spec(args.spec)
        if args.dataset == "synthetic":
            with tempfile.TemporaryDirectory(prefix="phase0_synthetic_") as tmp:
                report = run_synthetic(args, spec, spec_text, device, encoder, Path(tmp))
        else:
            report = run_soccertrack(args, spec, spec_text, device, encoder, store_dir)
    except (SoccerTrackDataError, DataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_DATA_ERROR
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_DATA_ERROR

    _write_outputs(report, render_phase0_markdown(report), args)
    _log(f"verdict: {report['verdict']}")
    return EXIT_GO if report["gates"]["all_passed"] else EXIT_NO_GO


if __name__ == "__main__":
    raise SystemExit(main())
