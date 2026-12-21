"""End-to-end Phase 0 integration, ablation, and red-team test suite."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from cascadetree.eval import (
    EventPrediction,
    GroundTruthEvent,
    VideoSplitter,
    assert_no_video_leakage,
    compute_shortcut_delta,
    compute_uncertainty,
    evaluate_events,
    evaluate_phase0_gates,
    evaluate_stage1_at_fp_budget,
    simulate_active_learning_curve,
)
from cascadetree.ingest import (
    CropBox,
    DummyEncoder,
    FeatureStore,
    FullFrameCropper,
    compute_windows,
    mask_subject_box,
)
from cascadetree.tree import (
    CascadeTree,
    FlatBaselineClassifier,
    PredictedEvent,
    temporal_nms,
    tree_spec_from_dict,
)

# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic datasets
# ---------------------------------------------------------------------------

FOOTBALL_SUBJECT_BOX = CropBox(x1=2, y1=2, x2=14, y2=14, label="player_ball")
SHORTCUT_SUBJECT_BOX = CropBox(x1=2, y1=4, x2=14, y2=14, label="subject")
FOOTBALL_LEAF_LABELS = frozenset({"shot", "pass_successful", "pass_unsuccessful"})


def _base_pitch_clip(rng: np.random.Generator, height: int = 16, width: int = 16) -> np.ndarray:
    """Create a calm dim-green (2, H, W, 3) background pitch clip."""
    clip = rng.integers(0, 8, size=(2, height, width, 3), dtype=np.int16)
    clip[:, :, :, 0] += 8
    clip[:, :, :, 1] += 36
    clip[:, :, :, 2] += 8
    return np.clip(clip, 0, 255).astype(np.uint8)


def _paint_subject_action(
    clip: np.ndarray,
    box: CropBox,
    color0: tuple[int, int, int],
    color1: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    """Paint a two-frame action cue strictly inside ``box``."""
    h = box.y2 - box.y1
    w = box.x2 - box.x1
    noise0 = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    noise1 = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    c0 = np.array(color0, dtype=np.int16).reshape(1, 1, 3)
    c1 = np.array(color1, dtype=np.int16).reshape(1, 1, 3)
    clip[0, box.y1 : box.y2, box.x1 : box.x2, :] = np.clip(c0 + noise0, 0, 255).astype(np.uint8)
    clip[1, box.y1 : box.y2, box.x1 : box.x2, :] = np.clip(c1 + noise1, 0, 255).astype(np.uint8)


def _paint_followthrough(
    clip: np.ndarray,
    box: CropBox,
    outcome: str,
    rng: np.random.Generator,
) -> None:
    """Paint a low-temporal-diff quadrant cue inside ``box`` for pass outcomes."""
    mid_y = (box.y1 + box.y2) // 2
    mid_x = (box.x1 + box.x2) // 2
    if outcome == "pass_successful":
        ys, xs = slice(box.y1, mid_y), slice(mid_x, box.x2)
        color = np.array([15, 220, 20], dtype=np.int16).reshape(1, 1, 3)
    else:
        ys, xs = slice(mid_y, box.y2), slice(box.x1, mid_x)
        color = np.array([220, 195, 15], dtype=np.int16).reshape(1, 1, 3)
    h = ys.stop - ys.start
    w = xs.stop - xs.start
    noise = rng.integers(-5, 6, size=(h, w, 3), dtype=np.int16)
    patch = np.clip(color + noise, 0, 255).astype(np.uint8)
    clip[0, ys, xs, :] = patch
    clip[1, ys, xs, :] = patch


def _make_football_ablation_spec():
    return tree_spec_from_dict(
        {
            "name": "football_phase0_ablation",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": 2.0,
            "stride_s": 1.0,
            "nodes": [
                {
                    "id": "on_ball_action",
                    "type": "binary",
                    "classes": ["none", "on_ball_action"],
                    "threshold": 0.50,
                    "lookahead_windows": 0,
                },
                {
                    "id": "action_type",
                    "type": "binary",
                    "classes": ["pass", "shot"],
                    "parent": "on_ball_action",
                    "parent_trigger": "on_ball_action",
                    "threshold": 0.62,
                    "lookahead_windows": 0,
                },
                {
                    "id": "pass_outcome",
                    "type": "binary",
                    "classes": ["pass_successful", "pass_unsuccessful"],
                    "parent": "action_type",
                    "parent_trigger": "pass",
                    "threshold": 0.35,
                    "lookahead_windows": 2,
                },
            ],
        }
    )


def _generate_football_match(
    match_idx: int,
    duration_s: float = 60.0,
    window_s: float = 2.0,
    stride_s: float = 1.0,
    borderline_red_weight: float = 0.42,
):
    """Generate one synthetic football match with 9 well-spaced events.

    Events:
      - 3 shots at window idx 4, 22, 40
      - 3 pass_successful at window idx 10, 28 (borderline), 46
      - 3 pass_unsuccessful at window idx 16, 34 (borderline), 52
    At window t, pass_successful and pass_unsuccessful share the exact same
    visual distribution; outcome is revealed only in t+1 and t+2.
    """
    rng = np.random.default_rng(1000 + match_idx)
    windows = compute_windows(duration_s=duration_s, window_s=window_s, stride_s=stride_s)
    frames = [_base_pitch_clip(rng) for _ in windows]

    shots = {4, 22, 40}
    pass_ok = {10, 28, 46}
    pass_bad = {16, 34, 52}
    borderline = {28, 34}

    blue0 = np.array([15.0, 20.0, 155.0])
    blue1 = np.array([15.0, 20.0, 235.0])
    red0 = np.array([155.0, 20.0, 15.0])
    red1 = np.array([235.0, 20.0, 15.0])

    blend0 = tuple(int(round((1.0 - borderline_red_weight) * b + borderline_red_weight * r)) for b, r in zip(blue0, red0))
    blend1 = tuple(int(round((1.0 - borderline_red_weight) * b + borderline_red_weight * r)) for b, r in zip(blue1, red1))

    labels_s1: list[str] = ["none"] * len(windows)
    labels_s2: list[str | None] = [None] * len(windows)
    labels_s3: list[str | None] = [None] * len(windows)
    leaf_labels: list[str] = ["none"] * len(windows)

    for idx in sorted(shots):
        _paint_subject_action(frames[idx], FOOTBALL_SUBJECT_BOX, (155, 20, 15), (235, 20, 15), rng)
        labels_s1[idx] = "on_ball_action"
        labels_s2[idx] = "shot"
        leaf_labels[idx] = "shot"

    for idx in sorted(pass_ok | pass_bad):
        outcome = "pass_successful" if idx in pass_ok else "pass_unsuccessful"
        if idx in borderline:
            _paint_subject_action(frames[idx], FOOTBALL_SUBJECT_BOX, blend0, blend1, rng)
        else:
            _paint_subject_action(frames[idx], FOOTBALL_SUBJECT_BOX, (15, 20, 155), (15, 20, 235), rng)
        labels_s1[idx] = "on_ball_action"
        labels_s2[idx] = "pass"
        labels_s3[idx] = outcome
        leaf_labels[idx] = outcome
        for offset in (1, 2):
            if idx + offset < len(frames):
                _paint_followthrough(frames[idx + offset], FOOTBALL_SUBJECT_BOX, outcome, rng)

    return windows, frames, labels_s1, labels_s2, labels_s3, leaf_labels


# ---------------------------------------------------------------------------
# 2.1 Direct PredictedEvent compatibility
# ---------------------------------------------------------------------------


def test_predicted_event_direct_compatibility(tmp_path: Path) -> None:
    spec = tree_spec_from_dict(
        {
            "name": "compat_tree",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": 2.0,
            "stride_s": 1.0,
            "nodes": [
                {
                    "id": "on_ball_action",
                    "type": "binary",
                    "classes": ["none", "on_ball_action"],
                    "threshold": 0.30,
                    "lookahead_windows": 0,
                },
                {
                    "id": "action_type",
                    "type": "binary",
                    "classes": ["pass", "shot"],
                    "parent": "on_ball_action",
                    "parent_trigger": "on_ball_action",
                    "threshold": 0.30,
                    "lookahead_windows": 0,
                },
            ],
        }
    )

    duration_s = 20.0
    windows = compute_windows(duration_s=duration_s, window_s=2.0, stride_s=1.0)
    rng = np.random.default_rng(123)
    frames = [_base_pitch_clip(rng) for _ in windows]

    pass_idxs = [2, 6, 10]
    shot_idxs = [4, 8, 12]
    gt_s1: list[GroundTruthEvent] = []
    gt_leaf: list[GroundTruthEvent] = []

    with FeatureStore(tmp_path / "compat_store") as store:
        for idx in pass_idxs:
            _paint_subject_action(frames[idx], FOOTBALL_SUBJECT_BOX, (15, 20, 155), (15, 20, 235), rng)
            gt_s1.append(GroundTruthEvent("match_0", "on_ball_action", windows[idx].start_s))
            gt_leaf.append(GroundTruthEvent("match_0", "pass", windows[idx].start_s))
        for idx in shot_idxs:
            _paint_subject_action(frames[idx], FOOTBALL_SUBJECT_BOX, (155, 20, 15), (235, 20, 15), rng)
            gt_s1.append(GroundTruthEvent("match_0", "on_ball_action", windows[idx].start_s))
            gt_leaf.append(GroundTruthEvent("match_0", "shot", windows[idx].start_s))

        encoder = DummyEncoder(dim=32, seed=0)
        embs = encoder.encode_windows(frames)
        store.register_video("match_0", "synthetic://match_0", duration_s, 0.0)
        store.save_embeddings(
            "match_0",
            spec.backbone,
            [(w.window_idx, w.start_s, w.end_s) for w in windows],
            embs,
        )

        pass_set = set(pass_idxs)
        shot_set = set(shot_idxs)
        for w in windows:
            if w.window_idx in pass_set:
                store.save_label("match_0", w.window_idx, "on_ball_action", "on_ball_action")
                store.save_label("match_0", w.window_idx, "action_type", "pass")
            elif w.window_idx in shot_set:
                store.save_label("match_0", w.window_idx, "on_ball_action", "on_ball_action")
                store.save_label("match_0", w.window_idx, "action_type", "shot")
            else:
                store.save_label("match_0", w.window_idx, "on_ball_action", "none")

        node_datasets = {
            node.id: store.build_node_dataset(node.id, backbone=spec.backbone)[:2]
            for node in spec.topological_order()
        }
        X = np.asarray(store.load_embeddings("match_0", spec.backbone), dtype=np.float32)

    tree = CascadeTree(spec).fit(node_datasets)
    window_times = [w.start_s for w in windows]
    probs = tree.predict_soft(X, video_id="match_0", window_times=window_times)

    s1_events = tree.extract_events(
        probs, video_id="match_0", window_times=window_times, target_nodes=["on_ball_action"]
    )
    leaf_events = tree.extract_events(
        probs, video_id="match_0", window_times=window_times, target_nodes=["action_type"]
    )

    assert len(s1_events) > 0
    assert len(leaf_events) > 0
    for ev in s1_events + leaf_events:
        assert isinstance(ev, PredictedEvent)
        assert hasattr(ev, "time_s")
        assert not hasattr(ev, "t_sec")

    # Direct pass into evaluate_events() and evaluate_stage1_at_fp_budget() with zero glue code.
    leaf_report = evaluate_events(leaf_events, gt_leaf, tolerance_sec=1.0)
    assert leaf_report.total_tp == len(gt_leaf)
    assert leaf_report.macro_f1 == pytest.approx(1.0)

    s1_budget = evaluate_stage1_at_fp_budget(
        s1_events,
        gt_s1,
        total_minutes=duration_s / 60.0,
        max_fp_per_min=10.0,
        tolerance_sec=1.0,
        positive_label="on_ball_action",
        min_recall_gate=0.90,
    )
    assert s1_budget.passed_recall_gate is True
    assert s1_budget.recall >= 0.90

    # Backward compatibility with EventPrediction (t_sec).
    legacy_s1 = [
        EventPrediction(video_id=e.video_id, label=e.label, t_sec=e.time_s, score=e.score)
        for e in s1_events
    ]
    legacy_leaf = [
        EventPrediction(video_id=e.video_id, label=e.label, t_sec=e.time_s, score=e.score)
        for e in leaf_events
    ]
    assert evaluate_events(legacy_leaf, gt_leaf, tolerance_sec=1.0).macro_f1 == pytest.approx(
        leaf_report.macro_f1
    )
    assert evaluate_stage1_at_fp_budget(
        legacy_s1, gt_s1, total_minutes=duration_s / 60.0
    ).recall == pytest.approx(s1_budget.recall)

    # Error path: object lacking both t_sec and time_s raises clear AttributeError.
    class BadPred:
        video_id = "match_0"
        label = "pass"
        score = 0.9

    with pytest.raises(AttributeError, match="neither 't_sec' nor 'time_s'"):
        evaluate_events([BadPred()], gt_leaf, tolerance_sec=1.0)


# ---------------------------------------------------------------------------
# 2.2 Phase 0 ablation: Soft + lookahead beats Flat (A) and Hard (B)
# ---------------------------------------------------------------------------


def test_phase0_ablation_soft_lookahead_beats_flat_and_hard(tmp_path: Path) -> None:
    match_ids = [f"match_{i:02d}" for i in range(10)]
    split = VideoSplitter.split(match_ids, train_n=6, val_n=2, test_n=2, seed=42)
    assert len(split.train) == 6
    assert len(split.val) == 2
    assert len(split.test) == 2
    assert_no_video_leakage(split)

    spec = _make_football_ablation_spec()
    encoder = DummyEncoder(dim=32, seed=0)
    duration_s = 60.0

    raw_frames: dict[str, list[np.ndarray]] = {}
    match_windows: dict[str, list] = {}
    flat_labels_by_match: dict[str, list[str]] = {}
    stage1_gt_test: list[GroundTruthEvent] = []
    leaf_gt_test: list[GroundTruthEvent] = []

    with FeatureStore(tmp_path / "football_store") as store:
        for i, mid in enumerate(match_ids):
            windows, frames, l_s1, l_s2, l_s3, l_leaf = _generate_football_match(
                match_idx=i,
                duration_s=duration_s,
                window_s=spec.window_s,
                stride_s=spec.stride_s,
                borderline_red_weight=0.62 if mid in split.test else 0.35,
            )
            raw_frames[mid] = frames
            match_windows[mid] = windows
            flat_labels_by_match[mid] = l_leaf

            embs = encoder.encode_windows(frames)
            store.register_video(mid, f"synthetic://{mid}", duration_s, 0.0)
            store.save_embeddings(
                mid,
                spec.backbone,
                [(w.window_idx, w.start_s, w.end_s) for w in windows],
                embs,
            )
            for w, y1, y2, y3 in zip(windows, l_s1, l_s2, l_s3):
                store.save_label(mid, w.window_idx, "on_ball_action", y1)
                if y2 is not None:
                    store.save_label(mid, w.window_idx, "action_type", y2)
                if y3 is not None:
                    store.save_label(mid, w.window_idx, "pass_outcome", y3)

            if mid in split.test:
                for w, y1, yl in zip(windows, l_s1, l_leaf):
                    if y1 == "on_ball_action":
                        stage1_gt_test.append(GroundTruthEvent(mid, "on_ball_action", w.start_s))
                    if yl in FOOTBALL_LEAF_LABELS:
                        leaf_gt_test.append(GroundTruthEvent(mid, yl, w.start_s))

        # Fit CascadeTree strictly on split.train.
        node_datasets = {
            node.id: store.build_node_dataset(
                node.id,
                backbone=spec.backbone,
                video_ids=split.train,
                lookahead=node.lookahead_windows,
            )[:2]
            for node in spec.topological_order()
        }
        tree = CascadeTree(spec).fit(node_datasets)

        # Baseline A: FlatBaselineClassifier (no lookahead) on split.train.
        X_flat_parts = [
            np.asarray(store.load_embeddings(mid, spec.backbone), dtype=np.float32)
            for mid in split.train
        ]
        y_flat_train: list[str] = []
        for mid in split.train:
            y_flat_train.extend(flat_labels_by_match[mid])
        flat_clf = FlatBaselineClassifier().fit(np.concatenate(X_flat_parts, axis=0), y_flat_train)

        test_embs = {
            mid: np.asarray(store.load_embeddings(mid, spec.backbone), dtype=np.float32)
            for mid in split.test
        }

    # Evaluate A (Flat), B (Hard), and C (Soft + lookahead) on held-out split.test.
    flat_events: list[PredictedEvent] = []
    hard_events: list[PredictedEvent] = []
    soft_leaf_events: list[PredictedEvent] = []
    soft_s1_events: list[PredictedEvent] = []
    total_test_windows = 0

    t0 = time.perf_counter()
    for mid in split.test:
        X_vid = test_embs[mid]
        times = [w.start_s for w in match_windows[mid]]
        total_test_windows += len(times)
        soft_probs = tree.predict_soft(X_vid, video_id=mid, window_times=times)
        soft_s1_events.extend(
            tree.extract_events(
                soft_probs,
                video_id=mid,
                window_times=times,
                nms_tolerance_s=1.0,
                target_nodes=["on_ball_action"],
            )
        )
        extracted = tree.extract_events(
            soft_probs,
            video_id=mid,
            window_times=times,
            nms_tolerance_s=1.0,
            target_nodes=["action_type", "pass_outcome"],
        )
        soft_leaf_events.extend([e for e in extracted if e.label in FOOTBALL_LEAF_LABELS])
    elapsed_s = time.perf_counter() - t0

    for mid in split.test:
        X_vid = test_embs[mid]
        times = [w.start_s for w in match_windows[mid]]

        # Baseline B: Hard routing.
        hard_probs = tree.predict_hard(X_vid)
        hard_extracted = tree.extract_events(
            hard_probs,
            video_id=mid,
            window_times=times,
            nms_tolerance_s=1.0,
            target_nodes=["action_type", "pass_outcome"],
        )
        hard_events.extend([e for e in hard_extracted if e.label in FOOTBALL_LEAF_LABELS])

        # Baseline A: Flat multiclass classifier without lookahead.
        f_probs = flat_clf.predict_proba(X_vid)
        raw_flat = [
            PredictedEvent(
                video_id=mid,
                node_id="flat",
                label=cls,
                time_s=float(times[t]),
                score=float(arr[t]),
                window_idx=int(t),
            )
            for cls, arr in f_probs.items()
            if cls in FOOTBALL_LEAF_LABELS
            for t in np.flatnonzero(arr > 0.40)
        ]
        flat_events.extend(temporal_nms(raw_flat, tolerance_s=1.0))

    total_test_minutes = (len(split.test) * duration_s) / 60.0
    stage1_metrics = evaluate_stage1_at_fp_budget(
        soft_s1_events,
        stage1_gt_test,
        total_minutes=total_test_minutes,
        max_fp_per_min=10.0,
        tolerance_sec=1.0,
        positive_label="on_ball_action",
        min_recall_gate=0.90,
    )
    assert stage1_metrics.recall >= 0.90
    assert stage1_metrics.passed_recall_gate is True

    flat_f1 = evaluate_events(flat_events, leaf_gt_test, tolerance_sec=1.0).macro_f1
    hard_f1 = evaluate_events(hard_events, leaf_gt_test, tolerance_sec=1.0).macro_f1
    soft_f1 = evaluate_events(soft_leaf_events, leaf_gt_test, tolerance_sec=1.0).macro_f1

    assert soft_f1 > flat_f1
    assert soft_f1 > hard_f1

    # Subject-masking shortcut ablation on split.test.
    masked_events: list[PredictedEvent] = []
    for mid in split.test:
        masked_frames = [
            np.stack([mask_subject_box(f, FOOTBALL_SUBJECT_BOX, fill_value=0) for f in clip], axis=0)
            for clip in raw_frames[mid]
        ]
        X_masked = encoder.encode_windows(masked_frames)
        times = [w.start_s for w in match_windows[mid]]
        masked_probs = tree.predict_soft(X_masked, video_id=mid, window_times=times)
        extracted_m = tree.extract_events(
            masked_probs,
            video_id=mid,
            window_times=times,
            nms_tolerance_s=1.0,
            target_nodes=["action_type", "pass_outcome"],
        )
        masked_events.extend([e for e in extracted_m if e.label in FOOTBALL_LEAF_LABELS])

    masked_f1 = evaluate_events(masked_events, leaf_gt_test, tolerance_sec=1.0).macro_f1
    shortcut = compute_shortcut_delta(soft_f1, masked_f1, min_required_drop=0.15)
    assert shortcut.f1_drop >= 0.15
    assert shortcut.shortcut_flagged is False

    cascade_latency_ms = (elapsed_s * 1000.0) / max(total_test_windows, 1)
    gates = evaluate_phase0_gates(
        stage1_recall=stage1_metrics.recall,
        flat_f1_150=flat_f1,
        hard_f1_150=hard_f1,
        soft_f1_150=soft_f1,
        cascade_latency_ms=cascade_latency_ms,
        vlm_latency_ms=250.0,
        cascade_cost_usd=0.0,
        vlm_cost_usd=0.50,
        shortcut=shortcut,
        non_football_passed=True,
    )
    assert gates.stage1_recall_passed is True
    assert gates.cascade_advantage_passed is True
    assert gates.latency_cost_passed is True
    assert gates.shortcut_and_generality_passed is True
    assert gates.all_passed is True
    assert gates.reasons == []


# ---------------------------------------------------------------------------
# 2.3 Red-team shortcut leakage detection
# ---------------------------------------------------------------------------


def test_red_team_shortcut_leakage_detection(tmp_path: Path) -> None:
    spec = tree_spec_from_dict(
        {
            "name": "shortcut_red_team",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": 2.0,
            "stride_s": 1.0,
            "nodes": [
                {
                    "id": "event_present",
                    "type": "binary",
                    "classes": ["none", "event"],
                    "threshold": 0.50,
                    "lookahead_windows": 0,
                },
                {
                    "id": "event_type",
                    "type": "binary",
                    "classes": ["class_a", "class_b"],
                    "parent": "event_present",
                    "parent_trigger": "event",
                    "threshold": 0.40,
                    "lookahead_windows": 0,
                },
            ],
        }
    )

    video_ids = [f"vid_{i}" for i in range(6)]
    split = VideoSplitter.split(video_ids, train_n=4, val_n=1, test_n=1, seed=11)
    assert_no_video_leakage(split)

    encoder = DummyEncoder(dim=32, seed=0)
    duration_s = 30.0
    raw_frames: dict[str, list[np.ndarray]] = {}
    vid_windows: dict[str, list] = {}
    gt_test: list[GroundTruthEvent] = []

    with FeatureStore(tmp_path / "shortcut_store") as store:
        for i, vid in enumerate(video_ids):
            rng = np.random.default_rng(2000 + i)
            windows = compute_windows(duration_s=duration_s, window_s=2.0, stride_s=1.0)
            frames: list[np.ndarray] = []
            a_idxs = {4, 12, 20}
            b_idxs = {8, 16, 24}

            for w in windows:
                clip = rng.integers(0, 20, size=(2, 16, 16, 3), dtype=np.uint8)
                # Spurious background banner strictly OUTSIDE SHORTCUT_SUBJECT_BOX (rows 0:2).
                if w.window_idx in a_idxs:
                    clip[:, 0:2, :, :] = np.array([250, 10, 10], dtype=np.uint8)
                    store.save_label(vid, w.window_idx, "event_present", "event")
                    store.save_label(vid, w.window_idx, "event_type", "class_a")
                    if vid in split.test:
                        gt_test.append(GroundTruthEvent(vid, "class_a", w.start_s))
                elif w.window_idx in b_idxs:
                    clip[:, 0:2, :, :] = np.array([10, 10, 250], dtype=np.uint8)
                    store.save_label(vid, w.window_idx, "event_present", "event")
                    store.save_label(vid, w.window_idx, "event_type", "class_b")
                    if vid in split.test:
                        gt_test.append(GroundTruthEvent(vid, "class_b", w.start_s))
                else:
                    clip[:, 0:2, :, :] = np.array([10, 70, 10], dtype=np.uint8)
                    store.save_label(vid, w.window_idx, "event_present", "none")
                frames.append(clip)

            raw_frames[vid] = frames
            vid_windows[vid] = windows
            store.register_video(vid, f"synthetic://{vid}", duration_s, 0.0)
            store.save_embeddings(
                vid,
                spec.backbone,
                [(w.window_idx, w.start_s, w.end_s) for w in windows],
                encoder.encode_windows(frames),
            )

        node_datasets = {
            node.id: store.build_node_dataset(
                node.id, backbone=spec.backbone, video_ids=split.train
            )[:2]
            for node in spec.topological_order()
        }
        tree = CascadeTree(spec).fit(node_datasets)
        test_vid = split.test[0]
        X_test = np.asarray(store.load_embeddings(test_vid, spec.backbone), dtype=np.float32)

    times = [w.start_s for w in vid_windows[test_vid]]
    base_events = tree.extract_events(
        tree.predict_soft(X_test, video_id=test_vid, window_times=times),
        video_id=test_vid,
        window_times=times,
        target_nodes=["event_type"],
    )
    baseline_f1 = evaluate_events(base_events, gt_test, tolerance_sec=1.0).macro_f1
    assert baseline_f1 >= 0.85

    masked_frames = [
        np.stack([mask_subject_box(f, SHORTCUT_SUBJECT_BOX, fill_value=0) for f in clip], axis=0)
        for clip in raw_frames[test_vid]
    ]
    X_masked = encoder.encode_windows(masked_frames)
    masked_events = tree.extract_events(
        tree.predict_soft(X_masked, video_id=test_vid, window_times=times),
        video_id=test_vid,
        window_times=times,
        target_nodes=["event_type"],
    )
    masked_f1 = evaluate_events(masked_events, gt_test, tolerance_sec=1.0).macro_f1

    shortcut = compute_shortcut_delta(baseline_f1, masked_f1, min_required_drop=0.15)
    assert shortcut.f1_drop < 0.15
    assert shortcut.shortcut_flagged is True

    gates = evaluate_phase0_gates(
        stage1_recall=0.95,
        flat_f1_150=0.60,
        hard_f1_150=0.65,
        soft_f1_150=0.80,
        cascade_latency_ms=1.0,
        vlm_latency_ms=250.0,
        cascade_cost_usd=0.0,
        vlm_cost_usd=0.50,
        shortcut=shortcut,
        non_football_passed=True,
    )
    assert gates.shortcut_and_generality_passed is False
    assert gates.all_passed is False
    assert any("shortcut_flagged=True" in r for r in gates.reasons)


# ---------------------------------------------------------------------------
# 2.4 Non-football domain generality (static warehouse/CCTV camera)
# ---------------------------------------------------------------------------


def test_non_football_domain_generality_static_camera(tmp_path: Path) -> None:
    spec = tree_spec_from_dict(
        {
            "name": "warehouse_cctv_anomaly_tree",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": 1.0,
            "stride_s": 1.0,
            "nodes": [
                {
                    "id": "anomaly_present",
                    "type": "binary",
                    "classes": ["none", "anomaly_present"],
                    "threshold": 0.50,
                    "lookahead_windows": 0,
                },
                {
                    "id": "anomaly_type",
                    "type": "binary",
                    "classes": ["equipment_fault", "intrusion"],
                    "parent": "anomaly_present",
                    "parent_trigger": "anomaly_present",
                    "threshold": 0.40,
                    "lookahead_windows": 0,
                },
            ],
        }
    )

    cam_ids = [f"cam_{i:02d}" for i in range(6)]
    split = VideoSplitter.split(cam_ids, train_n=4, val_n=1, test_n=1, seed=7)
    assert_no_video_leakage(split)

    cropper = FullFrameCropper()
    encoder = DummyEncoder(dim=32, seed=3)
    duration_s = 24.0
    cam_windows: dict[str, list] = {}
    gt_s1_test: list[GroundTruthEvent] = []
    gt_leaf_test: list[GroundTruthEvent] = []

    with FeatureStore(tmp_path / "cctv_store") as store:
        for i, cid in enumerate(cam_ids):
            rng = np.random.default_rng(3000 + i)
            windows = compute_windows(duration_s=duration_s, window_s=1.0, stride_s=1.0)
            fault_idxs = {3, 10, 17}
            intrusion_idxs = {6, 13, 20}
            static_crops: list[np.ndarray] = []

            for w in windows:
                # 3D static RGB camera frame (H, W, 3).
                frame = rng.integers(35, 55, size=(16, 16, 3), dtype=np.uint8)
                if w.window_idx in fault_idxs:
                    # Amber warning strobe for equipment fault.
                    frame[4:12, 4:12, :] = np.array([240, 160, 15], dtype=np.uint8)
                    store.save_label(cid, w.window_idx, "anomaly_present", "anomaly_present")
                    store.save_label(cid, w.window_idx, "anomaly_type", "equipment_fault")
                    if cid in split.test:
                        gt_s1_test.append(GroundTruthEvent(cid, "anomaly_present", w.start_s))
                        gt_leaf_test.append(GroundTruthEvent(cid, "equipment_fault", w.start_s))
                elif w.window_idx in intrusion_idxs:
                    # Cool blue silhouette in lower half for intrusion.
                    frame[8:16, 2:10, :] = np.array([15, 60, 245], dtype=np.uint8)
                    store.save_label(cid, w.window_idx, "anomaly_present", "anomaly_present")
                    store.save_label(cid, w.window_idx, "anomaly_type", "intrusion")
                    if cid in split.test:
                        gt_s1_test.append(GroundTruthEvent(cid, "anomaly_present", w.start_s))
                        gt_leaf_test.append(GroundTruthEvent(cid, "intrusion", w.start_s))
                else:
                    store.save_label(cid, w.window_idx, "anomaly_present", "none")

                box = cropper.propose(frame)[0]
                static_crops.append(cropper.crop_and_pad(frame, box, pad_frac=0.0))

            cam_windows[cid] = windows
            store.register_video(cid, f"rtsp://{cid}", duration_s, 1.0)
            store.save_embeddings(
                cid,
                spec.backbone,
                [(w.window_idx, w.start_s, w.end_s) for w in windows],
                encoder.encode_windows(static_crops),
            )

        node_datasets = {
            node.id: store.build_node_dataset(
                node.id, backbone=spec.backbone, video_ids=split.train
            )[:2]
            for node in spec.topological_order()
        }
        tree = CascadeTree(spec).fit(node_datasets)
        test_cid = split.test[0]
        X_test = np.asarray(store.load_embeddings(test_cid, spec.backbone), dtype=np.float32)

    times = [w.start_s for w in cam_windows[test_cid]]
    probs = tree.predict_soft(X_test, video_id=test_cid, window_times=times)
    s1_events = tree.extract_events(
        probs, video_id=test_cid, window_times=times, target_nodes=["anomaly_present"]
    )
    leaf_events = tree.extract_events(
        probs, video_id=test_cid, window_times=times, target_nodes=["anomaly_type"]
    )

    s1_res = evaluate_stage1_at_fp_budget(
        s1_events,
        gt_s1_test,
        total_minutes=duration_s / 60.0,
        max_fp_per_min=10.0,
        tolerance_sec=1.0,
        positive_label="anomaly_present",
        min_recall_gate=0.90,
    )
    assert s1_res.recall >= 0.90
    assert s1_res.passed_recall_gate is True

    leaf_report = evaluate_events(leaf_events, gt_leaf_test, tolerance_sec=1.0)
    assert leaf_report.macro_f1 >= 0.90


# ---------------------------------------------------------------------------
# 2.5 Active learning curve integration with CascadeTree / CalibratedNodeHead
# ---------------------------------------------------------------------------


def test_active_learning_curve_integration(tmp_path: Path) -> None:
    spec = tree_spec_from_dict(
        {
            "name": "al_tree",
            "version": "1.0",
            "backbone": "dummy",
            "window_s": 2.0,
            "stride_s": 1.0,
            "nodes": [
                {
                    "id": "on_ball_action",
                    "type": "binary",
                    "classes": ["none", "on_ball_action"],
                    "threshold": 0.40,
                    "lookahead_windows": 0,
                },
                {
                    "id": "action_type",
                    "type": "binary",
                    "classes": ["pass", "shot"],
                    "parent": "on_ball_action",
                    "parent_trigger": "on_ball_action",
                    "threshold": 0.40,
                    "lookahead_windows": 0,
                },
            ],
        }
    )

    video_ids = [f"al_match_{i}" for i in range(6)]
    split = VideoSplitter.split(video_ids, train_n=4, val_n=0, test_n=2, seed=42)
    assert_no_video_leakage(split)

    encoder = DummyEncoder(dim=32, seed=0)
    duration_s = 31.0  # 30 windows per video -> 120 pool windows across 4 train videos.

    pool_ids: list[str] = []
    pool_embs_list: list[np.ndarray] = []
    pool_s1_labels: dict[str, str] = {}
    pool_s2_labels: dict[str, str | None] = {}

    test_embs: dict[str, np.ndarray] = {}
    test_times: dict[str, list[float]] = {}
    gt_s1_test: list[GroundTruthEvent] = []
    gt_leaf_test: list[GroundTruthEvent] = []

    with FeatureStore(tmp_path / "al_store") as store:
        for i, vid in enumerate(video_ids):
            rng = np.random.default_rng(4000 + i)
            windows = compute_windows(duration_s=duration_s, window_s=2.0, stride_s=1.0)
            frames: list[np.ndarray] = []
            y1_list: list[str] = []
            y2_list: list[str | None] = []

            for w in windows:
                clip = _base_pitch_clip(rng)
                mod = w.window_idx % 3
                if mod == 0:
                    y1_list.append("none")
                    y2_list.append(None)
                elif mod == 1:
                    _paint_subject_action(clip, FOOTBALL_SUBJECT_BOX, (15, 20, 155), (15, 20, 235), rng)
                    y1_list.append("on_ball_action")
                    y2_list.append("pass")
                else:
                    _paint_subject_action(clip, FOOTBALL_SUBJECT_BOX, (155, 20, 15), (235, 20, 15), rng)
                    y1_list.append("on_ball_action")
                    y2_list.append("shot")
                frames.append(clip)

            embs = encoder.encode_windows(frames)
            store.register_video(vid, f"synthetic://{vid}", duration_s, 0.0)
            store.save_embeddings(
                vid,
                spec.backbone,
                [(w.window_idx, w.start_s, w.end_s) for w in windows],
                embs,
            )

            if vid in split.train:
                for row_idx, (w, y1, y2) in enumerate(zip(windows, y1_list, y2_list)):
                    wid = f"{vid}:{w.window_idx}"
                    pool_ids.append(wid)
                    pool_embs_list.append(embs[row_idx])
                    pool_s1_labels[wid] = y1
                    pool_s2_labels[wid] = y2
            else:
                test_embs[vid] = np.asarray(store.load_embeddings(vid, spec.backbone), dtype=np.float32)
                test_times[vid] = [w.start_s for w in windows]
                for w, y1, y2 in zip(windows, y1_list, y2_list):
                    if y1 == "on_ball_action":
                        gt_s1_test.append(GroundTruthEvent(vid, "on_ball_action", w.start_s))
                    if y2 is not None:
                        gt_leaf_test.append(GroundTruthEvent(vid, y2, w.start_s))

    X_pool = np.stack(pool_embs_list, axis=0).astype(np.float32)
    pool_idx_by_id = {wid: idx for idx, wid in enumerate(pool_ids)}
    total_test_minutes = (len(split.test) * duration_s) / 60.0

    def train_and_eval_fn(labeled_ids: list[str]) -> tuple[float, float, np.ndarray]:
        idxs_s1 = [pool_idx_by_id[wid] for wid in labeled_ids]
        y_s1 = [pool_s1_labels[wid] for wid in labeled_ids]
        idxs_s2 = [pool_idx_by_id[wid] for wid in labeled_ids if pool_s2_labels[wid] is not None]
        y_s2 = [str(pool_s2_labels[wid]) for wid in labeled_ids if pool_s2_labels[wid] is not None]

        tree = CascadeTree(spec).fit(
            {
                "on_ball_action": (X_pool[idxs_s1], y_s1),
                "action_type": (X_pool[idxs_s2], y_s2),
            }
        )

        # Evaluate on held-out test matches.
        s1_events: list[PredictedEvent] = []
        leaf_events: list[PredictedEvent] = []
        for vid in split.test:
            probs = tree.predict_soft(test_embs[vid], video_id=vid, window_times=test_times[vid])
            s1_events.extend(
                tree.extract_events(
                    probs,
                    video_id=vid,
                    window_times=test_times[vid],
                    nms_tolerance_s=0.5,
                    target_nodes=["on_ball_action"],
                )
            )
            leaf_events.extend(
                tree.extract_events(
                    probs,
                    video_id=vid,
                    window_times=test_times[vid],
                    nms_tolerance_s=0.5,
                    target_nodes=["action_type"],
                )
            )

        macro_f1 = evaluate_events(leaf_events, gt_leaf_test, tolerance_sec=0.5).macro_f1
        s1_recall = evaluate_stage1_at_fp_budget(
            s1_events,
            gt_s1_test,
            total_minutes=total_test_minutes,
            max_fp_per_min=10.0,
            tolerance_sec=0.5,
            positive_label="on_ball_action",
            min_recall_gate=0.90,
        ).recall

        # Joint probability matrix (N_pool, 3) for [none, pass, shot].
        pool_probs_dict = tree.predict_soft(X_pool)
        pool_probs = np.column_stack(
            [
                pool_probs_dict["on_ball_action"]["none"],
                pool_probs_dict["action_type"]["pass"],
                pool_probs_dict["action_type"]["shot"],
            ]
        )
        unc = compute_uncertainty(pool_probs, strategy="margin")
        assert unc.shape == (len(pool_ids),)
        assert np.all((unc >= 0.0) & (unc <= 1.0))
        return macro_f1, s1_recall, pool_probs

    margin_curve = simulate_active_learning_curve(
        pool_ids=pool_ids,
        train_and_eval_fn=train_and_eval_fn,
        budgets=(30, 60, 120),
        strategy="margin",
        initial_seed_size=30,
        seed=42,
    )
    assert [p.budget for p in margin_curve] == [30, 60, 120]
    assert all(0.0 <= p.macro_f1 <= 1.0 and 0.0 <= p.stage1_recall <= 1.0 for p in margin_curve)
    assert margin_curve[-1].macro_f1 >= 0.85
    assert margin_curve[-1].stage1_recall >= 0.90

    # Deterministic repeatability with identical seed.
    margin_curve_repeat = simulate_active_learning_curve(
        pool_ids=pool_ids,
        train_and_eval_fn=train_and_eval_fn,
        budgets=(30, 60, 120),
        strategy="margin",
        initial_seed_size=30,
        seed=42,
    )
    assert margin_curve_repeat == margin_curve

    # Smoke-check entropy and random strategies.
    for strategy in ("entropy", "random"):
        pts = simulate_active_learning_curve(
            pool_ids=pool_ids,
            train_and_eval_fn=train_and_eval_fn,
            budgets=(30, 60),
            strategy=strategy,
            initial_seed_size=30,
            seed=42,
        )
        assert [p.budget for p in pts] == [30, 60]
        assert all(p.strategy == strategy for p in pts)
