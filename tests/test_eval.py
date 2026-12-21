from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pytest

from cascadetree.eval import (
    ActiveLearningPoint,
    ClassMetrics,
    EvalReport,
    EventPrediction,
    GroundTruthEvent,
    Phase0GateReport,
    ShortcutAblationResult,
    SplitAssignment,
    Stage1BudgetMetrics,
    VideoSplitter,
    assert_no_video_leakage,
    compute_shortcut_delta,
    compute_uncertainty,
    evaluate_events,
    evaluate_phase0_gates,
    evaluate_stage1_at_fp_budget,
    filter_records_by_videos,
    rank_by_uncertainty,
    run_phase0_benchmark,
    simulate_active_learning_curve,
)


# ---------------------------------------------------------------------------
# splits.py
# ---------------------------------------------------------------------------


def test_video_splitter_enforces_disjoint_matches():
    vids = [f"match_{i}" for i in range(10)]
    original = list(vids)
    split = VideoSplitter.split(vids, train_n=6, val_n=2, test_n=2, seed=42)
    assert vids == original
    assert len(split.train) == 6
    assert len(split.val) == 2
    assert len(split.test) == 2
    assert_no_video_leakage(split)

    # Deterministic with same seed
    split_same = VideoSplitter.split(vids, train_n=6, val_n=2, test_n=2, seed=42)
    assert split_same == split

    # Different seed changes order/assignment
    split_diff = VideoSplitter.split(vids, train_n=6, val_n=2, test_n=2, seed=99)
    assert split_diff != split


def test_leakage_assertion_fails_on_overlap():
    bad_tv = SplitAssignment(train=["m1", "m2"], val=["m2"], test=["m3"])
    with pytest.raises(ValueError, match="leakage"):
        assert_no_video_leakage(bad_tv)

    bad_tt = SplitAssignment(train=["m1", "m2"], val=["m3"], test=["m1"])
    with pytest.raises(ValueError, match="leakage"):
        assert_no_video_leakage(bad_tt)

    bad_vt = SplitAssignment(train=["m1"], val=["m2", "m4"], test=["m3", "m4"])
    with pytest.raises(ValueError, match="leakage"):
        assert_no_video_leakage(bad_vt)


def test_video_splitter_validation():
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        VideoSplitter.split(["m1", "m1", "m2"], train_n=1, val_n=1, test_n=1)

    with pytest.raises(ValueError):
        VideoSplitter.split(["m1", "m2"], train_n=1, val_n=1, test_n=1)

    with pytest.raises(ValueError):
        VideoSplitter.split(["m1", "m2", "m3"], train_n=-1, val_n=1, test_n=1)

    with pytest.raises(ValueError):
        VideoSplitter.split(["m1", "m2", "m3"], train_n=1, val_n=-1, test_n=1)

    with pytest.raises(ValueError):
        VideoSplitter.split(["m1", "m2", "m3"], train_n=1, val_n=1, test_n=-1)


def test_filter_records_by_videos():
    dict_records = [
        {"id": 1, "video_id": "v1"},
        {"id": 2, "video_id": "v2"},
        {"id": 3, "video_id": "v1"},
        {"id": 4, "video_id": "v3"},
    ]
    kept = filter_records_by_videos(dict_records, ["v1", "v3"])
    assert [r["id"] for r in kept] == [1, 3, 4]

    custom_records = [
        {"id": "a", "vid": "m1"},
        {"id": "b", "vid": "m2"},
    ]
    kept_custom = filter_records_by_videos(custom_records, ["m2"], video_id_key="vid")
    assert [r["id"] for r in kept_custom] == ["b"]

    @dataclass
    class Rec:
        window_id: str
        video_id: str

    obj_records = [Rec("w1", "v1"), Rec("w2", "v2"), Rec("w3", "v3")]
    kept_obj = filter_records_by_videos(obj_records, {"v2"})
    assert [r.window_id for r in kept_obj] == ["w2"]


# ---------------------------------------------------------------------------
# metrics.py
# ---------------------------------------------------------------------------


def test_evaluate_events_greedy_1to1_matching():
    gt = [
        GroundTruthEvent("v1", "pass", 10.0),
        GroundTruthEvent("v1", "pass", 11.5),
        GroundTruthEvent("v1", "shot", 20.0),
        GroundTruthEvent("v2", "pass", 10.0),
        GroundTruthEvent("v1", "drive", 30.0),  # FN (no preds for drive)
        GroundTruthEvent("v1", "pass", 9.2),  # Float boundary test vs 10.2 (diff = 1.0)
    ]
    preds = [
        # High-score pred at 10.2 matches closest GT 10.0 (dist 0.2), NOT 9.2 (dist 1.0)
        EventPrediction("v1", "pass", 10.2, 0.95),
        # Second pred at 10.2 now matches remaining GT 9.2 (exact float boundary 1.0)
        EventPrediction("v1", "pass", 10.2, 0.90),
        # Extra overlapping pred at 10.3 has no unmatched GT within 1.0s -> FP
        EventPrediction("v1", "pass", 10.3, 0.85),
        # Cross-label pred at 20.0 for "pass" does not match "shot" -> FP
        EventPrediction("v1", "pass", 20.0, 0.70),
        # Shot pred matches v1 shot at 20.0 -> TP
        EventPrediction("v1", "shot", 20.5, 0.80),
        # Tie on score: earlier t_sec (10.0) processed first, matches v2 pass at 10.0 -> TP
        EventPrediction("v2", "pass", 10.8, 0.50),
        EventPrediction("v2", "pass", 10.0, 0.50),
        # Cross-video pred on v3 doesn't match anything -> FP
        EventPrediction("v3", "cross", 5.0, 0.60),
    ]

    report = evaluate_events(preds, gt, tolerance_sec=1.0)
    assert report.tolerance_sec == 1.0

    # pass: GT = 4 (v1: 9.2, 10.0, 11.5; v2: 10.0), preds = 6
    # Matches: (v1: 10.2@0.95 -> 10.0), (v1: 10.2@0.90 -> 9.2), (v2: 10.0@0.50 -> 10.0)
    # Wait: v1 10.3@0.85 -> dist to 11.5 is 1.2 > 1.0 -> FP; v1 20.0 -> FP; v2 10.8 -> FP
    pass_m = report.per_class["pass"]
    assert (pass_m.tp, pass_m.fp, pass_m.fn) == (3, 3, 1)
    assert pass_m.precision == pytest.approx(3 / 6)
    assert pass_m.recall == pytest.approx(3 / 4)
    assert pass_m.f1 == pytest.approx(2 * (0.5 * 0.75) / (0.5 + 0.75))

    shot_m = report.per_class["shot"]
    assert (shot_m.tp, shot_m.fp, shot_m.fn) == (1, 0, 0)
    assert shot_m.f1 == pytest.approx(1.0)

    drive_m = report.per_class["drive"]
    assert (drive_m.tp, drive_m.fp, drive_m.fn) == (0, 0, 1)
    assert drive_m.f1 == pytest.approx(0.0)

    cross_m = report.per_class["cross"]
    assert (cross_m.tp, cross_m.fp, cross_m.fn) == (0, 1, 0)
    assert cross_m.f1 == pytest.approx(0.0)

    assert report.total_tp == 4
    assert report.total_fp == 4
    assert report.total_fn == 2
    expected_macro = (pass_m.f1 + 1.0 + 0.0 + 0.0) / 4
    expected_micro = (2 * 4) / (2 * 4 + 4 + 2)
    assert report.macro_f1 == pytest.approx(expected_macro)
    assert report.micro_f1 == pytest.approx(expected_micro)

    # JSON serializable
    as_dict = report.to_dict()
    roundtrip = json.loads(json.dumps(as_dict))
    assert roundtrip["total_tp"] == 4
    assert set(roundtrip["per_class"].keys()) == {"pass", "shot", "drive", "cross"}


def test_evaluate_events_empty_inputs():
    r_both = evaluate_events([], [], tolerance_sec=1.0)
    assert r_both.macro_f1 == 0.0
    assert r_both.micro_f1 == 0.0
    assert r_both.total_tp == 0
    assert r_both.total_fp == 0
    assert r_both.total_fn == 0
    assert r_both.per_class == {}

    r_no_preds = evaluate_events([], [GroundTruthEvent("v1", "pass", 5.0)])
    assert r_no_preds.per_class["pass"].fn == 1
    assert r_no_preds.per_class["pass"].precision == 0.0
    assert r_no_preds.per_class["pass"].recall == 0.0
    assert r_no_preds.per_class["pass"].f1 == 0.0

    r_no_gt = evaluate_events([EventPrediction("v1", "pass", 5.0, 0.9)], [])
    assert r_no_gt.per_class["pass"].fp == 1
    assert r_no_gt.per_class["pass"].precision == 0.0
    assert r_no_gt.per_class["pass"].recall == 0.0
    assert r_no_gt.per_class["pass"].f1 == 0.0


def test_evaluate_events_duck_typed_predictions():
    class CustomPred:
        def __init__(self, video_id, label, t_sec, score):
            self.video_id = video_id
            self.label = label
            self.t_sec = t_sec
            self.score = score

    preds = [CustomPred("v1", "on_ball_action", 4.0, 0.88)]
    gt = [GroundTruthEvent("v1", "on_ball_action", 4.2)]
    report = evaluate_events(preds, gt, tolerance_sec=1.0)
    assert report.total_tp == 1
    assert report.macro_f1 == pytest.approx(1.0)


def test_evaluate_stage1_at_fp_budget():
    gt = [GroundTruthEvent("v1", "on_ball_action", t) for t in [10.0, 20.0, 30.0, 40.0]]
    # Ignore unrelated label
    gt.append(GroundTruthEvent("v1", "other", 50.0))

    preds = [
        EventPrediction("v1", "on_ball_action", 10.0, 0.95),  # TP
        EventPrediction("v1", "on_ball_action", 20.0, 0.90),  # TP
        EventPrediction("v1", "on_ball_action", 30.0, 0.85),  # TP
        EventPrediction("v1", "on_ball_action", 99.0, 0.80),  # FP #1
        EventPrediction("v1", "on_ball_action", 40.0, 0.70),  # TP #4
        EventPrediction("v1", "on_ball_action", 120.0, 0.60),  # FP #2
        EventPrediction("v1", "on_ball_action", 140.0, 0.50),  # FP #3
        EventPrediction("v1", "other", 50.0, 0.99),  # ignored
    ]

    # total_minutes = 1.0, max_fp_per_min = 1.0 -> at most 1 FP allowed -> threshold 0.70 gets 4/4 recall, 1 FP
    res_pass = evaluate_stage1_at_fp_budget(
        preds,
        gt,
        total_minutes=1.0,
        max_fp_per_min=1.0,
        tolerance_sec=1.0,
        positive_label="on_ball_action",
        min_recall_gate=0.90,
    )
    assert res_pass.threshold == pytest.approx(0.70)
    assert res_pass.recall == pytest.approx(1.0)
    assert res_pass.precision == pytest.approx(4 / 5)
    assert res_pass.fp_per_min == pytest.approx(1.0)
    assert res_pass.max_fp_per_min == pytest.approx(1.0)
    assert res_pass.passed_recall_gate is True

    # Cross-check against evaluate_events at returned threshold
    filtered_preds = [
        p for p in preds if p.label == "on_ball_action" and p.score >= res_pass.threshold
    ]
    filtered_gt = [g for g in gt if g.label == "on_ball_action"]
    ev = evaluate_events(filtered_preds, filtered_gt, tolerance_sec=1.0)
    assert ev.per_class["on_ball_action"].recall == pytest.approx(res_pass.recall)
    assert ev.per_class["on_ball_action"].precision == pytest.approx(res_pass.precision)

    # Tight budget: max_fp_per_min = 0.0 -> threshold 0.85 gets 3/4 recall (0.75) < 0.90
    res_fail = evaluate_stage1_at_fp_budget(
        preds,
        gt,
        total_minutes=1.0,
        max_fp_per_min=0.0,
        tolerance_sec=1.0,
        positive_label="on_ball_action",
        min_recall_gate=0.90,
    )
    assert res_fail.threshold == pytest.approx(0.85)
    assert res_fail.recall == pytest.approx(0.75)
    assert res_fail.fp_per_min == pytest.approx(0.0)
    assert res_fail.passed_recall_gate is False

    # Empty preds
    res_empty = evaluate_stage1_at_fp_budget([], gt, total_minutes=2.0)
    assert res_empty.recall == 0.0
    assert res_empty.precision == 0.0
    assert res_empty.fp_per_min == 0.0
    assert res_empty.passed_recall_gate is False

    # Invalid total_minutes
    with pytest.raises(ValueError):
        evaluate_stage1_at_fp_budget(preds, gt, total_minutes=0.0)


# ---------------------------------------------------------------------------
# active_learning.py
# ---------------------------------------------------------------------------


def test_compute_uncertainty_strategies():
    probs_2 = np.array([[1.0, 0.0], [0.5, 0.5]])

    margin_2 = compute_uncertainty(probs_2, strategy="margin")
    np.testing.assert_allclose(margin_2, [0.0, 1.0], atol=1e-12)

    entropy_2 = compute_uncertainty(probs_2, strategy="entropy")
    np.testing.assert_allclose(entropy_2, [0.0, 1.0], atol=1e-12)

    lc_2 = compute_uncertainty(probs_2, strategy="least_confidence")
    np.testing.assert_allclose(lc_2, [0.0, 0.5], atol=1e-12)

    probs_3 = np.array([[0.6, 0.3, 0.1], [1 / 3, 1 / 3, 1 / 3]])
    margin_3 = compute_uncertainty(probs_3, strategy="margin")
    np.testing.assert_allclose(margin_3, [1.0 - (0.6 - 0.3), 1.0], atol=1e-12)

    expected_ent = -(
        0.6 * np.log(0.6) + 0.3 * np.log(0.3) + 0.1 * np.log(0.1)
    ) / np.log(3.0)
    entropy_3 = compute_uncertainty(probs_3, strategy="entropy")
    np.testing.assert_allclose(entropy_3, [expected_ent, 1.0], atol=1e-12)

    lc_3 = compute_uncertainty(probs_3, strategy="least_confidence")
    np.testing.assert_allclose(lc_3, [0.4, 2 / 3], atol=1e-12)

    # Empty (0, C)
    empty = compute_uncertainty(np.empty((0, 3)), strategy="margin")
    assert empty.shape == (0,)

    # Invalid inputs
    with pytest.raises(ValueError):
        compute_uncertainty(np.array([0.5, 0.5]), strategy="margin")

    with pytest.raises(ValueError):
        compute_uncertainty(probs_2, strategy="unknown")  # type: ignore[arg-type]


def test_rank_by_uncertainty():
    ids = ["w0", "w1", "w2", "w3"]
    probs = np.array(
        [
            [0.95, 0.05],  # certain
            [0.50, 0.50],  # max uncertain (tie #1)
            [0.70, 0.30],  # mid uncertain
            [0.50, 0.50],  # max uncertain (tie #2)
        ]
    )
    ranked = rank_by_uncertainty(ids, probs, strategy="margin")
    assert ranked == ["w1", "w3", "w2", "w0"]

    top2 = rank_by_uncertainty(ids, probs, strategy="margin", k=2)
    assert top2 == ["w1", "w3"]

    with pytest.raises(ValueError):
        rank_by_uncertainty(["w0"], probs, strategy="margin")


def test_simulate_active_learning_curve():
    pool_ids = [f"w{i}" for i in range(60)]
    # Deterministic uncertainty profile: higher index -> more uncertain (closer to 0.5)
    base_probs = np.zeros((60, 2), dtype=np.float64)
    for i in range(60):
        p0 = 0.99 - (0.49 * i / 59.0)
        base_probs[i] = [p0, 1.0 - p0]

    for strategy in ("margin", "entropy", "least_confidence", "random"):
        seen_labeled: list[list[str]] = []

        def fake_train(labeled_ids: list[str]):
            seen_labeled.append(list(labeled_ids))
            frac = len(labeled_ids) / len(pool_ids)
            return frac * 0.9, frac * 0.95, base_probs

        pts1 = simulate_active_learning_curve(
            pool_ids=pool_ids,
            train_and_eval_fn=fake_train,
            budgets=[20, 40, 60],
            strategy=strategy,
            initial_seed_size=10,
            seed=42,
        )
        assert [p.budget for p in pts1] == [20, 40, 60]
        assert all(p.strategy == strategy for p in pts1)
        # Every labeled set must have unique IDs
        for batch in seen_labeled:
            assert len(batch) == len(set(batch))

        # For uncertainty strategies, the 10 items added from 10->20 must be the highest-index unlabeled items
        if strategy != "random":
            seed_set = set(seen_labeled[0])
            added_first = set(seen_labeled[1]) - seed_set
            expected_top = {
                wid for wid in reversed(pool_ids) if wid not in seed_set
            }
            expected_top_10 = [
                wid for wid in reversed(pool_ids) if wid not in seed_set
            ][:10]
            assert added_first == set(expected_top_10)
            assert len(expected_top) == 50

        # Determinism check
        pts2 = simulate_active_learning_curve(
            pool_ids=pool_ids,
            train_and_eval_fn=lambda ids: (len(ids) / 60.0 * 0.9, len(ids) / 60.0 * 0.95, base_probs),
            budgets=[20, 40, 60],
            strategy=strategy,
            initial_seed_size=10,
            seed=42,
        )
        assert pts1 == pts2

    # initial_seed_size == budgets[0]
    calls = []

    def fn_eq(ids: list[str]):
        calls.append(len(ids))
        return 0.5, 0.8, base_probs

    pts_eq = simulate_active_learning_curve(
        pool_ids=pool_ids,
        train_and_eval_fn=fn_eq,
        budgets=[10, 25],
        strategy="margin",
        initial_seed_size=10,
        seed=7,
    )
    assert calls == [10, 25]
    assert [p.budget for p in pts_eq] == [10, 25]


# ---------------------------------------------------------------------------
# benchmark.py
# ---------------------------------------------------------------------------


def test_compute_shortcut_delta():
    flagged = compute_shortcut_delta(baseline_macro_f1=0.70, masked_macro_f1=0.60)
    assert flagged.f1_drop == pytest.approx(0.10)
    assert flagged.shortcut_flagged is True

    # Exact float boundary: 0.35 - 0.20 = 0.14999999999999997 in IEEE 754
    boundary_ok = compute_shortcut_delta(baseline_macro_f1=0.35, masked_macro_f1=0.20)
    assert boundary_ok.f1_drop == pytest.approx(0.15)
    assert boundary_ok.shortcut_flagged is False

    large_drop = compute_shortcut_delta(baseline_macro_f1=0.80, masked_macro_f1=0.50)
    assert large_drop.f1_drop == pytest.approx(0.30)
    assert large_drop.shortcut_flagged is False


def test_evaluate_phase0_gates():
    good_shortcut = compute_shortcut_delta(0.80, 0.55)
    bad_shortcut = compute_shortcut_delta(0.80, 0.72)

    ok = evaluate_phase0_gates(
        stage1_recall=0.92,
        flat_f1_150=0.60,
        hard_f1_150=0.65,
        soft_f1_150=0.75,
        cascade_latency_ms=10.0,
        vlm_latency_ms=120.0,
        cascade_cost_usd=0.0,
        vlm_cost_usd=2.50,
        shortcut=good_shortcut,
        non_football_passed=True,
    )
    assert ok.all_passed is True
    assert ok.reasons == []

    # Gate 1 failure: stage1_recall < 0.90
    g1 = evaluate_phase0_gates(
        0.85, 0.60, 0.65, 0.75, 10.0, 120.0, 0.10, 2.0, good_shortcut, True
    )
    assert g1.stage1_recall_passed is False
    assert g1.all_passed is False
    assert len(g1.reasons) == 1

    # Gate 2 failures: soft <= flat or soft <= hard
    g2a = evaluate_phase0_gates(
        0.92, 0.75, 0.65, 0.75, 10.0, 120.0, 0.10, 2.0, good_shortcut, True
    )
    assert g2a.cascade_advantage_passed is False
    assert g2a.all_passed is False

    g2b = evaluate_phase0_gates(
        0.92, 0.60, 0.78, 0.75, 10.0, 120.0, 0.10, 2.0, good_shortcut, True
    )
    assert g2b.cascade_advantage_passed is False
    assert g2b.all_passed is False

    # Gate 3 failures: latency < 10x or cost < 10x
    g3a = evaluate_phase0_gates(
        0.92, 0.60, 0.65, 0.75, 10.0, 90.0, 0.10, 2.0, good_shortcut, True
    )
    assert g3a.latency_cost_passed is False
    assert g3a.all_passed is False

    g3b = evaluate_phase0_gates(
        0.92, 0.60, 0.65, 0.75, 10.0, 120.0, 0.50, 2.0, good_shortcut, True
    )
    assert g3b.latency_cost_passed is False
    assert g3b.all_passed is False

    # Gate 4 failures: shortcut flagged or non-football failed
    g4a = evaluate_phase0_gates(
        0.92, 0.60, 0.65, 0.75, 10.0, 120.0, 0.0, 2.0, bad_shortcut, True
    )
    assert g4a.shortcut_and_generality_passed is False
    assert g4a.all_passed is False

    g4b = evaluate_phase0_gates(
        0.92, 0.60, 0.65, 0.75, 10.0, 120.0, 0.0, 2.0, good_shortcut, False
    )
    assert g4b.shortcut_and_generality_passed is False
    assert g4b.all_passed is False


def test_run_phase0_benchmark(tmp_path: Path):
    stage1 = Stage1BudgetMetrics(
        recall=0.93,
        precision=0.60,
        threshold=0.42,
        fp_per_min=8.0,
        max_fp_per_min=10.0,
        passed_recall_gate=True,
    )
    mode_curves = {
        "flat": [
            ActiveLearningPoint(50, "margin", 0.50, 0.80),
            ActiveLearningPoint(150, "margin", 0.62, 0.88),
            ActiveLearningPoint(500, "margin", 0.70, 0.91),
        ],
        "hard": [
            ActiveLearningPoint(50, "margin", 0.52, 0.82),
            ActiveLearningPoint(150, "margin", 0.66, 0.90),
            ActiveLearningPoint(500, "margin", 0.73, 0.92),
        ],
        "soft": [
            ActiveLearningPoint(50, "margin", 0.58, 0.86),
            ActiveLearningPoint(150, "margin", 0.74, 0.93),
            ActiveLearningPoint(500, "margin", 0.81, 0.95),
        ],
    }
    latency_and_cost = {
        "cascade_latency_ms": 8.0,
        "vlm_latency_ms": 250.0,
        "cascade_cost_usd": 0.0,
        "vlm_cost_usd": 1.25,
    }
    shortcut = compute_shortcut_delta(0.74, 0.52)
    non_football = {"dataset": "sample_actions", "passed": True, "macro_f1": 0.79}

    # Leaky split must raise and not write output file
    bad_split = SplitAssignment(train=["m1", "m2"], val=["m2"], test=["m3"])
    with pytest.raises(ValueError, match="leakage"):
        run_phase0_benchmark(
            run_id="leaky_run",
            output_dir=tmp_path,
            split=bad_split,
            encoder_id="dummy-16",
            tree_config_text="name: demo\n",
            seed=42,
            stage1_metrics=stage1,
            mode_curves=mode_curves,
            latency_and_cost=latency_and_cost,
            shortcut=shortcut,
            non_football_result=non_football,
        )
    assert not (tmp_path / "leaky_run.json").exists()

    good_split = SplitAssignment(train=["m1", "m2"], val=["m3"], test=["m4"])
    out1 = tmp_path / "run_a"
    out2 = tmp_path / "run_b"

    report1 = run_phase0_benchmark(
        run_id="p0_test",
        output_dir=out1,
        split=good_split,
        encoder_id="dummy-16",
        tree_config_text="name: demo\n",
        seed=42,
        stage1_metrics=stage1,
        mode_curves=mode_curves,
        latency_and_cost=latency_and_cost,
        shortcut=shortcut,
        non_football_result=non_football,
    )
    report2 = run_phase0_benchmark(
        run_id="p0_test",
        output_dir=out2,
        split=good_split,
        encoder_id="dummy-16",
        tree_config_text="name: demo\n",
        seed=42,
        stage1_metrics=stage1,
        mode_curves=mode_curves,
        latency_and_cost=latency_and_cost,
        shortcut=shortcut,
        non_football_result=non_football,
    )

    file1 = out1 / "p0_test.json"
    file2 = out2 / "p0_test.json"
    assert file1.exists()
    assert file1.read_bytes() == file2.read_bytes()
    assert report1 == report2

    loaded = json.loads(file1.read_text(encoding="utf-8"))
    for key in (
        "git_sha",
        "tree_config_sha256",
        "split",
        "stage1_metrics",
        "mode_curves",
        "latency_and_cost",
        "shortcut_ablation",
        "non_football_result",
        "gates",
    ):
        assert key in loaded
    assert loaded["gates"]["all_passed"] is True
    assert len(loaded["tree_config_sha256"]) == 64


def test_eval_public_exports():
    # Smoke test that all expected public symbols imported above are non-None
    symbols = [
        ActiveLearningPoint,
        ClassMetrics,
        EvalReport,
        EventPrediction,
        GroundTruthEvent,
        Phase0GateReport,
        ShortcutAblationResult,
        SplitAssignment,
        Stage1BudgetMetrics,
        VideoSplitter,
        assert_no_video_leakage,
        compute_shortcut_delta,
        compute_uncertainty,
        evaluate_events,
        evaluate_phase0_gates,
        evaluate_stage1_at_fp_budget,
        filter_records_by_videos,
        rank_by_uncertainty,
        run_phase0_benchmark,
        simulate_active_learning_curve,
    ]
    assert all(sym is not None for sym in symbols)
