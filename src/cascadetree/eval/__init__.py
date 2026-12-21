"""Leak-free evaluation harness, active learning curves, and Phase 0 benchmark."""

from cascadetree.eval.active_learning import (
    ActiveLearningPoint,
    compute_uncertainty,
    rank_by_uncertainty,
    simulate_active_learning_curve,
)
from cascadetree.eval.benchmark import (
    Phase0GateReport,
    ShortcutAblationResult,
    compute_shortcut_delta,
    evaluate_phase0_gates,
    run_phase0_benchmark,
)
from cascadetree.eval.metrics import (
    ClassMetrics,
    EvalReport,
    EventPrediction,
    EventPredictionLike,
    GroundTruthEvent,
    Stage1BudgetMetrics,
    evaluate_events,
    evaluate_stage1_at_fp_budget,
)
from cascadetree.eval.splits import (
    SplitAssignment,
    VideoSplitter,
    assert_no_video_leakage,
    filter_records_by_videos,
)

__all__ = [
    "ActiveLearningPoint",
    "ClassMetrics",
    "EvalReport",
    "EventPrediction",
    "EventPredictionLike",
    "GroundTruthEvent",
    "Phase0GateReport",
    "ShortcutAblationResult",
    "SplitAssignment",
    "Stage1BudgetMetrics",
    "VideoSplitter",
    "assert_no_video_leakage",
    "compute_shortcut_delta",
    "compute_uncertainty",
    "evaluate_events",
    "evaluate_phase0_gates",
    "evaluate_stage1_at_fp_budget",
    "filter_records_by_videos",
    "rank_by_uncertainty",
    "run_phase0_benchmark",
    "simulate_active_learning_curve",
]
