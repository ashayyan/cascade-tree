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
from cascadetree.eval.soccertrack import (
    OFFICIAL_SOCCERTRACK_V2_SPLIT,
    SOCCERTRACK_BAS_CLASSES,
    SOCCERTRACK_V2_CLASS_MAP,
    SOCCERTRACK_V2_URL,
    SoccerTrackDataError,
    discover_soccertrack_matches,
    load_bas_events,
    load_gsr_subject_boxes,
    resolve_soccertrack_split,
    soccertrack_match_id,
)
from cascadetree.eval.splits import (
    SplitAssignment,
    VideoSplitter,
    assert_no_video_leakage,
    filter_records_by_videos,
)

__all__ = [
    "OFFICIAL_SOCCERTRACK_V2_SPLIT",
    "SOCCERTRACK_BAS_CLASSES",
    "SOCCERTRACK_V2_CLASS_MAP",
    "SOCCERTRACK_V2_URL",
    "ActiveLearningPoint",
    "SoccerTrackDataError",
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
    "discover_soccertrack_matches",
    "evaluate_events",
    "evaluate_phase0_gates",
    "evaluate_stage1_at_fp_budget",
    "filter_records_by_videos",
    "load_bas_events",
    "load_gsr_subject_boxes",
    "rank_by_uncertainty",
    "resolve_soccertrack_split",
    "run_phase0_benchmark",
    "simulate_active_learning_curve",
    "soccertrack_match_id",
]
