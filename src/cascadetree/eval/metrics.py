"""Temporal event matching and Stage 1 FP-budget evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

try:
    from cascadetree.tree.nms import EventPrediction  # type: ignore[import-not-found]
except ImportError:

    @dataclass
    class EventPrediction:  # type: ignore[no-redef]
        """Fallback prediction record used when cascadetree.tree.nms is unavailable."""

        video_id: str
        label: str
        t_sec: float
        score: float


_TIME_EPS = 1e-9
_GATE_EPS = 1e-12
_MISSING = object()


def _pred_time(pred: object) -> float:
    """Return a prediction's timestamp from ``t_sec`` or ``time_s``."""
    value = getattr(pred, "t_sec", _MISSING)
    if value is not _MISSING:
        return float(value)
    value = getattr(pred, "time_s", _MISSING)
    if value is not _MISSING:
        return float(value)
    raise AttributeError(
        f"Prediction object of type {type(pred).__name__!r} has neither 't_sec' nor 'time_s'."
    )


class EventPredictionLike(Protocol):
    """Duck-typed protocol for temporal event predictions.

    Implementations must expose ``t_sec`` (``EventPrediction``) or ``time_s``
    (``cascadetree.tree.PredictedEvent``) for their timestamp.
    """

    video_id: str
    label: str
    score: float


@dataclass
class GroundTruthEvent:
    """Ground-truth annotated event timestamp."""

    video_id: str
    label: str
    t_sec: float


@dataclass
class ClassMetrics:
    """Per-class detection counts and classification metrics."""

    label: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "label": self.label,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1": float(self.f1),
        }


@dataclass
class EvalReport:
    """Aggregate event-level evaluation report."""

    per_class: dict[str, ClassMetrics]
    macro_f1: float
    micro_f1: float
    total_tp: int
    total_fp: int
    total_fn: int
    tolerance_sec: float

    def to_dict(self) -> dict[str, object]:
        return {
            "per_class": {
                label: metrics.to_dict()
                for label, metrics in sorted(self.per_class.items())
            },
            "macro_f1": float(self.macro_f1),
            "micro_f1": float(self.micro_f1),
            "total_tp": int(self.total_tp),
            "total_fp": int(self.total_fp),
            "total_fn": int(self.total_fn),
            "tolerance_sec": float(self.tolerance_sec),
        }


@dataclass
class Stage1BudgetMetrics:
    """Stage 1 recall/precision evaluated at a fixed false-positive budget."""

    recall: float
    precision: float
    threshold: float
    fp_per_min: float
    max_fp_per_min: float
    passed_recall_gate: bool

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "recall": float(self.recall),
            "precision": float(self.precision),
            "threshold": float(self.threshold),
            "fp_per_min": float(self.fp_per_min),
            "max_fp_per_min": float(self.max_fp_per_min),
            "passed_recall_gate": bool(self.passed_recall_gate),
        }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _match_group(
    group_preds: Sequence[EventPredictionLike],
    group_gt: Sequence[GroundTruthEvent],
    tolerance_sec: float,
) -> list[tuple[EventPredictionLike, bool]]:
    """Greedy 1-to-1 temporal matching sorted by score desc, timestamp asc."""
    sorted_preds = sorted(
        group_preds,
        key=lambda p: (-float(p.score), _pred_time(p)),
    )
    gt_times = [float(g.t_sec) for g in group_gt]
    matched_gt = [False] * len(gt_times)

    results: list[tuple[EventPredictionLike, bool]] = []
    for pred in sorted_preds:
        pt = _pred_time(pred)
        best_idx = -1
        best_key: tuple[float, float, int] | None = None
        for idx, gt_t in enumerate(gt_times):
            if matched_gt[idx]:
                continue
            dist = abs(pt - gt_t)
            if dist <= tolerance_sec + _TIME_EPS:
                cand_key = (dist, gt_t, idx)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_idx = idx
        if best_idx >= 0:
            matched_gt[best_idx] = True
            results.append((pred, True))
        else:
            results.append((pred, False))
    return results


def evaluate_events(
    preds: Sequence[EventPredictionLike],
    gt: Sequence[GroundTruthEvent],
    tolerance_sec: float = 1.0,
) -> EvalReport:
    """Evaluate predicted events against ground truth with greedy 1-to-1 matching."""
    if tolerance_sec < 0.0:
        raise ValueError(f"tolerance_sec must be non-negative, got {tolerance_sec}")

    preds_by_key: dict[tuple[str, str], list[EventPredictionLike]] = defaultdict(list)
    gt_by_key: dict[tuple[str, str], list[GroundTruthEvent]] = defaultdict(list)
    all_labels: set[str] = set()

    for pred in preds:
        preds_by_key[(pred.video_id, pred.label)].append(pred)
        all_labels.add(pred.label)
    for event in gt:
        gt_by_key[(event.video_id, event.label)].append(event)
        all_labels.add(event.label)

    tp_counts: dict[str, int] = defaultdict(int)
    fp_counts: dict[str, int] = defaultdict(int)
    fn_counts: dict[str, int] = defaultdict(int)

    all_keys = set(preds_by_key.keys()) | set(gt_by_key.keys())
    for key in all_keys:
        _, label = key
        g_preds = preds_by_key.get(key, [])
        g_gt = gt_by_key.get(key, [])
        matches = _match_group(g_preds, g_gt, tolerance_sec=tolerance_sec)
        group_tp = sum(1 for _, is_tp in matches if is_tp)
        group_fp = len(matches) - group_tp
        group_fn = len(g_gt) - group_tp
        tp_counts[label] += group_tp
        fp_counts[label] += group_fp
        fn_counts[label] += group_fn

    per_class: dict[str, ClassMetrics] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for label in sorted(all_labels):
        tp = tp_counts[label]
        fp = fp_counts[label]
        fn = fn_counts[label]
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        per_class[label] = ClassMetrics(
            label=label,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn

    macro_f1 = (
        sum(m.f1 for m in per_class.values()) / len(per_class) if per_class else 0.0
    )
    micro_f1 = _safe_div(2.0 * total_tp, 2.0 * total_tp + total_fp + total_fn)

    return EvalReport(
        per_class=per_class,
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
        tolerance_sec=float(tolerance_sec),
    )


def evaluate_stage1_at_fp_budget(
    preds: Sequence[EventPredictionLike],
    gt: Sequence[GroundTruthEvent],
    total_minutes: float,
    max_fp_per_min: float = 10.0,
    tolerance_sec: float = 1.0,
    positive_label: str = "on_ball_action",
    min_recall_gate: float = 0.90,
) -> Stage1BudgetMetrics:
    """Find the best score threshold maximizing Stage 1 recall under an FP/min cap."""
    if total_minutes <= 0.0:
        raise ValueError(f"total_minutes must be > 0, got {total_minutes}")
    if max_fp_per_min < 0.0:
        raise ValueError(f"max_fp_per_min must be non-negative, got {max_fp_per_min}")
    if tolerance_sec < 0.0:
        raise ValueError(f"tolerance_sec must be non-negative, got {tolerance_sec}")

    pos_preds = [p for p in preds if p.label == positive_label]
    pos_gt = [g for g in gt if g.label == positive_label]
    total_gt = len(pos_gt)

    if not pos_preds:
        return Stage1BudgetMetrics(
            recall=0.0,
            precision=0.0,
            threshold=1.0,
            fp_per_min=0.0,
            max_fp_per_min=float(max_fp_per_min),
            passed_recall_gate=(0.0 >= min_recall_gate - _GATE_EPS),
        )

    # Greedy matching in descending score order is prefix-invariant across thresholds.
    preds_by_vid: dict[str, list[EventPredictionLike]] = defaultdict(list)
    gt_by_vid: dict[str, list[GroundTruthEvent]] = defaultdict(list)
    for pred in pos_preds:
        preds_by_vid[pred.video_id].append(pred)
    for event in pos_gt:
        gt_by_vid[event.video_id].append(event)

    score_outcomes: dict[float, list[bool]] = defaultdict(list)
    for video_id, vid_preds in preds_by_vid.items():
        vid_gt = gt_by_vid.get(video_id, [])
        for pred, is_tp in _match_group(vid_preds, vid_gt, tolerance_sec=tolerance_sec):
            score_outcomes[float(pred.score)].append(is_tp)

    distinct_scores = sorted(score_outcomes.keys(), reverse=True)
    max_score = distinct_scores[0]

    # Candidate representing selecting zero predictions (always satisfies FP budget).
    best_key = (0.0, 0.0, 0.0, max_score + 1.0)
    best_metrics = Stage1BudgetMetrics(
        recall=0.0,
        precision=0.0,
        threshold=max_score + 1.0,
        fp_per_min=0.0,
        max_fp_per_min=float(max_fp_per_min),
        passed_recall_gate=(0.0 >= min_recall_gate - _GATE_EPS),
    )

    cum_tp = 0
    cum_fp = 0
    for threshold in distinct_scores:
        outcomes = score_outcomes[threshold]
        tp_add = sum(1 for is_tp in outcomes if is_tp)
        cum_tp += tp_add
        cum_fp += len(outcomes) - tp_add

        fp_per_min = cum_fp / total_minutes
        if fp_per_min <= max_fp_per_min + _GATE_EPS:
            recall = _safe_div(cum_tp, total_gt)
            precision = _safe_div(cum_tp, cum_tp + cum_fp)
            cand_key = (recall, precision, -fp_per_min, threshold)
            if cand_key > best_key:
                best_key = cand_key
                best_metrics = Stage1BudgetMetrics(
                    recall=recall,
                    precision=precision,
                    threshold=threshold,
                    fp_per_min=fp_per_min,
                    max_fp_per_min=float(max_fp_per_min),
                    passed_recall_gate=(recall >= min_recall_gate - _GATE_EPS),
                )

    return best_metrics
