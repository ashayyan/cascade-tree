"""Temporal non-maximum suppression for overlapping window detections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

# Absorbs float error so events exactly ``tolerance_s`` apart are reliably suppressed.
_TIME_EPS = 1e-9


@dataclass
class PredictedEvent:
    """One detected event at a window timestamp."""

    video_id: str
    node_id: str
    label: str
    time_s: float
    score: float
    window_idx: int


def temporal_nms(events: list[PredictedEvent], tolerance_s: float = 1.0) -> list[PredictedEvent]:
    """Keep only the highest-scoring event within ``tolerance_s`` (inclusive).

    Suppression applies per ``(video_id, node_id, label)``; ties go to the earlier
    event. The result is sorted by ``(video_id, time_s, -score)``.
    """
    if tolerance_s < 0:
        raise ValueError(f"tolerance_s must be >= 0, got {tolerance_s}.")

    groups: dict[tuple[str, str, str], list[PredictedEvent]] = defaultdict(list)
    for event in events:
        groups[(event.video_id, event.node_id, event.label)].append(event)

    kept: list[PredictedEvent] = []
    for group in groups.values():
        group_kept: list[PredictedEvent] = []
        for event in sorted(group, key=lambda e: (-e.score, e.time_s)):
            if all(abs(event.time_s - k.time_s) > tolerance_s + _TIME_EPS for k in group_kept):
                group_kept.append(event)
        kept.extend(group_kept)
    return sorted(kept, key=lambda e: (e.video_id, e.time_s, -e.score))
