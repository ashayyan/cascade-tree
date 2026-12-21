"""Strict video-level train/val/test splitting with leakage guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

T = TypeVar("T")


@dataclass
class SplitAssignment:
    """Video-level split assignment for leak-free evaluation."""

    train: list[str]
    val: list[str]
    test: list[str]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
        }


def assert_no_video_leakage(split: SplitAssignment) -> None:
    """Raise ValueError if any pair of splits shares a video ID."""
    pairs = (
        ("train", "val", set(split.train) & set(split.val)),
        ("train", "test", set(split.train) & set(split.test)),
        ("val", "test", set(split.val) & set(split.test)),
    )
    overlaps = [
        f"{a}&{b}={sorted(shared)}" for a, b, shared in pairs if shared
    ]
    if overlaps:
        raise ValueError(
            "Video leakage detected across splits: " + "; ".join(overlaps)
        )


class VideoSplitter:
    """Deterministic video-level splitter preventing window overlap across splits."""

    @staticmethod
    def split(
        video_ids: list[str],
        train_n: int,
        val_n: int,
        test_n: int,
        seed: int = 42,
    ) -> SplitAssignment:
        if train_n < 0 or val_n < 0 or test_n < 0:
            raise ValueError(
                f"Split counts must be non-negative, got "
                f"train_n={train_n}, val_n={val_n}, test_n={test_n}"
            )

        if len(set(video_ids)) != len(video_ids):
            seen: set[str] = set()
            duplicates: list[str] = []
            for vid in video_ids:
                if vid in seen and vid not in duplicates:
                    duplicates.append(vid)
                seen.add(vid)
            raise ValueError(
                f"Duplicate video_ids provided to VideoSplitter.split: {sorted(duplicates)}"
            )

        total_requested = train_n + val_n + test_n
        if total_requested > len(video_ids):
            raise ValueError(
                f"Requested {total_requested} videos (train={train_n}, val={val_n}, "
                f"test={test_n}) but only {len(video_ids)} unique video_ids available"
            )

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(video_ids))
        shuffled = [video_ids[int(idx)] for idx in perm]

        train = shuffled[:train_n]
        val = shuffled[train_n : train_n + val_n]
        test = shuffled[train_n + val_n : train_n + val_n + test_n]

        assignment = SplitAssignment(train=train, val=val, test=test)
        assert_no_video_leakage(assignment)
        return assignment


def filter_records_by_videos(
    records: Iterable[T],
    video_ids: Iterable[str],
    video_id_key: str = "video_id",
) -> list[T]:
    """Return records whose video ID belongs to ``video_ids``, preserving order."""
    allowed = set(video_ids)
    kept: list[T] = []
    for record in records:
        if isinstance(record, Mapping):
            vid = record[video_id_key]
        else:
            vid = getattr(record, video_id_key)
        if vid in allowed:
            kept.append(record)
    return kept
