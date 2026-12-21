"""Pluggable region croppers and subject-masking utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CropBox:
    """Axis-aligned pixel bounding box in ``(x1, y1, x2, y2)`` format."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str = "object"
    score: float = 1.0


def _clamp_box_coords(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    cx1 = max(0, min(width, int(x1)))
    cy1 = max(0, min(height, int(y1)))
    cx2 = max(cx1, min(width, int(x2)))
    cy2 = max(cy1, min(height, int(y2)))
    return cx1, cy1, cx2, cy2


def _validate_frame(frame: np.ndarray) -> tuple[int, int]:
    if not isinstance(frame, np.ndarray) or frame.ndim < 2:
        raise ValueError("frame must be a NumPy array with at least 2 dimensions (H, W, ...).")
    return int(frame.shape[0]), int(frame.shape[1])


class BaseCropper(ABC):
    """Abstract interface for proposing candidate crop boxes from a frame."""

    @abstractmethod
    def propose(self, frame: np.ndarray) -> list[CropBox]:
        """Return candidate ``CropBox`` regions for ``frame``."""

    @staticmethod
    def crop_and_pad(
        frame: np.ndarray,
        box: CropBox,
        pad_frac: float = 0.1,
    ) -> np.ndarray:
        """Crop ``frame`` around ``box`` expanded by ``pad_frac`` and clamped to bounds."""
        h, w = _validate_frame(frame)
        if pad_frac < 0.0:
            raise ValueError(f"pad_frac must be >= 0.0, got {pad_frac!r}.")

        bw = max(0, box.x2 - box.x1)
        bh = max(0, box.y2 - box.y1)
        pad_x = int(round(bw * pad_frac))
        pad_y = int(round(bh * pad_frac))
        x1, y1, x2, y2 = _clamp_box_coords(
            box.x1 - pad_x,
            box.y1 - pad_y,
            box.x2 + pad_x,
            box.y2 + pad_y,
            w,
            h,
        )
        return frame[y1:y2, x1:x2].copy()


class FullFrameCropper(BaseCropper):
    """Returns a single box covering the entire frame."""

    def propose(self, frame: np.ndarray) -> list[CropBox]:
        h, w = _validate_frame(frame)
        return [CropBox(x1=0, y1=0, x2=w, y2=h, label="frame", score=1.0)]


class BBoxCropper(BaseCropper):
    """Cropper backed by either precomputed boxes or a callable detector."""

    def __init__(
        self,
        boxes: Sequence[CropBox] | Sequence[Sequence[CropBox]] | Mapping[int, Sequence[CropBox]] | Callable[[np.ndarray], Sequence[CropBox]] | None = None,
        detector: Callable[[np.ndarray], Sequence[CropBox]] | None = None,
    ) -> None:
        if callable(boxes) and detector is None:
            detector = boxes
            boxes = None

        if (boxes is None) == (detector is None):
            raise ValueError("Provide exactly one of 'boxes' or 'detector'.")

        self._detector = detector
        self._cursor = 0
        self._static_boxes: list[CropBox] | None = None
        self._per_frame_seq: list[list[CropBox]] | None = None
        self._per_frame_map: dict[int, list[CropBox]] | None = None

        if boxes is not None:
            if isinstance(boxes, Mapping):
                self._per_frame_map = {int(k): list(v) for k, v in boxes.items()}
            elif isinstance(boxes, Sequence) and not isinstance(boxes, (str, bytes)):
                if len(boxes) == 0:
                    self._static_boxes = []
                elif isinstance(boxes[0], CropBox):
                    self._static_boxes = list(boxes)  # type: ignore[arg-type]
                else:
                    self._per_frame_seq = [list(item) for item in boxes]  # type: ignore[arg-type]
            else:
                raise ValueError(
                    "boxes must be a sequence of CropBox, sequence of sequences, or mapping."
                )

    def propose(self, frame: np.ndarray, frame_idx: int | None = None) -> list[CropBox]:
        _validate_frame(frame)

        if self._detector is not None:
            return list(self._detector(frame))

        if self._static_boxes is not None:
            return list(self._static_boxes)

        idx = self._cursor if frame_idx is None else int(frame_idx)
        if frame_idx is None:
            self._cursor += 1

        if self._per_frame_map is not None:
            return list(self._per_frame_map.get(idx, ()))

        assert self._per_frame_seq is not None
        if 0 <= idx < len(self._per_frame_seq):
            return list(self._per_frame_seq[idx])
        return []


class GridCropper(BaseCropper):
    """Splits a frame into a ``rows x cols`` grid of tiles with optional overlap."""

    def __init__(self, rows: int = 2, cols: int = 2, overlap_frac: float = 0.0) -> None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise ValueError(f"rows must be an integer >= 1, got {rows!r}.")
        if isinstance(cols, bool) or not isinstance(cols, int) or cols < 1:
            raise ValueError(f"cols must be an integer >= 1, got {cols!r}.")
        if not (0.0 <= overlap_frac < 1.0):
            raise ValueError(f"overlap_frac must be in [0.0, 1.0), got {overlap_frac!r}.")
        self.rows = rows
        self.cols = cols
        self.overlap_frac = float(overlap_frac)

    def propose(self, frame: np.ndarray) -> list[CropBox]:
        h, w = _validate_frame(frame)
        ys = np.linspace(0, h, self.rows + 1)
        xs = np.linspace(0, w, self.cols + 1)

        boxes: list[CropBox] = []
        for r in range(self.rows):
            base_y1 = int(round(float(ys[r])))
            base_y2 = int(round(float(ys[r + 1])))
            pad_y = int(round((base_y2 - base_y1) * self.overlap_frac / 2.0))
            for c in range(self.cols):
                base_x1 = int(round(float(xs[c])))
                base_x2 = int(round(float(xs[c + 1])))
                pad_x = int(round((base_x2 - base_x1) * self.overlap_frac / 2.0))
                x1, y1, x2, y2 = _clamp_box_coords(
                    base_x1 - pad_x,
                    base_y1 - pad_y,
                    base_x2 + pad_x,
                    base_y2 + pad_y,
                    w,
                    h,
                )
                boxes.append(
                    CropBox(x1=x1, y1=y1, x2=x2, y2=y2, label=f"grid_{r}_{c}", score=1.0)
                )
        return boxes


def mask_subject_box(
    frame: np.ndarray,
    box: CropBox,
    fill_value: int = 0,
) -> np.ndarray:
    """Return a copy of ``frame`` with pixels inside ``box`` filled with ``fill_value``."""
    h, w = _validate_frame(frame)
    masked: np.ndarray = frame.copy()
    x1, y1, x2, y2 = _clamp_box_coords(box.x1, box.y1, box.x2, box.y2, w, h)
    masked[y1:y2, x1:x2] = fill_value
    return masked
