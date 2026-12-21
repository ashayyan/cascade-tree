"""Sliding-window video slicing and frame sampling utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    """Specification for a single temporal window within a video."""

    window_idx: int
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        """Duration of the window in seconds."""
        return self.end_s - self.start_s


def _validate_positive_finite(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}.")
    return fval


def compute_windows(
    duration_s: float,
    window_s: float = 2.0,
    stride_s: float = 0.5,
) -> list[WindowSpec]:
    """Compute overlapping temporal windows covering ``[0, duration_s]``.

    Args:
        duration_s: Total video duration in seconds (must be finite and > 0).
        window_s: Length of each window in seconds (must be finite and > 0).
        stride_s: Step size between consecutive window starts in seconds
            (must be finite and > 0).

    Returns:
        Ordered list of ``WindowSpec`` entries covering the full video without
        zero-length or duplicate trailing windows.

    Raises:
        ValueError: If any parameter is non-finite or non-positive.
    """
    dur = _validate_positive_finite(duration_s, "duration_s")
    win = _validate_positive_finite(window_s, "window_s")
    stride = _validate_positive_finite(stride_s, "stride_s")

    if dur <= win:
        return [WindowSpec(window_idx=0, start_s=0.0, end_s=dur)]

    eps = 1e-12 * dur
    windows: list[WindowSpec] = []
    idx = 0
    while True:
        start = idx * stride
        if start >= dur - eps:
            break
        raw_end = start + win
        hits_end = raw_end >= dur - eps
        end = dur if hits_end else raw_end
        windows.append(WindowSpec(window_idx=idx, start_s=float(start), end_s=float(end)))
        if hits_end:
            break
        idx += 1

    return windows


def _frame_to_rgb(cv2: object, frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)  # type: ignore[attr-defined]
    elif frame.ndim == 3 and frame.shape[2] == 4:
        rgb = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2RGB)  # type: ignore[attr-defined]
    elif frame.ndim == 3 and frame.shape[2] == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # type: ignore[attr-defined]
    else:
        raise RuntimeError(f"Unsupported decoded frame shape: {frame.shape}")
    return np.asarray(rgb, dtype=np.uint8)


def extract_window_frames(
    video_path: str | Path,
    window: WindowSpec,
    num_frames: int = 8,
) -> np.ndarray:
    """Sample ``num_frames`` RGB uint8 frames evenly across ``[window.start_s, window.end_s]``.

    Args:
        video_path: Path to the source video file.
        window: ``WindowSpec`` defining the time interval to sample.
        num_frames: Number of frames to extract (must be >= 1).

    Returns:
        NumPy array of shape ``(num_frames, H, W, 3)`` with dtype ``uint8`` in RGB order.

    Raises:
        ValueError: If ``num_frames < 1`` or ``window`` bounds are invalid.
        FileNotFoundError: If ``video_path`` cannot be opened because it does not exist.
        RuntimeError: If OpenCV (``cv2``) is unavailable, the video cannot be opened,
            or no frames can be decoded for the requested window.
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError(f"num_frames must be an integer >= 1, got {num_frames!r}.")
    if window.start_s < 0.0 or window.end_s <= window.start_s:
        raise ValueError(
            f"Invalid window bounds: start_s={window.start_s!r}, end_s={window.end_s!r}."
        )

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required to extract video frames. "
            "Install opencv-python-headless or cascadetree[vision]."
        ) from exc

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            if not path.exists():
                raise FileNotFoundError(f"Video file not found: {path}")
            raise RuntimeError(f"Failed to open video: {path}")

        if num_frames == 1:
            timestamps = [0.5 * (window.start_s + window.end_s)]
        else:
            timestamps = [
                float(t)
                for t in np.linspace(window.start_s, window.end_s, num_frames, endpoint=True)
            ]

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        decoded: list[np.ndarray | None] = []
        last_rgb: np.ndarray | None = None
        first_rgb: np.ndarray | None = None

        for t in timestamps:
            if fps > 0.0:
                frame_idx = int(round(t * fps))
                if frame_count > 0:
                    frame_idx = max(0, min(frame_count - 1, frame_idx))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            else:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)

            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = _frame_to_rgb(cv2, bgr)
                last_rgb = rgb
                if first_rgb is None:
                    first_rgb = rgb
                decoded.append(rgb)
            elif last_rgb is not None:
                decoded.append(last_rgb.copy())
            else:
                decoded.append(None)

        if first_rgb is None:
            raise RuntimeError(
                f"Failed to decode any frames from {path} for window "
                f"[{window.start_s:.3f}, {window.end_s:.3f}]."
            )

        frames = [first_rgb.copy() if f is None else f for f in decoded]
        return np.stack(frames, axis=0).astype(np.uint8, copy=False)
    finally:
        cap.release()
