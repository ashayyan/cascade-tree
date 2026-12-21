"""Local feature store: SQLite metadata plus float16 NumPy memmap embeddings."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import warnings
from bisect import bisect_right
from itertools import groupby
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    path TEXT,
    duration_s REAL,
    fps REAL
);
CREATE TABLE IF NOT EXISTS windows (
    window_id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT,
    window_idx INTEGER,
    start_s REAL,
    end_s REAL,
    backbone TEXT,
    memmap_file TEXT,
    row_idx INTEGER,
    UNIQUE(video_id, window_idx, backbone)
);
CREATE TABLE IF NOT EXISTS labels (
    video_id TEXT,
    window_idx INTEGER,
    node_id TEXT,
    label TEXT,
    source TEXT DEFAULT 'manual',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(video_id, window_idx, node_id)
);
"""

_MAX_NAME_LEN = 80
# Single underscores only: "__" separates the two filename components.
_SAFE_NAME = re.compile(r"[A-Za-z0-9.\-]+(?:_[A-Za-z0-9.\-]+)*")


def _safe_component(name: str) -> str:
    """Return ``name`` if filename-safe, else a sanitized form with a hash suffix.

    The hash keeps distinct names distinct after sanitizing (``a/b`` vs ``a_b``).
    """
    if len(name) <= _MAX_NAME_LEN and _SAFE_NAME.fullmatch(name):
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9.\-]+", "_", name)[:_MAX_NAME_LEN].strip("_.")
    return f"{slug}-{digest}"


class FeatureStore:
    """Cache of per-window embeddings and labels under a single directory.

    Metadata lives in ``index.sqlite``. Each ``(video_id, backbone)`` pair has one
    ``<video_id>__<backbone>.npy`` file of shape ``(n_windows, dim)``.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.root_dir / "index.sqlite")
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

    def __enter__(self) -> FeatureStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection. Safe to call more than once."""
        self._conn.close()

    def register_video(self, video_id: str, path: str, duration_s: float, fps: float) -> None:
        """Insert or update a video's metadata."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO videos (video_id, path, duration_s, fps) VALUES (?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    path = excluded.path, duration_s = excluded.duration_s, fps = excluded.fps
                """,
                (video_id, str(path), float(duration_s), float(fps)),
            )

    def save_embeddings(
        self,
        video_id: str,
        backbone: str,
        windows: list[tuple[int, float, float]],
        embeddings: np.ndarray,
    ) -> Path:
        """Store all embeddings for one ``(video_id, backbone)`` pair as float16.

        Replaces anything previously saved for the pair, including windows that are
        absent from ``windows``.

        Args:
            video_id: Video identifier.
            backbone: Encoder identifier.
            windows: ``(window_idx, start_s, end_s)`` for each embedding row.
            embeddings: Array of shape ``(len(windows), dim)``.

        Returns:
            Path of the written ``.npy`` file.

        Raises:
            ValueError: If shapes disagree, window indices repeat, or finite values
                overflow float16.
        """
        embeddings = np.asarray(embeddings)
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D, got shape {embeddings.shape}.")
        if len(windows) != embeddings.shape[0]:
            raise ValueError(
                f"Got {len(windows)} windows but {embeddings.shape[0]} embedding rows."
            )
        window_idxs = {int(idx) for idx, _, _ in windows}
        if len(window_idxs) != len(windows):
            raise ValueError("windows contains duplicate window_idx values.")

        with np.errstate(over="ignore"):
            half = embeddings.astype(np.float16)
        if np.any(np.isinf(half) & np.isfinite(embeddings)):
            raise ValueError("embeddings contain values outside the float16 range.")

        path = self._embedding_path(video_id, backbone)
        rows = [
            (video_id, int(idx), float(start_s), float(end_s), backbone, path.name, row_idx)
            for row_idx, (idx, start_s, end_s) in enumerate(windows)
        ]
        tmp_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
        try:
            with open(tmp_path, "wb") as fh:
                np.save(fh, half)
            with self._conn:
                stale = [
                    (video_id, backbone, w["window_idx"])
                    for w in self.list_windows(video_id, backbone)
                    if w["window_idx"] not in window_idxs
                ]
                self._conn.executemany(
                    "DELETE FROM windows WHERE video_id = ? AND backbone = ? AND window_idx = ?",
                    stale,
                )
                self._conn.executemany(
                    """
                    INSERT INTO windows
                        (video_id, window_idx, start_s, end_s, backbone, memmap_file, row_idx)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(video_id, window_idx, backbone) DO UPDATE SET
                        start_s = excluded.start_s,
                        end_s = excluded.end_s,
                        memmap_file = excluded.memmap_file,
                        row_idx = excluded.row_idx
                    """,
                    rows,
                )
                # Last step before commit, so a failed swap rolls the metadata back.
                os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return path

    def load_embeddings(self, video_id: str, backbone: str, mmap: bool = True) -> np.ndarray:
        """Load the float16 embeddings of a pair, as a read-only memmap by default.

        Rows are in saved order; use ``row_idx`` from :meth:`list_windows` to index them.

        Raises:
            FileNotFoundError: If nothing has been saved for the pair.
        """
        path = self._embedding_path(video_id, backbone)
        if not path.is_file():
            raise FileNotFoundError(
                f"No embeddings for video {video_id!r} with backbone {backbone!r} at {path}."
            )
        return np.load(path, mmap_mode="r" if mmap else None)

    def list_windows(self, video_id: str, backbone: str | None = None) -> list[dict[str, Any]]:
        """Return a video's windows ordered by ``window_idx``, then ``backbone``."""
        query = (
            "SELECT video_id, window_idx, start_s, end_s, backbone, row_idx "
            "FROM windows WHERE video_id = ?"
        )
        params = [video_id]
        if backbone is not None:
            query += " AND backbone = ?"
            params.append(backbone)
        query += " ORDER BY window_idx, backbone"
        return [dict(row) for row in self._conn.execute(query, params)]

    def save_label(
        self,
        video_id: str,
        window_idx: int,
        node_id: str,
        label: str,
        source: str = "manual",
    ) -> None:
        """Set a window's label for a node, replacing any existing one and its timestamp."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO labels (video_id, window_idx, node_id, label, source)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(video_id, window_idx, node_id) DO UPDATE SET
                    label = excluded.label,
                    source = excluded.source,
                    created_at = CURRENT_TIMESTAMP
                """,
                (video_id, int(window_idx), node_id, label, source),
            )

    def get_labels(self, node_id: str, video_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Return a node's labels ordered by ``video_id``, then ``window_idx``.

        ``video_ids=None`` means every video; an empty list matches nothing.
        """
        query = (
            "SELECT video_id, window_idx, node_id, label, source, created_at "
            "FROM labels WHERE node_id = ?"
        )
        params = [node_id]
        if video_ids is not None:
            query += f" AND video_id IN ({', '.join('?' * len(video_ids))})"
            params.extend(video_ids)
        query += " ORDER BY video_id, window_idx"
        return [dict(row) for row in self._conn.execute(query, params)]

    def build_node_dataset(
        self,
        node_id: str,
        backbone: str,
        video_ids: list[str] | None = None,
        lookahead: int = 0,
    ) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
        """Assemble the training matrix for one node from its labeled windows.

        Each row concatenates the embeddings of windows ``t, t+1, ..., t+lookahead``
        from the same video. A window that does not exist, whether past the end of the
        video or missing in the middle, is replaced by the closest earlier window.

        Labels whose window has no embedding for ``backbone`` are skipped with a warning.

        Returns:
            ``(X, labels, metadata)``: a float32 array of shape
            ``(n, dim * (lookahead + 1))``, or ``(0, 0)`` when there are no samples; the
            label strings; and one dict per row with the :meth:`list_windows` fields plus
            ``node_id`` and ``source``.

        Raises:
            ValueError: If ``lookahead`` is negative.
        """
        if lookahead < 0:
            raise ValueError(f"lookahead must be >= 0, got {lookahead}.")

        blocks: list[np.ndarray] = []
        labels: list[str] = []
        metadata: list[dict[str, Any]] = []
        skipped = 0

        node_labels = self.get_labels(node_id, video_ids)
        for video_id, group in groupby(node_labels, key=lambda row: row["video_id"]):
            windows = self.list_windows(video_id, backbone)
            window_idxs = [w["window_idx"] for w in windows]
            by_idx = dict(zip(window_idxs, windows))

            row_idxs: list[list[int]] = []
            for item in group:
                t = item["window_idx"]
                if t not in by_idx:
                    skipped += 1
                    continue
                row_idxs.append(
                    [
                        windows[bisect_right(window_idxs, t + offset) - 1]["row_idx"]
                        for offset in range(lookahead + 1)
                    ]
                )
                labels.append(item["label"])
                metadata.append({**by_idx[t], "node_id": node_id, "source": item["source"]})

            if row_idxs:
                gathered = np.asarray(self.load_embeddings(video_id, backbone)[row_idxs])
                blocks.append(gathered.reshape(len(row_idxs), -1).astype(np.float32))

        if skipped:
            warnings.warn(
                f"Skipped {skipped} label(s) for node {node_id!r} without "
                f"{backbone!r} embeddings.",
                stacklevel=2,
            )
        X = np.concatenate(blocks) if blocks else np.empty((0, 0), dtype=np.float32)
        return X, labels, metadata

    def _embedding_path(self, video_id: str, backbone: str) -> Path:
        name = f"{_safe_component(video_id)}__{_safe_component(backbone)}.npy"
        return self.root_dir / name
