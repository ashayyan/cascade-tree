"""Calibrated per-node classification heads over cached window embeddings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

_MIN_SAMPLES_TO_CALIBRATE = 3
_MAX_CALIBRATION_FOLDS = 5


class CalibratedNodeHead:
    """Balanced logistic regression with Platt scaling when there is enough data.

    Calibration needs at least 3 samples of every class. Below that the head falls
    back to plain logistic regression so few-shot labeling rounds still train.
    """

    def __init__(self) -> None:
        self.estimator_: LogisticRegression | CalibratedClassifierCV | None = None
        self.classes_: list[str] = []
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: Sequence[str]) -> CalibratedNodeHead:
        """Train on ``(N, D)`` features and ``N`` string labels.

        Raises:
            ValueError: If shapes disagree or ``y`` has fewer than 2 distinct classes.
        """
        X = _as_features(X)
        labels = [str(label) for label in y]
        if len(labels) != len(X):
            raise ValueError(f"Got {len(X)} feature rows but {len(labels)} labels.")
        counts = Counter(labels)
        if len(counts) < 2:
            raise ValueError(f"Training needs at least 2 classes, got {sorted(counts)}.")

        estimator = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        rarest = min(counts.values())
        if rarest >= _MIN_SAMPLES_TO_CALIBRATE:
            estimator = CalibratedClassifierCV(
                estimator, method="sigmoid", cv=min(rarest, _MAX_CALIBRATION_FOLDS)
            )
        estimator.fit(X, np.array(labels))

        self.estimator_ = estimator
        self.classes_ = [str(c) for c in estimator.classes_]
        self.n_features_ = X.shape[1]
        return self

    def predict_proba(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return a ``(N,)`` probability array for each class seen in training."""
        if self.estimator_ is None:
            raise RuntimeError("CalibratedNodeHead is not fitted; call fit() first.")
        X = _as_features(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(
                f"Head was trained on {self.n_features_} features but got {X.shape[1]}. "
                "Nodes with lookahead_windows > 0 must be trained on concat_lookahead() features."
            )
        if len(X) == 0:  # scikit-learn rejects empty input.
            return {cls: np.empty(0) for cls in self.classes_}
        proba = self.estimator_.predict_proba(X)
        return {cls: proba[:, i] for i, cls in enumerate(self.classes_)}

    def predict(self, X: np.ndarray) -> list[str]:
        """Return the most probable class for each row."""
        probs = self.predict_proba(X)
        best = np.argmax(np.stack([probs[cls] for cls in self.classes_]), axis=0)
        return [self.classes_[i] for i in best]

    def save(self, path: str | Path) -> None:
        """Serialize the head with joblib."""
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> CalibratedNodeHead:
        """Load a saved head. joblib files can execute code: only load trusted ones."""
        head = joblib.load(path)
        if not isinstance(head, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}.")
        return head


def concat_lookahead(X: np.ndarray, lookahead_windows: int) -> np.ndarray:
    """Concatenate each window with its next ``lookahead_windows`` windows.

    ``X`` must hold the time-ordered ``(N, D)`` windows of a single video. Offsets
    past the end repeat the last window. Returns ``(N, D * (lookahead_windows + 1))``.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D (N, D) array, got shape {X.shape}.")
    if lookahead_windows < 0:
        raise ValueError(f"lookahead_windows must be >= 0, got {lookahead_windows}.")
    n, dim = X.shape
    offsets = np.arange(lookahead_windows + 1)
    idx = np.minimum(np.arange(n)[:, None] + offsets, n - 1)
    return X[idx].reshape(n, dim * len(offsets))


def _as_features(X: np.ndarray) -> np.ndarray:
    # Cached embeddings are float16, which is too coarse for the solver.
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) features, got shape {X.shape}.")
    return X
