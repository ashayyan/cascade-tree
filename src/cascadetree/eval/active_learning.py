"""Uncertainty scoring and deterministic active-learning curve simulation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

UncertaintyStrategy = Literal["margin", "entropy", "least_confidence"]
ActiveLearningStrategy = Literal["margin", "entropy", "least_confidence", "random"]

_VALID_UNCERTAINTY = {"margin", "entropy", "least_confidence"}
_VALID_AL = _VALID_UNCERTAINTY | {"random"}


@dataclass
class ActiveLearningPoint:
    """Evaluation snapshot at a specific labeling budget."""

    budget: int
    strategy: str
    macro_f1: float
    stage1_recall: float

    def to_dict(self) -> dict[str, int | str | float]:
        return {
            "budget": int(self.budget),
            "strategy": self.strategy,
            "macro_f1": float(self.macro_f1),
            "stage1_recall": float(self.stage1_recall),
        }


def compute_uncertainty(
    probs: np.ndarray,
    strategy: UncertaintyStrategy = "margin",
) -> np.ndarray:
    """Score per-sample uncertainty over shape ``(N, C)``; higher means more uncertain."""
    if strategy not in _VALID_UNCERTAINTY:
        raise ValueError(
            f"Unknown uncertainty strategy {strategy!r}; "
            f"expected one of {sorted(_VALID_UNCERTAINTY)}"
        )

    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability array of shape (N, C), got shape {arr.shape}")
    n_samples, n_classes = arr.shape
    if n_classes < 1:
        raise ValueError(f"Expected at least 1 class column, got shape {arr.shape}")
    if n_samples == 0:
        return np.empty((0,), dtype=np.float64)

    if strategy == "least_confidence":
        scores = 1.0 - np.max(arr, axis=1)
        return np.maximum(0.0, scores)

    if strategy == "margin":
        if n_classes == 1:
            return np.maximum(0.0, 1.0 - arr[:, 0])
        sorted_p = np.sort(arr, axis=1)
        scores = 1.0 - (sorted_p[:, -1] - sorted_p[:, -2])
        return np.maximum(0.0, scores)

    # strategy == "entropy": normalized Shannon entropy
    if n_classes == 1:
        return np.zeros((n_samples,), dtype=np.float64)
    safe_p = np.where(arr > 0.0, arr, 1.0)
    log_p = np.where(arr > 0.0, np.log(safe_p), 0.0)
    entropy = -np.sum(arr * log_p, axis=1) / np.log(float(n_classes))
    return np.maximum(0.0, entropy)


def rank_by_uncertainty(
    window_ids: Sequence[str],
    probs: np.ndarray,
    strategy: str = "margin",
    k: int | None = None,
) -> list[str]:
    """Return window IDs ordered from most to least uncertain (deterministic ties)."""
    arr = np.asarray(probs, dtype=np.float64)
    if len(window_ids) != arr.shape[0]:
        raise ValueError(
            f"window_ids length ({len(window_ids)}) does not match probs rows ({arr.shape[0]})"
        )
    if k is not None and k < 0:
        raise ValueError(f"k must be non-negative or None, got {k}")

    scores = compute_uncertainty(arr, strategy=strategy)  # type: ignore[arg-type]
    order = np.argsort(-scores, kind="mergesort")
    ranked = [window_ids[int(idx)] for idx in order]
    if k is not None:
        return ranked[:k]
    return ranked


def simulate_active_learning_curve(
    pool_ids: list[str],
    train_and_eval_fn: Callable[[list[str]], tuple[float, float, np.ndarray]],
    budgets: Sequence[int] = (50, 150, 500),
    strategy: ActiveLearningStrategy = "margin",
    initial_seed_size: int = 20,
    seed: int = 42,
) -> list[ActiveLearningPoint]:
    """Deterministically simulate active learning across increasing labeling budgets."""
    if strategy not in _VALID_AL:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected one of {sorted(_VALID_AL)}"
        )
    if not pool_ids:
        raise ValueError("pool_ids must be non-empty")
    if len(set(pool_ids)) != len(pool_ids):
        raise ValueError("pool_ids must contain unique IDs")
    if initial_seed_size < 1:
        raise ValueError(f"initial_seed_size must be >= 1, got {initial_seed_size}")
    if not budgets:
        raise ValueError("budgets must be non-empty")
    if len(set(budgets)) != len(budgets):
        raise ValueError("budgets must contain unique values")

    sorted_budgets = sorted(int(b) for b in budgets)
    if sorted_budgets[0] < 1 or sorted_budgets[-1] > len(pool_ids):
        raise ValueError(
            f"All budgets must be in [1, {len(pool_ids)}], got {sorted_budgets}"
        )

    effective_seed = min(initial_seed_size, sorted_budgets[0])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pool_ids))

    labeled_ids = [pool_ids[int(i)] for i in perm[:effective_seed]]
    labeled_set = set(labeled_ids)
    random_queue = [pool_ids[int(i)] for i in perm[effective_seed:]]
    random_cursor = 0

    last_pool_probs: np.ndarray | None = None
    if strategy != "random" and len(labeled_ids) < sorted_budgets[0]:
        _, _, last_pool_probs = train_and_eval_fn(list(labeled_ids))

    points: list[ActiveLearningPoint] = []
    for budget in sorted_budgets:
        if budget > len(labeled_ids):
            need = budget - len(labeled_ids)
            if strategy == "random":
                selected = random_queue[random_cursor : random_cursor + need]
                random_cursor += need
            else:
                if last_pool_probs is None:
                    raise RuntimeError("Missing pool probabilities for uncertainty selection")
                probs_arr = np.asarray(last_pool_probs, dtype=np.float64)
                if probs_arr.shape[0] != len(pool_ids):
                    raise ValueError(
                        f"train_and_eval_fn returned {probs_arr.shape[0]} probability rows, "
                        f"expected {len(pool_ids)}"
                    )
                unlabeled_indices = [
                    idx for idx, wid in enumerate(pool_ids) if wid not in labeled_set
                ]
                unlabeled_ids = [pool_ids[idx] for idx in unlabeled_indices]
                unlabeled_probs = probs_arr[unlabeled_indices]
                selected = rank_by_uncertainty(
                    unlabeled_ids,
                    unlabeled_probs,
                    strategy=strategy,
                    k=need,
                )
            labeled_ids.extend(selected)
            labeled_set.update(selected)

        macro_f1, stage1_recall, last_pool_probs = train_and_eval_fn(list(labeled_ids))
        points.append(
            ActiveLearningPoint(
                budget=budget,
                strategy=strategy,
                macro_f1=float(macro_f1),
                stage1_recall=float(stage1_recall),
            )
        )

    return points
