"""Cascading decision tree with soft and hard routing, plus a flat baseline."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from .heads import CalibratedNodeHead, concat_lookahead
from .nms import PredictedEvent, temporal_nms
from .schema import NodeSpec, TreeSpec

NodeProbs = dict[str, dict[str, np.ndarray]]

DEFAULT_NEGATIVE_LABELS = frozenset({"none", "negative", "background", "no", "false"})


class CascadeTree:
    """One calibrated head per node, combined along the tree at inference time.

    Prediction inputs are either a single time-ordered ``(N, D)`` matrix for one
    video, in which case each node's lookahead is applied automatically, or a dict
    of ready-made per-node matrices that are used as given.

    Nodes without a trained head are omitted from predictions together with their
    descendants, so a tree can be used while deeper branches are still unlabeled.
    """

    def __init__(self, spec: TreeSpec) -> None:
        self.spec = spec
        self.heads: dict[str, CalibratedNodeHead] = {}

    def fit(self, node_datasets: Mapping[str, tuple[np.ndarray, list[str]]]) -> CascadeTree:
        """Train a head for each given node, keeping existing heads of other nodes.

        Features are used as given: rows for a node with ``lookahead_windows = k > 0``
        must already be ``concat_lookahead`` output of width ``D * (k + 1)``, because
        labeled rows are generally not consecutive windows. If any node fails to
        train, no head is replaced.
        """
        trained: dict[str, CalibratedNodeHead] = {}
        for node_id, (X, y) in node_datasets.items():
            if node_id not in self.spec.nodes:
                raise ValueError(f"Unknown node {node_id!r} in node_datasets.")
            unknown = sorted({str(label) for label in y} - set(self.spec.nodes[node_id].classes))
            if unknown:
                raise ValueError(f"Node {node_id!r}: labels {unknown} are not in classes.")
            try:
                trained[node_id] = CalibratedNodeHead().fit(X, y)
            except ValueError as exc:
                raise ValueError(f"Node {node_id!r}: {exc}") from exc
        self.heads.update(trained)
        return self

    def predict_soft(
        self,
        X_by_node: Mapping[str, np.ndarray] | np.ndarray,
        video_id: str = "v0",
        window_times: list[float] | None = None,
    ) -> NodeProbs:
        """Return joint path probabilities ``joint(parent, trigger) * p_child``.

        ``video_id`` does not affect the result, and ``window_times`` is only checked
        for length; both mirror ``extract_events``, which consumes them.
        """
        local = self._local_probs(X_by_node)
        if window_times is not None:
            _check_window_times(local, window_times)
        joint: NodeProbs = {}
        for node_id, probs in local.items():
            node = self.spec.nodes[node_id]
            if node.parent is None:
                joint[node_id] = probs
            else:
                reach = joint[node.parent][node.parent_trigger]
                joint[node_id] = {cls: reach * p for cls, p in probs.items()}
        return joint

    def predict_hard(self, X_by_node: Mapping[str, np.ndarray] | np.ndarray) -> NodeProbs:
        """Return each node's own probabilities, zeroed wherever its gate is closed.

        A gate is open where the parent is itself reached and its trigger probability
        is at least ``parent.threshold``.
        """
        routed: NodeProbs = {}
        reached: dict[str, np.ndarray] = {}
        for node_id, probs in self._local_probs(X_by_node).items():
            node = self.spec.nodes[node_id]
            if node.parent is None:
                reached[node_id] = np.ones(_num_windows(probs), dtype=bool)
            else:
                trigger = routed[node.parent][node.parent_trigger]
                # Tracked explicitly so a zero threshold cannot reopen a closed branch.
                reached[node_id] = reached[node.parent] & (
                    trigger >= self.spec.nodes[node.parent].threshold
                )
            routed[node_id] = {c: np.where(reached[node_id], p, 0.0) for c, p in probs.items()}
        return routed

    def extract_events(
        self,
        probs: NodeProbs,
        video_id: str,
        window_times: list[float],
        nms_tolerance_s: float = 1.0,
        target_nodes: list[str] | None = None,
        negative_labels: Collection[str] = DEFAULT_NEGATIVE_LABELS,
    ) -> list[PredictedEvent]:
        """Emit NMS-deduplicated events scoring strictly above their node's threshold.

        ``negative_labels`` (matched case-insensitively) never produce events.
        ``target_nodes`` defaults to every node in ``probs``.
        """
        _check_window_times(probs, window_times)
        node_ids = list(probs) if target_nodes is None else target_nodes
        missing = sorted(set(node_ids) - set(probs))
        if missing:
            raise ValueError(f"target_nodes {missing} have no probabilities.")
        negatives = {label.lower() for label in negative_labels}

        events = [
            PredictedEvent(
                video_id=video_id,
                node_id=node_id,
                label=cls,
                time_s=float(window_times[t]),
                score=float(p[t]),
                window_idx=int(t),
            )
            for node_id in node_ids
            for cls, p in probs[node_id].items()
            if cls.lower() not in negatives
            for t in np.flatnonzero(p > self.spec.nodes[node_id].threshold)
        ]
        return temporal_nms(events, tolerance_s=nms_tolerance_s)

    def _local_probs(self, X_by_node: Mapping[str, np.ndarray] | np.ndarray) -> NodeProbs:
        """Run every reachable trained head, parents first, without any routing."""
        if self.spec.root_id not in self.heads:
            raise RuntimeError(f"Root node {self.spec.root_id!r} is not fitted; call fit() first.")
        local: NodeProbs = {}
        for node in self.spec.topological_order():
            if node.id not in self.heads or (node.parent is not None and node.parent not in local):
                continue
            features = _node_features(X_by_node, node)
            try:
                probs = self.heads[node.id].predict_proba(features)
            except ValueError as exc:
                raise ValueError(f"Node {node.id!r}: {exc}") from exc
            # Classes with no training examples yet get zero probability.
            absent = np.zeros(len(features))
            local[node.id] = {cls: probs.get(cls, absent) for cls in node.classes}
        if len({_num_windows(p) for p in local.values()}) > 1:
            raise ValueError("All nodes must have the same number of windows.")
        return local


class FlatBaselineClassifier:
    """Baseline A: a single multiclass head that predicts leaf labels directly."""

    def __init__(self) -> None:
        self.head = CalibratedNodeHead()

    def fit(self, X: np.ndarray, y: list[str]) -> FlatBaselineClassifier:
        """Train on ``(N, D)`` features and one leaf label per row."""
        self.head.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return a ``(N,)`` probability array per leaf label."""
        return self.head.predict_proba(X)

    def predict(self, X: np.ndarray) -> list[str]:
        """Return the most probable leaf label for each row."""
        return self.head.predict(X)


def _node_features(X_by_node: Mapping[str, np.ndarray] | np.ndarray, node: NodeSpec) -> np.ndarray:
    if isinstance(X_by_node, Mapping):
        if node.id not in X_by_node:
            raise ValueError(f"Missing features for fitted node {node.id!r}.")
        return X_by_node[node.id]
    return concat_lookahead(X_by_node, node.lookahead_windows)


def _num_windows(probs: Mapping[str, np.ndarray]) -> int:
    return len(next(iter(probs.values())))


def _check_window_times(probs: NodeProbs, window_times: Sequence[float]) -> None:
    for node_id, node_probs in probs.items():
        if _num_windows(node_probs) != len(window_times):
            raise ValueError(
                f"window_times has {len(window_times)} entries but node {node_id!r} has "
                f"{_num_windows(node_probs)} windows."
            )
