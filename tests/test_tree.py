import copy

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from cascadetree.tree import (
    CalibratedNodeHead,
    CascadeTree,
    FlatBaselineClassifier,
    NodeSpec,
    PredictedEvent,
    TreeSpec,
    concat_lookahead,
    load_tree_spec,
    temporal_nms,
    tree_spec_from_dict,
)

TREE_YAML = """
name: football_on_ball
version: 1.0
backbone: siglip2-base
window_s: 2.0
stride_s: 0.5
nodes:
  - id: length
    type: multiclass
    parent: action
    parent_trigger: pass
    classes: [short, long]
    threshold: 0.2
    lookahead_windows: 2
  - id: root
    type: binary
    classes: ["none", "event"]
    threshold: 0.4
    description: Is there an on-ball action?
  - id: action
    type: multiclass
    parent: root
    parent_trigger: event
    classes: [pass, shot, drive]
    threshold: 0.3
"""


def _tree_dict():
    """Three-level tree: root -> action -> length (declared out of order)."""
    return {
        "name": "t",
        "version": "1",
        "backbone": "fake",
        "window_s": 2.0,
        "stride_s": 0.5,
        "nodes": {
            "length": {
                "type": "multiclass",
                "classes": ["short", "long"],
                "parent": "action",
                "parent_trigger": "pass",
                "threshold": 0.2,
            },
            "root": {"type": "binary", "classes": ["none", "event"], "threshold": 0.4},
            "action": {
                "type": "multiclass",
                "classes": ["pass", "shot"],
                "parent": "root",
                "parent_trigger": "event",
                "threshold": 0.3,
            },
        },
    }


class FakeHead:
    """Returns fixed probabilities and records the features it was given."""

    def __init__(self, **probs):
        self.probs = {cls: np.asarray(p, dtype=float) for cls, p in probs.items()}
        self.seen = None

    def predict_proba(self, X):
        self.seen = X
        return self.probs


ROOT_P = [0.9, 0.4, 0.3, 0.8]
PASS_P = [0.7, 0.9, 0.9, 0.2]
SHORT_P = [0.6, 0.5, 0.8, 0.9]


def _fake_tree(data=None):
    tree = CascadeTree(tree_spec_from_dict(data or _tree_dict()))
    tree.heads = {
        "root": FakeHead(event=ROOT_P, none=1 - np.array(ROOT_P)),
        "action": FakeHead(**{"pass": PASS_P, "shot": 1 - np.array(PASS_P)}),
        "length": FakeHead(short=SHORT_P, long=1 - np.array(SHORT_P)),
    }
    return tree


def _blobs(labels, per_class, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i, label in enumerate(labels):
        center = np.zeros(dim)
        center[i] = 4.0
        X.append(center + rng.normal(scale=0.4, size=(per_class, dim)))
        y += [label] * per_class
    return np.vstack(X), y


# --- schema ---------------------------------------------------------------


def test_load_tree_spec_from_yaml(tmp_path):
    path = tmp_path / "tree.yaml"
    path.write_text(TREE_YAML)
    spec = load_tree_spec(path)
    assert load_tree_spec(str(path)) == spec
    assert (spec.name, spec.version, spec.backbone) == ("football_on_ball", "1.0", "siglip2-base")
    assert (spec.window_s, spec.stride_s, spec.root_id) == (2.0, 0.5, "root")
    assert spec.nodes["length"] == NodeSpec(
        id="length",
        type="multiclass",
        classes=["short", "long"],
        parent="action",
        parent_trigger="pass",
        threshold=0.2,
        lookahead_windows=2,
    )


def test_topological_order_and_path_to_root():
    spec = tree_spec_from_dict(_tree_dict())
    assert [n.id for n in spec.topological_order()] == ["root", "action", "length"]
    assert [n.id for n in spec.path_to_root("length")] == ["length", "action", "root"]
    assert [n.id for n in spec.path_to_root("root")] == ["root"]
    with pytest.raises(ValueError, match="Unknown node"):
        spec.path_to_root("nope")


def test_from_dict_does_not_mutate_input():
    data = _tree_dict()
    before = copy.deepcopy(data)
    tree_spec_from_dict(data)
    assert data == before


def test_cycle_detached_from_root_raises():
    data = _tree_dict()
    data["nodes"]["action"].update(parent="length", parent_trigger="short")
    with pytest.raises(ValueError, match="[Cc]ycle"):
        tree_spec_from_dict(data)


def test_cycle_without_any_root_raises():
    data = _tree_dict()
    data["nodes"]["root"].update(parent="length", parent_trigger="short")
    with pytest.raises(ValueError, match="[Cc]ycle"):
        tree_spec_from_dict(data)


def _edit(node, **changes):
    return lambda d: d["nodes"][node].update(changes)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_edit("action", parent="ghost"), "unknown parent"),
        (_edit("action", parent_trigger="nope"), "parent_trigger"),
        (_edit("action", parent_trigger=None), "parent_trigger"),
        (_edit("action", parent=None, parent_trigger=None), "exactly one root"),
        (_edit("root", parent_trigger="event"), "parent_trigger"),
        (_edit("root", classes=["a", "b", "c"]), "binary"),
        (_edit("action", classes=["pass", "pass"]), "duplicate"),
        (_edit("root", classes=[False, True]), "quote"),
        (_edit("root", type="regression"), "type"),
        (_edit("root", threshold=1.5), "threshold"),
        (_edit("root", lookahead_windows=-1), "lookahead_windows"),
        (_edit("root", treshold=0.1), "treshold"),
        (_edit("root", id="other"), "does not match"),
        (lambda d: d.update(root_id="action"), "root_id"),
        (lambda d: d.update(nodes={}), "nodes"),
        (lambda d: d.update(stride_s=0), "stride_s"),
        (lambda d: d.pop("backbone"), "backbone"),
    ],
)
def test_invalid_specs_raise(mutate, message):
    data = _tree_dict()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        tree_spec_from_dict(data)


def test_duplicate_node_ids_in_list_raise():
    data = _tree_dict()
    data["nodes"] = [{"id": k, **v} for k, v in data["nodes"].items()]
    assert tree_spec_from_dict(data).root_id == "root"
    data["nodes"].append(dict(data["nodes"][0]))
    with pytest.raises(ValueError, match="Duplicate node id"):
        tree_spec_from_dict(data)


def test_directly_constructed_spec_is_validated():
    node = NodeSpec("a", "binary", ["none", "x"])
    with pytest.raises(ValueError, match="root_id"):
        TreeSpec("t", "1", "b", 2.0, 0.5, {"a": node}, root_id="b")


# --- heads ----------------------------------------------------------------


def test_concat_lookahead_shape_and_boundary_clamping():
    X = np.array([[0, 1], [10, 11], [20, 21]], dtype=np.float16)
    out = concat_lookahead(X, 2)
    assert out.shape == (3, 6)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(
        out,
        [[0, 1, 10, 11, 20, 21], [10, 11, 20, 21, 20, 21], [20, 21, 20, 21, 20, 21]],
    )


def test_concat_lookahead_edge_cases():
    X = np.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(concat_lookahead(X, 0), X)
    assert concat_lookahead(X[:1], 3).shape == (1, 8)
    assert concat_lookahead(np.empty((0, 4)), 2).shape == (0, 12)
    with pytest.raises(ValueError):
        concat_lookahead(X, -1)
    with pytest.raises(ValueError):
        concat_lookahead(np.arange(3.0), 1)


@pytest.mark.parametrize("labels", [["none", "event"], ["pass", "shot", "drive"]])
@pytest.mark.parametrize(
    ("per_class", "estimator_type"),
    [
        (1, LogisticRegression),
        (2, LogisticRegression),
        (3, CalibratedClassifierCV),
        (30, CalibratedClassifierCV),
    ],
)
def test_head_fit_predict_normal_and_few_shot(labels, per_class, estimator_type):
    X, y = _blobs(labels, per_class)
    head = CalibratedNodeHead()
    assert head.fit(X, y) is head
    assert isinstance(head.estimator_, estimator_type)

    probs = head.predict_proba(X.astype(np.float16))
    assert set(probs) == set(labels)
    assert all(p.shape == (len(y),) for p in probs.values())
    np.testing.assert_allclose(sum(probs.values()), 1.0, atol=1e-6)
    if per_class != 3:  # Platt scaling on 3 folds of 1 sample may flip labels.
        assert head.predict(X) == y


def test_head_calibration_follows_the_rarest_class():
    X, y = _blobs(["a", "b"], 20)
    head = CalibratedNodeHead().fit(X[:22], y[:22])  # 20 "a", 2 "b"
    assert isinstance(head.estimator_, LogisticRegression)


def test_head_save_load_roundtrip(tmp_path):
    X, y = _blobs(["a", "b"], 10)
    head = CalibratedNodeHead().fit(X, y)
    path = tmp_path / "head.joblib"
    head.save(path)
    loaded = CalibratedNodeHead.load(path)
    for cls, p in head.predict_proba(X).items():
        np.testing.assert_array_equal(loaded.predict_proba(X)[cls], p)


def test_head_input_errors():
    X, y = _blobs(["a", "b"], 5)
    with pytest.raises(RuntimeError, match="not fitted"):
        CalibratedNodeHead().predict_proba(X)
    with pytest.raises(ValueError, match="at least 2 classes"):
        CalibratedNodeHead().fit(X[:5], y[:5])
    with pytest.raises(ValueError, match="labels"):
        CalibratedNodeHead().fit(X, y[:-1])
    with pytest.raises(ValueError, match="features"):
        CalibratedNodeHead().fit(X, y).predict_proba(X[:, :3])


def test_head_predicts_on_zero_windows():
    X, y = _blobs(["a", "b"], 5)
    head = CalibratedNodeHead().fit(X, y)
    assert {c: p.shape for c, p in head.predict_proba(X[:0]).items()} == {"a": (0,), "b": (0,)}
    assert head.predict(X[:0]) == []


# --- cascade --------------------------------------------------------------


def test_predict_soft_multiplies_along_three_levels():
    joint = _fake_tree().predict_soft(np.zeros((4, 2)))
    root, pas, short = map(np.array, (ROOT_P, PASS_P, SHORT_P))
    np.testing.assert_allclose(joint["root"]["event"], root)
    np.testing.assert_allclose(joint["root"]["none"], 1 - root)
    np.testing.assert_allclose(joint["action"]["pass"], root * pas)
    np.testing.assert_allclose(joint["action"]["shot"], root * (1 - pas))
    np.testing.assert_allclose(joint["length"]["short"], root * pas * short)
    np.testing.assert_allclose(joint["length"]["long"], root * pas * (1 - short))


def test_predict_hard_gates_on_parent_threshold():
    # root threshold 0.4 -> open at t=0, 1 (exactly equal), 3; action threshold 0.3 on "pass".
    probs = _fake_tree().predict_hard(np.zeros((4, 2)))
    np.testing.assert_allclose(probs["root"]["event"], ROOT_P)
    np.testing.assert_allclose(probs["action"]["pass"], [0.7, 0.9, 0.0, 0.2])
    np.testing.assert_allclose(probs["action"]["shot"], [0.3, 0.1, 0.0, 0.8])
    # t=2 is closed by the grandparent, t=3 by the parent.
    np.testing.assert_allclose(probs["length"]["short"], [0.6, 0.5, 0.0, 0.0])


def test_predict_hard_closed_gate_propagates_through_zero_threshold():
    data = _tree_dict()
    data["nodes"]["action"]["threshold"] = 0.0
    probs = _fake_tree(data).predict_hard(np.zeros((4, 2)))
    np.testing.assert_allclose(probs["length"]["short"], [0.6, 0.5, 0.0, 0.9])


def test_lookahead_applied_only_for_single_matrix():
    data = _tree_dict()
    data["nodes"]["length"]["lookahead_windows"] = 2
    tree = _fake_tree(data)
    X = np.arange(8.0).reshape(4, 2)
    tree.predict_soft(X)
    np.testing.assert_array_equal(tree.heads["root"].seen, X)
    np.testing.assert_array_equal(tree.heads["length"].seen, concat_lookahead(X, 2))

    by_node = {"root": X, "action": X, "length": np.ones((4, 6))}
    tree.predict_soft(by_node)
    assert tree.heads["length"].seen is by_node["length"]


def _fit_real_tree():
    data = _tree_dict()
    data["nodes"]["action"]["lookahead_windows"] = 1
    X_root, y_root = _blobs(["none", "event"], 12)
    X_act, y_act = _blobs(["pass", "shot"], 12, dim=12, seed=1)
    X_len, y_len = _blobs(["short", "long"], 2, seed=2)
    datasets = {"root": (X_root, y_root), "action": (X_act, y_act), "length": (X_len, y_len)}
    return CascadeTree(tree_spec_from_dict(data)), datasets


def test_cascade_fit_and_predict_end_to_end():
    tree, datasets = _fit_real_tree()
    assert tree.fit(datasets) is tree
    X = np.random.default_rng(3).normal(size=(7, 6)).astype(np.float16)
    soft = tree.predict_soft(X, video_id="v1", window_times=[0.5 * i for i in range(7)])
    hard = tree.predict_hard(X)
    for probs in (soft, hard):
        assert list(probs) == ["root", "action", "length"]
        assert all(p.shape == (7,) for node in probs.values() for p in node.values())
    # Child joint mass equals the trigger mass it was conditioned on.
    np.testing.assert_allclose(sum(soft["action"].values()), soft["root"]["event"], atol=1e-6)
    np.testing.assert_allclose(sum(soft["length"].values()), soft["action"]["pass"], atol=1e-6)


def test_cascade_partial_fit_omits_unfitted_branches():
    tree, datasets = _fit_real_tree()
    X = np.zeros((3, 6))
    with pytest.raises(RuntimeError, match="[Rr]oot"):
        tree.predict_soft(X)
    tree.fit({"root": datasets["root"], "length": datasets["length"]})
    assert list(tree.predict_soft(X)) == ["root"]  # "length" is unreachable without "action"
    tree.fit({"action": datasets["action"]})  # incremental: other heads are kept
    assert list(tree.predict_soft(X)) == ["root", "action", "length"]


def test_class_missing_from_training_gets_zero_probability():
    tree, datasets = _fit_real_tree()
    tree.spec.nodes["action"].classes.append("drive")
    tree.fit(datasets)
    np.testing.assert_array_equal(tree.predict_soft(np.zeros((3, 6)))["action"]["drive"], 0.0)


def test_cascade_input_errors():
    tree, datasets = _fit_real_tree()
    X, y = datasets["root"]
    with pytest.raises(ValueError, match="Unknown node"):
        tree.fit({"ghost": (X, y)})
    with pytest.raises(ValueError, match="not in classes"):
        tree.fit({"root": (X, ["bogus"] * len(y))})
    with pytest.raises(ValueError, match="length"):
        tree.fit({**datasets, "length": (X, ["short"] * len(y))})
    assert tree.heads == {}  # failed fits leave the tree untouched

    tree.fit(datasets)
    with pytest.raises(ValueError, match="window_times"):
        tree.predict_soft(X, window_times=[0.0])
    with pytest.raises(ValueError, match="Missing features"):
        tree.predict_soft({"root": X})
    with pytest.raises(ValueError, match="same number of windows"):
        tree.predict_soft({"root": X, "action": np.zeros((2, 12)), "length": X})
    # "action" trained without its lookahead features must not silently misbehave.
    tree.fit({"action": _blobs(["pass", "shot"], 5)})
    with pytest.raises(ValueError, match="concat_lookahead"):
        tree.predict_soft(X)


# --- events ---------------------------------------------------------------


def test_extract_events_thresholds_negatives_and_nms():
    tree = _fake_tree()
    probs = {
        "root": {"none": np.full(4, 0.99), "event": np.array([0.6, 0.9, 0.4, 0.8])},
        "action": {"pass": np.array([0.0, 0.5, 0.0, 0.0]), "shot": np.zeros(4)},
    }
    times = [0.0, 0.5, 1.0, 5.0]
    events = tree.extract_events(probs, "v1", times)
    assert events == [
        PredictedEvent("v1", "root", "event", 0.5, 0.9, 1),
        PredictedEvent("v1", "action", "pass", 0.5, 0.5, 1),
        PredictedEvent("v1", "root", "event", 5.0, 0.8, 3),
    ]
    assert [e.node_id for e in tree.extract_events(probs, "v1", times, target_nodes=["action"])] == [
        "action"
    ]
    # No suppression at zero tolerance; 0.4 does not exceed the 0.4 threshold.
    raw = tree.extract_events(probs, "v1", times, nms_tolerance_s=0.0, target_nodes=["root"])
    assert [e.window_idx for e in raw] == [0, 1, 3]
    custom = tree.extract_events(
        probs, "v1", times, target_nodes=["root"], negative_labels={"event"}
    )
    assert {e.label for e in custom} == {"none"}


def test_extract_events_input_errors():
    tree = _fake_tree()
    probs = tree.predict_soft(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="window_times"):
        tree.extract_events(probs, "v1", [0.0, 0.5])
    with pytest.raises(ValueError, match="ghost"):
        tree.extract_events(probs, "v1", [0.0, 0.5, 1.0, 1.5], target_nodes=["ghost"])


def _event(time_s, score, label="pass", video="v1", node="action"):
    return PredictedEvent(video, node, label, time_s, score, int(time_s * 2))


def test_temporal_nms_keeps_peak_and_distant_events():
    events = [_event(10.0, 0.72), _event(10.5, 0.91), _event(11.5, 0.65), _event(15.0, 0.88)]
    kept = temporal_nms(events, tolerance_s=1.0)  # 11.5 is exactly 1.0s away -> suppressed
    assert [(e.time_s, e.score) for e in kept] == [(10.5, 0.91), (15.0, 0.88)]
    assert len(temporal_nms([_event(1.0, 0.9), _event(2.1, 0.8)])) == 2


def test_temporal_nms_suppressed_events_do_not_suppress_others():
    kept = temporal_nms([_event(0.0, 0.9), _event(0.8, 0.8), _event(1.6, 0.7)])
    assert [e.time_s for e in kept] == [0.0, 1.6]


def test_temporal_nms_separates_groups_and_sorts():
    events = [
        _event(10.0, 0.5, video="v2"),
        _event(10.0, 0.6, label="shot"),
        _event(10.0, 0.9),
        _event(10.0, 0.7, node="other"),
        _event(3.0, 0.4, label="shot"),
    ]
    kept = temporal_nms(events)
    assert [(e.video_id, e.time_s, e.score) for e in kept] == [
        ("v1", 3.0, 0.4),
        ("v1", 10.0, 0.9),
        ("v1", 10.0, 0.7),
        ("v1", 10.0, 0.6),
        ("v2", 10.0, 0.5),
    ]
    assert temporal_nms([]) == []
    with pytest.raises(ValueError):
        temporal_nms(events, tolerance_s=-1.0)


# --- flat baseline --------------------------------------------------------


@pytest.mark.parametrize("per_class", [2, 15])
def test_flat_baseline_fit_predict(per_class):
    labels = ["none", "pass_short", "pass_long", "shot"]
    X, y = _blobs(labels, per_class)
    flat = FlatBaselineClassifier()
    assert flat.fit(X, y) is flat
    probs = flat.predict_proba(X)
    assert set(probs) == set(labels)
    np.testing.assert_allclose(sum(probs.values()), 1.0, atol=1e-6)
    assert flat.predict(X) == y
