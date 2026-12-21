import sqlite3

import numpy as np
import pytest

from cascadetree.ingest.store import FeatureStore

DIM = 4


def _windows(n, start=0):
    return [(i, i * 0.5, i * 0.5 + 2.0) for i in range(start, start + n)]


def _embeddings(n, base=0.0, dim=DIM):
    """Row ``i`` is filled with ``base + i`` so each row identifies its window."""
    return np.repeat(base + np.arange(n, dtype=np.float32)[:, None], dim, axis=1)


@pytest.fixture
def store(tmp_path):
    with FeatureStore(tmp_path / "store") as s:
        yield s


# --- embeddings -----------------------------------------------------------------


def test_save_load_roundtrip(store):
    embs = np.random.default_rng(0).normal(size=(5, 16)).astype(np.float32)
    path = store.save_embeddings("v1", "dummy", _windows(5), embs)

    assert path.is_file()
    assert path.name == "v1__dummy.npy"

    mapped = store.load_embeddings("v1", "dummy")
    assert isinstance(mapped, np.memmap)
    assert mapped.mode == "r"
    assert mapped.dtype == np.float16
    assert mapped.shape == (5, 16)
    np.testing.assert_array_equal(mapped, embs.astype(np.float16))

    in_memory = store.load_embeddings("v1", "dummy", mmap=False)
    assert not isinstance(in_memory, np.memmap)
    np.testing.assert_array_equal(in_memory, mapped)


def test_load_missing_embeddings_raises(store):
    with pytest.raises(FileNotFoundError, match="v1"):
        store.load_embeddings("v1", "dummy")


def test_data_persists_across_reopen(tmp_path):
    with FeatureStore(str(tmp_path)) as s:
        s.save_embeddings("v1", "dummy", _windows(3), _embeddings(3))
        s.save_label("v1", 1, "node", "pass")

    with FeatureStore(tmp_path) as s:
        assert len(s.list_windows("v1")) == 3
        X, labels, _ = s.build_node_dataset("node", "dummy")
        np.testing.assert_array_equal(X, np.full((1, DIM), 1.0))
        assert labels == ["pass"]


def test_unsafe_names_stay_inside_store(store):
    root = store.root_dir.resolve()
    path = store.save_embeddings("../../evil/clip 1.mp4", "org/model", _windows(2), _embeddings(2))

    assert root in path.resolve().parents
    assert store.load_embeddings("../../evil/clip 1.mp4", "org/model").shape == (2, DIM)


@pytest.mark.parametrize(
    "first, second",
    [
        (("a/b", "m"), ("a_b", "m")),
        (("a/b", "m"), ("a:b", "m")),
        (("a__b", "c"), ("a", "b__c")),
        (("a_", "b"), ("a", "_b")),
        (("x" * 300 + "1", "m"), ("x" * 300 + "2", "m")),
    ],
)
def test_distinct_keys_never_share_a_file(store, first, second):
    p1 = store.save_embeddings(*first, _windows(1), _embeddings(1, base=1))
    p2 = store.save_embeddings(*second, _windows(1), _embeddings(1, base=2))

    assert p1 != p2
    assert store.load_embeddings(*first)[0, 0] == 1
    assert store.load_embeddings(*second)[0, 0] == 2


def test_resave_replaces_file_and_drops_stale_windows(store):
    store.save_embeddings("v1", "dummy", _windows(5), _embeddings(5))
    store.save_embeddings("v1", "other", _windows(5), _embeddings(5))
    store.save_embeddings("v1", "dummy", _windows(2), _embeddings(2, base=100))

    assert [w["window_idx"] for w in store.list_windows("v1", "dummy")] == [0, 1]
    assert len(store.list_windows("v1", "other")) == 5
    np.testing.assert_array_equal(store.load_embeddings("v1", "dummy")[:, 0], [100, 101])
    assert not [p for p in store.root_dir.rglob("*") if "tmp" in p.name]


@pytest.mark.parametrize(
    "windows, embeddings, match",
    [
        (_windows(3), np.zeros((4, DIM)), "3 windows"),
        (_windows(3), np.zeros(3), "2D"),
        (_windows(3), np.zeros((3, 2, 2)), "2D"),
        ([(0, 0.0, 2.0), (0, 0.5, 2.5)], np.zeros((2, DIM)), "duplicate"),
        (_windows(1), np.full((1, DIM), 1e6), "float16"),
    ],
)
def test_save_embeddings_rejects_invalid_input(store, windows, embeddings, match):
    with pytest.raises(ValueError, match=match):
        store.save_embeddings("v1", "dummy", windows, embeddings)

    assert store.list_windows("v1") == []
    with pytest.raises(FileNotFoundError):
        store.load_embeddings("v1", "dummy")


# --- metadata -------------------------------------------------------------------


def test_register_video_upserts(store):
    store.register_video("v1", "/data/old.mp4", 10.0, 25.0)
    store.register_video("v1", "/data/new.mp4", 12.5, 30.0)

    with sqlite3.connect(store.root_dir / "index.sqlite") as conn:
        rows = conn.execute("SELECT video_id, path, duration_s, fps FROM videos").fetchall()
    conn.close()
    assert rows == [("v1", "/data/new.mp4", 12.5, 30.0)]


def test_list_windows_ordering_and_filtering(store):
    shuffled = [(2, 1.0, 3.0), (0, 0.0, 2.0), (1, 0.5, 2.5)]
    store.save_embeddings("v1", "a", shuffled, _embeddings(3))
    store.save_embeddings("v1", "b", _windows(2), _embeddings(2))
    store.save_embeddings("v2", "a", _windows(1), _embeddings(1))

    rows = store.list_windows("v1", "a")
    assert [w["window_idx"] for w in rows] == [0, 1, 2]
    assert [w["row_idx"] for w in rows] == [1, 2, 0]
    assert rows[0] == {
        "video_id": "v1",
        "window_idx": 0,
        "start_s": 0.0,
        "end_s": 2.0,
        "backbone": "a",
        "row_idx": 1,
    }

    assert [(w["window_idx"], w["backbone"]) for w in store.list_windows("v1")] == [
        (0, "a"),
        (0, "b"),
        (1, "a"),
        (1, "b"),
        (2, "a"),
    ]
    assert store.list_windows("v1", "missing") == []


# --- labels ---------------------------------------------------------------------


def test_save_label_upsert_and_filtering(store):
    store.save_label("v2", 0, "action", "shot")
    store.save_label("v1", 1, "action", "pass")
    store.save_label("v1", 0, "action", "drive")
    store.save_label("v1", 0, "length", "short")
    store.save_label("v1", np.int64(1), "action", "cross", source="vlm")

    rows = store.get_labels("action")
    assert [(r["video_id"], r["window_idx"], r["label"], r["source"]) for r in rows] == [
        ("v1", 0, "drive", "manual"),
        ("v1", 1, "cross", "vlm"),
        ("v2", 0, "shot", "manual"),
    ]
    assert all(r["node_id"] == "action" and r["created_at"] for r in rows)

    assert [r["label"] for r in store.get_labels("action", video_ids=["v2"])] == ["shot"]
    assert store.get_labels("action", video_ids=[]) == []
    assert store.get_labels("missing") == []


# --- build_node_dataset ---------------------------------------------------------


@pytest.fixture
def two_video_store(store):
    """v1 holds values 0..3 and v2 holds 100..102, so cross-video leaks are visible."""
    store.save_embeddings("v1", "dummy", _windows(4), _embeddings(4))
    store.save_embeddings("v2", "dummy", _windows(3), _embeddings(3, base=100))
    for video_id, idx, label in [
        ("v1", 0, "pass"),
        ("v1", 2, "shot"),
        ("v1", 3, "pass"),
        ("v2", 1, "drive"),
    ]:
        store.save_label(video_id, idx, "action", label)
    return store


def test_build_node_dataset_without_lookahead(two_video_store):
    X, labels, meta = two_video_store.build_node_dataset("action", "dummy")

    assert X.dtype == np.float32
    assert not isinstance(X, np.memmap)
    assert X.shape == (4, DIM)
    np.testing.assert_array_equal(X[:, 0], [0, 2, 3, 101])
    assert labels == ["pass", "shot", "pass", "drive"]
    assert [(m["video_id"], m["window_idx"]) for m in meta] == [
        ("v1", 0),
        ("v1", 2),
        ("v1", 3),
        ("v2", 1),
    ]
    assert (meta[1]["start_s"], meta[1]["end_s"]) == (1.0, 3.0)


def test_build_node_dataset_lookahead_clamps_within_video(two_video_store):
    X, labels, _ = two_video_store.build_node_dataset("action", "dummy", lookahead=2)

    assert X.shape == (4, DIM * 3)
    blocks = X.reshape(4, 3, DIM)
    assert (blocks == blocks[:, :, :1]).all()  # each block is one whole window
    np.testing.assert_array_equal(
        blocks[:, :, 0],
        [
            [0, 1, 2],
            [2, 3, 3],  # t+2 clamped
            [3, 3, 3],  # last window: fully clamped, never reads v2
            [101, 102, 102],
        ],
    )
    assert labels == ["pass", "shot", "pass", "drive"]


def test_build_node_dataset_filters_videos(two_video_store):
    X, labels, _ = two_video_store.build_node_dataset("action", "dummy", video_ids=["v2"])
    np.testing.assert_array_equal(X[:, 0], [101])
    assert labels == ["drive"]


def test_lookahead_uses_window_idx_not_row_order(store):
    # Rows stored out of order, and window 2 is missing (e.g. a decode error).
    windows = [(3, 1.5, 3.5), (0, 0.0, 2.0), (1, 0.5, 2.5)]
    store.save_embeddings("v1", "dummy", windows, np.array([[3.0], [0.0], [1.0]]))
    store.save_label("v1", 0, "action", "pass")
    store.save_label("v1", 1, "action", "pass")

    X, _, _ = store.build_node_dataset("action", "dummy", lookahead=2)
    # The gap reuses window 1 rather than pulling window 3 forward in time.
    np.testing.assert_array_equal(X, [[0, 1, 1], [1, 1, 3]])


def test_build_node_dataset_warns_on_labels_without_embeddings(two_video_store):
    two_video_store.save_label("v1", 99, "action", "pass")
    two_video_store.save_label("v3", 0, "action", "pass")

    with pytest.warns(UserWarning, match="2 label"):
        X, labels, meta = two_video_store.build_node_dataset("action", "dummy")
    assert len(X) == len(labels) == len(meta) == 4


def test_build_node_dataset_empty_and_invalid(store):
    X, labels, meta = store.build_node_dataset("action", "dummy")
    assert X.shape == (0, 0)
    assert X.dtype == np.float32
    assert labels == [] and meta == []

    with pytest.raises(ValueError, match="lookahead"):
        store.build_node_dataset("action", "dummy", lookahead=-1)


# --- lifecycle ------------------------------------------------------------------


def test_context_manager_closes_connection(tmp_path):
    with FeatureStore(tmp_path) as s:
        s.save_label("v1", 0, "action", "pass")
    with pytest.raises(sqlite3.ProgrammingError):
        s.get_labels("action")
    s.close()  # idempotent
