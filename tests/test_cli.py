import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import yaml

from cascadetree.cli import main
from cascadetree.device import DeviceInfo
from cascadetree.ingest import FeatureStore


def _write_synthetic_mp4(
    path: Path,
    *,
    duration_s: float = 3.0,
    fps: float = 10.0,
    size: tuple[int, int] = (64, 64),
) -> Path:
    """Write a tiny synthetic BGR .mp4 video file for end-to-end ingest tests."""
    num_frames = int(round(duration_s * fps))
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), f"Failed to open cv2.VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 8) % 256
            frame[:, :, 1] = (idx * 15 + 40) % 256
            frame[:, :, 2] = (255 - idx * 7) % 256
            writer.write(frame)
    finally:
        writer.release()
    assert path.is_file()
    return path


def _write_spec(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _valid_spec_dict(backbone: str = "dummy") -> dict:
    return {
        "name": "test_tree",
        "version": "1.0",
        "backbone": backbone,
        "window_s": 2.0,
        "stride_s": 0.5,
        "nodes": [
            {
                "id": "event_present",
                "type": "binary",
                "classes": ["none", "event"],
                "threshold": 0.5,
                "lookahead_windows": 1,
            },
            {
                "id": "event_kind",
                "type": "binary",
                "classes": ["alpha", "beta"],
                "parent": "event_present",
                "parent_trigger": "event",
                "threshold": 0.3,
                "lookahead_windows": 0,
            },
        ],
    }


def test_device_cpu_returns_json(capsys):
    rc = main(["device", "--device", "cpu"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "backend": "cpu",
        "torch_device": "cpu",
        "dtype": "float32",
        "name": "CPU",
    }


def test_device_invalid_returns_nonzero(capsys):
    rc = main(["device", "--device", "invalid"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "invalid" in err


def test_validate_spec_valid(tmp_path, capsys):
    spec_path = _write_spec(tmp_path / "valid.yaml", _valid_spec_dict())
    rc = main(["validate-spec", str(spec_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "test_tree"
    assert payload["version"] == "1.0"
    assert payload["backbone"] == "dummy"
    assert payload["root_id"] == "event_present"
    assert payload["num_nodes"] == 2
    assert payload["topological_order"] == ["event_present", "event_kind"]


def test_validate_spec_cyclic_returns_nonzero(tmp_path, capsys):
    cyclic = {
        "name": "cyclic_tree",
        "version": "1.0",
        "backbone": "dummy",
        "window_s": 2.0,
        "stride_s": 0.5,
        "nodes": [
            {
                "id": "a",
                "type": "binary",
                "classes": ["no", "yes"],
                "parent": "b",
                "parent_trigger": "yes",
            },
            {
                "id": "b",
                "type": "binary",
                "classes": ["no", "yes"],
                "parent": "a",
                "parent_trigger": "yes",
            },
        ],
    }
    spec_path = _write_spec(tmp_path / "cyclic.yaml", cyclic)
    rc = main(["validate-spec", str(spec_path)])
    assert rc != 0
    assert "Cycle" in capsys.readouterr().err


def test_ingest_train_predict_end_to_end(tmp_path, capsys):
    store_dir = tmp_path / "store"
    spec_path = _write_spec(tmp_path / "tree.yaml", _valid_spec_dict())
    model_path = tmp_path / "model.joblib"

    rc = main(
        [
            "ingest",
            "--store",
            str(store_dir),
            "--video-id",
            "vid1",
            "--duration",
            "8.0",
            "--window-s",
            "2.0",
            "--stride-s",
            "0.5",
            "--backbone",
            "dummy",
            "--device",
            "cpu",
            "--dim",
            "16",
        ]
    )
    assert rc == 0
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["video_id"] == "vid1"
    assert ingest_out["backbone"] == "dummy"
    assert ingest_out["embedding_dim"] == 16
    assert ingest_out["num_windows"] > 6
    assert ingest_out["store_dir"] == str(store_dir)

    # Add synthetic labels for both nodes so train can fit the full 2-level tree.
    with FeatureStore(store_dir) as store:
        windows = store.list_windows("vid1", "dummy")
        for idx, w in enumerate(windows):
            if idx < 4:
                store.save_label("vid1", w["window_idx"], "event_present", "event")
                store.save_label("vid1", w["window_idx"], "event_kind", "alpha")
            elif idx < 8:
                store.save_label("vid1", w["window_idx"], "event_present", "event")
                store.save_label("vid1", w["window_idx"], "event_kind", "beta")
            else:
                store.save_label("vid1", w["window_idx"], "event_present", "none")

        # Verify embeddings are actually float16 and stored.
        emb = store.load_embeddings("vid1", "dummy")
        assert emb.dtype == np.float16
        assert emb.shape == (ingest_out["num_windows"], 16)

    rc = main(
        [
            "train",
            "--store",
            str(store_dir),
            "--spec",
            str(spec_path),
            "--out",
            str(model_path),
            "--mode",
            "soft",
        ]
    )
    assert rc == 0
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["nodes_trained"] == ["event_present", "event_kind"]
    assert train_out["out"] == str(model_path)
    assert model_path.is_file()

    rc = main(
        [
            "predict",
            "--store",
            str(store_dir),
            "--spec",
            str(spec_path),
            "--model",
            str(model_path),
            "--video-id",
            "vid1",
            "--mode",
            "soft",
            "--nms-tolerance",
            "1.0",
        ]
    )
    assert rc == 0
    events = json.loads(capsys.readouterr().out)
    assert isinstance(events, list)
    for event in events:
        assert {"video_id", "node_id", "label", "time_s", "score", "window_idx"} <= set(event)
        assert event["video_id"] == "vid1"

    rc = main(
        [
            "predict",
            "--store",
            str(store_dir),
            "--spec",
            str(spec_path),
            "--model",
            str(model_path),
            "--video-id",
            "vid1",
            "--mode",
            "hard",
            "--nms-tolerance",
            "1.0",
        ]
    )
    assert rc == 0
    hard_events = json.loads(capsys.readouterr().out)
    assert isinstance(hard_events, list)


def test_demo_runs_cleanly(capsys):
    rc = main(["demo"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backbone"] == "dummy"
    assert payload["num_windows"] > 0
    assert payload["embedding_dim"] == 32
    assert payload["nodes_trained"] == ["event_present", "event_type"]
    assert payload["num_events"] == len(payload["events"])
    assert payload["num_events"] > 0


def test_ingest_real_video_end_to_end(tmp_path, capsys):
    video_path = _write_synthetic_mp4(
        tmp_path / "sample.mp4", duration_s=3.0, fps=10.0, size=(64, 64)
    )
    store_dir = tmp_path / "store"

    rc = main(
        [
            "ingest",
            "--video",
            str(video_path),
            "--store",
            str(store_dir),
            "--video-id",
            "vid1",
            "--backbone",
            "dummy",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {
        "video_id",
        "video_path",
        "backbone",
        "device",
        "duration_s",
        "fps",
        "num_windows",
        "embedding_dim",
        "store_dir",
    }
    assert payload["video_id"] == "vid1"
    assert payload["video_path"] == str(video_path)
    assert payload["backbone"] == "dummy"
    assert payload["device"] == "cpu"
    assert np.isclose(payload["duration_s"], 3.0, atol=1e-2)
    assert np.isclose(payload["fps"], 10.0, atol=1e-2)
    assert payload["num_windows"] == 3  # [0, 2], [0.5, 2.5], [1.0, 3.0]
    assert payload["embedding_dim"] == 64
    assert payload["store_dir"] == str(store_dir)

    with FeatureStore(store_dir) as store:
        windows = store.list_windows("vid1", "dummy")
        assert len(windows) == payload["num_windows"]
        assert [w["window_idx"] for w in windows] == list(range(payload["num_windows"]))
        assert windows[0]["start_s"] == 0.0
        assert np.isclose(windows[-1]["end_s"], payload["duration_s"], atol=1e-6)

        emb = store.load_embeddings("vid1", "dummy")
        assert emb.dtype == np.float16
        assert emb.shape == (payload["num_windows"], 64)
        assert np.all(np.isfinite(emb))

    conn = sqlite3.connect(store_dir / "index.sqlite")
    try:
        row = conn.execute(
            "SELECT path, duration_s, fps FROM videos WHERE video_id = ?", ("vid1",)
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == str(video_path)
    assert np.isclose(row[1], payload["duration_s"], atol=1e-6)
    assert np.isclose(row[2], payload["fps"], atol=1e-6)


def test_ingest_video_missing_and_unreadable_files(tmp_path, capsys):
    store_dir = tmp_path / "store"
    missing_path = tmp_path / "does_not_exist.mp4"

    rc = main(
        [
            "ingest",
            "--video",
            str(missing_path),
            "--store",
            str(store_dir),
            "--video-id",
            "missing",
            "--backbone",
            "dummy",
            "--device",
            "cpu",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "not found" in err.lower()

    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"not a valid video file")
    rc = main(
        [
            "ingest",
            "--video",
            str(corrupt_path),
            "--store",
            str(store_dir),
            "--video-id",
            "corrupt",
            "--backbone",
            "dummy",
            "--device",
            "cpu",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "failed to open" in err.lower() or "read video" in err.lower()


def test_ingest_video_passes_model_id_and_num_frames(tmp_path, capsys, monkeypatch):
    video_path = _write_synthetic_mp4(
        tmp_path / "clip.mp4", duration_s=2.0, fps=10.0, size=(32, 32)
    )
    store_dir = tmp_path / "store"
    captured: dict = {}

    class FakeEncoder:
        name = "siglip2"
        device_info = DeviceInfo(
            backend="cpu", torch_device="cpu", dtype="float32", name="CPU"
        )

        def encode_windows(self, frames: list[np.ndarray]) -> np.ndarray:
            captured["frame_shapes"] = [f.shape for f in frames]
            return np.ones((len(frames), 8), dtype=np.float32)

    def fake_build_encoder(name: str, device: str = "auto", **kwargs):
        captured["name"] = name
        captured["device"] = device
        captured["kwargs"] = kwargs
        return FakeEncoder()

    monkeypatch.setattr("cascadetree.cli.build_encoder", fake_build_encoder)

    rc = main(
        [
            "ingest",
            "--video",
            str(video_path),
            "--store",
            str(store_dir),
            "--video-id",
            "vid_siglip",
            "--backbone",
            "siglip2",
            "--model-id",
            "google/siglip2-base-patch16-224",
            "--num-frames",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert captured["name"] == "siglip2"
    assert captured["device"] == "cpu"
    assert captured["kwargs"] == {"model_id": "google/siglip2-base-patch16-224"}
    assert captured["frame_shapes"] == [(6, 32, 32, 3)]
    assert payload["backbone"] == "siglip2"
    assert payload["device"] == "cpu"
    assert payload["num_windows"] == 1
    assert payload["embedding_dim"] == 8

    with FeatureStore(store_dir) as store:
        emb = store.load_embeddings("vid_siglip", "siglip2")
        assert emb.shape == (1, 8)
        assert emb.dtype == np.float16


def test_ingest_requires_video_or_duration(tmp_path, capsys):
    store_dir = tmp_path / "store"
    rc = main(
        [
            "ingest",
            "--store",
            str(store_dir),
            "--video-id",
            "vid_none",
            "--backbone",
            "dummy",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "--video" in err and "--duration" in err

    rc = main(
        [
            "ingest",
            "--store",
            str(store_dir),
            "--video-id",
            "vid_bad_backbone",
            "--duration",
            "4.0",
            "--backbone",
            "siglip2",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "--video" in err
