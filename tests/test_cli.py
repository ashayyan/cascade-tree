import json
from pathlib import Path

import numpy as np
import yaml

from cascadetree.cli import main
from cascadetree.ingest import FeatureStore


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
