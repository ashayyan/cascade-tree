"""SoccerTrack v2 loader, tree spec, and Phase 0 benchmark runner tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from cascadetree.eval import (
    OFFICIAL_SOCCERTRACK_V2_SPLIT,
    SOCCERTRACK_BAS_CLASSES,
    SOCCERTRACK_V2_CLASS_MAP,
    GroundTruthEvent,
    SoccerTrackDataError,
    assert_no_video_leakage,
    discover_soccertrack_matches,
    load_bas_events,
    load_gsr_subject_boxes,
    resolve_soccertrack_split,
    soccertrack_match_id,
)
from cascadetree.tree import load_tree_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_phase0_benchmark.py"
SPEC_PATH = REPO_ROOT / "examples" / "soccertrack_v2_tree.yaml"
ALL_OFFICIAL_MATCHES = (
    list(OFFICIAL_SOCCERTRACK_V2_SPLIT.train)
    + list(OFFICIAL_SOCCERTRACK_V2_SPLIT.val)
    + list(OFFICIAL_SOCCERTRACK_V2_SPLIT.test)
)


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run_script(*args: str, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(REPO_ROOT),
    )


def _write_tiny_mp4(path: Path, seconds: float, fps: int = 8, seed: int = 0) -> Path:
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    size = (32, 24)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), f"Failed to open cv2.VideoWriter for {path}"
    rng = np.random.default_rng(seed)
    for i in range(int(seconds * fps)):
        frame = rng.integers(0, 40, size=(size[1], size[0], 3), dtype=np.uint8)
        frame[:, :, 1] += 60
        if (i // fps) % 3 == 0:
            frame[6:18, 8:24, 2] = 230
        writer.write(frame)
    writer.release()
    return path


# ---------------------------------------------------------------------------
# Official split
# ---------------------------------------------------------------------------


def test_official_split_is_6_2_2_and_leak_free() -> None:
    split = OFFICIAL_SOCCERTRACK_V2_SPLIT
    assert tuple(split.train) == ("117092", "118575", "118576", "118577", "118578", "128058")
    assert tuple(split.val) == ("117093", "132877")
    assert tuple(split.test) == ("128057", "132831")
    assert (len(split.train), len(split.val), len(split.test)) == (6, 2, 2)
    assert_no_video_leakage(split)
    assert len(set(ALL_OFFICIAL_MATCHES)) == 10


def test_bas_classes_are_the_12_official_classes() -> None:
    assert SOCCERTRACK_BAS_CLASSES == (
        "Pass",
        "Drive",
        "Header",
        "High Pass",
        "Out",
        "Cross",
        "Throw In",
        "Shot",
        "Ball Player Block",
        "Player Successful Tackle",
        "Free Kick",
        "Goal",
    )


def test_default_class_map_targets_tree_leaves_and_skips_non_actions() -> None:
    spec = load_tree_spec(SPEC_PATH)
    tree_classes = {c for node in spec.nodes.values() for c in node.classes}
    assert set(SOCCERTRACK_V2_CLASS_MAP) <= set(SOCCERTRACK_BAS_CLASSES)
    assert "Out" not in SOCCERTRACK_V2_CLASS_MAP
    assert "Goal" not in SOCCERTRACK_V2_CLASS_MAP
    for raw, mapped in SOCCERTRACK_V2_CLASS_MAP.items():
        assert mapped in tree_classes or mapped == "header", (raw, mapped)


def test_match_id_is_leading_digits_of_stem() -> None:
    assert soccertrack_match_id("117092_1st_half") == "117092"
    assert soccertrack_match_id("132831-panorama-2nd") == "132831"
    assert soccertrack_match_id("117092") == "117092"
    with pytest.raises(ValueError, match="match id"):
        soccertrack_match_id("clip_without_id")


# ---------------------------------------------------------------------------
# BAS loader
# ---------------------------------------------------------------------------


def test_load_bas_events_list_style_converts_ms_to_seconds(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path / "bas.json",
        [
            {"position": 1500, "label": "Pass"},
            {"position": "62000", "label": "Shot"},
            {"t_sec": 3.25, "action": "Drive"},
            {"time_s": 7.0, "class": "Header"},
        ],
    )
    events = load_bas_events(path, video_id="117092_1st_half")
    assert events == [
        GroundTruthEvent("117092_1st_half", "Pass", 1.5),
        GroundTruthEvent("117092_1st_half", "Drive", 3.25),
        GroundTruthEvent("117092_1st_half", "Header", 7.0),
        GroundTruthEvent("117092_1st_half", "Shot", 62.0),
    ]


@pytest.mark.parametrize("key", ["annotations", "events"])
def test_load_bas_events_dict_style_applies_class_map(tmp_path: Path, key: str) -> None:
    path = _write_json(
        tmp_path / f"bas_{key}.json",
        {
            "UrlLocal": "england_efl/2019-2020/match",
            key: [
                {"gameTime": "1 - 00:02", "label": "PASS", "position": "2000"},
                {"gameTime": "1 - 00:04", "label": "HIGH PASS", "position": "4000"},
                {"gameTime": "1 - 00:05", "label": "Cross", "position": "5250"},
                {"gameTime": "1 - 00:09", "label": "OUT", "position": "9000"},
                {"gameTime": "1 - 00:10", "label": "Throw_In", "position": "10000"},
            ],
        },
    )
    class_map = {"Pass": "short_pass", "High Pass": "high_or_cross", "Cross": "high_or_cross", "Throw In": "set_piece"}
    events = load_bas_events(path, video_id="m1", class_map=class_map)
    assert [(e.label, e.t_sec) for e in events] == [
        ("short_pass", 2.0),
        ("high_or_cross", 4.0),
        ("high_or_cross", 5.25),
        ("set_piece", 10.0),
    ]
    assert all(e.video_id == "m1" for e in events)


def test_load_bas_events_canonicalizes_raw_labels_without_class_map(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path / "bas.json",
        {"annotations": [{"position": 0, "label": "PLAYER SUCCESSFUL TACKLE"}]},
    )
    assert load_bas_events(path, "m1")[0].label == "Player Successful Tackle"


def test_load_bas_events_rejects_malformed_entries(tmp_path: Path) -> None:
    no_time = _write_json(tmp_path / "no_time.json", [{"label": "Pass"}])
    with pytest.raises(ValueError, match="timestamp"):
        load_bas_events(no_time, "m1")
    no_label = _write_json(tmp_path / "no_label.json", [{"position": 10}])
    with pytest.raises(ValueError, match="label"):
        load_bas_events(no_label, "m1")
    bad_root = _write_json(tmp_path / "bad_root.json", {"foo": []})
    with pytest.raises(ValueError, match="annotations"):
        load_bas_events(bad_root, "m1")


# ---------------------------------------------------------------------------
# GSR loader
# ---------------------------------------------------------------------------


def test_load_gsr_subject_boxes_xywh_list_format(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path / "gsr.json",
        {
            "annotations": [
                {"image_id": 3, "bbox": [10, 20, 30, 40]},
                {"image_id": 3, "bbox": [0.4, 0.6, 5.2, 4.4]},
                {"frame": 7, "bbox": [1, 2, 3, 4]},
                {"image_id": 9, "category_id": 1},
            ]
        },
    )
    assert load_gsr_subject_boxes(path) == {
        # Fractional boxes grow outward (floor/ceil) so masking covers the whole subject.
        3: [(10, 20, 40, 60), (0, 0, 6, 5)],
        7: [(1, 2, 4, 6)],
    }


def test_load_gsr_subject_boxes_bbox_image_format_with_image_table(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path / "gsr.json",
        {
            "images": [
                {"image_id": "1010000001", "frame_id": 0},
                {"image_id": "1010000002", "frame_id": 1},
            ],
            "annotations": [
                {"image_id": "1010000001", "bbox_image": {"x": 5, "y": 6, "w": 10, "h": 12}},
                {"image_id": "1010000002", "bbox_image": {"x": 1, "y": 1, "w": 2, "h": 2}},
            ],
        },
    )
    assert load_gsr_subject_boxes(path) == {0: [(5, 6, 15, 18)], 1: [(1, 1, 3, 3)]}


def test_load_gsr_subject_boxes_plain_list_root(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "gsr.json", [{"frame": 0, "bbox_image": {"x": 0, "y": 0, "w": 4, "h": 4}}])
    assert load_gsr_subject_boxes(path) == {0: [(0, 0, 4, 4)]}


# ---------------------------------------------------------------------------
# Discovery and split resolution
# ---------------------------------------------------------------------------


def test_discover_matches_pairs_videos_bas_and_optional_gsr(tmp_path: Path) -> None:
    for stem in ("117092_1st_half", "117092_2nd_half", "128057_1st_half"):
        (tmp_path / "videos").mkdir(exist_ok=True)
        (tmp_path / "videos" / f"{stem}.mp4").write_bytes(b"")
        _write_json(tmp_path / "bas" / f"{stem}.json", [])
    _write_json(tmp_path / "gsr" / "117092_1st_half.json", {"annotations": []})
    # A video without BAS annotations is not a usable match.
    (tmp_path / "videos" / "999999_1st_half.mp4").write_bytes(b"")

    found = discover_soccertrack_matches(tmp_path)
    assert sorted(found) == ["117092_1st_half", "117092_2nd_half", "128057_1st_half"]
    assert found["117092_1st_half"]["gsr"] == tmp_path / "gsr" / "117092_1st_half.json"
    assert "gsr" not in found["128057_1st_half"]
    assert found["117092_2nd_half"]["video"] == tmp_path / "videos" / "117092_2nd_half.mp4"
    assert found["117092_2nd_half"]["bas"] == tmp_path / "bas" / "117092_2nd_half.json"


@pytest.mark.parametrize("make_dir", [False, True])
def test_discover_missing_or_empty_dir_raises_actionable_error(tmp_path: Path, make_dir: bool) -> None:
    data_dir = tmp_path / "soccertrack"
    if make_dir:
        data_dir.mkdir()
    with pytest.raises(SoccerTrackDataError) as excinfo:
        discover_soccertrack_matches(data_dir)
    message = str(excinfo.value)
    assert "https://huggingface.co/datasets/atomscott/soccertrack-v2" in message
    assert "HF_TOKEN" in message


def test_resolve_split_uses_official_assignment_when_all_matches_present() -> None:
    video_ids = [f"{m}_{half}" for m in ALL_OFFICIAL_MATCHES for half in ("1st_half", "2nd_half")]
    split, source = resolve_soccertrack_split(video_ids)
    assert source == "official"
    assert sorted(split.test) == ["128057_1st_half", "128057_2nd_half", "132831_1st_half", "132831_2nd_half"]
    assert len(split.train) == 12 and len(split.val) == 4
    assert_no_video_leakage(split)


def test_resolve_split_subset_keeps_halves_of_a_match_together() -> None:
    matches = ["117092", "118575", "128057", "132831"]
    video_ids = [f"{m}_{half}" for m in matches for half in ("1st_half", "2nd_half")]
    split, source = resolve_soccertrack_split(video_ids, seed=0)
    assert source == "video_splitter_subset"
    assert_no_video_leakage(split)
    assert split.train and split.test
    for part in (split.train, split.val, split.test):
        match_ids = {soccertrack_match_id(v) for v in part}
        for m in match_ids:
            assert f"{m}_1st_half" in part and f"{m}_2nd_half" in part
    with pytest.raises(ValueError, match="at least 2"):
        resolve_soccertrack_split(["117092_1st_half", "117092_2nd_half"])


# ---------------------------------------------------------------------------
# YAML tree spec
# ---------------------------------------------------------------------------


def test_soccertrack_tree_yaml_loads_cleanly() -> None:
    spec = load_tree_spec(SPEC_PATH)
    assert spec.backbone == "siglip2"
    assert spec.window_s == 2.0 and spec.stride_s == 1.0
    assert [n.id for n in spec.topological_order()] == ["on_ball_action", "action_family", "pass_subtype"]
    root, family, subtype = spec.topological_order()
    assert root.type == "binary" and root.classes == ["none", "on_ball_action"]
    assert family.type == "multiclass"
    assert family.classes == ["pass", "drive", "shot", "set_piece", "defensive"]
    assert (family.parent, family.parent_trigger) == ("on_ball_action", "on_ball_action")
    assert subtype.type == "binary" and subtype.classes == ["short_pass", "high_or_cross"]
    assert (subtype.parent, subtype.parent_trigger) == ("action_family", "pass")
    assert subtype.lookahead_windows == 2


# ---------------------------------------------------------------------------
# Runner script
# ---------------------------------------------------------------------------


def test_runner_synthetic_benchmark_passes_all_gates(tmp_path: Path) -> None:
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    proc = _run_script(
        "--dataset", "synthetic",
        "--backbone", "dummy",
        "--device", "cpu",
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset"] == "synthetic"
    assert report["backbone"] == "dummy"
    assert report["device"]["backend"] == "cpu"
    assert report["gates"]["all_passed"] is True
    assert report["gates"]["reasons"] == []
    split = report["split"]
    assert (len(split["train"]), len(split["val"]), len(split["test"])) == (6, 2, 2)
    f1 = report["macro_f1"]
    assert f1["soft"] > f1["flat"] and f1["soft"] > f1["hard"]
    assert report["stage1_metrics"]["recall"] >= 0.90
    assert report["shortcut_ablation"]["shortcut_flagged"] is False
    assert report["non_football_result"]["passed"] is True
    assert report["latency_and_cost"]["vlm_baseline_source"] == "assumed"

    markdown = out_md.read_text(encoding="utf-8")
    assert "GO" in markdown and "NO-GO" not in markdown
    assert "Stage 1" in markdown and "Cascade advantage" in markdown
    # The JSON report is also printed to stdout.
    assert json.loads(proc.stdout)["gates"]["all_passed"] is True


def test_runner_synthetic_is_deterministic(tmp_path: Path) -> None:
    reports = []
    for i in range(2):
        out_json = tmp_path / f"r{i}.json"
        proc = _run_script("--dataset", "synthetic", "--device", "cpu", "--output-json", str(out_json))
        assert proc.returncode == 0, proc.stderr
        reports.append(json.loads(out_json.read_text(encoding="utf-8")))
    for key in ("macro_f1", "stage1_metrics", "shortcut_ablation", "gates", "split"):
        assert reports[0][key] == reports[1][key]


@pytest.mark.parametrize("make_dir", [False, True])
def test_runner_soccertrack_without_data_exits_with_hf_token_hint(tmp_path: Path, make_dir: bool) -> None:
    data_dir = tmp_path / "empty"
    if make_dir:
        data_dir.mkdir()
    proc = _run_script("--dataset", "soccertrack-v2", "--data-dir", str(data_dir), "--device", "cpu")
    assert proc.returncode == 2
    assert "https://huggingface.co/datasets/atomscott/soccertrack-v2" in proc.stderr
    assert "HF_TOKEN" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_runner_real_datasets_require_data_dir() -> None:
    for dataset in ("soccertrack-v2", "ucf101-subset"):
        proc = _run_script("--dataset", dataset, "--device", "cpu")
        assert proc.returncode == 2
        assert "--data-dir" in proc.stderr


def _build_soccertrack_fixture(root: Path) -> None:
    events = [
        {"position": 2000, "label": "PASS"},
        {"position": 6000, "label": "HIGH PASS"},
        {"position": 10000, "label": "DRIVE"},
        {"position": 14000, "label": "SHOT"},
        {"position": 18000, "label": "THROW IN"},
        {"position": 22000, "label": "PLAYER SUCCESSFUL TACKLE"},
        {"position": 26000, "label": "CROSS"},
        {"position": 30000, "label": "HEADER"},
        {"position": 31000, "label": "OUT"},
    ]
    for i, match in enumerate(ALL_OFFICIAL_MATCHES):
        stem = f"{match}_1st_half"
        _write_tiny_mp4(root / "videos" / f"{stem}.mp4", seconds=34.0, seed=i)
        _write_json(root / "bas" / f"{stem}.json", {"annotations": events})
        boxes = [
            {"image_id": f, "bbox": [8, 6, 16, 12], "category_id": 1} for f in range(0, 34 * 8)
        ]
        _write_json(root / "gsr" / f"{stem}.json", {"annotations": boxes})


def test_runner_soccertrack_end_to_end_on_tiny_fixture(tmp_path: Path) -> None:
    data_dir = tmp_path / "soccertrack"
    _build_soccertrack_fixture(data_dir)
    out_json = tmp_path / "st.json"
    out_md = tmp_path / "st.md"
    proc = _run_script(
        "--dataset", "soccertrack-v2",
        "--data-dir", str(data_dir),
        "--backbone", "dummy",
        "--device", "cpu",
        "--num-frames", "2",
        "--store-dir", str(tmp_path / "store"),
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    )
    # Tiny random clips cannot pass the gates; the run itself must complete.
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset"] == "soccertrack-v2"
    assert report["split_source"] == "official"
    assert sorted(report["split"]["test"]) == ["128057_1st_half", "132831_1st_half"]
    assert report["shortcut_ablation"]["status"] == "ran"
    assert report["non_football_result"]["passed"] is False
    assert any("non_football" in r for r in report["gates"]["reasons"])
    assert set(report["macro_f1"]) == {"flat", "hard", "soft"}
    assert report["gates"]["all_passed"] is (proc.returncode == 0)
    assert out_md.read_text(encoding="utf-8").startswith("# Phase 0 Go/No-Go")


def test_runner_ucf101_subset_end_to_end_on_tiny_fixture(tmp_path: Path) -> None:
    data_dir = tmp_path / "ucf"
    classes = ["ApplyEyeMakeup", "Basketball", "CleanAndJerk", "Drumming"]
    seed = 0
    for part, n in (("train", 3), ("val", 1), ("test", 1)):
        for c in classes:
            for k in range(n):
                seed += 1
                _write_tiny_mp4(data_dir / part / c / f"v_{c}_g{seed:02d}_c01.mp4", seconds=4.0, seed=seed)
    out_json = tmp_path / "ucf.json"
    out_md = tmp_path / "ucf.md"
    proc = _run_script(
        "--dataset", "ucf101-subset",
        "--data-dir", str(data_dir),
        "--backbone", "dummy",
        "--device", "cpu",
        "--num-frames", "2",
        "--store-dir", str(tmp_path / "store"),
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    )
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset"] == "ucf101-subset"
    result = report["non_football_result"]
    assert result["target_classes"] == ["ApplyEyeMakeup", "Basketball"]
    assert result["num_test_clips"] == 4
    assert result["passed"] is (proc.returncode == 0)
    assert "stage1_recall" in result and "leaf_macro_f1" in result
    assert out_md.read_text(encoding="utf-8").startswith("# Non-football generality check")
