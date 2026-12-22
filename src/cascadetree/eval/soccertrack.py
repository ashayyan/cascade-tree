"""SoccerTrack v2 open-access dataset loaders and official match-level split.

SoccerTrack v2 (``atomscott/soccertrack-v2``, CC BY 4.0) is gated on Hugging Face:
accept the dataset terms, then export ``HF_TOKEN`` before downloading. Expected
local layout (searched recursively inside each folder)::

    <data_dir>/videos/<stem>.mp4    # one file per match half, e.g. 117092_1st_half.mp4
    <data_dir>/bas/<stem>.json      # Ball Action Spotting annotations
    <data_dir>/gsr/<stem>.json      # optional Game State Reconstruction boxes

``<stem>`` must start with the numeric match id; files are paired by stem.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
import re
from typing import Any

from cascadetree.eval.metrics import GroundTruthEvent
from cascadetree.eval.splits import SplitAssignment, VideoSplitter, assert_no_video_leakage

SOCCERTRACK_V2_URL = "https://huggingface.co/datasets/atomscott/soccertrack-v2"

OFFICIAL_SOCCERTRACK_V2_SPLIT = SplitAssignment(
    train=("117092", "118575", "118576", "118577", "118578", "128058"),  # type: ignore[arg-type]
    val=("117093", "132877"),  # type: ignore[arg-type]
    test=("128057", "132831"),  # type: ignore[arg-type]
)

SOCCERTRACK_BAS_CLASSES: tuple[str, ...] = (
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

# Raw BAS class -> leaf label of examples/soccertrack_v2_tree.yaml. "Header" is
# ambiguous (pass, shot, or clearance), so it maps to the Stage 1-only label
# "header". "Out" and "Goal" are outcomes, not on-ball actions, and are dropped.
SOCCERTRACK_V2_CLASS_MAP: dict[str, str] = {
    "Pass": "short_pass",
    "High Pass": "high_or_cross",
    "Cross": "high_or_cross",
    "Drive": "drive",
    "Shot": "shot",
    "Free Kick": "set_piece",
    "Throw In": "set_piece",
    "Ball Player Block": "defensive",
    "Player Successful Tackle": "defensive",
    "Header": "header",
}

_VIDEO_SUFFIXES = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm"})
_STEM_TAG_RE = re.compile(r"[_\-.](bas|gsr|labels?|annotations?)$", re.IGNORECASE)
_MATCH_ID_RE = re.compile(r"^(\d+)")


class SoccerTrackDataError(FileNotFoundError):
    """Raised when SoccerTrack v2 files are missing, with download instructions."""


def _download_hint(data_dir: Path) -> str:
    return (
        f"Expected {data_dir}/videos/<stem>.mp4 and {data_dir}/bas/<stem>.json "
        "(optional gsr/<stem>.json), where <stem> starts with the match id "
        "(e.g. 117092_1st_half). Download SoccerTrack v2 from "
        f"{SOCCERTRACK_V2_URL}: accept the dataset terms, create a read token, "
        "export HF_TOKEN=<token>, then run e.g. "
        f"`huggingface-cli download atomscott/soccertrack-v2 --repo-type dataset "
        f"--local-dir {data_dir}`."
    )


def _normalize_label(label: str) -> str:
    return " ".join(re.sub(r"[_\-]+", " ", str(label)).split()).lower()


_CANONICAL_BAS = {_normalize_label(c): c for c in SOCCERTRACK_BAS_CLASSES}


def soccertrack_match_id(stem: str) -> str:
    """Return the numeric match id prefix of a SoccerTrack file stem."""
    found = _MATCH_ID_RE.match(stem)
    if found is None:
        raise ValueError(f"Cannot parse a SoccerTrack match id from stem {stem!r}.")
    return found.group(1)


def _first_present(entry: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in entry and entry[key] is not None:
            return entry[key]
    return None


def _entries(data: Any, keys: tuple[str, ...], path: Path) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, Mapping):
        for key in keys:
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(
        f"{path}: expected a list or a mapping with {' or '.join(map(repr, keys))} list."
    )


def load_bas_events(
    bas_path: Path,
    video_id: str,
    class_map: Mapping[str, str] | None = None,
) -> list[GroundTruthEvent]:
    """Parse a SoccerTrack v2 Ball Action Spotting JSON file into sorted events.

    Timestamps come from millisecond ``position`` (else ``t_sec``/``time_s`` in
    seconds); labels from ``label``/``action``/``class``. Labels are matched to the
    12 official classes case-insensitively (``"HIGH PASS"`` -> ``"High Pass"``).
    With ``class_map``, labels are mapped through it and unmapped events dropped.
    """
    path = Path(bas_path)
    entries = _entries(json.loads(path.read_text(encoding="utf-8")), ("annotations", "events"), path)
    mapping = (
        None
        if class_map is None
        else {_normalize_label(raw): str(mapped) for raw, mapped in class_map.items()}
    )

    events: list[GroundTruthEvent] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{path}: entry #{i} must be a mapping, got {type(entry).__name__}.")
        raw_label = _first_present(entry, ("label", "action", "class"))
        if raw_label is None or not str(raw_label).strip():
            raise ValueError(f"{path}: entry #{i} is missing a label.")
        if entry.get("position") is not None:
            t_sec = float(entry["position"]) / 1000.0
        else:
            seconds = _first_present(entry, ("t_sec", "time_s"))
            if seconds is None:
                raise ValueError(
                    f"{path}: entry #{i} is missing a timestamp (position, t_sec, or time_s)."
                )
            t_sec = float(seconds)
        if not math.isfinite(t_sec) or t_sec < 0.0:
            raise ValueError(f"{path}: entry #{i} has an invalid timestamp {t_sec!r}.")

        norm = _normalize_label(raw_label)
        label = _CANONICAL_BAS.get(norm, str(raw_label).strip())
        if mapping is not None:
            if norm not in mapping:
                continue
            label = mapping[norm]
        events.append(GroundTruthEvent(video_id=video_id, label=label, t_sec=t_sec))

    events.sort(key=lambda e: e.t_sec)
    return events


def _xyxy(bbox: Any) -> tuple[int, int, int, int] | None:
    if isinstance(bbox, Mapping):
        if not all(k in bbox for k in ("x", "y", "w", "h")):
            return None
        x, y, w, h = (float(bbox[k]) for k in ("x", "y", "w", "h"))
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x, y, w, h = (float(v) for v in bbox)
    else:
        return None
    # Grow outward so a subject mask always covers the full box.
    return math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h)


def load_gsr_subject_boxes(gsr_path: Path) -> dict[int, list[tuple[int, int, int, int]]]:
    """Parse SoccerTrack v2 GSR boxes into ``{frame: [(x1, y1, x2, y2), ...]}``.

    Each annotation needs ``frame`` or ``image_id`` plus ``bbox`` ``[x, y, w, h]`` or
    ``bbox_image`` ``{x, y, w, h}``; annotations without a box are skipped. When an
    ``images`` table maps ``image_id`` to ``frame_id``/``frame``, that frame is used.
    The boxes feed ``mask_subject_box`` for the subject-masking shortcut ablation.
    """
    path = Path(gsr_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = _entries(data, ("annotations",), path)

    image_to_frame: dict[str, int] = {}
    if isinstance(data, Mapping) and isinstance(data.get("images"), list):
        for image in data["images"]:
            if isinstance(image, Mapping) and image.get("image_id") is not None:
                frame = _first_present(image, ("frame_id", "frame"))
                if frame is not None:
                    image_to_frame[str(image["image_id"])] = int(frame)

    boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{path}: annotation #{i} must be a mapping.")
        box = _xyxy(_first_present(entry, ("bbox_image", "bbox")))
        if box is None:
            continue
        if entry.get("frame") is not None:
            frame = int(entry["frame"])
        elif entry.get("image_id") is not None:
            image_id = str(entry["image_id"])
            frame = image_to_frame.get(image_id, None)
            if frame is None:
                frame = int(image_id)
        else:
            raise ValueError(f"{path}: annotation #{i} has neither 'frame' nor 'image_id'.")
        boxes.setdefault(frame, []).append(box)
    return boxes


def _index_files(folder: Path, suffixes: Iterable[str]) -> dict[str, Path]:
    allowed = {s.lower() for s in suffixes}
    found: dict[str, Path] = {}
    if not folder.is_dir():
        return found
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        stem = _STEM_TAG_RE.sub("", path.stem)
        if stem in found:
            raise ValueError(f"Duplicate SoccerTrack stem {stem!r}: {found[stem]} and {path}.")
        found[stem] = path
    return found


def _group_by_official_split(video_ids: Iterable[str]) -> SplitAssignment:
    official = OFFICIAL_SOCCERTRACK_V2_SPLIT
    parts: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for vid in sorted(video_ids):
        match = soccertrack_match_id(vid)
        for name in ("train", "val", "test"):
            if match in getattr(official, name):
                parts[name].append(vid)
    return SplitAssignment(train=parts["train"], val=parts["val"], test=parts["test"])


def discover_soccertrack_matches(data_dir: Path) -> dict[str, dict[str, Path]]:
    """Pair ``videos/``, ``bas/`` and optional ``gsr/`` files by stem.

    Returns ``{stem: {"video": Path, "bas": Path, ["gsr": Path]}}`` for every stem
    with both a video and BAS annotations and a numeric match-id prefix.

    Raises:
        SoccerTrackDataError: If ``data_dir`` is missing or holds no usable matches.
        ValueError: On duplicate stems or cross-split leakage.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise SoccerTrackDataError(
            f"SoccerTrack v2 data directory {root} does not exist. {_download_hint(root)}"
        )
    videos = _index_files(root / "videos", _VIDEO_SUFFIXES)
    bas = _index_files(root / "bas", {".json"})
    gsr = _index_files(root / "gsr", {".json"})

    matches: dict[str, dict[str, Path]] = {}
    for stem in sorted(set(videos) & set(bas)):
        if _MATCH_ID_RE.match(stem) is None:
            continue
        entry = {"video": videos[stem], "bas": bas[stem]}
        if stem in gsr:
            entry["gsr"] = gsr[stem]
        matches[stem] = entry

    if not matches:
        raise SoccerTrackDataError(
            f"No SoccerTrack v2 matches found in {root} (found {len(videos)} video(s), "
            f"{len(bas)} BAS file(s)). {_download_hint(root)}"
        )
    assert_no_video_leakage(_group_by_official_split(matches))
    return matches


def resolve_soccertrack_split(
    video_ids: Iterable[str],
    seed: int = 42,
) -> tuple[SplitAssignment, str]:
    """Assign half-level video ids to splits by match, never splitting a match.

    Returns the official 6/2/2 split (source ``"official"``) when all ten official
    matches are present; otherwise a seeded ``VideoSplitter`` split over the
    available matches (source ``"video_splitter_subset"``) with ~20% test and val.
    """
    vids = sorted(set(video_ids))
    by_match: dict[str, list[str]] = {}
    for vid in vids:
        by_match.setdefault(soccertrack_match_id(vid), []).append(vid)

    official = OFFICIAL_SOCCERTRACK_V2_SPLIT
    official_ids = set(official.train) | set(official.val) | set(official.test)
    if official_ids <= set(by_match):
        split = _group_by_official_split(v for v in vids if soccertrack_match_id(v) in official_ids)
        assert_no_video_leakage(split)
        return split, "official"

    n = len(by_match)
    if n < 2:
        raise ValueError(
            f"Need SoccerTrack v2 videos from at least 2 matches for a leak-free split, got {n}."
        )
    test_n = max(1, round(n * 0.2))
    val_n = round(n * 0.2) if n - test_n - round(n * 0.2) >= 1 else 0
    match_split = VideoSplitter.split(
        sorted(by_match), train_n=n - test_n - val_n, val_n=val_n, test_n=test_n, seed=seed
    )

    def expand(matches: Iterable[str]) -> list[str]:
        return sorted(v for m in matches for v in by_match[m])

    split = SplitAssignment(
        train=expand(match_split.train),
        val=expand(match_split.val),
        test=expand(match_split.test),
    )
    assert_no_video_leakage(split)
    return split, "video_splitter_subset"
