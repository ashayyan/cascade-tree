"""Unit tests for slicer, encoders, and croppers."""

from __future__ import annotations

import builtins
import math
import sys
import types
from contextlib import nullcontext

import numpy as np
import pytest

from cascadetree.device import DeviceInfo
from cascadetree.ingest.croppers import (
    BaseCropper,
    BBoxCropper,
    CropBox,
    FullFrameCropper,
    GridCropper,
    mask_subject_box,
)
from cascadetree.ingest.encoders import (
    BaseEncoder,
    DummyEncoder,
    SigLIP2Encoder,
    VJEPA2Encoder,
    build_encoder,
)
from cascadetree.ingest.slicer import WindowSpec, compute_windows, extract_window_frames


def _block_imports(monkeypatch: pytest.MonkeyPatch, blocked: set[str]) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked:
            raise ImportError(f"Blocked import: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def _make_fake_torch_and_transformers(embed_dim: int, mode: str):
    """Build lightweight fake torch + transformers modules for offline encoder tests."""
    state: dict = {
        "autocast_calls": [],
        "to_device": None,
        "eval_called": False,
        "processor_calls": 0,
    }

    class FakeTensor:
        def __init__(self, data: np.ndarray, device: str = "cpu", dtype: str = "float32"):
            self._data = np.asarray(data, dtype=np.float32)
            self.device = device
            self.dtype = dtype

        @property
        def ndim(self) -> int:
            return self._data.ndim

        def mean(self, dim: int) -> "FakeTensor":
            return FakeTensor(self._data.mean(axis=dim), device=self.device, dtype=self.dtype)

        def to(self, *args, **kwargs) -> "FakeTensor":
            dev = kwargs.get("device", self.device)
            dt = kwargs.get("dtype", self.dtype)
            if args:
                if isinstance(args[0], str):
                    dev = args[0]
                else:
                    dt = args[0]
            return FakeTensor(self._data, device=dev, dtype=dt)

        def detach(self) -> "FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._data.copy()

    class FakeAutocast:
        def __init__(self, device_type: str, dtype: object, enabled: bool = True):
            state["autocast_calls"].append((device_type, dtype, enabled))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "torch.bfloat16"
    fake_torch.float16 = "torch.float16"
    fake_torch.float32 = "torch.float32"
    fake_torch.inference_mode = lambda: nullcontext()
    fake_torch.autocast = FakeAutocast

    class FakeSigLIPModel:
        def __init__(self):
            self.config = types.SimpleNamespace(
                vision_config=types.SimpleNamespace(projection_dim=embed_dim)
            )

        def to(self, device: str):
            state["to_device"] = device
            return self

        def eval(self):
            state["eval_called"] = True
            return self

        def get_image_features(self, **inputs):
            batch_vals = inputs["pixel_values"]._data
            # Produce distinct deterministic vectors per frame from channel means.
            means = batch_vals.mean(axis=(1, 2, 3))[:, np.newaxis]
            basis = np.arange(1, embed_dim + 1, dtype=np.float32)[np.newaxis, :]
            return FakeTensor(means * basis)

    class FakeSigLIPProcessor:
        def __call__(self, images, return_tensors="pt"):
            state["processor_calls"] += 1
            stacked = np.stack([np.asarray(im, dtype=np.float32) for im in images], axis=0)
            return {"pixel_values": FakeTensor(stacked)}

    class FakeVJEPAModel:
        def __init__(self):
            self.config = types.SimpleNamespace(hidden_size=embed_dim)

        def to(self, device: str):
            state["to_device"] = device
            return self

        def eval(self):
            state["eval_called"] = True
            return self

        def get_vision_features(self, **inputs):
            clip_vals = inputs["pixel_values_videos"]._data
            means = clip_vals.mean(axis=(1, 2, 3, 4))[:, np.newaxis]
            basis = np.arange(1, embed_dim + 1, dtype=np.float32)[np.newaxis, :]
            # Return 3D (B, tokens, D) to exercise token mean pooling.
            tokens = np.repeat((means * basis)[:, np.newaxis, :], 4, axis=1)
            return types.SimpleNamespace(last_hidden_state=FakeTensor(tokens))

    class FakeVJEPAProcessor:
        def __call__(self, videos, return_tensors="pt"):
            state["processor_calls"] += 1
            stacked = np.stack([np.asarray(v, dtype=np.float32) for v in videos], axis=0)
            return {"pixel_values_videos": FakeTensor(stacked)}

    fake_transformers = types.ModuleType("transformers")
    if mode == "siglip2":
        fake_transformers.AutoProcessor = types.SimpleNamespace(
            from_pretrained=lambda model_id: FakeSigLIPProcessor()
        )
        fake_transformers.AutoModel = types.SimpleNamespace(
            from_pretrained=lambda model_id: FakeSigLIPModel()
        )
    else:
        fake_transformers.AutoVideoProcessor = types.SimpleNamespace(
            from_pretrained=lambda model_id: FakeVJEPAProcessor()
        )
        fake_transformers.AutoModel = types.SimpleNamespace(
            from_pretrained=lambda model_id: FakeVJEPAModel()
        )

    return fake_torch, fake_transformers, state


# ---------------------------------------------------------------------------
# Slicer tests
# ---------------------------------------------------------------------------


def test_compute_windows_standard_10s():
    windows = compute_windows(duration_s=10.0, window_s=2.0, stride_s=0.5)
    assert len(windows) == 17
    assert [w.window_idx for w in windows] == list(range(17))
    assert windows[0] == WindowSpec(window_idx=0, start_s=0.0, end_s=2.0)
    assert windows[-1] == WindowSpec(window_idx=16, start_s=8.0, end_s=10.0)
    assert all(w.end_s > w.start_s for w in windows)
    assert all(math.isclose(w.duration_s, 2.0) for w in windows)
    starts = [w.start_s for w in windows]
    assert len(starts) == len(set(starts))


def test_compute_windows_non_divisible_covers_tail_without_duplicates():
    windows = compute_windows(duration_s=10.2, window_s=2.0, stride_s=0.5)
    assert len(windows) == 18
    assert windows[-2] == WindowSpec(window_idx=16, start_s=8.0, end_s=10.0)
    assert windows[-1] == WindowSpec(window_idx=17, start_s=8.5, end_s=10.2)
    assert all(w.end_s > w.start_s for w in windows)


@pytest.mark.parametrize("duration_s", [0.4, 1.2, 2.0])
def test_compute_windows_short_video_single_window(duration_s: float):
    windows = compute_windows(duration_s=duration_s, window_s=2.0, stride_s=0.5)
    assert windows == [WindowSpec(window_idx=0, start_s=0.0, end_s=duration_s)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration_s": 0.0},
        {"duration_s": -1.0},
        {"duration_s": float("nan")},
        {"duration_s": float("inf")},
        {"duration_s": 5.0, "window_s": 0.0},
        {"duration_s": 5.0, "window_s": -2.0},
        {"duration_s": 5.0, "window_s": float("inf")},
        {"duration_s": 5.0, "stride_s": 0.0},
        {"duration_s": 5.0, "stride_s": -0.5},
        {"duration_s": 5.0, "stride_s": float("nan")},
    ],
)
def test_compute_windows_invalid_params(kwargs: dict):
    with pytest.raises(ValueError):
        compute_windows(**kwargs)


def test_extract_window_frames_missing_cv2_raises(monkeypatch: pytest.MonkeyPatch, tmp_path):
    _block_imports(monkeypatch, {"cv2"})
    monkeypatch.delitem(sys.modules, "cv2", raising=False)
    win = WindowSpec(0, 0.0, 2.0)
    with pytest.raises(RuntimeError, match="cv2"):
        extract_window_frames(tmp_path / "video.mp4", win, num_frames=4)


def test_extract_window_frames_invalid_args(tmp_path):
    with pytest.raises(ValueError, match="num_frames"):
        extract_window_frames(tmp_path / "video.mp4", WindowSpec(0, 0.0, 1.0), num_frames=0)
    with pytest.raises(ValueError, match="window bounds"):
        extract_window_frames(tmp_path / "video.mp4", WindowSpec(0, 2.0, 1.0), num_frames=4)
    with pytest.raises(ValueError, match="window bounds"):
        extract_window_frames(tmp_path / "video.mp4", WindowSpec(0, -1.0, 1.0), num_frames=4)


def test_extract_window_frames_mocked_cv2_rgb_order(monkeypatch: pytest.MonkeyPatch, tmp_path):
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake")

    seen_positions: list[int] = []

    class FakeCapture:
        def __init__(self, path: str):
            self._pos = 0
            self._released = False

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == 5:  # CAP_PROP_FPS
                return 10.0
            if prop == 7:  # CAP_PROP_FRAME_COUNT
                return 50.0
            return 0.0

        def set(self, prop: int, val: float) -> bool:
            if prop == 1:  # CAP_PROP_POS_FRAMES
                self._pos = int(val)
                seen_positions.append(self._pos)
            return True

        def read(self):
            # BGR frame where B=pos, G=50, R=200
            frame = np.zeros((4, 6, 3), dtype=np.uint8)
            frame[..., 0] = self._pos
            frame[..., 1] = 50
            frame[..., 2] = 200
            return True, frame

        def release(self) -> None:
            self._released = True

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.CAP_PROP_FPS = 5
    fake_cv2.CAP_PROP_FRAME_COUNT = 7
    fake_cv2.CAP_PROP_POS_FRAMES = 1
    fake_cv2.CAP_PROP_POS_MSEC = 0
    fake_cv2.COLOR_BGR2RGB = 4
    fake_cv2.COLOR_GRAY2RGB = 8
    fake_cv2.VideoCapture = FakeCapture
    fake_cv2.cvtColor = lambda img, code: img[..., ::-1].copy()

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    frames = extract_window_frames(video_file, WindowSpec(0, 1.0, 2.0), num_frames=3)
    assert frames.shape == (3, 4, 6, 3)
    assert frames.dtype == np.uint8
    assert seen_positions == [10, 15, 20]
    # Verify BGR -> RGB conversion (R=200, G=50, B=frame_idx).
    assert frames[0, 0, 0].tolist() == [200, 50, 10]
    assert frames[1, 0, 0].tolist() == [200, 50, 15]
    assert frames[2, 0, 0].tolist() == [200, 50, 20]


# ---------------------------------------------------------------------------
# Encoder tests
# ---------------------------------------------------------------------------


def test_dummy_encoder_determinism_norm_and_sensitivity():
    enc_a = DummyEncoder(dim=32, seed=7)
    enc_b = DummyEncoder(dim=32, seed=7)
    enc_c = DummyEncoder(dim=32, seed=99)
    assert isinstance(enc_a, BaseEncoder)
    assert enc_a.name == "dummy"
    assert enc_a.dim == 32

    assert enc_a.encode_windows([]).shape == (0, 32)

    w_zeros = np.zeros((4, 16, 16, 3), dtype=np.uint8)
    w_bright = np.full((4, 16, 16, 3), 220, dtype=np.uint8)
    w_split = np.zeros((4, 16, 16, 3), dtype=np.uint8)
    w_split[:, :8, :8, 0] = 255
    w_motion = np.zeros((4, 16, 16, 3), dtype=np.uint8)
    w_motion[-1, :, :, :] = 255

    emb_a = enc_a.encode_windows([w_zeros, w_bright, w_split, w_motion])
    emb_b = enc_b.encode_windows([w_zeros, w_bright, w_split, w_motion])
    emb_c = enc_c.encode_windows([w_zeros, w_bright, w_split, w_motion])

    assert emb_a.shape == (4, 32)
    assert emb_a.dtype == np.float32
    np.testing.assert_array_equal(emb_a, emb_b)
    assert not np.allclose(emb_a, emb_c)

    norms = np.linalg.norm(emb_a, axis=1)
    np.testing.assert_allclose(norms, np.ones(4, dtype=np.float32), atol=1e-5)

    # Different inputs must produce distinct embeddings.
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.allclose(emb_a[i], emb_a[j])


def test_build_encoder_factory():
    dummy = build_encoder("dummy", dim=24, seed=3)
    assert isinstance(dummy, DummyEncoder)
    assert dummy.dim == 24

    siglip = build_encoder("SigLIP2", device="cpu", batch_size=16)
    assert isinstance(siglip, SigLIP2Encoder)
    assert siglip.device == "cpu"
    assert siglip.batch_size == 16

    vjepa = build_encoder("vjepa2", device="rocm", batch_size=4)
    assert isinstance(vjepa, VJEPA2Encoder)
    assert vjepa.device == "rocm"
    assert vjepa.batch_size == 4

    with pytest.raises(ValueError, match="Unknown encoder"):
        build_encoder("clip-unknown")


@pytest.mark.parametrize("encoder_cls", [SigLIP2Encoder, VJEPA2Encoder])
def test_heavy_encoders_lazy_import_and_device_wiring(
    monkeypatch: pytest.MonkeyPatch, encoder_cls
):
    _block_imports(monkeypatch, {"torch", "transformers"})
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "transformers", raising=False)

    resolved_requests: list[str] = []
    expected_info = DeviceInfo(
        backend="rocm",
        torch_device="cuda",
        dtype="bfloat16",
        name="AMD Radeon RX 7900 XT",
    )

    def fake_resolve(requested: str = "auto"):
        resolved_requests.append(requested)
        return expected_info

    monkeypatch.setattr("cascadetree.ingest.encoders.resolve_device", fake_resolve)

    enc = encoder_cls(device="rocm")
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert resolved_requests == []

    # Empty input returns early without loading torch/transformers.
    empty = enc.encode_windows([])
    assert empty.shape == (0, enc.dim)
    assert "torch" not in sys.modules

    # Device resolution is wired through resolve_device.
    assert enc.device_info == expected_info
    assert resolved_requests == ["rocm"]

    # Non-empty encode fails cleanly with RuntimeError when torch/transformers are absent.
    sample = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="PyTorch"):
        enc.encode_windows([sample])


@pytest.mark.parametrize(
    ("backend", "torch_device", "dtype_str", "expected_autocast_dtype", "expected_enabled"),
    [
        ("rocm", "cuda", "bfloat16", "torch.bfloat16", True),
        ("cuda", "cuda", "bfloat16", "torch.bfloat16", True),
        ("mps", "mps", "float16", "torch.float16", True),
        ("cpu", "cpu", "float32", "torch.float32", False),
    ],
)
def test_siglip2_encode_windows_autocast_and_pooling(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    torch_device: str,
    dtype_str: str,
    expected_autocast_dtype: str,
    expected_enabled: bool,
):
    fake_torch, fake_transformers, state = _make_fake_torch_and_transformers(
        embed_dim=8, mode="siglip2"
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        "cascadetree.ingest.encoders.resolve_device",
        lambda requested="auto": DeviceInfo(
            backend=backend, torch_device=torch_device, dtype=dtype_str, name="Mock"
        ),
    )

    enc = SigLIP2Encoder(device=backend, batch_size=2)
    w1 = np.full((3, 4, 4, 3), 10, dtype=np.uint8)
    w2 = np.full((2, 4, 4, 3), 200, dtype=np.uint8)
    out = enc.encode_windows([w1, w2])

    assert out.shape == (2, 8)
    assert out.dtype == np.float32
    assert state["to_device"] == torch_device
    assert state["eval_called"] is True
    assert state["processor_calls"] == 3  # 5 frames total, batch_size=2
    assert all(
        call == (torch_device, expected_autocast_dtype, expected_enabled)
        for call in state["autocast_calls"]
    )
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-5)


def test_vjepa2_encode_windows_mocked(monkeypatch: pytest.MonkeyPatch):
    fake_torch, fake_transformers, state = _make_fake_torch_and_transformers(
        embed_dim=12, mode="vjepa2"
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        "cascadetree.ingest.encoders.resolve_device",
        lambda requested="auto": DeviceInfo(
            backend="rocm", torch_device="cuda", dtype="bfloat16", name="Mock ROCm"
        ),
    )

    enc = VJEPA2Encoder(device="rocm", batch_size=1)
    w1 = np.full((4, 6, 6, 3), 50, dtype=np.uint8)
    w2 = np.full((4, 6, 6, 3), 150, dtype=np.uint8)
    out = enc.encode_windows([w1, w2])

    assert out.shape == (2, 12)
    assert out.dtype == np.float32
    assert state["to_device"] == "cuda"
    assert state["eval_called"] is True
    assert state["processor_calls"] == 2
    assert state["autocast_calls"] == [
        ("cuda", "torch.bfloat16", True),
        ("cuda", "torch.bfloat16", True),
    ]
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-5)


# ---------------------------------------------------------------------------
# Cropper tests
# ---------------------------------------------------------------------------


def test_full_frame_cropper():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    boxes = FullFrameCropper().propose(frame)
    assert boxes == [CropBox(x1=0, y1=0, x2=64, y2=48, label="frame", score=1.0)]


def test_grid_cropper_partition_and_overlap():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    boxes = GridCropper(rows=2, cols=2, overlap_frac=0.0).propose(frame)
    assert len(boxes) == 4
    assert boxes[0] == CropBox(0, 0, 100, 50, label="grid_0_0", score=1.0)
    assert boxes[1] == CropBox(100, 0, 200, 50, label="grid_0_1", score=1.0)
    assert boxes[2] == CropBox(0, 50, 100, 100, label="grid_1_0", score=1.0)
    assert boxes[3] == CropBox(100, 50, 200, 100, label="grid_1_1", score=1.0)

    overlap_boxes = GridCropper(rows=2, cols=2, overlap_frac=0.2).propose(frame)
    assert overlap_boxes[0] == CropBox(0, 0, 110, 55, label="grid_0_0", score=1.0)
    assert overlap_boxes[3] == CropBox(90, 45, 200, 100, label="grid_1_1", score=1.0)

    with pytest.raises(ValueError):
        GridCropper(rows=0, cols=2)
    with pytest.raises(ValueError):
        GridCropper(rows=2, cols=2, overlap_frac=1.0)
    with pytest.raises(ValueError):
        GridCropper(rows=2, cols=2, overlap_frac=-0.1)


def test_bbox_cropper_modes():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    b1 = CropBox(5, 5, 20, 20, label="player", score=0.9)
    b2 = CropBox(30, 10, 50, 40, label="ball", score=0.8)

    # Static precomputed list.
    static_cropper = BBoxCropper(boxes=[b1, b2])
    assert static_cropper.propose(frame) == [b1, b2]
    assert static_cropper.propose(frame) == [b1, b2]

    # Per-frame sequence.
    seq_cropper = BBoxCropper(boxes=[[b1], [b2]])
    assert seq_cropper.propose(frame) == [b1]
    assert seq_cropper.propose(frame) == [b2]
    assert seq_cropper.propose(frame) == []

    # Per-frame mapping.
    map_cropper = BBoxCropper(boxes={0: [b1], 2: [b2]})
    assert map_cropper.propose(frame, frame_idx=2) == [b2]
    assert map_cropper.propose(frame, frame_idx=1) == []

    # Callable detector.
    det_cropper = BBoxCropper(detector=lambda f: [CropBox(0, 0, f.shape[1] // 2, f.shape[0] // 2)])
    assert det_cropper.propose(frame) == [CropBox(0, 0, 40, 30)]

    # Invalid construction.
    with pytest.raises(ValueError):
        BBoxCropper()
    with pytest.raises(ValueError):
        BBoxCropper(boxes=[b1], detector=lambda f: [b1])


def test_crop_and_pad_clamping_and_immutability():
    frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    snapshot = frame.copy()

    interior = CropBox(20, 30, 40, 50)
    crop = BaseCropper.crop_and_pad(frame, interior, pad_frac=0.1)
    # Width=20 -> pad=2 -> [18:42] (24); Height=20 -> pad=2 -> [28:52] (24).
    assert crop.shape == (24, 24, 3)
    np.testing.assert_array_equal(crop, frame[28:52, 18:42])
    crop[:] = 0
    np.testing.assert_array_equal(frame, snapshot)

    # Edge/out-of-bounds clamping.
    edge_box = CropBox(-5, 90, 15, 120)
    edge_crop = BaseCropper.crop_and_pad(frame, edge_box, pad_frac=0.2)
    # x: -5-4 clamped to 0, 15+4=19; y: 90-6=84, 120+6 clamped to 100.
    assert edge_crop.shape == (16, 19, 3)
    np.testing.assert_array_equal(edge_crop, frame[84:100, 0:19])


def test_mask_subject_box_zeroes_interior_without_mutating():
    frame = np.full((60, 80, 3), 180, dtype=np.uint8)
    original = frame.copy()
    box = CropBox(20, 10, 50, 40)

    masked = mask_subject_box(frame, box, fill_value=0)
    assert masked.shape == frame.shape
    np.testing.assert_array_equal(frame, original)
    assert int(masked[10:40, 20:50, :].sum()) == 0
    assert int(masked[0:10, :, :].min()) == 180
    assert int(masked[40:60, :, :].min()) == 180
    assert int(masked[:, 0:20, :].min()) == 180
    assert int(masked[:, 50:80, :].min()) == 180

    filled = mask_subject_box(frame, CropBox(-10, -5, 10, 15), fill_value=77)
    assert int(filled[0:15, 0:10, :].min()) == 77
    assert int(filled[0:15, 0:10, :].max()) == 77
    assert int(filled[15:, :, :].min()) == 180
