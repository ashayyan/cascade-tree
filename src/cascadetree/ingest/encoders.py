"""Pluggable frozen vision/video encoders with lazy GPU/framework imports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from cascadetree.device import DeviceInfo, resolve_device

_DUMMY_FEATURE_DIM = 31


def _l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, np.float32(eps))


def _normalize_window_array(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :, np.newaxis]
    elif arr.ndim == 3:
        arr = arr[np.newaxis, :, :, :]
    elif arr.ndim != 4:
        raise ValueError(
            f"Expected frame/window array with 2, 3, or 4 dimensions, got shape {arr.shape}."
        )
    if any(dim <= 0 for dim in arr.shape):
        raise ValueError(f"Window array dimensions must be non-empty, got shape {arr.shape}.")
    return arr


def _ensure_three_channels(arr: np.ndarray) -> np.ndarray:
    channels = arr.shape[-1]
    if channels == 3:
        return arr
    if channels == 1:
        return np.repeat(arr, 3, axis=-1)
    if channels > 3:
        return arr[..., :3]
    pad = np.zeros((*arr.shape[:-1], 3 - channels), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=-1)


def _infer_siglip2_dim(model_id: str) -> int:
    lower = model_id.lower()
    if "giant" in lower:
        return 1536
    if "so400m" in lower:
        return 1152
    if "large" in lower:
        return 1024
    return 768


def _infer_vjepa2_dim(model_id: str) -> int:
    lower = model_id.lower()
    if "vitg" in lower:
        return 1408
    if "vith" in lower:
        return 1280
    return 1024


def _resolve_torch_dtype(torch_module: Any, dtype_name: str) -> Any:
    if dtype_name == "bfloat16":
        return torch_module.bfloat16
    if dtype_name == "float16":
        return torch_module.float16
    return torch_module.float32


def _extract_embedding_tensor(output: Any) -> Any:
    if hasattr(output, "detach"):
        tensor = output
    elif hasattr(output, "pooler_output") and output.pooler_output is not None:
        tensor = output.pooler_output
    elif hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        tensor = output.last_hidden_state
    else:
        raise RuntimeError(f"Unsupported encoder output type: {type(output).__name__}")

    if tensor.ndim == 3:
        tensor = tensor.mean(dim=1)
    return tensor


def _move_inputs_to_device(inputs: Any, torch_device: str) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in dict(inputs).items():
        if hasattr(value, "to"):
            moved[key] = value.to(torch_device)
        else:
            moved[key] = value
    return moved


def _window_summary_features(window: np.ndarray) -> np.ndarray:
    arr = _ensure_three_channels(_normalize_window_array(window))
    x = arr.astype(np.float32, copy=False) / np.float32(255.0)

    axes = (0, 1, 2)
    g_mean = x.mean(axis=axes)
    g_std = x.std(axis=axes)
    g_min = x.min(axis=axes)
    g_max = x.max(axis=axes)

    _, h, w, _ = x.shape
    mid_h = max(1, h // 2)
    mid_w = max(1, w // 2)
    quads = (
        x[:, :mid_h, :mid_w, :],
        x[:, :mid_h, w - mid_w :, :],
        x[:, h - mid_h :, :mid_w, :],
        x[:, h - mid_h :, w - mid_w :, :],
    )
    quad_means = [q.mean(axis=axes) for q in quads]

    if x.shape[0] > 1:
        diff = x[-1] - x[0]
        d_mean = diff.mean(axis=(0, 1))
        d_std = diff.std(axis=(0, 1))
    else:
        d_mean = np.zeros(3, dtype=np.float32)
        d_std = np.zeros(3, dtype=np.float32)

    bias = np.array([1.0], dtype=np.float32)
    return np.concatenate([g_mean, g_std, g_min, g_max, *quad_means, d_mean, d_std, bias]).astype(
        np.float32, copy=False
    )


class BaseEncoder(ABC):
    """Abstract interface for frozen frame/video-window encoders."""

    name: str
    dim: int

    @abstractmethod
    def encode_windows(self, frames: list[np.ndarray]) -> np.ndarray:
        """Encode a batch of video windows into ``(N, dim)`` L2-normalized float32 vectors."""


class DummyEncoder(BaseEncoder):
    """Deterministic offline encoder for fast unit tests without GPU or ML deps."""

    def __init__(self, dim: int = 64, seed: int = 0) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be an integer >= 1, got {dim!r}.")
        self.name = "dummy"
        self.dim = int(dim)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self._proj = rng.standard_normal((_DUMMY_FEATURE_DIM, self.dim)).astype(np.float32)

    def encode_windows(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, self.dim), dtype=np.float32)
        feats = np.stack([_window_summary_features(w) for w in frames], axis=0)
        projected = feats @ self._proj
        return _l2_normalize(projected)


class SigLIP2Encoder(BaseEncoder):
    """Lazy-loaded SigLIP 2 image encoder that mean-pools frames per window."""

    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-384",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}.")
        self.name = "siglip2"
        self.model_id = model_id
        self.device = device
        self.batch_size = int(batch_size)
        self.dim = _infer_siglip2_dim(model_id)
        self._device_info: DeviceInfo | None = None
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None

    @property
    def device_info(self) -> DeviceInfo:
        """Lazily resolve and cache execution backend info."""
        if self._device_info is None:
            self._device_info = resolve_device(self.device)
        return self._device_info

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        info = self.device_info
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SigLIP2Encoder requires PyTorch and transformers. "
                "Install cascadetree[vision]."
            ) from exc

        processor = AutoProcessor.from_pretrained(self.model_id)
        model = AutoModel.from_pretrained(self.model_id)
        model = model.to(info.torch_device)
        model.eval()

        config = getattr(model, "config", None)
        vision_cfg = getattr(config, "vision_config", None)
        for candidate in (
            getattr(vision_cfg, "projection_dim", None),
            getattr(vision_cfg, "hidden_size", None),
            getattr(config, "projection_dim", None),
        ):
            if isinstance(candidate, int) and candidate > 0:
                self.dim = candidate
                break

        self._torch = torch
        self._processor = processor
        self._model = model

    def encode_windows(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        torch = self._torch
        info = self.device_info
        torch_dtype = _resolve_torch_dtype(torch, info.dtype)

        flat_frames: list[np.ndarray] = []
        counts: list[int] = []
        for window in frames:
            arr = _ensure_three_channels(_normalize_window_array(window)).astype(
                np.uint8, copy=False
            )
            counts.append(arr.shape[0])
            for t in range(arr.shape[0]):
                flat_frames.append(arr[t])

        batches: list[np.ndarray] = []
        use_autocast = info.dtype != "float32"
        with torch.inference_mode():
            for start in range(0, len(flat_frames), self.batch_size):
                batch = flat_frames[start : start + self.batch_size]
                inputs = _move_inputs_to_device(
                    self._processor(images=batch, return_tensors="pt"),
                    info.torch_device,
                )
                with torch.autocast(
                    device_type=info.torch_device,
                    dtype=torch_dtype,
                    enabled=use_autocast,
                ):
                    if hasattr(self._model, "get_image_features"):
                        output = self._model.get_image_features(**inputs)
                    else:
                        output = self._model(**inputs)
                tensor = _extract_embedding_tensor(output)
                batches.append(tensor.detach().to("cpu", dtype=torch.float32).numpy())

        all_embs = np.concatenate(batches, axis=0)
        window_embs: list[np.ndarray] = []
        offset = 0
        for count in counts:
            window_embs.append(all_embs[offset : offset + count].mean(axis=0))
            offset += count
        return _l2_normalize(np.stack(window_embs, axis=0))


class VJEPA2Encoder(BaseEncoder):
    """Lazy-loaded V-JEPA 2 video clip encoder."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str = "auto",
        batch_size: int = 8,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}.")
        self.name = "vjepa2"
        self.model_id = model_id
        self.device = device
        self.batch_size = int(batch_size)
        self.dim = _infer_vjepa2_dim(model_id)
        self._device_info: DeviceInfo | None = None
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None

    @property
    def device_info(self) -> DeviceInfo:
        """Lazily resolve and cache execution backend info."""
        if self._device_info is None:
            self._device_info = resolve_device(self.device)
        return self._device_info

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        info = self.device_info
        try:
            import torch  # type: ignore[import-not-found]
            import transformers  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "VJEPA2Encoder requires PyTorch and transformers. "
                "Install cascadetree[vision]."
            ) from exc

        processor_cls = getattr(transformers, "AutoVideoProcessor", None) or getattr(
            transformers, "AutoProcessor"
        )
        processor = processor_cls.from_pretrained(self.model_id)
        model = transformers.AutoModel.from_pretrained(self.model_id)
        model = model.to(info.torch_device)
        model.eval()

        config = getattr(model, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            self.dim = hidden_size

        self._torch = torch
        self._processor = processor
        self._model = model

    def encode_windows(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty((0, self.dim), dtype=np.float32)

        self._ensure_loaded()
        torch = self._torch
        info = self.device_info
        torch_dtype = _resolve_torch_dtype(torch, info.dtype)

        clips = [
            _ensure_three_channels(_normalize_window_array(window)).astype(np.uint8, copy=False)
            for window in frames
        ]

        batches: list[np.ndarray] = []
        use_autocast = info.dtype != "float32"
        with torch.inference_mode():
            for start in range(0, len(clips), self.batch_size):
                batch_clips = clips[start : start + self.batch_size]
                try:
                    raw_inputs = self._processor(videos=batch_clips, return_tensors="pt")
                except TypeError:
                    raw_inputs = self._processor(batch_clips, return_tensors="pt")
                inputs = _move_inputs_to_device(raw_inputs, info.torch_device)

                with torch.autocast(
                    device_type=info.torch_device,
                    dtype=torch_dtype,
                    enabled=use_autocast,
                ):
                    if hasattr(self._model, "get_vision_features"):
                        output = self._model.get_vision_features(**inputs)
                    else:
                        output = self._model(**inputs)
                tensor = _extract_embedding_tensor(output)
                batches.append(tensor.detach().to("cpu", dtype=torch.float32).numpy())

        return _l2_normalize(np.concatenate(batches, axis=0))


def build_encoder(name: str, device: str = "auto", **kwargs: Any) -> BaseEncoder:
    """Factory for constructing an encoder by name.

    Supported names: ``"dummy"``, ``"siglip2"``, ``"vjepa2"``.
    """
    key = name.strip().lower()
    if key == "dummy":
        return DummyEncoder(**kwargs)
    if key == "siglip2":
        return SigLIP2Encoder(device=device, **kwargs)
    if key == "vjepa2":
        return VJEPA2Encoder(device=device, **kwargs)
    raise ValueError(
        f"Unknown encoder {name!r}; expected one of: dummy, siglip2, vjepa2."
    )
