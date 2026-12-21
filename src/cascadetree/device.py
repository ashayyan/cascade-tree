"""Multi-backend device resolver supporting ROCm, CUDA, MPS, and CPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Backend = Literal["rocm", "cuda", "mps", "cpu"]

_VALID_DEVICES = frozenset({"auto", "rocm", "cuda", "mps", "cpu"})
_ROCM_WHEEL_URL = "https://download.pytorch.org/whl/rocm6.2"


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved execution backend metadata."""

    backend: Backend
    torch_device: str
    dtype: str
    name: str


_CPU_DEVICE = DeviceInfo(backend="cpu", torch_device="cpu", dtype="float32", name="CPU")


def _detect_rocm(torch: Any) -> DeviceInfo | None:
    version = getattr(torch, "version", None)
    hip_version = getattr(version, "hip", None)
    cuda = getattr(torch, "cuda", None)
    if hip_version and cuda is not None and cuda.is_available():
        return DeviceInfo(
            backend="rocm",
            torch_device="cuda",
            dtype="bfloat16",
            name=cuda.get_device_name(0),
        )
    return None


def _detect_cuda(torch: Any) -> DeviceInfo | None:
    version = getattr(torch, "version", None)
    cuda_version = getattr(version, "cuda", None)
    hip_version = getattr(version, "hip", None)
    cuda = getattr(torch, "cuda", None)
    if cuda_version and not hip_version and cuda is not None and cuda.is_available():
        return DeviceInfo(
            backend="cuda",
            torch_device="cuda",
            dtype="bfloat16",
            name=cuda.get_device_name(0),
        )
    return None


def _detect_mps(torch: Any) -> DeviceInfo | None:
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return DeviceInfo(
            backend="mps",
            torch_device="mps",
            dtype="float16",
            name="Apple MPS",
        )
    return None


def resolve_device(requested: str = "auto", _torch: Any = None) -> DeviceInfo:
    """Resolve the compute backend for CascadeTree.

    Args:
        requested: One of ``"auto"``, ``"rocm"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
        _torch: Optional injected torch module/stub for testing.

    Returns:
        A ``DeviceInfo`` describing the selected backend, torch device string,
        preferred floating-point dtype, and human-readable device name.

    Raises:
        ValueError: If ``requested`` is not a supported backend selector.
        RuntimeError: If an explicitly requested accelerator backend is unavailable.
    """
    if requested not in _VALID_DEVICES:
        raise ValueError(
            f"Unsupported device {requested!r}; expected one of: auto, rocm, cuda, mps, cpu."
        )

    if requested == "cpu":
        return _CPU_DEVICE

    if _torch is None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            if requested == "auto":
                return _CPU_DEVICE
            if requested == "rocm":
                raise RuntimeError(
                    "ROCm backend requested, but ROCm-enabled PyTorch is not installed. "
                    f"Install it from {_ROCM_WHEEL_URL}."
                ) from exc
            raise RuntimeError(
                f"Requested device {requested!r} requires PyTorch, which is not installed."
            ) from exc
    else:
        torch = _torch

    if requested == "rocm":
        info = _detect_rocm(torch)
        if info is None:
            raise RuntimeError(
                "ROCm backend requested, but ROCm-enabled PyTorch or a compatible GPU is "
                f"not available. Install ROCm PyTorch from {_ROCM_WHEEL_URL}."
            )
        return info

    if requested == "cuda":
        info = _detect_cuda(torch)
        if info is None:
            raise RuntimeError(
                "CUDA backend requested, but CUDA-enabled PyTorch or a compatible GPU is "
                "not available."
            )
        return info

    if requested == "mps":
        info = _detect_mps(torch)
        if info is None:
            raise RuntimeError("MPS backend requested, but Apple MPS is not available.")
        return info

    # requested == "auto": rocm -> cuda -> mps -> cpu
    for detector in (_detect_rocm, _detect_cuda, _detect_mps):
        info = detector(torch)
        if info is not None:
            return info
    return _CPU_DEVICE
