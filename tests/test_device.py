import builtins

import pytest

from cascadetree import DeviceInfo, __version__, resolve_device as top_level_resolve_device
from cascadetree.device import resolve_device


def _make_fake_torch(
    *,
    hip=None,
    cuda_version=None,
    cuda_available=False,
    device_name="Fake GPU",
    has_mps=False,
    mps_available=False,
):
    class FakeVersion:
        pass

    FakeVersion.hip = hip
    FakeVersion.cuda = cuda_version

    class FakeCuda:
        @staticmethod
        def is_available():
            return cuda_available

        @staticmethod
        def get_device_name(idx=0):
            return device_name

    class FakeMps:
        @staticmethod
        def is_available():
            return mps_available

    class FakeBackends:
        pass

    backends = FakeBackends()
    if has_mps:
        backends.mps = FakeMps()

    class FakeTorch:
        version = FakeVersion()
        cuda = FakeCuda()

    FakeTorch.backends = backends
    return FakeTorch


def _block_torch_import(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def test_package_exports():
    assert __version__ == "0.1.0"
    assert top_level_resolve_device is resolve_device
    assert DeviceInfo(backend="cpu", torch_device="cpu", dtype="float32", name="CPU").backend == "cpu"


def test_resolve_cpu_explicit():
    info = resolve_device("cpu")
    assert info.backend == "cpu"
    assert info.torch_device == "cpu"
    assert info.dtype == "float32"
    assert info.name == "CPU"


def test_resolve_cpu_does_not_require_torch(monkeypatch):
    _block_torch_import(monkeypatch)
    info = resolve_device("cpu")
    assert info == DeviceInfo(backend="cpu", torch_device="cpu", dtype="float32", name="CPU")


def test_resolve_rocm_detection():
    fake_torch = _make_fake_torch(
        hip="6.2.41133",
        cuda_version=None,
        cuda_available=True,
        device_name="AMD Radeon RX 7900 XT",
    )
    info = resolve_device("rocm", _torch=fake_torch)
    assert info.backend == "rocm"
    assert info.torch_device == "cuda"
    assert info.dtype == "bfloat16"
    assert "7900 XT" in info.name


def test_resolve_rocm_missing_raises():
    fake_torch = _make_fake_torch(hip=None, cuda_version=None, cuda_available=False)
    with pytest.raises(RuntimeError, match="ROCm") as exc_info:
        resolve_device("rocm", _torch=fake_torch)
    assert "https://download.pytorch.org/whl/rocm6.2" in str(exc_info.value)


def test_resolve_cuda_detection():
    fake_torch = _make_fake_torch(
        hip=None,
        cuda_version="12.4",
        cuda_available=True,
        device_name="NVIDIA RTX 4090",
    )
    info = resolve_device("cuda", _torch=fake_torch)
    assert info.backend == "cuda"
    assert info.torch_device == "cuda"
    assert info.dtype == "bfloat16"
    assert "4090" in info.name


def test_resolve_cuda_rejects_rocm_build():
    fake_torch = _make_fake_torch(
        hip="6.2.41133",
        cuda_version="12.0",
        cuda_available=True,
        device_name="AMD Radeon RX 7900 XT",
    )
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda", _torch=fake_torch)


def test_resolve_cuda_missing_raises():
    fake_torch = _make_fake_torch(hip=None, cuda_version=None, cuda_available=False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda", _torch=fake_torch)


def test_resolve_mps_detection():
    fake_torch = _make_fake_torch(has_mps=True, mps_available=True)
    info = resolve_device("mps", _torch=fake_torch)
    assert info.backend == "mps"
    assert info.torch_device == "mps"
    assert info.dtype == "float16"
    assert info.name == "Apple MPS"


def test_resolve_mps_missing_raises():
    fake_torch = _make_fake_torch(has_mps=False, mps_available=False)
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device("mps", _torch=fake_torch)


def test_resolve_auto_prefers_rocm_over_cuda_and_mps():
    fake_torch = _make_fake_torch(
        hip="6.2.41133",
        cuda_version="12.0",
        cuda_available=True,
        device_name="AMD Radeon RX 7900 XT",
        has_mps=True,
        mps_available=True,
    )
    info = resolve_device("auto", _torch=fake_torch)
    assert info.backend == "rocm"
    assert info.torch_device == "cuda"
    assert info.dtype == "bfloat16"


def test_resolve_auto_prefers_cuda_over_mps():
    fake_torch = _make_fake_torch(
        hip=None,
        cuda_version="12.4",
        cuda_available=True,
        device_name="NVIDIA A100",
        has_mps=True,
        mps_available=True,
    )
    info = resolve_device("auto", _torch=fake_torch)
    assert info.backend == "cuda"
    assert info.torch_device == "cuda"
    assert info.dtype == "bfloat16"


def test_resolve_auto_selects_mps_when_no_gpu():
    fake_torch = _make_fake_torch(
        hip=None,
        cuda_version=None,
        cuda_available=False,
        has_mps=True,
        mps_available=True,
    )
    info = resolve_device("auto", _torch=fake_torch)
    assert info.backend == "mps"
    assert info.torch_device == "mps"
    assert info.dtype == "float16"


def test_resolve_auto_falls_back_to_cpu():
    fake_torch = _make_fake_torch(
        hip=None,
        cuda_version=None,
        cuda_available=False,
        has_mps=True,
        mps_available=False,
    )
    info = resolve_device("auto", _torch=fake_torch)
    assert info == DeviceInfo(backend="cpu", torch_device="cpu", dtype="float32", name="CPU")


def test_resolve_auto_falls_back_to_cpu_when_torch_missing(monkeypatch):
    _block_torch_import(monkeypatch)
    info = resolve_device("auto")
    assert info == DeviceInfo(backend="cpu", torch_device="cpu", dtype="float32", name="CPU")


@pytest.mark.parametrize(
    ("backend", "expected_fragment"),
    [
        ("rocm", "ROCm"),
        ("cuda", "PyTorch"),
        ("mps", "PyTorch"),
    ],
)
def test_resolve_explicit_accelerator_without_torch_raises(monkeypatch, backend, expected_fragment):
    _block_torch_import(monkeypatch)
    with pytest.raises(RuntimeError, match=expected_fragment) as exc_info:
        resolve_device(backend)
    if backend == "rocm":
        assert "https://download.pytorch.org/whl/rocm6.2" in str(exc_info.value)


@pytest.mark.parametrize("invalid_device", ["tpu", "", "CPU", "gpu", "rocm6.2"])
def test_resolve_invalid_device_raises_value_error(invalid_device):
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device(invalid_device)
