"""The device is explicit, and both environments have the same packages."""

from pathlib import Path

import pytest
import torch

from ragdemo.device import DEVICE_VAR, configured_device

ROOT = Path(__file__).parents[1]


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Pretend that the GPU is there or not."""
    monkeypatch.setattr(torch.xpu, "is_available", lambda: request.param)


@pytest.mark.parametrize("gpu", [True], indirect=True)
def test_the_cpu_is_the_default_even_with_a_gpu(
    gpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DEVICE_VAR, raising=False)
    assert configured_device() == "cpu"


@pytest.mark.parametrize("gpu", [True], indirect=True)
def test_uses_the_gpu_when_asked(gpu: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_VAR, "xpu")
    assert configured_device() == "xpu"


@pytest.mark.parametrize("gpu", [False], indirect=True)
def test_a_missing_gpu_is_an_error(gpu: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_VAR, "xpu")
    with pytest.raises(RuntimeError, match="no Intel GPU"):
        configured_device()


def test_an_unknown_device_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEVICE_VAR, "cuda")
    with pytest.raises(ValueError, match="cuda"):
        configured_device()


def versions(name: str) -> dict[str, str]:
    """Package and version of every line of a lock file."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    pins = [line.split()[0].split("==") for line in lines if "==" in line.split(";")[0]]
    return {package: version for package, version in pins if package[0].isalnum()}


def test_both_environments_only_differ_in_pytorch() -> None:
    cpu, gpu = versions("requirements.txt"), versions("requirements-gpu.txt")
    assert set(cpu) <= set(gpu)
    assert {package for package in cpu if cpu[package] != gpu[package]} == {"torch"}
    assert gpu["torch"].split("+") == [cpu["torch"].split("+")[0], "xpu"]
