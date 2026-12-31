"""Where the models run: on the CPU or on an Intel GPU."""

import os

import torch

DEVICE_VAR = "RAGDEMO_DEVICE"


def configured_device() -> str:
    """Device from RAGDEMO_DEVICE, or the CPU. Fail if the GPU is not there.

    It belongs to the machine and not to the pipeline, so it is not in config.toml.
    There is no silent change to the CPU, because its times would pass for GPU times.
    """
    device = os.environ.get(DEVICE_VAR, "cpu")
    if device not in ("cpu", "xpu"):
        raise ValueError(f"{DEVICE_VAR} is {device!r}, not cpu or xpu")
    if device == "xpu" and not torch.xpu.is_available():
        raise RuntimeError(f"{DEVICE_VAR} is xpu, and PyTorch finds no Intel GPU")
    return device
