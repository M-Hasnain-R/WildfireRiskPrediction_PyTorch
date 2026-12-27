"""Automatic PyTorch device selection: CUDA GPU when available, otherwise CPU."""

from __future__ import annotations

import os

import torch


def get_device() -> torch.device:
    """Select a compute device, optionally controlled by WILDFIRE_DEVICE.

    WILDFIRE_DEVICE=auto (default): CUDA when available, otherwise CPU.
    WILDFIRE_DEVICE=cpu: force CPU.
    WILDFIRE_DEVICE=cuda: require a CUDA-capable PyTorch runtime.
    """
    preference = os.getenv("WILDFIRE_DEVICE", "auto").strip().lower()

    if preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("WILDFIRE_DEVICE must be one of: auto, cpu, cuda")

    cuda_available = torch.cuda.is_available()

    if preference == "cuda" and not cuda_available:
        raise RuntimeError(
            "WILDFIRE_DEVICE=cuda was requested, but torch.cuda.is_available() "
            "is False. Check the NVIDIA GPU, driver, and CUDA-enabled PyTorch build."
        )

    if preference == "cpu":
        device = torch.device("cpu")
    elif cuda_available:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {cuda_available}")
    print(f"Selected device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU memory: {props.total_memory / (1024 ** 3):.2f} GB")
    else:
        if torch.version.cuda is None:
            print("Note: this PyTorch installation does not include CUDA support.")
        else:
            print("Note: CUDA build is present, but CUDA is not available to this process.")
        print("Training will run on the local CPU.")

    return device
