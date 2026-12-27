"""Load the project's native pickle-serialized PyTorch model from MLflow."""

from __future__ import annotations

import mlflow.pytorch
import torch
from torch import nn


def load_pytorch_module_from_mlflow(model_uri: str, device: torch.device) -> tuple[nn.Module, str]:
    """Load a regular nn.Module. PT2 ExportedProgram artifacts are rejected clearly."""
    loaded = mlflow.pytorch.load_model(model_uri, map_location=device)
    if not isinstance(loaded, nn.Module):
        raise TypeError(
            "The MLflow URI still points to a PT2 ExportedProgram, not a regular nn.Module. "
            "Run `python -m src.training.relog_native_model` first, then retry. "
            f"Loaded object: {type(loaded).__module__}.{type(loaded).__name__}"
        )

    model = loaded.to(device)
    model.eval()
    loaded_format = f"native pickle nn.Module ({type(model).__name__})"
    return model, loaded_format
