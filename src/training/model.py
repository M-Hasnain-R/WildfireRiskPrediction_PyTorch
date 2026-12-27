"""Small fully connected neural network for two-class wildfire detection."""

from __future__ import annotations

import torch
from torch import nn


class WildfireRiskModel(nn.Module):
    """MLP: 10 input features -> 16 -> 8 -> 2 output logits."""

    def __init__(
        self,
        input_features: int = 10,
        hidden1: int = 16,
        hidden2: int = 8,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if min(input_features, hidden1, hidden2, num_classes) <= 0:
            raise ValueError("All layer dimensions must be positive integers.")

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return two raw class scores (logits) for each input row."""
        return self.network(features)
