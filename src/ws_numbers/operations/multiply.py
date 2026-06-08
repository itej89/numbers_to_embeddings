"""LearnedMultiply — decodes a*b from embedding pairs."""

import torch
import torch.nn as nn
from torch import Tensor


class LearnedMultiply(nn.Module):
    """MLP decoder: (e(a), e(b)) → e(a*b)."""

    def __init__(self, dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, e_a: Tensor, e_b: Tensor) -> Tensor:
        return self.net(torch.cat([e_a, e_b], dim=-1))
