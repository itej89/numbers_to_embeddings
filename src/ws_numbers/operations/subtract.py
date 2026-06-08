"""LearnedSubtract — decodes ||a|-|b|| from magnitude embedding pairs.

Used by the dual-network signed arithmetic system (E-032).
The subtractor operates on magnitude embeddings only; sign is tracked externally.

Output: embedding of ||a| - |b||, i.e. the magnitude of the difference.
When |a| ≈ |b|, output norm → 0 (approaches zero vector) naturally.
"""

import torch
import torch.nn as nn
from torch import Tensor


class LearnedSubtract(nn.Module):
    """MLP decoder: (e(|a|), e(|b|)) → e(||a|-|b||).

    Learns the magnitude of cross-sign addition: when a and b have opposite
    signs, a+b = sign(larger) * ||a|-|b||. This network produces the
    magnitude embedding; the caller supplies the sign.
    """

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
        """e_a: embedding of larger magnitude, e_b: embedding of smaller magnitude."""
        return self.net(torch.cat([e_a, e_b], dim=-1))
