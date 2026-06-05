"""ValueDecoder — predicts log10(|n| + 1) from an embedding.

Forces the embedder to produce DISTINCT vectors for different numbers,
preventing the saturation collapse seen in v1 (where tanh + division-only
loss caused e(100) ≈ e(10000) ≈ same vector).

v2 change: target changed from log1p(|n|) to log10(|n| + 1).
Rationale: log10 spreads [1, 10000] → [0, 4] uniformly across one decade per
unit, giving the value loss strong gradient signal across ALL scales.
log1p spread was [0, 9.2] with most gradient concentrated near 0 — weak signal
for large numbers where saturation was the actual problem.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LOG10 = torch.log(torch.tensor(10.0))


class ValueDecoder(nn.Module):
    """MLP: e(n) → log10(|n| + 1).

    Args:
        dim: Embedding dimension (must match NumberEmbedder.dim).
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, e: Tensor) -> Tensor:
        """Predict log10(|n| + 1) from embedding.

        Args:
            e: shape (d,) or (N, d).

        Returns:
            shape () or (N,).
        """
        return self.net(e).squeeze(-1)

    @staticmethod
    def target(n: Tensor) -> Tensor:
        """Compute log10(|n| + 1) — the regression target.

        Range examples:
            n=1      → 0.301
            n=10     → 1.041
            n=100    → 2.004
            n=1000   → 3.001
            n=10000  → 4.000
        Each decade spans ~1 unit — uniform gradient signal across all scales.
        """
        return torch.log10(n.abs() + 1.0)


def value_discrimination_loss(decoder: ValueDecoder, e: Tensor, n: Tensor) -> Tensor:
    """MSE between predicted and true log10(|n| + 1).

    Args:
        decoder: ValueDecoder instance.
        e: Embeddings, shape (N, d).
        n: Original numbers, shape (N,).

    Returns:
        Scalar MSE loss.
    """
    return F.mse_loss(decoder(e), ValueDecoder.target(n))
