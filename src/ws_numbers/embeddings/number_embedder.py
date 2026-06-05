"""NumberEmbedder — maps scalar numbers to latent vectors.

FR-E-001: Accepts scalar or 1-D integer/float tensor; returns (d,) float tensor.
FR-E-002: Output is bounded per EmbeddingSpace: LayerNorm for FLAT, L2-norm for SPHERICAL.
FR-E-004: Embedding dimension d is configurable at construction time.

v2 change: replaced tanh output with LayerNorm.
Rationale: tanh saturates to ±1 for all large inputs, collapsing e(100) = e(10000).
LayerNorm normalises mean/variance across the d dimensions without a ±1 ceiling,
so large numbers can occupy distinct directions in ℝ^d.
"""

import torch
import torch.nn as nn
from torch import Tensor

from ws_numbers.embeddings.space import EmbeddingSpace, project


class NumberEmbedder(nn.Module):
    """MLP that maps a scalar number to a latent vector.

    Args:
        dim: Embedding dimension d.
        hidden: Hidden layer width.
        space: Geometry of the output space (FLAT or SPHERICAL).
    """

    def __init__(
        self,
        dim: int = 32,
        hidden: int = 128,
        space: EmbeddingSpace = EmbeddingSpace.FLAT,
        hyp_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.space = space
        self.hyp_scale = hyp_scale  # pre-projection scale for HYPERBOLIC space
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
            nn.LayerNorm(dim),   # replaces tanh — unbounded, discriminative
        )

    def forward(self, x: Tensor) -> Tensor:
        """Embed x into latent space.

        Args:
            x: Scalar or shape (N,) tensor of numbers (int or float).

        Returns:
            Shape (d,) or (N, d) embedding tensor.
            FLAT:       LayerNorm output — zero-mean, unit-variance across d,
                        but unbounded norm — distinct large numbers stay distinct.
            SPHERICAL:  L2-normalised LayerNorm output — unit-norm on S^d.
        """
        scalar = x.dim() == 0
        x_in = x.float().reshape(-1, 1)
        raw = self.net(x_in)          # (N, d)  — LayerNorm applied inside net
        if self.hyp_scale != 1.0:
            raw = raw * self.hyp_scale  # keep norms inside Poincaré ball interior
        out = project(raw, self.space)
        return out.squeeze(0) if scalar else out
