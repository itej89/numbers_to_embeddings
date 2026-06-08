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
import torch.nn.functional as F
from torch import Tensor

from ws_numbers.embeddings.space import EmbeddingSpace, project


class NumberEmbedder(nn.Module):
    """MLP that maps a scalar number to a latent vector.

    Args:
        dim: Embedding dimension d.
        hidden: Hidden layer width.
        space: Geometry of the output space (FLAT or SPHERICAL).
        hyp_scale: Pre-projection scale for HYPERBOLIC space.
        norm_encode: If True, scale the unit-direction output by
            tanh(log10(|x|+1) / norm_encode_C) so L2 norm encodes magnitude.
            e(0) → zero vector (norm=0); e(∞ surrogate) → norm approaches 1.
            inf_emb (unit norm=1) is then structurally at the boundary.
        norm_encode_C: Scale for norm_encode (default 3.0).
    """

    def __init__(
        self,
        dim: int = 32,
        hidden: int = 128,
        space: EmbeddingSpace = EmbeddingSpace.FLAT,
        hyp_scale: float = 1.0,
        norm_encode: bool = False,
        norm_encode_C: float = 3.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.space = space
        self.hyp_scale = hyp_scale
        self.norm_encode = norm_encode
        self.norm_encode_C = norm_encode_C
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
            FLAT:        LayerNorm output (unbounded norm).
            SPHERICAL:   L2-normalised — unit-norm on S^d.
            norm_encode: direction normalised, then scaled by tanh(log10(|x|+1)/C).
                         L2 norm encodes magnitude; e(0)=zero vector, inf_emb stays at 1.
        """
        scalar = x.dim() == 0
        x_in = x.float().reshape(-1, 1)
        raw = self.net(x_in)                    # (N, d)
        if self.hyp_scale != 1.0:
            raw = raw * self.hyp_scale
        out = project(raw, self.space)
        if self.norm_encode:
            scale = torch.tanh(
                torch.log10(x.float().abs().reshape(-1) + 1.0) / self.norm_encode_C
            ).unsqueeze(-1)                     # (N, 1) in [0, 1)
            out = F.normalize(out, dim=-1) * scale
        return out.squeeze(0) if scalar else out
