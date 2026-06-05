"""Embedding space variants for number representations.

FR-E-003: Supports FLAT (LayerNorm output), SPHERICAL (L2-normalised), and
          HYPERBOLIC (Poincaré ball) spaces.

v2 change: FLAT no longer applies tanh — the embedder already applies LayerNorm
internally. project() for FLAT is now a no-op passthrough.
SPHERICAL applies L2-normalisation on top of LayerNorm output.

E-005 addition: HYPERBOLIC maps LayerNorm output into the open unit ball via
the Poincaré projection: x_hyp = tanh(||x||) * (x / ||x||).
Every point lands strictly inside the unit ball (norm < 1).
The boundary (norm → 1) is metrically at infinity — the hyperbolic distance
from an interior point to the boundary diverges. This gives the network a
topologically distinct region to represent 1/0 without any explicit anchor loss.

E-013/E-014 additions:
  PROJECTIVE: S¹ (d=2). Numbers encoded as angles θ ∈ [0, π]; ∞ at θ=π = (-1,0).
              Mechanically identical to SPHERICAL but semantics differ: the angle
              encoding loss (projective_value_loss) enforces the monotone structure.
              The singularity pole (-1, 0) is the algebraic limit of 1/0 on RP¹.

  RIEMANN:    S² (d=3). Numbers encoded by z-component ∈ [0, 1]; ∞ at north pole
              (0, 0, 1). Small numbers near equator, large near north pole.
              Mechanically identical to SPHERICAL (L2-normalise to unit sphere in
              d=3), but riemann_value_loss enforces the radial z-component structure.
              The singularity pole is the north pole — a genuine interior point of S².
"""

from enum import Enum

import torch
import torch.nn.functional as F
from torch import Tensor


class EmbeddingSpace(Enum):
    """Geometry of the latent embedding space."""

    FLAT = "flat"
    SPHERICAL = "spherical"
    HYPERBOLIC = "hyperbolic"
    PROJECTIVE = "projective"   # S¹ (d=2) with angle semantics; ∞ at (-1, 0)
    RIEMANN = "riemann"         # S² (d=3) with z-component semantics; ∞ at (0,0,1)


def project(x: Tensor, space: EmbeddingSpace) -> Tensor:
    """Apply space-specific post-processing to LayerNorm embeddings.

    FLAT:       passthrough — LayerNorm already normalises distribution.
                Output is unbounded in norm; large numbers stay distinct.
    SPHERICAL:  L2-normalise onto unit hypersphere S^d.
                All embeddings have norm = 1; direction encodes number identity.
    HYPERBOLIC: Poincaré ball projection — maps ℝᵈ into open unit ball.
                x_hyp = tanh(||x||) * (x / ||x||)
                Norm is in [0, 1). The boundary (norm = 1) is metrically
                at infinity in the Poincaré model.
    PROJECTIVE: L2-normalise onto S¹ (d=2 required). Mechanically same as
                SPHERICAL; semantics enforced by projective_value_loss.
    RIEMANN:    L2-normalise onto S² (d=3 required). Mechanically same as
                SPHERICAL; semantics enforced by riemann_value_loss.
    """
    if space is EmbeddingSpace.FLAT:
        return x
    if space in (EmbeddingSpace.SPHERICAL,
                 EmbeddingSpace.PROJECTIVE,
                 EmbeddingSpace.RIEMANN):
        return F.normalize(x, dim=-1)
    if space is EmbeddingSpace.HYPERBOLIC:
        norm = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return torch.tanh(norm) * (x / norm)
    raise ValueError(f"Unknown embedding space: {space}")
