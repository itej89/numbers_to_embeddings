"""Loss functions for embedding training."""

import torch
import torch.nn.functional as F
from torch import Tensor


def embedding_mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """MSE between predicted and target embeddings in latent space."""
    return F.mse_loss(pred, target)


def cosine_loss(pred: Tensor, target: Tensor) -> Tensor:
    """1 - cosine similarity; useful for spherical embeddings."""
    return 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()


def projective_value_loss(e: Tensor, numbers: Tensor, C: float = 4.0) -> Tensor:
    """Angle encoding loss for RP¹ / S¹ (dim=2, PROJECTIVE space).

    Enforces monotone angle: θ(n) = π · tanh(log10(|n|+1) / C)
      n=0   → θ=0    → (1, 0)       (origin)
      n=1   → θ≈0.12π → mostly (1,0) side
      n=100 → θ≈0.46π → near equator
      n→∞   → θ→π    → (-1, 0)     (the ∞ pole)

    Replacing value_discrimination_loss for PROJECTIVE — this directly encodes
    the magnitude structure into angles rather than via a proxy decoder.
    """
    import math
    log_mag = torch.log10(numbers.abs() + 1.0)
    theta = math.pi * torch.tanh(log_mag / C)        # (N,) in [0, π)
    target = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)  # (N, 2)
    return F.mse_loss(e, target)


def riemann_value_loss(e: Tensor, numbers: Tensor, C: float = 2.0) -> Tensor:
    """Z-component encoding loss for Riemann sphere / S² (dim=3, RIEMANN space).

    Enforces: e(n)[:,2] ≈ tanh(log10(|n|+1) / C)
      n=1    → z ≈ 0.15   (near equator)
      n=100  → z ≈ 0.76   (northern hemisphere)
      n=10k  → z ≈ 0.96   (near north pole)
      n→∞    → z → 1.0    → (0, 0, 1) north pole = ∞

    Only constrains the z-component; x and y are free for angular discrimination.
    Combined with pairwise_cosine_discrimination_loss in the x-y plane for V1_sim.
    """
    log_mag = torch.log10(numbers.abs() + 1.0)
    target_z = torch.tanh(log_mag / C)               # (N,) in [0, 1)
    return F.mse_loss(e[:, 2], target_z)


def extended_value_loss(e: Tensor, numbers: Tensor, inf_n: Tensor, C: float = 2.0) -> Tensor:
    """Geometric value loss for the extended real line ℝ ∪ {∞}.

    Places each embedding e(n) at a specific latitude relative to the ∞ pole (inf_n),
    creating a continuous ordering from 0 (south pole) to ∞ (north pole):

      target_sim(n) = tanh(log10(|n|+1) / C) * 2 - 1   ∈ [-1, +1)
        n=0:    target = -1.00  (antipodal to inf_n — 0-∞ duality)
        n=1:    target ≈ -0.70
        n=10:   target ≈ -0.04  (equator, C=2)
        n=100:  target ≈ +0.52
        n=1000: target ≈ +0.81
        n→∞:    target → +1.0  (inf_n itself — never reached by finite n)

    This gives inf_n a topologically unique role: it is the LIMIT POINT of all
    diverging sequences — approached arbitrarily closely by large numbers but never
    equal to any finite embedding. 0 and ∞ are antipodal (0-∞ duality of inversion).

    Args:
        e:       Embeddings, shape (N, d). Need not be unit-norm.
        numbers: Scalar values they represent, shape (N,).
        inf_n:   Unit-norm direction of the ∞ pole, shape (d,).
        C:       Scale controlling spread. C=2 → e(10) near equator.
    """
    target = torch.tanh(torch.log10(numbers.abs() + 1.0) / C) * 2.0 - 1.0
    target = target.clamp(-1.0, 1.0)
    e_norm = F.normalize(e, dim=-1)            # (N, d)
    actual = e_norm @ inf_n                    # (N,) cosine sim to ∞ pole
    return F.mse_loss(actual, target)


def pairwise_cosine_discrimination_loss(e: Tensor) -> Tensor:
    """Mean pairwise cosine similarity among a batch of embeddings.

    Minimising this directly reduces V1_sim — it pushes all number embeddings
    to point in distinct directions, regardless of their scalar values.

    Unlike value_discrimination_loss (which trains a proxy decoder), this loss
    operates directly on embedding geometry and targets the metric we care about.

    Args:
        e: Embeddings, shape (N, d). Need not be unit-norm; L2-normalised internally.

    Returns:
        Scalar in [-1, 1]. A batch of random unit vectors in d dimensions has
        expected mean pairwise cosine sim ≈ 0. A collapsed batch has sim ≈ 1.
    """
    normed = F.normalize(e, dim=-1)
    sim = normed @ normed.T                              # (N, N)
    mask = ~torch.eye(e.size(0), dtype=torch.bool, device=e.device)
    return sim[mask].mean()
