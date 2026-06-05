"""GeometryAnalyser — PCA and intrinsic dimensionality of embedding sets.

FR-A-003: pca() returns principal components of a set of embeddings.
FR-A-004: intrinsic_dim() estimates dimensionality via two-NN estimator.

Used for RRS-001 §8.10 geometric diagnosis before hypothesis design.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class GeometryAnalyser:
    """Analyses the geometric structure of a set of embeddings.

    Args:
        embeddings: Tensor of shape (N, d).
    """

    def __init__(self, embeddings: Tensor) -> None:
        if embeddings.dim() != 2:
            raise ValueError(f"Expected 2-D tensor (N, d), got shape {tuple(embeddings.shape)}")
        self.embeddings = embeddings.float()

    def pca(self, n_components: int = 10) -> tuple[Tensor, Tensor]:
        """Principal component analysis via SVD.

        Args:
            n_components: Number of components to return.

        Returns:
            (components, explained_variance_ratio)
            components: shape (n_components, d)
            explained_variance_ratio: shape (n_components,)
        """
        centered = self.embeddings - self.embeddings.mean(dim=0)
        _, s, Vh = torch.linalg.svd(centered, full_matrices=False)
        var = (s ** 2) / (self.embeddings.shape[0] - 1)
        ratio = var / var.sum()
        return Vh[:n_components], ratio[:n_components]

    def intrinsic_dim(self) -> float:
        """Estimate intrinsic dimensionality via the two-nearest-neighbour estimator.

        Facco et al. 2017: ID = 1 / mean(log(r2/r1))
        where r1, r2 are distances to the 1st and 2nd nearest neighbour.

        Required by RRS-001 §8.10 geometric diagnosis rule.

        Returns:
            Estimated intrinsic dimensionality (float).
        """
        x = self.embeddings
        # Pairwise squared distances
        dist_sq = torch.cdist(x, x, p=2)
        # Exclude self (diagonal = 0)
        inf_diag = dist_sq.clone()
        inf_diag.fill_diagonal_(float("inf"))

        r1, _ = inf_diag.min(dim=1)
        # Mask out r1 to find r2
        for i in range(x.shape[0]):
            inf_diag[i, inf_diag[i].argmin()] = float("inf")
        r2, _ = inf_diag.min(dim=1)

        log_ratio = torch.log(r2 / r1.clamp(min=1e-12))
        return (1.0 / log_ratio.mean().item())

    def pairwise_cosine_similarity(self) -> Tensor:
        """Return the full N×N pairwise cosine similarity matrix."""
        normed = torch.nn.functional.normalize(self.embeddings, dim=-1)
        return normed @ normed.T
