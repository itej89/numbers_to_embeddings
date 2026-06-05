"""SingularityProbe — measures geometric properties of the singularity region.

FR-A-001: trajectory() returns e(1/ε) for log-spaced ε grid.
FR-A-002: limit_cosine_similarity() returns mean pairwise cosine sim for ε < threshold.

This is the primary analysis tool for H-001, H-002, H-003.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ws_numbers.embeddings.number_embedder import NumberEmbedder


class SingularityProbe:
    """Probes the embedding space near arithmetic singularities.

    Args:
        embedder: Trained NumberEmbedder.
        n_eps: Number of ε values in the log-spaced grid.
        eps_min: Smallest ε value (approaches zero).
        eps_max: Largest ε value.
    """

    def __init__(
        self,
        embedder: NumberEmbedder,
        n_eps: int = 100,
        eps_min: float = 1e-4,
        eps_max: float = 1.0,
    ) -> None:
        self.embedder = embedder
        self.eps_grid = torch.logspace(
            start=torch.log10(torch.tensor(eps_min)).item(),
            end=torch.log10(torch.tensor(eps_max)).item(),
            steps=n_eps,
        )

    @torch.no_grad()
    def trajectory(self, numerator: float = 1.0) -> Tensor:
        """Return embeddings of numerator/ε for each ε in the grid.

        Args:
            numerator: The numerator value (1.0 for 1/ε, 0.0 for 0/ε).

        Returns:
            Tensor of shape (n_eps, d) — the trajectory through latent space.
        """
        device = next(self.embedder.parameters()).device
        values = torch.tensor([numerator / eps.item() for eps in self.eps_grid]).to(device)
        return self.embedder(values)

    @torch.no_grad()
    def limit_cosine_similarity(
        self, numerator: float = 1.0, eps_threshold: float = 1e-2
    ) -> float:
        """Mean pairwise cosine similarity among embeddings where ε < threshold.

        This is the primary metric for H-001 and H-002.
        Higher = more coherent singularity cluster.

        Args:
            numerator: Numerator value.
            eps_threshold: Only consider ε values below this threshold.

        Returns:
            Mean pairwise cosine similarity in [−1, 1].
        """
        mask = self.eps_grid < eps_threshold
        if mask.sum() < 2:
            raise ValueError(
                f"Fewer than 2 ε values below threshold {eps_threshold}. "
                "Decrease eps_threshold or increase n_eps."
            )
        traj = self.trajectory(numerator)
        near_singular = traj[mask]  # (k, d)
        normed = F.normalize(near_singular, dim=-1)
        # Pairwise cosine similarity matrix
        sim_matrix = normed @ normed.T  # (k, k)
        k = sim_matrix.shape[0]
        # Mean of off-diagonal entries
        off_diag = sim_matrix[~torch.eye(k, dtype=torch.bool)]
        return off_diag.mean().item()

    @torch.no_grad()
    def centroid_distance(self, numerator_a: float, numerator_b: float) -> float:
        """Cosine distance between the limit-region centroids of two trajectories.

        Used for H-003: measures separation between 1/0 and 0/0 centroids.

        Args:
            numerator_a: First trajectory numerator (e.g. 1.0 for 1/0).
            numerator_b: Second trajectory numerator (e.g. 0.0 for 0/0).

        Returns:
            Cosine distance in [0, 2].
        """
        mask = self.eps_grid < 1e-2

        traj_a = self.trajectory(numerator_a)[mask]
        traj_b = self.trajectory(numerator_b)[mask]

        centroid_a = F.normalize(traj_a.mean(dim=0), dim=0)
        centroid_b = F.normalize(traj_b.mean(dim=0), dim=0)

        cosine_sim = (centroid_a * centroid_b).sum().item()
        return 1.0 - cosine_sim
