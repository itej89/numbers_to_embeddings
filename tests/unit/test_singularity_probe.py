"""Unit tests for SingularityProbe."""

import torch
import pytest

from ws_numbers.embeddings.number_embedder import NumberEmbedder
from ws_numbers.analysis.singularity import SingularityProbe


@pytest.fixture()
def probe():
    embedder = NumberEmbedder(dim=16)
    return SingularityProbe(embedder, n_eps=50, eps_min=1e-4, eps_max=1.0)


def test_trajectory_shape(probe):
    traj = probe.trajectory(numerator=1.0)
    assert traj.shape == (50, 16)


def test_limit_cosine_similarity_range(probe):
    sim = probe.limit_cosine_similarity(numerator=1.0)
    assert -1.0 <= sim <= 1.0


def test_centroid_distance_range(probe):
    dist = probe.centroid_distance(numerator_a=1.0, numerator_b=0.0)
    assert 0.0 <= dist <= 2.0
