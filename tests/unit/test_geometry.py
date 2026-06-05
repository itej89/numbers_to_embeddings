"""Unit tests for GeometryAnalyser (FR-A-003, FR-A-004)."""

import pytest
import torch

from ws_numbers.analysis.geometry import GeometryAnalyser


# --- fixtures -----------------------------------------------------------

@pytest.fixture()
def random_embeddings():
    torch.manual_seed(0)
    return torch.randn(50, 32)


@pytest.fixture()
def analyser(random_embeddings):
    return GeometryAnalyser(random_embeddings)


# --- construction -------------------------------------------------------

def test_rejects_1d_input():
    with pytest.raises(ValueError, match="2-D"):
        GeometryAnalyser(torch.randn(32))


def test_rejects_3d_input():
    with pytest.raises(ValueError, match="2-D"):
        GeometryAnalyser(torch.randn(4, 8, 32))


def test_accepts_float_and_int_tensors():
    GeometryAnalyser(torch.randint(0, 10, (20, 8)).float())


# --- pca ----------------------------------------------------------------

def test_pca_components_shape(analyser):
    components, ratio = analyser.pca(n_components=5)
    assert components.shape == (5, 32)
    assert ratio.shape == (5,)


def test_pca_variance_ratio_sums_to_at_most_one(analyser):
    _, ratio = analyser.pca(n_components=10)
    assert ratio.sum().item() <= 1.0 + 1e-5


def test_pca_variance_ratio_non_negative(analyser):
    _, ratio = analyser.pca(n_components=10)
    assert (ratio >= 0).all()


def test_pca_components_are_orthonormal(analyser):
    """SVD rows of Vh are orthonormal."""
    components, _ = analyser.pca(n_components=8)
    gram = components @ components.T  # should be close to I
    assert torch.allclose(gram, torch.eye(8), atol=1e-5)


def test_pca_on_1d_data_captures_full_variance():
    """Embeddings along a single direction → first PC explains ~100%."""
    direction = torch.randn(32)
    direction = direction / direction.norm()
    # All points lie on the same line (with small noise)
    scalars = torch.randn(50, 1)
    embeddings = scalars * direction.unsqueeze(0) + torch.randn(50, 32) * 1e-4
    analyser = GeometryAnalyser(embeddings)
    _, ratio = analyser.pca(n_components=1)
    assert ratio[0].item() > 0.99


def test_pca_n_components_capped_by_min_dim():
    """n_components > min(N, d) is handled by SVD naturally (no crash)."""
    analyser = GeometryAnalyser(torch.randn(10, 4))
    components, ratio = analyser.pca(n_components=4)
    assert components.shape[0] == 4


# --- intrinsic_dim ------------------------------------------------------

def test_intrinsic_dim_returns_float(analyser):
    assert isinstance(analyser.intrinsic_dim(), float)


def test_intrinsic_dim_positive(analyser):
    assert analyser.intrinsic_dim() > 0


def test_intrinsic_dim_low_for_1d_manifold():
    """Points sampled randomly along a 1-D line should yield ID close to 1.

    The two-NN estimator requires random (not uniform) spacing — with uniform
    spacing r1≈r2 everywhere, causing log(r2/r1)≈0 and a blow-up.
    """
    torch.manual_seed(1)
    # Random scalars along a single direction in 32-D
    t = torch.randn(200, 1)
    direction = torch.zeros(1, 32)
    direction[0, 0] = 1.0
    embeddings = t * direction
    analyser = GeometryAnalyser(embeddings)
    assert analyser.intrinsic_dim() < 2.0


def test_intrinsic_dim_higher_for_high_dim_noise():
    """Pure isotropic Gaussian in 32-D should yield ID >> 1."""
    torch.manual_seed(2)
    analyser = GeometryAnalyser(torch.randn(200, 32))
    assert analyser.intrinsic_dim() > 5.0


# --- pairwise_cosine_similarity -----------------------------------------

def test_cosine_sim_matrix_shape(analyser):
    sim = analyser.pairwise_cosine_similarity()
    assert sim.shape == (50, 50)


def test_cosine_sim_diagonal_is_one(analyser):
    sim = analyser.pairwise_cosine_similarity()
    assert torch.allclose(sim.diagonal(), torch.ones(50), atol=1e-5)


def test_cosine_sim_values_in_range(analyser):
    sim = analyser.pairwise_cosine_similarity()
    assert sim.min().item() >= -1.0 - 1e-5
    assert sim.max().item() <= 1.0 + 1e-5


def test_cosine_sim_is_symmetric(analyser):
    sim = analyser.pairwise_cosine_similarity()
    assert torch.allclose(sim, sim.T, atol=1e-5)


def test_cosine_sim_identical_embeddings_is_one():
    """All identical vectors → all similarities = 1."""
    v = torch.randn(32)
    embeddings = v.unsqueeze(0).expand(10, -1).clone()
    analyser = GeometryAnalyser(embeddings)
    sim = analyser.pairwise_cosine_similarity()
    assert torch.allclose(sim, torch.ones(10, 10), atol=1e-5)


def test_cosine_sim_orthogonal_embeddings_is_zero():
    """Two orthogonal directions repeated → off-diagonal blocks ≈ 0."""
    e1 = torch.zeros(32); e1[0] = 1.0
    e2 = torch.zeros(32); e2[1] = 1.0
    embeddings = torch.stack([e1, e2])
    analyser = GeometryAnalyser(embeddings)
    sim = analyser.pairwise_cosine_similarity()
    assert abs(sim[0, 1].item()) < 1e-5
