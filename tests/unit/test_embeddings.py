"""Unit tests for the embeddings module."""

import torch
import pytest

from ws_numbers.embeddings.space import EmbeddingSpace, project
from ws_numbers.embeddings.number_embedder import NumberEmbedder


def test_flat_projection_is_passthrough():
    # FLAT is a no-op passthrough — LayerNorm is applied inside the embedder net.
    x = torch.randn(10, 32) * 100
    out = project(x, EmbeddingSpace.FLAT)
    assert torch.equal(out, x), "FLAT project() must return the input unchanged"


def test_spherical_projection_is_unit_norm():
    x = torch.randn(10, 32)
    out = project(x, EmbeddingSpace.SPHERICAL)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(10), atol=1e-6)


def test_hyperbolic_projection_inside_open_ball():
    """Poincaré projection must map all points within the unit ball (norm ≤ 1).
    For typical inputs the norm is strictly < 1; very large inputs saturate to
    norm = 1 in float32 (tanh(large) = 1.0 numerically), which is acceptable —
    they are still on the ball surface, metrically at infinity.
    """
    x = torch.randn(20, 32)  # typical-scale inputs
    out = project(x, EmbeddingSpace.HYPERBOLIC)
    norms = out.norm(dim=-1)
    assert (norms <= 1.0 + 1e-6).all(), "All hyperbolic embeddings must have norm ≤ 1"
    assert (norms > 0.0).all(), "Non-zero inputs must produce non-zero embeddings"


def test_hyperbolic_large_input_approaches_boundary():
    """Very large inputs should produce norms close to 1 (approaching the boundary)."""
    x = torch.randn(10, 32) * 1000
    out = project(x, EmbeddingSpace.HYPERBOLIC)
    norms = out.norm(dim=-1)
    assert (norms > 0.99).all(), "Large inputs should approach the Poincaré boundary"


def test_number_embedder_hyperbolic_in_unit_ball():
    """NumberEmbedder with HYPERBOLIC space must produce embeddings strictly inside the ball."""
    embedder = NumberEmbedder(dim=32, space=EmbeddingSpace.HYPERBOLIC)
    for n in [1.0, 10.0, 100.0, 1000.0, 1e6]:
        out = embedder(torch.tensor(n))
        norm = out.norm().item()
        assert norm < 1.0, f"e({n}) norm={norm:.6f} must be < 1"
        assert norm > 0.0, f"e({n}) norm={norm:.6f} must be > 0"


def test_hyp_scale_keeps_embeddings_interior():
    """hyp_scale=0.1 must keep projected norms well inside the ball (not saturated to 1.0)."""
    torch.manual_seed(0)
    embedder = NumberEmbedder(dim=32, space=EmbeddingSpace.HYPERBOLIC, hyp_scale=0.1)
    nums = torch.logspace(0, 4, 50)
    with torch.no_grad():
        norms = embedder(nums).norm(dim=-1)
    assert norms.max().item() < 0.95, (
        f"hyp_scale=0.1 should keep norms < 0.95, got max={norms.max():.4f}"
    )
    assert norms.mean().item() > 0.5, (
        f"hyp_scale=0.1 should give mean norm > 0.5, got {norms.mean():.4f}"
    )


def test_hyp_scale_005_more_interior():
    """hyp_scale=0.05 should push embeddings deeper into the ball interior than 0.1."""
    torch.manual_seed(0)
    emb_010 = NumberEmbedder(dim=32, space=EmbeddingSpace.HYPERBOLIC, hyp_scale=0.1)
    emb_005 = NumberEmbedder(dim=32, space=EmbeddingSpace.HYPERBOLIC, hyp_scale=0.05)
    nums = torch.logspace(0, 4, 50)
    with torch.no_grad():
        mean_010 = emb_010(nums).norm(dim=-1).mean().item()
        mean_005 = emb_005(nums).norm(dim=-1).mean().item()
    assert mean_005 < mean_010, (
        f"hyp_scale=0.05 mean norm {mean_005:.4f} should be < scale=0.1 mean norm {mean_010:.4f}"
    )


def test_number_embedder_output_shape_scalar():
    embedder = NumberEmbedder(dim=16)
    out = embedder(torch.tensor(5.0))
    assert out.shape == (16,)


def test_number_embedder_output_shape_batch():
    embedder = NumberEmbedder(dim=16)
    out = embedder(torch.tensor([1.0, 2.0, 3.0]))
    assert out.shape == (3, 16)


def test_number_embedder_flat_finite_and_distinct():
    # FLAT uses LayerNorm (unbounded) — output is no longer tanh-clipped to ±1.
    # Assert: (1) output is finite, (2) different numbers produce different vectors.
    embedder = NumberEmbedder(dim=32, space=EmbeddingSpace.FLAT)
    out_small = embedder(torch.tensor(1.0))
    out_large = embedder(torch.tensor(1e6))
    assert torch.isfinite(out_small).all()
    assert torch.isfinite(out_large).all()
    assert not torch.allclose(out_small, out_large), "Different numbers must produce different embeddings"


def test_number_embedder_spherical_unit_norm():
    embedder = NumberEmbedder(dim=32, space=EmbeddingSpace.SPHERICAL)
    out = embedder(torch.tensor([1.0, 100.0, 0.001]))
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-6)
