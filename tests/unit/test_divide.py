"""Unit tests for LearnedDivide — especially the zero-denominator case (FR-O-002)."""

import torch
import pytest

from ws_numbers.embeddings.number_embedder import NumberEmbedder
from ws_numbers.operations.divide import LearnedDivide


def test_divide_returns_tensor_for_nonzero_denominator():
    embedder = NumberEmbedder(dim=16)
    divider = LearnedDivide(dim=16)
    e_a = embedder(torch.tensor(6.0))
    e_b = embedder(torch.tensor(2.0))
    out = divider(e_a, e_b)
    assert out.shape == (16,)


def test_divide_does_not_raise_for_zero_denominator():
    """FR-O-002: LearnedDivide MUST NOT raise when denominator is zero."""
    embedder = NumberEmbedder(dim=16)
    divider = LearnedDivide(dim=16)
    e_a = embedder(torch.tensor(1.0))
    e_zero = embedder(torch.tensor(0.0))
    # Must not raise — returns the network's singularity representation
    out = divider(e_a, e_zero)
    assert out.shape == (16,)
    assert torch.isfinite(out).all(), "Singularity output must be finite"


def test_divide_output_is_bounded():
    embedder = NumberEmbedder(dim=16)
    divider = LearnedDivide(dim=16)
    e_a = embedder(torch.tensor(1.0))
    e_zero = embedder(torch.tensor(0.0))
    out = divider(e_a, e_zero)
    assert out.abs().max() <= 1.0, "LearnedDivide output must be tanh-bounded"
