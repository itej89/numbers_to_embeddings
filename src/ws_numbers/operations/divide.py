"""Division decoders for latent space arithmetic.

FR-O-001: Accepts two embedding vectors; returns predicted quotient embedding.
FR-O-002: MUST NOT raise when denominator embedding corresponds to zero.
          Returns a well-defined vector (the network's representation of ∞ or ⊥).

This is the core module for the singularity research:
the network must learn what e(a) ÷ e(0) means geometrically.

E-011 addition: project=True projects the output onto the unit sphere S^{d-1},
making the division operation a closed map S^{d-1} × S^{d-1} → S^{d-1}.

E-015 addition: StratifiedDivide outputs (embedding, flag_logit) where the
flag is a binary detector for the singularity (b≈0 → flag→1). Separates
geometric embedding from singularity detection — the wheel algebra ⊥ flag.

E-016 addition: IterativeDivide uses a GRU to refine the quotient estimate
over K steps. For finite b the state converges; for b→0 the dynamics diverge
or converge to a qualitatively different fixed point. No anchor loss needed —
the hypothesis is that emergent fixed-point structure encodes the singularity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LearnedDivide(nn.Module):
    """MLP decoder: (e(a), e(b)) → e(a/b).

    When b → 0 the output approaches a learned limit point in latent space
    rather than raising an exception (FR-O-002).

    Args:
        dim: Embedding dimension (must match NumberEmbedder.dim).
        hidden: Hidden layer width.
        project: If True, L2-normalise output onto S^{d-1}. Use with
                 space=SPHERICAL to make division a closed map on the sphere.
    """

    def __init__(self, dim: int = 32, hidden: int = 128, project: bool = False) -> None:
        super().__init__()
        self.project = project
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
            nn.Tanh(),  # bounded output — always returns a valid vector
        )

    def forward(self, e_a: Tensor, e_b: Tensor) -> Tensor:
        """Predict the embedding of a/b.

        Args:
            e_a: Numerator embedding, shape (d,) or (N, d).
            e_b: Denominator embedding, shape (d,) or (N, d).

        Returns:
            Predicted embedding of the quotient, same shape as inputs.
            When project=True the output is on S^{d-1} — the division
            operation is closed on the sphere.
            When e_b corresponds to zero this returns the network's
            learned representation of the singularity — never raises.
        """
        scalar_input = e_a.dim() == 1
        if scalar_input:
            pair = torch.cat([e_a, e_b], dim=0).unsqueeze(0)  # (1, 2d)
        else:
            pair = torch.cat([e_a, e_b], dim=-1)              # (N, 2d)
        out = self.net(pair)
        if self.project:
            out = F.normalize(out, dim=-1)
        return out.squeeze(0) if scalar_input else out


class StratifiedDivide(nn.Module):
    """Division with separate embedding and infinity-detection heads.

    Implements the wheel algebra ⊥ flag in neural form: two outputs,
    neither competing with each other.

      embedding:  predicted quotient embedding, same as LearnedDivide
      flag_logit: raw logit for P(b ≈ 0) — sigmoid gives singularity probability

    The flag is trained via BCE against a ground-truth is_singular mask
    derived from the denominator magnitude. The embedding is trained via
    div_loss as usual. When flag fires, the embedding output is ignored —
    the caller knows the result is ∞.

    Args:
        dim:    Embedding dimension.
        hidden: Hidden layer width.
    """

    def __init__(self, dim: int = 32, hidden: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.emb_head  = nn.Sequential(nn.Linear(hidden, dim), nn.Tanh())
        self.flag_head = nn.Linear(hidden, 1)

    def forward(self, e_a: Tensor, e_b: Tensor) -> tuple[Tensor, Tensor]:
        """Returns (embedding, flag_logit).

        embedding:  shape same as e_a — predicted quotient embedding.
        flag_logit: shape (N,) or scalar — raw logit; sigmoid → P(singularity).
        """
        scalar = e_a.dim() == 1
        if scalar:
            pair = torch.cat([e_a, e_b]).unsqueeze(0)
        else:
            pair = torch.cat([e_a, e_b], dim=-1)
        h    = self.encoder(pair)
        emb  = self.emb_head(h)
        flag = self.flag_head(h).squeeze(-1)
        if scalar:
            return emb.squeeze(0), flag.squeeze(0)
        return emb, flag


class IterativeDivide(nn.Module):
    """GRU-based iterative division decoder with deep supervision.

    Replaces the single MLP pass with K GRU steps, each refining the
    quotient estimate from (e_a, e_b). For finite b the hidden state
    converges quickly; for b→0 the dynamics diverge or reach a different
    attractor — the hypothesis is that this emergent structure encodes ∞
    without any explicit anchor loss.

    Deep supervision: forward_with_intermediates() returns the embedding
    at every step, allowing the trainer to penalise ALL steps toward e_q.
    This forces early convergence and amplifies the dynamical difference
    between regular and singular trajectories.

    Args:
        dim:    Embedding dimension.
        hidden: GRU hidden size (= dim for parameter efficiency).
        steps:  Number of GRU unrolling steps.
    """

    def __init__(self, dim: int = 32, hidden: int = 128, steps: int = 6) -> None:
        super().__init__()
        self.steps = steps
        # Initial estimate from (e_a, e_b)
        self.init_fn = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, dim), nn.Tanh(),
        )
        # GRU cell: input = (e_a, e_b), hidden = current estimate
        self.gru = nn.GRUCell(input_size=dim * 2, hidden_size=dim)
        # Output projection after each step
        self.out_fn = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())

    def forward_with_intermediates(self, e_a: Tensor, e_b: Tensor) -> list[Tensor]:
        """Return list of K embeddings, one per GRU step (for deep supervision)."""
        scalar = e_a.dim() == 1
        if scalar:
            e_a = e_a.unsqueeze(0)
            e_b = e_b.unsqueeze(0)
        inp = torch.cat([e_a, e_b], dim=-1)   # (N, 2d)
        h   = self.init_fn(inp)                # (N, d)
        outs = []
        for _ in range(self.steps):
            h = self.gru(inp, h)               # (N, d)
            outs.append(self.out_fn(h).squeeze(0) if scalar else self.out_fn(h))
        return outs

    def forward(self, e_a: Tensor, e_b: Tensor) -> Tensor:
        """Return final-step embedding."""
        return self.forward_with_intermediates(e_a, e_b)[-1]
