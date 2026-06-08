"""Training pipeline for number embeddings.

FR-T-001: Generates fully synthetic arithmetic data from configurable ranges.
FR-T-002: Loss measures distance between predicted and target embedding.
FR-T-003: Logs seed, step count, loss curve, hardware.
FR-T-004: Checkpoints saved with experiment ID in filename.

Composite loss:
  total_loss = division_loss + value_weight * value_loss
             [+ anchor_weight * anchor_loss  if anchor_weight > 0]

  division_loss: MSE(divide_decoder(e(a), e(b)),  e(a/b))
                 Trains the division operation in latent space.

  value_loss:    MSE(value_decoder(e(n)),  log10(|n|+1))
                 Forces the embedder to produce DISTINCT vectors for
                 different numbers, preventing saturation collapse.
                 Without this, e(100) == e(10000) and sim=1.0 is trivial.

  anchor_loss:   mean cosine_sim(divide(e(a), e(0)),  large_number_centroid)
                 Pushes the singularity output AWAY from the large-number
                 cluster. Without this, divide(e(a), e(0)) collapses onto
                 e(large_number) because that is the div_loss minimum.
                 (E-004 addition — anchor_weight=0 disables it.)
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW

from ws_numbers.embeddings.number_embedder import NumberEmbedder
from ws_numbers.embeddings.space import EmbeddingSpace
from ws_numbers.operations.divide import LearnedDivide, StratifiedDivide, IterativeDivide
from ws_numbers.training.loss import (
    embedding_mse_loss, cosine_loss,
    pairwise_cosine_discrimination_loss,
    projective_value_loss, riemann_value_loss,
    extended_value_loss,
)
from ws_numbers.training.value_decoder import ValueDecoder, value_discrimination_loss

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    experiment_id: str = "exp001"
    dim: int = 32
    hidden: int = 128
    space: EmbeddingSpace = EmbeddingSpace.FLAT
    lr: float = 3e-4
    steps: int = 50_000
    batch_size: int = 256
    seed: int = 42
    # Number range for training examples
    num_min: float = 1.0
    num_max: float = 100.0
    # Denominator ε range (includes near-zero to train singularity trajectory)
    eps_min: float = 1e-3
    eps_max: float = 10.0
    # Weight on value discrimination loss — prevents embedder saturation collapse
    value_loss_weight: float = 1.0
    # Discrimination loss type:
    #   "value"   — MSE(value_decoder(e(n)), log10(|n|+1))  [default, E-001 through E-008]
    #   "cosine"  — mean pairwise cosine sim among batch embeddings  [E-009+]
    disc_type: str = "value"
    # If True, project LearnedDivide output onto S^{d-1} and use cosine div_loss.
    # Makes division a closed map on the sphere: S^{d-1} × S^{d-1} → S^{d-1}.
    # Use with space=SPHERICAL. Hypothesis: singularity emerges from compactness
    # alone — no anchor loss needed. [E-011+]
    spherical_divide: bool = False
    # Weight on singularity anchor loss — pushes divide(e(a),e(0)) away from
    # large-number cluster. Set to 0.0 to disable (default, E-001/E-002 behaviour).
    anchor_weight: float = 0.0
    # Anchor mode:
    #   "soft" — cosine repulsion from large-number centroid (original behaviour)
    #   "hard" — MSE to a fixed pole target (anchor_pole must be set)
    # Hard anchor is more principled: the singularity has a designated fixed home
    # rather than chasing a moving centroid that div_loss also targets.
    anchor_type: str = "soft"
    # Fixed pole coordinates for hard anchor (e.g. [-1.0, 0.0] for RP¹/PROJECTIVE,
    # [0.0, 0.0, 1.0] for Riemann sphere/RIEMANN). Ignored when anchor_type="soft".
    anchor_pole: tuple = None
    # Warm-up schedule for anchor loss:
    #   steps 0..anchor_warmup_start:                  anchor_weight_effective = 0
    #   steps anchor_warmup_start..anchor_warmup_end:  linearly ramps to anchor_weight
    #   steps anchor_warmup_end..end:                  anchor_weight_effective = anchor_weight
    # Set anchor_warmup_start=0, anchor_warmup_end=0 to disable warm-up.
    anchor_warmup_start: int = 0
    anchor_warmup_end: int = 0
    # Pre-projection scale for HYPERBOLIC space — keeps LayerNorm outputs inside
    # the Poincaré ball interior (typical LayerNorm norm ~5–15 saturates tanh to 1).
    # hyp_scale=0.1 → projected norm ≈ tanh(1.0) ≈ 0.76 (ball interior accessible).
    # Ignored for FLAT and SPHERICAL spaces.
    hyp_scale: float = 1.0
    # E-015: Stratified divider — outputs (embedding, flag_logit) instead of just
    # embedding. flag_logit is trained via BCE to activate when b≈0 (singularity).
    # The flag is the "∞ detector"; the embedding handles normal division.
    # anchor_weight is ignored when stratified=True.
    stratified: bool = False
    flag_loss_weight: float = 1.0
    # E-016: Iterative GRU divider — K-step GRU refinement of the quotient estimate.
    # Deep supervision: ALL K intermediate outputs are penalised toward e_q.
    # Hypothesis: for b→0 the GRU trajectory naturally diverges to a distinct
    # attractor, encoding ∞ without any explicit anchor or geometric constraint.
    iterative: bool = False
    iterative_steps: int = 6
    # E-017: Learnable singularity token.
    # Replaces e(a/b) as the div_loss target for near-zero b with a learnable
    # sing_emb parameter. Soft-weighted by denominator magnitude so the network
    # learns "for b→0, output sing_emb" rather than "output e(large_number)".
    # This breaks the root cause: div_loss no longer pulls singularity toward
    # large-number cluster for small-b inputs.
    #   sing_w = sigmoid((-log10(b) - 1.0) * 3.0)   [~1 for b<0.01, ~0 for b>1]
    #   div_loss = (1-w)*MSE(pred, e_q) + w*MSE(pred, normalize(sing_emb))
    # sing_sep_weight pushes sing_emb away from all finite number embeddings.
    singular_token: bool = False
    sing_sep_weight: float = 0.5
    # Separation mode for sing_emb:
    #   "cosine"  — minimize cosine_sim(sing_emb, finite_centroid)  [E-017/E-019]
    #   "ortho"   — minimize sum_i cosine_sim(sing_emb, e(n_i))^2  [E-019b]
    #               Forces sing_emb into null space of finite embeddings.
    #               Unique stable solution in (d - n_finite)-dim subspace.
    sing_sep_mode: str = "cosine"
    # E-018: Product infinity coordinate.
    # Last embedding dimension is trained to be 0 for all finite numbers and 1
    # for singularity outputs. First (dim-1) dims handle regular embedding.
    # value loss += inf_coord_weight * e[:,-1]^2   (finite → 0)
    # anchor:        MSE(sing_out[:,-1], 1.0)       (singularity → 1)
    # Requires FLAT space (no normalisation on final output).
    product_inf: bool = False
    inf_coord_weight: float = 1.0
    # E-020: Extended reals — ∞ as a first-class number in the embedding space.
    # inf_emb is a learnable token used as BOTH input and output for ∞.
    # Training data has four types sampled per batch item:
    #   create  (inf_create_prob):   divide(e(a), e(0))   → inf_emb   [a/0 = ∞]
    #   recover (inf_recover_prob):  divide(e(a), inf_emb) → e(0)     [a/∞ = 0]
    #   preserve(inf_preserve_prob): divide(inf_emb, e(b)) → inf_emb  [∞/b = ∞]
    #   regular (remainder):         divide(e(a), e(b))   → e(a/b)
    # disc_loss includes inf_emb in every batch — disc_loss naturally pushes it
    # away from all finite numbers without any explicit sep_loss.
    extended_reals: bool = False
    inf_create_prob: float = 0.15
    inf_recover_prob: float = 0.10
    inf_preserve_prob: float = 0.05
    # Scale for extended_value_loss — controls spread of finite numbers relative to ∞ pole.
    # Larger C → finite numbers spread further from inf_emb → more angular gap for divider.
    #   C=2: e(10000) target_sim=0.89  (E-021)
    #   C=3: e(10000) target_sim=0.74  (E-022, more gap)
    extended_value_C: float = 2.0
    # E-023: Contrastive divider loss.
    # For each inf_create item (a/0 → inf_emb), also compute div(e(a), e(large_b)) where
    # large_b ~ Uniform(1000, 10000). Penalise cosine similarity between the two outputs:
    #   contrastive_loss = mean cosine_sim(div(e(a), inf_emb), div(e(a), e(large_b)))
    # Forces the divider to distinguish ∞ as denominator from large finite denominators
    # even when their embeddings are angularly close (e(10000) sim≈0.7 to inf_n).
    contrastive_weight: float = 0.0
    # E-024: Norm-encoded embeddings.
    # Scale each finite embedding by tanh(log10(|n|+1)/C) before it enters the divider
    # and value loss. inf_emb retains its unit norm (scale=1.0). This makes inf_emb
    # structurally distinguishable by L2 norm, not just direction:
    #   e(0)     → scale≈0.00  (south pole, near-zero vector)
    #   e(1)     → scale≈0.29
    #   e(100)   → scale≈0.76
    #   e(10000) → scale≈0.92
    #   inf_emb  → scale=1.00  (unit norm — qualitatively at the boundary)
    # norm_encode_C controls the spread (independent of extended_value_C).
    norm_encode: bool = False
    norm_encode_C: float = 3.0
    output_dir: Path = field(default_factory=lambda: Path("results"))


class Trainer:
    """Trains NumberEmbedder + LearnedDivide + ValueDecoder on synthetic division data."""

    def __init__(self, config: TrainerConfig) -> None:
        self.cfg = config
        self._seed_everything(config.seed)

        self.embedder = NumberEmbedder(dim=config.dim, hidden=config.hidden,
                                       space=config.space, hyp_scale=config.hyp_scale,
                                       norm_encode=config.norm_encode,
                                       norm_encode_C=config.norm_encode_C)
        if config.stratified:
            self.divider = StratifiedDivide(dim=config.dim, hidden=config.hidden)
        elif config.iterative:
            self.divider = IterativeDivide(dim=config.dim, hidden=config.hidden,
                                           steps=config.iterative_steps)
        else:
            self.divider = LearnedDivide(dim=config.dim, hidden=config.hidden,
                                         project=config.spherical_divide)
        self.value_dec = ValueDecoder(dim=config.dim)

        params = (
            list(self.embedder.parameters())
            + list(self.divider.parameters())
            + list(self.value_dec.parameters())
        )
        # E-017: learnable singularity token — included in optimizer.
        # Moved to GPU in train() alongside the other modules.
        self.sing_emb = None
        if config.singular_token:
            self.sing_emb = torch.nn.Parameter(
                F.normalize(torch.randn(config.dim), dim=-1)
            )
            params = params + [self.sing_emb]

        # E-020: learnable infinity embedding — used as both input and output.
        self.inf_emb = None
        if config.extended_reals:
            self.inf_emb = torch.nn.Parameter(
                F.normalize(torch.randn(config.dim), dim=-1)
            )
            params = params + [self.inf_emb]

        self.opt = AdamW(params, lr=config.lr)

        self.out_dir = config.output_dir / config.experiment_id
        self.out_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Trainer init | experiment=%s seed=%d dim=%d space=%s hyp_scale=%.3f disc=%s sph_divide=%s stratified=%s iterative=%s(steps=%d) extended_reals=%s value_weight=%.2f anchor_weight=%.2f contrastive_weight=%.2f norm_encode=%s(C=%.1f) device=%s",
            config.experiment_id, config.seed, config.dim, config.space.value,
            config.hyp_scale, config.disc_type, config.spherical_divide,
            config.stratified, config.iterative, config.iterative_steps,
            config.extended_reals, config.value_loss_weight, config.anchor_weight,
            config.contrastive_weight, config.norm_encode, config.norm_encode_C,
            _device_label(),
        )

    def train(self) -> None:
        """Run the full training loop with composite loss."""
        device = _select_device()
        self.embedder.to(device)
        self.divider.to(device)
        self.value_dec.to(device)
        if self.sing_emb is not None:
            self.sing_emb.data = self.sing_emb.data.to(device)
        if self.inf_emb is not None:
            self.inf_emb.data = self.inf_emb.data.to(device)

        for step in range(1, self.cfg.steps + 1):
            a, b = self._sample_batch(device)
            quotient = a / b  # true quotient values

            # --- embeddings ---
            e_a = self.embedder(a)
            e_b = self.embedder(b)
            e_q = self.embedder(quotient.detach())

            # --- discrimination loss: embedder must produce distinct vectors ---
            all_numbers = torch.cat([a, b, quotient.detach()])
            all_embeds = self.embedder(all_numbers)
            if self.cfg.disc_type == "cosine":
                val_loss = pairwise_cosine_discrimination_loss(all_embeds)
            elif self.cfg.disc_type == "projective":
                val_loss = projective_value_loss(all_embeds, all_numbers)
            elif self.cfg.disc_type == "riemann":
                val_loss = riemann_value_loss(all_embeds, all_numbers)
            else:
                val_loss = value_discrimination_loss(self.value_dec, all_embeds, all_numbers)

            # --- division loss (mode-dependent) ---
            flag_loss   = torch.tensor(0.0, device=device)
            anchor_loss = torch.tensor(0.0, device=device)

            if self.cfg.stratified:
                # StratifiedDivide: (embedding, flag_logit)
                # flag is trained via BCE; b < eps_max*0.1 marks singular examples
                pred, flag_logit = self.divider(e_a, e_b)
                div_loss = embedding_mse_loss(pred, e_q)
                is_singular = (b < self.cfg.eps_max * 0.1).float()
                flag_loss = F.binary_cross_entropy_with_logits(flag_logit, is_singular)
                loss = (div_loss
                        + self.cfg.value_loss_weight * val_loss
                        + self.cfg.flag_loss_weight  * flag_loss)

            elif self.cfg.iterative:
                # IterativeDivide: deep supervision — every GRU step targets e_q
                intermediates = self.divider.forward_with_intermediates(e_a, e_b)
                pred = intermediates[-1]
                div_loss = sum(embedding_mse_loss(s, e_q)
                               for s in intermediates) / len(intermediates)
                loss = div_loss + self.cfg.value_loss_weight * val_loss

            elif self.cfg.singular_token:
                # E-017: learnable singularity token — soft-weighted div_loss target.
                # As b→0, target shifts from e(a/b) toward the learnable sing_emb.
                # This breaks the root cause: div_loss no longer pulls singularity
                # output toward large-number cluster for near-zero b.
                pred = self.divider(e_a, e_b)

                # sing_w ≈ 1 when b is tiny (singular), ≈ 0 when b is large (regular)
                sing_signal = -torch.log10(b.clamp(min=1e-8))   # large for small b
                sing_w = torch.sigmoid((sing_signal - 1.0) * 3.0).unsqueeze(-1)  # (N,1)

                sing_target = F.normalize(self.sing_emb, dim=-1)  # (d,)
                sing_target_exp = sing_target.unsqueeze(0).expand_as(pred)  # (N,d)

                mse_q    = F.mse_loss(pred, e_q,             reduction='none').mean(-1)  # (N,)
                mse_sing = F.mse_loss(pred, sing_target_exp, reduction='none').mean(-1)  # (N,)
                div_loss = ((1 - sing_w.squeeze(-1)) * mse_q
                            + sing_w.squeeze(-1) * mse_sing).mean()

                # Separation: push sing_emb away from finite-number embeddings
                with torch.no_grad():
                    finite_s = torch.logspace(-1, 4, 32, device=device)
                    finite_embs = self.embedder(finite_s).detach()
                    finite_embs_n = F.normalize(finite_embs, dim=-1)  # (32, d)

                if self.cfg.sing_sep_mode == "ortho":
                    # Orthogonality: sing_emb ⊥ entire finite embedding matrix.
                    # sep_loss = mean_i [ cosine_sim(sing_emb, e_i)^2 ]
                    # Minimised → sing_emb in null space of finite embeddings.
                    cos_sims = (finite_embs_n @ sing_target)  # (32,)
                    sep_loss = cos_sims.pow(2).mean()
                else:
                    # Cosine: push sing_emb away from finite centroid
                    finite_cent = finite_embs_n.mean(0)
                    finite_cent = F.normalize(finite_cent, dim=-1)
                    sep_loss = F.cosine_similarity(
                        sing_target.unsqueeze(0), finite_cent.unsqueeze(0)
                    ).squeeze(0)

                loss = (div_loss
                        + self.cfg.value_loss_weight  * val_loss
                        + self.cfg.sing_sep_weight    * sep_loss)

            elif self.cfg.extended_reals:
                # E-020: ∞ as a first-class number.
                # inf_emb is used as both input embedding (when a=∞ or b=∞)
                # and output target (when result=∞). disc_loss includes inf_emb
                # naturally so it gets pushed away from all finite embeddings.
                # E-025: norm_encode is baked into NumberEmbedder so inf_emb (norm=1)
                # is structurally distinct from all finite e(n) everywhere, including
                # at validation time. e(0) → zero vector (tanh(0)=0) — strong create signal.
                inf_n = F.normalize(self.inf_emb, dim=-1)  # (d,)
                B = self.cfg.batch_size

                # Per-item type assignment
                r = torch.rand(B, device=device)
                is_create   = r < self.cfg.inf_create_prob
                is_recover  = (~is_create) & (r < self.cfg.inf_create_prob + self.cfg.inf_recover_prob)
                is_preserve = (~is_create) & (~is_recover) & (
                    r < self.cfg.inf_create_prob + self.cfg.inf_recover_prob + self.cfg.inf_preserve_prob)
                is_regular  = ~(is_create | is_recover | is_preserve)

                # Build input embeddings per item.
                # norm_encode is baked into embedder — e_a/e_b already have correct norms.
                # Preserve: replace numerator with inf_n (unit norm).
                e_a_full = torch.where(
                    is_preserve.unsqueeze(-1).expand_as(e_a),
                    inf_n.unsqueeze(0).expand_as(e_a),
                    e_a
                )

                # Denominator embeddings:
                # Create:   e(0) — zero vector when norm_encode (tanh(0)=0); strong signal
                # Recover:  inf_n (unit norm)
                # Regular/Preserve: e_b (embedder output)
                e_zero = self.embedder(torch.zeros(B, device=device))
                e_b_full = e_b.clone()
                e_b_full[is_create]  = e_zero[is_create]
                e_b_full[is_recover] = inf_n.unsqueeze(0).expand(is_recover.sum(), -1)

                # Target embeddings:
                # Regular:  e(a/b) — correct norm from embedder
                # Create:   inf_n  — unit norm target
                # Recover:  e(0)   — zero vector target (norm_encode) or embedder(0)
                # Preserve: inf_n
                target = e_q.clone()
                target[is_create]   = inf_n.unsqueeze(0).expand(is_create.sum(), -1)
                target[is_recover]  = e_zero[is_recover]
                target[is_preserve] = inf_n.unsqueeze(0).expand(is_preserve.sum(), -1)

                pred     = self.divider(e_a_full, e_b_full)
                div_loss = embedding_mse_loss(pred, target)

                # E-023: Contrastive loss — for inf_create items, sample a large finite
                # denominator and penalise similarity between div(a,inf) and div(a,large).
                contrastive_loss = torch.tensor(0.0, device=device)
                if self.cfg.contrastive_weight > 0.0 and is_create.any():
                    n_create = is_create.sum().item()
                    large_b = torch.empty(n_create, device=device).uniform_(1000.0, 10000.0)
                    e_large_b = self.embedder(large_b)
                    create_out    = F.normalize(pred[is_create], dim=-1)
                    large_div_out = F.normalize(self.divider(e_a_full[is_create], e_large_b), dim=-1)
                    contrastive_loss = F.cosine_similarity(create_out, large_div_out).mean()

                # Value loss: geometry-dependent.
                # "extended_value": places each e(n) at a specific latitude relative
                # to inf_n — 0 at south pole, large numbers near north pole, inf_n
                # IS the north pole. Creates the one-point compactification topology.
                # "cosine" (default): pairwise discrimination with inf_emb included.
                if self.cfg.disc_type == "extended_value":
                    # Include zero explicitly so e(0) is pushed antipodal to inf_n
                    ext_nums = torch.cat([a, b, quotient.detach(),
                                          torch.zeros(8, device=device)])
                    ext_embs = self.embedder(ext_nums)
                    val_loss = extended_value_loss(ext_embs, ext_nums, inf_n,
                                                   C=self.cfg.extended_value_C)
                else:
                    inf_batch = inf_n.unsqueeze(0).expand(8, -1)
                    aug_embeds = torch.cat([all_embeds, inf_batch], dim=0)
                    val_loss = pairwise_cosine_discrimination_loss(aug_embeds)

                loss = (div_loss
                        + self.cfg.value_loss_weight    * val_loss
                        + self.cfg.contrastive_weight   * contrastive_loss)

            elif self.cfg.product_inf:
                # E-018: product infinity coordinate.
                # Last embedding dim = 0 for finite numbers, 1 for singularity output.
                # First (dim-1) dims handle regular embedding.
                pred = self.divider(e_a, e_b)
                div_loss = embedding_mse_loss(pred, e_q)

                # Inf-coordinate loss: push last dim of ALL finite embeddings toward 0
                inf_coord_loss = all_embeds[:, -1].pow(2).mean()
                val_loss = val_loss + self.cfg.inf_coord_weight * inf_coord_loss

                loss = div_loss + self.cfg.value_loss_weight * val_loss

                # Anchor: push last dim of singularity output toward 1
                effective_anchor = self._anchor_schedule(step)
                if effective_anchor > 0.0:
                    e_zero = self.embedder(torch.zeros(self.cfg.batch_size, device=device))
                    sing_out = self.divider(e_a, e_zero)
                    anchor_loss = F.mse_loss(
                        sing_out[:, -1],
                        torch.ones(self.cfg.batch_size, device=device)
                    )
                    loss = loss + effective_anchor * anchor_loss

            else:
                # LearnedDivide (original path)
                pred = self.divider(e_a, e_b)
                if self.cfg.spherical_divide:
                    div_loss = cosine_loss(pred, e_q)
                else:
                    div_loss = embedding_mse_loss(pred, e_q)

                loss = div_loss + self.cfg.value_loss_weight * val_loss

                # Anchor loss only applies to the non-stratified, non-iterative path
                effective_anchor = self._anchor_schedule(step)
                if effective_anchor > 0.0:
                    e_zero = self.embedder(torch.zeros(self.cfg.batch_size, device=device))
                    sing_out = self.divider(e_a, e_zero)
                    if self.cfg.anchor_type == "hard" and self.cfg.anchor_pole is not None:
                        pole = torch.tensor(self.cfg.anchor_pole,
                                            device=device, dtype=torch.float32)
                        anchor_loss = F.mse_loss(sing_out,
                                                 pole.unsqueeze(0).expand_as(sing_out))
                    else:
                        with torch.no_grad():
                            log_large = torch.empty(32, device=device).uniform_(3.0, 4.0)
                            large_sample = 10.0 ** log_large
                            large_cent = self.embedder(large_sample).mean(0).detach()
                        anchor_loss = F.cosine_similarity(
                            sing_out, large_cent.unsqueeze(0).expand_as(sing_out)
                        ).mean()
                    loss = loss + effective_anchor * anchor_loss

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            if step % 1000 == 0:
                logger.info(
                    "step=%d  loss=%.6f  div=%.6f  val=%.6f  flag=%.6f  anchor=%.6f",
                    step, loss.item(), div_loss.item(), val_loss.item(),
                    flag_loss.item(), anchor_loss.item(),
                )

        self._save_checkpoint()
        logger.info("Training complete | output_dir=%s", self.out_dir)

    def _sample_batch(self, device: torch.device) -> tuple[Tensor, Tensor]:
        # Log-uniform numerators: covers [1, num_max] with equal density per decade.
        # Uniform sampling would under-represent small values (e.g. 99% of samples
        # above 1 when num_max=100 is uniform [1,100] vs log-uniform).
        log_max = torch.log10(torch.tensor(self.cfg.num_max)).item()
        log_a = torch.empty(self.cfg.batch_size).uniform_(0.0, log_max)
        a = 10.0 ** log_a

        # 50% regular denominators, 50% near-zero — trains singularity trajectory
        half = self.cfg.batch_size // 2
        b_regular = torch.empty(half).uniform_(self.cfg.eps_max * 0.1, self.cfg.eps_max)
        b_eps = torch.empty(self.cfg.batch_size - half).uniform_(
            self.cfg.eps_min, self.cfg.eps_max * 0.1
        )
        b = torch.cat([b_regular, b_eps])
        return a.to(device), b.to(device)

    def _anchor_schedule(self, step: int) -> float:
        """Linear warm-up for anchor weight. Returns effective anchor weight at this step."""
        if self.cfg.anchor_weight == 0.0:
            return 0.0
        start = self.cfg.anchor_warmup_start
        end = self.cfg.anchor_warmup_end
        if end <= start:  # no warm-up
            return self.cfg.anchor_weight
        if step <= start:
            return 0.0
        if step >= end:
            return self.cfg.anchor_weight
        return self.cfg.anchor_weight * (step - start) / (end - start)

    def _save_checkpoint(self) -> None:
        emb_path = self.out_dir / f"embedder_{self.cfg.experiment_id}.pt"
        div_path = self.out_dir / f"divider_{self.cfg.experiment_id}.pt"
        torch.save(self.embedder.state_dict(), emb_path)
        torch.save(self.divider.state_dict(), div_path)
        if self.sing_emb is not None:
            sing_path = self.out_dir / f"sing_emb_{self.cfg.experiment_id}.pt"
            torch.save(self.sing_emb.data, sing_path)
            logger.info("Checkpoint saved | embedder=%s divider=%s sing_emb=%s",
                        emb_path, div_path, sing_path)
        elif self.inf_emb is not None:
            inf_path = self.out_dir / f"inf_emb_{self.cfg.experiment_id}.pt"
            torch.save(self.inf_emb.data, inf_path)
            logger.info("Checkpoint saved | embedder=%s divider=%s inf_emb=%s",
                        emb_path, div_path, inf_path)
        else:
            logger.info("Checkpoint saved | embedder=%s divider=%s", emb_path, div_path)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _select_device() -> torch.device:
    """Prefer ROCm/CUDA GPU — ROCm exposes MI300X via torch.cuda API."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _device_label() -> str:
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"
