"""Validation script for E-001 results.

Checks whether cosine_sim = 1.0 is genuine convergence or trivial tanh saturation.

Four tests:
  V1 — Discriminability: e(1), e(10), e(100), e(1000) must be distinguishable
       (sim << 1.0). If the net saturates everything to the same vector, V1 fails.
  V2 — Trajectory shape: cosine sim between consecutive e(1/eps_n) must INCREASE
       monotonically as eps decreases. Trivial saturation → flat sim everywhere.
  V3 — Singularity vs large-number separation: centroid of {e(1/eps): eps<0.01}
       must differ from centroid of {e(n): n in [100,1000]}. If they're the same
       point, 1/0 is just "big number", not a special representation.
  V4 — 0/0 vs 1/0 centroid distance: early E-003 preview.
       If both collapse to the same point → wheel-like (interesting but different).
       If they're distinct → richer structure.
"""

from __future__ import annotations

import json
import sys
import logging
from pathlib import Path

import torch
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
log = logging.getLogger(__name__)

RESULTS_DIR = Path("$WS_NUMBERS_DIR/results")
SEEDS = [42, 123, 7]

sys.path.insert(0, "$WS_NUMBERS_DIR/src")
from ws_numbers.embeddings.number_embedder import NumberEmbedder
from ws_numbers.embeddings.space import EmbeddingSpace


def load_embedder(seed: int) -> NumberEmbedder:
    ckpt = RESULTS_DIR / f"exp001_flat_seed{seed}" / f"embedder_exp001_flat_seed{seed}.pt"
    model = NumberEmbedder(dim=32, hidden=128, space=EmbeddingSpace.FLAT)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a.flatten(), dim=0)
    b = F.normalize(b.flatten(), dim=0)
    return (a * b).sum().item()


def pairwise_mean_sim(vecs: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity of a set of vectors."""
    normed = F.normalize(vecs, dim=-1)
    sim = normed @ normed.T
    n = sim.shape[0]
    off_diag = sim[~torch.eye(n, dtype=torch.bool)]
    return off_diag.mean().item()


@torch.no_grad()
def run_validation(seed: int) -> dict:
    log.info("=== Validating seed=%d ===", seed)
    model = load_embedder(seed)

    # --- V1: Discriminability of regular numbers -------------------------
    regular = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    reg_embeds = model(torch.tensor(regular))           # (5, 32)
    v1_sim = pairwise_mean_sim(reg_embeds)
    # Check each consecutive pair too
    consec_sims = [cosine_sim(reg_embeds[i], reg_embeds[i+1]) for i in range(len(regular)-1)]
    log.info("V1 discriminability | pairwise_mean_sim(regular)=%.4f  (should be << 1.0)", v1_sim)
    for i, s in enumerate(consec_sims):
        log.info("  e(%g) vs e(%g) = %.4f", regular[i], regular[i+1], s)

    # --- V2: Trajectory shape --------------------------------------------
    eps_grid = torch.logspace(-4, 0, 50)               # 50 points from 1e-4 to 1
    values = torch.tensor([1.0 / e.item() for e in eps_grid])  # large → small
    embeds = model(values)                             # (50, 32)

    # Cosine sim between consecutive trajectory points
    normed = F.normalize(embeds, dim=-1)
    consec_traj = [(normed[i] * normed[i+1]).sum().item() for i in range(49)]
    # Is sim increasing as eps decreases (i.e. as we go from index 49→0)?
    # eps_grid is ascending (small eps at index 0, large eps at index 49)
    # so trajectory[0] = e(1/1e-4) = e(10000), trajectory[49] = e(1/1.0) = e(1)
    # We want sim to increase as we go toward smaller eps (index 0)
    # i.e. consec_traj[0] (between idx 0 and 1) should be highest
    is_monotone = all(consec_traj[i] >= consec_traj[i+1] - 1e-3 for i in range(48))
    sim_at_large_eps = consec_traj[-1]   # near e(1) vs e(1.1) — should be low
    sim_at_small_eps = consec_traj[0]    # near e(10000) vs e(12589) — should be high
    log.info(
        "V2 trajectory shape | sim_near_singular=%.4f  sim_far_from_singular=%.4f  monotone=%s",
        sim_at_small_eps, sim_at_large_eps, is_monotone
    )

    # --- V3: Singularity cluster vs large-number cluster -----------------
    # Singularity cluster: 1/eps for eps < 0.01  →  values > 100
    small_eps = eps_grid[eps_grid < 0.01]
    sing_values = torch.tensor([1.0 / e.item() for e in small_eps])
    sing_embeds = model(sing_values)
    sing_centroid = F.normalize(sing_embeds.mean(dim=0), dim=0)

    # Large-number cluster: integers 100..1000 (same magnitude range, but from division-free path)
    large_vals = torch.linspace(100, 1000, 20)
    large_embeds = model(large_vals)
    large_centroid = F.normalize(large_embeds.mean(dim=0), dim=0)

    v3_dist = 1.0 - (sing_centroid * large_centroid).sum().item()
    log.info(
        "V3 singularity vs large-number | cosine_distance=%.4f  (>0.05 → distinct representations)",
        v3_dist
    )

    # --- V4: 0/0 vs 1/0 centroid distance --------------------------------
    values_0 = torch.tensor([0.0 / e.item() for e in small_eps])   # all zeros
    embeds_0 = model(values_0)
    centroid_0 = F.normalize(embeds_0.mean(dim=0), dim=0)
    v4_dist = 1.0 - (sing_centroid * centroid_0).sum().item()
    log.info(
        "V4 0/0 vs 1/0 centroid distance=%.4f  (>0.2 → distinct; ~0 → wheel-like collapse)",
        v4_dist
    )

    # --- Raw output sanity check -----------------------------------------
    log.info("Raw output check:")
    for val in [1.0, 100.0, 10000.0, 1.0/1e-4]:
        e = model(torch.tensor(val))
        log.info("  e(%.1f) norm=%.4f  mean=%.4f  max=%.4f  min=%.4f",
                 val, e.norm().item(), e.mean().item(), e.max().item(), e.min().item())

    return {
        "seed": seed,
        "V1_pairwise_mean_sim_regular": round(v1_sim, 4),
        "V1_pass": v1_sim < 0.95,
        "V2_sim_near_singular": round(sim_at_small_eps, 4),
        "V2_sim_far_from_singular": round(sim_at_large_eps, 4),
        "V2_monotone": is_monotone,
        "V3_sing_vs_large_dist": round(v3_dist, 4),
        "V3_pass": v3_dist > 0.05,
        "V4_0_over_0_vs_1_over_0_dist": round(v4_dist, 4),
    }


if __name__ == "__main__":
    all_results = []
    for seed in SEEDS:
        r = run_validation(seed)
        all_results.append(r)

    out_path = RESULTS_DIR / "R-001_validation.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    log.info("Validation written → %s", out_path)

    print("\n" + "=" * 70)
    print(f"{'Seed':>6}  {'V1 disc':>8}  {'V1':>5}  {'V2 near':>8}  {'V2 far':>8}  {'V3 dist':>8}  {'V3':>5}  {'V4 dist':>8}")
    print("-" * 70)
    for r in all_results:
        print(
            f"{r['seed']:>6}  {r['V1_pairwise_mean_sim_regular']:>8.4f}  "
            f"{'PASS' if r['V1_pass'] else 'FAIL':>5}  "
            f"{r['V2_sim_near_singular']:>8.4f}  {r['V2_sim_far_from_singular']:>8.4f}  "
            f"{r['V3_sing_vs_large_dist']:>8.4f}  {'PASS' if r['V3_pass'] else 'FAIL':>5}  "
            f"{r['V4_0_over_0_vs_1_over_0_dist']:>8.4f}"
        )
    print("=" * 70)
    print()
    print("VERDICT:")
    for r in all_results:
        genuine = r["V1_pass"] and r["V2_monotone"] and r["V3_pass"]
        saturation = not r["V1_pass"]
        print(f"  seed={r['seed']}: {'GENUINE convergence' if genuine else 'TRIVIAL SATURATION — results invalid' if saturation else 'AMBIGUOUS — review V2/V3'}")
