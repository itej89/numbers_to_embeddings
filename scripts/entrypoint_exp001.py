"""Entrypoint for E-001 inside the Docker container on the MI300X cluster.

Runs flat-space singularity trajectory baseline for seeds {42, 123, 7}.
Results written to --output-dir (mapped from $WS_NUMBERS_DIR/results).

Matches experiment spec: research/docs/RRS-NUM-001.md §E-001
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--dim", type=int, default=32)
    args = parser.parse_args()

    # Log hardware — MI300X shows up as cuda via ROCm
    if torch.cuda.is_available():
        logger.info(
            "GPU available | name=%s count=%d rocm=%s",
            torch.cuda.get_device_name(0),
            torch.cuda.device_count(),
            torch.version.hip or "n/a",
        )
    else:
        logger.warning("No GPU detected — falling back to CPU")

    from ws_numbers.training.trainer import Trainer, TrainerConfig
    from ws_numbers.embeddings.space import EmbeddingSpace
    from ws_numbers.analysis.singularity import SingularityProbe

    seeds = [42, 123, 7]
    summary: list[dict] = []

    for seed in seeds:
        exp_id = f"exp001_flat_seed{seed}"
        logger.info("=== Starting %s ===", exp_id)

        cfg = TrainerConfig(
            experiment_id=exp_id,
            dim=args.dim,
            space=EmbeddingSpace.FLAT,
            steps=args.steps,
            seed=seed,
            output_dir=args.output_dir,
        )
        trainer = Trainer(cfg)
        trainer.train()

        probe = SingularityProbe(trainer.embedder, n_eps=100, eps_min=1e-4, eps_max=1.0)
        probe.embedder.eval()

        sim_1_0 = probe.limit_cosine_similarity(numerator=1.0, eps_threshold=1e-2)
        sim_0_0 = probe.limit_cosine_similarity(numerator=0.0, eps_threshold=1e-2)

        row = {
            "experiment": exp_id,
            "seed": seed,
            "space": "flat",
            "steps": args.steps,
            "dim": args.dim,
            "1_over_0_cosine_sim": round(sim_1_0, 6),
            "0_over_0_cosine_sim": round(sim_0_0, 6),
            "h001_threshold": 0.9,
            "h001_pass": sim_1_0 >= 0.9,
        }
        summary.append(row)

        logger.info(
            "[%s] 1/0 cosine_sim=%.4f (H-001 threshold=0.9 → %s)",
            exp_id, sim_1_0, "PASS" if row["h001_pass"] else "FAIL",
        )
        logger.info("[%s] 0/0 cosine_sim=%.4f", exp_id, sim_0_0)

    # Write summary JSON — immutable result record for R-001
    out_path = args.output_dir / "exp001_flat_singularity" / "R-001_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info("R-001 summary written → %s", out_path)

    # Print table
    print("\n" + "=" * 60)
    print(f"{'Seed':>6}  {'1/0 sim':>10}  {'0/0 sim':>10}  {'H-001':>6}")
    print("-" * 60)
    for r in summary:
        print(
            f"{r['seed']:>6}  {r['1_over_0_cosine_sim']:>10.4f}"
            f"  {r['0_over_0_cosine_sim']:>10.4f}"
            f"  {'PASS' if r['h001_pass'] else 'FAIL':>6}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
