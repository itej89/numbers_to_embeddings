#!/usr/bin/env bash
# E-002: Spherical vs flat — geometry comparison
# Tests: H-002
# See: research/docs/RRS-NUM-001.md §E-002

set -euo pipefail

EXPERIMENT_ID="exp002_spherical_vs_flat"

echo "=== E-002: Spherical vs flat embedding comparison ==="

python - <<EOF
import logging
import torch
from ws_numbers.training.trainer import Trainer, TrainerConfig
from ws_numbers.embeddings.space import EmbeddingSpace
from ws_numbers.analysis.singularity import SingularityProbe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

results = {"flat": [], "spherical": []}

for space, space_key in [(EmbeddingSpace.FLAT, "flat"), (EmbeddingSpace.SPHERICAL, "spherical")]:
    for seed in [42, 123, 7]:
        cfg = TrainerConfig(
            experiment_id=f"${EXPERIMENT_ID}_{space_key}_seed{seed}",
            dim=32,
            space=space,
            steps=50_000,
            seed=seed,
        )
        trainer = Trainer(cfg)
        trainer.train()

        probe = SingularityProbe(trainer.embedder, n_eps=100, eps_min=1e-4)
        sim = probe.limit_cosine_similarity(numerator=1.0, eps_threshold=1e-2)
        results[space_key].append(sim)
        print(f"[{space_key} seed={seed}] cosine_sim={sim:.4f}")

import statistics
flat_mean = statistics.mean(results["flat"])
sph_mean = statistics.mean(results["spherical"])
delta = sph_mean - flat_mean
print(f"\nFlat mean:      {flat_mean:.4f}")
print(f"Spherical mean: {sph_mean:.4f}")
print(f"Delta:          {delta:+.4f}  (H-002 threshold: >= +0.05)")
EOF

echo "=== E-002 complete ==="
