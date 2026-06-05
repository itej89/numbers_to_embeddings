#!/usr/bin/env bash
# E-003: 0/0 vs 1/0 — indeterminate form geometry
# Tests: H-003
# See: research/docs/RRS-NUM-001.md §E-003
# Blocked by: E-001, E-002 — run after best space is identified

set -euo pipefail

EXPERIMENT_ID="exp003_indeterminate_forms"
BEST_SPACE="${1:-flat}"  # pass "spherical" if E-002 confirms H-002

echo "=== E-003: 0/0 vs 1/0 centroid distance (space=${BEST_SPACE}) ==="

python - <<EOF
import logging
from ws_numbers.training.trainer import Trainer, TrainerConfig
from ws_numbers.embeddings.space import EmbeddingSpace
from ws_numbers.analysis.singularity import SingularityProbe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

space = EmbeddingSpace.FLAT if "${BEST_SPACE}" == "flat" else EmbeddingSpace.SPHERICAL
distances = []

for seed in [42, 123, 7]:
    cfg = TrainerConfig(
        experiment_id=f"${EXPERIMENT_ID}_seed{seed}",
        dim=32,
        space=space,
        steps=50_000,
        seed=seed,
    )
    trainer = Trainer(cfg)
    trainer.train()

    probe = SingularityProbe(trainer.embedder, n_eps=100, eps_min=1e-4)
    dist = probe.centroid_distance(numerator_a=1.0, numerator_b=0.0)
    distances.append(dist)
    print(f"[seed={seed}] centroid distance(1/0, 0/0) = {dist:.4f}")

import statistics
mean_dist = statistics.mean(distances)
print(f"\nMean centroid distance: {mean_dist:.4f}  (H-003 threshold: >= 0.2)")
EOF

echo "=== E-003 complete ==="
