#!/usr/bin/env bash
# E-001: Flat-space baseline — singularity trajectory probe
# Tests: H-001
# See: research/docs/RRS-NUM-001.md §E-001

set -euo pipefail

EXPERIMENT_ID="exp001_flat_singularity"
OUTPUT_DIR="results/${EXPERIMENT_ID}"

echo "=== E-001: Flat singularity baseline ==="
echo "Output: ${OUTPUT_DIR}"

python - <<EOF
import logging
import torch
from ws_numbers.training.trainer import Trainer, TrainerConfig
from ws_numbers.embeddings.space import EmbeddingSpace
from ws_numbers.analysis.singularity import SingularityProbe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

for seed in [42, 123, 7]:
    cfg = TrainerConfig(
        experiment_id=f"${EXPERIMENT_ID}_seed{seed}",
        dim=32,
        space=EmbeddingSpace.FLAT,
        steps=50_000,
        seed=seed,
    )
    trainer = Trainer(cfg)
    trainer.train()

    probe = SingularityProbe(trainer.embedder, n_eps=100, eps_min=1e-4, eps_max=1.0)
    sim = probe.limit_cosine_similarity(numerator=1.0, eps_threshold=1e-2)
    print(f"[seed={seed}] 1/0 cluster cosine similarity: {sim:.4f}")

EOF

echo "=== E-001 complete. Results in ${OUTPUT_DIR} ==="
