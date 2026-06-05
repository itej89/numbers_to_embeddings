# Observability — ws_numbers
**SWG-001 §15 | Tier Assessment**

## Tier

**Tier 1 — Research / Local**  
No production SLA. Observability is logging-only; no metrics server or tracing backend required.

## Signal Inventory

| Signal | Type | Where emitted | Purpose |
|--------|------|--------------|---------|
| Training loss per 1k steps | Log (INFO) | `trainer.py` | Convergence monitoring |
| Checkpoint save path | Log (INFO) | `trainer.py` | Reproducibility |
| Seed + hardware at init | Log (INFO) | `trainer.py` | Reproducibility (SWG §8.7.5) |
| Cosine similarity result | Log (INFO) | experiment scripts | H-001/H-002 primary metric |
| Centroid distance result | Log (INFO) | experiment scripts | H-003 primary metric |

## Format

Standard Python `logging` at INFO level. Format: `%(asctime)s %(levelname)s %(message)s`.

No distributed tracing or metrics aggregation required at this tier.
