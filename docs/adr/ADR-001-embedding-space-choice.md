# ADR-001: Embedding Space Variants

**Date:** 2026-06-02  
**Status:** Accepted  
**Deciders:** itej89  

## Context

The number embedder must map ℕ to a continuous vector space. The choice of space geometry determines:
1. Whether the embedding output is bounded (required for singularity limit analysis)
2. What topology the "infinity" point lives on

## Decision

Support two spaces in the initial implementation, selected via `EmbeddingSpace` enum:

| Space | Implementation | Rationale |
|-------|---------------|-----------|
| `FLAT` | tanh output layer | Simple bounded baseline; matches NALU literature |
| `SPHERICAL` | L2-normalise output | Compact manifold; infinity maps to a pole |

Hyperbolic space (Poincaré disk) is deferred until H-001 and H-002 results determine whether compactness helps. Adding it prematurely would complicate the baseline comparison.

## Consequences

- Both spaces are bounded: tanh gives `(-1,1)^d`; sphere gives `S^d`. Both support singularity limit analysis.
- Spherical space loses magnitude information — arithmetic identities may be harder to learn.
- Hyperbolic will be ADR-002 if H-002 shows spherical wins significantly.
