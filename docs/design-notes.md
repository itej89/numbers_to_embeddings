# Design Notes — Conceptual Insights

Observations and analogies that clarify *why* the design works, not just *what* it does.

---

## 1. The SO(3) Analogy: Making Operations Continuous

**The shared principle across SO(3) and ws_numbers:**

> Overparameterize into a higher-dimensional space where the topology is correct,
> so that operations which were discontinuous or undefined become smooth.

### SO(3) — 3D Rotations

Rotations have 3 degrees of freedom, but naive parameterizations are discontinuous:

- **Euler angles (3D):** gimbal lock, wraparound at 2π
- **Quaternions (4D):** double-cover — q and −q represent the same rotation,
  so loss functions get confused near the seam

Fix: flatten the 3×3 rotation matrix into a **9D vector**.
The constraint RᵀR = I keeps it on the correct 3D manifold inside ℝ⁹.
Composition R₁·R₂ is now a continuous map in the 9D representation.

### ws_numbers — Arithmetic over ℝ∪{∞}

Real numbers have 1 degree of freedom, but division has a topological singularity:

- **Raw scalars:** a/0 is undefined — a discontinuity in the operation
- **Directional embeddings (unit sphere):** e(10000) and e(∞) point in the same
  direction — angularly indistinguishable, so the divider cannot tell them apart
  (funct_confusion ≈ 0.99 in E-020 through E-023)

Fix: norm-encode into a **128D ball** where:
- `e(0)` = zero vector (origin)
- `e(n)` fills the interior with `‖e(n)‖ = tanh(log₁₀(n+1) / C)`
- `inf_emb` sits near the unit-norm boundary

Division through singularities is now continuous:
as `b → 0`, `e(b) → zero vector`, and `divider(e(a), zero_vec) → inf_emb` smoothly.
No discontinuity exists in embedding space.

### Side-by-side

| | SO(3) | ws_numbers |
|---|---|---|
| True space | Rotations (3 DOF) | ℝ∪{∞} (1 DOF) |
| Discontinuous rep | Euler angles | Raw scalars / unit-sphere |
| Continuous rep | 9D flat matrix | 128D norm-encoded ball |
| Key topology | Compact Lie group | One-point compactification |
| Operations become smooth | R₁·R₂ continuous in 9D | a/b continuous through b→0 |
| Constraint enforcement | Hard: RᵀR = I (exact) | Soft: learned via value + contrastive loss |

### The One Meaningful Difference

SO(3)'s 9D embedding is **exact and lossless** — the manifold constraint is
enforced analytically. The ws_numbers embedding is **learned** — the topological
structure emerges from training pressure (extended_value_loss, contrastive_weight).

This is why we measure V_create, V_recover, V_preserve, funct_confusion:
they check how faithfully the correct topology was actually learned.

SO(3) is the "hard constraint" version of the idea.
ws_numbers is the "learned/soft" version of the same idea.

---

## 2. Internal Divide-by-Zero in the Network Itself

Our network uses `F.normalize(x, dim=-1)` internally — this divides by `‖x‖` and produces NaN if `x` is the zero vector.

**Where it appears:**
- `inf_n = F.normalize(inf_emb, dim=-1)` — in training loop and inference
- Metric computation: normalizing divider outputs before cosine similarity
- Validation scripts: normalizing `create_outs.mean(0)` for V_create

**Why it doesn't cause a practical problem in normal operation:**
- `inf_emb` is a learnable parameter that never converges to zero — the loss keeps it near the unit boundary (‖inf_emb‖ ≈ 0.945–0.979 across all seeds).
- `e(0)` = zero vector intentionally, but `F.normalize(e(0))` only appears in metrics that use norm directly (V_recover = `1 - mean(‖output‖)`), never in the divider forward pass at inference.
- Subnormal inputs `e(subnormal)` have norm ≈ 2.6e-5 in FP32 — not exactly zero — so normalization is safe.

**Explicit contract for practical implementation:**
```
VALID   inputs: any FP16-representable value in [FP16_min_subnorm, FP16_max]
VALID   zero denom: pass e(0) = zero_vector to divider → output inf_emb (by design)
INVALID input: NaN (not in FP16 representable range; undefined behavior)
INVALID output normalization of 0/0 case: divider(e(0), e(0)) output should not be normalized
```

The zero-denominator (CREATE) case is handled by passing the zero vector as a deliberate structural signal. The divider is trained to recognize near-zero norm input as "denominator is zero or subnormal" and output `inf_emb`. This is intentional architecture, not a bug.

**Why detection+replacement is NOT the right use case:**
Detecting inf_emb via `cosine_sim > 0.9` and replacing with a fallback value is structurally the same as `nan_to_num(x, nan=0.0)`. Both require a decision at the handling point. The threshold `0.9` is as arbitrary as `1e-5`. For single-operation use cases, NaN handling is simpler and good enough.

The genuine advantage is **compositionality** — inf_emb is a real vector. Arithmetic operations can continue acting on it: (a/0)+b, (a/0)×c, b/(a/0) all produce mathematically correct results if the adder and muller are trained to handle inf_emb as input. With NaN, every subsequent operation in the chain is also NaN. The chain breaks at step 1 silently. With inf_emb, one check at the END of an arbitrarily long chain tells you whether the result was finite or infinite.

This is the correct practical target. Tested in E-028.

**Unresolved — 0/0 indeterminate form:**
`divider(e(0), e(0))` produces some output vector. We do not define what it should be — 0/0 is indeterminate in mathematics and IEEE 754 produces NaN. If the caller tries to normalize this output it may get NaN. Safe API contract: do not use `divider(e(0), e(0))` without explicit handling. Record this as a known open issue.

---
