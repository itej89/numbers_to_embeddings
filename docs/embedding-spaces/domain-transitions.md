# Domain Transitions — How Neural Networks Move Data Between Mathematical Spaces

> Neural networks are not just function approximators in a fixed space.
> At each layer, they move data between different mathematical domains.
> That movement — those domain crossings — is the mechanism of expressivity.

---

## The Core Observation

A network with no domain crossings collapses to a single linear map:

```
W₃(W₂(W₁x)) = (W₃W₂W₁)x = Wx
```

Depth without domain crossings buys nothing. The domain crossings — activations,
normalizations, projections — are what prevent this collapse. Each one reshapes the
geometry in a way that cannot be undone by any linear map.

---

## A Transformer Layer, Traced Mathematically

```
Token IDs          → discrete set {0...V}
Embedding lookup   → ℝᵈ                   Euclidean — flat, unbounded
Q/K/V projections  → ℝᵈ                   Euclidean — linear reshape
Attention scores   → Δⁿ⁻¹                 probability simplex (softmax)
Weighted sum       → ℝᵈ                   back to Euclidean
LayerNorm          → (d-2)-sphere         manifold — fixed norm + zero mean
FFN + ReLU         → positive orthant ℝᵈ  ReLU removes the negative half-space
Second FC          → ℝᵈ                   back to Euclidean
Final softmax      → Δᵛ⁻¹                 probability simplex over vocabulary
```

Every nonlinearity and normalization is a domain crossing.

---

## Each Domain Has Different Geometry

| Domain | What it preserves | What it removes | Inductive bias |
|--------|------------------|-----------------|----------------|
| Euclidean ℝᵈ | everything | nothing | no constraint |
| Sphere Sᵈ⁻¹ (L2 norm) | direction | magnitude | angle = similarity |
| (d-2)-sphere (LayerNorm) | pattern across dims | mean and scale | standardised representation |
| Simplex Δᵈ⁻¹ (softmax) | mixture weights | scale | uncertainty, attention |
| Positive orthant (ReLU) | positive activations | negative activations | sparsity |
| Hypercube (-1,+1)ᵈ (tanh) | bounded range | large-value distinction | saturated gating |
| SO(3) / Lie groups | rotation structure | non-geometric DOF | equivariance |
| Poincaré ball (hyperbolic) | hierarchical depth | flat distances | tree structure |
| SPD manifold | covariance structure | non-PD directions | uncertainty geometry |

The network is not in one space. It routes data through a sequence of spaces where
each step makes the *next* operation more tractable.

---

## Shape vs. Distribution — A Crucial Distinction

Two independent questions about any embedding space:

**Shape** — which manifold are the points constrained to live on?

```
L2 norm  → sphere surface Sᵈ⁻¹  (norm = 1 exactly)
LayerNorm → (d-2)-sphere         (norm = √d, mean = 0)
tanh     → hypercube (-1,+1)ᵈ   (per-dimension bounded)
none     → all of ℝᵈ            (unconstrained)
```

**Distribution** — how are points spread across that manifold?

```
Same shape, different distributions:
  sphere + uniform loss          → points spread evenly (hyperspherical uniformity)
  sphere + tanh before normalize → points cluster at corners (2ᵈ poles)
  sphere + anchor loss           → singularity forced to one pole
```

Shape and distribution are controlled by different mechanisms:
- **Shape** is set by the output constraint (architectural choice)
- **Distribution** is set by the loss function, initialization, and any pre-normalization

---

## What atanh and tanh Do Geometrically

```
tanh:  ℝ → (-1, +1)        compresses — takes any real input into a bounded range
atanh: (-1,+1) → ℝ         expands — maps bounded range back out to all of ℝ
```

After L2 norm, components are already in [-1, +1]. Then:

- **tanh after L2 norm**: shrinks components slightly toward 0 (tanh(x) < x for x > 0).
  Output lives inside the sphere, roughly sphere-shaped but deflated. Not a cuboid.

- **atanh after L2 norm**: expands components outward toward ±∞. At axis-aligned
  points like [1, 0, 0, ...], atanh diverges. Output is unbounded — the opposite of
  restricting to a cuboid.

- **tanh before L2 norm**: saturates each dimension to ±1 for large inputs, so most
  vectors cluster near the 2ᵈ corner directions on the sphere. Affects distribution,
  not shape.

---

## The Norm-Encoded Ball — Separating Radial and Angular Information

A specific design where shape and distribution are deliberately decoupled along two axes:

```
direction of e(n)  →  encodes which number      (angular, on sphere)
‖e(n)‖            →  encodes magnitude of n     (radial, tanh curve)
```

```python
‖e(n)‖ = tanh(log10(|n| + 1) / C)

e(0)       → zero vector       (norm = 0, origin)
e(small n) → interior of ball  (norm small)
e(large n) → near boundary     (norm → 1)
inf_emb    → unit boundary     (norm = 1 exactly)
```

tanh here is a deliberate radial distribution — it maps the scalar value to a position
in the radial direction. The angular direction (direction of the vector) encodes identity.
This is the design used in ws_numbers from E-025 onward.

---

## The Design Question

For any problem, the architectural question is:

> Which intermediate mathematical domains make the operations I need *easy to compute*?

| Problem | Intermediate domain | Why |
|---------|-------------------|-----|
| Attention over a sequence | Simplex (softmax) | Weights must sum to 1 — a distribution |
| 3D rotation prediction | SO(3) | Composition of rotations is matrix multiplication |
| Hierarchical embedding | Hyperbolic (Poincaré ball) | Tree distances grow exponentially from root |
| Arithmetic singularities (1/0) | Norm-encoded ball | Infinity lives at the boundary, distinct from all finite values |
| Binary hashing / retrieval | {-1,+1}ᵈ (binary) | Hamming distance, extreme compression |

The architecture is a pipeline of domain crossings — each designed so that
the structure of the problem fits naturally in that domain.

---

## The Analogy to Signal Processing

This is not unique to neural networks. Signal processing has done this for decades:

```
Fourier transform:    time domain → frequency domain
                      filtering is trivial in frequency domain, hard in time domain
                      inverse transform back

Wavelet transform:    time → time-frequency domain
                      localized features visible there, not in either pure domain

Laplace transform:    differential equations → algebraic equations (easier to solve)
                      inverse transform back
```

Neural networks generalise this: the intermediate domains are **learned**, not
hand-designed. The network discovers which representation makes the task easy.
The architecture (which activation functions, which normalizations) constrains
which domains are accessible at each layer.

---

## Summary

1. **Each layer is a domain crossing** — linear map (Euclidean reshaping) followed by
   a nonlinearity or normalization that moves data to a different mathematical space.

2. **The domain determines what information is available** — on a sphere, only
   direction survives; on a simplex, only relative weights; in the positive orthant, only
   positive activations.

3. **The transitions prevent collapse** — without domain crossings, deep networks
   reduce to a single matrix multiplication.

4. **Shape and distribution are independent** — the constraint sets the manifold;
   the loss and initialization set how points are distributed on it.

5. **Architecture design = choosing the domain sequence** — the right intermediate
   spaces make target operations learnable; the wrong ones make them impossible.
