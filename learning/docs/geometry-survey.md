# Geometry Survey: Spaces for Neural Arithmetic Through Singularities

**Date:** 2026-06-04  
**Purpose:** Find embedding spaces where 1/0 = ∞ is a first-class representable point,
making division a continuous closed operation — not a wall.

---

## The Core Problem

The Poincaré ball fails because:
- Its boundary (norm=1, metrically = ∞) is **not a point in the manifold** — it is unreachable
- The boundary is an entire (d-1)-sphere, not a single point — so there is no canonical ∞ direction
- The anchor loss is a workaround for both of these facts

What we need: a **compact** manifold where ∞ is a genuine interior point.

---

## 1. Mathematical Structures That Define 1/0

### Wheel Algebra (Carlström 2004)
- Extends any ring with a total reciprocal `/` and two new elements: `/0 = ∞` and `0/0 = ⊥`
- All four arithmetic operations are **total** — no exceptions ever thrown
- `⊥` absorbs everything (like NaN but equationally axiomatized)
- The wheel over ℝ is topologically: a circle (RP¹) plus a center point ⊥
- **Best algebraic target** for what we are trying to build
- Ref: Carlström (2004), *Mathematical Structures in Computer Science* 14(1)

### Projective Line RP¹
- ℝ ∪ {∞} as a circle — `1/0 = ∞` is a smooth point, not a limit
- `1/x` is a smooth involution on RP¹ (swaps 0 and ∞)
- Addition/multiplication still have ambiguities at ∞ (not a full field)
- Topologically S¹ — compact, no boundary
- **Best for scalar division**: makes `1/x` totally defined and continuous

### Riemann Sphere S²
- One-point compactification of ℂ: adds a single ∞ point, giving S²
- Möbius transformations `f(z) = (az+b)/(cz+d)` are **smooth bijections of S²**
- `f(z) = 1/z` maps 0 → ∞ and ∞ → 0, both smooth
- ∞ is a first-class interior point — topologically identical to 0
- **Best geometric space** for arithmetic through singularities
- Neural network tooling exists: Möbius CNNs (Mitchel et al., SIGGRAPH 2022)
- Ref: Mitchel et al., https://www.cs.jhu.edu/~misha/MyPapers/SIG22b.pdf

### Meadows (Bergstra & Tucker 2006)
- Total algebra where `1/0 = 0` (inversive meadow) or `1/0 = ⊥` (common meadow)
- `1/0 = 0` convention breaks analytic continuity — not useful for our purpose
- Common meadow ⊥ is like IEEE NaN but with `⊥ = ⊥` (reflexive)
- Useful as a **specification framework**, not an embedding space

### Extended Real Line / Compactifications
- **One-point (Alexandroff)**: ℝ ∪ {∞} ≅ S¹ — single unsigned ∞, `1/x` total
- **Two-point**: ℝ ∪ {+∞,-∞} ≅ [0,1] — signed infinities, `1/x` still breaks at 0
- For arithmetic: one-point is more natural (reciprocal is a total involution)

---

## 2. Alternative Embedding Spaces

### Lorentz / Hyperboloid Model H^n
- H^n as upper sheet of hyperboloid in Minkowski space
- **More numerically stable** than Poincaré ball (no NaN near boundary)
- Preferred for Fully Hyperbolic NNs (Chen et al. ACL 2022, Bdeir et al. ICLR 2024)
- **No intrinsic infinity point** — same fundamental problem as Poincaré ball
- Better numerical platform, same topology limitation
- Refs: arXiv:2105.14686, arXiv:2303.15919

### Klein Disk Model
- Geodesics are Euclidean straight lines — simpler to visualize
- Boundary = infinity, same as Poincaré ball
- NeurIPS 2024 paper shows it is equivalent to Poincaré ball under a projective rescaling
- No advantage for our singularity problem
- Ref: arXiv:2410.16813

### Complex Hyperbolic Space CH^n
- Hyperbolic space over ℂ — sectional curvatures in [-1, -1/4]
- Boundary at infinity is S^{2n-1} (richer than H^n's S^{n-1})
- Kähler structure connects to complex geometry
- No neural network tooling yet — emerging area
- Could be relevant for complex-valued arithmetic

### Ultra-hyperbolic / Pseudo-Riemannian (Signature p,q)
- Metric with p positive and q negative eigenvalues
- Signature (p,q) unifies hyperbolic and spherical curvatures in one manifold
- UltraE (KDD 2022) demonstrates for knowledge graph embeddings
- Non-positive-definite metric complicates optimization
- Ref: arXiv:2206.00449

### Product Manifolds H^n × S^m (Mixed Curvature)
- Gu et al. ICLR 2019: embed in product of hyperbolic + spherical + Euclidean
- 30%+ distortion reduction over single-geometry embeddings
- S^m component is compact — could host ∞ as a designated pole
- H^n still lacks a representable ∞ point
- Good incremental option: use S^m pole as ∞, H^n for finite numbers
- Refs: ICLR 2019, arXiv:2309.04082

### Anti-de Sitter Space (AdS)
- Lorentzian manifold, negative curvature, appears in AdS/CFT
- Möbius/conformal transformations are AdS isometries
- AdS-GNN (2024) shows practical use for point clouds
- Conformal boundary is S^{n-1} × ℝ — richer than simple compactification
- Interesting but complex to work with

### Gyrovector Spaces (Ungar)
- Algebraic structure for hyperbolic geometry, analogous to vector spaces for Euclidean
- Möbius addition (⊕) and scalar multiplication (⊗) are the hyperbolic analogs
- κ-stereographic model: single κ parameter interpolates hyperbolic (κ<0), Euclidean (κ=0), spherical (κ>0)
- **Key insight**: κ > 0 → spherical → compact → ∞ addressable as a pole
- Learning κ is a practical path to finding the right geometry
- Refs: arXiv:1805.09112 (HNN), arXiv:Ec85b0tUwbA (HNN++)

### Siegel Upper Half Space
- Generalizes Poincaré half-plane to matrix-valued points
- Symplectic group Sp(2n,ℝ) as symmetry group
- Siegel NNs demonstrated in 2024 (arXiv:2511.09577)
- Boundary = real symmetric matrices (Shilov boundary)
- Indirect connection to scalar singularities

---

## 3. Recent Relevant Neural Network Work (2022–2024)

| Paper | Venue | Key Contribution |
|---|---|---|
| Chen et al., "Fully Hyperbolic NNs" | ACL 2022 | Lorentz model layers without tangent-space approximation |
| Bdeir et al., "Fully Hyperbolic CNNs" | ICLR 2024 | First fully hyperbolic vision network |
| Mitchel et al., "Möbius Convolutions" | SIGGRAPH 2022 | CNNs on S² treating ∞ as a regular point |
| Gu et al., "Mixed-Curvature Spaces" | ICLR 2019 | Product H^n × S^m × E^k embeddings |
| Xiong et al., UltraE | KDD 2022 | Pseudo-Riemannian (p,q) embeddings |
| Nguyen, "Matrix Manifold NNs" | ICML 2023 | Gyrovector approach to matrix manifolds |
| Siegel NNs | 2024 | Sp(2n,ℝ)-equivariant networks |

**Gap**: No existing work treats `1/0` as a first-class neural network output. This is the novel contribution.

---

## 4. Tropical Geometry (Analytical Lens)

- Replaces (ℝ, +, ×) with (ℝ ∪ {-∞}, max, +)
- ReLU networks ARE tropical rational functions — piecewise-linear functions
- Tropical varieties describe the singular locus (where network transitions between linear regions)
- Not useful as an embedding space (no smooth manifold structure)
- **Useful for analysis**: characterizes exactly where and why the network fails at singularities
- Refs: arXiv:2403.11871, arXiv:2501.18915 (Neuroalgebraic Geometry)

---

## 5. Candidate Space Comparison

| Space | Compact | ∞ is interior point | Division smooth | NN tooling | Priority |
|---|---|---|---|---|---|
| Poincaré ball | No | No (boundary) | No | Excellent | Current — needs anchor |
| **Riemann sphere S²** | **Yes** | **Yes** | **Yes** | Moderate | **Top candidate** |
| **RP¹ (projective line)** | **Yes** | **Yes** | **Partial** | None | **Best for 1D scalar** |
| **Wheel over RP¹** | Yes | Yes | Yes (total) | None yet | Best algebra, no tooling |
| Lorentz H^n | No | No | No | Excellent | More stable, same problem |
| Product H^n × S^m | Partial | Partial | No | Good | Incremental improvement |
| κ-stereo (learned κ) | When κ>0 | When κ>0 | Partial | Good (HNN++) | Learnable geometry |
| AdS | No | No | Partial | Emerging | Complex, related |
| Tropical | No | Boundary only | No | Analytical | Analysis only |

---

## 6. Actionable Experiment Directions

### E-010 (planned): Norm regression loss — Poincaré ball with monotone radial encoding
- `norm(e(n)) = tanh(log10(n+1)/C)` — larger numbers closer to boundary
- If div_loss then drives singularity outputs toward the boundary naturally
- Stays in Poincaré ball, no new manifold tooling needed
- Tests whether correct norm encoding is sufficient without anchor loss

### E-011 (proposed): Riemann Sphere S² output space
- Output dimension d=2 (complex number on unit sphere via stereographic projection)  
- Division map as a learned Möbius transformation
- ∞ is a first-class point — north pole of S²
- 0 is the south pole, finite numbers are interior
- No anchor loss needed: the geometry handles it
- Ref: Mitchel et al. SIGGRAPH 2022 for S² CNN tooling

### E-012 (proposed): κ-stereographic with learnable curvature
- Use HNN++ κ-stereographic framework
- Initialise κ near 0 (Euclidean), let it learn
- If κ converges to > 0, geometry is spherical → compact → ∞ addressable
- If κ < 0, hyperbolic — same problem as current
- Clean ablation: does the right geometry emerge from data?

### E-013 (proposed): Wheel algebra output — RP¹ + ⊥ token
- Output as (angle on S¹, is_bottom) pair
- Angle encodes position on projective line (0 and ∞ are antipodal)
- is_bottom flag for 0/0 = ⊥
- Algebraically complete — all four operations total
- Novel: no existing neural wheel implementation

---

## Key References

- Carlström (2004). Wheels — on division by zero. *MSCS* 14(1). https://www2.math.su.se/reports/2001/11/2001-11.pdf
- Nickel & Kiela (2017). Poincaré Embeddings for Learning Hierarchical Representations. NeurIPS.
- Nickel & Kiela (2018). Learning Continuous Hierarchies in the Lorentz Model. ICML. arXiv:1806.03417
- Ganea et al. (2018). Hyperbolic Neural Networks. NeurIPS. arXiv:1805.09112
- Gu et al. (2019). Learning Mixed-Curvature Representations. ICLR. 
- Shimizu et al. (2021). Hyperbolic Neural Networks++. ICLR.
- Chen et al. (2022). Fully Hyperbolic Neural Networks. ACL. arXiv:2105.14686
- Mitchel et al. (2022). Möbius Convolutions for Spherical CNNs. SIGGRAPH. 
- Xiong et al. (2022). Ultrahyperbolic Knowledge Graph Embeddings. KDD. arXiv:2206.00449
- Bdeir et al. (2024). Fully Hyperbolic Convolutional Neural Networks. ICLR. arXiv:2303.15919
- Nguyen et al. (2024). Siegel Neural Networks. arXiv:2511.09577
- arXiv:2403.11871. The Real Tropical Geometry of Neural Networks (2024).
- arXiv:2501.18915. An Invitation to Neuroalgebraic Geometry (2025).
