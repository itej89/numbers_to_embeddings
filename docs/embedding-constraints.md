# Embedding Space Constraints — A Practical Reference

> A map of output constraints used to shape the geometry of learned representations.
> The core idea: every constraint removes a degree of freedom, forcing the network
> to encode task-relevant information in what remains.

---

## The General Principle

```
To shape embedding geometry:

1. Constrain the output manifold      (L2-norm → sphere, tanh → hypercube, ...)
2. Add auxiliary losses that reward   the geometric property you want
3. The task loss trains the operation (e.g. division, classification)
4. The auxiliary loss trains the      representation independently

The equilibrium between losses is the geometry you get.
```

The constraint tells the network **what information is unavailable**. The loss then
has to solve the task using only what's left. That tension is where structure emerges.

---

## 1. Norm Constraints — control vector length

### L2 Normalization (unit sphere Sᵈ)

```python
x_out = x / ||x||₂          # F.normalize(x, dim=-1)
```

Every vector has length 1. Only **direction** matters — magnitude is removed entirely.

- **What it forces:** all embeddings on the surface of a unit ball. Two numbers can only
  differ in angle, not in how "big" their vectors are.
- **Used in:** face recognition (FaceNet), contrastive learning (SimCLR, CLIP),
  normalized word2vec, our **E-002 (SPHERICAL space)**.
- **Effect in ws_numbers:** V1 mean pairwise sim dropped from 0.84–0.90 (flat) to
  0.66–0.72 (spherical) — more angular spread, better discriminability.

### Max-norm Clipping

```python
x_out = x * min(1, c / ||x||)
```

Vectors can be anywhere **inside** a ball of radius `c`. Allows magnitude, prevents explosion.

- **Used in:** RNN gradient clipping, embedding regularization in recommendation systems.

### Tanh / Sigmoid (hypercube)

```python
tanh(x)    ∈ (-1, +1)ᵈ      # per-dimension bound
sigmoid(x) ∈  (0,  1)ᵈ
```

Each dimension independently bounded. Vectors live in a hypercube.

- **Used in:** VAE decoders, old RNNs, binary-ish embeddings.
- **Danger:** saturates for large inputs — all large values map to ±1, collapsing
  distinct numbers to the same vector. **This was our v1 bug:**
  `e(100) ≈ e(10000) ≈ ±1` trivially, giving false cosine sim = 1.0.

---

## 2. Distribution Constraints — control the shape across dimensions

### LayerNorm

```python
(x - mean(x)) / std(x)      # across the d dimensions of one vector
```

Zero mean, unit variance **per vector**. Norm is unbounded — distinct numbers can
occupy distinct directions in ℝᵈ with no saturation ceiling.

- **Used in:** every Transformer layer, our **v3 fix** replacing tanh.
- **Key difference from tanh:** LayerNorm normalises the *pattern* across 32 channels,
  not the magnitude. Two different numbers produce different patterns → different vectors.

### BatchNorm

```python
(x - mean_batch(x)) / std_batch(x)     # across the batch dimension
```

Normalizes across samples, not dimensions. Keeps activations in a good range during training.

- **Used in:** CNNs, GANs.
- **Caveat:** batch-dependent at inference — less common for embeddings that must be
  consistent across batch sizes.

### Softmax (probability simplex)

```python
exp(xᵢ) / Σ exp(xⱼ)         # all dims ≥ 0, sum to 1
```

Vector lives on the simplex — a "face" of a hypercube. Encodes a **distribution**
over categories, not a point in space.

- **Used in:** classification heads, attention weights, topic models (LDA),
  mixture of experts.

---

## 3. Manifold Constraints — curved surfaces

### Hyperbolic Space — Poincaré Ball

```python
x_hyp = tanh(||x||) * (x / ||x||)    # project into open unit ball
```

Vectors live inside an open ball, but distance grows **exponentially** toward the
boundary. Points near the edge are "at infinity." Capacity scales exponentially
with radius — hyperbolic space can embed trees exactly.

- **Used in:** hierarchical embeddings (Nickel & Kiela 2017), knowledge graphs,
  taxonomy/ontology learning.
- **Relevance to ws_numbers:** the boundary of the Poincaré ball is a natural
  geometric home for `1/0` — it is literally the point at infinity of hyperbolic space.
  A candidate for E-004.

### Hyperbolic Space — Lorentz / Hyperboloid Model

```python
# point on upper sheet: x₀² - x₁² - ... - xd² = 1, x₀ > 0
```

Equivalent to Poincaré ball, numerically more stable for optimization.

- **Used in:** HNN++ (Gao et al.), mixed-curvature product spaces.

### Lie Groups — SO(3), SE(3)

```python
# rotation matrix: R^T R = I, det(R) = 1
```

Embeddings are rotation (or rigid-body) matrices. Constraint is orthogonality +
unit determinant. The group structure means composition of embeddings = composition
of transformations.

- **Used in:** 3D pose estimation, robotics, molecular conformation (AlphaFold uses
  SE(3) frames), equivariant networks.

### Stiefel Manifold

```python
# X ∈ ℝⁿˣᵏ  such that  X^T X = Iₖ
```

k orthonormal vectors in ℝⁿ. Generalization of rotation matrices.

- **Used in:** subspace learning, PCA as a learned layer, equivariant feature maps.

### SPD Manifold (symmetric positive definite matrices)

```python
M = A^T A + εI      # always positive definite by construction
```

Embeddings are covariance matrices. The natural metric is Riemannian (not Euclidean).

- **Used in:** EEG/BCI (covariances between electrodes), diffusion tensor MRI,
  few-shot learning via covariance descriptors.

---

## 4. Discreteness Constraints — quantize the space

### Vector Quantization (VQ)

```python
z_q = codebook[argmin_k ||z - eₖ||]    # snap to nearest learned centroid
# gradient: straight-through estimator (copy gradient, ignore argmin)
```

Embeddings snap to a finite set of learned centroids. Creates an **information
bottleneck** — the network must compress into one of K slots.

- **Used in:** VQ-VAE, DALL-E (image tokens), EnCodec (audio codec), discrete
  world models.

### Binary Constraints

```python
sign(x) ∈ {-1, +1}ᵈ
```

Embeddings are bit vectors. Distance = Hamming distance. Extremely compact.

- **Used in:** image retrieval (locality-sensitive hashing), memory-efficient
  nearest-neighbor search, spiking neural networks.

---

## 5. Structural Constraints — enforce relationships between dimensions

### Orthogonality Between Factor Groups

```python
loss += λ * ||W^T W - I||_F²     # penalize correlation between factors
```

Different "slots" in the embedding are forced to be uncorrelated — each encodes
independent information.

- **Used in:** disentangled representations (β-VAE), independent component analysis,
  capsule networks.

### Monotonicity

```python
# cumsum of softplus ensures f(n+1) > f(n) along an axis
```

Embedding of n+1 is always "greater" than n along some dimension. Encodes ordering.

- **Used in:** ordinal regression, ranking models. Our `log10(|n|+1)` value target
  implicitly encourages this — the ValueDecoder must predict a monotone function.

### Causal / Triangular Structure

Coupling layers in normalizing flows enforce an invertible, volume-preserving map
by construction — each output dimension depends only on previous ones.

- **Used in:** normalizing flows (RealNVP, Glow), autoregressive models, exact
  likelihood estimation.

---

## Summary Table

| Constraint | Space | Removes | Key property | Example use |
|------------|-------|---------|-------------|-------------|
| L2 normalize | Sᵈ sphere | magnitude | direction only | CLIP, FaceNet, **ws_numbers E-002** |
| Tanh | [-1,1]ᵈ hypercube | large-value distinction | bounded per-dim | Old RNNs, **ws_numbers v1 bug** |
| Softmax | simplex | scale | sums to 1 | Classification, attention |
| LayerNorm | ℝᵈ zero-mean/unit-var | per-vector scale/shift | no saturation | Transformers, **ws_numbers v3** |
| Poincaré ball | hyperbolic | — | exponential capacity at boundary | Hierarchies, knowledge graphs |
| SO(3)/SE(3) | rotation/rigid group | non-geometric dof | equivariance | AlphaFold, robotics |
| VQ codebook | discrete set | continuous variation | compression bottleneck | VQ-VAE, DALL-E |
| SPD manifold | positive-definite matrices | non-covariance structure | Riemannian geometry | EEG, diffusion MRI |
| Stiefel | orthonormal frames | non-orthogonal dof | subspace structure | Equivariant nets |
| Binary | {-1,+1}ᵈ | real-valued gradients | Hamming distance | Hashing, retrieval |
| Monotone | ordered ℝ | non-monotone maps | encodes ordering | Ordinal regression |

---

## Connection to ws_numbers

| What we used | Where | Effect |
|---|---|---|
| Tanh output | v1 (bug) | Saturation collapse — e(100)=e(10000) |
| LayerNorm output | v3 (fix) | Unbounded norm, distinct directions per number |
| L2 normalize (sphere) | E-002 | Better discriminability; singularity 10× more separated from large-number cluster; same div_loss shape |
| log10 value target | v3 auxiliary loss | Uniform gradient signal per decade — prevents large numbers dominating the loss |
| Log-uniform sampler | v3 training data | Equal training density per decade — prevents small numbers being under-represented |

The next candidate to try: **Poincaré ball** — where the boundary is geometrically
defined as infinity, giving the network a natural home for `1/0` that is topologically
distinct from all finite numbers.
