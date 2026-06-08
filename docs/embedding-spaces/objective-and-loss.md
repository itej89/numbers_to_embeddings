# Objective Functions, Loss Functions, and How Loss Structure Shapes Distributions

> The loss function is not just a number that goes down during training.
> It is a force field over the embedding space. Its structure determines
> which distributions of vectors are stable — and which are not.

---

## Objective Function vs. Loss Function

These are often used interchangeably but are distinct concepts.

**Objective function** — what you actually want to achieve. Usually not directly
computable or not differentiable.

```
"Learn embeddings where similar numbers are close"
"Classify images correctly"
"Place the singularity geometrically distinct from all finite values"
```

**Loss function** — the specific differentiable scalar you compute and minimize
via gradient descent. It is an *operationalization* of the objective.

```python
# Objective: similar things close together
# Loss (surrogate): InfoNCE contrastive loss
loss = -log(exp(sim(e_pos)) / sum(exp(sim(e_neg))))

# Objective: correct classification
# Loss (surrogate): cross-entropy   (accuracy itself is not differentiable)
loss = -log(softmax(logits)[y_true])

# Objective: singularity at geometric boundary
# Loss (surrogate): cosine similarity to inf_emb boundary parameter
loss = 1 - cosine_sim(divider(e_a, e_subnorm), inf_emb)
```

The loss is rarely the same as the objective. It is a proxy that is:
1. Differentiable (gradient descent requires this)
2. Minimized at (approximately) the same point as the true objective
3. Tractable to compute from training data

When those three conditions break down — when the loss minimum does not coincide
with the objective minimum — you get the failure modes seen throughout the experiments.

---

## The Loss as a Force Field

At each training step:

```
loss(e)        →  a scalar — how wrong you are right now
∂loss/∂e       →  a vector in ℝᵈ — which direction is downhill
e ← e - lr * ∂loss/∂e    →  one step downhill
```

The gradient `∂loss/∂e` at every point in embedding space defines a **vector field** —
a force at every location. Training is gradient flow through that force field.

**Equilibria** (where training stops) are the points where the force is zero:
`∂loss/∂e = 0`. These are local minima, saddle points, or maxima of the loss.

The distribution of embeddings at convergence is determined by which equilibria
the gradient flow settles into — not by any explicit specification of where
vectors should land.

```
Loss structure → force field → equilibria → distribution of embeddings at convergence
```

---

## How Different Loss Structures Create Different Distributions

### MSE to a fixed target

```python
loss = ‖e(x) - target‖²
∂loss/∂e = 2(e(x) - target)
```

Force direction: straight toward `target`.
Equilibrium: `e(x) = target` exactly.
Distribution: **delta function** — all embeddings snap to their respective targets.
Both direction and norm are pulled toward the target.

On a sphere (with L2 norm applied after): the radial component of the gradient is
projected out. The embedding is pulled toward the target direction but the norm stays 1.
Equilibrium: same direction as target.

### Cosine loss

```python
loss = 1 - cosine_sim(e(x), target)
∂loss/∂e  →  purely angular component (no radial force)
```

Force direction: rotate toward target direction, ignore norm.
Equilibrium: `e(x)` parallel to `target` (same direction), norm unconstrained.
Distribution: **directional clustering** — embeddings cluster in target directions,
norms drift freely unless another loss term controls them.

This is why cosine loss was used for CREATE/PRESERVE in ws_numbers E-029: the target
is `inf_emb` (a unit-norm boundary vector), and we want the divider output to point in
that direction regardless of its norm. MSE would also pull the norm toward 1, which
dilutes the directional gradient.

### Contrastive loss (InfoNCE)

```python
loss = -log( exp(sim(anchor, positive)) / sum_j(exp(sim(anchor, negative_j))) )
```

Two forces per embedding:
- Positives attract: pull anchor toward its positive pair
- Negatives repel: push anchor away from all negatives

Equilibrium: a balance between attraction and repulsion.
Distribution: **approximately uniform on the sphere** — the repulsion from many
negatives spreads embeddings evenly. This is the mathematical foundation of why
contrastive learning produces well-spread representations (hyperspherical uniformity).

### Cross-entropy

```python
loss = -log(softmax(W·e)[y_true])
```

Force: pushes the logit for the correct class up, and all others down.
Equilibrium: correct-class logit → ∞, others → -∞.
Distribution: **angularly separated clusters** — embeddings for different classes
cluster in different directions of the weight matrix W. The sphere geometry
is implicit — large logit = e(x) aligned with the corresponding row of W.

### KL divergence (VAE)

```python
loss = KL( q(z|x) || N(0, I) )
```

Force: pulls the posterior distribution toward the standard Gaussian prior.
Equilibrium: posterior = prior = N(0, I).
Distribution: **Gaussian** in latent space — embeddings are approximately normally
distributed, with mean near 0 and variance near 1.

### Uniformity loss (explicit)

```python
loss = log E[exp(-2‖e(x) - e(y)‖²)]   # over random pairs
```

Force: every pair of embeddings repels each other.
Equilibrium: maximum pairwise distance — uniform distribution on the sphere.
Distribution: **maximally spread** — the loss is minimized when embeddings are
as far apart as possible, which on a sphere is the uniform distribution.

### Norm suppression

```python
loss = ‖e(x)‖².mean()
```

Force: pulls every embedding toward the origin.
Equilibrium: zero vector.
Distribution: **concentrated at origin** — used in ws_numbers for the RECOVER case
(dividing by infinity should produce zero). Directly penalises the norm, so the
embedding collapses to the origin regardless of direction.

### Antipodal loss

```python
loss = 1 + cosine_sim(pos_inf_emb, neg_inf_emb)
```

Force: pushes `neg_inf_emb` toward the antipode of `pos_inf_emb`.
Equilibrium: `cosine_sim = -1` — the two poles are exactly opposite.
Distribution: **bipolar** — positive and negative infinity at opposite ends
of the sphere. Used in ws_numbers E-032 onward for signed arithmetic.

---

## Multiple Loss Terms — Competing Forces

When multiple loss terms are combined:

```python
total = L_task + λ₁·L_aux₁ + λ₂·L_aux₂
```

Each term generates its own gradient at each point:

```
g_task = ∂L_task/∂e      "be useful for the task"
g_aux1 = ∂L_aux1/∂e      "satisfy geometric property 1"
g_aux2 = ∂L_aux2/∂e      "satisfy geometric property 2"

g_total = g_task + λ₁·g_aux1 + λ₂·g_aux2
```

Embeddings settle at the **equilibrium of all forces combined** — the point where
the total gradient is zero. The weights λ control whose force wins when forces conflict.

**Key property:** the equilibria of the sum are NOT generally the union of the individual
equilibria. A new equilibrium emerges from the balance.

**Example from ws_numbers:**

```
div_loss alone   →  singularity output in large-number direction  (degenerate)
val_loss alone   →  discriminative embeddings, singularity undefined
div_loss + val_loss  →  discriminative embeddings + singularity near large-numbers
                         (val_loss closes the collapse; div_loss still wins on direction)
+ contrastive    →  singularity pushed away from large-numbers     (new equilibrium)
```

Each added loss term introduces a new force that reshapes the equilibrium.

---

## Loss Structure and the Manifold — How They Interact

The manifold (output constraint) and the loss function act on different things:

```
Manifold constraint:   determines WHICH POINTS ARE REACHABLE
Loss function:         determines WHICH REACHABLE POINTS ARE STABLE
```

On a sphere (L2 norm):
- All points with norm = 1 are reachable
- The loss creates a scalar field over the sphere surface
- Embeddings settle at the minima of that scalar field on the sphere

The gradient on the sphere is the **tangential gradient** — the ambient gradient
projected onto the sphere surface:

```
g_sphere = g_ambient - (g_ambient · e) * e     # remove the radial component
```

The radial force is discarded — it would move embeddings off the sphere.
Only the angular force survives. The loss structure therefore determines the
angular distribution of embeddings on the sphere.

**This is why cosine loss and MSE behave differently on a sphere:**
- MSE has both radial and angular gradient → radial part discarded → weaker angular signal
- Cosine loss has only angular gradient → full signal survives → stronger directional pull

---

## The Equilibrium Must Match the Geometry You Want

The most important design principle:

> If the geometry you want is not the **unique equilibrium** of your loss
> on your manifold, you will not reliably get it.

| Geometry wanted | Loss that makes it an equilibrium |
|---|---|
| Embeddings spread uniformly on sphere | Contrastive / uniformity loss |
| Specific vector at geometric pole | Cosine loss toward that pole |
| Zero vector for null case | Norm suppression |
| Two poles antipodal | Antipodal cosine loss |
| Monotone ordering by value | Value regression (MSE to log10(n)) |
| Different classes in different directions | Cross-entropy (implicit angular loss) |
| Posterior close to Gaussian | KL divergence toward N(0,I) |

If you want a property but have no loss term that has it as its minimum,
the network will not learn it — it will find a different equilibrium that
satisfies the losses you do have.

This was the core failure mode throughout ws_numbers E-001 through E-024:
the geometry we wanted (singularity geometrically separated from finite values)
was never the minimum of any loss term we had. It was a *hoped-for side effect*,
not an enforced equilibrium. E-025 fixed this by adding a loss term
(`extended_value_loss` + contrastive) whose minimum IS the correct topology.

---

## Applied to ws_numbers — Full Loss Breakdown

| Loss term | Force | Equilibrium contribution |
|---|---|---|
| `decomposed_loss(pred, target)` = cosine + norm_mse | Directional + norm pull toward target | Embedding points toward target direction at correct norm |
| `extended_value_loss` | Norm monotone with value; contrastive repulsion | Embeddings ordered radially; inf_emb pushed away from finite |
| `cosine_loss(pred, inf_emb)` for CREATE | Angular pull toward boundary | Divider output points toward inf_emb for subnorm denom |
| `‖pred‖².mean()` for RECOVER | Toward origin | Divider output → zero when denom is inf |
| `cosine_loss(pred, inf_emb)` for PRESERVE | Angular pull toward boundary | Divider preserves inf input |
| `antipodal_loss` | Push neg_inf toward opposite pole | pos_inf and neg_inf antipodal |
| `pred_eq.norm().pow(2)` for equal-pair subtractor | Toward origin | Subtractor → zero when inputs equal (|x|-|x|=0) |

The distribution of vectors at convergence is the simultaneous equilibrium
of all these forces — each one carving out a geometric constraint on where
embeddings are allowed to stably rest.

---

## Summary

1. **Objective** = what you want. Usually not differentiable.

2. **Loss** = a differentiable surrogate. Minimized (approximately) at the
   same point as the objective. When they diverge, training finds the loss
   minimum, not the objective minimum.

3. **Loss = force field.** The gradient at every point pulls embeddings in
   a specific direction. The distribution at convergence is the set of points
   where all forces balance (gradient = 0).

4. **Different loss structures create different equilibrium distributions:**
   - MSE → delta functions at targets
   - Cosine → directional clustering, norm free
   - Contrastive → approximately uniform on sphere
   - KL → Gaussian
   - Norm suppression → concentrated at origin
   - Antipodal → bipolar on sphere

5. **Manifold filters the force.** On a sphere, only the tangential gradient
   acts — the radial component is discarded. The loss structure on the sphere
   determines the *angular distribution*, not the radial one.

6. **Every geometric property you want must be the minimum of some loss term.**
   Properties without corresponding loss terms are hoped-for side effects —
   they may appear in some seeds and not others, and are never reliable.
