# Loss Function Design — How Losses and Constraints Interact

> How to decide what goes in your loss function, and how the loss and the
> output constraint interact geometrically during training.

---

## The Core Idea

A loss function defines a **scalar field** over the embedding space.
Training is gradient descent — the network walks downhill on that surface.

```
loss(e) = some_number      ← how wrong you are right now
gradient = ∂loss/∂e        ← which direction is downhill
update:  e ← e - lr * gradient
```

The loss doesn't tell the network what the embedding should look like.
It only says "you are this wrong, move in this direction."
The shape of the space you move in is determined by the **constraint**.

---

## How the Constraint Filters the Gradient

Without a constraint, the network moves freely in ℝᵈ.
With a constraint (e.g. unit sphere), it can only move **along the surface**.

For the sphere, the filtering is:

```
ambient gradient:    g = ∂loss/∂e              ← points anywhere in ℝᵈ

tangential gradient: g_tangent = g - (g · e) * e   ← remove radial component

update stays on sphere:
    e ← normalize(e - lr * g_tangent)
```

The radial component — the part that would change the norm — is **thrown away**.
The constraint acts as a filter on the gradient.

In PyTorch this happens automatically through the chain rule.
`F.normalize` is differentiable, so the projection is computed without extra code:

```python
# ∂normalize(x)/∂x = (I - x·xᵀ) / ||x||    ← tangential projection built in
```

**Key insight:** the loss defines a direction of movement.
The constraint defines which directions are available.
The intersection is what actually happens.

---

## How to Decide What Goes in the Loss

Answer four questions in order.

### Q1: What is the task?

Write a loss that measures failure at the task directly.

```python
# Task: learn division in latent space
div_loss = MSE(divider(e_a, e_b),  e(a/b))
```

This is sufficient only if the task loss has a **unique minimum** that also has the
geometric property you want. Usually it does not — there are many degenerate solutions
that minimize the task loss.

### Q2: What degenerate solution will the network find?

Networks find the easiest path to low loss, not the most structured one.
Anticipate the shortcut before it happens.

```
Our degenerate solution:
    e(1) = e(100) = e(10000) = same vector
    divider also outputs that vector
    → div_loss = 0  ✓  but geometry is destroyed  ✗
```

Every auxiliary loss you add should **close off a specific shortcut**.

### Q3: What property do you want that the task loss does not enforce?

Write an auxiliary loss for it. It should have exactly one minimum per embedding —
so the task loss cannot satisfy it trivially.

```python
# We want: different numbers → different embeddings
# Task loss does not enforce this (see Q2 above)
# Auxiliary loss:
val_loss = MSE(ValueDecoder(e(n)),  log10(|n| + 1))
# One correct answer per number — forces discriminability independently of division
```

### Q4: What should be impossible, not just penalized?

That is the constraint. A soft penalty can always be violated a little if the task
benefits from it. A hard architectural constraint cannot be violated at all.

```
Penalty (soft):    loss += λ * (||e||² - 1)²      ← network can cheat when beneficial
Constraint (hard): e = normalize(raw)               ← mathematically impossible to cheat
```

Use a constraint when the property is **load-bearing** — when the design depends on
it being exactly true, not approximately true.

---

## How Multiple Loss Terms Interact

Each loss term generates its own gradient — its own force pulling the embedding.

```python
total = div_loss + w * val_loss
```

At each step:
```
g_div = ∂div_loss/∂e    ← pull: "look like e(a/b)"
g_val = ∂val_loss/∂e    ← pull: "encode the actual value of n"

g_total = g_div + w * g_val
```

These forces compete. The embedding ends up at the **equilibrium** where all forces balance.

The weight `w` controls who wins when forces conflict:

```
w large → val_loss dominates → discriminative embeddings, divider may not converge
w small → div_loss dominates → division works, embeddings may collapse
w = 1.0 → forces are balanced (only works if losses are at similar scale)
```

### Choosing w

Check the raw magnitude of each loss at initialization and scale `w` so they are
comparable. If one loss is 100× larger than the other, the smaller one is inaudible —
the network ignores it entirely.

```python
# Quick check at step 0:
print(div_loss.item())    # e.g. 0.45
print(val_loss.item())    # e.g. 0.38
# Similar scale → w = 1.0 is reasonable
```

---

## What Happens in One Training Step (Sphere, Concretely)

```
1. Forward pass:
   raw = MLP(n)                    ← lives in ℝ³²
   e   = normalize(raw)            ← projected to S³¹

2. Compute loss:
   L = div_loss(e) + val_loss(e)

3. Backward pass — chain rule through normalize:
   ∂L/∂raw = ∂L/∂e · (I - e·eᵀ) / ||raw||
                       ↑
              tangential projection — radial component removed automatically

4. Update:
   raw ← raw - lr · ∂L/∂raw
   e   = normalize(raw)            ← constraint re-enforced on next forward pass
```

The constraint is enforced at every forward pass.
The backward pass computes the projected gradient automatically.
You write neither of these — PyTorch handles both through automatic differentiation.

---

## The Equilibrium Concept

Training ends when gradients are zero — when all forces balance.
The equilibrium is the geometry you get.

If the geometry you want is **not the unique equilibrium** of your loss on your manifold,
you will not reliably get it — the network will find a different equilibrium that also
satisfies the loss.

Example from ws_numbers:

| Loss term | Force | Equilibrium contribution |
|---|---|---|
| `div_loss` | "singularity output → e(a/b)" | singularity lands in large-number direction |
| `val_loss` | "e(n) → encodes value of n" | different numbers get different vectors |
| (missing) | "singularity ≠ large number" | singularity stays in large-number cluster |

V3 failed because no loss term had "singularity is geometrically distinct from large numbers"
as its minimum. The equilibrium of the two losses we had did not include that property.

---

## The Recipe

```
1. Write the task loss
         ↓
2. Run it. What degenerate geometry does the network find?
   (usually: the laziest solution that still minimizes the loss)
         ↓
3. Identify each shortcut the network is taking
         ↓
4. For each shortcut:
   ┌─ "network uses a forbidden degree of freedom"
   │    → add a hard constraint (architectural)
   └─ "network ignores a required geometric property"
        → add an auxiliary loss for that property
         ↓
5. Verify losses are at similar scale — adjust weights
         ↓
6. Ask: is the geometry I want the UNIQUE equilibrium
   of this loss on this manifold?
   If yes → done.
   If no  → go to step 3.
```

---

## Applied to ws_numbers

| Shortcut found | Root cause | Response |
|---|---|---|
| e(100) = e(10000) — saturation collapse | tanh ceiling, task loss doesn't need them different | Replace tanh → LayerNorm (hard constraint: no ceiling) |
| Division loss satisfied with collapsed embeddings | Degenerate global minimum of div_loss alone | Add val_loss (auxiliary: forces discriminability) |
| val_loss gradient weak for large numbers | log1p target compresses large-number range | Change target to log10(|n|+1) — uniform gradient per decade |
| Singularity output in large-number direction | div_loss minimum IS the large-number direction | Needs new auxiliary loss — repulsion from large-number centroid |

The last row is the open problem. The fix is a third loss term:

```python
# Hypothetical singularity anchor loss (not yet implemented)
sing_out   = divider(e_one, e_eps)         # network's answer to 1/0
large_cent = embedder(large_numbers).mean(0)
repulsion  = F.cosine_similarity(sing_out, large_cent.unsqueeze(0))
anchor_loss = repulsion.mean()             # minimize cosine sim → push apart

total = div_loss + w_val * val_loss + w_anchor * anchor_loss
```

This would make "singularity is distinct from large numbers" a true equilibrium condition,
not just a hoped-for side effect.

---

## The One-Line Summary

> **The constraint defines the space of possible equilibria.
> The loss picks which equilibrium you land in.
> If the geometry you want is not the unique equilibrium of your loss
> on your manifold, you will not get it.**
