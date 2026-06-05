# Training Tricks — Four Design Choices That Shape Geometry

> A walkthrough of the four specific tricks used in ws_numbers v3,
> why each one was needed, and the general principle behind each.
>
> Companion documents:
>   docs/embedding-constraints.md  — full catalogue of output constraints
>   docs/loss-design.md            — how losses and constraints interact

---

## Overview

| Trick | What it fixes | Where in code |
|-------|--------------|---------------|
| 1. Output constraint (sphere vs flat) | Forces direction-only encoding | `space.py` — `F.normalize` |
| 2. LayerNorm replaces tanh | Prevents saturation collapse | `number_embedder.py` — final layer |
| 3. Composite loss | Closes off the degenerate collapsed solution | `trainer.py` — `div_loss + val_loss` |
| 4. Log-uniform sampler | Gives equal training signal across all scales | `trainer.py` — `_sample_batch` |

---

## Trick 1: Output Constraint — Sphere vs Flat

### What it does

The entire difference between E-001 (flat) and E-002 (spherical) is one line:

```python
def project(x, space):
    if space is EmbeddingSpace.FLAT:
        return x                      # passthrough — live in ℝ³²

    if space is EmbeddingSpace.SPHERICAL:
        return F.normalize(x, dim=-1) # project onto S³¹, norm = 1 always
```

`F.normalize` divides each vector by its own length: `x_out = x / ||x||`.
Every embedding lands on the surface of a unit ball — norm is always exactly 1.

### What it forces

In flat space, the network can represent "bigger number" by making the vector longer.
Magnitude carries information.

On the sphere, every vector has norm 1. The network **cannot use magnitude**.
Every distinction between numbers must be encoded as an **angle**.

### Effect in ws_numbers

- V1 mean pairwise sim: 0.84–0.90 (flat) → 0.66–0.72 (spherical)
  — the sphere forces more angular spread, better discriminability
- V3 singularity separation: 0.003–0.007 (flat) → 0.013–0.049 (spherical)
  — on a sphere there is no "large number direction", only directions

### The key point

The loss function is **identical** between E-001 and E-002.
The geometry changes because the space changes — the same loss produces
different structure when the manifold is different.

### General principle

```
A constraint removes a degree of freedom.
The loss then has to solve the task with what remains.
That forced economy is where structure emerges.
```

---

## Trick 2: LayerNorm Replaces tanh

### The problem with tanh

tanh maps any real input to (-1, +1):

```
tanh(10)   = 1.000
tanh(100)  = 1.000   ← identical
tanh(1000) = 1.000   ← identical
```

For a network embedding numbers, all large inputs saturate to ±1 per dimension.
`e(100) = e(10000)` trivially — not because the network learned anything, but because
the activation physically cannot distinguish them.

Worse: the gradient through tanh is `1 - tanh(x)²`. When saturated, gradient ≈ 0.
**The layers before tanh receive no signal** — they cannot learn to separate large numbers
because the signal is killed before it reaches them.

This caused v1 and v2 false results: cosine sim = 1.0 looked like H-001 confirmed,
but was just tanh saturation.

### What LayerNorm does instead

```python
LayerNorm(x)ᵢ = (xᵢ - μ) / σ

where  μ = mean(x₁ ... x₃₂)      # across the 32 dimensions of one vector
       σ = std(x₁  ... x₃₂)
```

It normalises the *pattern* across the 32 channels — zero mean, unit variance —
but places **no ceiling on the overall norm**. Two different inputs produce different
pre-norm activations → different patterns → different embeddings. No saturation.

```
raw MLP output for n=100:   [3.2, -0.1,  8.7, -2.3, ...]
raw MLP output for n=1000:  [5.1,  2.8, -1.4,  9.2, ...]

LayerNorm(n=100):   [-0.3, -0.8,  1.2, -0.5, ...]   ← pattern A
LayerNorm(n=1000):  [-0.1,  0.2, -0.9,  1.1, ...]   ← pattern B  ≠  A
```

Gradient flows freely — no ceiling means no vanishing.

### The fix in code

```python
# v1 — WRONG: saturation, dead gradients
nn.Sequential(..., nn.Linear(128, 32), nn.Tanh())

# v3 — CORRECT: no saturation, gradient flows
nn.Sequential(..., nn.Linear(128, 32), nn.LayerNorm(32))
```

### When tanh IS the right choice

tanh is not universally bad — it is bad as a final embedding layer for unbounded inputs.
It is correct when:

- Output range is genuinely bounded (-1, +1) by design
- Used as a gate in LSTMs/GRUs — saturation is the mechanism
- Input is pre-normalized (LayerNorm/BatchNorm before tanh keeps inputs small,
  operating in the linear regime where tanh(x) ≈ x)
- Smooth gradients everywhere matter more than saturation risk

### General principle

```
Use a saturating activation (tanh, sigmoid) only when the output
is genuinely bounded by the problem.

For embeddings of unbounded inputs, use a normalising activation
(LayerNorm, BatchNorm) that controls distribution without a ceiling.
```

---

## Trick 3: Composite Loss

### The problem with task loss alone

The task: learn division in latent space.

```python
div_loss = MSE(divider(e_a, e_b),  e(a/b))
```

The easiest solution that makes this loss zero:

```
e(any number) = same vector v
divider(v, v) = v
→ div_loss = MSE(v, v) = 0   ✓   but nothing was learned
```

This is not a theoretical concern — it is a gradient descent path.
Early in training, all embeddings are similar. The embedder and divider
**collude** to find the collapsed solution because it is downhill the whole way.

### The fix: a second loss with an incompatible minimum

```python
val_loss = MSE(ValueDecoder(e(n)),  log10(|n| + 1))
```

`ValueDecoder` is a small MLP that predicts `log10(|n|+1)` from the embedding.

The collapsed solution makes val_loss large:

```
If e(1) = e(10) = e(100) = same vector v:
    ValueDecoder(v) = one number, say 1.5
    but target(1)   = 0.301
        target(10)  = 1.041
        target(100) = 2.004
    → val_loss > 0 for at least two of these — cannot be zero simultaneously
```

The two losses have incompatible degenerate solutions.
Their sum has no collapsed minimum — the network is forced to find real structure.

```python
total = div_loss + 1.0 * val_loss
```

### How they interact geometrically

```
g_div  pulls embedding toward: "be useful for division"
g_val  pulls embedding toward: "encode the actual numeric value"

equilibrium: both forces balance
→ discriminative embeddings (val_loss wins on that)
→ working divider (div_loss wins on that)
→ singularity direction set by div_loss alone (val_loss is silent about it)
```

The last line explains why V3 failed — no loss pulled the singularity away from
the large-number cluster. The composite loss closes the collapse shortcut but
does not fully specify the singularity geometry.

### Why log10(|n| + 1) as the target

| Option | Problem |
|--------|---------|
| Predict n directly | Loss 10,000× larger for large numbers — gradient dominated by large n, small n ignored |
| Predict log(n) | log(0) undefined — zero denominator breaks training |
| Predict log10(|n|+1) | Handles zero safely; each decade spans ~1 unit — uniform gradient per decade |

```
n=1      → 0.301
n=10     → 1.041    Δ ≈ 0.74
n=100    → 2.004    Δ ≈ 0.96
n=1000   → 3.001    Δ ≈ 1.00
n=10000  → 4.000    Δ ≈ 1.00
```

The `ValueDecoder` is a scaffold — it is thrown away after training.
Only the embedder and divider are used at inference.

### General principle

```
When a task loss has a degenerate minimum:
    → identify the shortcut the network will take
    → add an auxiliary loss whose minimum is INCOMPATIBLE with that shortcut
    → the sum has no degenerate minimum
    → the network is forced to find a real solution

When designing the auxiliary loss:
    → one correct answer per input (no ambiguity)
    → gradient signal uniform across the input range
    → independent of the task loss (tests a different property)
```

---

## Trick 4: Log-Uniform Sampler

### The problem with uniform sampling

```python
# naive
a = torch.empty(batch_size).uniform_(1.0, 100.0)
```

Uniform over [1, 100] gives:

```
decade  [1,  10]:   9 units wide  →  9% of samples
decade [10, 100]:  90 units wide  → 90% of samples
```

The network sees small numbers rarely. Their embeddings get almost no gradient signal
and remain poorly calibrated. For a range of [1, 10000], numbers below 10 appear in
only 0.09% of batches.

### Log-uniform sampling

Sample `log10(a)` uniformly, then exponentiate:

```python
log_max = torch.log10(torch.tensor(num_max)).item()   # = 2.0 for num_max=100
log_a   = torch.empty(batch_size).uniform_(0.0, log_max)
a       = 10.0 ** log_a
```

Each decade now gets equal representation:

```
uniform [1, 10000]:
  decade [1,     10]:    25% of samples
  decade [10,   100]:    25% of samples
  decade [100,  1000]:   25% of samples
  decade [1000, 10000]:  25% of samples
```

### Consistency with val_loss target

`val_loss` uses `log10(|n|+1)` — equal gradient magnitude per sample per decade.
Log-uniform sampling gives equal sample count per decade.

These two choices are made for the same reason and must be consistent:

```
log10 target      → equal gradient magnitude per sample
log-uniform       → equal number of samples per decade

together          → embedder gets equal total gradient signal at every scale
```

Using log10 target with uniform sampling would still over-represent large numbers
(equal signal per sample, but many more large-number samples). Both are needed.

### The denominator sampler — explicit oversampling

The denominator `b` has a different problem: we specifically want to train near zero.

```python
half      = batch_size // 2
b_regular = torch.empty(half).uniform_(eps_max * 0.1, eps_max)        # [1, 10]
b_eps     = torch.empty(batch_size - half).uniform_(eps_min, 0.1)     # [0.001, 1]
b         = torch.cat([b_regular, b_eps])
```

50% of denominators are regular. 50% are near-zero.

Without this, near-zero denominators appear in ~0.01% of a uniform sample over [0.001, 10].
The network would almost never train on the singularity trajectory.

This is importance sampling — you oversample the region that matters scientifically.

### General principle

```
Your sampler defines what the network considers "normal."
It is well-calibrated where it trains often,
and poorly calibrated where it trains rarely.

For tasks spanning multiple scales:
    → sample log-uniformly (equal density per decade)

For tasks where a specific region matters scientifically:
    → oversample that region explicitly

Always match the sampling distribution to the target's gradient structure:
    log-uniform sampling pairs with log-scale targets.
```

---

## How the Four Tricks Work Together

```
Trick 2 (LayerNorm):     different numbers CAN produce different embeddings
                         (saturation removed — the gradient path exists)

Trick 4 (log-uniform):   different numbers DO produce different embeddings
                         (every scale gets trained — the gradient is used)

Trick 3 (composite loss): the network MUST produce different embeddings
                          (val_loss closes the collapse shortcut)

Trick 1 (constraint):    the manifold determines what "different" means
                         (sphere forces angular difference; flat allows magnitude)
```

Remove any one of these and a specific failure mode returns:

| Remove | Failure |
|--------|---------|
| LayerNorm (keep tanh) | Saturation collapse — e(100) = e(10000), false sim = 1.0 |
| Log-uniform (keep uniform) | Small numbers poorly embedded — trajectory unreliable at small ε |
| val_loss (keep div_loss only) | Embedder collapses — div_loss satisfied trivially |
| Constraint (keep ℝᵈ) | No geometric structure enforced — network chooses arbitrary geometry |

---

## Open Problem

The four tricks above produce:
- Discriminative embeddings ✅
- Coherent singularity cluster ✅
- Singularity in the large-number direction ❌ (V3 fails)

The missing fifth trick: an explicit **singularity anchor loss** that pulls
the singularity output away from the large-number cluster.

```python
# Candidate — not yet implemented
sing_out    = divider(e_one, e_eps)
large_cent  = embedder(large_numbers).mean(0).detach()
anchor_loss = F.cosine_similarity(sing_out, large_cent.unsqueeze(0)).mean()

total = div_loss + w_val * val_loss + w_anchor * anchor_loss
```

This would add a third equilibrium condition: "singularity is not in the
large-number direction." Whether the three losses can be simultaneously
satisfied is the next open question.
