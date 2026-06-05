<!--
diagram: sequence
component: ws_numbers — training loop
last_updated: 2026-06-03
last_updated_by: @itej89
pr: #—
-->

# Training Loop — Sequence Diagram

> Last updated: 2026-06-03 — v2 composite loss (div_loss + val_loss)

---

## Per-step forward + backward pass

```mermaid
sequenceDiagram
    autonumber
    participant TR as Trainer
    participant S  as Sampler
    participant NE as NumberEmbedder
    participant DV as LearnedDivide
    participant VD as ValueDecoder
    participant LO as Loss

    TR->>S: _sample_batch(device)
    Note over S: a ~ log-uniform[1, num_max]<br/>b ~ 50% regular + 50% near-zero ε
    S-->>TR: a (N,), b (N,)
    TR->>TR: quotient = a / b

    par embed all inputs
        TR->>NE: forward(a)   → e_a  (N, d)
        TR->>NE: forward(b)   → e_b  (N, d)
        TR->>NE: forward(a/b) → e_q  (N, d)  [detached]
    end

    TR->>DV: forward(e_a, e_b) → pred  (N, d)
    TR->>LO: div_loss = MSE(pred, e_q)
    Note over LO: Trains division operation<br/>in latent space

    TR->>TR: all_n = cat(a, b, quotient)
    TR->>NE: forward(all_n) → all_e  (3N, d)
    TR->>VD: forward(all_e) → log10_pred  (3N,)
    TR->>LO: val_loss = MSE(log10_pred, log10(|all_n|+1))
    Note over LO: Forces embedder to encode<br/>distinct values — prevents saturation

    TR->>LO: total = div_loss + weight × val_loss
    TR->>TR: loss.backward()
    TR->>TR: opt.step()
```

---

## Analysis phase (post-training)

```mermaid
sequenceDiagram
    autonumber
    participant SC as Script
    participant NE as NumberEmbedder
    participant PR as SingularityProbe
    participant GA as GeometryAnalyser

    SC->>NE: load_state_dict(checkpoint)
    SC->>NE: eval()
    SC->>PR: SingularityProbe(embedder, n_eps=100)

    Note over PR: eps_grid = logspace(1e-4, 1.0, 100)<br/>on same device as embedder

    SC->>PR: trajectory(numerator=1.0)
    PR->>NE: forward(1/eps_grid) → (100, d)
    PR-->>SC: traj_1_over_0

    SC->>PR: limit_cosine_similarity(numerator=1.0, threshold=0.01)
    Note over PR: mean pairwise cosine sim<br/>for eps < 0.01  →  H-001 metric

    SC->>PR: centroid_distance(1.0, 0.0)
    Note over PR: dist(centroid(1/0), centroid(0/0))<br/>→  H-003 metric

    SC->>GA: GeometryAnalyser(embeddings)
    SC->>GA: pca(n_components=10)
    Note over GA: Required by RRS-001 §8.10<br/>geometric diagnosis rule
    SC->>GA: intrinsic_dim()
    Note over GA: Two-NN estimator — needs<br/>random (not uniform) spacing
```
