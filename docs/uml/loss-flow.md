<!--
diagram: flowchart
component: ws_numbers — loss computation + saturation problem
last_updated: 2026-06-03
last_updated_by: @itej89
pr: #—
-->

# Loss Flow & Saturation Problem

> Last updated: 2026-06-03

---

## Why v1 saturated (tanh output, division loss only)

```mermaid
flowchart TD
    A["Sample a, b"] --> B["e_a = Embed(a)\ne_b = Embed(b)\ne_q = Embed(a/b)"]
    B --> C["pred = Divide(e_a, e_b)"]
    C --> D["loss = MSE(pred, e_q)"]
    D --> E{{"Gradient flows to\nembedder + divider\nJOINTLY"}}
    E --> F["❌ Embedder free to collapse\ne(1) ≈ e(100) ≈ e(10000)\nas long as Divide() still fits loss"]
    F --> G["tanh saturates to ±1\nAll large inputs → same vector\nsim(e_large_a, e_large_b) = 1.0 trivially"]
    G --> H["❌ FALSE RESULT:\nH-001 appears confirmed\nbut it is just tanh saturation"]

    style F fill:#ff6b6b,color:#fff
    style G fill:#ff6b6b,color:#fff
    style H fill:#ff6b6b,color:#fff
```

---

## v2 fix: composite loss + LayerNorm output

```mermaid
flowchart TD
    A["Sample a, b\n(log-uniform — full scale coverage)"]
    A --> B["all_n = concat(a, b, a/b)"]
    B --> C["all_e = Embed(all_n)\n— MLP → LayerNorm (unbounded output)"]

    C --> D1["e_a, e_b, e_q\n← slice from all_e"]
    C --> D2["ValueDecoder(all_e)\n→ log10_pred"]

    D1 --> E1["pred = Divide(e_a, e_b)"]
    E1 --> F1["div_loss = MSE(pred, e_q)"]

    D2 --> F2["val_loss = MSE(log10_pred,\nlog10(|all_n| + 1))"]

    F1 --> G["total = div_loss + w × val_loss"]
    F2 --> G

    G --> H{{"Gradient flows to embedder\nfrom BOTH losses independently"}}
    H --> I["✅ val_loss forces e(1) ≠ e(10) ≠ e(100)\nlog10 spreads [1,10000] → [0,4] uniformly"]
    H --> J["✅ LayerNorm: no ±1 ceiling\nLarge numbers can occupy distinct directions"]
    I --> K["✅ Genuine convergence measurable:\nsim near-singular >> sim far-from-singular\nV3: singularity cluster ≠ large-number cluster"]
    J --> K

    style I fill:#51cf66,color:#000
    style J fill:#51cf66,color:#000
    style K fill:#51cf66,color:#000
```

---

## Output activation: tanh vs LayerNorm

```mermaid
flowchart LR
    subgraph TANH["❌ tanh (v1)"]
        T1["e(1)   → [-1,+1]^d  norm≈5.66"]
        T2["e(100) → [-1,+1]^d  norm≈5.66"]
        T3["e(10k) → [-1,+1]^d  norm≈5.66"]
        T1 -.->|"all identical\ncosine sim ≈ 1.0"| T3
    end

    subgraph LN["✅ LayerNorm (v2)"]
        L1["e(1)   → free direction in ℝ^d"]
        L2["e(100) → different direction"]
        L3["e(10k) → different direction"]
        L1 -.->|"distinct directions\ncosine sim << 1.0"| L3
    end
```
