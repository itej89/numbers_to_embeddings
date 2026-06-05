<!--
diagram: component
component: ws_numbers
last_updated: 2026-06-03
last_updated_by: @itej89
pr: #—
-->

# Component Diagram

> Last updated: 2026-06-03 — reflects v2 architecture

---

```mermaid
graph TB
    subgraph Inputs["Inputs (synthetic, no external data)"]
        NUMS["Log-uniform number sampler<br/>[1, num_max]"]
        EPS["ε sampler<br/>[eps_min, eps_max] — 50% near-zero"]
    end

    subgraph Embedder["embeddings/"]
        NE["NumberEmbedder<br/>MLP → LayerNorm<br/><i>unbounded, discriminative</i>"]
        SP["EmbeddingSpace<br/>FLAT | SPHERICAL"]
        NE --> SP
    end

    subgraph Operations["operations/"]
        DIV["LearnedDivide<br/>MLP(e_a ⊕ e_b) → Tanh<br/><i>always finite — never raises</i>"]
        ADD["LearnedAdd"]
        MUL["LearnedMultiply"]
    end

    subgraph Training["training/"]
        TR["Trainer"]
        VD["ValueDecoder<br/>MLP(e) → log10(|n|+1)<br/><i>forces embedder discriminability</i>"]
        LOSS["Composite Loss<br/>= div_loss + w·val_loss"]
        TR --> VD
        TR --> LOSS
    end

    subgraph Analysis["analysis/"]
        PROBE["SingularityProbe<br/>trajectory(numerator)<br/>limit_cosine_similarity()<br/>centroid_distance()"]
        GEO["GeometryAnalyser<br/>pca() · intrinsic_dim()<br/>pairwise_cosine_sim()"]
    end

    subgraph Artifacts["Artifacts ($WS_NUMBERS_DIR/)"]
        CKPT[("embedder_expNNN.pt")]
        RJSON[("R-NNN_summary.json")]
        VLOG[("validation.log")]
    end

    NUMS --> TR
    EPS --> TR
    TR --> NE
    NE --> DIV
    NE --> VD
    DIV --> LOSS
    VD --> LOSS
    LOSS --> TR
    TR --> CKPT
    PROBE --> NE
    PROBE --> RJSON
    GEO --> PROBE
    GEO --> VLOG
```
