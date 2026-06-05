<!--
diagram: class
component: ws_numbers
last_updated: 2026-06-03
last_updated_by: @itej89
pr: #—
-->

# Class Diagram

> Last updated: 2026-06-03 — reflects v2 architecture with ValueDecoder and LayerNorm embedder

---

```mermaid
classDiagram
    direction TB

    class NumberEmbedder {
        +dim: int
        +space: EmbeddingSpace
        -net: Sequential
        -norm: LayerNorm
        +forward(x: Tensor) Tensor
        note: "Output: LayerNorm (unbounded, discriminative)\nNO tanh — avoids saturation collapse"
    }

    class EmbeddingSpace {
        <<enumeration>>
        FLAT
        SPHERICAL
        note: "FLAT = LayerNorm output\nSPHERICAL = L2-normalised"
    }

    class LearnedDivide {
        +dim: int
        -net: Sequential
        +forward(e_a, e_b: Tensor) Tensor
        note: "Output bounded by Tanh\nReturns finite vector even for e(0)"
    }

    class LearnedAdd {
        +dim: int
        -net: Sequential
        +forward(e_a, e_b: Tensor) Tensor
    }

    class LearnedMultiply {
        +dim: int
        -net: Sequential
        +forward(e_a, e_b: Tensor) Tensor
    }

    class ValueDecoder {
        +dim: int
        -net: Sequential
        +forward(e: Tensor) Tensor
        +target(n: Tensor)$ Tensor
        note: "Predicts log10(|n|+1)\nForces embedder discriminability\nPrevents saturation collapse"
    }

    class TrainerConfig {
        +experiment_id: str
        +dim: int
        +space: EmbeddingSpace
        +lr: float
        +steps: int
        +batch_size: int
        +seed: int
        +value_loss_weight: float
        +output_dir: Path
    }

    class Trainer {
        +cfg: TrainerConfig
        +embedder: NumberEmbedder
        +divider: LearnedDivide
        +value_dec: ValueDecoder
        +opt: AdamW
        +train() None
        -_sample_batch(device) tuple
        -_save_checkpoint() None
        -_seed_everything(seed)$ None
        note: "Loss = div_loss + w * val_loss\nBoth losses share embedder gradients"
    }

    class SingularityProbe {
        +embedder: NumberEmbedder
        +eps_grid: Tensor
        +trajectory(numerator) Tensor
        +limit_cosine_similarity(numerator, threshold) float
        +centroid_distance(num_a, num_b) float
        note: "Moves input to embedder device\nauto (FR-A-001/002)"
    }

    class GeometryAnalyser {
        +embeddings: Tensor
        +pca(n_components) tuple~Tensor~
        +intrinsic_dim() float
        +pairwise_cosine_similarity() Tensor
        note: "Two-NN estimator (Facco 2017)\nRequires random point distribution"
    }

    NumberEmbedder --> EmbeddingSpace : uses
    Trainer --> NumberEmbedder : owns
    Trainer --> LearnedDivide : owns
    Trainer --> ValueDecoder : owns
    Trainer --> TrainerConfig : configured by
    SingularityProbe --> NumberEmbedder : probes
    GeometryAnalyser ..> SingularityProbe : receives output of
```
