# SRS-NUM-v1.0
# Software Requirements Specification

**Project**: ws_numbers — Neural Number Embeddings  
**Standard ID**: SRS-NUM-v1.0  
**Version**: 1.0  
**Date**: 2026-06-02  
**Status**: Draft  
**Authors**: itej89 (Research Engineer)  
**Reviewers**: —  
**Approved by**: —  

---

## 1. Introduction

### 1.1 Purpose
This SRS defines the software requirements for `ws_numbers`, a Python research library that trains neural network embeddings of natural numbers and probes the geometry of arithmetic singularities (division by zero, indeterminate forms) in the learned latent space.

### 1.2 Scope
`ws_numbers` provides:
- A configurable number embedding module (flat, spherical, hyperbolic spaces)
- Learned arithmetic operation decoders (add, multiply, divide)
- Training pipelines on synthetic arithmetic data
- Analysis tools for probing singularity geometry in the embedding space

It does NOT provide: a production arithmetic library, a general-purpose number system, or GPU-cluster training infrastructure.

### 1.3 Definitions, Acronyms, and Abbreviations

| Term | Definition |
|------|-----------|
| Embedding | A learned continuous vector representation of a discrete input |
| Singularity | A point where a mathematical operation is undefined (e.g. `1/0`) |
| Latent space | The continuous vector space in which numbers are embedded |
| ε (epsilon) | A small positive real approaching zero; used to probe singularities |
| S^d | The d-dimensional unit hypersphere |
| RRS | Research Requirements Specification (itej89/engineering_guidelines_ai) |

### 1.4 References
- `research/docs/RRS-NUM-001.md` — Research hypotheses and experiments
- itej89/engineering_guidelines_ai RRS-001 v1.1.0
- itej89/engineering_guidelines_ai SWG-001 v3.9
- Trask et al. 2018, "Neural Arithmetic Logic Units"
- Nickel & Kiela 2017, "Poincaré Embeddings for Learning Hierarchical Representations"

### 1.5 Overview
Section 2 describes the overall system. Section 3 specifies functional and non-functional requirements.

---

## 2. Overall Description

### 2.1 Product Perspective
A standalone research library. Depends on PyTorch for training. Outputs are latent vectors and analysis plots/metrics consumed by research notebooks and experiment scripts.

### 2.2 Product Functions
- **F1** — Embed natural numbers as continuous vectors
- **F2** — Decode arithmetic operations from embedding pairs
- **F3** — Train embeddings on synthetic arithmetic datasets
- **F4** — Probe singularity trajectories in latent space
- **F5** — Analyse geometric properties of the embedding space

### 2.3 User Classes
| Class | Description |
|-------|------------|
| Researcher | Runs experiments, reads analysis outputs, writes notebooks |
| Automated CI | Runs unit and integration tests |

### 2.4 Operating Environment
- Python ≥ 3.11
- PyTorch ≥ 2.3
- Linux (WSL2 or native); macOS optional
- CPU required; GPU optional (CUDA or ROCm)

### 2.5 Design and Implementation Constraints
- All embedding outputs MUST be bounded (tanh or L2-normalised) to support singularity limit analysis
- Training data MUST be fully synthetic and reproducible from a random seed
- No external data dependencies

### 2.6 Assumptions and Dependencies
- PyTorch is available in the environment
- Research hypotheses are pre-registered in `RRS-NUM-001.md` before experiments run

---

## 3. Specific Requirements

### 3.1 External Interface Requirements

#### 3.1.1 User Interfaces
- CLI: `python -m ws_numbers.training.trainer --config <path>` to launch training
- Python API: importable modules for embedding, analysis

#### 3.1.2 Hardware Interfaces
- CPU: required
- GPU (CUDA/ROCm): optional, auto-detected

#### 3.1.3 Software Interfaces
- PyTorch ≥ 2.3 (training and tensors)
- NumPy ≥ 1.26 (data generation)
- Matplotlib ≥ 3.8 (visualisation)
- SciPy ≥ 1.12 (PCA, intrinsic dimensionality)

#### 3.1.4 Communication Interfaces
None. Standalone library.

---

### 3.2 Functional Requirements

#### 3.2.1 Embeddings Module (`src/ws_numbers/embeddings/`)

| ID | Requirement |
|----|------------|
| FR-E-001 | `NumberEmbedder` SHALL accept a scalar or 1-D integer tensor and return a float tensor of shape `(d,)` |
| FR-E-002 | The embedding output SHALL be bounded: tanh activation for flat space; L2-normalised for spherical space |
| FR-E-003 | `EmbeddingSpace` SHALL support at least: `FLAT`, `SPHERICAL` |
| FR-E-004 | Embedding dimension `d` SHALL be configurable at construction time |

#### 3.2.2 Operations Module (`src/ws_numbers/operations/`)

| ID | Requirement |
|----|------------|
| FR-O-001 | `LearnedDivide` SHALL accept two embedding vectors and return a predicted embedding of the quotient |
| FR-O-002 | `LearnedDivide` SHALL NOT raise an exception when the denominator embedding corresponds to zero — it SHALL return a well-defined vector |
| FR-O-003 | `LearnedAdd` and `LearnedMultiply` SHALL follow the same interface as `LearnedDivide` |

#### 3.2.3 Training Module (`src/ws_numbers/training/`)

| ID | Requirement |
|----|------------|
| FR-T-001 | Training data SHALL be generated synthetically from a configurable integer range and ε range |
| FR-T-002 | The training loss SHALL measure distance between predicted embedding and target embedding in latent space |
| FR-T-003 | Training MUST log: seed, step count, loss curve, hardware |
| FR-T-004 | Checkpoints SHALL be saved with the experiment ID in the filename |

#### 3.2.4 Analysis Module (`src/ws_numbers/analysis/`)

| ID | Requirement |
|----|------------|
| FR-A-001 | `SingularityProbe.trajectory()` SHALL return the sequence of embeddings `e(1/ε)` for a log-spaced ε grid |
| FR-A-002 | `SingularityProbe.limit_cosine_similarity()` SHALL return mean pairwise cosine similarity among embeddings where ε < threshold |
| FR-A-003 | `GeometryAnalyser.pca()` SHALL return principal components of a set of embeddings |
| FR-A-004 | `GeometryAnalyser.intrinsic_dim()` SHALL estimate intrinsic dimensionality using the two-NN estimator |

---

### 3.3 Non-Functional Requirements

#### 3.3.1 Performance
- NFR-P-001: Training E-001 (flat, d=32, 50k steps) SHALL complete in < 30 min on CPU.
- NFR-P-002: `SingularityProbe.trajectory()` for 100 ε values SHALL complete in < 5 s.

#### 3.3.2 Reliability
- NFR-R-001: All results SHALL be reproducible within ±0.001 of reported metrics given the same seed and hardware.
- NFR-R-002: The library SHALL raise a descriptive error if the embedding network training loss does not converge below 0.1 within the allocated steps.

#### 3.3.3 Maintainability
- NFR-M-001: Each module SHALL have ≥ 80% unit test coverage.
- NFR-M-002: All public functions SHALL have type annotations.

#### 3.3.4 Portability
- NFR-PT-001: Library SHALL run on CPU without GPU. GPU acceleration is a bonus.
