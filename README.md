# numbers_to_embeddings

Neural embeddings of natural numbers — exploring whether arithmetic singularities (division by zero, indeterminate forms) can have well-defined geometric representations in a learned latent space.

## Research Question

Can a neural network learn an embedding of ℕ where `1/0` and `0/0` are not errors but distinct, geometrically coherent points in latent space — analogous to the Riemann sphere's treatment of infinity?

See [`research/docs/RRS-NUM-001.md`](research/docs/RRS-NUM-001.md) for pre-registered hypotheses and experiments.

## Setup

```bash
pip install -e ".[dev]"
```

## Run an experiment

```bash
bash scripts/run_exp001_flat_singularity.sh
```

## Project Structure

```
ws_numbers/
├── research/docs/RRS-NUM-001.md   # Research spec (hypotheses, experiments, results)
├── docs/SRS-NUM-v1.0.md           # Software requirements
├── src/ws_numbers/
│   ├── embeddings/                # Number → latent vector
│   ├── operations/                # Learned arithmetic in latent space
│   ├── training/                  # Training pipeline
│   └── analysis/                  # Singularity geometry analysis
├── tests/
├── scripts/                       # Experiment run scripts
└── notebooks/                     # Exploration notebooks
```

## Standards

Follows [itej89/engineering_guidelines_ai](https://github.com/itej89/engineering_guidelines_ai):
- **RRS-001 v1.1.0** — research methodology
- **SWG-001 v3.9** — software development guidelines
