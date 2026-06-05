# Pull Request

## Summary
<!-- What does this PR do? Link the GitHub issue. -->

## Research traceability
<!-- If this PR implements or changes an experiment: -->
- H-NNN / E-NNN / R-NNN affected:
- RRS-NUM-001 updated: Yes / No / N/A

## PR Merge Gate Checklist (SWG-001 §6.8)

### Code quality
- [ ] Linting passes (`ruff check src/ tests/`)
- [ ] Type check passes (`mypy src/`)
- [ ] No new `# type: ignore` without justification

### Tests
- [ ] Unit tests pass (`pytest tests/unit/`)
- [ ] New functionality has unit tests
- [ ] Test coverage ≥ 80% for changed modules

### Research integrity (if experiment-related)
- [ ] Hypothesis pre-registered in RRS-NUM-001 before experiment ran
- [ ] Fairness checklist in E-NNN is complete
- [ ] Results recorded as R-NNN (immutable)
- [ ] H-NNN status updated (CONFIRMED / REFUTED / INCONCLUSIVE)
- [ ] Traceability matrix updated

### Boundary integrity (SWG-001 §8.7)
- [ ] All external inputs validated at boundary
- [ ] No raw tensor shapes assumed without assertion

### Documentation
- [ ] CHANGELOG.md updated
- [ ] Public API changes reflected in SRS-NUM-v1.0.md (if applicable)
