# SkillTrace Evaluation

Generated: 2026-12-15T10:50:45.524701+00:00

The resume-only baseline is illustrative: synthetic resume claims were derived from ground-truth labels. It is not an independent accuracy comparison.

Label-span match is a citation-overlap proxy, not conclusive proof of hallucination.

| Repository | Backend | Condition | P | R | F1 | Exact level | Within one | Span match |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raghav0079/FORGE | hosted | verified | 0.800 | 0.667 | 0.727 | 0.500 | 1.000 | 0.100 |
| Raghav0079/FORGE | hosted | verifier_ablation | 0.857 | 1.000 | 0.923 | 0.500 | 1.000 | 0.059 |

## Macro averages

| Backend / condition | Repositories | P | R | F1 |
| --- | ---: | ---: | ---: | ---: |
| hosted:verified | 1 | 0.800 | 0.667 | 0.727 |
| hosted:verifier_ablation | 1 | 0.857 | 1.000 | 0.923 |

## Resume-only baseline

- **Raghav0079/FORGE:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
