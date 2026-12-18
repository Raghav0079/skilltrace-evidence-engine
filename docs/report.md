# SkillTrace Evaluation Report

**Status:** Hosted runs complete; local evaluation paused before completion.
**Evaluation date:** 2026-12-16
**Machine-readable results:** `eval/results/hosted_recovery.json`

## Protocol

Five public repositories were evaluated at the commit SHAs in `eval/repos.yaml`, using
their owner-reviewed labels in `eval/labels/`. Each backend was run in two conditions:

- **Verified:** normal pipeline, including citation and support verification.
- **Verifier ablation:** same retrieval and judge steps, but judge citations are not passed
  through the verifier.

Skill detection counts predictions only when they contain at least one evidence citation.
Precision, recall, and F1 are calculated per repository and then macro-averaged across
repositories. Level accuracy is measured for correctly detected positive labels. The
label-span match rate checks whether a predicted citation overlaps any hand-labelled line
span for that skill. It is an overlap proxy, not a semantic hallucination rate: a valid
alternative citation can miss the labelled spans, and overlap alone does not prove support.

The resume-only baseline uses synthetic resumes generated directly from each repository's
positive ground-truth labels. Its perfect scores are expected by construction; this only
checks the resume parser and is **not an independent accuracy baseline**.

## Hosted results

Configured model: `nvidia/nemotron-3.5-super-vl-120b-a12b`.

| Condition | Repositories | Macro precision | Macro recall | Macro F1 | Exact level accuracy | Within-one level accuracy | Label-span match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified | 5 | 0.845 | 0.803 | 0.815 | 0.660 | 1.000 | 0.150 |
| Verifier ablation | 5 | 0.830 | 0.927 | 0.871 | 0.638 | 1.000 | 0.135 |

Across these five snapshots, verification increased macro precision by 0.015 and decreased
macro recall by 0.124; macro F1 was 0.056 lower. Exact level accuracy was slightly higher
with verification. These results do not establish that the verifier generally improves
quality; they show a precision/recall trade-off for this small dataset and model.

| Repository | Verified P / R / F1 | Ablation P / R / F1 |
| --- | --- | --- |
| `Raghav0079/FORGE` | 0.800 / 0.667 / 0.727 | 0.857 / 1.000 / 0.923 |
| `Raghav0079/Secure-EHR-Insight-Clinical-Validator` | 0.875 / 0.778 / 0.824 | 0.875 / 0.778 / 0.824 |
| `abhijain2402/ANN-Regression-Classification` | 0.750 / 1.000 / 0.857 | 0.750 / 1.000 / 0.857 |
| `Ayush-0915/Ayush-Space-Portfolio` | 0.800 / 0.571 / 0.667 | 0.667 / 0.857 / 0.750 |
| `Raghav0079/Decision-Trees-Car-Evaluation-` | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

The verified profile latency averaged 193.9 seconds per repository (median 31.9 seconds);
latencies varied substantially, from 3.7 to 694.8 seconds. The five verified runs used
162,695 input and 215,084 output tokens in total. USD cost is not reported because pricing
is not configured in the project; per-run token counts and latency are recorded in the
JSON artifact.

## Failure analysis

- **FORGE:** verification missed the labelled APIs / Backend and Frontend skills, and
  reported Data Engineering as an extra skill. It lowered recall relative to the ablation.
- **Secure EHR validator:** both conditions added Testing and missed Cloud / DevOps and
  Frontend. Both assigned Python a lower level than the hand label; the ablation had one
  fewer proficiency-level mismatch.
- **ANN regression / classification:** both conditions detected all positive labels but
  added Data Engineering. Deep Learning and Python levels differed from the labels.
- **Ayush portfolio:** verification removed extra Deep Learning and Machine Learning
  predictions made in the ablation, but both conditions added Data Engineering. Verified
  recall was lower; the ablation had more level mismatches.
- **Decision Trees car evaluation:** both conditions matched all positive skill labels
  and levels. The citation-overlap metric was still zero, showing that the hand-labelled
  spans do not capture every citation emitted by the model.

Per-condition predictions and complete skill-level failure lists are in
`eval/results/hosted_recovery.json`. No manual audit of alternative citations has been
performed, so citation overlap must not be interpreted as a verified hallucination rate.

## Resume-only baseline and limitations

All five synthetic, label-derived baselines score 1.000 precision, recall, and F1. Because
the claims were generated from the answer key, these values are tautological and should not
be compared to evidence-backed model scores. An independent resume-only comparison needs
synthetic or owner-provided resume claims created without consulting the labels.

The evaluation covers five repositories and a single pinned snapshot per repository.
Labels are single-reviewer judgements. The configured local-model comparison is not yet
complete. The local run was stopped during the FORGE verified condition; no complete local
report was produced. The shared LLM response cache at `.cache/eval-llm/` is preserved, so
successful prior responses can be reused on restart.

To resume the local batch from the project root, start Ollama and run:

```powershell
ollama serve
.\.venv\Scripts\python.exe -m eval.run_eval --backends local --local-model qwen2.5-coder:3b --local-output-tokens 2048 --output eval\results\local_full_3b.json
```

If interrupted, rerun with `--resume` and the same options. Completed verified and
verifier-ablation conditions are checkpointed independently. Resume is rejected if the
repositories, labels, config, taxonomy, evaluation settings, or evaluation/pipeline code
have changed:

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval --backends local --local-model qwen2.5-coder:3b --local-output-tokens 2048 --output eval\results\local_full_3b.json --resume
```

Hosted model/provider availability and structured-output failures can also affect
reproducibility; the evaluator records per-skill failures rather than silently treating
them as negative predictions.
