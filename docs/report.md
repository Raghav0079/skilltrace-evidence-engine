# SkillTrace Evidence Evaluation

**Hosted evaluation · 16 Dec 2026 · NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b`**

Five public repository snapshots were assessed against owner-reviewed skill labels. The
verified pipeline was compared with the same pipeline with citation verification disabled.
Precision, recall, and F1 are macro-averaged across repositories; level accuracy applies
to correctly detected skills.

| Condition | Macro P | Macro R | Macro F1 | Exact level | Within 1 level | Citation-span overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified | **0.845** | 0.803 | 0.815 | **0.660** | 1.000 | 0.150 |
| Verification disabled | 0.830 | **0.927** | **0.871** | 0.638 | 1.000 | 0.135 |

On these five repositories, verification raised precision by 1.5 percentage points and
exact level accuracy by 2.2 points, but reduced recall by 12.4 points and F1 by 5.6 points.
This is a trade-off in a small sample, not evidence that verification generally improves
or harms performance.

**Failure analysis.** Data Engineering was a recurring false positive on FORGE, ANN, and
Ayush in both conditions. Verification missed APIs / Backend and Frontend on FORGE; on the
Ayush portfolio it missed APIs / Backend, Git / Collaboration, and Testing. On Secure EHR,
both conditions added Testing and missed Cloud / DevOps and Frontend; the verified run also
mis-levelled Python and Data Engineering. ANN had no missed positive skills in either
condition, but both added Data Engineering and mis-levelled Deep Learning and Python. Both
conditions matched all labels and levels for the Decision Trees repository.

**Runtime and limits.** Verified runs averaged 193.9 seconds per repository (median 31.9;
range 3.7–694.8) and used 162,695 input / 215,084 output tokens total. Dollar cost was not
configured. Citation-span overlap is only a match against hand-labelled lines—not a
hallucination rate or proof of support; alternative valid citations may not overlap those
spans. The study has five snapshots, single-reviewer labels, and one hosted model. Local
evaluation is incomplete. The perfect resume-only baseline is synthetic and derived from
the answer labels, so it is not an independent comparison.

Per-repository metrics and full failure lists: [`eval/results/hosted_recovery.md`](../eval/results/hosted_recovery.md);
machine-readable results: [`eval/results/hosted_recovery.json`](../eval/results/hosted_recovery.json).
