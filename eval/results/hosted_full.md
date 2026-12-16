# SkillTrace Evaluation

Generated: 2026-12-15T11:51:41.243357+00:00

The resume-only baseline is illustrative: synthetic resume claims were derived from ground-truth labels. It is not an independent accuracy comparison.

Label-span match is a citation-overlap proxy, not conclusive proof of hallucination.

| Repository | Backend | Condition | P | R | F1 | Exact level | Within one | Span match | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Raghav0079/FORGE | hosted | verified | 0.800 | 0.667 | 0.727 | 0.500 | 1.000 | 0.100 | completed |
| Raghav0079/FORGE | hosted | verifier_ablation | 0.857 | 1.000 | 0.923 | 0.500 | 1.000 | 0.059 | completed |
| Raghav0079/Secure-EHR-Insight-Clinical-Validator | hosted | verified | — | — | — | — | — | — | failed: JudgeError |
| Raghav0079/Secure-EHR-Insight-Clinical-Validator | hosted | verifier_ablation | 0.875 | 0.778 | 0.824 | 0.857 | 1.000 | 0.292 | completed |
| abhijain2402/ANN-Regression-Classification | hosted | verified | 0.750 | 1.000 | 0.857 | 0.333 | 1.000 | 0.100 | completed |
| abhijain2402/ANN-Regression-Classification | hosted | verifier_ablation | 0.750 | 1.000 | 0.857 | 0.333 | 1.000 | 0.100 | completed |
| Ayush-0915/Ayush-Space-Portfolio | hosted | verified | — | — | — | — | — | — | failed: JudgeError |
| Ayush-0915/Ayush-Space-Portfolio | hosted | verifier_ablation | — | — | — | — | — | — | failed: JudgeError |
| Raghav0079/Decision-Trees-Car-Evaluation- | hosted | verified | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | completed |
| Raghav0079/Decision-Trees-Car-Evaluation- | hosted | verifier_ablation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | completed |

## Macro averages

| Backend / condition | Repositories | P | R | F1 |
| --- | ---: | ---: | ---: | ---: |
| hosted:verified | 3 | 0.850 | 0.889 | 0.861 |
| hosted:verifier_ablation | 4 | 0.871 | 0.944 | 0.901 |

## Resume-only baseline

- **Raghav0079/FORGE:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **abhijain2402/ANN-Regression-Classification:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Ayush-0915/Ayush-Space-Portfolio:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Raghav0079/Decision-Trees-Car-Evaluation-:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)

## Failure analysis

- **Raghav0079/FORGE / hosted / verified:** false positives=['Data Engineering']; missed=['APIs / Backend', 'Frontend']; level mismatches=[{'skill': 'Git / Collaboration', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Testing', 'expected': 'Advanced', 'predicted': 'Intermediate'}]
- **Raghav0079/FORGE / hosted / verifier_ablation:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Frontend', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Git / Collaboration', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Testing', 'expected': 'Advanced', 'predicted': 'Intermediate'}]
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator / hosted / verified:** evaluation failed with JudgeError: Judge failed for 'APIs / Backend' after 3 attempts
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator / hosted / verifier_ablation:** false positives=['Testing']; missed=['Cloud / DevOps', 'Frontend']; level mismatches=[{'skill': 'Data Engineering', 'expected': 'Intermediate', 'predicted': 'Beginner'}]
- **abhijain2402/ANN-Regression-Classification / hosted / verified:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Deep Learning', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Python', 'expected': 'Beginner', 'predicted': 'Intermediate'}]
- **abhijain2402/ANN-Regression-Classification / hosted / verifier_ablation:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Deep Learning', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Python', 'expected': 'Beginner', 'predicted': 'Intermediate'}]
- **Ayush-0915/Ayush-Space-Portfolio / hosted / verified:** evaluation failed with JudgeError: Judge failed for 'SQL / Databases' after 3 attempts
- **Ayush-0915/Ayush-Space-Portfolio / hosted / verifier_ablation:** evaluation failed with JudgeError: Judge failed for 'LLM Applications' after 3 attempts
- **Raghav0079/Decision-Trees-Car-Evaluation- / hosted / verified:** false positives=[]; missed=[]; level mismatches=[]
- **Raghav0079/Decision-Trees-Car-Evaluation- / hosted / verifier_ablation:** false positives=[]; missed=[]; level mismatches=[]
