# SkillTrace Evaluation

Generated: 2026-12-16T10:26:36.387628+00:00

The resume-only baseline is illustrative: synthetic resume claims were derived from ground-truth labels. It is not an independent accuracy comparison.

Label-span match is a citation-overlap proxy, not conclusive proof of hallucination.

| Repository | Backend | Condition | P | R | F1 | Exact level | Within one | Span match | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Raghav0079/FORGE | hosted | verified | 0.800 | 0.667 | 0.727 | 0.500 | 1.000 | 0.100 | completed |
| Raghav0079/FORGE | hosted | verifier_ablation | 0.857 | 1.000 | 0.923 | 0.500 | 1.000 | 0.059 | completed |
| Raghav0079/Secure-EHR-Insight-Clinical-Validator | hosted | verified | 0.875 | 0.778 | 0.824 | 0.714 | 1.000 | 0.350 | completed |
| Raghav0079/Secure-EHR-Insight-Clinical-Validator | hosted | verifier_ablation | 0.875 | 0.778 | 0.824 | 0.857 | 1.000 | 0.292 | completed |
| abhijain2402/ANN-Regression-Classification | hosted | verified | 0.750 | 1.000 | 0.857 | 0.333 | 1.000 | 0.100 | completed |
| abhijain2402/ANN-Regression-Classification | hosted | verifier_ablation | 0.750 | 1.000 | 0.857 | 0.333 | 1.000 | 0.100 | completed |
| Ayush-0915/Ayush-Space-Portfolio | hosted | verified | 0.800 | 0.571 | 0.667 | 0.750 | 1.000 | 0.200 | completed |
| Ayush-0915/Ayush-Space-Portfolio | hosted | verifier_ablation | 0.667 | 0.857 | 0.750 | 0.500 | 1.000 | 0.222 | completed |
| Raghav0079/Decision-Trees-Car-Evaluation- | hosted | verified | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | completed |
| Raghav0079/Decision-Trees-Car-Evaluation- | hosted | verifier_ablation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | completed |

## Macro averages

| Backend / condition | Repositories | P | R | F1 |
| --- | ---: | ---: | ---: | ---: |
| hosted:verified | 5 | 0.845 | 0.803 | 0.815 |
| hosted:verifier_ablation | 5 | 0.830 | 0.927 | 0.871 |

## Resume-only baseline

- **Raghav0079/FORGE:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **abhijain2402/ANN-Regression-Classification:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Ayush-0915/Ayush-Space-Portfolio:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)
- **Raghav0079/Decision-Trees-Car-Evaluation-:** P=1.000, R=1.000, F1=1.000 (illustrative, label-derived claims)

## Failure analysis

- **Raghav0079/FORGE / hosted / verified:** false positives=['Data Engineering']; missed=['APIs / Backend', 'Frontend']; level mismatches=[{'skill': 'Git / Collaboration', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Testing', 'expected': 'Advanced', 'predicted': 'Intermediate'}]
- **Raghav0079/FORGE / hosted / verifier_ablation:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Frontend', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Git / Collaboration', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Testing', 'expected': 'Advanced', 'predicted': 'Intermediate'}]
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator / hosted / verified:** false positives=['Testing']; missed=['Cloud / DevOps', 'Frontend']; level mismatches=[{'skill': 'Data Engineering', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Python', 'expected': 'Intermediate', 'predicted': 'Beginner'}]
- **Raghav0079/Secure-EHR-Insight-Clinical-Validator / hosted / verifier_ablation:** false positives=['Testing']; missed=['Cloud / DevOps', 'Frontend']; level mismatches=[{'skill': 'Data Engineering', 'expected': 'Intermediate', 'predicted': 'Beginner'}]
- **abhijain2402/ANN-Regression-Classification / hosted / verified:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Deep Learning', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Python', 'expected': 'Beginner', 'predicted': 'Intermediate'}]
- **abhijain2402/ANN-Regression-Classification / hosted / verifier_ablation:** false positives=['Data Engineering']; missed=[]; level mismatches=[{'skill': 'Deep Learning', 'expected': 'Intermediate', 'predicted': 'Beginner'}, {'skill': 'Python', 'expected': 'Beginner', 'predicted': 'Intermediate'}]
- **Ayush-0915/Ayush-Space-Portfolio / hosted / verified:** false positives=['Data Engineering']; missed=['APIs / Backend', 'Git / Collaboration', 'Testing']; level mismatches=[{'skill': 'Frontend', 'expected': 'Intermediate', 'predicted': 'Advanced'}]
- **Ayush-0915/Ayush-Space-Portfolio / hosted / verifier_ablation:** false positives=['Data Engineering', 'Deep Learning', 'Machine Learning']; missed=['Testing']; level mismatches=[{'skill': 'Cloud / DevOps', 'expected': 'Beginner', 'predicted': 'Intermediate'}, {'skill': 'Frontend', 'expected': 'Intermediate', 'predicted': 'Advanced'}, {'skill': 'Git / Collaboration', 'expected': 'Beginner', 'predicted': 'Intermediate'}]
- **Raghav0079/Decision-Trees-Car-Evaluation- / hosted / verified:** false positives=[]; missed=[]; level mismatches=[]
- **Raghav0079/Decision-Trees-Car-Evaluation- / hosted / verifier_ablation:** false positives=[]; missed=[]; level mismatches=[]
