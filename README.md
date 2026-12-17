# SkillTrace Evidence Engine

> Judge a student's skills from **evidence in their code**, not from claims on a resume.

An LLM pipeline that takes a student's public GitHub repo(s) and resume (PDF), maps each skill to a small taxonomy with a proficiency level, and **cites the exact repo, file and line range** behind every claim. A skill with no supporting evidence is reported as **"Claimed - not verified"**.

It runs on **two interchangeable backends** (a local model via Ollama and a hosted model via AWS Bedrock), switched by a single config value.

**Status:** work in progress. Evaluation numbers below are placeholders until the runs are complete.

---

## Why this exists

Resumes list skills; they don't prove them. A student who writes "SQL, Docker, LLMs" may have used each once, or built something real with them. This project explores a pipeline that:

1. Reads what a student has actually built.
2. Assigns a skill level against an explicit rubric.
3. Refuses to make a claim it cannot point to in the code.

The main engineering challenge is **grounding**: LLMs happily invent plausible evidence, so the pipeline treats every citation as untrusted until a verifier confirms it.

---

## Features (planned)

- GitHub repo ingestion (public repos) and resume PDF parsing
- Configurable skill taxonomy with per-level rubrics (`taxonomy.yaml`)
- Evidence retrieval with file path and line numbers preserved
- LLM judge that outputs structured JSON (skill, level, cited evidence, confidence)
- **Two-stage citation verifier:** programmatic check (file and lines exist and match) plus an LLM support check (does this snippet actually back the claim?)
- Resume-only skills with no surviving evidence are labelled `Claimed - not verified`
- Backend switch by config: `ollama` (local) or `bedrock` (hosted)
- Per-profile latency and token/cost logging for both backends
- CLI and a small Streamlit front end

---

## Architecture

```mermaid
flowchart LR
    A[GitHub repo URL(s)] --> C[Ingest and chunk<br/>keep file + line numbers]
    B[Resume PDF] --> D[Resume parser<br/>extract claimed skills]
    C --> E[Evidence retrieval<br/>signals + keyword/embedding search]
    T[taxonomy.yaml<br/>skills + level rubrics] --> F
    E --> F[LLM judge<br/>level + cited evidence JSON]
    F --> G[Verifier<br/>1. file/lines exist and match<br/>2. snippet supports claim?]
    D --> H[Merge]
    G --> H
    H --> I[Skill profile<br/>JSON + report]
    subgraph Backend [LLM backend - config.yaml]
        O[Ollama - local]
        BR[AWS Bedrock - hosted]
    end
    F -.-> Backend
    G -.-> Backend
```

### Pipeline stages

| Stage | What it does |
|---|---|
| Ingest | Shallow-clones the repo, drops lockfiles, vendored code and binaries, splits files into chunks that keep `file`, `start_line`, `end_line`. |
| Resume parse | Extracts text from the PDF and lists the skills the student claims. |
| Retrieve | Finds candidate evidence per skill using cheap deterministic signals (imports, Dockerfile, CI config, tests, dependency files) plus keyword or embedding search. |
| Judge | Given the rubric and numbered chunks, returns a level and evidence for each skill. May cite only the chunks it was given. |
| Verify | Rejects citations that point to missing files or line ranges, then asks a second pass whether the snippet really supports the claim. |
| Merge | Combines verified evidence with resume claims. Unsupported resume skills become `Claimed - not verified`. |

---

## Skill taxonomy

Defined in `taxonomy.yaml`. Initial set (subject to change after testing on real repos):

`Python` · `SQL / Databases` · `Machine Learning` · `Deep Learning` · `LLM Applications` · `APIs / Backend` · `Cloud / DevOps` · `Data Engineering` · `Frontend` · `Testing` · `Git / Collaboration`

Each skill has a rubric for **Beginner / Intermediate / Advanced**. Example (illustrative):

```yaml
llm_applications:
  beginner: "Calls a hosted or local LLM API with a fixed prompt."
  intermediate: "Builds prompts dynamically, parses structured output, handles errors/retries."
  advanced: "Multi-step orchestration, retrieval, guardrails or evaluation of outputs."
```

---

## Output format

```json
{
  "student": "example",
  "backend": "ollama",
  "skills": [
    {
      "skill": "LLM Applications",
      "level": "Intermediate",
      "status": "verified",
      "evidence": [
        {
          "repo": "github.com/<user>/<repo>",
          "file": "src/pipeline/judge.py",
          "lines": [42, 77],
          "rationale": "Composes prompts from config and validates JSON output."
        }
      ],
      "confidence": 0.78
    },
    {
      "skill": "Cloud / DevOps",
      "level": null,
      "status": "Claimed - not verified",
      "evidence": []
    }
  ],
  "metrics": { "latency_s": 0.0, "tokens_in": 0, "tokens_out": 0, "est_cost_usd": 0.0 }
}
```

---

## Backends

Selected in `config.yaml`:

```yaml
backend: ollama        # ollama | bedrock

ollama:
  model: <local model name>
  host: http://localhost:11434

bedrock:
  model_id: <hosted model id>
  region: <aws region>
```

Both implement the same `LLMClient` interface, so the judge and verifier do not know which one is running. Credentials are read from environment variables (`.env`, never committed).

---

## Evaluation plan

Goal: measure whether evidence-grounding actually reduces made-up claims, and what it costs.

**Data:** 6-8 public repos (my own plus well-known public ones, including at least one non-ML repo). Ground truth is **hand-labelled before any system run** (skill, level, and one or two evidence spans per skill) to avoid bias.

**Metrics**

| Metric | Definition |
|---|---|
| Skill precision / recall | Predicted skill-level claims vs hand labels (exact level and within one level) |
| Hallucination rate | Share of claims whose cited evidence does not support them (automated verifier + manual audit of a sample) |
| Latency per profile | Wall-clock time, per backend |
| Cost per profile | Token usage x price (hosted); local compute time (Ollama) |

**Comparisons**

- Ollama vs Bedrock
- With vs without the verifier (ablation)
- Resume-only baseline vs evidence-based profile

**Results** *(to be filled in)*

| Backend | Precision | Recall | Hallucination rate | Latency / profile | Cost / profile |
|---|---|---|---|---|---|
| Ollama | TBD | TBD | TBD | TBD | TBD |
| Bedrock | TBD | TBD | TBD | TBD | TBD |
| Bedrock, no verifier | TBD | TBD | TBD | TBD | TBD |

A short failure analysis (one or two real misses, the fix, and before/after numbers) will live in `docs/report.md`.

---

## Repository layout

```
skilltrace-evidence-engine/
├── README.md
├── config.yaml
├── taxonomy.yaml
├── requirements.txt
├── .env.example
├── skilltrace/
│   ├── ingest.py        # clone, filter, chunk with line numbers
│   ├── resume.py        # PDF text + claimed skills
│   ├── retrieve.py      # candidate evidence per skill
│   ├── judge.py         # LLM judge -> structured JSON
│   ├── verify.py        # citation verifier (programmatic + LLM)
│   ├── backends/        # base.py, ollama.py, bedrock.py
│   └── cli.py
├── app/                 # Streamlit front end
├── eval/
│   ├── repos.yaml       # repo URLs + pinned commit hashes
│   ├── labels/          # hand-labelled ground truth
│   ├── run_eval.py
│   └── results/
├── samples/             # own or synthetic resumes only
└── docs/
    ├── architecture.md
    └── report.md
```

---

## Quickstart *(will be finalised once the first end-to-end run works)*

```bash
git clone https://github.com/Raghav0079/skilltrace-evidence-engine.git
cd skilltrace-evidence-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add credentials if using Bedrock

# local backend
ollama pull <model>
python -m skilltrace.cli --repo https://github.com/<user>/<repo> \
                         --resume samples/resume.pdf \
                         --backend ollama
```

---

## Build plan

- [x] Repo scaffold, `config.yaml`, `taxonomy.yaml` with level rubrics
- [x] Ingestion and chunking with line numbers
- [x] Backend interface + Ollama + hosted implementations (latency/token logging)
- [x] Evidence retrieval (signals + keyword search)
- [x] Judge prompt and JSON schema
- [x] Verifier (programmatic check, then LLM support check)
- [x] "Claimed - not verified" merge logic with resume claims
- [x] CLI and Streamlit front end
- [x] Hand-label ground truth for all evaluation repos
- [ ] Run evaluation on both backends, plus verifier ablation and resume-only baseline
- [ ] Failure analysis, architecture diagram, report
- [ ] Demo video (3-5 min)

The current evaluation uses a label-derived synthetic resume baseline for parser smoke
coverage only; an independent resume-only comparison still requires separate synthetic
claims created without consulting the labels. See `docs/architecture.md` and
`docs/report.md` for the architecture and current evaluation findings.

---

## Design decisions and limitations

- **Citations are untrusted by default.** Every claim passes the verifier before it is shown as verified.
- **Evidence limits.** The engine sees only public code. Private work, pair-programming, and skills used outside GitHub are invisible to it, so absence of evidence is reported as "not verified", not "absent".
- **Small evaluation set.** With a handful of repos, numbers are indicative rather than statistically strong. Per-repo results are reported alongside averages.
- **Rubric subjectivity.** Level boundaries (Beginner / Intermediate / Advanced) involve judgement; the rubrics are explicit but hand labels are from a single annotator.
- **Local-model quality.** A small local model may under-perform the hosted one on long code context; this trade-off is measured, not assumed.

## Data and privacy

Only public repositories and synthetic or my own resumes are used. No personal data of other students is processed.

## Author

**Raghav Mishra** - [github.com/Raghav0079](https://github.com/Raghav0079)

Built as a prototype of an evidence-based skill engine, inspired by the SkillTrace AI product idea from QuantNexs Techno Innovations.

## License

MIT
