# SkillTrace Evidence Engine

[**Live demo**](https://skilltrace-evidence-engine.onrender.com/)

SkillTrace assesses skills using evidence in public GitHub repositories rather than relying
only on resume claims. It parses a resume PDF, retrieves relevant repository code, evaluates
skills against a configured taxonomy, and verifies citations before marking evidence as
verified.

**Project status:** The core pipeline, CLI, Streamlit app, and hosted evaluation are
implemented. Hosted results and analysis are in [`docs/report.md`](docs/report.md). The
local-model evaluation is prepared but intentionally has not been completed.

## What it does

- Ingests public GitHub repositories and preserves source file and line locations.
- Extracts resume skill claims from PDF files.
- Retrieves evidence and assesses proficiency using the rubrics in `taxonomy.yaml`.
- Checks that cited files, line ranges, and quoted text match the repository snapshot, then
  asks a verifier whether the evidence supports the skill.
- Reports `verified`, `claimed_not_verified`, or `evidence_only` skill status.
- Uses either Ollama locally or a configured hosted OpenAI-compatible provider.
- Caches validated model responses and records latency, token usage, retries, and cache hits.
- Provides a command-line interface and Streamlit application.

No evidence in a public repository does **not** prove someone lacks a skill. Private work
and skills demonstrated outside the inspected repositories are not visible to the engine.

## How it works

```mermaid
flowchart LR
    R[Public GitHub repositories] --> I[Ingest and line-numbered chunks]
    P[Resume PDF] --> RP[Extract resume claims]
    T[Taxonomy and rubrics] --> RET[Retrieve candidates]
    I --> RET
    RET --> J[Structured skill judge]
    J --> V[Validate citation and evidence support]
    RP --> M[Merge resume claims and verified evidence]
    V --> M
    M --> O[Profile JSON and Markdown]
    C[config.yaml] --> B[Backend and response cache]
    B --> J
    B --> V
```

The judge and verifier share the same `LLMClient` contract. The cache is shared across
pipeline stages and evaluation conditions. See [`docs/architecture.md`](docs/architecture.md)
for the component view.

## Requirements

- Python 3.11 or newer
- Git and network access to the public repositories being assessed
- For local inference: [Ollama](https://ollama.com/) and the configured model
- For hosted inference: an API key for the provider selected in `config.yaml`

## Quick start (PowerShell)

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For hosted inference, add the selected provider's key (`NVIDIA_API_KEY`, `GEMINI_API_KEY`,
or `GROQ_API_KEY`) to `.env`. `config.yaml` currently defaults to the local backend and
selects NVIDIA when the hosted backend is requested. Keep `.env` private; do not commit
credentials.

For local inference, install Ollama and pull the model configured in `config.yaml`. Its
current local settings use `qwen2.5-coder:7b` with `qwen2.5-coder:3b` as a fallback.

### Generate a profile

Provide a public repository URL and a resume PDF:

```powershell
.\.venv\Scripts\python.exe -m skilltrace.cli `
  --repo https://github.com/owner/repository `
  --resume .\path\to\resume.pdf `
  --backend hosted `
  --output-dir .\skilltrace-output
```

Repeat `--repo` to assess more repositories. Use `--backend local` for Ollama; omitting
`--backend` uses the backend selected in `config.yaml`. The command writes
`profile.json` and `report.md` to the output directory.

### Launch the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\main.py
```

The app accepts one or more public repository URLs and a resume PDF. It can run one selected
backend or compare the local and hosted backends.

## Evaluation

Evaluation repositories are pinned by commit in `eval/repos.yaml`; hand-reviewed labels
are stored under `eval/labels/`. Each backend has a verified condition and a verifier
ablation. The runner records per-repository precision, recall, F1, proficiency-level
agreement, citation-span overlap, usage, and failures.

The hosted evaluation is complete for five repository snapshots using
`nvidia/nemotron-3.5-super-vl-120b-a12b`:

| Condition | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: |
| Verified | 0.845 | 0.803 | 0.815 |
| Verifier ablation | 0.830 | 0.927 | 0.871 |

These results show a precision/recall trade-off for this small dataset; they do not prove
that verification generally improves quality. Citation-span overlap is a proxy, not a
hallucination rate. The report documents the full per-repository results, limitations, and
failure analysis: [`docs/report.md`](docs/report.md). The machine-readable hosted results
are in `eval/results/hosted_recovery.json`.

The resume-only baseline uses claims generated from the ground-truth labels. Its perfect
scores are expected by construction and are **not** an independent accuracy comparison.
An independent baseline would require resume claims created without consulting the labels.

### Run or resume an evaluation

The following commands are provided for when evaluation is authorized; they are not run
automatically. To start the prepared local run with a bounded output size:

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval `
  --backends local `
  --local-model qwen2.5-coder:3b `
  --local-output-tokens 2048 `
  --output eval\results\local_full_3b.json
```

If interrupted, rerun with `--resume` and the same options:

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval `
  --backends local `
  --local-model qwen2.5-coder:3b `
  --local-output-tokens 2048 `
  --output eval\results\local_full_3b.json `
  --resume
```

The runner checkpoints after each verified and ablation condition. Resume checks the
repository manifest, labels, config, taxonomy, model settings, and evaluation/pipeline
source hashes; it rejects a checkpoint when these inputs differ. Evaluation artifacts
include a JSON file and a Markdown report.

For a hosted-only run, use `--backends hosted` and select the provider/key in `config.yaml`
and `.env`.

## Development checks

Install the requirements above, then run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

These checks do not require starting Ollama or running a model evaluation.

## Repository layout

```text
app/                  Streamlit interface
docs/                 Architecture and evaluation report
eval/                 Pinned repositories, labels, runner, and results
skilltrace/           Pipeline, schemas, retrieval, verification, and backends
tests/                Offline unit tests
config.yaml           Backend and pipeline configuration
taxonomy.yaml         Skill aliases, retrieval signals, and rubrics
```

## Remaining work

- Run the local evaluation when authorized, then update the comparison with its results.
- Record the planned 3–5 minute project demo.
- Create an independent resume-only baseline only if that comparison is needed.

## License

MIT. See [`LICENSE`](LICENSE).

## Author

**Raghav Mishra** — [github.com/Raghav0079](https://github.com/Raghav0079)
