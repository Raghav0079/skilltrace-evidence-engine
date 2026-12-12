# SkillTrace Evidence Engine

## Repository State

- This repository is an early WIP. `README.md` is the current source of truth for the intended product and architecture.
- Only `README.md` is tracked today; the `skilltrace/`, `app/`, `eval/`, `samples/`, and `docs/` paths below are planned, not implemented.
- Do not claim that the quickstart, CLI, backends, or evaluation suite currently run unless the corresponding files exist.

## Build and Validation

- No implementation manifest or automated test/lint configuration exists yet.
- Do not report or infer build/test/lint commands from the README unless a `requirements.txt`, `pyproject.toml`, or CI workflow has been added.
- When implementation begins, preserve the README's planned Python command-line workflow:
  - Create a virtual environment and install `requirements.txt`.
  - Copy `.env.example` to `.env` for credentials.
  - Run the CLI entrypoint through `python -m skilltrace.cli` rather than introducing a separate executable wrapper.
- Prefer file-scoped test and lint commands once test and tool configurations exist.

## Intended Architecture

The pipeline combines public GitHub evidence with resume claims:

1. `ingest`: shallow-clone public repositories, filter lockfiles/vendored/binary content, and chunk code while retaining `file`, `start_line`, and `end_line`.
2. `resume`: extract PDF text and claimed skills.
3. `retrieve`: find candidate evidence using deterministic signals (imports, Docker/CI config, tests, dependency files) plus keyword or embedding search.
4. `judge`: evaluate each skill against `taxonomy.yaml` and emit structured JSON with levels and cited evidence.
5. `verify`: reject invalid file/line citations, then check whether cited snippets actually support the skill claim.
6. `merge`: combine verified evidence with resume claims; unsupported claims become `Claimed - not verified`.

The LLM judge and verifier must depend on a shared `LLMClient` interface. Ollama and AWS Bedrock are interchangeable implementations selected by `config.yaml`; they must not leak backend-specific behavior into pipeline stages.

The profile JSON is the primary contract: include skill, level, status, evidence locations/rationale, confidence, backend, and metrics for latency and token/cost usage.

## Key Conventions

- Grounding is mandatory: citations are untrusted until verified.
- Cite repository, file path, and inclusive line range. Do not accept a citation unless the referenced source exists and the range matches.
- Never convert absence of GitHub evidence into a negative skill claim. Report unsupported resume skills as `Claimed - not verified`.
- Keep evidence limits explicit: private work and skills outside GitHub are invisible to the engine.
- Keep rubrics in `taxonomy.yaml` and preserve the three planned levels: Beginner, Intermediate, Advanced.
- Read credentials only from environment variables or `.env`; never commit secrets.
- Support Ollama and Bedrock with the same judge/verifier contract and log latency, token usage, and cost/compute metrics consistently.
- Evaluation ground truth is hand-labelled before execution. Report per-repository results as well as aggregate precision, recall, and hallucination rate.
- Synthetic or the author's own resumes only; do not introduce personal data from other students.

## External References

| Need | File |
|---|---|
| Product scope and planned pipeline | `README.md` |
