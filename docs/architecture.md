# SkillTrace Architecture

```mermaid
flowchart LR
    subgraph Inputs
        R[Public GitHub repositories]
        P[Resume PDF]
        T[Skill taxonomy and rubrics]
        C[Backend configuration]
    end

    subgraph Interfaces
        UI[Streamlit app]
        CLI[Command-line interface]
    end

    R --> I[Ingest and line-numbered chunks]
    P --> RP[Local resume text extraction and skill claims]
    T --> RP
    I --> RET[Signal and BM25 retrieval]
    T --> RET
    RET --> J[Structured skill judge]
    J --> V[Programmatic citation checks]
    V --> SV[LLM evidence support verifier]
    RP --> M[Merge resume claims and verified evidence]
    SV --> M
    M --> PROF[Profile, evidence, and run metrics]
    PROF --> UI
    PROF --> CLI

    C --> B[Backend factory]
    B --> LOCAL[Ollama local backend]
    B --> HOSTED[OpenAI-compatible hosted backend]
    LOCAL --> CACHE[Validated response cache]
    HOSTED --> CACHE
    CACHE --> J
    CACHE --> SV

    UI --> I
    CLI --> I
    UI --> RP
    CLI --> RP
```

The judge and verifier share the `LLMClient` contract. The cache keys each validated
request by backend, model, prompt, temperature, and response schema. Evidence citations
are treated as untrusted until both repository/file/line/quote checks and the support
verifier pass.

Evaluation runs pin repositories to the reviewed commit SHAs in `eval/repos.yaml`.
`eval/run_eval.py` compares the verified pipeline with a verifier ablation and records
per-repository skill, level, citation-span, usage, and failure details.
