"""Streamlit application for running and reviewing skill profiles."""

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from skilltrace.pipeline import run_pipeline
from skilltrace.schemas import Profile

STATUS_LABELS = {
    "verified": "Verified",
    "claimed_not_verified": "Claimed - not verified",
    "evidence_only": "Evidence only",
}
BACKEND_LABELS = {"local": "Local (Ollama)", "hosted": "Hosted"}


def _render_profile(backend: str, profile: Profile) -> None:
    """Render a profile's skills, citations, repository details, and metrics."""
    st.subheader(BACKEND_LABELS[backend])
    metrics = profile.metrics
    metric_columns = st.columns(4)
    metric_columns[0].metric("Latency", f"{metrics.latency_s:.1f}s")
    metric_columns[1].metric("LLM calls", metrics.llm_calls)
    metric_columns[2].metric("Cache hits", metrics.cache_hits)
    metric_columns[3].metric("Retries", metrics.retries)
    st.caption(
        f"Model: {metrics.model} · Tokens in/out: "
        f"{metrics.tokens_in}/{metrics.tokens_out}"
    )

    if not profile.skills:
        st.info("No skills were found in the resume or repository evidence.")
    else:
        st.table(
            [
                {
                    "Skill": entry.skill,
                    "Level": entry.level or "—",
                    "Status": STATUS_LABELS[entry.status],
                }
                for entry in profile.skills
            ]
        )
        for entry in profile.skills:
            if not entry.evidence:
                continue
            with st.expander(f"Evidence for {entry.skill} ({len(entry.evidence)})"):
                for evidence in entry.evidence:
                    st.caption(
                        f"{evidence.repo}/{evidence.file}:"
                        f"{evidence.start_line}-{evidence.end_line}"
                    )
                    st.code(evidence.quote)
                    st.write(evidence.rationale)

    with st.expander(f"Repositories ({len(profile.repos)})"):
        if profile.repos:
            st.table(
                [
                    {
                        "Repository": repo.repo,
                        "Languages": ", ".join(sorted(repo.languages)) or "Unknown",
                        "Commits": repo.commit_count,
                        "Tests": "Yes" if repo.has_tests else "No",
                        "CI": "Yes" if repo.has_ci else "No",
                    }
                    for repo in profile.repos
                ]
            )
        else:
            st.write("No repository metadata.")


def main() -> None:
    """Render the input form and assessment results."""
    st.set_page_config(page_title="SkillTrace Evidence Engine", layout="wide")
    st.title("SkillTrace Evidence Engine")
    st.write(
        "Assess resume skill claims against cited evidence in public GitHub repositories."
    )

    with st.form("assessment"):
        repo_text = st.text_area(
            "Public GitHub repository URLs",
            placeholder="https://github.com/owner/repository",
            help="Enter one public repository URL per line.",
        )
        resume_file = st.file_uploader("Resume PDF", type=["pdf"])
        compare = st.checkbox("Compare local and hosted backends")
        backend = st.selectbox(
            "Assessment backend",
            options=("local", "hosted"),
            format_func=BACKEND_LABELS.__getitem__,
            disabled=compare,
        )
        submitted = st.form_submit_button("Generate profile", type="primary")

    if submitted:
        repo_urls = [line.strip() for line in repo_text.splitlines() if line.strip()]
        if not repo_urls:
            st.error("Enter at least one public repository URL.")
        elif resume_file is None:
            st.error("Upload a resume PDF to generate a profile.")
        else:
            backends = ("local", "hosted") if compare else (backend,)
            st.session_state["profiles"] = {}
            with TemporaryDirectory(prefix="skilltrace-") as temp_dir:
                resume_path = Path(temp_dir) / "resume.pdf"
                resume_path.write_bytes(resume_file.getvalue())
                for selected_backend in backends:
                    with st.spinner(
                        f"Assessing with the {BACKEND_LABELS[selected_backend]} backend..."
                    ):
                        profile = run_pipeline(
                            repo_urls,
                            resume_path,
                            backend=selected_backend,
                        )
                    st.session_state["profiles"][selected_backend] = profile.model_dump(mode="json")

    stored_profiles = st.session_state.get("profiles", {})
    profiles = {
        backend_name: Profile.model_validate(profile_data)
        for backend_name, profile_data in stored_profiles.items()
    }
    if profiles:
        st.divider()
        st.header("Assessment results")
        if len(profiles) == 2:
            columns = st.columns(2)
            for column, (backend_name, profile) in zip(columns, profiles.items(), strict=True):
                with column:
                    _render_profile(backend_name, profile)
        else:
            backend_name, profile = next(iter(profiles.items()))
            _render_profile(backend_name, profile)


main()
