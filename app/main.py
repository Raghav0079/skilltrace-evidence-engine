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
STATUS_MARKERS = {
    "verified": "✓",
    "claimed_not_verified": "!",
    "evidence_only": "•",
}
BACKEND_LABELS = {"local": "Local (Ollama)", "hosted": "Hosted"}


def _render_styles() -> None:
    """Apply the app's restrained visual system and motion preferences."""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: #f3f6f3;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1180px;
            padding-top: 4.5rem;
            padding-bottom: 4rem;
        }
        #skilltrace-eyebrow {
            color: #216554;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        #skilltrace-title {
            color: #1c3028;
            font-size: clamp(2rem, 4vw, 3.1rem);
            letter-spacing: -0.045em;
            line-height: 1.08;
            margin: 0.35rem 0 0.7rem;
        }
        #skilltrace-intro {
            color: #53665e;
            font-size: 1.05rem;
            max-width: 48rem;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dce6df;
            border-radius: 0.8rem;
            padding: 0.8rem 1rem;
            transition: border-color 160ms ease, transform 160ms ease;
        }
        [data-testid="stMetric"]:hover {
            border-color: #8eb6a5;
            transform: translateY(-2px);
        }
        [data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #dce6df;
            border-radius: 0.7rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #fbfcfb;
            border: 1px dashed #9bb9aa;
            border-radius: 0.7rem;
        }
        [data-testid="stBaseButton-primary"] {
            background: #216554;
            border: 1px solid #216554;
            transition: background 160ms ease, transform 160ms ease;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background: #194f41;
            border-color: #194f41;
            transform: translateY(-1px);
        }
        :focus-visible {
            outline: 3px solid #287b63 !important;
            outline-offset: 2px !important;
        }
        @keyframes skilltrace-enter {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        #skilltrace-eyebrow, #skilltrace-title, #skilltrace-intro {
            animation: skilltrace-enter 420ms ease-out both;
        }
        #skilltrace-title { animation-delay: 50ms; }
        #skilltrace-intro { animation-delay: 100ms; }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                scroll-behavior: auto !important;
                transition-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_profile(backend: str, profile: Profile) -> None:
    """Render a profile's skills, citations, repository details, and metrics."""
    st.subheader(f"{BACKEND_LABELS[backend]} results")
    metrics = profile.metrics
    metric_columns = st.columns(4)
    metric_columns[0].metric("Latency", f"{metrics.latency_s:.1f}s")
    metric_columns[1].metric("LLM calls", metrics.llm_calls)
    metric_columns[2].metric("Cache hits", metrics.cache_hits)
    metric_columns[3].metric("Retries", metrics.retries)
    st.caption(f"Model: {metrics.model} · Tokens in/out: {metrics.tokens_in}/{metrics.tokens_out}")

    verified = sum(entry.status == "verified" for entry in profile.skills)
    claimed = sum(entry.status == "claimed_not_verified" for entry in profile.skills)
    evidence_only = sum(entry.status == "evidence_only" for entry in profile.skills)
    summary_columns = st.columns(3)
    summary_columns[0].metric("Verified skills", verified)
    summary_columns[1].metric("Unverified claims", claimed)
    summary_columns[2].metric("Evidence only", evidence_only)

    st.markdown("#### Skill findings")
    if not profile.skills:
        st.info("No skills were found in the resume or repository evidence.")
    else:
        filter_columns = st.columns([0.85, 1.15])
        selected_status = filter_columns[0].selectbox(
            "Filter by status",
            options=("All statuses", *STATUS_LABELS.values()),
            key=f"{backend}_status_filter",
        )
        search = (
            filter_columns[1]
            .text_input(
                "Find a skill",
                placeholder="Search skill names",
                key=f"{backend}_skill_search",
            )
            .casefold()
        )
        filtered_skills = [
            entry
            for entry in profile.skills
            if (selected_status == "All statuses" or STATUS_LABELS[entry.status] == selected_status)
            and search in entry.skill.casefold()
        ]
        st.table(
            [
                {
                    "Skill": entry.skill,
                    "Level": entry.level or "—",
                    "Status": STATUS_LABELS[entry.status],
                    "Evidence": len(entry.evidence),
                }
                for entry in filtered_skills
            ]
        )
        if not filtered_skills:
            st.info("No skills match these filters.")
        for entry in filtered_skills:
            marker = STATUS_MARKERS[entry.status]
            with st.expander(
                f"{marker} {entry.skill} · {STATUS_LABELS[entry.status]}",
                expanded=False,
            ):
                if entry.level:
                    st.caption(f"Estimated level: {entry.level}")
                if entry.confidence is not None:
                    st.caption(f"Judge confidence: {entry.confidence:.0%}")
                if not entry.evidence:
                    st.info("No verified repository citation is available for this skill.")
                for evidence in entry.evidence:
                    st.caption(
                        f"{evidence.repo}/{evidence.file}:{evidence.start_line}-{evidence.end_line}"
                    )
                    st.code(evidence.quote)
                    st.write(evidence.rationale)
                if entry.dropped_evidence:
                    with st.expander(f"Rejected citations ({len(entry.dropped_evidence)})"):
                        for evidence in entry.dropped_evidence:
                            st.caption(
                                f"{evidence.repo}/{evidence.file}:"
                                f"{evidence.start_line}-{evidence.end_line}"
                            )
                            st.code(evidence.quote)
                            st.write(evidence.rationale)

    with st.expander(f"Repository details · {len(profile.repos)}"):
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
    _render_styles()
    st.markdown(
        '<div id="skilltrace-eyebrow">Evidence-first skill assessment</div>', unsafe_allow_html=True
    )
    st.title("SkillTrace Evidence Engine")
    st.markdown(
        '<h2 id="skilltrace-title">Show the work behind every skill.</h2>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p id="skilltrace-intro">Connect a resume claim to verifiable code evidence. '
        "Every supported finding includes a repository citation you can inspect.</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Start an assessment")
        with st.form("assessment"):
            repo_text = st.text_area(
                "Public GitHub repositories",
                placeholder="https://github.com/owner/repository",
                help="Enter one public repository URL per line.",
                height=96,
            )
            input_columns = st.columns(2)
            with input_columns[0]:
                resume_file = st.file_uploader("Resume PDF", type=["pdf"])
            with input_columns[1]:
                compare = st.checkbox("Compare local and hosted backends")
                backend = st.radio(
                    "Assessment backend",
                    options=("local", "hosted"),
                    format_func=BACKEND_LABELS.__getitem__,
                    disabled=compare,
                    horizontal=True,
                )
                if compare:
                    st.caption("Both backends run sequentially for the same inputs.")
            submitted = st.form_submit_button(
                "Generate profile",
                type="primary",
                use_container_width=True,
            )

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
                    with st.status(
                        f"Assessing with the {BACKEND_LABELS[selected_backend]} backend...",
                        expanded=True,
                    ) as status:
                        profile = run_pipeline(
                            repo_urls,
                            resume_path,
                            backend=selected_backend,
                        )
                        st.session_state["profiles"][selected_backend] = profile.model_dump(
                            mode="json"
                        )
                        status.update(
                            label=f"{BACKEND_LABELS[selected_backend]} assessment complete",
                            state="complete",
                            expanded=False,
                        )

    stored_profiles = st.session_state.get("profiles", {})
    profiles = {
        backend_name: Profile.model_validate(profile_data)
        for backend_name, profile_data in stored_profiles.items()
    }
    if profiles:
        st.divider()
        st.header("Assessment results")
        st.caption("Review the status summary, filter findings, and expand citations for details.")
        if len(profiles) == 2:
            tabs = st.tabs([BACKEND_LABELS[name] for name in profiles])
            for tab, (backend_name, profile) in zip(tabs, profiles.items(), strict=True):
                with tab:
                    _render_profile(backend_name, profile)
        else:
            backend_name, profile = next(iter(profiles.items()))
            _render_profile(backend_name, profile)


main()
