from __future__ import annotations

from datetime import date, timedelta
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st

from rag_app.config import APP_CSS, DATABASE_PATH, FIELD_LABELS, PART_DESCRIPTIONS, PART_ITEM_GROUPS, RAW_CORPUS_DIR, SEX_OPTIONS
from rag_app.inference import predict_next_total_updrs
from rag_app.retrieval import build_official_corpus, load_official_retriever, load_similar_case_retriever
from rag_app.summarizer import PART_DISPLAY_NAMES, build_retrieval_query, summarize_prediction


st.set_page_config(
    page_title="Parkinson's Score Forecaster",
    page_icon="::material/query_stats::",
    layout="wide",
)
st.markdown(APP_CSS, unsafe_allow_html=True)


def render_section_heading(title: str, eyebrow: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
          <span class="eyebrow">{eyebrow}</span>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def add_visit() -> None:
    current = st.session_state.get("visit_count", 1)
    st.session_state["visit_count"] = min(current + 1, 10)


def remove_visit() -> None:
    current = st.session_state.get("visit_count", 1)
    st.session_state["visit_count"] = max(current - 1, 1)


def format_score_option(value: float | None) -> str:
    if value is None:
        return "Not entered"
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def format_patient_option(field: str, value: float | None) -> str:
    if value is None:
        return "Not entered"

    standard_scale_labels = {
        0.0: "No problem",
        1.0: "Very mild problem",
        2.0: "Mild problem",
        3.0: "Moderate problem",
        4.0: "Severe problem",
    }
    if value in standard_scale_labels:
        return standard_scale_labels[value]

    if field == "NP4DYSTNDEN":
        day_label = "day" if int(value) == 1 else "days"
        return f"{int(value)} {day_label}"

    if field == "NP4DYSTNNUM":
        episode_label = "episode" if int(value) == 1 else "episodes"
        return f"{int(value)} {episode_label}"

    if field == "NP4DYSTNPCT":
        if value <= 100:
            return f"{int(value)}% of the day"
        return f"Recorded value {int(value)}"

    if float(value).is_integer():
        return f"Level {int(value)}"
    return str(value)


def is_standard_scale_field(options: list[float | None]) -> bool:
    return options == [None, 0.0, 1.0, 2.0, 3.0, 4.0]


@st.cache_data(show_spinner=False)
def load_field_options() -> dict[str, list[float | None]]:
    table_map = {
        "part_i": "updrs_part_i",
        "part_ii": "updrs_part_ii",
        "part_iii": "updrs_part_iii",
        "part_iv": "updrs_part_iv",
    }
    conn = sqlite3.connect(DATABASE_PATH)
    field_options: dict[str, list[float | None]] = {}
    try:
        for part_key, table_name in table_map.items():
            fields = PART_ITEM_GROUPS[part_key]
            df = pd.read_sql(f"SELECT {', '.join(fields)} FROM {table_name}", conn)
            for field in fields:
                values = sorted(
                    {
                        float(value)
                        for value in df[field].dropna().tolist()
                        if value == value and float(value) != 101.0
                    }
                )
                if not values:
                    values = [0.0, 1.0, 2.0, 3.0, 4.0]
                field_options[field] = [None, *values]
    finally:
        conn.close()
    return field_options


def render_visit_inputs(visit_labels: list[str]) -> None:
    field_options = load_field_options()
    visit_tabs = st.tabs(visit_labels)

    for visit_label, visit_tab in zip(visit_labels, visit_tabs, strict=False):
        with visit_tab:
            st.caption("Choose the score for each symptom. Leave it as Not entered if that symptom was not recorded at this visit.")
            for part_key, fields in PART_ITEM_GROUPS.items():
                with st.expander(PART_DESCRIPTIONS[part_key], expanded=(part_key == "part_i")):
                    left_col, right_col = st.columns(2, gap="large")
                    for index, field in enumerate(fields):
                        target_col = left_col if index % 2 == 0 else right_col
                        with target_col:
                            options = field_options.get(field, [None, 0.0, 1.0, 2.0, 3.0, 4.0])
                            key = f"{visit_label}_{field}"
                            current_value = st.session_state.get(key, None)
                            if current_value not in options:
                                current_value = None
                            default_index = options.index(current_value) if current_value in options else 0
                            st.selectbox(
                                FIELD_LABELS.get(field, field),
                                options=options,
                                index=default_index,
                                format_func=lambda value, field_name=field: format_patient_option(field_name, value),
                                key=key,
                            )


def build_visit_payload(
    visit_dates: list[date],
    visit_labels: list[str],
) -> list[dict[str, float | str]]:
    visits: list[dict[str, float | str]] = []
    for visit_label, visit_date in zip(visit_labels, visit_dates, strict=False):
        row_payload: dict[str, float | str] = {"visit_date": visit_date.isoformat()}
        for part_key in PART_ITEM_GROUPS:
            for field in PART_ITEM_GROUPS[part_key]:
                value = st.session_state.get(f"{visit_label}_{field}", None)
                if value is None or pd.isna(value):
                    row_payload[field] = None
                else:
                    row_payload[field] = float(value)
        visits.append(row_payload)
    return visits


def has_any_entered_symptoms(visits: list[dict[str, float | str]]) -> bool:
    for visit in visits:
        for key, value in visit.items():
            if key == "visit_date":
                continue
            if value is not None:
                return True
    return False


def render_prediction_metrics(prediction: dict, summary: dict) -> None:
    col1, col2, col3 = st.columns(3)
    part_totals = prediction["latest_part_totals"]
    dominant_part = max(part_totals.items(), key=lambda item: item[1])
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="label">Next Visit Score</div>
              <div class="value">{prediction['prediction_total_updrs']:.1f}</div>
              <div class="note">Forecasted total score for the next visit.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
              <div class="metric-card">
              <div class="label">Predicted Severity</div>
              <div class="value">{summary['severity_label']}</div>
              <div class="note">{summary['severity_description'].capitalize()}.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="label">Current Main Area</div>
              <div class="value">{PART_DISPLAY_NAMES.get(dominant_part[0], dominant_part[0])}</div>
              <div class="note">This section is strongest in the most recent visit you entered.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_results(prediction: dict, summary: dict, official_hits: list[dict], similar_cases: list[dict]) -> None:
    render_prediction_metrics(prediction, summary)
    st.write("")

    result_left, result_right = st.columns([1.3, 1], gap="large")
    with result_left:
        render_section_heading("Your Next Visit Forecast", "Results", "A plain-language summary based on the scores entered on this page.")
        st.write(summary["summary"])
        st.markdown("#### Quick Takeaways")
        for point in summary["patient_notes"]:
            st.markdown(f"- {point}")

    with result_right:
        render_section_heading("Latest Visit Breakdown", "Breakdown", "How the most recent visit entered on this page is distributed across sections.")
        part_totals_df = pd.DataFrame(
            {
                "Part": [PART_DISPLAY_NAMES.get(key, key) for key in prediction["latest_part_totals"].keys()],
                "Subtotal": list(prediction["latest_part_totals"].values()),
            }
        )
        st.dataframe(part_totals_df, use_container_width=True, hide_index=True)
        st.markdown("#### Pattern Across Visits")
        trend_df = pd.DataFrame(
            [
                {
                    "Visit entered": f"Visit {index + 1}",
                    "Overall entered burden": round(score, 1),
                }
                for index, score in enumerate(prediction["total_proxy_trend"])
            ]
        )
        st.dataframe(trend_df, use_container_width=True, hide_index=True)
        st.markdown("#### Similar Past Patterns")
        similar_df = pd.DataFrame(
            [
                {
                    "Case": f"#{case['index']}",
                    "Visits in record": case["visit_count"],
                    "Next score": round(case["next_total_updrs"], 1),
                }
                for case in similar_cases
            ]
        )
        st.dataframe(similar_df, use_container_width=True, hide_index=True)


def main() -> None:
    if "visit_count" not in st.session_state:
        st.session_state["visit_count"] = 1

    st.markdown(
        """
        <div class="hero-card">
          <h1>Parkinson's Score Forecaster</h1>
          <p>Enter past visit scores to get an easy-to-read forecast for the next visit, including a predicted symptom severity level and a simple summary of the pattern entered on this page.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    with st.sidebar:
        st.markdown("### Corpus")
        corpus_ready = RAW_CORPUS_DIR.exists() and any(RAW_CORPUS_DIR.glob("*.txt"))
        st.write("Official source cache:", "ready" if corpus_ready else "not built yet")
        if st.button("Refresh Official Corpus", use_container_width=True):
            with st.spinner("Downloading current official sources..."):
                build_official_corpus(force=True)
                load_official_retriever.cache_clear()
            st.success("Official corpus refreshed.")
        st.markdown("### Notes")
        st.caption("Part totals are computed automatically from the per-item inputs.")
        st.caption("Blank item cells are treated as missing and forward-filled within the entered visit history.")

    top_left, top_right = st.columns([1.2, 1.8], gap="large")

    with top_left:
        render_section_heading("Patient Context", "Inputs", "Set demographics and how many prior visits to enter.")
        enroll_age = st.number_input("Enrollment age", min_value=0.0, max_value=120.0, value=64.0, step=1.0)
        sex_label = st.radio("Sex", list(SEX_OPTIONS.keys()), horizontal=True)
        sex_value = SEX_OPTIONS[sex_label]
        st.markdown("#### Visits to Enter")
        st.caption("Start with the first visit. Add more visits only if you want to include more history.")
        visit_control_left, visit_control_mid, visit_control_right = st.columns([1, 1.2, 1])
        with visit_control_left:
            st.button("Add Visit", on_click=add_visit, use_container_width=True)
        with visit_control_mid:
            st.metric("Visits shown", st.session_state["visit_count"])
        with visit_control_right:
            st.button(
                "Remove Visit",
                on_click=remove_visit,
                disabled=st.session_state["visit_count"] <= 1,
                use_container_width=True,
            )
        visit_count = st.session_state["visit_count"]

        render_section_heading("Visit Dates", "Timeline", "Choose the chronological dates for the visits you are entering.")
        visit_labels = [f"Visit {index + 1}" for index in range(visit_count)]
        default_start = date.today() - timedelta(days=180 * max(visit_count - 1, 1))
        visit_dates: list[date] = []
        date_columns = st.columns(2)
        for index, visit_label in enumerate(visit_labels):
            with date_columns[index % 2]:
                visit_dates.append(
                    st.date_input(
                        visit_label,
                        value=default_start + timedelta(days=90 * index),
                        key=f"visit_date_{index}",
                    )
                )

    with top_right:
        render_section_heading(
            "Longitudinal UPDRS Input",
            "Clinical History",
            "Use the visit tabs below and choose the symptom level that best matches each visit. Totals are calculated automatically.",
        )
        st.caption("Use the dropdown under each symptom and choose the option that best matches that visit.")
        render_visit_inputs(visit_labels)

    if st.button("Run Prediction + RAG Summary", type="primary", use_container_width=True):
        visits = build_visit_payload(visit_dates, visit_labels)
        if not has_any_entered_symptoms(visits):
            st.error("Enter at least one symptom value before running the prediction.")
            return
        with st.spinner("Running model, retrieval, and grounded summary generation..."):
            prediction = predict_next_total_updrs(visits=visits, enroll_age=enroll_age, sex=sex_value)
            query = build_retrieval_query(prediction)
            official_hits = load_official_retriever().retrieve(query, top_k=4)
            similar_cases = load_similar_case_retriever().retrieve(
                query_matrix=np.asarray(prediction["scaled_matrix"], dtype=np.float32),
                query_mask=np.asarray(prediction["input_mask"], dtype=np.float32),
            )
            summary = summarize_prediction(prediction, official_hits, similar_cases)
        render_results(prediction, summary, official_hits, similar_cases)


if __name__ == "__main__":
    main()
