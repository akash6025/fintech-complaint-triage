"""Streamlit Triage Dashboard for Fintech Customer Complaint Triage.

Connects to the FastAPI backend (`API_URL` from Streamlit secrets, environment
variable, or default `http://localhost:8000`) to provide:
  1. Single-complaint routing with confidence bar and top-3 department probabilities.
  2. Batch CSV upload, department distribution summary, and downloadable predictions.
"""

from __future__ import annotations

import os
from io import BytesIO

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Fintech Complaint Triage",
    page_icon="🏦",
    layout="wide",
)

SAMPLE_COMPLAINTS = {
    "Credit card": (
        "I noticed two unauthorized charges totaling $620 on my credit card "
        "statement last week. I called customer service immediately to dispute "
        "them, but they refused to issue a provisional credit."
    ),
    "Debt collection": (
        "A third-party collection agency keeps calling my workplace every day "
        "about a medical bill I already paid off two years ago, and they refuse "
        "to send written debt validation."
    ),
    "Checking or savings account": (
        "My checking account was frozen without any prior notice after I "
        "deposited a payroll check, causing my rent payment to bounce and "
        "triggering multiple overdraft fees."
    ),
    "Mortgage": (
        "My mortgage servicer misapplied my extra principal payment to escrow "
        "and is now claiming my monthly payment is short and charging late fees."
    ),
    "Credit reporting": (
        "My credit report still shows a settled account as open and past due, "
        "even though I submitted two formal disputes with supporting documents."
    ),
    "Money transfer/virtual currency": (
        "I initiated a wire transfer through my digital wallet app five days ago. "
        "The funds were debited from my bank account, but the recipient never "
        "received the money and support has not responded."
    ),
}


def get_default_api_url() -> str:
    """Resolve API URL safely from Streamlit secrets, env var, or local default."""
    try:
        if "API_URL" in st.secrets:
            return str(st.secrets["API_URL"]).rstrip("/")
    except Exception:
        pass
    return os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def check_api_health(api_url: str) -> tuple[bool, dict]:
    """Call GET /health on the FastAPI backend."""
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        resp.raise_for_status()
        return True, resp.json()
    except requests.RequestException as exc:
        return False, {"error": str(exc)}


def predict_single(api_url: str, text: str) -> dict:
    """Call POST /predict for a single complaint narrative."""
    resp = requests.post(
        f"{api_url}/predict",
        json={"text": text},
        timeout=30,
    )
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text) if resp.content else resp.text
        raise RuntimeError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def main() -> None:
    st.title("🏦 Fintech Customer Complaint Triage")
    st.caption(
        "Automated multi-class routing of customer complaints into resolution "
        "departments using fine-tuned DistilBERT."
    )

    with st.sidebar:
        st.header("Backend Connection")
        api_url = st.text_input(
            "FastAPI URL",
            value=get_default_api_url(),
            help="Set API_URL in environment variables or Streamlit secrets for deployment.",
        ).rstrip("/")

        is_healthy, health_info = check_api_health(api_url)
        if is_healthy and health_info.get("model_loaded"):
            st.success("API Connected & Model Ready")
            st.caption(f"Model source: `{health_info.get('model_source', 'unknown')}`")
            classes = health_info.get("classes", [])
            if classes:
                st.markdown("**Target Departments:**")
                for cls_name in classes:
                    st.markdown(f"- {cls_name}")
        elif is_healthy:
            st.warning("API reachable, but model is not loaded yet.")
        else:
            st.error("Cannot reach FastAPI backend.")
            st.caption(health_info.get("error", "Connection failed"))
            st.info("Start the API locally with:\n`uvicorn api.main:app --port 8000`")

    tab_single, tab_batch = st.tabs(["Single Complaint Triage", "Batch CSV Triage"])

    with tab_single:
        st.subheader("Route a Customer Complaint")

        if "complaint_input" not in st.session_state:
            st.session_state["complaint_input"] = ""

        st.markdown("**Quick Samples:**")
        sample_cols = st.columns(3)
        for idx, (dept_label, sample_text) in enumerate(SAMPLE_COMPLAINTS.items()):
            with sample_cols[idx % 3]:
                if st.button(dept_label, use_container_width=True, key=f"sample_{idx}"):
                    st.session_state["complaint_input"] = sample_text

        complaint_text = st.text_area(
            "Customer Complaint Narrative",
            key="complaint_input",
            height=160,
            placeholder="Paste a customer complaint narrative here (minimum 10 characters)...",
        )

        if st.button("Classify & Route Complaint", type="primary"):
            if len(complaint_text.strip()) < 10:
                st.warning("Please enter at least 10 characters.")
            else:
                with st.spinner("Running DistilBERT inference..."):
                    try:
                        result = predict_single(api_url, complaint_text)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        pred_dept = result["predicted_department"]
                        confidence = float(result["confidence"])
                        latency_ms = float(result["latency_ms"])
                        top_3 = result["top_3"]

                        col1, col2, col3 = st.columns([2, 1, 1])
                        col1.metric("Predicted Department", pred_dept)
                        col2.metric("Confidence", f"{confidence * 100:.1f}%")
                        col3.metric("Latency", f"{latency_ms:.1f} ms")

                        st.progress(min(max(confidence, 0.0), 1.0))

                        st.markdown("#### Top-3 Department Probabilities")
                        top_df = pd.DataFrame(top_3)
                        top_df["confidence_pct"] = (top_df["probability"] * 100).round(2)
                        st.dataframe(
                            top_df.rename(
                                columns={
                                    "department": "Department",
                                    "probability": "Probability",
                                    "confidence_pct": "Confidence (%)",
                                }
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.bar_chart(
                            top_df.set_index("department")["probability"],
                            horizontal=True,
                        )

    with tab_batch:
        st.subheader("Batch CSV Complaint Triage")
        uploaded_file = st.file_uploader(
            "Upload a CSV file containing customer complaints",
            type=["csv"],
        )

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded **{len(df):,}** rows and **{len(df.columns)}** columns.")

            preferred_cols = [
                c
                for c in ["text", "Consumer complaint narrative", "narrative", "complaint"]
                if c in df.columns
            ]
            default_idx = df.columns.get_loc(preferred_cols[0]) if preferred_cols else 0
            text_col = st.selectbox(
                "Select the complaint text column",
                options=df.columns.tolist(),
                index=default_idx,
            )

            max_rows = st.slider(
                "Max rows to process in this batch",
                min_value=1,
                max_value=min(500, len(df)),
                value=min(50, len(df)),
            )

            if st.button("Run Batch Triage", type="primary"):
                batch_df = df.head(max_rows).copy()
                predictions = []
                confidences = []
                errors = 0

                progress_bar = st.progress(0)
                status_text = st.empty()

                for i, raw_text in enumerate(batch_df[text_col].astype(str).tolist(), start=1):
                    status_text.text(f"Classifying complaint {i}/{len(batch_df)}...")
                    try:
                        res = predict_single(api_url, raw_text)
                        predictions.append(res["predicted_department"])
                        confidences.append(res["confidence"])
                    except Exception:
                        predictions.append("ERROR / INVALID_TEXT")
                        confidences.append(0.0)
                        errors += 1
                    progress_bar.progress(i / len(batch_df))

                status_text.empty()
                batch_df["predicted_department"] = predictions
                batch_df["confidence"] = confidences

                if errors:
                    st.warning(f"{errors} row(s) could not be classified (e.g. text < 10 chars).")

                st.success(f"Completed batch triage for {len(batch_df):,} complaints.")

                dist = (
                    batch_df["predicted_department"]
                    .value_counts()
                    .rename_axis("Department")
                    .reset_index(name="Count")
                )
                st.markdown("#### Routed Department Breakdown")
                st.bar_chart(dist.set_index("Department")["Count"])

                st.markdown("#### Triaged Complaints Preview")
                st.dataframe(batch_df, use_container_width=True)

                csv_buffer = BytesIO()
                batch_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="Download Triaged CSV",
                    data=csv_buffer.getvalue(),
                    file_name="triaged_complaints.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
