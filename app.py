"""
DECAF Digital Economy Classifier — Streamlit Web App

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import concurrent.futures
import io
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Digital Economy Commercial Activities Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (gold accent line under header, button colour) ─────────────────
st.markdown("""
<style>
    /* Gold divider */
    .header-divider {
        border: none;
        border-top: 3px solid #C8A951;
        margin: 0.5rem 0 1.5rem 0;
    }
    /* Center the home logo */
    .centered-logo {
        display: flex;
        justify-content: center;
        margin-bottom: 0.5rem;
    }
    .centered-logo img {
        max-width: 640px;
        width: 100%;
    }
    /* Sidebar label styling */
    section[data-testid="stSidebar"] .stTextInput label,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stNumberInput label {
        font-weight: 600;
        color: #00573F;
    }
    /* Metric value colour */
    [data-testid="stMetricValue"] {
        color: #00573F;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ── Core classification function ─────────────────────────────────────────────

def run_classification(df_raw: pd.DataFrame, api_key: str, model_name: str, sample_n: int) -> None:
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["MODEL_NAME"] = model_name

    # Re-import config so MODEL_NAME env var is picked up
    for mod in ["src.config", "src.llm_client"]:
        if mod in sys.modules:
            del sys.modules[mod]

    from src import config as cfg
    from src.llm_client import LLMCache, LLMClient
    from src.pipeline import run_pipeline
    from src.preprocess import add_authoritative_text

    if sample_n and sample_n < len(df_raw):
        df_raw = df_raw.sample(n=sample_n, random_state=42).reset_index(drop=True)
        st.info(f"Running on a sample of {sample_n:,} rows.")

    df = df_raw.copy()
    df.insert(0, "row_id", range(len(df)))
    df = add_authoritative_text(df, cfg.MAX_CHARS)
    before = len(df)
    df = df[df["text_used"].str.strip() != ""].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        st.warning(f"{dropped} rows had no usable text and were skipped.")

    status_msg = st.info(f"Classifying **{len(df):,} rows** using **{model_name}**. Please wait…")
    progress = st.progress(0, text="Running classification…")

    cache = LLMCache(cfg.PATHS["cache_dir"])
    client = LLMClient(cfg, cache)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_pipeline, df, client)
        progress.progress(50, text="Running classification…")
        predictions = future.result()

    progress.progress(100, text="Complete.")
    status_msg.empty()

    # ── Summary ───────────────────────────────────────────────────────────────
    st.success(f"Classification complete — **{len(predictions):,} rows** processed.")
    st.markdown('<hr class="header-divider">', unsafe_allow_html=True)

    de_count      = (predictions["de_flag_pred"] == "DE").sum()
    non_de_count  = (predictions["de_flag_pred"] == "NON_DE").sum()
    main_count    = (predictions["main_partial_pred"] == "MAIN").sum()
    partial_count = (predictions["main_partial_pred"] == "PARTIAL").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Classified",       f"{len(predictions):,}")
    c2.metric("Digital Economy (DE)",   f"{de_count:,}",     f"{de_count/len(predictions)*100:.1f}%")
    c3.metric("Non-Digital (NON_DE)",   f"{non_de_count:,}", f"{non_de_count/len(predictions)*100:.1f}%")
    c4.metric("Main DE / Partial DE",   f"{main_count:,} / {partial_count:,}")

    st.markdown("#### OECD Bucket Distribution")
    bucket_counts = predictions["oecd_bucket"].value_counts().reset_index()
    bucket_counts.columns = ["Bucket", "Count"]
    st.bar_chart(bucket_counts.set_index("Bucket"))

    display_cols = [c for c in [
        "row_id", "text_used", "oecd_bucket", "evidence",
        "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "q_sum",
        "de_flag_pred", "main_partial_pred",
    ] if c in predictions.columns]

    st.dataframe(predictions[display_cols], use_container_width=True, height=400)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        predictions.to_excel(writer, index=False, sheet_name="predictions")
    output.seek(0)

    st.download_button(
        label="Download Results as Excel",
        data=output,
        file_name="decaf_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        type="primary",
    )


# ── Header ────────────────────────────────────────────────────────────────────

logo_path = Path(__file__).parent / "logo.png"

# Centered logo on home page
if logo_path.exists():
    with open(logo_path, "rb") as f:
        import base64
        logo_b64 = base64.b64encode(f.read()).decode()
    st.markdown(
        f'<div class="centered-logo"><img src="data:image/png;base64,{logo_b64}"></div>',
        unsafe_allow_html=True,
    )

st.markdown('<hr class="header-divider">', unsafe_allow_html=True)

st.title("Digital Economy Commercial Activities Classification")
st.markdown(
    """
    This tool classifies commercial activities as **Digital Economy (DE)** or **Non-Digital Economy**
    using the OECD Digital Economy framework. Upload an Excel file containing activity descriptions,
    and the system will assign each activity to an OECD bucket, derive the six framework questions (Q1–Q6),
    and produce a final DE / NON_DE label along with a MAIN or PARTIAL sub-classification.
    """
)
st.markdown('<hr class="header-divider">', unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    if logo_path.exists():
        st.image(str(logo_path), use_container_width=True)
        st.markdown('<hr class="header-divider">', unsafe_allow_html=True)

    st.markdown("### Settings")

    api_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        placeholder="sk-...",
        help="Your OpenAI API key. Required to run classification. Not stored or shared.",
    )

    model = st.selectbox(
        "Model",
        ["gpt-4o", "gpt-4o-mini"],
        index=0,
        help="gpt-4o gives higher accuracy. gpt-4o-mini is faster and lower cost.",
    )

    sample_n = st.number_input(
        "Max rows to classify (0 = all)",
        min_value=0,
        value=0,
        step=100,
        help="Optionally limit to a random sample for testing before running the full file.",
    )

    st.markdown('<hr class="header-divider">', unsafe_allow_html=True)
    st.markdown("**Output includes:**")
    st.markdown(
        "- `oecd_bucket` — assigned OECD bucket\n"
        "- `evidence` — supporting text from the activity\n"
        "- `Q1 – Q6` — OECD framework questions\n"
        "- `de_flag_pred` — DE or NON_DE\n"
        "- `main_partial_pred` — MAIN or PARTIAL"
    )


# ── File upload ───────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload Excel file (.xlsx)",
    type=["xlsx"],
    help="File must contain at least one column with activity descriptions or names.",
)

if uploaded_file:
    df_raw = pd.read_excel(uploaded_file)
    st.success(f"File loaded — **{len(df_raw):,} rows**, **{len(df_raw.columns)} columns**.")

    from src.preprocess import _build_priority_groups, _classify_column

    groups     = _build_priority_groups(df_raw.columns)
    slot_names = [
        "English description",
        "Arabic description",
        "English activity name",
        "Arabic activity name",
    ]
    ignored    = [c for c in df_raw.columns if _classify_column(c) is None]
    any_found  = any(g for g in groups)

    with st.expander("Column detection", expanded=True):
        left, right = st.columns(2)
        with left:
            st.markdown("**Columns used for classification:**")
            for slot, cols in zip(slot_names, groups):
                if cols:
                    st.markdown(f"- **{slot}**: `{'`, `'.join(cols)}`")
            if not any_found:
                st.error("No usable text columns detected. Check your column names.")
        with right:
            st.markdown("**Other columns (passed through to output):**")
            for c in ignored:
                st.markdown(f"- `{c}`")

    with st.expander("Data preview (first 5 rows)"):
        st.dataframe(df_raw.head(5), use_container_width=True)

    st.divider()

    if not api_key:
        st.warning("Enter your OpenAI API key in the sidebar to enable classification.")
    elif not any_found:
        st.error("No text columns detected — cannot classify.")
    else:
        if st.button("Run Classification", type="primary", use_container_width=True):
            run_classification(df_raw, api_key, model, int(sample_n))
