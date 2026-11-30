
"""Transfer Fee MLOps — Football Analytics Dashboard."""

import os

import streamlit as st
import streamlit.components.v1 as components

from src import client
from src.config import get_settings
from src.data import load_processed


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Transfer Fee | MLOps",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background: #111b2e;
        border-right: 1px solid #26354d;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f8fafc;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 20px;
        font-weight: 700;
        color: #f8fafc;
        margin: 15px 0;
    }

    .metric-card {
        background: linear-gradient(145deg, #17243a, #111b2e);
        border: 1px solid #26354d;
        border-radius: 12px;
        padding: 20px;
        min-height: 110px;
    }

    .metric-label {
        color: #94a3b8;
        font-size: 13px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 23px;
        font-weight: 800;
    }

    .metric-accent {
        color: #fcbf49;
    }

    .info-card {
        background: #111b2e;
        border: 1px solid #26354d;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 15px;
    }

    .info-label {
        color: #94a3b8;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .info-value {
        color: #f8fafc;
        font-size: 16px;
        font-weight: 600;
        margin-top: 6px;
    }

    div.stButton > button {
        background: #396f99;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 18px;
        font-weight: 600;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        background: #4b8dbb;
        color: white;
        border: none;
    }

    div[data-baseweb="tab-list"] {
        gap: 12px;
        border-bottom: 1px solid #26354d;
    }

    button[data-baseweb="tab"] {
        color: #94a3b8;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #fcbf49;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stDateInput"] input {
        background: #17243a;
        color: #f8fafc;
    }

    div[data-testid="stSlider"] {
        padding-top: 10px;
    }

    hr {
        border-color: #26354d;
    }

    .footer {
        color: #64748b;
        text-align: center;
        font-size: 12px;
        padding: 25px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        "<h1 style='font-size:25px;'>⚽ Transfer<span "
        "style='color:#fcbf49;'>Lab</span></h1>",
        unsafe_allow_html=True,
    )

    st.caption("FOOTBALL ANALYTICS • MLOPS")

    st.divider()

    st.markdown("### Project")
    st.markdown("**Transfer Fee Prediction**")
    st.caption("Machine Learning Monitoring Platform")

    st.divider()

    st.markdown("### System Information")
    st.markdown("**API endpoint**")
    st.code(API_URL, language=None)

    st.markdown(
        """
        <div class="info-card">
            <div class="info-label">Environment</div>
            <div class="info-value">Development</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption("Built with Python • Streamlit • MLflow")


# --------------------------------------------------
# Main Header
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Transfer Fee Analytics</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Machine learning platform for football transfer fee prediction, '
    'model training and data drift monitoring.'
    '</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Overview
# --------------------------------------------------

st.markdown('<div class="section-title">Dashboard Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL</div>
        <div class="metric-value">Transfer Fee <span class="metric-accent">ML</span></div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">PREDICTION ENGINE</div>
        <div class="metric-value">REST API</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MONITORING</div>
        <div class="metric-value">Evidently AI</div>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# --------------------------------------------------
# Main Tabs
# --------------------------------------------------

train_tab, predict_tab, drift_tab = st.tabs([
    "🏋️ Model Training",
    "⚽ Transfer Prediction",
    "📊 Drift Monitoring",
])


# --------------------------------------------------
# TRAIN TAB
# --------------------------------------------------

with train_tab:

    st.markdown('<div class="section-title">Train Your Model</div>',
                unsafe_allow_html=True)

    st.markdown(
        "Configure the training process and trigger a new model training run."
    )

    with st.container(border=True):
        st.markdown("#### Training Configuration")

        max_iter = st.slider(
            "Maximum iterations",
            min_value=10,
            max_value=500,
            value=200,
            help="Controls the maximum number of training iterations.",
        )

        st.caption(f"Selected iterations: **{max_iter}**")

        if st.button("🚀 Train Model", key="train_model"):
            with st.spinner("Training model..."):
                try:
                    result = client.train(API_URL, max_iter=max_iter)
                    st.success("Training request completed.")
                    st.json(result)
                except Exception as exc:
                    st.error(f"Training failed: {exc}")


# --------------------------------------------------
# PREDICT TAB
# --------------------------------------------------

with predict_tab:

    st.markdown('<div class="section-title">Transfer Fee Prediction</div>',
                unsafe_allow_html=True)

    st.markdown(
        "Enter transfer details to estimate the transfer fee."
    )

    with st.container(border=True):

        st.markdown("#### Transfer Information")

        col1, col2 = st.columns(2)

        with col1:
            value = st.number_input(
                "Market Value (€)",
                min_value=1.0,
                value=20_000_000.0,
                step=1_000_000.0,
                format="%.0f",
            )

            from_club = st.number_input(
                "Selling Club ID",
                min_value=1,
                value=418,
            )

        with col2:
            to_club = st.number_input(
                "Buying Club ID",
                min_value=1,
                value=281,
            )

            date = st.date_input("Transfer Date")

        if st.button("⚽ Predict Transfer Fee", key="predict_fee"):
            sample = {
                "market_value_in_eur": value,
                "from_club_id": int(from_club),
                "to_club_id": int(to_club),
                "transfer_date": date.isoformat(),
            }

            with st.spinner("Generating prediction..."):
                try:
                    result = client.predict(API_URL, [sample])
                    st.success("Prediction completed.")
                    st.markdown("#### Prediction Result")
                    st.json(result)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    st.markdown('<div class="section-title">Demo Traffic Generation</div>',
                unsafe_allow_html=True)

    st.markdown(
        "Generate normal or drifted requests to test model monitoring."
    )

    with st.container(border=True):

        n = st.slider(
            "Number of demo requests",
            min_value=30,
            max_value=300,
            value=100,
        )

        col_a, col_b = st.columns(2)

        if col_a.button("🟢 Send Normal Traffic", use_container_width=True):
            with st.spinner("Sending normal traffic..."):
                try:
                    data = load_processed(get_settings().processed_data_path)
                    requests = client.make_demo_requests(
                        data, n, drifted=False
                    )
                    result = client.predict(API_URL, requests)
                    st.success("Normal traffic sent successfully.")
                    st.json(result)
                except Exception as exc:
                    st.error(f"Request failed: {exc}")

        if col_b.button("🟠 Send Drifted Traffic", use_container_width=True):
            with st.spinner("Sending drifted traffic..."):
                try:
                    data = load_processed(get_settings().processed_data_path)
                    requests = client.make_demo_requests(
                        data, n, drifted=True
                    )
                    result = client.predict(API_URL, requests)
                    st.success("Drifted traffic sent successfully.")
                    st.json(result)
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


# --------------------------------------------------
# DRIFT TAB
# --------------------------------------------------

with drift_tab:

    st.markdown('<div class="section-title">Data Drift Monitoring</div>',
                unsafe_allow_html=True)

    st.markdown(
        "Evaluate incoming prediction data against the reference dataset "
        "using Evidently."
    )

    with st.container(border=True):

        st.markdown("#### Monitoring Configuration")

        st.markdown(
            """
            <div class="info-card">
                <div class="info-label">Monitoring Tool</div>
                <div class="info-value">Evidently AI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔍 Run Drift Analysis", key="run_drift"):
            with st.spinner("Analyzing data drift..."):
                try:
                    summary = client.drift(API_URL)

                    st.markdown("#### Analysis Summary")

                    if summary["enough_data"]:
                        st.success("Enough data available for drift analysis.")
                        st.json(summary)

                        st.markdown("#### Evidently Drift Report")

                        report_html = client.drift_report_html(API_URL)
                        components.html(
                            report_html,
                            height=900,
                            scrolling=True,
                        )
                    else:
                        st.warning(
                            "Not enough logged requests yet. "
                            "Send traffic from the Prediction tab first."
                        )
                        st.json(summary)

                except Exception as exc:
                    st.error(f"Drift analysis failed: {exc}")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        TRANSFERLAB • FOOTBALL DATA SCIENCE & MLOPS<br>
        Powered by Python, Streamlit, FastAPI, MLflow and Evidently
    </div>
    """,
    unsafe_allow_html=True,
)
