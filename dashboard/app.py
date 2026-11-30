"""Thin Streamlit UI: all logic lives in ``src`` and in the REST API."""
import os

import streamlit as st
import streamlit.components.v1 as components

from src import client
from src.config import get_settings
from src.data import load_processed

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Transfer fee MLOps", layout="wide")
st.title("Transfer fee model: monitoring dashboard")

train_tab, predict_tab, drift_tab = st.tabs(["Train", "Predict", "Drift (Evidently)"])

with train_tab:
    max_iter = st.slider("max_iter", 10, 500, 200)
    if st.button("Train model"):
        st.json(client.train(API_URL, max_iter=max_iter))

with predict_tab:
    value = st.number_input("Market value (EUR)", min_value=1.0, value=20_000_000.0)
    from_club = st.number_input("From club id", min_value=1, value=418)
    to_club = st.number_input("To club id", min_value=1, value=281)
    date = st.date_input("Transfer date")
    if st.button("Predict fee"):
        sample = {
            "market_value_in_eur": value,
            "from_club_id": int(from_club),
            "to_club_id": int(to_club),
            "transfer_date": date.isoformat(),
        }
        st.json(client.predict(API_URL, [sample]))
    st.divider()
    n = st.slider("Demo requests", 30, 300, 100)
    col_a, col_b = st.columns(2)
    data = load_processed(get_settings().processed_data_path)
    if col_a.button("Send normal traffic"):
        st.json(client.predict(API_URL, client.make_demo_requests(data, n, drifted=False)))
    if col_b.button("Send drifted traffic (3x market values, newest dates)"):
        st.json(client.predict(API_URL, client.make_demo_requests(data, n, drifted=True)))

with drift_tab:
    if st.button("Run drift check"):
        summary = client.drift(API_URL)
        st.json(summary)
        if summary["enough_data"]:
            components.html(client.drift_report_html(API_URL), height=900, scrolling=True)
        else:
            st.warning("Not enough logged requests yet; send some traffic on the Predict tab.")
