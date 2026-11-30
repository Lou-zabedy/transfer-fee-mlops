"""Airflow DAG: check drift on logged requests and retrain when it is detected.

Deliberately a thin layer: it only calls the REST API (the business logic is in ``src``).
"""
import os
from datetime import datetime

import requests
from airflow.decorators import dag, task

API_URL = os.environ.get("API_URL", "http://api:8000")


@dag(schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False, tags=["mlops"])
def drift_retrain() -> None:
    """Retrain the model if the Evidently drift check fires."""

    @task.short_circuit
    def drift_detected() -> bool:
        response = requests.get(f"{API_URL}/drift", timeout=300)
        response.raise_for_status()
        summary = response.json()
        print(summary)
        return bool(summary["enough_data"] and summary["drift_detected"])

    @task
    def retrain() -> dict:
        response = requests.post(f"{API_URL}/train", json={}, timeout=3600)
        response.raise_for_status()
        return response.json()

    drift_detected() >> retrain()


drift_retrain()
