"""Small HTTP client for the API, used by Streamlit, Airflow-style scripts and bootstrap."""
import argparse
import sys
import time
from typing import Any

import pandas as pd
import requests

TIMEOUT = 600


def call_api(method: str, base_url: str, path: str, payload: dict[str, Any] | None = None) -> requests.Response:
    """Call the API and raise for HTTP errors."""
    response = requests.request(method, f"{base_url.rstrip('/')}{path}", json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    return response


def train(base_url: str, **overrides: Any) -> dict[str, Any]:
    """Trigger ``POST /train``."""
    result: dict[str, Any] = call_api("POST", base_url, "/train", overrides).json()
    return result


def predict(base_url: str, instances: list[dict[str, Any]]) -> dict[str, Any]:
    """Call ``POST /predict``."""
    result: dict[str, Any] = call_api("POST", base_url, "/predict", {"instances": instances}).json()
    return result


def drift(base_url: str) -> dict[str, Any]:
    """Call ``GET /drift``."""
    result: dict[str, Any] = call_api("GET", base_url, "/drift").json()
    return result


def drift_report_html(base_url: str) -> str:
    """Fetch the Evidently report HTML."""
    return call_api("GET", base_url, "/drift/report").text


def wait_for_api(base_url: str, attempts: int = 60, delay: float = 2.0) -> bool:
    """Poll ``/health`` until the API answers or the attempts run out."""
    for _ in range(attempts):
        try:
            call_api("GET", base_url, "/health")
            return True
        except requests.RequestException:
            time.sleep(delay)
    return False


def make_demo_requests(df: pd.DataFrame, n: int, drifted: bool, seed: int = 0) -> list[dict[str, Any]]:
    """Build demo requests from the dataset; ``drifted`` simulates market value inflation and newer dates."""
    train_end = int(len(df) * 0.8)  # matches the default chronological train/test split
    pool = df.tail(max(n, len(df) // 10)) if drifted else df.head(max(n, train_end))
    sample = pool.sample(n=n, replace=len(pool) < n, random_state=seed)
    factor = 3.0 if drifted else 1.0
    return [
        {
            "market_value_in_eur": float(record["market_value_in_eur"]) * factor,
            "from_club_id": int(record["from_club_id"]),
            "to_club_id": int(record["to_club_id"]),
            "transfer_date": pd.Timestamp(record["transfer_date"]).date().isoformat(),
        }
        for record in sample.to_dict(orient="records")
    ]


def main(argv: list[str] | None = None) -> int:
    """CLI used by the docker-compose bootstrap service: ``python -m src.client bootstrap``."""
    parser = argparse.ArgumentParser(description="API helper")
    parser.add_argument("command", choices=["wait", "bootstrap"])
    parser.add_argument("--url", default="http://api:8000")
    args = parser.parse_args(argv)
    if not wait_for_api(args.url):
        print("API did not become healthy", file=sys.stderr)
        return 1
    if args.command == "bootstrap":
        print(train(args.url))
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry guard only; main() itself is tested
    sys.exit(main())
