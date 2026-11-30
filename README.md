# Football transfer fee prediction: MLOps semester project
![CI](https://github.com/Lou-zabedy/transfer-fee-mlops/actions/workflows/ci.yml/badge.svg)
**Author:** Louay Ben Lalahom (URRNVN) | **Date:** 2026-11-30
Predicts the fee (EUR) of a **paid** football transfer from the player's market value, the two clubs and the
transfer date. **Model quality is not the goal of this project**; the goal is a reproducible MLOps system that
tracks experiments, serves a model over REST, logs every request and **automatically guards the model against
degradation** (champion/challenger promotion and Evidently drift detection).

## Quick start

```bash
docker compose up --build
```

| Service | URL | Purpose |
|---|---|---|
| REST API (Swagger) | http://localhost:8000/docs | `/train`, `/predict`, `/drift`, `/drift/report` |
| MLflow | http://localhost:5000 | experiments, artifacts, model registry |
| Streamlit | http://localhost:8501 | train / predict / Evidently drift report |
| Airflow | http://localhost:8080 (admin / admin) | daily drift check and retraining DAG |

A one-shot `bootstrap` container trains the first model, so `/predict` works as soon as the stack is up.

## Dataset

`transfers.csv` (Transfermarkt-style, 175,165 rows). `src/data.py` produces the processed dataset
(`data/processed/transfers_processed.csv`, 16,286 rows):

- keep only transfers with `transfer_fee > 0` (about 90% of rows are free/loan/unknown) and a known market value,
- drop transfers dated after 2026-06-30 (the raw file contains contract-end placeholders up to 2030),
- drop duplicates, parse dates, sort chronologically.

The raw file is versioned with DVC (see below), the processed file is committed.

## Architecture

```
 transfers.csv --DVC--> src/data.py --> processed csv
                                           |
 POST /train --> src/training.py --> MLflow run (params, metrics, reference data, model)
                       |                      |
                       |                      +--> Model Registry --> alias "champion"
                       +--> promote only if better than the current champion (same test set)
 POST /predict --> src/prediction.py --> champion model
                       +--> data/logs/predictions.csv   (request + prediction log)
                       +--> MLflow run in "transfer-fee-predict" (request/response JSON artifact)
 GET /drift --> src/monitoring.py: Evidently (reference = training data, current = logged requests)
 Airflow DAG: /drift -> if drift detected -> /train      Streamlit: thin UI over the API
```

All business logic is in `src/`. `dashboard/app.py` (Streamlit) and `dags/drift_retrain.py` (Airflow) are thin
layers that only call the API.

### How the metrics are protected automatically

1. **Champion/challenger gate:** every `/train` registers a new model version, but the `champion` alias moves
   only if the new model is not worse than the current champion **evaluated on the same test set**.
   A degraded retrain is therefore never served.
2. **Drift detection:** `/drift` compares logged live requests with the training reference using Evidently and
   flags drift when at least `DRIFT_THRESHOLD` (default 50%) of the monitored columns drifted
   (market value, season, month). Fewer than `MIN_DRIFT_ROWS` (30) logged rows -> no verdict.
3. **Scheduled retraining:** the Airflow DAG runs the drift check daily and retrains when drift is detected.

### Model

`HistGradientBoostingRegressor` on `log1p(fee)`. Features: `log1p(market value)`, season start year, month,
and the from/to club ids (target-encoded, unseen clubs fall back to the global mean). The train/test split is
chronological (newest 20% = test) to mimic production. Reference result on the real data: RMSE(log) 0.82,
R² 0.74.

## API example

```bash
curl -X POST localhost:8000/train -H 'content-type: application/json' -d '{"max_iter": 200}'
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d \
 '{"instances":[{"market_value_in_eur":25000000,"from_club_id":418,"to_club_id":281,"transfer_date":"2025-07-15"}]}'
```

## Development

```bash
python -m venv venv && source venv/bin/activate
# Windows PowerShell: python -m venv venv; venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pre-commit install --hook-type pre-commit --hook-type pre-push

python -m src.data                      # raw -> processed
coverage run -m pytest && coverage report   # tests + coverage (fails under 95%)
flake8 src tests dashboard dags         # PEP8, max line length 120
pyright                                 # strict mode, src/ only
```

| Check | Result |
|---|---|
| Tests | 40 passed |
| Coverage (`src` and `tests`, branch) | 100% (gate: 95%) |
| Flake8 | 0 errors |
| Pyright strict (`src`) | 0 errors |

Automation: `pre-commit` runs flake8 and pyright on commit and tests + coverage on push.
GitHub Actions (`.github/workflows/ci.yml`) runs flake8, pyright, tests with the 95% coverage gate and the
Docker image build on every push and pull request.

### Data versioning (DVC)


```bash
dvc pull                             # Restore the dataset
dvc init
dvc add data/raw/transfers.csv      # commit data/raw/transfers.csv.dvc
dvc remote add -d storage <remote>  # e.g. a Google Drive or S3 remote
dvc push
```

## Design decisions and known limitations

- **cloudpickle model format:** MLflow 3 defaults to `skops`, which rejects HistGradientBoosting trees and the
  custom feature function as "untrusted types". The service only loads models it produced itself, so
  `serialization_format=cloudpickle` is used (justified in `src/training.py`).
- **pandas < 3:** Evidently 0.7 does not import with pandas 3, so pandas is pinned to 2.3.3.
- **Retraining uses the same dataset file.** In this project the data does not change on its own, so a
  drift-triggered retrain mainly demonstrates the mechanism. In production the DAG would first pull a new DVC
  data version; logged requests have no ground-truth fees, so they cannot be used as training labels.
- **Reference data** is the training split of the current champion and is only replaced when a new model is
  promoted.
- Model quality was deliberately not optimised (out of scope of the assignment).

## Screenshots

Stored in `docs/screenshots/` (see the checklist in `docs/COMMIT_PLAN.md`).
![MLflow](docs/screenshots/mlflow.png)
![REST API](docs/screenshots/api.png)
![Docker](docs/screenshots/docker.png)
![Streamlit with Evidently report](docs/screenshots/streamlit1.png)
![Airflow](docs/screenshots/airflow.png)
![CI](docs/screenshots/CIgreen.png)


## Troubleshooting (Windows)

- `source` and `&&` do not work in PowerShell: use `venv\Scripts\Activate.ps1` and run commands one per line.
- Tests reading files fail with a cp1252 `UnicodeDecodeError`: always pass `encoding="utf-8"` when reading text files.
- `docker` not recognized in VS Code: restart VS Code after installing Docker Desktop so it picks up the new PATH.
- `no such host` while pulling images: this is a DNS problem; retry, change network, or set `"dns": ["8.8.8.8", "1.1.1.1"]` in Docker Desktop's Docker Engine settings.
- The pre-push hook runs the full test suite (about 90 seconds); do not interrupt it.

## Known limitations (accepted technical debt)

- The DVC remote is a local folder, so the raw dataset cannot be pulled by others; the processed dataset is committed instead.
- One fix commit (pre-push hook for Windows) was committed directly to `main` instead of through a branch.
- Drift-triggered retraining reuses the same data file; a production setup would first pull a new DVC data version.

## Use of AI

An AI assistant (Claude) was used to explore the dataset, propose the task and architecture, and to draft the
code, tests, Docker/CI configuration and this README. All generated code was run, tested, reviewed and
adapted by me and even there is something correct by me; the quality gates above (tests, coverage, flake8, pyright) were verified by executing them.
