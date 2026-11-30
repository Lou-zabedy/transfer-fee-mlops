# Commit plan and submission checklist

The assignment requires at least **50 commits** in the agreed format, visible fixes and a clean `main`.
Do **not** squash everything into a few commits. Suggested order (one commit per bullet, more is fine):

1. chore: init repo, .gitignore, README skeleton
2. chore: DVC init and track raw dataset
3. feat(data): cleaning function / test(data): cleaning tests / feat(data): CLI + test
4. feat(features): feature engineering / test(features)
5. feat(modeling): pipeline, time split, evaluation / tests
6. chore: pyproject (coverage, pyright), .flake8
7. feat(registry): MLflow setup, champion alias / test
8. feat(training): MLflow run, artifacts, registration / test
9. feat(training): promotion against champion / test
10. feat(prediction): predict + request log / test
11. feat(prediction): MLflow run with request/response artifact / test
12. feat(monitoring): Evidently drift / tests
13. feat(api): /health /train /predict / tests, then /drift endpoints / tests
14. feat(client): HTTP client + bootstrap / tests
15. feat(dashboard): Streamlit
16. feat(airflow): drift_retrain DAG
17. build: Dockerfile, docker-compose (one commit per service is ideal)
18. ci: pre-commit config, GitHub Actions (quality, docker)
19. docs: README sections, screenshots
20. fix/refactor commits for whatever you change afterwards (mistakes that are visibly fixed are fine)

For extra credit: use feature branches (min. 2) and merge them into `main` with merge commits
(`git merge --no-ff`) so that the branch history is preserved. Commit format: use the format discussed in class.

## Screenshots to take (save under `docs/screenshots/`)

- [ ] MLflow: experiments list, a training run with metrics/artifacts, model registry showing the `champion` alias
- [ ] MLflow: the `transfer-fee-predict` experiment with a request/response artifact
- [ ] REST API in operation: Swagger `/docs` with a successful `/train` and `/predict` response
- [ ] Docker: `docker compose ps` / Docker Desktop with all containers running
- [ ] Streamlit: Drift tab with the Evidently report (send drifted traffic first)
- [ ] Airflow: DAG `drift_retrain` with a run (trigger it manually)
- [ ] Test results: terminal showing `coverage report` (>= 95%) and the Swagger/pytest run

## Submission ZIP (named after your Neptun code)

- processed dataset: `data/processed/transfers_processed.csv`
- one-page PDF: name, Neptun code, date, screenshot location in the repo, remarks, repo link
  (GitHub user to invite: `github@deirf.hu`)
- if the repo is private: the whole project folder including `.git` as a separate ZIP
