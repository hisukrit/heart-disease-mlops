# Figures for the report

Files in this folder support `docs/REPORT.md` and the PDF. **Appendix A** uses the main `fig01`–`fig08` names; the report body also references **subfigures** (1.1, 1.2, 2.1–2.3).

## Report subfigures → files

| Label | What to show | File |
|-------|----------------|------|
| **Fig 1.1** | Notebook — class imbalance | `fig01-eda_1.png` |
| **Fig 1.2** | Notebook — feature relationships vs disease class | `fig01-eda_2.png` |
| **Fig 2.1** | MLflow experiment runs (`heart-disease-classification`) | `fig02-mlflow_1.png` |
| **Fig 2.2** | Random forest — hold-out ROC and confusion matrix (compare run) | `fig02-mlflow_random_forest_ROC.png` |
| **Fig 2.3** | Logistic regression — hold-out ROC and confusion matrix (selected model) | `fig02-mlflow_logistic_regression_ROC.png` |

Subfigures **2.1–2.3** correspond to **Fig. 2** in Appendix A.

## Appendix A (main figures)

| Fig. | Caption | File(s) |
|------|---------|---------|
| 1 | EDA (notebook) | `fig01-eda_1.png`, `fig01-eda_2.png` |
| 2 | MLflow runs + ROC (selected model) | `fig02-mlflow_1.png`, `fig02-mlflow_logistic_regression_ROC.png` (optional compare: `fig02-mlflow_random_forest_ROC.png`) |
| 3 | GitHub Actions on `main` | `fig03-github-actions.png` |
| 4 | Docker / API curls | `fig04-docker-curl.png` |
| 5 | Kubernetes pods and service | `fig05-kubectl-pods-svc.png` |
| 6 | Prometheus target **UP** | `fig06-prometheus-targets.png` |
| 7 | Grafana **Heart Disease API** dashboard | `fig07-grafana-dashboard.png` |
| 8 | API container logs | `fig08-api-logs.png` |

## Optional MLflow exports (not required in PDF)

Separate copies of plots under `plots/` from a lab train (useful for slides or if Fig 2.2/2.3 are split views):

| File | Content |
|------|---------|
| `roc_logistic_regression.png` | Logistic ROC only |
| `roc_random_forest.png` | Random forest ROC only |
| `confusion_logistic_regression.png` | Logistic confusion matrix only |
| `confusion_random_forest.png` | Random forest confusion matrix only |

## Regenerating monitoring shots (Fig 6–8)

```bash
cp env.example .env
# Lab: API_PORT=8080, GRAFANA_PORT=8082, PROMETHEUS_PORT=9092
docker compose -f docker-compose.monitoring.yml up --build
```

1. **`fig06-prometheus-targets.png`** — Prometheus **Targets**, scrape job **UP**.
2. **`fig07-grafana-dashboard.png`** — one full-browser **Heart Disease API** dashboard (no duplicate Grafana tabs).
3. **`fig08-api-logs.png`** — `docker compose -f docker-compose.monitoring.yml logs api` (`heart_api.access` / predict lines).

Sample traffic (API on host **8080**):

```bash
for i in $(seq 1 30); do
  curl -s -o /dev/null http://localhost:8080/health
  curl -s -o /dev/null -X POST http://localhost:8080/predict \
    -H "Content-Type: application/json" \
    -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,"slope":2,"ca":0,"thal":3}}'
done
```

## CI (Fig 3)

After workflow changes (e.g. Docker build step), capture a green run on `main` from  
https://github.com/hisukrit/heart-disease-mlops/actions → save as `fig03-github-actions.png`.