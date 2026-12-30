# Heart Disease MLOps — Report

**Name:** Sukrit Sarkar  
**BITS ID:** 2025AB05235  
**Course:** M.Tech — Semester 3 (MLOps experimental learning)  
**Institution:** BITS Pilani  
**Date:** December 2026  
**Repository:** https://github.com/hisukrit/heart-disease-mlops  

I keep a lab copy under the semester BITS folder as well; day-to-day work and CI use this GitHub repository.

---

## Abstract

This report describes a heart-disease classifier on the UCI Cleveland set (303 rows, 13 features): scripted download and cleaning, EDA in a notebook, and two scikit-learn pipelines (logistic regression and random forest). MLflow stores the runs; after **GridSearchCV**, **logistic regression** wins on cross-validation ROC-AUC (**0.903** vs **0.902** for random forest on the lab run of 30 Dec 2026) and is saved with joblib. GitHub Actions runs pytest and training; FastAPI serves the model from Docker. On the BITS lab VM I trained, ran the monitoring stack (`docker compose`), and deployed the same image with **Minikube** (`minikube start --driver=docker`, `minikube kubectl --`) using manifests in `k8s/`, then checked `/health` and `/predict` via port-forward.

---

## 1. Introduction

The UCI Cleveland heart-disease file is a small tabular benchmark: thirteen clinical inputs and a severity label that I collapsed to yes/no disease. The work goes beyond a single notebook—data and training are scripted, experiments sit in MLflow, the model ships in a container, and logs plus Prometheus/Grafana cover runtime behaviour.

End to end the repo has: download/clean scripts and `heart_clean.csv`; two model families compared with cross-validation; MLflow metrics and ROC plots; ruff + pytest in Actions; FastAPI with `/health` and `/predict`; a Docker image; Kubernetes manifests for a local cluster (Deployment + NodePort; I did not turn on Ingress); and a Compose file for API + Prometheus + Grafana.

The repository stays flat—one service, one image—because that is what I actually ran on the lab and on my laptop.

---

## 2. Environment and Project Setup

### 2.1 Technology stack

| Layer | Technology | Version (pinned) |
|--------|------------|------------------|
| Language | Python | 3.11 (CI); 3.9+ locally |
| Data | pandas, numpy | 2.2.3 / 1.26.4 |
| ML | scikit-learn | 1.5.2 |
| Tracking | MLflow | 2.18.0 |
| API | FastAPI, uvicorn | 0.115.6 / 0.32.1 |
| Metrics | prometheus-client | 0.21.1 |
| Quality | pytest, ruff | 8.3.4 / 0.8.4 |
| Containers | Docker, Docker Compose | — |
| Orchestration | Kubernetes (local) | Minikube / kind / Docker Desktop |

### 2.2 Repository layout

The public repository `heart-disease-mlops` organizes code by concern:

| Path | Purpose |
|------|---------|
| `scripts/download_data.py` | CLI entry to fetch and clean data |
| `src/data_processing.py` | Load, impute, target derivation, train/test split |
| `src/constants.py` | Feature names, URLs, column groups |
| `src/features.py` | `ColumnTransformer` + logistic regression / random forest pipelines |
| `src/train.py` | Cross-validation, MLflow logging, model selection, `joblib` export |
| `src/inference.py` | Load pipeline and run prediction helpers |
| `api/main.py` | FastAPI application |
| `api/monitoring.py` | Logging middleware, Prometheus counters/histograms |
| `tests/` | Pytest suites for data, models, API, metrics |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |
| `.github/workflows/ci.yml` | Continuous integration pipeline |
| `Dockerfile` | API container image |
| `docker-compose.monitoring.yml` | API + Prometheus + Grafana stack |
| `monitoring/` | Prometheus scrape config and Grafana provisioning |
| `k8s/` | Kubernetes Deployment, Service, Ingress (local deployment) |

### 2.3 Setup on a fresh clone

Developers create a virtual environment, install dependencies, train, then serve:

```bash
git clone https://github.com/hisukrit/heart-disease-mlops.git
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m src.train
```

The trained pipeline is written to `models/heart_pipeline.joblib`. Metadata describing the model selection decision is stored in `models/model_metadata.json`.

**Where I ran things:** Training, `docker compose` monitoring, and Kubernetes on the **BITS Linux lab VM** (Rocky/RHEL: `/bin/docker`, `/bin/minikube`; no `kubectl` on `PATH`—I used `minikube kubectl --`). See `k8s/README.md`. After `minikube start --driver=docker`, the pod reached **Running**; Fig. 5 is `minikube kubectl -- get pods,svc`. API checks used `minikube kubectl -- port-forward svc/heart-disease-api 8080:8080` and the same curls as §9.1 (Service nodePort **30080**).

---

## 3. Data Acquisition and Preprocessing

### 3.1 Data source

The Cleveland processed heart disease file is retrieved from the UCI Machine Learning Repository URL configured in `src/constants.py`:

`https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`

The raw file uses comma-separated values with `?` denoting missing entries. After download, the raw copy is stored under `data/raw/processed.cleveland.data`; the cleaned CSV is written to `data/processed/heart_clean.csv`.

### 3.2 Features and target

Thirteen input features are used for modeling:

- **Demographic / clinical:** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting blood pressure), `chol` (serum cholesterol), `fbs` (fasting blood sugar > 120 mg/dl), `restecg` (resting ECG results), `thalach` (maximum heart rate achieved), `exang` (exercise induced angina), `oldpeak` (ST depression), `slope` (slope of peak exercise ST segment), `ca` (number of major vessels colored by fluoroscopy), `thal` (thalassemia).

The original Cleveland label column `num` indicates disease severity (0–4). For binary classification, the cleaning step defines:

- **Target = 0** for `num == 0` (no disease)
- **Target = 1** for `num > 0` (disease present)

This definition matches common practice for the Cleveland subset and is implemented in `clean_heart_data()`.

### 3.3 Missing value handling

The raw UCI file marks missing entries with `?` (six missing cells in my download). I impute before modeling:

- **Categorical columns** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`): mode imputation.
- **Numeric columns** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): median imputation.

All feature columns are cast to float for sklearn; the target stays integer `{0, 1}`.

### 3.4 Train/test split

`train_test_split_data()` performs a **stratified** 80/20 split with `random_state=42`, preserving class proportions in both partitions. This split is used for hold-out evaluation after cross-validation on the training fold.

---

## 4. Exploratory Data Analysis

EDA is in `notebooks/01_eda.ipynb`. Cleaned rows match `build_clean_dataset()`; missing-value cells use the raw Cleveland file before imputation.

### 4.1 Dataset scale

The Cleveland subset contains **303 patient records** after loading and cleaning. This small sample size implies that performance estimates have non-trivial variance; cross-validation is therefore preferred over a single train/test split for model comparison.

### 4.2 Class balance

After cleaning, target counts are **164** (no disease, ~54%) and **139** (disease, ~46%). The notebook bar chart uses labels “No disease” and “Disease”. The imbalance is mild but real enough that I used `class_weight="balanced"` on both classifiers instead of tuning a decision threshold by hand.

### 4.3 Missing values

The raw UCI file uses `?` for unknown entries. The notebook loads `processed.cleveland.data` with `na_values="?"` and prints **per-column missing counts** (six cells total in my download, mostly on `ca` and `thal`). After imputation in `clean_heart_data()`, the modeling frame has zero missing values in features.

### 4.4 Univariate and correlation structure

Histograms cover `age`, `trestbps`, `chol`, `thalach`, and `oldpeak`; a heatmap ties numeric features to the target. I did not over-read causality in the notebook and left detailed coefficients to the fitted model.

### 4.5 Feature relationships

Boxplots in the notebook compare **`thalach`**, **`oldpeak`**, and **`age`** by disease class (Fig. 1.2). Disease cases tend toward lower max heart rate and higher ST depression, consistent with the correlation heatmap.

### 4.6 What changed in training after EDA

I stratified the train/test split, set `class_weight="balanced"` on both classifiers, one-hot encoded categoricals in the shared pipeline, compared logistic regression against random forest on the same preprocessors, and picked the winner on **mean CV ROC-AUC**.

Together, Figs 1.1–1.2 and the notebook heatmap support Appendix A, Fig. 1.

---

## 5. Model Development

### 5.1 Preprocessing and pipeline design

All models share a single sklearn `Pipeline` structure defined in `src/features.py`:

1. **Preprocessor (`ColumnTransformer`)**
   - Numeric branch: `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - Categorical branch: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

2. **Classifier** — either `LogisticRegression` or `RandomForestClassifier`.

Preprocessing is fit inside each CV fold and again on the full training split for hold-out scoring, so nothing from the test rows leaks in.

### 5.2 Candidate algorithms

| Model | Key hyperparameters | Rationale |
|--------|---------------------|-----------|
| **Logistic regression** | `C`, `max_iter=1000`, `class_weight="balanced"` | Interpretable linear baseline; strong on small tabular data |
| **Random forest** | `max_depth`, `n_estimators`, `min_samples_leaf=2`, `class_weight="balanced"` | Non-linear interactions; second baseline |

**Hyperparameter tuning:** `src/train.py` runs **GridSearchCV** on the training split before hold-out evaluation (ROC-AUC as the search score). Logistic regression searches **`C`**; random forest searches **`max_depth`** and **`n_estimators`**. Best values are logged in MLflow as `best_*` parameters. CI uses a smaller grid when `CI=true`.

### 5.3 Cross-validation and metrics

`src/train.py` evaluates each candidate with **stratified k-fold cross-validation** on the training portion:

- **k = 5** folds in local training
- **k = 3** folds with `CI=true` (faster CI runs)

Scoring metrics per fold: accuracy, precision, recall, **F1**, and **ROC-AUC**. Mean and standard deviation across folds are logged to MLflow.

After tuning and CV, the pipeline is refit on the full training set and evaluated on the **hold-out test set** (20%). Hold-out metrics include **`holdout_f1`** plus accuracy, precision, recall, and ROC-AUC. MLflow artifacts under **`plots/`**: **ROC curve** and **confusion matrix** PNGs per model.

### 5.4 Model selection results

MLflow experiment **heart-disease-classification** (Fig. 2.1), random forest hold-out ROC and confusion matrix (Fig. 2.2), and logistic regression hold-out ROC and confusion matrix (Fig. 2.3). Subfigures 2.1–2.3 correspond to Fig. 2 in Appendix A.

Selection criterion: maximize **mean CV ROC-AUC**. Results are recorded in `models/model_metadata.json`:

| Candidate | CV ROC-AUC (mean) |
|-----------|-------------------|
| **logistic_regression** | **0.903** (selected; `best_C=0.1`) |
| random_forest | 0.902 (`best_max_depth=10`, `n_estimators=200`) |

The margin on CV ROC-AUC is **0.001**. The tuned **logistic regression** pipeline is saved to `models/heart_pipeline.joblib` for Docker and Kubernetes.

On the same hold-out split (MLflow compare view): logistic **ROC-AUC 0.965**, **F1 0.881**; random forest **ROC-AUC 0.953**, **F1 0.900**. **Selection uses mean CV ROC-AUC**, not hold-out metrics.

The winner is saved with **joblib** to `models/heart_pipeline.joblib` and copied into the Docker image.

### 5.5 Inference interface

`src/inference.py` loads the joblib pipeline (path from `MODEL_PATH` environment variable or default). The `predict()` function accepts a dictionary of feature names to values, returns prediction label, confidence, and positive-class probability for API responses.

---

## 6. MLflow Experiment Tracking

### 6.1 Experiment organization

- **Experiment name:** `heart-disease-classification`
- **One MLflow run per candidate model** (`logistic_regression`, `random_forest`)

### 6.2 Logged content per run

| Category | Items |
|----------|--------|
| Parameters | `cv_folds`, `random_state` |
| Tags | `model_type` |
| Metrics | `cv_*_mean/std` for accuracy, precision, recall, **f1**, roc_auc; holdout_* including **holdout_f1** |
| Artifacts | ROC + **confusion matrix** PNGs; sklearn model (pickle via `_log_sklearn_model`) |

### 6.3 Tracking backends

- **Lab / local training:** `./mlruns` with `MLFLOW_ALLOW_FILE_STORE=true` (MLflow 3 on the lab refused the file store until this flag was set).
- **GitHub Actions:** SQLite `mlflow.db` via `MLFLOW_TRACKING_URI` so CI does not depend on the lab file-store settings.

On the lab I hit two practical issues: (1) SQLite tracking failed with a SQLAlchemy version error in my `.venv`, so I stayed on `./mlruns`; (2) the MLflow UI errored on `http://0.0.0.0:5000`—**127.0.0.1** worked. MLflow 3 needs `serialization_format="pickle"` for sklearn models (skops “untrusted type” error with the default).

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri ./mlruns
```

### 6.4 Experiment results in MLflow

In the MLflow UI (Fig. 2) experiment **heart-disease-classification** has two tuned runs. The compare-metrics view on the lab VM shows logistic regression ahead on **cv_roc_auc_mean (0.903 vs 0.902)**, **cv_f1_mean (0.813 vs 0.786)**, and **holdout_roc_auc (0.965 vs 0.953)**. ROC and confusion-matrix PNGs for each run are under **Artifacts → plots** in the MLflow UI.

---

## 7. System Architecture

Data flow from download through monitoring (Figure — end-to-end architecture: data, CI/CD, serving, observability):

The diagram groups the system into **data and training**, **CI/CD**, **serving** (Docker and Kubernetes), and **observability** (logs, Prometheus, Grafana).

```mermaid
flowchart TB
  subgraph data_plane [Data and training]
    UCI[UCI Cleveland raw file]
    DL[download_data / build_clean_dataset]
    CSV[heart_clean.csv]
    TR[src.train]
    MLF[MLflow tracking]
    ART[heart_pipeline.joblib]
    UCI --> DL --> CSV --> TR
    TR --> MLF
    TR --> ART
  end

  subgraph cicd_plane [CI/CD]
    GH[GitHub push/PR]
    CI[GitHub Actions CI]
    GH --> CI
    CI --> Lint[Ruff]
    CI --> Test[Pytest]
    CI --> TrainCI[Download + train]
    TrainCI --> MLF
  end

  subgraph serve_plane [Serving]
    IMG[Docker image heart-disease-api]
    API[FastAPI uvicorn :8080]
    K8s[Kubernetes Deployment / Service]
    ART --> IMG --> API
    IMG --> K8s
  end

  subgraph obs_plane [Observability]
    LOG[Structured logs heart_api.access]
    MET["/metrics Prometheus"]
    PROM[Prometheus :9090]
    GRAF[Grafana :3000]
    API --> LOG
    API --> MET --> PROM --> GRAF
  end
```

**Request path at inference time:** Client HTTP → FastAPI middleware (logging + metrics) → `predict()` → sklearn pipeline → JSON response with `prediction`, `confidence`, `risk_probability`.

---

## 8. Testing and Continuous Integration

### 8.1 Automated tests

The test suite (`tests/`) includes **10 test functions** across three modules:

| Module | Coverage |
|--------|----------|
| `test_data_processing.py` | Binary target derivation, missing `?` handling, real file integration |
| `test_model.py` | Pipeline fit/predict, inference API shape, saved-model test (skipped without artifact) |
| `test_monitoring.py` | `/metrics` exposition, prediction counter increments |

Tests use small synthetic frames or skip without `models/heart_pipeline.joblib`, keeping CI deterministic after the training step.

### 8.2 Linting

`ruff check src api tests scripts` enforces style and import hygiene (rules E, F, I, W; line length 100 per `pyproject.toml`).

### 8.3 GitHub Actions workflow

File: `.github/workflows/ci.yml`

**Triggers:** push to `main`/`master`, pull requests.

**Job `build-test-train` (ubuntu-latest, Python 3.11):**

1. Checkout repository
2. Install `requirements.txt` (pip cache enabled)
3. Ruff lint
4. Pytest with short tracebacks
5. Download data and run `python -m src.train` with `CI=true` and SQLite MLflow URI
6. `docker build` the API image and smoke-test `/health` and `/predict` in a container
7. Upload artifact `ml-pipeline-artifacts` (`models/`, `mlflow.db`, `mlruns/`, processed CSV)

CI runs: https://github.com/hisukrit/heart-disease-mlops/actions  

A recent Actions run on `main` passes ruff, pytest, and the train job (Fig. 3).

---

## 9. Deployment

### 9.1 FastAPI service

The API (`api/main.py`) exposes:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness: `{"status":"ok"}` |
| `/schema` | GET | List of required feature names |
| `/predict` | POST | JSON body `{"features":{...}}` → prediction response |
| `/metrics` | GET | Prometheus text format |

The application loads the model once at startup via FastAPI lifespan and returns HTTP 503 without a loaded model.

**Sample predict request:**

```bash
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,
       "fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,
       "slope":2,"ca":0,"thal":3}}'
```

### 9.2 Docker

The `Dockerfile` uses `python:3.11-slim`, installs requirements, copies `src/`, `api/`, and the trained model files, and starts uvicorn on port 8080.

```bash
docker build -t heart-disease-api:latest .
docker run --rm -p 8080:8080 heart-disease-api:latest
```

The lab VM had port **8080** busy; I used `-p 8082:8080` on the host.

Fig. 4 has the image build and sample `curl` responses for `/health` and `/predict`.

When I used the **docker compose** monitoring stack, the API stayed on host **8080** and **8082** was reserved for Grafana (§10.3); the **8082** host map above applies only to a **standalone** `docker run`, not to Compose.

### 9.3 Kubernetes

On the lab I used Minikube with the Docker driver; Docker Desktop K8s works the same way with plain `kubectl`. Manifests live in `k8s/`:

| Manifest | Role |
|----------|------|
| `deployment.yaml` | 1× replica, image `heart-disease-api:latest`, liveness/readiness on `/health` |
| `service.yaml` | `NodePort` — service port 8080, nodePort **30080** |
| `ingress.yaml` | Ingress routing (not applied; local access via port-forward / NodePort) |

Deploy sequence (`k8s/README.md` has the full commands; on the lab replace `kubectl` with `minikube kubectl --`):

1. `minikube start --driver=docker`, `minikube update-context`, then `minikube kubectl -- get nodes` until **Ready** (apply before the API is up gives *connection refused* on `192.168.49.2:8443`; `minikube stop` + start fixes a stale cluster)
2. `python -m src.train` then `docker build -t heart-disease-api:latest .`
3. `minikube image load heart-disease-api:latest` (lab) or build inside Docker Desktop’s Kubernetes daemon
4. `kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml` (lab: `minikube kubectl -- apply …`)
5. `kubectl get pods,svc` — pod **Running**, service **heart-disease-api** (Fig. 5)
6. `kubectl port-forward svc/heart-disease-api 8080:8080`, then the same `/health` and `/predict` curls as §9.1 (lab: `minikube kubectl -- port-forward …`)

On the lab, use **`minikube kubectl --`** wherever these steps say **`kubectl`**.

Everything stays on the local cluster—no cloud load balancer.

---

## 10. Monitoring and Logging

### 10.1 Structured logging

Two loggers support operations:

1. **`heart_api.access`** (`RequestLoggingMiddleware`) — logs every HTTP request except `/metrics`: method, route template, status code, latency in milliseconds.
2. **`heart_api`** — on `/predict`, logs outcome (`prediction`, `confidence`) or validation failures (`status=422`).

View logs from the Compose stack:

```bash
docker compose -f docker-compose.monitoring.yml logs --tail=50 api
```

### 10.2 Prometheus metrics

`prometheus-client` instruments:

| Metric | Type | Labels |
|--------|------|--------|
| `http_requests_total` | Counter | method, endpoint, status |
| `http_request_duration_seconds` | Histogram | method, endpoint |
| `heart_predictions_total` | Counter | prediction |

Prometheus configuration (`monitoring/prometheus.yml`) scrapes `http://api:8080/metrics` every 15 seconds on the internal Docker network.

### 10.3 Grafana and host ports

Compose defaults: Grafana **3000**, Prometheus **9090**, API **8080**. On the lab I could not use the same host port for every service, so I copied `env.example` to `.env` with **`GRAFANA_PORT=8082`** and **`PROMETHEUS_PORT=9092`**. Inside the Docker network nothing changes—Prometheus still scrapes `api:8080`.

Grafana login: `admin` / `admin`. Dashboard **Heart Disease API** is auto-loaded from `monitoring/grafana/provisioning/dashboards/json/heart_api.json`.

After a short curl loop, one full-browser screenshot of the **Heart Disease API** dashboard is enough for Fig. 7—I did not attach multiple Grafana views.

### 10.4 Load script

`scripts/verify_monitoring.sh` compares metrics on the host API port with metrics scraped inside the Prometheus container, and confirms Grafana can reach Prometheus.

To populate metrics panels I used a short load loop (lab `.env`: API on **8080**, Grafana **8082**, Prometheus **9092**):

```bash
for i in $(seq 1 30); do
  curl -s -o /dev/null http://localhost:8080/health
  curl -s -o /dev/null -X POST http://localhost:8080/predict \
    -H "Content-Type: application/json" \
    -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,
         "fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,
         "slope":2,"ca":0,"thal":3}}'
done
```

Fig. 6 is Prometheus **Targets** (**UP** for `heart-disease-api`). Fig. 7 is a single Grafana dashboard capture. Fig. 8 is `docker compose logs api` only (no second Grafana screenshot).

---

## 11. Lab challenges and solutions

**MLflow 3 on the lab** — File store needed `MLFLOW_ALLOW_FILE_STORE`; SQLite needed a matching SQLAlchemy build. I standardized on `./mlruns` for training and documented the UI URL as `127.0.0.1`, not `0.0.0.0`.

**Kubernetes on the lab** — No `kubectl` on `PATH`; I used `minikube kubectl --` after `minikube start --driver=docker`. Early `get pods` hit *no server found for cluster "minikube"* or *connection refused* on `192.168.49.2:8443` until the apiserver was up; `minikube stop`, `minikube start`, `minikube update-context`, then `get nodes` **Ready**, then `apply`.

**Port mapping** — On the lab, Grafana used host **8082** and Prometheus **9092** via `.env` while the API stayed on **8080**; a standalone `docker run` sometimes mapped container 8080 to another busy host port. Compose `.env` files avoid editing YAML for each machine.

---

## 12. Conclusion

From raw UCI file to logged experiments, green CI, containerised API, local Kubernetes, and Grafana—the path is in this repo. **Logistic regression** selected at **CV ROC-AUC 0.903** (`models/model_metadata.json`) is serialized in `models/heart_pipeline.joblib` and loaded by the Docker and Kubernetes images. Next step for me would be a small persistent MLflow server on the lab, not more models on 303 rows.

Repository: https://github.com/hisukrit/heart-disease-mlops  

---

## References

1. UCI Machine Learning Repository — Heart Disease Dataset.  
   https://archive.ics.uci.edu/dataset/45/heart+disease  
2. MLflow Documentation — https://mlflow.org/docs/latest/  
3. FastAPI Documentation — https://fastapi.tiangolo.com/  
4. Prometheus — https://prometheus.io/docs/  
5. Grafana — https://grafana.com/docs/  

---

## Appendix A — Figure captions

Files live under `screenshots/` in the repository.

| Fig. | Caption | File |
|------|---------|------|
| 1 | EDA (notebook): **1.1** class balance, **1.2** feature relationships | `fig01-eda_1.png`, `fig01-eda_2.png` |
| 2 | MLflow: **2.1** runs, **2.2** RF plots (compare), **2.3** logistic plots (selected) | `fig02-mlflow_1.png`, `fig02-mlflow_random_forest_ROC.png`, `fig02-mlflow_logistic_regression_ROC.png` |
| 3 | GitHub Actions on `main` | `fig03-github-actions.png` |
| 4 | Docker / API curls | `fig04-docker-curl.png` |
| 5 | Kubernetes pods and service | `fig05-kubectl-pods-svc.png` |
| 6 | Prometheus target **UP** | `fig06-prometheus-targets.png` |
| 7 | Grafana **Heart Disease API** dashboard | `fig07-grafana-dashboard.png` |
| 8 | API container logs | `fig08-api-logs.png` |

## Appendix B — `model_metadata.json`

```json
{
  "selected_model": "logistic_regression",
  "cv_roc_auc_mean": 0.903,
  "candidates": [
    {"model": "logistic_regression", "cv_roc_auc_mean": 0.903},
    {"model": "random_forest", "cv_roc_auc_mean": 0.902}
  ]
}
```

*(Rounded from MLflow compare on the lab; full precision appears in `mlruns/`.)*
