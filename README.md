# Heart Disease MLOps

**Sukrit Sarkar** · BITS ID **2025AB05235** · Semester 3  

Binary classifier for the [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) Cleveland subset: data pipeline, MLflow tracking, GitHub Actions CI, FastAPI + Docker, and Prometheus/Grafana monitoring.

**Repository:** https://github.com/hisukrit/heart-disease-mlops  

Full write-up: [`docs/REPORT.md`](docs/REPORT.md).

## Quick start

```bash
git clone https://github.com/hisukrit/heart-disease-mlops.git
cd heart-disease-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python -m src.train
```

Trained model: `models/heart_pipeline.joblib`.  
MLflow UI (after training):

```bash
export MLFLOW_ALLOW_FILE_STORE=true
mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri ./mlruns
```

Open http://127.0.0.1:5000 (not `0.0.0.0`).

## BITS lab VM

Shared Rocky/RHEL image: Python 3.12, `/bin/docker`, `/bin/minikube`. Use **`docker compose`** (not `docker-compose`). K8s: **`minikube kubectl --`** when `kubectl` is missing—see [`k8s/README.md`](k8s/README.md). Clone:

```bash
git clone https://github.com/hisukrit/heart-disease-mlops.git
cd heart-disease-mlops
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On the lab image, full `requirements.txt` sometimes conflicts with pre-installed packages. Install only what is missing:  
`pip install mlflow fastapi "uvicorn[standard]" prometheus-client joblib httpx pytest`.

## What’s in the repo

| Area | Entry point |
|------|-------------|
| EDA | `notebooks/01_eda.ipynb`, `data/processed/heart_clean.csv` |
| Train + MLflow | `python -m src.train`, `models/`, `./mlruns` |
| CI | `.github/workflows/ci.yml`, [Actions](https://github.com/hisukrit/heart-disease-mlops/actions) |
| API / Docker | `uvicorn api.main:app --host 0.0.0.0 --port 8080`, `Dockerfile` |
| Kubernetes | Lab: `minikube start --driver=docker`, `minikube kubectl -- apply -f k8s/` — [`k8s/README.md`](k8s/README.md) |
| Monitoring | `docker compose -f docker-compose.monitoring.yml up --build` |

## API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8080
# lab alternate port 8082:
# uvicorn api.main:app --host 0.0.0.0 --port 8082
```

```bash
curl -s http://localhost:8080/health
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,"slope":2,"ca":0,"thal":3}}'
```

Docker:

```bash
docker build -t heart-disease-api .
docker run --rm -p 8080:8080 heart-disease-api
```

## Monitoring

Lab host ports (Grafana **8082**, Prometheus **9092**):

```bash
cp env.example .env
# edit: GRAFANA_PORT=8082, PROMETHEUS_PORT=9092, API_PORT=8080
docker compose -f docker-compose.monitoring.yml up --build
```

| Service | Default URL | My lab `.env` |
|---------|-------------|----------------|
| API metrics | http://localhost:8080/metrics | same |
| Prometheus | http://localhost:9090 | http://localhost:9092 |
| Grafana | http://localhost:3000 | http://localhost:8082 (`admin` / `admin`) |

Tests:

```bash
pytest tests/ -v
ruff check src api tests scripts
```

## Project layout

| Path | Role |
|------|------|
| `src/` | Data, features, training, inference |
| `api/` | FastAPI `/health`, `/predict`, `/metrics` |
| `tests/` | Pytest |
| `monitoring/` | Prometheus + Grafana config |
| `k8s/` | Kubernetes manifests |
| `docs/REPORT.md` | Course write-up |