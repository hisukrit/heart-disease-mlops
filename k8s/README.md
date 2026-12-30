# Kubernetes (local cluster)

## BITS lab VM (Rocky/RHEL, Docker + Minikube)

The shared lab image has `/bin/docker` and `/bin/minikube`. `kubectl` and `docker-compose` are often **not** on `PATH`. Use **`docker compose`** (plugin) for Task 8, and prefix K8s commands with **`minikube kubectl --`** (or install `kubectl` into `~/bin`).

Start the cluster first — `minikube kubectl -- get nodes` fails with *no server found for cluster "minikube"* until the control plane is up:

```bash
minikube start --driver=docker
minikube update-context
minikube kubectl -- get nodes    # wait until STATUS Ready
```

Run `apply` only after `get nodes` succeeds (avoids *connection refused* on `192.168.49.2:8443`).

Alias for the session (optional):

```bash
alias kubectl='minikube kubectl --'
```

Deploy uses the same manifests; load the image after `docker build`:

```bash
minikube image load heart-disease-api:latest
minikube kubectl -- apply -f k8s/deployment.yaml -f k8s/service.yaml
minikube kubectl -- get pods,svc
```

Fig 5 in the report is a screenshot of `get pods,svc` with the pod **Running**.

### Lab: `connection refused` on `192.168.49.2:8443`

`kubectl apply` or `get pods` talks to the Minikube API (often `192.168.49.2:8443`). **Connection refused** means the cluster is stopped, still starting, or the kubeconfig is stale.

```bash
minikube status
docker ps | head -3
```

When **apiserver** is not **Running**:

```bash
minikube stop
minikube start --driver=docker
minikube update-context
minikube kubectl -- get nodes
```

Wait until `get nodes` shows **Ready**, then apply again:

```bash
minikube kubectl -- apply -f k8s/deployment.yaml -f k8s/service.yaml
```

Still broken after a clean start:

```bash
minikube delete
minikube start --driver=docker
minikube kubectl -- get nodes
```

Do **not** rely on `--validate=false` for normal use—that skips schema checks and does not fix a dead API server. Last resort logs: `minikube logs`.

---

Requires a trained model before building the image:

```bash
python scripts/download_data.py
python -m src.train
```

## 1. Build the image

From repo root:

```bash
docker build -t heart-disease-api:latest .
```

## 2. Choose a cluster

### Docker Desktop (Mac/Windows)

1. **Settings → Kubernetes → Enable Kubernetes** → Apply.
2. Context: `kubectl config use-context docker-desktop`
3. Image is already on the Docker daemon; `imagePullPolicy: IfNotPresent` in `deployment.yaml` is enough.

### Minikube (lab: `--driver=docker`)

```bash
minikube start --driver=docker
eval $(minikube docker-env)   # optional: build inside Minikube's Docker
docker build -t heart-disease-api:latest .
```

Or load an image built on the host:

```bash
docker build -t heart-disease-api:latest .
minikube image load heart-disease-api:latest
```

With `minikube image load`, set `imagePullPolicy: Never` in `deployment.yaml`.

## 3. (Optional) Push to Docker Hub

```bash
docker login
export DOCKER_USER=your-dockerhub-username
docker tag heart-disease-api:latest "$DOCKER_USER/heart-disease-api:v1"
docker push "$DOCKER_USER/heart-disease-api:v1"
```

Edit `k8s/deployment.yaml`: set `image: your-dockerhub-username/heart-disease-api:v1` and `imagePullPolicy: Always`.

## 4. Deploy

With `kubectl` on `PATH`:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

On the lab (no `kubectl`): use `minikube kubectl --` in place of `kubectl`.

```bash
# Ingress only when the cluster has an Ingress controller:
kubectl apply -f k8s/ingress.yaml
```

Wait for ready:

```bash
kubectl get pods -w
kubectl get svc
```

Confirm pods and service: `kubectl get pods,svc` (lab: `minikube kubectl -- get pods,svc`)

## 5. Call the API

### NodePort (default Service)

**Docker Desktop:**

```bash
kubectl port-forward svc/heart-disease-api 8080:8080
curl http://localhost:8080/health
```

Or use NodePort **30080** on the node IP (Minikube: `minikube ip`).

**Minikube:**

```bash
minikube service heart-disease-api --url
# or
curl "$(minikube ip):30080/health"
```

### Ingress

```bash
# Minikube
minikube addons enable ingress

# Docker Desktop: install ingress-nginx (see Kubernetes docs)

echo "$(minikube ip) heart-disease.local" | sudo tee -a /etc/hosts   # Minikube only
curl http://heart-disease.local/health
```

### Sample predict

```bash
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,"slope":2,"ca":0,"thal":3}}'
```

(Use the URL/port from NodePort or port-forward.)

## 6. Teardown

```bash
kubectl delete -f k8s/
```