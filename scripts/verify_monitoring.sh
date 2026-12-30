#!/usr/bin/env bash
# Run from MLOps_1 repo root. Set API_PORT if the host maps something other than 8080.
set -euo pipefail
# Load .env from repo root if present (API_PORT, PROMETHEUS_PORT, GRAFANA_PORT)
if [[ -f .env ]]; then set -a && source .env && set +a; fi
API_PORT="${API_PORT:-8080}"
PROMETHEUS_PORT="${PROMETHEUS_PORT:-9090}"
COMPOSE=(docker compose -f docker-compose.monitoring.yml)

echo "=== 1) Host API :${API_PORT}/metrics (counters you get when YOU curl) ==="
curl -sf "http://localhost:${API_PORT}/metrics" | grep -E '^http_requests_total|^heart_predictions_total' | head -10 || {
  echo "FAIL: cannot read API on port ${API_PORT}"
  exit 1
}

echo ""
echo "=== 2) Prometheus container scrape of api:8080 (what GRAFANA uses) ==="
"${COMPOSE[@]}" exec -T prometheus wget -qO- http://api:8080/metrics 2>/dev/null \
  | grep -E '^http_requests_total|^heart_predictions_total' | head -10 || {
  echo "FAIL: Prometheus cannot reach api:8080 — is the api service in the same compose stack?"
  exit 1
}

echo ""
echo "=== 3) Prometheus TSDB query (must be non-empty after traffic) ==="
result_count=$(curl -sf "http://localhost:${PROMETHEUS_PORT}/api/v1/query?query=http_requests_total" \
  | python3 -c "import sys,json; print(len(json.load(sys.stdin)['data']['result']))")
echo "series returned: ${result_count}"
if [[ "${result_count}" == "0" ]]; then
  echo "WARN: Prometheus has NO http_requests_total — target DOWN or no scrapes yet."
  curl -sf "http://localhost:${PROMETHEUS_PORT}/api/v1/targets" \
    | python3 -c "import sys,json; [print(t['labels']['job'], t['health'], t['lastError']) for t in json.load(sys.stdin)['data']['activeTargets']]"
fi

echo ""
echo "=== 4) Grafana → Prometheus from inside Grafana container ==="
"${COMPOSE[@]}" exec -T grafana wget -qO- 'http://prometheus:9090/api/v1/query?query=up' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('grafana can reach prometheus:', d.get('status'))" || {
  echo "FAIL: Grafana container cannot reach prometheus:9090"
  exit 1
}

echo ""
echo "If (1) counters are HIGH but (2) is LOW/ZERO → you are hitting a different API than Docker (stop uvicorn; use only compose)."
echo "If (2) and (3) OK but Grafana blank → fix panel datasource: each panel → Prometheus; datasource UID should be 'prometheus'."