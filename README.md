# LLM Governance Gateway MVP (AI Reality Check)

This project is a reference implementation for the article **"AI Reality Check"**, focused on controlling autonomous agent costs with an LLM Gateway pattern on Google Cloud.

It delivers a production-style FastAPI MVP that centralizes Vertex AI (Gemini) access and enforces three governance controls:

1. **Hard Turn Limits**: max 10 iterations per session.
2. **Cost Circuit Breaker**: interrupts sessions that exceed a budget cap.
3. **Observability & Logging**: emits structured JSON logs per request, compatible with Cloud Logging and easy to route to BigQuery.

## Architecture

- **Gateway runtime**: FastAPI container on Cloud Run.
- **Model backend**: Vertex AI Gemini via `google-cloud-aiplatform`.
- **State model**: In-memory session state (`session_id -> turns, accumulated_cost`) for this PoC.
- **Governance plane**: pre-response checks for turn and cost guardrails.
- **Observability**: structured logs with session context and token/cost metadata.

Note: This PoC uses an in-memory store. For production deployments with multiple Cloud Run instances, replace this with Google Cloud Memorystore (Redis) to ensure state consistency across scaled containers.

## Project Files

- `main.py`: API implementation and governance logic.
- `requirements.txt`: Python dependencies.
- `Dockerfile`: Cloud Run-optimized container image.

## API Contract

### `POST /v1/gateway/generate`

Request body:

```json
{
  "prompt": "Summarize this ticket status.",
  "session_id": "optional-session-id",
  "model_name": "gemini-1.5-flash",
  "max_output_tokens": 512,
  "temperature": 0.2
}
```

Response body:

```json
{
  "session_id": "f6486f0f-f31f-482b-a805-2fdecb4048d7",
  "iteration": 1,
  "prompt_tokens": 9,
  "response_tokens": 19,
  "total_tokens": 28,
  "incremental_cost_usd": 0.00014,
  "accumulated_cost_usd": 0.00014,
  "output_text": "..."
}
```

## Runtime Configuration

Environment variables:

- `USE_VERTEX_AI` (`true|false`, default: `false`)
- `GCP_PROJECT_ID` (required when `USE_VERTEX_AI=true`)
- `GCP_LOCATION` (default: `us-central1`)
- `GEMINI_MODEL` (default: `gemini-1.5-flash`)
- `MAX_TURNS` (default: `10`)
- `MAX_SESSION_COST_USD` (default: `0.20`)
- `COST_PER_1K_TOKENS_USD` (default: `0.005`)

When `USE_VERTEX_AI=false`, the app runs in simulation mode to support local testing without GCP credentials.

## Local Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

Health check:

```bash
curl http://localhost:8080/healthz
```

## Quick Deploy to Cloud Run (gcloud CLI)

```bash
export PROJECT_ID="your-gcp-project"
export REGION="us-central1"
export SERVICE_NAME="llm-governance-gateway"

gcloud config set project "${PROJECT_ID}"

gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --allow-unauthenticated \
  --set-env-vars "USE_VERTEX_AI=true,GCP_PROJECT_ID=${PROJECT_ID},GCP_LOCATION=${REGION},MAX_TURNS=10,MAX_SESSION_COST_USD=0.20,COST_PER_1K_TOKENS_USD=0.005"
```

## Notes for Production Evolution

- Replace in-memory state with Redis or Firestore for multi-instance consistency.
- Add authentication and per-tenant budget policies.
- Route structured logs to BigQuery for FinOps analytics.
- Add Model Armor or prompt filtering in the gateway path.
