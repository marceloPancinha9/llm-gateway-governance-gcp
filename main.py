import json
import logging
import os
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4

import vertexai
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from vertexai.generative_models import GenerativeModel


MAX_TURNS = int(os.getenv("MAX_TURNS", "10"))
MAX_SESSION_COST_USD = float(os.getenv("MAX_SESSION_COST_USD", "0.20"))
DEFAULT_COST_PER_1K_TOKENS_USD = float(
    os.getenv("COST_PER_1K_TOKENS_USD", "0.005")
)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")
USE_VERTEX_AI = os.getenv("USE_VERTEX_AI", "false").lower() == "true"


class GatewayRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        description="User prompt sent to the gateway",
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Optional existing session identifier. "
            "If omitted, a new session is created."
        ),
    )
    model_name: str = Field(
        default=DEFAULT_GEMINI_MODEL,
        description="Target Gemini model name on Vertex AI.",
    )
    max_output_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class GatewayResponse(BaseModel):
    session_id: str
    iteration: int
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    incremental_cost_usd: float
    accumulated_cost_usd: float
    output_text: str


class SessionState(BaseModel):
    turns: int = 0
    accumulated_cost_usd: float = 0.0


class InMemorySessionStore:
    # Note: This PoC uses an in-memory store. For production deployments with
    # multiple Cloud Run instances, replace this with Google Cloud Memorystore
    # (Redis) to ensure state consistency across scaled containers.
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = Lock()

    def get_or_create(self, session_id: str) -> SessionState:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState()
            return self._sessions[session_id]

    def update(self, session_id: str, state: SessionState) -> None:
        with self._lock:
            self._sessions[session_id] = state


class VertexGatewayClient:
    def __init__(self) -> None:
        if USE_VERTEX_AI:
            if not GCP_PROJECT_ID:
                raise RuntimeError(
                    "GCP_PROJECT_ID is required when USE_VERTEX_AI=true"
                )
            vertexai.init(project=GCP_PROJECT_ID, location=GCP_LOCATION)

    @staticmethod
    def _token_estimate(text: str) -> int:
        # Heuristic for PoC mode: ~4 chars per token.
        return max(1, len(text) // 4)

    def generate(
        self,
        prompt: str,
        model_name: str,
        max_output_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        if USE_VERTEX_AI:
            model = GenerativeModel(model_name=model_name)
            response = model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": max_output_tokens,
                    "temperature": temperature,
                },
            )
            output_text = (response.text or "").strip()

            usage_metadata = getattr(response, "usage_metadata", None)
            prompt_tokens = int(
                getattr(usage_metadata, "prompt_token_count", 0) or 0
            )
            response_tokens = int(
                getattr(usage_metadata, "candidates_token_count", 0) or 0
            )
            if prompt_tokens == 0:
                prompt_tokens = self._token_estimate(prompt)
            if response_tokens == 0:
                response_tokens = self._token_estimate(output_text)
            return output_text, prompt_tokens, response_tokens

        simulated_output = (
            "Vertex AI simulation mode response. "
            f"Prompt received with {len(prompt)} characters."
        )
        return (
            simulated_output,
            self._token_estimate(prompt),
            self._token_estimate(simulated_output),
        )


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("llm_gateway")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def compute_cost(total_tokens: int) -> float:
    return (total_tokens / 1000.0) * DEFAULT_COST_PER_1K_TOKENS_USD


app = FastAPI(
    title="LLM Governance Gateway MVP",
    description=(
        "Cloud Run-friendly FastAPI gateway implementing hard turn limits, "
        "cost circuit breaker, and structured observability for "
        "Vertex AI workloads."
    ),
    version="1.0.0",
)

session_store = InMemorySessionStore()
gateway_client = VertexGatewayClient()
logger = setup_logger()


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/gateway/generate", response_model=GatewayResponse)
def generate_text(payload: GatewayRequest) -> GatewayResponse:
    session_id = payload.session_id or str(uuid4())
    state = session_store.get_or_create(session_id)
    next_iteration = state.turns + 1

    if next_iteration > MAX_TURNS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "FinOps Safety Intervention: hard turn limit reached. "
                "Session requires cooldown."
            ),
        )

    output_text, prompt_tokens, response_tokens = gateway_client.generate(
        prompt=payload.prompt,
        model_name=payload.model_name,
        max_output_tokens=payload.max_output_tokens,
        temperature=payload.temperature,
    )
    total_tokens = prompt_tokens + response_tokens
    incremental_cost_usd = compute_cost(total_tokens)
    projected_cost = state.accumulated_cost_usd + incremental_cost_usd

    if projected_cost > MAX_SESSION_COST_USD:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "FinOps Safety Intervention: cost circuit breaker triggered. "
                "Projected session cost "
                f"({projected_cost:.6f}) exceeds allowed budget."
            ),
        )

    state.turns = next_iteration
    state.accumulated_cost_usd = projected_cost
    session_store.update(session_id, state)

    log_event: dict[str, Any] = {
        "event": "gateway_request",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "iteration": state.turns,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "total_tokens": total_tokens,
        "incremental_cost_usd": round(incremental_cost_usd, 6),
        "accumulated_cost_usd": round(state.accumulated_cost_usd, 6),
        "model_name": payload.model_name,
    }
    logger.info(json.dumps(log_event, separators=(",", ":")))

    return GatewayResponse(
        session_id=session_id,
        iteration=state.turns,
        prompt_tokens=prompt_tokens,
        response_tokens=response_tokens,
        total_tokens=total_tokens,
        incremental_cost_usd=round(incremental_cost_usd, 6),
        accumulated_cost_usd=round(state.accumulated_cost_usd, 6),
        output_text=output_text,
    )
