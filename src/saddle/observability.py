import logging
import time
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware

from saddle.api.auth import AuthContext, require_roles

logger = logging.getLogger(__name__)

HTTP_REQUESTS_TOTAL = Counter(
    "saddle_http_requests_total",
    "Total HTTP requests handled by Saddle API",
    ["method", "path", "status_code"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "saddle_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
GOVERNANCE_RUNS_TOTAL = Counter(
    "saddle_governance_runs_total",
    "Total governance runs finalized or paused",
    ["namespace", "status", "verdict"],
)
LLM_TOKENS_TOTAL = Counter(
    "saddle_llm_tokens_total",
    "Total LLM tokens consumed by Saddle",
    ["direction"],
)
LLM_COST_USD_TOTAL = Counter(
    "saddle_llm_cost_usd_total",
    "Estimated USD spend across LLM calls",
)


def record_run_metrics(
    *,
    namespace: str,
    status: str,
    verdict: str | None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
) -> None:
    GOVERNANCE_RUNS_TOTAL.labels(
        namespace=namespace,
        status=status,
        verdict=verdict or "none",
    ).inc()
    if input_tokens > 0:
        LLM_TOKENS_TOTAL.labels(direction="input").inc(input_tokens)
    if output_tokens > 0:
        LLM_TOKENS_TOTAL.labels(direction="output").inc(output_tokens)
    if cost_usd > 0:
        LLM_COST_USD_TOTAL.inc(cost_usd)


class PrometheusMetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path == "/metrics":
            return await call_next(request)

        started = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - started

        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=route_path,
            status_code=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method,
            path=route_path,
        ).observe(elapsed)
        return response


def register_observability(app: FastAPI, *, otlp_endpoint: str | None = None) -> None:
    app.add_middleware(PrometheusMetricsMiddleware)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint(
        _auth: Annotated[AuthContext, Depends(require_roles("admin"))],
    ) -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if otlp_endpoint:
        configure_otel(service_name=app.title, endpoint=otlp_endpoint)


def configure_otel(*, service_name: str, endpoint: str) -> bool:
    """Optional OpenTelemetry OTLP exporter hook (active when OTLP endpoint + SDK are present)."""
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry OTLP tracing configured for endpoint=%s", endpoint)
        return True
    except ImportError:
        logger.info(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but optional opentelemetry SDK is not installed"
        )
        return False
