import httpx

from saddle.main import create_app
from saddle.observability import record_run_metrics


async def test_prometheus_metrics_endpoint_and_counters() -> None:
    record_run_metrics(
        namespace="support",
        status="completed",
        verdict="allow",
        input_tokens=120,
        output_tokens=45,
        cost_usd=0.0005,
    )

    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Trigger one HTTP request to populate HTTP metrics
        await client.get("/does-not-exist")
        metrics_resp = await client.get("/metrics")

    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    assert "saddle_http_requests_total" in metrics_resp.text
    assert "saddle_governance_runs_total" in metrics_resp.text
    assert "saddle_llm_tokens_total" in metrics_resp.text
