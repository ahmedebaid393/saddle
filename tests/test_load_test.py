import importlib.util
from pathlib import Path
from types import ModuleType

import httpx
import pytest


def _load_module() -> ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "load_test.py"
    spec = importlib.util.spec_from_file_location("saddle_load_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def test_load_test_health_ok_returns_zero() -> None:
    mod = _load_module()
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"status": "ok"}))
    rc = await mod._run_load(
        base_url="http://test",
        mode="health",
        total_requests=3,
        concurrency=2,
        api_key=None,
        tenant_id="default",
        transport=transport,
    )
    assert rc == 0


async def test_load_test_fails_on_unexpected_401(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_module()
    transport = httpx.MockTransport(lambda _req: httpx.Response(401, json={"detail": "denied"}))
    rc = await mod._run_load(
        base_url="http://test",
        mode="health",
        total_requests=2,
        concurrency=2,
        api_key=None,
        tenant_id="default",
        transport=transport,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "Unexpected:  {401: 2}" in out


async def test_load_test_allows_explicit_expected_401() -> None:
    mod = _load_module()
    transport = httpx.MockTransport(lambda _req: httpx.Response(401, json={"detail": "denied"}))
    rc = await mod._run_load(
        base_url="http://test",
        mode="runs",
        total_requests=2,
        concurrency=1,
        api_key=None,
        tenant_id="default",
        expected_statuses=mod._parse_expected_statuses("401", "runs"),
        transport=transport,
    )
    assert rc == 0


async def test_load_test_runs_validates_payload_id(capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_module()
    ok_transport = httpx.MockTransport(lambda _req: httpx.Response(202, json={"id": "run-123"}))
    assert (
        await mod._run_load(
            base_url="http://test",
            mode="runs",
            total_requests=2,
            concurrency=2,
            api_key="sdl_test",
            tenant_id="acme",
            transport=ok_transport,
        )
        == 0
    )

    bad_transport = httpx.MockTransport(lambda _req: httpx.Response(202, json={}))
    rc = await mod._run_load(
        base_url="http://test",
        mode="runs",
        total_requests=1,
        concurrency=1,
        api_key="sdl_test",
        tenant_id="acme",
        transport=bad_transport,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "MissingRunId" in out


async def test_load_test_fails_on_transport_error() -> None:
    mod = _load_module()

    def _boom(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    rc = await mod._run_load(
        base_url="http://test",
        mode="health",
        total_requests=1,
        concurrency=1,
        api_key=None,
        tenant_id="default",
        transport=httpx.MockTransport(_boom),
    )
    assert rc == 1


def test_parse_expected_statuses_rejects_invalid_codes() -> None:
    mod = _load_module()
    assert mod._parse_expected_statuses("200, 202", "runs") == {200, 202}
    with pytest.raises(ValueError, match="Invalid HTTP status code"):
        mod._parse_expected_statuses("999", "health")
