"""Repeatable async load-test harness for Saddle API endpoints.

Example:
    uv run python scripts/load_test.py --base-url http://127.0.0.1:8000 \
        --mode health --requests 200 --concurrency 20 --expected-status 200
"""

import argparse
import asyncio
import math
import time
import uuid

import httpx

DEFAULT_EXPECTED_STATUSES: dict[str, set[int]] = {
    "health": {200},
    "runs": {202},
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _parse_expected_statuses(raw: str | None, mode: str) -> set[int]:
    if not raw:
        return set(DEFAULT_EXPECTED_STATUSES[mode])
    codes: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        code = int(token)
        if not (100 <= code <= 599):
            raise ValueError(f"Invalid HTTP status code: {code}")
        codes.add(code)
    if not codes:
        raise ValueError("At least one expected HTTP status code is required")
    return codes


def _validate_response_body(mode: str, resp: httpx.Response) -> str | None:
    if not (200 <= resp.status_code < 300):
        return None
    try:
        body = resp.json()
    except ValueError:
        return "InvalidJSON"
    if not isinstance(body, dict):
        return "UnexpectedJSONType"
    if mode == "health" and body.get("status") != "ok":
        return "InvalidHealthStatus"
    if mode == "runs" and not body.get("id"):
        return "MissingRunId"
    return None


async def _run_load(
    *,
    base_url: str,
    mode: str,
    total_requests: int,
    concurrency: int,
    api_key: str | None,
    tenant_id: str,
    expected_statuses: set[int] | None = None,
    validate_body: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    allowed = (
        expected_statuses if expected_statuses is not None else set(DEFAULT_EXPECTED_STATUSES[mode])
    )
    headers: dict[str, str] = {"X-Tenant-ID": tenant_id}
    if api_key:
        headers["X-API-Key"] = api_key

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    status_counts: dict[int | str, int] = {}
    expected_counts: dict[int, int] = {}
    unexpected_counts: dict[int | str, int] = {}

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        async with sem:
            t0 = time.perf_counter()
            code: int | str
            is_expected = False
            try:
                if mode == "health":
                    resp = await client.get("/health")
                else:
                    req_headers = {**headers, "Idempotency-Key": f"load-{uuid.uuid4().hex}-{idx}"}
                    resp = await client.post(
                        "/runs",
                        headers=req_headers,
                        json={
                            "namespace": "support",
                            "input_payload": {"message": f"Load probe #{idx}"},
                            "execution_mode": "advisory",
                        },
                    )
                code = resp.status_code
                if resp.status_code in allowed:
                    body_err = _validate_response_body(mode, resp) if validate_body else None
                    if body_err is None:
                        is_expected = True
                    else:
                        code = body_err
            except Exception as exc:
                code = type(exc).__name__
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            status_counts[code] = status_counts.get(code, 0) + 1
            if is_expected and isinstance(code, int):
                expected_counts[code] = expected_counts.get(code, 0) + 1
            else:
                unexpected_counts[code] = unexpected_counts.get(code, 0) + 1

    started = time.perf_counter()
    async with httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=30.0,
        transport=transport,
    ) as client:
        await asyncio.gather(*(_one(client, i) for i in range(total_requests)))
    wall_s = max(time.perf_counter() - started, 1e-6)

    print(f"Mode:        {mode} (expected={sorted(allowed)})")
    print(f"Requests:    {total_requests} (concurrency={concurrency})")
    print(f"Duration:    {wall_s:.2f}s | Throughput: {total_requests / wall_s:.1f} req/s")
    print(
        f"Latency ms:  p50={_percentile(latencies_ms, 50):.1f} "
        f"p95={_percentile(latencies_ms, 95):.1f} "
        f"p99={_percentile(latencies_ms, 99):.1f}"
    )
    print(f"Statuses:    {dict(sorted(status_counts.items(), key=lambda kv: str(kv[0])))}")
    print(f"Expected:    {dict(sorted(expected_counts.items()))}")
    print(f"Unexpected:  {dict(sorted(unexpected_counts.items(), key=lambda kv: str(kv[0])))}")

    return 1 if unexpected_counts else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Saddle API load test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["health", "runs"], default="health")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--tenant-id", default="default")
    parser.add_argument(
        "--expected-status",
        default=None,
        help="Comma-separated expected HTTP status codes (default: 200 for health, 202 for runs)",
    )
    parser.add_argument(
        "--no-validate-body",
        action="store_true",
        help="Skip lightweight JSON response-body validation for 2xx responses",
    )
    args = parser.parse_args()
    expected = _parse_expected_statuses(args.expected_status, args.mode)
    raise SystemExit(
        asyncio.run(
            _run_load(
                base_url=args.base_url,
                mode=args.mode,
                total_requests=args.requests,
                concurrency=args.concurrency,
                api_key=args.api_key,
                tenant_id=args.tenant_id,
                expected_statuses=expected,
                validate_body=not args.no_validate_body,
            )
        )
    )


if __name__ == "__main__":
    main()
