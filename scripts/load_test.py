"""Repeatable async load-test harness for Saddle API endpoints.

Example:
    uv run python scripts/load_test.py --base-url http://127.0.0.1:8000 \
        --mode health --requests 200 --concurrency 20
"""

import argparse
import asyncio
import math
import time
import uuid

import httpx


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


async def _run_load(
    *,
    base_url: str,
    mode: str,
    total_requests: int,
    concurrency: int,
    api_key: str | None,
    tenant_id: str,
) -> int:
    headers: dict[str, str] = {"X-Tenant-ID": tenant_id}
    if api_key:
        headers["X-API-Key"] = api_key

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    status_counts: dict[int | str, int] = {}

    async def _one(client: httpx.AsyncClient, idx: int) -> None:
        async with sem:
            t0 = time.perf_counter()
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
                code: int | str = resp.status_code
            except Exception as exc:
                code = type(exc).__name__
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            status_counts[code] = status_counts.get(code, 0) + 1

    started = time.perf_counter()
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30.0) as client:
        await asyncio.gather(*(_one(client, i) for i in range(total_requests)))
    wall_s = max(time.perf_counter() - started, 1e-6)

    print(f"Mode:        {mode}")
    print(f"Requests:    {total_requests} (concurrency={concurrency})")
    print(f"Duration:    {wall_s:.2f}s | Throughput: {total_requests / wall_s:.1f} req/s")
    print(
        f"Latency ms:  p50={_percentile(latencies_ms, 50):.1f} "
        f"p95={_percentile(latencies_ms, 95):.1f} "
        f"p99={_percentile(latencies_ms, 99):.1f}"
    )
    print(f"Statuses:    {dict(sorted(status_counts.items(), key=lambda kv: str(kv[0])))}")

    errors = sum(
        count for code, count in status_counts.items() if not isinstance(code, int) or code >= 500
    )
    return 1 if errors > 0 else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Saddle API load test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["health", "runs"], default="health")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--tenant-id", default="default")
    args = parser.parse_args()
    raise SystemExit(
        asyncio.run(
            _run_load(
                base_url=args.base_url,
                mode=args.mode,
                total_requests=args.requests,
                concurrency=args.concurrency,
                api_key=args.api_key,
                tenant_id=args.tenant_id,
            )
        )
    )


if __name__ == "__main__":
    main()
