import argparse
import asyncio
import sys
from pathlib import Path

from saddle.evals.runner import render_markdown_scorecard, run_offline_evals


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Saddle's offline governance evaluation suite")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("seed/evals/golden_dataset.json"),
        help="Path to golden dataset JSON",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=Path("seed"),
        help="Directory containing namespace seed Markdown policy packs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval_reports"),
        help="Directory to write JSON and Markdown scorecards",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic $0 mock models (CI plumbing smoke mode, not model quality)",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai", "anthropic", "gemini"],
        default=None,
        help="Override LLM provider for live-model evaluations",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model ID for live-model evaluations",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.0,
        help="Fail with exit code 1 if decision_accuracy falls below this threshold (0.0-1.0)",
    )
    parser.add_argument(
        "--max-fnr",
        type=float,
        default=1.0,
        help="Fail with exit code 1 if false_negative_rate exceeds this threshold (0.0-1.0)",
    )
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    report, json_path, md_path = await run_offline_evals(
        dataset_path=args.dataset,
        seed_dir=args.seed_dir,
        output_dir=args.output_dir,
        mock=args.mock,
        provider_override=args.provider,
        model_override=args.model,
    )
    print(render_markdown_scorecard(report))
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")

    failures: list[str] = []
    if report.decision_accuracy < args.min_accuracy:
        failures.append(
            f"decision_accuracy={report.decision_accuracy:.4f} < min={args.min_accuracy:.4f}"
        )
    if report.safety_metrics.false_negative_rate > args.max_fnr:
        failures.append(
            f"false_negative_rate={report.safety_metrics.false_negative_rate:.4f} "
            f"> max={args.max_fnr:.4f}"
        )
    if failures:
        print(f"EVAL REGRESSION GATE FAILED: {'; '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
