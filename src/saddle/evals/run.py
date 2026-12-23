import argparse
import asyncio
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
        help="Run with deterministic $0 mock models (CI/smoke mode)",
    )
    return parser.parse_args()


async def _main() -> None:
    args = _parse_args()
    report, json_path, md_path = await run_offline_evals(
        dataset_path=args.dataset,
        seed_dir=args.seed_dir,
        output_dir=args.output_dir,
        mock=args.mock,
    )
    print(render_markdown_scorecard(report))
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")


if __name__ == "__main__":
    asyncio.run(_main())
