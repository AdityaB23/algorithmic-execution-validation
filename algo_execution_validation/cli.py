"""Command-line interface for running the project."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ProjectConfig
from .pipeline import run_project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a synthetic VWAP-style execution and validation experiment."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV and PNG outputs (default: ./outputs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=ProjectConfig().seed,
        help="Random seed for reproducibility (default: %(default)s).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ProjectConfig(seed=args.seed)
    results = run_project(output_dir=args.output_dir, config=config)
    print("\nSummary results:")
    print(
        results["summary"].to_string(
            index=False,
            float_format=lambda value: f"{value:,.3f}",
        )
    )
    print(f"\nOutputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
