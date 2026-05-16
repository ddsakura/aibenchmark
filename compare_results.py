#!/usr/bin/env python3
"""Compare two llm_bench summary CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


HIGHER_IS_BETTER = {"output_tok_s", "wall_output_tok_s", "prompt_tok_s"}
LOWER_IS_BETTER = {"ttft_s", "total_s"}


def read_summary(path: Path) -> dict[tuple[str, str, str, str], float]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        return {
            (row["provider"], row["model"], row["prompt_name"], row["metric"]): float(row["median"])
            for row in rows
            if row.get("median")
        }


def ratio(metric: str, old_value: float, new_value: float) -> float:
    if metric in HIGHER_IS_BETTER:
        return new_value / old_value
    if metric in LOWER_IS_BETTER:
        return old_value / new_value
    return new_value / old_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare old/new Mac llm_bench summaries.")
    parser.add_argument("--old", type=Path, required=True, help="Old Mac *-summary.csv")
    parser.add_argument("--new", type=Path, required=True, help="New Mac *-summary.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    old = read_summary(args.old)
    new = read_summary(args.new)
    shared = sorted(set(old) & set(new))
    if not shared:
        raise SystemExit("No matching provider/model/prompt/metric rows found.")

    print("| provider | model | prompt | metric | old median | new median | speedup |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for provider, model, prompt_name, metric in shared:
        old_value = old[(provider, model, prompt_name, metric)]
        new_value = new[(provider, model, prompt_name, metric)]
        speedup = ratio(metric, old_value, new_value)
        print(
            f"| {provider} | {model} | {prompt_name} | {metric} | "
            f"{old_value:.3f} | {new_value:.3f} | {speedup:.2f}x |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
