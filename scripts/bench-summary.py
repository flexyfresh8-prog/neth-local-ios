"""Summarize mlx-check benchmark reports as a Markdown table.

    python scripts/bench-summary.py out/bench/bench-*.json [--all-trials]

Every trial of a report is one row; without ``--all-trials`` only the trials
after the first are summarized per configuration (median), since the first
trial of each configuration includes the cold cache and the prompt's reads.
The numbers are whatever machine produced the report (the ``chip`` field).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


def load(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def summarize(trials: list[dict]) -> dict:
    def median(key: str) -> float:
        return statistics.median(t[key] for t in trials)

    return {
        "trials": len(trials),
        "decode": median("decode_tokens_per_second"),
        "ttft": median("time_to_first_token_ms"),
        "median": median("median_token_ms"),
        "p95": median("p95_token_ms"),
        "ssd_mb": median("ssd_bytes_per_token") / 1048576,
        "hit": statistics.mean(t["hit_rate"] for t in trials),
        "prefetch": statistics.mean(t["prefetch_accuracy"] for t in trials),
        "issued": sum(t["prefetch_issued"] for t in trials),
        "cache_mb": median("peak_cache_bytes") / 1048576,
        "active_mb": median("mlx_active_memory") / 1048576,
        "footprint_mb": median("footprint_bytes") / 1048576,
        "thermal": sorted({t["thermal"] for t in trials}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--all-trials", action="store_true")
    parser.add_argument("--cold", action="store_true",
                        help="summarize only the first (cold cache) trial of each configuration")
    args = parser.parse_args()

    for name in args.reports:
        path = Path(name)
        report = load(path)
        print(f"### {report['model']} — {report['chip']}, {report['tokens']} tokens/trial, "
              f"{report['trials']} trials")
        print()
        print("| Configuration | Trials | Decode tok/s | TTFT ms | Median ms | p95 ms | "
              "SSD MB/token | Hit rate | Prefetch accuracy | Prefetches | Peak cache MB | "
              "MLX active MB | Footprint MB | Thermal |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        by_configuration: dict[str, list[dict]] = {}
        for trial in report["runs"]:
            by_configuration.setdefault(trial["configuration"], []).append(trial)
        for configuration, trials in by_configuration.items():
            if args.cold:
                rows = [trials[0]]
            elif args.all_trials:
                rows = trials
            else:
                rows = trials[1:] or trials
            s = summarize(rows)
            print(f"| {configuration} | {s['trials']} | {s['decode']:.2f} | {s['ttft']:.0f} | "
                  f"{s['median']:.1f} | {s['p95']:.1f} | {s['ssd_mb']:.2f} | {s['hit'] * 100:.1f}% | "
                  f"{s['prefetch'] * 100:.1f}% | {s['issued']} | {s['cache_mb']:.0f} | "
                  f"{s['active_mb']:.0f} | {s['footprint_mb']:.0f} | {', '.join(s['thermal'])} |")
        peak = report.get("mlx_peak_memory_bytes", 0)
        print()
        print(f"MLX peak memory over the whole report: {peak / 1048576:.0f} MB")
        print()


if __name__ == "__main__":
    sys.exit(main())
