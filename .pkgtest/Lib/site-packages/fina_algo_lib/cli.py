"""CLI helpers for fina_algo_lib."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .registry import all_algos, count_summary


def registry_snapshot() -> dict[str, Any]:
    """Return machine-readable registry metadata."""
    summary = count_summary()
    return {
        "domains": summary,
        "total_domains": len(summary),
        "total_algorithms": len(all_algos()),
        "algorithm_names": sorted(all_algos().keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="fina_algo_lib CLI")
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format for registry summary",
    )
    args = parser.parse_args()

    snapshot = registry_snapshot()
    if args.format == "json":
        print(json.dumps(snapshot, indent=2))
        return

    print("fina-algo-lib registry summary")
    print(f"domains: {snapshot['total_domains']}")
    print(f"algorithms: {snapshot['total_algorithms']}")
    for name, count in snapshot["domains"].items():
        print(f"- {name}: {count}")