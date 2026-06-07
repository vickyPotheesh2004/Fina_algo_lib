"""Simple runtime benchmark for registry operations."""

from __future__ import annotations

import timeit

from fina_algo_lib.registry import all_algos, count_summary


def run() -> None:
    t1 = timeit.timeit("all_algos()", number=5000, globals=globals())
    t2 = timeit.timeit("count_summary()", number=5000, globals=globals())
    print("Benchmark Results")
    print(f"all_algos() x5000: {t1:.6f}s")
    print(f"count_summary() x5000: {t2:.6f}s")


if __name__ == "__main__":
    run()