#!/usr/bin/env python3
"""Собирает таблицу скорости из outputs/speed/stats_c*.json."""
import glob
import json
import re
from pathlib import Path


def main() -> None:
    rows = []
    for path in sorted(glob.glob("outputs/speed/stats_c*.json")):
        m = json.load(open(path, encoding="utf-8"))
        c = m["concurrency"]
        elapsed = m["elapsed_sec"]
        n = m["total_requests"]
        rows.append({
            "c": c,
            "elapsed": elapsed,
            "throughput": n / elapsed,
            "avg": m["avg_latency_sec"],
            "p95": m["p95_latency_sec"],
            "success": m["final_success_rate"],
            "n_failed": m.get("failed_count", 0),
        })

    rows.sort(key=lambda r: r["c"])

    print("| Concurrency | Время, с | Throughput, запр/с | Ср. latency, с | P95 latency, с | Доля валидных |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['c']} | {r['elapsed']:.1f} | {r['throughput']:.2f} | "
            f"{r['avg']:.2f} | {r['p95']:.2f} | {r['success'] * 100:.1f}% |"
        )

    print("\nДиагностика:")
    for r in rows:
        print(f"  c={r['c']:>2}: failed={r['n_failed']}")


if __name__ == "__main__":
    main()