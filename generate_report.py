#!/usr/bin/env python3
"""Собирает report.json из outputs/stats.json + фиксированных API-данных."""
import json
import re
from collections import Counter
from pathlib import Path

COST_PER_GPU_HOUR_RUB = 65.0

STATS_PATH = "outputs/stats.json"
OUT_PATH = "outputs/report.json"

API_COMPARISON = {
    "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "n": 40,
    "valid_rate": 1.0,
    "input_tokens": 41930,
    "output_tokens": 35679,
    "elapsed_sec": 85.93,
    "cost_per_1000": 74.48,
    "note": "замер до ужесточения контракта; после ужесточения API-прогон не повторялся",
}


def normalize(reason: str) -> str:
    r = (reason or "").strip()
    if "не является корректным JSON" in r: return "Ответ не является корректным JSON"
    if "Отсутствуют обязательные поля" in r: return "Пропущены обязательные поля"
    if "Получены лишние поля" in r: return "Лишние поля"
    if "description должно содержать 2–5 предложений" in r: return "description: не 2–5 предложений"
    if "description должно содержать 120–700 символов" in r: return "description: длина вне 120–700"
    if "pros должно содержать 2–5" in r: return "pros: размер вне 2–5"
    if "cons должно содержать 1–3" in r: return "cons: размер вне 1–3"
    if "tags должно содержать 3–8" in r: return "tags: размер вне 3–8"
    if "оборвался из-за max_tokens" in r: return "Прочее (finish_reason=length)"
    if "пустой ответ" in r.lower(): return "Пустой ответ"
    return "Прочее"


def main() -> None:
    m = json.load(open(STATS_PATH, encoding="utf-8"))

    errors = Counter()
    for r in m.get("failed_requests", []):
        details = r.get("attempts_detail") or []
        last = details[-1]["reason"] if details else r.get("error", "")
        errors[normalize(last)] += 1

    elapsed = m["elapsed_sec"]
    n = m["total_requests"]
    valid = round(m["final_success_rate"] * n)

    report = {
        "run": {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "concurrency": m["concurrency"],
            "params": m["params"],
            "elapsed_sec": elapsed,
            "input_tokens": m["total_prompt_tokens"],
            "output_tokens": m["total_completion_tokens"],
            "n": n,
            "avg_latency": m["avg_latency_sec"],
            "avg_attempts": round(m["total_generation_attempts"] / n, 3),
        },
        "metrics": {
            "valid": valid,
            "valid_rate": round(m["final_success_rate"], 4),
            "throughput": round(n / elapsed, 3),
            "time_for_300_sec": elapsed,
            "cost_vllm_per_1000": round(
                (elapsed / 3600) * COST_PER_GPU_HOUR_RUB * 1000 / n, 2
            ),
            "errors_by_reason": dict(errors.most_common()),
        },
        "api_comparison": API_COMPARISON,
    }

    Path(OUT_PATH).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {OUT_PATH}")
    print(f"valid={valid}/{n} ({m['final_success_rate']*100:.1f}%)")
    print(f"errors_by_reason: sum={sum(errors.values())} (must equal {n - valid})")


if __name__ == "__main__":
    main()