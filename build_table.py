#!/usr/bin/env python3
"""Собирает Markdown-таблицу экспериментов из outputs/exp_*/stats_*.json."""
import glob
import json
import sys
from pathlib import Path


def load_all(root: str = "outputs") -> list[dict]:
    rows = []
    for path in sorted(glob.glob(f"{root}/exp_*/*.json")):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        exp_name = Path(path).parts[-2]          # exp_00_baseline
        rows.append({
            "file": path,
            "exp": exp_name,
            "params": m["params"],
            "success": m["final_success_rate"],
            "desc_sent": m.get("avg_description_sentences", 0.0),
            "desc_chars": m.get("avg_description_chars", 0.0),
            "comp_tokens": m.get("avg_completion_tokens_per_request", 0.0),
            "prompt_tokens": m.get("avg_prompt_tokens_per_request", 0.0),
            "elapsed": m.get("elapsed_sec", 0.0),
            "attempts": m.get("total_generation_attempts", 0),
            "n_failed": m.get("failed_count", 0),
            "concurrency": m.get("concurrency", 0),
        })
    return rows


def sort_key(r: dict):
    # Порядок как в README: baseline, temperature, top_p, top_k, rep_pen, max_tokens
    order = {
        "exp_00_baseline": 0,
        "exp_01_temperature": 1,
        "exp_02_topp": 2,
        "exp_03_topk": 3,
        "exp_04_reppen": 4,
        "exp_05_maxtok": 5,
    }
    return (order.get(r["exp"], 99), r["params"]["max_tokens"])


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_markdown(rows: list[dict]) -> str:
    header = (
        "| # | Что менялось | temperature | top_p | top_k | "
        "repetition_penalty | max_tokens | Доля валидных | "
        "Ср. длина description | Ср. выходные токены |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|"

    lines = [header, sep]
    for i, r in enumerate(rows):
        p = r["params"]
        what = "baseline" if r["exp"].endswith("baseline") else r["exp"].split("_", 2)[-1]
        lines.append(
            f"| {i} | {what} | {p['temperature']} | {p['top_p']} | "
            f"{p['top_k']} | {p['repetition_penalty']} | {p['max_tokens']} | "
            f"{fmt_pct(r['success'])} | "
            f"{r['desc_sent']:.2f} предл. / {r['desc_chars']:.0f} симв. | "
            f"{r['comp_tokens']:.1f} |"
        )
    return "\n".join(lines)


def build_diagnostics(rows: list[dict]) -> str:
    """Доп. таблица для отладки — не для README, а для себя."""
    header = (
        "| exp | files | success | failed | attempts | elapsed, s | "
        "avg prompt tok | avg comp tok | concurrency |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['exp']} | `{Path(r['file']).name}` | "
            f"{fmt_pct(r['success'])} | {r['n_failed']} | "
            f"{r['attempts']} | {r['elapsed']:.0f} | "
            f"{r['prompt_tokens']:.0f} | {r['comp_tokens']:.0f} | "
            f"{r['concurrency']} |"
        )
    return "\n".join(lines)


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    rows = load_all(root)
    if not rows:
        print(f"Не найдено stats_*.json в {root}/exp_*/*.json", file=sys.stderr)
        sys.exit(1)

    rows.sort(key=sort_key)

    print("## Таблица для README\n")
    print(build_markdown(rows))
    print("\n## Диагностика (для себя)\n")
    print(build_diagnostics(rows))

    # Сохраняем на диск, чтобы удобно копировать
    out = Path(f"{root}/experiments_table.md")
    out.write_text(build_markdown(rows), encoding="utf-8")
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()