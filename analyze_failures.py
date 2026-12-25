#!/usr/bin/env python3
"""Разбивка брака по причинам для раздела README «Доля валидных карточек».

Использование:
    python analyze_failures.py outputs/exp_03_topk/stats_00_...json
    python analyze_failures.py outputs/exp_*/*.json        # все прогоны
"""
import glob
import json
import sys
from collections import Counter


def normalize(reason: str) -> str:
    r = (reason or "").strip()
    if "не является корректным JSON" in r:
        return "Ответ не является корректным JSON"
    if "Отсутствуют обязательные поля" in r:
        return "Пропущены обязательные поля"
    if "Получены лишние поля" in r:
        return "Лишние поля"
    if "product_id не совпадает" in r:
        return "product_id не совпадает с входом"
    if "description должно содержать 2–5 предложений" in r:
        return "description: не 2–5 предложений"
    if "description должно содержать 120–700 символов" in r:
        return "description: длина вне 120–700"
    if "pros должно содержать 2–5 элементов" in r:
        return "pros: размер вне 2–5"
    if "cons должно содержать 1–3 элемента" in r:
        return "cons: размер вне 1–3"
    if "tags должно содержать 3–8 элементов" in r:
        return "tags: размер вне 3–8"
    if "должно быть непустой строкой" in r:
        return "пустая строка в списке"
    if "оборвался из-за max_tokens" in r:
        return "finish_reason == length"
    if "пустой ответ" in r.lower():
        return "Пустой ответ"
    if any(k in r for k in ("APITimeoutError", "RateLimitError",
                             "APIConnectionError", "APIStatusError")):
        return "Сетевые ошибки"
    return "Прочее"


def analyze_file(path: str, verbose: bool = True) -> dict:
    with open(path, encoding="utf-8") as f:
        m = json.load(f)

    total = m["total_requests"]
    failed = m.get("failed_requests", [])
    n_failed = len(failed)
    n_valid = total - n_failed

    # --- разбивка ПО ЗАПРОСАМ (для README): одна причина на запрос ---
    # Берём последнюю попытку — на чём запрос в итоге упал.
    reasons_by_request: Counter[str] = Counter()
    for r in failed:
        details = r.get("attempts_detail") or []
        if details:
            last_reason = details[-1].get("reason", "")
        else:
            # attempts_detail пуст (например, до фикса error.details)
            last_reason = r.get("error", "")
        reasons_by_request[normalize(last_reason)] += 1

    # --- разбивка ПО ПОПЫТКАМ (для диагностики) ---
    reasons_by_attempt: Counter[str] = Counter()
    for r in failed:
        for d in (r.get("attempts_detail") or []):
            reasons_by_attempt[normalize(d.get("reason", ""))] += 1

    result = {
        "file": path,
        "total": total,
        "n_valid": n_valid,
        "n_failed": n_failed,
        "final_success_rate": m.get("final_success_rate", n_valid / total),
        "reasons_by_request": reasons_by_request,
        "reasons_by_attempt": reasons_by_attempt,
        "n_with_details": sum(1 for r in failed if r.get("attempts_detail")),
    }

    if verbose:
        print(f"Файл: {path}")
        print(f"Всего запросов: {total}")
        print(f"Валидных: {n_valid} ({n_valid / total * 100:.1f}%)")
        print(f"Упавших: {n_failed} ({n_failed / total * 100:.1f}%)")
        print(f"Из них с заполненным attempts_detail: "
              f"{result['n_with_details']} / {n_failed}")
        print()

        # Таблица для README
        print("## Для README (по запросам)\n")
        print("| Причина | Кол-во | Доля от всех запросов |")
        print("|---|---|---|")
        for reason, n in reasons_by_request.most_common():
            print(f"| {reason} | {n} | {n / total * 100:.1f}% |")
        print(f"| **Итого упавших** | **{sum(reasons_by_request.values())}** | "
              f"**{sum(reasons_by_request.values()) / total * 100:.1f}%** |")
        print()

        # Диагностика: по попыткам
        print("## Диагностика (по попыткам, включая 2-ю и 3-ю)\n")
        print("| Причина | Кол-во попыток |")
        print("|---|---|")
        for reason, n in reasons_by_attempt.most_common():
            print(f"| {reason} | {n} |")
        print(f"| **Итого попыток** | **{sum(reasons_by_attempt.values())}** |")
        print()

        # Прочее — раскрываем, чтобы не потерять незнакомые причины
        other = [r for r in failed
                 if not (r.get("attempts_detail")) or
                    normalize((r["attempts_detail"][-1]["reason"]
                               if r["attempts_detail"] else r.get("error", ""))) == "Прочее"]
        if other:
            print(f"## Что попало в «Прочее» ({len(other)} запросов)\n")
            for r in other[:10]:
                details = r.get("attempts_detail") or []
                last_reason = details[-1]["reason"] if details else r.get("error", "")
                print(f"  request_id={r['request_id']}: {last_reason[:120]}")
            if len(other) > 10:
                print(f"  ... и ещё {len(other) - 10}")
        print()

    return result


def main() -> None:
    paths = sys.argv[1:] or glob.glob("outputs/exp_*/*.json")
    if not paths:
        print("Укажите путь к stats_*.json", file=sys.stderr)
        sys.exit(1)

    for path in paths:
        analyze_file(path)
        print("=" * 70)


if __name__ == "__main__":
    main()