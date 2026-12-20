#!/usr/bin/env python3
"""Считает долю запросов, у которых `build_context` обрезал reviews."""
import json

from run_batch import build_context, SYSTEM_PROMPT


def main() -> None:
    items = [
        json.loads(line)
        for line in open("benchmark.jsonl", encoding="utf-8")
        if line.strip()
    ]
    n = len(items)
    truncated = 0
    dropped_all: list[int] = []
    total_orig = 0
    total_kept = 0
    empty_after = 0  # запросы, где не осталось ни одного отзыва

    for item in items:
        orig_n = len(item["reviews"])
        total_orig += orig_n

        # build_context мутирует item['reviews'] — работаем с копией
        item_copy = dict(item)
        item_copy["reviews"] = list(item["reviews"])
        build_context(SYSTEM_PROMPT, item_copy, 1500, 512)
        kept_n = len(item_copy["reviews"])
        total_kept += kept_n

        dropped = orig_n - kept_n
        if dropped > 0:
            truncated += 1
            dropped_all.append(dropped)
        if kept_n == 0:
            empty_after += 1

    print(f"Всего запросов:           {n}")
    print(f"Усечённых (dropped > 0):  {truncated} ({truncated/n*100:.1f}%)")
    print(f"Целых:                    {n - truncated} ({(n-truncated)/n*100:.1f}%)")
    print(f"Полностью без отзывов:    {empty_after} ({empty_after/n*100:.1f}%)")
    print(f"Отзывов на входе:         {total_orig} "
          f"(в среднем {total_orig/n:.1f} на запрос)")
    print(f"Отзывов в контексте:      {total_kept} "
          f"(в среднем {total_kept/n:.1f} на запрос)")
    if dropped_all:
        print(f"Среди усечённых: среднее выкинуто "
              f"{sum(dropped_all)/len(dropped_all):.1f}, "
              f"максимум {max(dropped_all)}")


if __name__ == "__main__":
    main()