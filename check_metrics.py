#!/usr/bin/env python3
"""CLI для sweep'а параметров модели через vLLM/OpenRouter.

Примеры:

    # одномерный sweep по max_tokens, датасет по умолчанию dev.jsonl
    python check_metrics.py --max-tokens 550 600 650

    # другой датасет
    python check_metrics.py --data eval.jsonl --max-tokens 550 600

    # двумерный sweep
    python check_metrics.py --data dev.jsonl \
        --temperature 0.3 0.7 --max-tokens 512 600 --concurrency 32

    # dry-run без загрузки датасета
    python check_metrics.py --max-tokens 550 600 --dry-run
"""
import argparse
import asyncio
import itertools
from pathlib import Path

from run_batch import load_requests, sweep



def build_grid(args) -> list[dict]:
    fields: list[tuple[str, list]] = []
    if args.temperature is not None:
        fields.append(("temperature", args.temperature))
    if args.top_p is not None:
        fields.append(("top_p", args.top_p))
    if args.top_k is not None:
        fields.append(("top_k", args.top_k))
    if args.repetition_penalty is not None:
        fields.append(("repetition_penalty", args.repetition_penalty))
    if args.max_tokens is not None:
        fields.append(("max_tokens", args.max_tokens))

    if not fields:
        # baseline-only режим: один прогон на DEFAULTS из sweep
        return [{}]

    keys = [k for k, _ in fields]
    value_lists = [vs for _, vs in fields]
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


async def _run(args) -> None:
    configs = build_grid(args)

    print(f"Датасет:     {args.data}")
    print(f"Конфигураций: {len(configs)}")
    for i, cfg in enumerate(configs):
        print(f"  [{i:02d}] {cfg}")
    print(f"concurrency: {args.concurrency}")
    print(f"output_dir:  {args.output_dir}")

    if args.dry_run:
        print("dry-run: датасет не читаем, ничего не запускаем")
        return

    requests = load_requests(args.data)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    await sweep(
        configs,
        requests=requests,
        concurrency=args.concurrency,
        output_dir=args.output_dir,
        cost_per_hour=args.cost_per_hour,   # ← этого не хватает
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep параметров модели через evaluate_reliability"
    )
    parser.add_argument(
        "--data", default="dev.jsonl",
        help="Путь к JSONL-файлу с запросами (по умолчанию dev.jsonl)"
    )
    parser.add_argument("--temperature", type=float, nargs="+")
    parser.add_argument("--top-p", type=float, nargs="+")
    parser.add_argument("--top-k", type=int, nargs="+")
    parser.add_argument("--repetition-penalty", type=float, nargs="+")
    parser.add_argument("--max-tokens", type=int, nargs="+")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Только вывести список конфигураций и выйти"
    )
    parser.add_argument("--cost-per-hour", type=float, default=65.0,
                    help="Стоимость GPU-часа, ₽ (для cost_vllm_per_1000_rub)")
    args = parser.parse_args()

    asyncio.run(_run(args))


if __name__ == "__main__":
    main()