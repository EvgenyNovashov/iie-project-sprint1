#!/usr/bin/env python3
"""Сравнение с моделью через OpenRouter API.

Использование:
    python compare_api.py --data dev.jsonl --output-dir outputs/api_compare
    python compare_api.py --data dev.jsonl --max-tokens 500 --concurrency 1
"""
import argparse
import asyncio
import json
import os
import time
from functools import partial
from pathlib import Path

import openai
from openai import AsyncOpenAI

from run_batch import (
    MAX_ATTEMPTS,
    LLMResult,
    ResponseValidationError,
    evaluate_reliability,
    load_requests,
)


API_MODEL = "nvidia/nemotron-3.5-lightning:free"
MAX_HTTP_RETRIES = 3          # 1 + 2 повтора
BACKOFF_BASE_SEC = 2          # 2, 4, 8 секунд
COST_INPUT_PER_1M_RUB = 20.0
COST_OUTPUT_PER_1M_RUB = 60.0


def make_client() -> AsyncOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY не задан")
    return AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        max_retries=0,        # ретраим сами — с явным backoff
        timeout=120.0,
    )


async def request_json_api(
    client: AsyncOpenAI,
    model_id: str,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    max_token: int,
    messages: list[dict[str, str]],
) -> LLMResult:
    """Запрос к API.

    - 429 / 5xx: retry с экспоненциальным backoff (2, 4, 8 с), до 3 попыток.
    - 400 Bad Request: fail fast — не ретраим.
    - Токены прикрепляются к исключению при обрыве/пустом ответе —
      чтобы попасть в stats (ревьюер: «по usage всех ответов»).
    """
    last_error = None
    response = None

    for http_attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            response = await client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_token,
                extra_body={
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                    "reasoning": {"enabled": False}
                },
            )
            break
        except openai.BadRequestError as error:
            # 400 — клиентская ошибка, ретраить бессмысленно
            raise ResponseValidationError(
                f"API 400 Bad Request: {error}"
            ) from error
        except (openai.RateLimitError, openai.APIStatusError) as error:
            status = getattr(error, "status_code", None)
            is_retryable = isinstance(error, openai.RateLimitError) or (
                status is not None and 500 <= status < 600
            )
            if not is_retryable:
                raise
            if http_attempt >= MAX_HTTP_RETRIES:
                raise ResponseValidationError(
                    f"API HTTP {status} after {MAX_HTTP_RETRIES} retries: {error}"
                ) from error
            delay = BACKOFF_BASE_SEC ** http_attempt
            print(f"[api retry] attempt={http_attempt}/{MAX_HTTP_RETRIES} "
                  f"status={status} sleep={delay}s")
            await asyncio.sleep(delay)
            last_error = error
    else:
        raise ResponseValidationError(
            f"API failed after {MAX_HTTP_RETRIES} retries: {last_error}"
        )

    choice = response.choices[0]
    content = choice.message.content or ""

    if response.usage is not None:
        prompt_tokens = response.usage.prompt_tokens or 0
        completion_tokens = response.usage.completion_tokens or 0
    else:
        prompt_tokens = 0
        completion_tokens = 0
        print("[api warn] response.usage is None — tokens counted as 0")

    if choice.finish_reason == "length":
        exc = ResponseValidationError(
            "Ответ оборвался из-за ограничения max_tokens"
        )
        exc.prompt_tokens = prompt_tokens
        exc.completion_tokens = completion_tokens
        raise exc

    if not content:
        exc = ResponseValidationError("Модель вернула пустой ответ")
        exc.prompt_tokens = prompt_tokens
        exc.completion_tokens = completion_tokens
        raise exc

    return LLMResult(
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


async def run(args) -> None:
    requests = load_requests(args.data)
    client = make_client()

    request_fn = partial(
        request_json_api,
        client,
        API_MODEL,
        args.temperature,
        args.top_p,
        args.top_k,
        args.repetition_penalty,
        args.max_tokens,
    )

    print(f"Модель:       {API_MODEL}")
    print(f"Датасет:      {args.data} ({len(requests)} запросов)")
    print(f"Параметры:    temperature={args.temperature}, top_p={args.top_p}, "
          f"top_k={args.top_k}, repetition_penalty={args.repetition_penalty}, "
          f"max_tokens={args.max_tokens}")
    print(f"concurrency:  {args.concurrency}")
    print(f"MAX_ATTEMPTS: {MAX_ATTEMPTS}")
    print(f"HTTP retries: {MAX_HTTP_RETRIES} (backoff {BACKOFF_BASE_SEC}^attempt)")
    print(f"Прайс:        {COST_INPUT_PER_1M_RUB} ₽/1M input, "
          f"{COST_OUTPUT_PER_1M_RUB} ₽/1M output")

    started = time.perf_counter()
    metrics = await evaluate_reliability(
        requests=requests,
        request_fn=request_fn,
        max_attempts=MAX_ATTEMPTS,
        concurrency=args.concurrency,
    )
    elapsed = time.perf_counter() - started

    n = metrics["total_requests"]
    total_input = metrics.get("total_prompt_tokens", 0)
    total_output = metrics.get("total_completion_tokens", 0)
    attempts = metrics.get("total_generation_attempts", 0)

    # Проверка: не превышает ли output лимит max_tokens × attempts
    max_possible_output = n * MAX_ATTEMPTS * args.max_tokens
    if total_output > max_possible_output:
        print(f"[warn] output_tokens={total_output} > "
              f"max_possible={max_possible_output} "
              f"(n={n} × attempts={MAX_ATTEMPTS} × max_tokens={args.max_tokens})")

    cost_input = total_input / 1_000_000 * COST_INPUT_PER_1M_RUB
    cost_output = total_output / 1_000_000 * COST_OUTPUT_PER_1M_RUB
    cost_total = cost_input + cost_output
    cost_per_1000 = cost_total * 1000 / n if n else 0.0
    throughput = n / elapsed if elapsed > 0 else 0.0

    payload = {
        "model": API_MODEL,
        "params": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "max_tokens": args.max_tokens,
        },
        "concurrency": args.concurrency,
        "max_attempts": MAX_ATTEMPTS,
        "http_retries": MAX_HTTP_RETRIES,
        "backoff_base_sec": BACKOFF_BASE_SEC,
        "elapsed_sec": round(elapsed, 3),
        "throughput_req_per_sec": round(throughput, 3),
        "cost_input_rub": round(cost_input, 2),
        "cost_output_rub": round(cost_output, 2),
        "cost_total_rub": round(cost_total, 2),
        "cost_per_1000_rub": round(cost_per_1000, 2),
        "cost_input_per_1m_rub": COST_INPUT_PER_1M_RUB,
        "cost_output_per_1m_rub": COST_OUTPUT_PER_1M_RUB,
        **metrics,
    }

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_dir) / "stats_api.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Сохранено: {out_path}")
    print(f"valid_rate={metrics['final_success_rate']*100:.1f}% "
          f"({round(metrics['final_success_rate']*n)}/{n})")
    print(f"attempts={attempts} ({attempts/n:.2f} на запрос)")
    print(f"input_tokens={total_input}, output_tokens={total_output}")
    print(f"cost={cost_per_1000:.2f} ₽/1000 карточек "
          f"(input={cost_input:.2f}, output={cost_output:.2f} ₽)")
    print(f"throughput={throughput:.2f} req/s, elapsed={elapsed:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Прогон API-сравнения через OpenRouter"
    )
    parser.add_argument(
        "--data", default="dev.jsonl",
        help="Путь к JSONL с карточками (по умолчанию dev.jsonl)"
    )
    parser.add_argument("--output-dir", default="outputs/api_compare")
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="1 = последовательно (рекомендуется для API); 0 недопустим"
    )
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=500)
    args = parser.parse_args()

    if args.concurrency < 1:
        raise SystemExit(
            f"concurrency must be >= 1 (получили {args.concurrency}); "
            "0 заблокирует Semaphore навсегда"
        )

    asyncio.run(run(args))


if __name__ == "__main__":
    main()