import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable
from functools import partial
from typing import Any
import time

import gc
import torch
from transformers import AutoTokenizer

import httpx
#from openai import OpenAI

import asyncio
from openai import AsyncOpenAI

import statistics


MAX_ATTEMPTS = 3

# Загружаем API-ключ из переменной окружения
openrouter_api_key = os.getenv("OPENROUTER_API_KEY") or "EMPTY"

if not openrouter_api_key:
    raise RuntimeError(
        "Переменная окружения OPENROUTER_API_KEY не задана"
    )

# Настраиваем логирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("json_reliability")


# base_url = "https://openrouter.ai/api/v1"
base_url = "http://localhost:8000/v1" 


# openrouter_client = OpenAI(
#     base_url=base_url,
#     api_key=openrouter_api_key,
#     max_retries=2,
#     timeout=30.0,
# )

openrouter_client = AsyncOpenAI(
    base_url=base_url,
    api_key=openrouter_api_key,
    max_retries=2,
    timeout=60.0,
)

Message = dict[str, str]
RequestFn = Callable[[list[Message]], str]

EXPECTED_FIELDS = {
    "product_id",
    "description",
    "pros",
    "cons",
    "tags"
}

SYSTEM_PROMPT = """
Ты анализируешь отзывы на товар.

Верни только валидный JSON, без markdown, без code fence, без пояснений:
- product_id: совпадает с товаром на входе
- description: краткое описание товара, два или три предложения, из полей title, category, attributes, нельзя брать описание из отзывов в поле reviews
- pros: Блок «плюсы» показывает несколько пунктов, список из двух–пяти непустых строк
- cons: Блок «минусы» показывает один–три пункта, список из одной–трёх непустых строк
- tags: Теги для поиска, нужно несколько, список из трёх–восьми непустых строк
Ниже пример JSON:
{
  "product_id": "P-1001",
  "description": "Компактные внутриканальные наушники с Bluetooth 5.3 и защитой IPX4. Держат заряд до 24 часов и надёжно сидят при активном движении.",
  "pros": ["Чистый звук", "Удобная посадка", "Долгое время работы"],
  "cons": ["Быстро разряжаются на морозе"],
  "tags": ["наушники", "беспроводные", "спорт", "IPX4", "Bluetooth 5.3"]
}
""".strip()

TEST_REQUESTS = [
{"product_id": "P-0027", 
"title": "Пылесос Klin Eco", 
"category": "Бытовая техника / Пылесосы", 
"attributes": {"бренд": "Klin", 
"тип": "с контейнером", 
"мощность всасывания": "220 Вт", 
"объём контейнера": "2 л", 
"время работы": "60 мин", 
"вес": "1.5 кг"}, 
"reviews": ["Что могу сказать: Щётка забивается волосами, чистить неудобно", "Насадки удобные, под мебель достаёт легко", "Купил на замену старому. Работает тихо, ребёнка не будит", "Контейнер вытряхивается быстро, руки чистые", "Что могу сказать: Работает тихо, ребёнка не будит", "Пользуюсь каждый день. Насадки удобные, под мебель достаёт легко", "Брал для себя. Лёгкий, руку не устаёт держать", "Насадки удобные, под мебель достаёт легко", "Пользуюсь пару недель. Контейнер вытряхивается быстро, руки чистые", "Брал для себя. Собирает шерсть кота без проблем", "Брали на дачу, для нечастой уборки годится", "Что могу сказать: Работает тихо, ребёнка не будит", "Заказывал на подарок. Работает тихо, ребёнка не будит", "Пользуюсь месяц. Работает тихо, ребёнка не будит", "Купил на замену старому. Насадки удобные, под мебель достаёт легко"]}
]

class ResponseValidationError(ValueError):
    """Ошибка парсинга или проверки ответа модели."""

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
# model_id = "nvidia/nemotron-3-ultra-550b-a55b:free"
   

if "model" not in globals():
    tokenizer = AutoTokenizer.from_pretrained(model_id)
else:
    print("Модель уже загружена")


def count_tokens(text: str) -> int:
    """Число токенов в тексте по токенайзеру нашей модели."""
    return len(tokenizer(text)["input_ids"])   

def build_context(system_prompt, user_content, context_limit, response_reserve):
    limit = context_limit - count_tokens(system_prompt) - response_reserve

    # data =  json.load(user_content)
    data =  user_content
    data_without_reviews = {k: v for k, v in data.items() if k != "reviews"}
    json_str = json.dumps(data_without_reviews, ensure_ascii=False, separators=(',', ':'))
    total = count_tokens(json_str)
    review_limit = []
    for review in reversed(data['reviews']):
        message_tokens = count_tokens(review)
        if total + message_tokens < limit:
            total += message_tokens
            review_limit.insert(0, review)
        else:
            break

    data['reviews'] = review_limit  
     
    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": f"Карточка товара:\n{data}",
        },
    ]

async def request_json(
    client: AsyncOpenAI,
    model_id: str,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    max_token: int,
    messages: list[Message],
) -> str:


    # temperature=1.0, top_p=1.0, top_k=0 (что означает «рассматривать все токены»), repetition_penalty=1.0

    response = await client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_token,
        extra_body={
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
        }
    )

    choice = response.choices[0]
    content = choice.message.content

    if response.usage is not None:
        logger.info(
            "API response: model=%s finish_reason=%s prompt_tokens=%d completion_tokens=%d",
            model_id, choice.finish_reason,
            response.usage.prompt_tokens, response.usage.completion_tokens,
        )
    else:
        logger.info(
            "API response: model=%s finish_reason=%s usage=unknown",
            model_id, choice.finish_reason,
        )

    if choice.finish_reason == "length":
        raise ResponseValidationError("Ответ оборвался из-за ограничения max_tokens")
    if not content:
        raise ResponseValidationError("Модель вернула пустой ответ")
    return content

def count_sentences(text: str) -> int:
    """Число предложений в тексте.

    Точка внутри числа (например, «1.5») концом предложения не считается:
    регулярка режет по [.!?], только если следующий символ — не цифра.
    """
    return len([s for s in re.split(r"[.!?]+(?!\d)", text) if s.strip()])    

def parse_and_validate(content: str) -> dict[str, str]:
    """Распарсить JSON и проверить контракт ответа.

    Аргументы:
        content: строка, полученная от модели.

    Возвращает:
        Проверенный словарь с результатом.

    Исключения:
        ResponseValidationError: ответ не прошёл проверку.
    """
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise ResponseValidationError(
            f"Ответ не является корректным JSON: {error.msg}"
        ) from error

    if not isinstance(data, dict):
        raise ResponseValidationError(
            "На верхнем уровне должен находиться JSON-объект"
        )

    received_fields = set(data) # превращаем в множество для проверки ключей в справочнике
    missing_fields = EXPECTED_FIELDS - received_fields # проверка обязательных полей
    unexpected_fields = received_fields - EXPECTED_FIELDS # проверка на новые поля 

    if missing_fields: # проверка обязательных полей
        raise ResponseValidationError(
            "Отсутствуют обязательные поля: "
            f"{sorted(missing_fields)}"
        )

    if unexpected_fields: # проверка на новые поля 
        raise ResponseValidationError(
            "Получены лишние поля: "
            f"{sorted(unexpected_fields)}"
        )

    product_id = data["product_id"]
    description = data["description"]
    pros = data["pros"]
    cons = data["cons"]
    tags = data["tags"]
    

    # --------------------- Прверка product_id ----------------------------
    if not isinstance(product_id, str): # проверяеми тип поля 
        raise ResponseValidationError(
            "Поле product_id должно быть строкой"
        )
    
    if not product_id:
        raise ResponseValidationError(
            "Поле product_id не должно быть пустым"
        )
    # ---------------------------------------------------------------------

    # --------------------- Проверка description --------------------------
    if not isinstance(description, str): # проверяеми тип поля 
        raise ResponseValidationError(
            "Поле description должно быть строкой"
        )
    
    if not description:
        raise ResponseValidationError(
            "Поле description не должно быть пустым"
        )
    
    description = description.strip()


    # 2–5 предложений по контракту SYSTEM_PROMPT
    n_sentences = count_sentences(description)
    if not (2 <= n_sentences <= 5):
        raise ResponseValidationError(
            f"Поле description должно содержать 2–5 предложений, "
            f"получено {n_sentences}"
        )
    # ---------------------------------------------------------------------
    
    # ---------------------------- Проверка pros --------------------------
    if not isinstance(pros, list):
        raise ResponseValidationError(
            "Поле pros должно быть list"
        )

    if not pros:
        raise ResponseValidationError(
            "Поле pros не должно быть пустым"
        )
    # ---------------------------------------------------------------------

    # ---------------------------- Проверка cons --------------------------
    if not isinstance(cons, list):
        raise ResponseValidationError(
            "Поле cons должно быть list"
        )

    if not cons:
        raise ResponseValidationError(
            "Поле cons не должно быть пустым"
        )
    # ---------------------------------------------------------------------

    # ---------------------------- Проверка tags --------------------------
    if not isinstance(tags, list):
        raise ResponseValidationError(
            "Поле cons должно быть list"
        )

    if not tags:
        raise ResponseValidationError(
            "Поле tags не должно быть пустым"
        )
    # ---------------------------------------------------------------------

    return {  
        "product_id": product_id,
        "description": description,
        "pros": pros,
        "cons": cons,
        "tags": tags,
    }

async def get_json_response(
    user_request: str,
    request_fn: RequestFn,
    request_id: int | str,
    max_attempts: int = MAX_ATTEMPTS,
) -> tuple[dict[str, str], int]:
    if max_attempts < 1:
        raise ValueError("max_attempts должен быть не меньше 1")

    messages = build_context(SYSTEM_PROMPT, user_request, 1500, 512)
    errors: list[dict[str, Any]] = []
    last_content: str | None = None

    for attempt in range(1, max_attempts + 1):
        content: str | None = None
        logger.info("request_id=%s attempt=%d/%d", request_id, attempt, max_attempts)
        try:
            content = await request_fn(messages)
            last_content = content
            data = parse_and_validate(content)
            logger.info(
                "request_id=%s validation=success attempt=%d product_id=%s",
                request_id, attempt, data["product_id"],
            )
            return data, attempt
        except ResponseValidationError as error:
            logger.warning(
                "request_id=%s validation=failed attempt=%d reason=%s",
                request_id, attempt, error,
            )
            errors.append({
                "attempt": attempt,
                "reason": str(error),
                "content": content,
            })
            if attempt == max_attempts:
                break
            if content is not None:
                messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    "Предыдущий ответ не прошёл проверку. "
                    f"Причина: {error}. "
                    "Исправь ответ и верни только валидный JSON, без markdown, "
                    "без code fence, без пояснений, количесво предложений в поле description от 2 до 4"
                    "с полями product_id, description, pros, cons, tags"
                ),
            })

    error = ResponseValidationError(
        f"Не удалось получить корректный ответ за {max_attempts} попытки"
    )
    error.details = errors
    error.last_content = last_content
    raise error


async def _process_one(
    sem: asyncio.Semaphore,
    request_id: int,
    user_request: str,
    request_fn: RequestFn,
    max_attempts: int,
) -> dict[str, Any]:
    async with sem:
        started = time.perf_counter()
        try:
            data, attempt = await get_json_response(
                user_request=user_request,
                request_fn=request_fn,
                request_id=request_id,
                max_attempts=max_attempts,
            )
            latency = time.perf_counter() - started
            logger.info(
                "request_id=%d result=success attempt=%d "
                "product_id=%s latency=%.3fs",
                request_id, attempt, data["product_id"], latency,
            )
            return {
                "request_id": request_id,
                "request": user_request,
                "success": True,
                "attempt": attempt,
                "data": data,
                "latency_sec": latency,
            }
        except ResponseValidationError as error:
            latency = time.perf_counter() - started
            logger.error(
                "request_id=%d result=failed attempts=%d "
                "reason=%s latency=%.3fs",
                request_id, max_attempts, error, latency,
            )
            return {
                "request_id": request_id,
                "request": user_request,
                "success": False,
                "error": str(error),
                "attempts_detail": getattr(error, "details", []),
                "last_content": getattr(error, "last_content", None),
                "latency_sec": latency,
            }
        except Exception as error:
            logger.exception(
                "request_id=%d result=error type=%s reason=%s "
                "latency=%.3fs",
                request_id, type(error).__name__, error, latency,
            )
            return {
                "request_id": request_id,
                "request": user_request,
                "success": False,
                "error": f"{type(error).__name__}: {error}",
                "attempts_detail": [],
                "last_content": None,
                "latency_sec": latency,
            }


async def evaluate_reliability(
    requests: list[str],
    request_fn: RequestFn,
    max_attempts: int = MAX_ATTEMPTS,
    concurrency: int = 64,
    predictions_path: str | None = None,
) -> dict[str, Any]:
    if not requests:
        raise ValueError("Список requests не должен быть пустым")

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        _process_one(sem, request_id, user_request, request_fn, max_attempts)
        for request_id, user_request in enumerate(requests, start=1)
    ]
    results = await asyncio.gather(*tasks)

    # --- агрегация (детерминированная, в исходном порядке) ---
    success_by_attempt: Counter[int] = Counter()
    failed_requests: list[dict[str, Any]] = []

    for r in results:
        if r["success"]:
            success_by_attempt[r["attempt"]] += 1
        else:
            failed_requests.append({
                "request_id": r["request_id"],
                "request": r["request"],
                "error": r["error"],
                "attempts_detail": r.get("attempts_detail", []),
                "last_content": r.get("last_content"),
            })


    # --- latency по всем запросам (и успешным, и упавшим) ---
    latencies = [r["latency_sec"] for r in results]
    avg_latency = statistics.fmean(latencies) if latencies else 0.0
    p50_latency = statistics.median(latencies) if latencies else 0.0
    # P95: 95-й процентиль. quantiles(n=20) возвращает 19 точек —
    # индекс 18 соответствует 95-му процентилю (19/20 = 0.95).
    if len(latencies) >= 20:
        p95_latency = statistics.quantiles(latencies, n=20)[18]
    else:
        p95_latency = max(latencies) if latencies else 0.0

    logger.info(
        "latency: avg=%.3fs p50=%.3fs p95=%.3fs (n=%d)",
        avg_latency, p50_latency, p95_latency, len(latencies),
    )
    # -----------------------------------------------------------

    total_requests = len(requests)
    cumulative_successes = 0
    success_rate_by_attempt: dict[int, float] = {}

    logger.info("=" * 70)
    logger.info("Накопительный success_rate")
    for attempt in range(1, max_attempts + 1):
        cumulative_successes += success_by_attempt[attempt]
        success_rate = cumulative_successes / total_requests
        success_rate_by_attempt[attempt] = success_rate
        logger.info(
            "После попытки %d: %.2f (%d/%d)",
            attempt, success_rate, cumulative_successes, total_requests,
        )

    recovered_after_correction = sum(
        success_by_attempt[a] for a in range(2, max_attempts + 1)
    )
    failed_count = len(failed_requests)
    final_success_rate = cumulative_successes / total_requests
    total_generation_attempts = sum(
        a * success_by_attempt[a] for a in range(1, max_attempts + 1)
    ) + failed_count * max_attempts

    logger.info("=" * 70)
    logger.info("Итоги эксперимента")
    logger.info("Всего обращений: %d", total_requests)
    logger.info("Успешно с первой попытки: %d", success_by_attempt[1])
    logger.info("Исправлено после корректирующих повторов: %d", recovered_after_correction)
    logger.info("Перешло к fallback-сценарию: %d", failed_count)
    logger.info("Всего попыток генерации: %d", total_generation_attempts)
    logger.info("Итоговый success_rate: %.2f", final_success_rate)


    if predictions_path is not None:
            write_predictions(
                results,
                predictions_path,
                expected_count=len(requests),
            )

    return {
        "total_requests": total_requests,
        "success_by_attempt": {
            a: success_by_attempt[a] for a in range(1, max_attempts + 1)
        },
        "success_rate_by_attempt": success_rate_by_attempt,
        "recovered_after_correction": recovered_after_correction,
        "failed_count": failed_count,
        "failed_requests": failed_requests,
        "total_generation_attempts": total_generation_attempts,
        "final_success_rate": final_success_rate,
        "avg_latency_sec": round(avg_latency, 3),
        "p50_latency_sec": round(p50_latency, 3),
        "p95_latency_sec": round(p95_latency, 3),
    }


logger.info("Выбрана модель: %s", model_id)

def load_requests(path: str) -> list[dict[str, Any]]:
    """Прочитать датасет из JSONL-файла."""
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if not items:
        raise ValueError(f"Файл {path} пуст или не содержит JSON-строк")
    logger.info("Загружено запросов из %s: %d", path, len(items))
    return items


def write_predictions(
    results: list[dict[str, Any]],
    path: str,
    expected_count: int | None = None,
) -> None:
    """Записать результаты ВСЕХ запросов в JSONL (по строке на вход).

    Успешные — как есть, поля из `data`.
    Неуспешные — с пустыми полями + `error`, чтобы было видно,
    какой product_id не прошёл валидацию.

    expected_count — если передан, проверяет, что число строк совпало
    с числом входов (sanity-check).
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    written_ok = 0
    written_failed = 0

    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            if r["success"]:
                payload = r["data"]
                written_ok += 1
            else:
                # product_id сохраняем из исходного запроса — иначе
                # потом не понять, на каком товаре упали
                payload = {
                    "product_id": (r.get("request") or {}).get("product_id"),
                    "description": None,
                    "pros": [],
                    "cons": [],
                    "tags": [],
                    "error": r.get("error", "unknown"),
                }
                written_failed += 1

            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    total = written_ok + written_failed
    logger.info(
        "predictions written: path=%s total=%d ok=%d failed=%d",
        path, total, written_ok, written_failed,
    )

    if expected_count is not None and total != expected_count:
        logger.error(
            "ПРЕДУПРЕЖДЕНИЕ: записано %d строк, ожидалось %d",
            total, expected_count,
        )

async def sweep(
    param_configs: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    concurrency: int = 64,
    output_dir: str = ".",
) -> None:
    """Прогоняет наборы параметров через evaluate_reliability.

    param_configs: список словарей, каждый — набор параметров модели.
        Примеры:
            [{"max_tokens": 550}, {"max_tokens": 600}]
            [{"temperature": 0.3, "max_tokens": 512},
             {"temperature": 0.7, "max_tokens": 512}]
        Не указанные поля берутся из DEFAULTS.
    """
    DEFAULTS = {
        "temperature": 0.3,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "max_tokens": 512,
    }

    for idx, cfg in enumerate(param_configs):
        params = {**DEFAULTS, **cfg}

        request_fn = partial(
            request_json,
            openrouter_client,
            model_id,
            params["temperature"],
            params["top_p"],
            params["top_k"],
            params["repetition_penalty"],
            params["max_tokens"],
        )

        started = time.perf_counter()

        # Имя файла содержит все параметры — потом легко найти нужный
        tag = "_".join(f"{k}={v}" for k, v in params.items())
        filename = os.path.join(output_dir, f"stats_{idx:02d}_{tag}.json")

        metrics = await evaluate_reliability(
            requests=requests,
            request_fn=request_fn,
            max_attempts=MAX_ATTEMPTS,
            concurrency=concurrency,
            predictions_path=os.path.join(output_dir, f"predictions_{idx:02d}_{tag}.jsonl"),
        )
        elapsed = time.perf_counter() - started


        summary = (
            f"params={params} | concurrency={concurrency} | "
            f"time={elapsed:6.1f}s | "
            f"success={metrics['final_success_rate']:.2f} | "
            f"attempts={metrics['total_generation_attempts']}"
        )

        payload = {
            "data_path": None,   # заполним ниже, если захотите
            "params": params,
            "concurrency": concurrency,
            "elapsed_sec": round(elapsed, 3),
            "summary": summary,
            **metrics,
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info("saved %s", filename)

