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

# было:  - description: краткое описание товара, два или три предложения, из полей title, category, attributes, нельзя брать описание из отзывов в поле reviews
#        - description: описание товара из 3–4 предложений, 120–700 символов, из полей title, category, attributes, нельзя брать описание из отзывов в поле reviews
#        - tags: Теги для поиска, нужно несколько, список из трёх–восьми непустых строк
#          "description": "Наушники с Bluetooth 5.3 и защитой IPX4. Держат заряд до 24 часов без подзарядки. Мягкие амбушюры не давят на уши даже при долгом ношении. Подойдут для спорта и повседневного использования.",
# SYSTEM_PROMPT = """
# Ты анализируешь отзывы на товар.

# Верни только валидный JSON, без markdown, без code fence, без пояснений:
# - product_id: совпадает с товаром на входе. НЕ копируй <ID товара> из примера.
# - description: описание товара из 3–4 предложений (не больше 5),
#   каждое предложение заканчивается точкой. 120–700 символов.
#   Из полей title, category, attributes. Нельзя брать описание
#   из отзывов в поле reviews.
# - pros: 3–4 пункта, не больше 5 и не меньше 2
# - cons: 1–2 пункта, не больше 3 и не меньше 1
# - tags: 5–6 тегов для поиска. Строго не больше 8. 9+ тегов запрещено.
# - В ответе только 5 полей: product_id, description, pros, cons, tags.
#   НЕ добавляй поля из attributes как отдельные ключи JSON.

# Ниже пример JSON:
# {
#   "product_id": "<ID товара>",
#   "description": "Наушники с Bluetooth 5.3 и защитой IPX4. Держат заряд до 24 часов без подзарядки. Мягкие амбушюры не давят на уши даже при долгом ношении. Подойдут для спорта и повседневного использования.",
#   "pros": ["Чистый звук", "Удобная посадка", "Долгое время работы"],
#   "cons": ["Быстро разряжаются на морозе"],
#   "tags": ["наушники", "беспроводные", "спорт", "IPX4", "Bluetooth 5.3", "гарнитура", "вкладыши"]
# }
# """.strip()

SYSTEM_PROMPT = """
Ты анализируешь отзывы на товар.

Верни только валидный JSON, без markdown, без code fence, без пояснений:
- product_id: совпадает с товаром на входе. НЕ копируй <ID товара> из примера.
- description: описание товара из 3–4 предложений (не больше 5),
  каждое предложение заканчивается точкой. 120–700 символов.
  Из полей title, category, attributes. Нельзя брать описание
  из отзывов в поле reviews.
- pros: 3–4 пункта, не больше 5 и не меньше 2
- cons: 1–2 пункта, не больше 3 и не меньше 1
- tags: 3–5 тегов для поиска
- В ответе только 5 полей: product_id, description, pros, cons, tags.
  НЕ добавляй поля из attributes как отдельные ключи JSON.

Ниже пример JSON:
{
  "product_id": "<ID товара>",
  "description": "Наушники с Bluetooth 5.3 и защитой IPX4. Держат заряд до 24 часов без подзарядки. Мягкие амбушюры не давят на уши даже при долгом ношении. Подойдут для спорта и повседневного использования.",
  "pros": ["Чистый звук", "Удобная посадка", "Долгое время работы"],
  "cons": ["Быстро разряжаются на морозе"],
  "tags": ["наушники", "беспроводные", "спорт", "IPX4"]
}
""".strip()



# SYSTEM_PROMPT = """
# Ты анализируешь отзывы на товар.

# Верни только валидный JSON, без markdown, без code fence, без пояснений:
# - product_id: совпадает с товаром на входе. НЕ копируй <ID товара> из примера.
# - description: РОВНО 3–4 предложения, каждое заканчивается точкой.
#   Строго не больше 5. 6+ предложений запрещено. 120–700 символов.
#   Из полей title, category, attributes. Нельзя брать из reviews.
# - pros: РОВНО 3 пункта. Строго не больше 5. 6+ пунктов запрещено.
# - cons: 1–2 пункта. Строго не больше 3. 4+ пунктов запрещено.
# - tags: РОВНО 5–6 тегов. Строго не больше 8. 9+ тегов запрещено.
# - В ответе только 5 полей: product_id, description, pros, cons, tags.
#   НЕ добавляй поля из attributes как отдельные ключи JSON.

# Ниже пример JSON:
# {
#   "product_id": "<ID товара>",
#   "description": "Наушники с Bluetooth 5.3 и защитой IPX4. Держат заряд до 24 часов. Подойдут для спорта и повседневного использования.",
#   "pros": ["Чистый звук", "Удобная посадка", "Долгое время работы"],
#   "cons": ["Быстро разряжаются на морозе"],
#   "tags": ["наушники", "беспроводные", "спорт", "IPX4", "Bluetooth 5.3", "гарнитура"]
# }
# """.strip()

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


from dataclasses import dataclass

@dataclass
class LLMResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
# model_id = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
# model_id = "nvidia/nemotron-3-ultra-550b-a55b:free"
   

if "model" not in globals():
    tokenizer = AutoTokenizer.from_pretrained(model_id)
else:
    print("Модель уже загружена")


def count_tokens(text: str) -> int:
    """Число токенов в тексте по токенайзеру нашей модели."""
    return len(tokenizer(text)["input_ids"])   


def count_dialog_tokens(messages: list[Message]) -> int:
    """Число токенов в готовом диалоге (через chat_template модели).

    Использует tokenizer.apply_chat_template, чтобы учесть все
    служебные токены (im_start/im_end и т.п.).
    """
    try:
        result = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )
        if isinstance(result, dict):
            return len(result.get("input_ids", []))
        if hasattr(result, "input_ids"):
            return len(result.input_ids)
        return len(result)
    except Exception as error:
        logger.warning(
            "apply_chat_template failed (%s); fallback to plain concat",
            error,
        )
        rendered = "\n".join(m.get("content", "") for m in messages)
        return len(tokenizer(rendered)["input_ids"])


def trim_dialog(messages: list[Message], max_tokens: int) -> list[Message]:
    """Сокращает диалог до max_tokens, удаляя самые старые пары
    (assistant, user).

    Сохраняем:
    - messages[0]: system prompt
    - messages[1]: первый user (карточка товара)
    - последние N пар (assistant, user) в пределах бюджета
    """
    if count_dialog_tokens(messages) <= max_tokens:
        return messages

    if len(messages) <= 2:
        logger.warning(
            "dialog=%d tokens > budget=%d, но резать нечего "
            "(только system+user)",
            count_dialog_tokens(messages), max_tokens,
        )
        return messages

    head = messages[:2]   # system + user_initial
    tail = messages[2:]   # пары (assistant, user)

    while len(tail) >= 2 and count_dialog_tokens(head + tail) > max_tokens:
        tail = tail[2:]   # выкинуть старейшую пару

    if len(tail) == 1:    # одиночный assistant без user — выкинуть
        tail = []

    return head + tail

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
) -> LLMResult:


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
        prompt_tokens = response.usage.prompt_tokens or 0
        completion_tokens = response.usage.completion_tokens or 0
        logger.info(
            "API response: model=%s finish_reason=%s prompt_tokens=%d completion_tokens=%d",
            model_id, choice.finish_reason,
            prompt_tokens, completion_tokens,
        )
    else:
        prompt_tokens = 0
        completion_tokens = 0
        logger.info(
            "API response: model=%s finish_reason=%s usage=unknown",
            model_id, choice.finish_reason,
        )

    if choice.finish_reason == "length":
        exc = ResponseValidationError("Ответ оборвался из-за ограничения max_tokens")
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

def count_sentences(text: str) -> int:
    """Число предложений в тексте.

    Точка внутри числа (например, «1.5») концом предложения не считается:
    регулярка режет по [.!?], только если следующий символ — не цифра.
    """
    return len([s for s in re.split(r"[.!?]+(?!\d)", text) if s.strip()])    

def parse_and_validate(content: str, 
                       expected_product_id: str | None = None,) -> dict[str, str]:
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

    if expected_product_id is not None and product_id != expected_product_id: #Замечание1#
        raise ResponseValidationError(
            f"Поле product_id не совпадает с товаром на входе: "
            f"ожидалось {expected_product_id!r}, получено {product_id!r}"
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


    # 120–700 символов #Замечение1#
    n_chars = len(description)
    if not (120 <= n_chars <= 700):
        raise ResponseValidationError(
            f"Поле description должно содержать 120–700 символов, "
            f"получено {n_chars}"
        )
    # ---------------------------------------------------------------------
    
    # ---------------------------- Проверка pros --------------------------
    if not isinstance(pros, list):
        raise ResponseValidationError(
            "Поле pros должно быть list"
        )

    if not (2 <= len(pros) <= 5): #Замечение1#
        raise ResponseValidationError(
            f"Поле pros должно содержать 2–5 элементов, "
            f"получено {len(pros)}"
        )
    for i, item in enumerate(pros):
        if not isinstance(item, str) or not item.strip():
            raise ResponseValidationError(
                f"Поле pros[{i}] должно быть непустой строкой"
            )
    pros = [p.strip() for p in pros]
    # ---------------------------------------------------------------------

    # ---------------------------- Проверка cons --------------------------
    if not isinstance(cons, list):
        raise ResponseValidationError(
            "Поле cons должно быть list"
        )
    if not (1 <= len(cons) <= 3): #Замечение1#
        raise ResponseValidationError(
            f"Поле cons должно содержать 1–3 элемента, "
            f"получено {len(cons)}"
        )
    for i, item in enumerate(cons):
        if not isinstance(item, str) or not item.strip():
            raise ResponseValidationError(
                f"Поле cons[{i}] должно быть непустой строкой"
            )
    cons = [c.strip() for c in cons]
    # ---------------------------------------------------------------------

    # ---------------------------- Проверка tags --------------------------
    if not isinstance(tags, list):
        raise ResponseValidationError(
            "Поле cons должно быть list"
        )
    if not (3 <= len(tags) <= 8): #Замечение1#
        raise ResponseValidationError(
            f"Поле tags должно содержать 3–8 элементов, "
            f"получено {len(tags)}"
        )
    for i, item in enumerate(tags):
        if not isinstance(item, str) or not item.strip():
            raise ResponseValidationError(
                f"Поле tags[{i}] должно быть непустой строкой"
            )
    tags = [t.strip() for t in tags]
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
) -> tuple[dict[str, str], int, int, int]:
    if max_attempts < 1:
        raise ValueError("max_attempts должен быть не меньше 1")

    messages = build_context(SYSTEM_PROMPT, user_request, 1500, 512)
    errors: list[dict[str, Any]] = []
    last_content: str | None = None

    total_prompt_tokens = 0
    total_completion_tokens = 0

    expected_product_id = user_request.get("product_id") if isinstance(user_request, dict) else None
    DIALOG_BUDGET = 1500  # input max, output до 512 отдельно (max_tokens)

    for attempt in range(1, max_attempts + 1):
        content: str | None = None
        tokens_counted = False

        tokens_before = count_dialog_tokens(messages)
        if tokens_before > DIALOG_BUDGET:
            messages = trim_dialog(messages, DIALOG_BUDGET)
            tokens_after = count_dialog_tokens(messages)
            logger.info(
                "request_id=%s attempt=%d dialog trimmed: %d -> %d tokens "
                "(budget %d)",
                request_id, attempt, tokens_before, tokens_after, DIALOG_BUDGET,
            )

        logger.info("request_id=%s attempt=%d/%d", request_id, attempt, max_attempts)
        try:
            result = await request_fn(messages)            # LLMResult
            total_prompt_tokens += result.prompt_tokens
            total_completion_tokens += result.completion_tokens
            tokens_counted = True

            content = result.content
            last_content = content
            data = parse_and_validate(content, expected_product_id=expected_product_id) #Замечание1#
            logger.info(
                "request_id=%s validation=success attempt=%d product_id=%s",
                request_id, attempt, data["product_id"],
            )
            return data, attempt, total_prompt_tokens, total_completion_tokens
        except ResponseValidationError as error:

            if not tokens_counted:
                total_prompt_tokens += getattr(error, "prompt_tokens", 0)
                total_completion_tokens += getattr(error, "completion_tokens", 0)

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
                    "Исправь ТОЛЬКО указанную проблему, остальные поля оставь как есть. "
                    "Верни только валидный JSON без markdown. "
                    "Требования: description — 3–5 предложений, 120–700 символов; "
                    "pros — 2–5 пунктов; cons — 1–3 пункта; tags — 3–8 тегов."
                ),
            })

    error = ResponseValidationError(
        f"Не удалось получить корректный ответ за {max_attempts} попытки"
    )
    error.details = errors  
    error.last_content = last_content
    error.prompt_tokens = total_prompt_tokens
    error.completion_tokens = total_completion_tokens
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
            data, attempt, prompt_tokens, completion_tokens = await get_json_response(
                user_request=user_request,
                request_fn=request_fn,
                request_id=request_id,
                max_attempts=max_attempts,
            )
            latency = time.perf_counter() - started

            description_sentences = count_sentences(data["description"])
            description_chars = len(data["description"])


            logger.info(
                "request_id=%d result=success attempt=%d "
                "product_id=%s latency=%.3fs "
                "description_sentences=%d description_chars=%d "
                "prompt_tokens=%d completion_tokens=%d",
                request_id, attempt, data["product_id"], latency,
                description_sentences, description_chars,
                prompt_tokens, completion_tokens,
            )
            return {
                "request_id": request_id,
                "request": user_request,
                "success": True,
                "attempt": attempt,
                "data": data,
                "latency_sec": latency,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "description_sentences": description_sentences,
                "description_chars": description_chars,
            }
        except ResponseValidationError as error:
            latency = time.perf_counter() - started
            prompt_tokens = getattr(error, "prompt_tokens", 0)
            completion_tokens = getattr(error, "completion_tokens", 0)
            logger.error(
                "request_id=%d result=failed attempts=%d "
                "reason=%s latency=%.3fs "
                "prompt_tokens=%d completion_tokens=%d",
                request_id, max_attempts, error, latency,
                prompt_tokens, completion_tokens,
            )
            return {
                "request_id": request_id,
                "request": user_request,
                "success": False,
                "error": str(error),
                "attempts_detail": getattr(error, "details", []),
                "last_content": getattr(error, "last_content", None),
                "latency_sec": latency,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        except Exception as error:
            latency = time.perf_counter() - started
            logger.exception(
                "request_id=%d result=error type=%s reason=%s latency=%.3fs",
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
                "prompt_tokens": 0,
                "completion_tokens": 0,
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

    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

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


    # --- длина description по успешным запросам ---
    successful_results = [r for r in results if r["success"]]
    desc_sentences = [r["description_sentences"] for r in successful_results]
    desc_chars = [r["description_chars"] for r in successful_results]

    if desc_sentences:
        avg_desc_sentences = statistics.fmean(desc_sentences)
        avg_desc_chars = statistics.fmean(desc_chars)
        # распределение по числу предложений — полезно увидеть,
        # жмётся ли модель к нижней границе (2) или раздувает к 5
        from collections import Counter as _Counter
        sentence_dist = dict(_Counter(desc_sentences))
    else:
        avg_desc_sentences = 0.0
        avg_desc_chars = 0.0
        sentence_dist = {}

    logger.info(
        "description: avg_sentences=%.2f avg_chars=%.1f distribution=%s (n=%d)",
        avg_desc_sentences, avg_desc_chars, sentence_dist,
        len(desc_sentences),
    )
    # -------------------------------------------------------------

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

    total_prompt_tokens = sum(r.get("prompt_tokens", 0) for r in results)
    total_completion_tokens = sum(r.get("completion_tokens", 0) for r in results)
    total_tokens = total_prompt_tokens + total_completion_tokens
    avg_prompt = total_prompt_tokens / total_requests if total_requests else 0
    avg_completion = total_completion_tokens / total_requests if total_requests else 0

    logger.info("=" * 70)
    logger.info("Итоги эксперимента")
    logger.info("Всего обращений: %d", total_requests)
    logger.info("Успешно с первой попытки: %d", success_by_attempt[1])
    logger.info("Исправлено после корректирующих повторов: %d", recovered_after_correction)
    logger.info("Перешло к fallback-сценарию: %d", failed_count)
    logger.info("Всего попыток генерации: %d", total_generation_attempts)
    logger.info("Итоговый success_rate: %.2f", final_success_rate)
    logger.info(
        "Токены: prompt=%d completion=%d total=%d "
        "(в среднем на запрос: prompt=%.1f completion=%.1f)",
        total_prompt_tokens, total_completion_tokens, total_tokens,
        avg_prompt, avg_completion,
    )


    if predictions_path is not None:
            write_predictions(
                results,
                predictions_path,
                expected_count=len(requests),
            )

    return {
        "total_requests": total_requests,
        "total_generation_attempts": total_generation_attempts,
        "final_success_rate": final_success_rate,
        "avg_latency_sec": round(avg_latency, 3),
        "p50_latency_sec": round(p50_latency, 3),
        "p95_latency_sec": round(p95_latency, 3),
        # токены
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        # длина description (по успешным)
        "avg_description_sentences": round(avg_desc_sentences, 2),
        "avg_description_chars": round(avg_desc_chars, 1),
        "description_sentences_distribution": sentence_dist,
        #
        "avg_prompt_tokens_per_request": round(avg_prompt, 2),
        "avg_completion_tokens_per_request": round(avg_completion, 2),
        "success_by_attempt": {
            a: success_by_attempt[a] for a in range(1, max_attempts + 1)
        },
        "success_rate_by_attempt": success_rate_by_attempt,
        "recovered_after_correction": recovered_after_correction,
        "failed_count": failed_count,
        "failed_requests": failed_requests,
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
    concurrency: int = 32,
    output_dir: str = ".",
    cost_per_hour: float = 65.0,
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
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.0,
        "max_tokens": 500,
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
        filename = os.path.join(output_dir, f"stats_c{concurrency:02d}_{idx:02d}_{tag}.json")

        metrics = await evaluate_reliability(
            requests=requests,
            request_fn=request_fn,
            max_attempts=MAX_ATTEMPTS,
            concurrency=concurrency,
            predictions_path=os.path.join(output_dir, f"predictions_{idx:02d}_{tag}.jsonl"),
        )
        elapsed = time.perf_counter() - started

        total_requests = metrics["total_requests"]
        throughput = total_requests / elapsed if elapsed > 0 else 0.0
        cost_vllm_per_1000 = (
            (elapsed / 3600) * cost_per_hour * 1000 / total_requests
            if total_requests else 0.0
        )

        summary = (
            f"params={params} | concurrency={concurrency} | "
            f"time={elapsed:6.1f}s | "
            f"success={metrics['final_success_rate']:.2f} | "
            f"attempts={metrics['total_generation_attempts']}"
        )

        payload = {
            "data_path": None,
            "params": params,
            "concurrency": concurrency,
            "cost_per_hour_rub": cost_per_hour,
            "elapsed_sec": round(elapsed, 3),
            "throughput_req_per_sec": round(throughput, 3),
            "cost_vllm_per_1000_rub": round(cost_vllm_per_1000, 2),
            "summary": summary,
            **metrics,
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        logger.info("saved %s", filename)

