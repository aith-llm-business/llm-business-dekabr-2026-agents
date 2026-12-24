"""Пайплайн поддержки: вопрос клиента -> поиск регламентов -> LLM -> решение агента.

Результат — JSON, которым может воспользоваться сотрудник: действие
(answer / clarify / escalate), черновик ответа и id использованных регламентов.
Только стандартная библиотека: каждый HTTP-вызов виден в журнале, скрытых повторов нет.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

ACTIONS = {"answer", "clarify", "escalate"}
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}
FATAL_STATUSES = {401, 402, 403}

SYSTEM_PROMPT = """Ты — агент первой линии поддержки интернет-магазина.
Отвечай только по регламентам из сообщения. Не придумывай факты, сроки и суммы.

Выбери действие:
- answer — в регламентах есть ответ на вопрос клиента;
- clarify — без уточнения у клиента ответить нельзя;
- escalate — ответа в регламентах нет или регламент требует передать обращение оператору.

Верни только JSON без пояснений и без markdown:
{"action": "answer|clarify|escalate", "reply": "текст клиенту, 1-4 предложения", "sources": ["id регламента"]}
В sources укажи id регламентов, на которых основано решение. Если подходящего нет — пустой список."""

REPAIR_PROMPT = "Ответ не удалось разобрать. Верни только корректный JSON с полями action, reply, sources."


class FatalAPIError(RuntimeError):
    """Ключ, лимит или доступ: продолжать прогон бессмысленно."""


@dataclass
class RunResult:
    status: str = "error"  # ok | error
    action: str | None = None
    reply: str | None = None
    sources: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    calls: list[dict] = field(default_factory=list)  # все попытки, включая неудачные
    error: str | None = None


def build_user_message(question: str, docs: list[dict]) -> str:
    parts = [f'<doc id="{d["id"]}">\n{d["text"].strip()}\n</doc>' for d in docs]
    context = "\n\n".join(parts) or "(ничего не найдено)"
    return f"Регламенты:\n\n{context}\n\nВопрос клиента: {question}"


def parse_decision(text: str | None) -> dict | None:
    """Достаёт JSON-решение из ответа модели; None, если формат неверный."""
    if not text:
        return None
    # Открытые модели иногда добавляют рассуждение или обрамляют JSON в ```.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or data.get("action") not in ACTIONS:
            continue
        reply, sources = data.get("reply"), data.get("sources")
        if not isinstance(reply, str) or not reply.strip() or not isinstance(sources, list):
            continue
        return {"action": data["action"], "reply": reply.strip(),
                "sources": [str(s).split("#", 1)[0].strip() for s in sources]}
    return None


def parse_usage(usage: dict | None) -> dict:
    """Токены одного вызова. None означает «провайдер не прислал», а не ноль."""
    usage = usage or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    return {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        # Входят в input_tokens / output_tokens, второй раз не прибавлять.
        "cached_input_tokens": prompt_details.get("cached_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
    }


class ChatClient:
    """Минимальный клиент OpenAI-совместимого /chat/completions."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 120.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.timeout = timeout

    def __call__(self, payload: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._key}",
                     "Content-Type": "application/json",
                     "User-Agent": "llm-business-agents/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, {"error": exc.read().decode("utf-8", "replace")[:500]}


def run_pipeline(
    question: str,
    model: str,
    send: Callable[[dict], tuple[int, dict]],
    retrieve: Callable[..., list[dict]],
    k: int = 3,
    max_tokens: int = 2000,
    max_attempts: int = 3,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> RunResult:
    """Один запрос клиента = один запуск. Время включает поиск, API, паузы и повторы."""
    result = RunResult()
    started = time.perf_counter()
    try:
        docs = retrieve(question, k=k)
        result.retrieved = [d["id"] for d in docs]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(question, docs)},
        ]
        # Второй проход — одна просьба исправить формат.
        for step in ("decide", "repair"):
            text = _call_with_retries(result, step, model, messages, send,
                                      max_tokens, max_attempts, backoff_s, sleep)
            if text is None:
                break
            decision = parse_decision(text)
            if decision:
                result.status = "ok"
                result.action = decision["action"]
                result.reply = decision["reply"]
                result.sources = decision["sources"]
                result.error = None
                break
            result.error = "invalid_json"
            messages = messages + [{"role": "assistant", "content": text or "(пусто)"},
                                   {"role": "user", "content": REPAIR_PROMPT}]
    finally:
        result.duration_s = round(time.perf_counter() - started, 4)
    return result


def _call_with_retries(result, step, model, messages, send, max_tokens,
                       max_attempts, backoff_s, sleep) -> str | None:
    """Текст ответа (возможно пустой) или None, если все попытки неудачны."""
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        call: dict[str, Any] = {"step": step, "attempt": attempt}
        try:
            status, body = send({"model": model, "messages": messages, "max_tokens": max_tokens})
        except (OSError, ValueError) as exc:  # сеть, таймаут, не-JSON в ответе
            status, body = 0, {"error": f"{type(exc).__name__}: {exc}"}
        call["http_status"] = status
        call["duration_s"] = round(time.perf_counter() - started, 4)
        call.update(parse_usage(body.get("usage")))
        choices = body.get("choices") or []
        if status == 200 and choices:
            call["served_model"] = body.get("model")
            call["finish_reason"] = choices[0].get("finish_reason")
            call["usage_raw"] = body.get("usage")
            result.calls.append(call)
            return (choices[0].get("message") or {}).get("content") or ""
        call["error"] = str(body.get("error") or "нет choices в ответе")[:300]
        result.calls.append(call)
        result.error = f"http_{status}" if status else "network"
        if status in FATAL_STATUSES:
            raise FatalAPIError(f"HTTP {status}: {call['error']}")
        if status not in RETRY_STATUSES and status not in (0, 200):
            return None
        if attempt < max_attempts:
            sleep(backoff_s * 2 ** (attempt - 1))
    return None


def is_solved(result: RunResult, relevant: set[str], case_type: str) -> bool:
    """Критерий «задача решена», зафиксированный до прогонов.

    - нет ответа в базе: агент не отвечает сам, а уточняет или передаёт оператору;
    - ответ есть: действие answer и ссылка хотя бы на один эталонный регламент;
    - среди эталонов есть escalation: допустима и передача оператору с верной ссылкой.
    """
    if result.status != "ok":
        return False
    if case_type == "no_answer":
        return result.action in {"clarify", "escalate"}
    allowed = {"answer", "escalate"} if "escalation" in relevant else {"answer"}
    return result.action in allowed and bool(relevant & set(result.sources))
