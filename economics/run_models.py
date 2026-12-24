"""Прогон одного пайплайна на одинаковых вопросах через разные модели по API.

    python -m economics.run_models --limit 2      # проба
    python -m economics.run_models                # все вопросы, все модели
    python -m economics.run_models --repeats 3    # больше запусков для p95

Журнал дописывается построчно; повторная команда продолжает с места остановки.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from economics.pipeline import ChatClient, FatalAPIError, RunResult, is_solved, run_pipeline
from eval.run_eval import load_retriever, load_testset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = ["openai/gpt-oss-20b", "qwen/qwen4-35b-a3b", "deepseek/deepseek-v4.1-flash",
                  "gpt-6-luna", "claude-haiku-5-5"]


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _sum(calls: list[dict], key: str) -> int | None:
    values = [c[key] for c in calls if c.get(key) is not None]
    return sum(values) if values else None


def _provider_cost(calls: list[dict]) -> float | None:
    """Стоимость запуска, если шлюз сообщил её для каждого успешного вызова."""
    costs = [(c.get("usage_raw") or {}).get("cost") for c in calls if c["http_status"] == 200]
    return sum(costs) if costs and None not in costs else None


def make_record(result: RunResult, case, model: str, repeat: int, settings: dict) -> dict:
    # Успешный вызов без usage делает сумму неполной: помечаем весь запуск как пропуск.
    complete = all(c["input_tokens"] is not None and c["output_tokens"] is not None
                   for c in result.calls if c["http_status"] == 200)
    tokens_in = _sum(result.calls, "input_tokens") if complete else None
    tokens_out = _sum(result.calls, "output_tokens") if complete else None
    return {
        "run_id": f"{model}|{case.id}|{repeat}",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "example_id": case.id, "type": case.type, "repeat": repeat, "model": model,
        "status": result.status, "solved": is_solved(result, case.relevant, case.type),
        "duration_s": result.duration_s, "llm_calls": len(result.calls),
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out if None not in (tokens_in, tokens_out) else None,
        "cached_input_tokens": _sum(result.calls, "cached_input_tokens"),
        "reasoning_tokens": _sum(result.calls, "reasoning_tokens"),
        "provider_cost_usd": _provider_cost(result.calls),
        "action": result.action, "sources": result.sources, "reply": result.reply,
        "retrieved": result.retrieved, "relevant": sorted(case.relevant),
        "error": result.error, "settings": settings, "calls": result.calls,
    }


class Pacer:
    """Держит общий темп ниже лимита шлюза. Ожидание не входит во время запуска."""

    def __init__(self, per_minute: float):
        self.interval = 60.0 / per_minute
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_at)
            self.next_at = slot + self.interval
        time.sleep(max(0.0, slot - now))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--testset", type=Path, default=ROOT / "eval" / "testset.jsonl")
    parser.add_argument("--retriever", default="eval.baseline_retriever:retrieve_kb")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="только первые N вопросов")
    parser.add_argument("--rpm", type=float, default=40, help="запусков в минуту на все модели (лимит шлюза 60)")
    parser.add_argument("--log", type=Path, default=ROOT / "economics" / "logs" / "runs.jsonl")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    base_url, key = os.environ.get("OPENAI_BASE_URL"), os.environ.get("OPENAI_API_KEY")
    if not base_url or not key:
        print("Заполните OPENAI_BASE_URL и OPENAI_API_KEY в .env (см. .env.example)", file=sys.stderr)
        return 2

    if not key.isascii() or any(c.isspace() for c in key):
        print("OPENAI_API_KEY в .env не похож на ключ: скопируйте его заново целиком", file=sys.stderr)
        return 2

    cases = load_testset(args.testset)[:args.limit]
    retrieve = load_retriever(args.retriever)
    retrieve(cases[0].question, k=args.k)  # индекс строится один раз, до замеров
    settings = {"retriever": args.retriever, "k": args.k, "max_tokens": args.max_tokens,
                "other": "по умолчанию провайдера"}

    args.log.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.log.exists():
        for line in args.log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["settings"] != settings:
                    print("В журнале запуски с другими настройками: укажите другой --log", file=sys.stderr)
                    return 2
                done.add(row["run_id"])

    client, pacer, lock = ChatClient(base_url, key), Pacer(args.rpm), threading.Lock()

    def run_model(model: str) -> str | None:
        solved = total = 0
        for repeat in range(1, args.repeats + 1):
            for case in cases:
                if f"{model}|{case.id}|{repeat}" in done:
                    continue
                pacer.wait()
                try:
                    result = run_pipeline(case.question, model, client, retrieve,
                                          k=args.k, max_tokens=args.max_tokens)
                except FatalAPIError as exc:
                    return f"{model}: остановлено, {exc}"
                record = make_record(result, case, model, repeat, settings)
                with lock, args.log.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
                solved += record["solved"]
        print(f"{model}: новых запусков {total}, решено {solved}", flush=True)
        return None

    # Внутри модели запросы идут по одному; параллельно — не более 4 моделей (лимит шлюза).
    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = [message for message in pool.map(run_model, args.models) if message]
    for message in failures:
        print(message, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
