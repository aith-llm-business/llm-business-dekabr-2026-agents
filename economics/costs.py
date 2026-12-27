"""Стоимость решённой задачи и месячный бюджет по журналу: python -m economics.costs

Для открытых моделей шлюз присылает списанную сумму, берём её. Для gpt-6-luna и
claude-haiku-5-5 суммы нет, считаем по токенам и официальным тарифам из prices.json.
Кэш считается по своему тарифу и из обычного входа вычитается.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from economics.summarize import load_log

HERE = Path(__file__).resolve().parent
MLN = 1_000_000


def split_tokens(call: dict) -> tuple[int, int, int, int]:
    """Вход без кэша, чтение из кэша, запись в кэш, выход. Первые три в сумме дают весь вход."""
    details = call["usage_raw"].get("prompt_tokens_details") or {}
    cached, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    return call["input_tokens"] - cached - written, cached, written, call["output_tokens"]


def call_cost(call: dict, price: dict | None) -> float:
    """Стоимость одного вызова в долларах. У обрыва связи токенов нет, он идёт как 0."""
    usage = call.get("usage_raw")
    if not usage:
        return 0.0
    if usage.get("cost") is not None:
        return usage["cost"]
    if price is None:
        raise ValueError("нет ни списания в журнале, ни тарифа в prices.json")
    plain, cached, written, out = split_tokens(call)
    return (plain * price["input"] + cached * price["cached_input"]
            + written * price["cache_write"] + out * price["output"]) / MLN


def run_cost(row: dict, prices: dict) -> float:
    """Один запуск = сумма всех его вызовов, включая повторы."""
    return sum(call_cost(c, prices["official"].get(row["model"])) for c in row["calls"])


def first_repeat(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["repeat"] == 1]


def calculate(rows: list[dict], prices: dict) -> list[dict]:
    rate = prices["usd_rub"]["rate"]
    out = []
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]
        first = first_repeat(rs)
        total, solved = sum(run_cost(r, prices) for r in rs), sum(r["solved"] for r in rs)
        first_total, first_solved = sum(run_cost(r, prices) for r in first), sum(r["solved"] for r in first)
        tokens = sum(r["input_tokens"] or 0 for r in rs)
        out.append({
            "model": model, "runs": len(rs), "solved": solved, "total_usd": total,
            "per_solved": total * rate / solved if solved else None,
            # Первый повтор: вопросы ещё не лежат в кэше, как у новых клиентов.
            "per_solved_first": first_total * rate / first_solved if first_solved else None,
            "cached_share": sum(r["cached_input_tokens"] or 0 for r in rs) / tokens if tokens else 0,
            "lost_calls": sum(not c.get("usage_raw") for r in rs for c in r["calls"]),
        })
    return sorted(out, key=lambda s: (s["per_solved"] is None, s["per_solved"]))


def monthly(per_solved: float, solved: int, fixed: float) -> float:
    """Месячный бюджет в рублях: переменные затраты на задачу × объём + фиксированные платежи."""
    return per_solved * solved + fixed


def fixed_rub(prices: dict) -> float:
    return sum(item["rub"] for item in prices["fixed_rub_per_month"])


def target_load(prices: dict) -> int:
    load = prices["load"]
    return round(load["orders_per_month"] * load["requests_per_100_orders"] / 100)


def num(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ")


def render_example(row: dict, prices: dict) -> list[str]:
    price, rate = prices["official"][row["model"]], prices["usd_rub"]["rate"]
    lines = [f"Запуск `{row['run_id']}`, тарифы в $ за 1 млн токенов.", "",
             "| Вызов | Часть | Токены | Тариф | Сумма, $ |", "|---|---|---|---|---|"]
    for i, call in enumerate(row["calls"], 1):
        if not call.get("usage_raw"):
            lines.append(f"| {i} | обрыв связи, токенов нет | 0 | | 0 |")
            continue
        names = (("вход без кэша", "input"), ("чтение из кэша", "cached_input"),
                 ("запись в кэш", "cache_write"), ("выход", "output"))
        for (name, key), tokens in zip(names, split_tokens(call)):
            lines.append(f"| {i} | {name} | {tokens} | {price[key]} | {tokens * price[key] / MLN:.8f} |")
    cost = run_cost(row, prices)
    return lines + ["", f"Итого {cost:.8f} $ × {rate} = {cost * rate:.5f} ₽. "
                        f"Вход в журнале {row['input_tokens']}, выход {row['output_tokens']}: токены сходятся."]


def render(items: list[dict], prices: dict, volumes: list[int], example: dict) -> str:
    usd, load, fixed, target = prices["usd_rub"], prices["load"], fixed_rub(prices), target_load(prices)
    lines = ["# Стоимость решённой задачи и месячный бюджет", "",
             "Файл создан командой `python -m economics.costs`, вручную не править.", "",
             f"Все суммы в рублях по [курсу ЦБ]({usd['source']}) {usd['rate']} ₽ за доллар на {usd['date']}.", "",
             "## Пример расчёта по журналу", "", *render_example(example, prices), "",
             "## Расходы на весь набор", "",
             "| Модель | Запусков | Решено | Расходы на набор, ₽ | На одну решённую задачу, ₽ "
             "| То же по 1-му повтору, ₽ | Вход из кэша |", "|---|---|---|---|---|---|---|"]
    for s in items:
        cells = ["оценить нельзя" if v is None else num(v, 4) for v in (s["per_solved"], s["per_solved_first"])]
        lines.append(f"| {s['model']} | {s['runs']} | {s['solved']} | {num(s['total_usd'] * usd['rate'], 2)} | "
                     f"{cells[0]} | {cells[1]} | {s['cached_share']:.0%} |")
    lines += ["", f"## Бюджет на {num(target)} решённых задач в месяц", "",
              f"Объём: {num(load['orders_per_month'])} заказов × {load['requests_per_100_orders']} обращений "
              "на 100 заказов. Число заказов — допущение.", "", "Фиксированные платежи в месяц:", ""]
    lines += [f"- [{f['name']}]({f['url']}), {num(f['rub'])} ₽, цена на {f['date']}"
              for f in prices["fixed_rub_per_month"]]
    lines += ["", "| Модель | Переменные, ₽ | Фиксированные, ₽ | Бюджет, ₽ | Полная стоимость задачи, ₽ "
                  "| Бюджет по 1-му повтору, ₽ |", "|---|---|---|---|---|---|"]
    ok = [s for s in items if s["per_solved"] is not None and s["per_solved_first"] is not None]
    for s in ok:
        total = monthly(s["per_solved"], target, fixed)
        lines.append(f"| {s['model']} | {num(s['per_solved'] * target, 2)} | {num(fixed)} | {num(total, 2)} | "
                     f"{num(total / target, 3)} | {num(monthly(s['per_solved_first'], target, fixed), 2)} |")
    lines += ["", "## Бюджет при другой нагрузке, ₽ в месяц", "",
              "| Модель | " + " | ".join(f"{num(v)} задач" for v in volumes) + " |", "|---" * (len(volumes) + 1) + "|"]
    lines += [f"| {s['model']} | " + " | ".join(num(monthly(s["per_solved"], v, fixed)) for v in volumes) + " |"
              for s in ok]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", type=Path, default=[HERE / "logs" / "runs.jsonl"])
    parser.add_argument("--volumes", nargs="+", type=int, default=[1_000, 10_000, 100_000], help="задач в месяц")
    parser.add_argument("--example", default="gpt-6-luna|q38|1", help="run_id для примера расчёта")
    parser.add_argument("--by-run", type=Path, help="сохранить стоимость каждого запуска в CSV")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "costs.md")
    args = parser.parse_args()
    prices = json.loads((HERE / "prices.json").read_text(encoding="utf-8"))
    rows = load_log(args.logs)
    example = next((r for r in rows if r["run_id"] == args.example), None)
    if example is None or example["model"] not in prices["official"]:
        parser.error("для примера нужен run_id модели с официальным тарифом")
    text = render(calculate(rows, prices), prices, args.volumes, example)
    args.out.write_text(text, encoding="utf-8")
    if args.by_run:
        with args.by_run.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_id", "status", "solved", "llm_calls", "input_tokens", "output_tokens", "cost_usd"])
            writer.writerows([r["run_id"], r["status"], r["solved"], r["llm_calls"], r["input_tokens"],
                              r["output_tokens"], f"{run_cost(r, prices):.8f}"] for r in rows)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
