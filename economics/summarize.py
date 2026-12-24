"""Пересчёт показателей по журналу: python -m economics.summarize [журнал.jsonl ...]

Квантили — линейная интерполяция между порядковыми статистиками (как numpy.quantile
по умолчанию). Для p95 дополнительно считается 95%-интервал бутстрепом.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
QS = (0.50, 0.90, 0.95)
METRICS = (("duration_s", "Время, с", 2), ("input_tokens", "Входные токены", 0),
           ("output_tokens", "Выходные токены", 0), ("total_tokens", "Всего токенов", 0))


def quantile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("пустая выборка")
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    low = int(pos)
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (pos - low)


def bootstrap_ci(values: list[float], q: float, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    stats = [quantile(rng.choices(values, k=len(values)), q) for _ in range(n)]
    return quantile(stats, 0.025), quantile(stats, 0.975)


def load_log(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def had_connection_error(row: dict) -> bool:
    """В запуске был обрыв соединения: попытка без HTTP-ответа (http_status = 0)."""
    return any(call["http_status"] == 0 for call in row.get("calls") or [])


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model]
        item = {
            "model": model,
            "runs": len(rs),
            "solved": sum(r["solved"] for r in rs),
            "errors": sum(r["status"] != "ok" for r in rs),
            "runs_without_usage": sum(r["total_tokens"] is None for r in rs),
            "llm_calls": sum(r["llm_calls"] for r in rs),
            "sum_input_tokens": sum(r["input_tokens"] or 0 for r in rs),
            "sum_cached_input_tokens": sum(r["cached_input_tokens"] or 0 for r in rs),
            "sum_output_tokens": sum(r["output_tokens"] or 0 for r in rs),
        }
        for key, _, _ in METRICS:
            values = [r[key] for r in rs if r[key] is not None]
            for q in QS:
                item[f"{key}_p{round(q * 100)}"] = round(quantile(values, q), 4) if values else None
            ci = bootstrap_ci(values, 0.95) if values else (None, None)
            item[f"{key}_p95_ci_low"], item[f"{key}_p95_ci_high"] = (
                round(v, 4) if v is not None else None for v in ci)
        clean = [r["duration_s"] for r in rs if r["duration_s"] is not None and not had_connection_error(r)]
        item["connection_error_runs"] = sum(had_connection_error(r) for r in rs)
        for q in QS:
            item[f"duration_s_no_conn_error_p{round(q * 100)}"] = round(quantile(clean, q), 4) if clean else None
        out.append(item)
    return out


def _num(value, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render(summary: list[dict]) -> str:
    lines = ["# Время и токены по моделям", "",
             "Файл создан командой `python -m economics.summarize`, вручную не править.", "",
             "| Модель | Запусков | Решено | Ошибок | Без данных о токенах | Вызовов LLM |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {s['model']} | {s['runs']} | {s['solved']} | {s['errors']} | "
              f"{s['runs_without_usage']} | {s['llm_calls']} |" for s in summary]
    for s in summary:
        lines += ["", f"## {s['model']}", "",
                  "| Показатель за запуск | p50 | p90 | p95 | 95% ДИ для p95 |", "|---|---|---|---|---|"]
        for key, title, digits in METRICS:
            cells = [_num(s[f"{key}_p{p}"], digits) for p in (50, 90, 95)]
            ci = f"{_num(s[f'{key}_p95_ci_low'], digits)}–{_num(s[f'{key}_p95_ci_high'], digits)}"
            lines.append(f"| {title} | {' | '.join(cells)} | {ci} |")
        cells = [_num(s[f"duration_s_no_conn_error_p{p}"], 2) for p in (50, 90, 95)]
        lines += ["", f"Запусков с обрывом соединения: {s['connection_error_runs']}. "
                      f"Время без них, с: p50 {cells[0]}, p90 {cells[1]}, p95 {cells[2]}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path, default=[HERE / "logs" / "runs.jsonl"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    summary = summarize(load_log(args.logs))
    if not summary:
        parser.error("в журнале нет запусков")
    args.out.mkdir(parents=True, exist_ok=True)
    text = render(summary)
    (args.out / "quantiles.md").write_text(text, encoding="utf-8")
    with (args.out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
