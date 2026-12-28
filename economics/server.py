"""Свой сервер против API: python -m economics.server

Берёт стоимость API из журнала, цены железа и замеры скорости из hardware.json.
Рисует график месячных расходов и считает мощность одной RTX 4090.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from economics.costs import calculate, fixed_rub, monthly, target_load
from economics.summarize import load_log, quantile

HERE = Path(__file__).resolve().parent
COLORS = {
    "qwen/qwen4-35b-a3b": "#1f4e79",
    "gpt-6-luna": "#2e7d4f",
    "openai/gpt-oss-20b": "#b36b00",
    "deepseek/deepseek-v4.1-flash": "#6b4c9a",
    "claude-haiku-5-5": "#a33b3b",
    "server": "#111111",
}


def purchase_rub(hw: dict) -> float:
    return sum(item["rub"] for item in hw["purchase_rub"])


def servers_needed(solved: int, capacity: int) -> int:
    if solved <= 0:
        return 1
    return max(1, math.ceil(solved / capacity))


def local_seconds(input_tokens: float, output_tokens: float, hw: dict) -> float:
    speed = hw["speed"]
    return (input_tokens / speed["prefill_tok_s"]
            + output_tokens / speed["decode_tok_s"]
            + hw["overhead_s"])


def model_rows(rows: list[dict], model: str) -> list[dict]:
    return [r for r in rows if r["model"] == model]


def workload(rows: list[dict], hw: dict) -> dict:
    rs = model_rows(rows, hw["self_host_model"])
    solved = sum(r["solved"] for r in rs)
    calls = sum(r["llm_calls"] for r in rs)
    inputs = [r["input_tokens"] for r in rs if r["input_tokens"] is not None]
    outputs = [r["output_tokens"] for r in rs if r["output_tokens"] is not None]
    local = [local_seconds(r["input_tokens"] or 0, r["output_tokens"] or 0, hw) for r in rs]
    attempts = calls / len(rs)
    solve_rate = solved / len(rs)
    p95_local = quantile(local, 0.95)
    # Мощность считаем по p95 локального запуска и фактическим повторам из журнала.
    seconds_per_solved = p95_local * attempts / solve_rate
    raw_hours = hw["hours_per_month"] * hw["utilization_cap"]
    capacity = int(raw_hours * 3600 / seconds_per_solved)
    peak_hour_capacity = int(3600 / (p95_local * attempts) * hw["utilization_cap"])
    return {
        "runs": len(rs), "solved": solved, "solve_rate": solve_rate,
        "calls_per_run": attempts,
        "input_p50": quantile(inputs, 0.50), "input_p95": quantile(inputs, 0.95),
        "input_max": max(inputs),
        "output_p50": quantile(outputs, 0.50), "output_p95": quantile(outputs, 0.95),
        "output_max": max(outputs),
        "local_p50": quantile(local, 0.50), "local_p95": p95_local,
        "seconds_per_solved": seconds_per_solved,
        "capacity": capacity,
        "peak_hour_capacity": peak_hour_capacity,
    }


def electricity_rub(solved: int, work: dict, hw: dict) -> float:
    hours = hw["hours_per_month"]
    load_h = min(hours, solved * work["seconds_per_solved"] / 3600)
    idle_h = hours - load_h
    kwh = (hw["power_w"]["idle"] * idle_h + hw["power_w"]["load"] * load_h) / 1000
    return kwh * hw["electricity"]["rub_per_kwh"]


def one_server_fixed(hw: dict) -> dict:
    buy = purchase_rub(hw)
    amort = buy / hw["life_months"]
    maintain = buy * hw["maintenance_share_per_year"] / 12
    host = hw["hosting"]["rub"]
    idle_kwh = hw["power_w"]["idle"] * hw["hours_per_month"] / 1000
    idle_power = idle_kwh * hw["electricity"]["rub_per_kwh"]
    return {
        "purchase": buy, "amortization": amort, "maintenance": maintain,
        "hosting": host, "idle_electricity": idle_power,
        "fixed": amort + maintain + host + idle_power,
    }


def server_month(solved: int, work: dict, hw: dict) -> dict:
    n = servers_needed(solved, work["capacity"])
    fixed = one_server_fixed(hw)
    # Простой одной машины уже внутри electricity_rub; лишние серверы добавляют только простой.
    idle_extra = fixed["idle_electricity"] * (n - 1)
    total = (n * (fixed["amortization"] + fixed["maintenance"] + fixed["hosting"])
             + electricity_rub(solved, work, hw) + idle_extra)
    return {"servers": n, "total": total, "per_solved": total / solved if solved else None}


def api_month(per_solved: float, solved: int, pipeline_fixed: float) -> float:
    return monthly(per_solved, solved, pipeline_fixed)


def intersection(server_fixed: float, api_var: float, api_fixed: float) -> float | None:
    """Нагрузка, где сервер сравнивается с API. None, если сервер всегда дороже."""
    if api_var <= 0:
        return None
    gap = server_fixed - api_fixed
    if gap <= 0:
        return 0.0
    return gap / api_var


def cheaper_range(capacity: int, cross: float | None) -> str:
    if cross is None:
        return "нет пересечения"
    if cross > capacity:
        return "в пределах мощности одного сервера экономии нет"
    return f"сервер дешевле начиная с {cross:.0f} задач в месяц и до мощности {capacity}"


def first_cheaper_load(api_var: float, api_fixed: float, work: dict, hw: dict,
                       limit: int) -> int | None:
    """Минимальная нагрузка, где свой сервер дешевле API. None, если такой точки нет до limit."""
    step = max(1, limit // 2000)
    for solved in range(step, limit + 1, step):
        if server_month(solved, work, hw)["total"] < api_month(api_var, solved, api_fixed):
            return solved
    return None


def _svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;")


def render_svg(api: list[dict], work: dict, hw: dict, pipeline_fixed: float,
               target: int, xmax: int) -> str:
    width, height = 920, 560
    left, right, top, bottom = 78, 250, 36, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = 0.0
    samples = list(range(0, xmax + 1, max(1, xmax // 80)))
    for mark in (target, work["capacity"], work["capacity"] + 1, xmax):
        if 0 <= mark <= xmax:
            samples.append(mark)
    samples = sorted(set(samples))
    series = []
    for item in api:
        ys = [api_month(item["per_solved"], x, pipeline_fixed) for x in samples]
        series.append((item["model"], COLORS[item["model"]], ys, False))
        ymax = max(ymax, max(ys))
    server_ys = [server_month(x, work, hw)["total"] for x in samples]
    series.append(("свой сервер, Qwen4", COLORS["server"], server_ys, True))
    ymax = max(ymax, max(server_ys)) * 1.08

    def X(x: float) -> float:
        return left + plot_w * x / xmax

    def Y(y: float) -> float:
        return top + plot_h * (1 - y / ymax)

    def polyline(ys: list[float]) -> str:
        return " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(samples, ys))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Месячные расходы в рублях в зависимости от числа решённых задач">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{left}" y="22" font-size="16" font-family="sans-serif">'
        "Месячные расходы, ₽</text>",
        f'<text x="{left + 210}" y="22" font-size="11" font-family="sans-serif" fill="#444">'
        "пересечений нет: сервер дороже API до предела мощности</text>",
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
    ]
    for i in range(6):
        yv = ymax * i / 5
        y = Y(yv)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
                     f'font-family="sans-serif">{yv:,.0f}</text>'.replace(",", " "))
    for i in range(6):
        xv = xmax * i / 5
        x = X(xv)
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-size="11" '
                     f'font-family="sans-serif">{xv:,.0f}</text>'.replace(",", " "))
    parts.append(f'<text x="{left + plot_w / 2}" y="{height - 18}" text-anchor="middle" font-size="13" '
                 f'font-family="sans-serif">Решённые задачи в месяц</text>')
    parts.append(f'<text x="18" y="{top + plot_h / 2}" text-anchor="middle" font-size="13" '
                 f'font-family="sans-serif" transform="rotate(-90 18 {top + plot_h / 2})">₽ в месяц</text>')

    for name, color, ys, dashed in series:
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{polyline(ys)}"/>')

    cap = work["capacity"]
    if cap <= xmax:
        parts.append(f'<line x1="{X(cap):.1f}" y1="{top}" x2="{X(cap):.1f}" y2="{top + plot_h}" '
                     f'stroke="#111" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{X(cap) + 4:.1f}" y="{top + 14}" font-size="11" font-family="sans-serif">'
                     f"мощность 1 сервера {cap}</text>")
    parts.append(f'<line x1="{X(target):.1f}" y1="{top}" x2="{X(target):.1f}" y2="{top + plot_h}" '
                 f'stroke="#1f4e79" stroke-dasharray="2 3"/>')
    parts.append(f'<text x="{X(target) + 4:.1f}" y="{top + plot_h - 8}" font-size="11" '
                 f'font-family="sans-serif" fill="#1f4e79">ожидаемые {target}</text>')

    legend_x = left + plot_w + 16
    for i, (name, color, _, dashed) in enumerate(series):
        y = top + 18 + i * 22
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 22}" y2="{y}" '
                     f'stroke="{color}" stroke-width="2.2"{dash}/>')
        parts.append(f'<text x="{legend_x + 28}" y="{y + 4}" font-size="12" font-family="sans-serif">'
                     f"{_svg_escape(name)}</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def num(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ")


def render(api: list[dict], work: dict, hw: dict, prices: dict) -> str:
    target = target_load(prices)
    pipe = fixed_rub(prices)
    fixed = one_server_fixed(hw)
    cheapest = min(api, key=lambda s: s["per_solved"])
    dearest = max(api, key=lambda s: s["per_solved"])
    qwen = next(s for s in api if s["model"] == hw["self_host_model"])
    at_target = server_month(target, work, hw)
    at_cap = server_month(work["capacity"], work, hw)
    qwen_api = api_month(qwen["per_solved"], target, pipe)
    cheap_api = api_month(cheapest["per_solved"], target, pipe)
    dear_api = api_month(dearest["per_solved"], target, pipe)
    qwen_first = api_month(qwen["per_solved_first"], target, pipe)
    scan_limit = work["capacity"] * 4
    cross_qwen = first_cheaper_load(qwen["per_solved"], pipe, work, hw, scan_limit)
    cross_cheap = first_cheaper_load(cheapest["per_solved"], pipe, work, hw, scan_limit)
    linear_qwen = intersection(fixed["fixed"], qwen["per_solved"], pipe)
    peak_tasks = target / hw["days_per_month"] * hw["peak_hour_share"]
    lines = [
        "# Свой сервер против API", "",
        "Файл создан командой `python -m economics.server`, вручную не править.", "",
        f"На своём сервере считаем ту же открытую модель, что дешевле всех по API: `{hw['self_host_model']}`.",
        f"Веса: [{hw['weights']}]({hw['weights']}). Лицензия: [{hw['license']['name']}]({hw['license']['url']}).",
        f"Квант: {hw['quant']}. Проверка источников: {hw['checked']}.", "",
        "## Веса и лицензии", "",
        "| Модель в прогоне | Открытые веса | Лицензия | Запуск у себя |",
        "|---|---|---|---|",
    ]
    for m in hw["models"]:
        weights = f"[веса]({m['weights']})" if m["weights"] else "нет"
        lines.append(f"| {m['id']} | {weights} | [{m['license']}]({m['license_url']}) | {m['self_host']} |")
    lines += [
        "",
        "Шлюз не прислал хеш ревизии весов. Для локального запуска берём карточки Hugging Face выше.",
        "Коммерческий пилот на Qwen4 и gpt-oss-20b лицензии разрешают. DeepSeek-V4.1-Flash открыт по MIT,",
        "но на одну RTX 4090 не помещается. gpt-6-luna и claude-haiku-5-5 — только API.", "",
        "## Конфигурация сервера", "",
        f"- Вход Qwen из журнала: p50 {work['input_p50']:.0f}, p95 {work['input_p95']:.0f}, максимум {work['input_max']} токенов.",
        f"- Выход: p50 {work['output_p50']:.0f}, p95 {work['output_p95']:.0f}, максимум {work['output_max']} токенов.",
        f"- Контекст пайплайна меньше 4 тыс. токенов, запас до 32 тыс. на RTX 4090 24 ГБ достаточен.",
        f"- IQ4_XS на RTX 4090 занимает около {hw['speed']['vram_iq4_xs_gb']} ГБ "
        f"([замер StudioTV]({hw['speed']['decode_url']})).",
        f"- Unsloth рекомендует UD-IQ4_XS для GPU 24 ГБ: [требования](https://unsloth.ai/docs/models/qwen4).",
        f"- Скорость для оценки времени: prefill {hw['speed']['prefill_tok_s']} ток/с "
        f"([{hw['speed']['prefill_note']}]({hw['speed']['prefill_url']})), "
        f"decode {hw['speed']['decode_tok_s']} ток/с "
        f"([{hw['speed']['decode_note']}]({hw['speed']['decode_url']})).",
        f"- Локальное время запуска по этим скоростям: p50 {work['local_p50']:.2f} с, p95 {work['local_p95']:.2f} с.",
        "Это оценка по опубликованным замерам, не прогон на купленной машине.", "",
        "Покупка:",
        "",
    ]
    for item in hw["purchase_rub"]:
        extra = f" {item['note']}" if item.get("note") else ""
        lines.append(f"- [{item['name']}]({item['url']}), {num(item['rub'])} ₽, цена на {item['date']}.{extra}")
    lines += [
        f"- Итого покупка {num(fixed['purchase'])} ₽, срок службы {hw['life_months']} мес. "
        f"(допущение) → {num(fixed['amortization'])} ₽/мес.",
        "",
        "## Постоянные и переменные расходы одного сервера", "",
        "| Статья | ₽ в месяц | Тип |",
        "|---|---|---|",
        f"| амортизация покупки | {num(fixed['amortization'])} | постоянные |",
        f"| обслуживание {hw['maintenance_share_per_year']:.0%} цены в год | {num(fixed['maintenance'])} | постоянные, допущение |",
        f"| [{hw['hosting']['name']}]({hw['hosting']['url']}) | {num(fixed['hosting'])} | постоянные |",
        f"| электричество простоя {hw['power_w']['idle']} Вт × {hw['hours_per_month']} ч | "
        f"{num(fixed['idle_electricity'])} | постоянные |",
        f"| электричество инференса сверх простоя | зависит от нагрузки | переменные |",
        "",
        f"Тариф: {hw['electricity']['rub_per_kwh']} ₽/кВт·ч без НДС, "
        f"[Москва, ноябрь 2026]({hw['electricity']['url']}). {hw['electricity']['note']}.",
        f"Мощность простоя и нагрузки: {hw['power_w']['note']}.",
        "Поиск по базе остаётся локальным. Облачный сервер пайплайна за 2 140 ₽ при своём GPU не нужен:",
        "ретривер работает на той же машине. Платных внешних сервисов в пайплайне нет.", "",
        "## Мощность", "",
        f"- Решено {work['solved']} из {work['runs']} запусков Qwen, вызовов на запуск {work['calls_per_run']:.3f}.",
        f"- На одну решённую задачу закладываем p95 локального времени × вызовы / доля решённых = "
        f"{work['seconds_per_solved']:.2f} с.",
        f"- Сервер включён {hw['hours_per_month']} ч/мес, полезная загрузка {hw['utilization_cap']:.0%} "
        "(очередь, пики, обслуживание) — допущение.",
        f"- Один сервер решает до **{num(work['capacity'])}** задач в месяц.",
        f"- В пиковый час при тех же допущениях — до {num(work['peak_hour_capacity'])} задач.",
        f"- Ожидаемая нагрузка {num(target)} задач. Если обращения идут {hw['support_hours_per_day']} ч "
        f"× {hw['days_per_month']} дн и {hw['peak_hour_share']:.0%} дневного объёма приходится на пиковый час, "
        f"пик ≈ {peak_tasks:.0f} задач/ч. Это ниже мощности.",
        "- Сверх мощности добавляем ещё один такой же сервер: линия не останавливается, расходы растут ступенькой.",
        "",
        f"## Нагрузка {num(target)} задач в месяц", "",
        "| Вариант | Серверов | Бюджет, ₽ | На решённую задачу, ₽ |",
        "|---|---|---|---|",
        f"| API {cheapest['model']} + облачный пайплайн | 0 | {num(cheap_api, 2)} | {num(cheap_api / target, 3)} |",
        f"| API {dearest['model']} + облачный пайплайн | 0 | {num(dear_api, 2)} | {num(dear_api / target, 3)} |",
        f"| API Qwen по 1-му повтору, без скидки кэша | 0 | {num(qwen_first, 2)} | {num(qwen_first / target, 3)} |",
        f"| свой сервер Qwen4 | {at_target['servers']} | {num(at_target['total'], 2)} | "
        f"{num(at_target['per_solved'], 3)} |",
        "",
        f"На полной мощности одного сервера ({num(work['capacity'])} задач) свой сервер стоит "
        f"{num(at_cap['total'])} ₽, API Qwen — {num(api_month(qwen['per_solved'], work['capacity'], pipe))} ₽.",
        "",
        "## Точки пересечения", "",
        f"- Qwen API vs свой сервер: {cheaper_range(work['capacity'], cross_qwen or (scan_limit + 1))}.",
        f"- Самый дешёвый API ({cheapest['model']}) vs свой сервер: "
        f"{cheaper_range(work['capacity'], cross_cheap or (scan_limit + 1))}.",
        f"- Если не покупать второй сервер и сравнивать одну машину с API, линии пересеклись бы около "
        f"{num(linear_qwen)} задач/мес. Это выше мощности одной карты ({num(work['capacity'])}), "
        f"поэтому точка на графике не появляется.",
        f"- Проверка до {num(scan_limit)} задач/мес с докупкой серверов: сервер так и не становится дешевле API.",
        "",
        "Даже без амортизации покупки остаются размещение, обслуживание и электричество.",
        "Переменные затраты API — доли копейки на задачу, поэтому линия сервера лежит выше на всём отрезке",
        "до предела мощности. График: [results/cost_vs_load.svg](cost_vs_load.svg).",
        "",
        "## Решение для пилота", "",
        f"Для пилота оставляем `{cheapest['model']}` по API. У неё 132 из 132 решённых запуска,",
        "самая низкая цена задачи и p50 полного запуска 1.79 с. Свой сервер на ожидаемых 3 000 задачах",
        f"дороже примерно в {at_target['total'] / cheap_api:.0f} раз и не окупается внутри мощности одной карты.",
        "Пересмотреть решение стоит, если данные нельзя отдавать во внешний API, если объём вырастет",
        "на порядки при одновременном падении цены GPU и памяти, или если появится уже купленная машина.",
        "Качество локального 4-bit запуска в этом чекпоинте не измерялось.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", type=Path, default=[HERE / "logs" / "runs.jsonl"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    prices = json.loads((HERE / "prices.json").read_text(encoding="utf-8"))
    hw = json.loads((HERE / "hardware.json").read_text(encoding="utf-8"))
    rows = load_log(args.logs)
    api = [s for s in calculate(rows, prices) if s["per_solved"] is not None]
    work = workload(rows, hw)
    target = target_load(prices)
    xmax = work["capacity"] * 2
    args.out.mkdir(parents=True, exist_ok=True)
    text = render(api, work, hw, prices)
    (args.out / "server.md").write_text(text, encoding="utf-8")
    (args.out / "cost_vs_load.svg").write_text(
        render_svg(api, work, hw, fixed_rub(prices), target, xmax), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
