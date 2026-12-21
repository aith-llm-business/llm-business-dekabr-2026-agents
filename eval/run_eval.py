"""Оценка качества сборки контекста (RAG) на тестовом наборе.

Считает Hit Rate@K и MRR@K, разбивку по типам вопросов, проверку
вопросов без ответа и сохраняет отчёт в eval/results/.

Запуск (из корня репозитория):
    python eval/run_eval.py                       # context/retriever.py + eval/testset.jsonl
    python eval/run_eval.py --k 5
    python eval/run_eval.py --demo                # демо-данные из eval/sample/

Формат строки testset.jsonl:
    {"question": "...", "relevant_doc_ids": ["delivery_terms"], "type": "typical"}
    type: typical | complex | no_answer. Для no_answer relevant_doc_ids = [].

Ретривер: функция retrieve(query, k) -> список фрагментов, у каждого есть
id документа и score (dict с ключами id/doc_id и score либо кортеж (id, score)).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"

# Альтернативные имена полей, чтобы не зависеть от точного формата testset.
QUESTION_KEYS = ("question", "query", "text")
RELEVANT_KEYS = ("relevant_doc_ids", "relevant_ids", "expected_ids", "gold_ids", "doc_ids", "relevant")
TYPE_KEYS = ("type", "category", "kind")
NO_ANSWER_TYPES = {"no_answer", "без ответа", "none", "out_of_scope"}


# ---------- метрики ----------

def first_hit_rank(retrieved: list[str], relevant: set[str]) -> int | None:
    """Позиция (с 1) первого релевантного документа или None."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return rank
    return None


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    rank = first_hit_rank(retrieved[:k], relevant)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str], k: int) -> float:
    rank = first_hit_rank(retrieved[:k], relevant)
    return 1.0 / rank if rank is not None else 0.0


# ---------- загрузка данных ----------

def _pick(row: dict, keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return default


@dataclass
class Case:
    id: str
    question: str
    relevant: set[str]
    type: str

    @property
    def is_no_answer(self) -> bool:
        return self.type in NO_ANSWER_TYPES or not self.relevant


def load_testset(path: Path) -> list[Case]:
    cases = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            row = json.loads(line)
            question = _pick(row, QUESTION_KEYS)
            if not question:
                raise ValueError(f"{path}:{line_no}: нет поля с вопросом {QUESTION_KEYS}")
            relevant = _pick(row, RELEVANT_KEYS, []) or []
            if isinstance(relevant, str):
                relevant = [relevant]
            cases.append(Case(
                id=str(row.get("id", f"q{line_no:02d}")),
                question=question,
                relevant={normalize_doc_id(r) for r in relevant},
                type=str(_pick(row, TYPE_KEYS, "typical")).strip().lower(),
            ))
    return cases


def normalize_doc_id(raw: Any) -> str:
    """'returns#2', 'returns::chunk_2' -> 'returns' (оцениваем на уровне документа)."""
    s = str(raw)
    for sep in ("::", "#"):
        s = s.split(sep, 1)[0]
    return s.strip()


def parse_hits(results: Any) -> list[tuple[str, float]]:
    """Приводит ответ ретривера к списку (doc_id, score) без повторов документов."""
    parsed: list[tuple[str, float]] = []
    seen: set[str] = set()
    for item in results or []:
        if isinstance(item, dict):
            raw_id = item.get("doc_id") or item.get("id") or item.get("source")
            score = item.get("score", 0.0)
        elif isinstance(item, (list, tuple)):
            raw_id, score = item[0], (item[1] if len(item) > 1 else 0.0)
        else:  # объект с атрибутами
            raw_id = getattr(item, "doc_id", None) or getattr(item, "id", None)
            score = getattr(item, "score", 0.0)
        doc_id = normalize_doc_id(raw_id)
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            parsed.append((doc_id, float(score or 0.0)))
    return parsed


def load_retriever(spec: str) -> Callable[[str, int], Any]:
    """spec = 'module.path:function'."""
    module_name, _, func_name = spec.partition(":")
    sys.path.insert(0, str(ROOT))
    module = importlib.import_module(module_name)
    return getattr(module, func_name or "retrieve")


# ---------- оценка ----------

@dataclass
class CaseResult:
    case: Case
    retrieved: list[tuple[str, float]] = field(default_factory=list)
    hit: float = 0.0
    rr: float = 0.0
    error: str | None = None

    @property
    def top_score(self) -> float | None:
        return self.retrieved[0][1] if self.retrieved else None


def evaluate(cases: list[Case], retrieve: Callable, k: int) -> list[CaseResult]:
    out = []
    for case in cases:
        res = CaseResult(case)
        try:
            res.retrieved = parse_hits(retrieve(case.question, k=k))[:k]
        except Exception as exc:  # ошибка ретривера не должна ронять весь прогон
            res.error = f"{type(exc).__name__}: {exc}"
        ids = [d for d, _ in res.retrieved]
        if not case.is_no_answer:
            res.hit = hit_at_k(ids, case.relevant, k)
            res.rr = reciprocal_rank(ids, case.relevant, k)
        out.append(res)
    return out


def summarize(results: list[CaseResult], k: int, threshold: float | None) -> dict:
    answerable = [r for r in results if not r.case.is_no_answer]
    no_answer = [r for r in results if r.case.is_no_answer]

    def agg(rs: list[CaseResult]) -> dict:
        n = len(rs)
        return {
            "n": n,
            f"hit_rate@{k}": round(sum(r.hit for r in rs) / n, 3) if n else None,
            f"mrr@{k}": round(sum(r.rr for r in rs) / n, 3) if n else None,
        }

    by_type: dict[str, dict] = {}
    for t in sorted({r.case.type for r in answerable}):
        by_type[t] = agg([r for r in answerable if r.case.type == t])

    summary = {
        "k": k,
        "total_cases": len(results),
        "answerable": agg(answerable),
        "by_type": by_type,
        "no_answer": {"n": len(no_answer)},
        "retriever_errors": sum(1 for r in results if r.error),
    }
    if threshold is not None and no_answer:
        # Вопрос без ответа считается корректно отклонённым, если лучший score ниже порога.
        rejected = [r for r in no_answer if r.top_score is None or r.top_score < threshold]
        false_reject = [r for r in answerable if r.top_score is None or r.top_score < threshold]
        summary["no_answer"].update({
            "threshold": threshold,
            "correct_rejection_rate": round(len(rejected) / len(no_answer), 3),
            "answerable_wrongly_rejected": len(false_reject),
        })
    return summary


# ---------- отчёт ----------

def _fmt(v: Any) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render_markdown(summary: dict, results: list[CaseResult], meta: dict) -> str:
    k = summary["k"]
    hr, mrr = f"hit_rate@{k}", f"mrr@{k}"
    lines = [
        "# Результаты оценки сборки контекста",
        "",
        f"- Ретривер: `{meta['retriever']}`",
        f"- Тестовый набор: `{meta['testset']}` ({summary['total_cases']} вопросов)",
        f"- K = {k}",
        "",
        "## Итог",
        "",
        "| Группа | N | Hit Rate@K | MRR@K |",
        "|---|---|---|---|",
        f"| **все с ответом** | {summary['answerable']['n']} | "
        f"**{_fmt(summary['answerable'][hr])}** | **{_fmt(summary['answerable'][mrr])}** |",
    ]
    for t, s in summary["by_type"].items():
        lines.append(f"| {t} | {s['n']} | {_fmt(s[hr])} | {_fmt(s[mrr])} |")

    na = summary["no_answer"]
    lines += ["", f"Вопросов без ответа: {na['n']}."]
    if "correct_rejection_rate" in na:
        lines.append(
            f"При пороге score < {na['threshold']}: корректно отклонено "
            f"{_fmt(na['correct_rejection_rate'])}, ошибочно отклонено вопросов с ответом: "
            f"{na['answerable_wrongly_rejected']}."
        )
    if summary["retriever_errors"]:
        lines.append(f"Ошибок ретривера: {summary['retriever_errors']}.")

    lines += ["", "## По вопросам", "",
              "| id | тип | вопрос | эталон | найдено (score) | ранг |",
              "|---|---|---|---|---|---|"]
    for r in results:
        found = ", ".join(f"{d} ({s:.2f})" for d, s in r.retrieved) or (r.error or "—")
        rank = first_hit_rank([d for d, _ in r.retrieved], r.case.relevant)
        mark = "n/a" if r.case.is_no_answer else (str(rank) if rank else "✗")
        q = r.case.question.replace("|", "/")
        lines.append(f"| {r.case.id} | {r.case.type} | {q} | "
                     f"{', '.join(sorted(r.case.relevant)) or '—'} | {found} | {mark} |")

    misses = [r for r in results if not r.case.is_no_answer and r.hit == 0]
    lines += ["", "## Промахи (для разбора ошибок)", ""]
    if not misses:
        lines.append("Промахов нет.")
    for r in misses:
        got = ", ".join(d for d, _ in r.retrieved) or (r.error or "ничего")
        lines.append(f"- **{r.case.id}** ({r.case.type}) «{r.case.question}» — "
                     f"ожидали {', '.join(sorted(r.case.relevant))}, получили: {got}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--testset", type=Path, default=EVAL_DIR / "testset.jsonl")
    p.add_argument("--retriever", default="context.retriever:retrieve",
                   help="модуль:функция, по умолчанию context.retriever:retrieve")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--no-answer-threshold", type=float, default=None,
                   help="порог score для проверки вопросов без ответа")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "results")
    p.add_argument("--demo", action="store_true",
                   help="демо: eval/sample/testset.jsonl + eval.baseline_retriever")
    args = p.parse_args(argv)

    if args.demo:
        args.testset = EVAL_DIR / "sample" / "testset.jsonl"
        args.retriever = "eval.baseline_retriever:retrieve"
        args.out = EVAL_DIR / "results" / "demo"

    # Относительные пути считаем от текущей папки, отчёты — относительно корня репозитория.
    args.testset = args.testset.resolve()
    args.out = args.out.resolve()

    cases = load_testset(args.testset)
    retrieve = load_retriever(args.retriever)
    results = evaluate(cases, retrieve, args.k)
    summary = summarize(results, args.k, args.no_answer_threshold)

    meta = {"retriever": args.retriever, "testset": _rel(args.testset)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.md").write_text(render_markdown(summary, results, meta), encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps({
        "meta": meta,
        "summary": summary,
        "cases": [{
            "id": r.case.id, "type": r.case.type, "question": r.case.question,
            "relevant": sorted(r.case.relevant),
            "retrieved": [{"doc_id": d, "score": s} for d, s in r.retrieved],
            "hit": r.hit, "rr": r.rr, "error": r.error,
        } for r in results],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    a = summary["answerable"]
    print(f"Hit Rate@{args.k} = {_fmt(a[f'hit_rate@{args.k}'])}, "
          f"MRR@{args.k} = {_fmt(a[f'mrr@{args.k}'])} (N={a['n']})")
    for t, s in summary["by_type"].items():
        print(f"  {t:10s} N={s['n']:3d}  HR={_fmt(s[f'hit_rate@{args.k}'])}  MRR={_fmt(s[f'mrr@{args.k}'])}")
    print(f"Отчёт: {_rel(args.out / 'results.md')}")
    return 0


def _rel(path: Path) -> str:
    """Путь относительно корня репозитория (или как есть, если он вне репозитория)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    sys.exit(main())
