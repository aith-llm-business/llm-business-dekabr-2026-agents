"""Простой BM25-ретривер без зависимостей — только для демо и проверки run_eval.py.

Основной ретривер команды — context/retriever.py. Этот файл нужен, чтобы
оценку можно было прогнать до его готовности и как базовую линию для сравнения.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

DEFAULT_KB = Path(__file__).resolve().parent / "sample" / "kb"
PROJECT_KB = Path(__file__).resolve().parents[1] / "data" / "kb"
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")
STOP = {"и", "в", "во", "на", "по", "с", "со", "к", "о", "об", "от", "до", "за", "из", "у",
        "а", "но", "что", "как", "ли", "не", "я", "мы", "вы", "он", "она", "это", "если",
        "уже", "есть", "можно", "у", "вас", "мне", "мой", "моя", "для", "или"}


def tokenize(text: str) -> list[str]:
    # Грубый стемминг: обрезаем слово до 5 символов (покрывает большинство окончаний).
    return [t[:5] for t in TOKEN_RE.findall(text.lower().replace("ё", "е")) if t not in STOP]


@lru_cache(maxsize=4)
def _index(kb_dir: str):
    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path(kb_dir).glob("*.md"))
            if p.name.lower() != "readme.md"}
    toks = {d: tokenize(t) for d, t in docs.items()}
    df = Counter(term for ts in toks.values() for term in set(ts))
    avgdl = sum(len(ts) for ts in toks.values()) / max(len(toks), 1)
    return docs, toks, df, avgdl


def retrieve(query: str, k: int = 3, kb_dir: Path = DEFAULT_KB, k1: float = 1.5, b: float = 0.75):
    docs, toks, df, avgdl = _index(str(kb_dir))
    n = len(docs)
    q = tokenize(query)
    scored = []
    for doc_id, ts in toks.items():
        tf = Counter(ts)
        score = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(ts) / avgdl))
        if score > 0:
            scored.append({"id": doc_id, "score": round(score, 4), "text": docs[doc_id]})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def retrieve_kb(query: str, k: int = 3):
    """Тот же BM25 по целым документам data/kb — базовая линия для сравнения с context/retriever.py."""
    return retrieve(query, k=k, kb_dir=PROJECT_KB)
