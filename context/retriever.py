"""Поиск релевантных фрагментов базы знаний интернет-магазина (BM25)"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any


_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_HEADING_RE = re.compile(r"(?m)^#{1,3}\s+.+$")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

_STOPWORDS = {"как", "что", "где", "когда", "если", "ли", "это", "для", "при", "после", "перед", "или", "и", "а", "в", "во", "на", "по", "из", "к", "с", "со", "за", "от", "до", "не", "можно", "нужно", "сколько", "есть"}


def _normalize_token(token: str) -> str:
    """Минимальная нормализация русских окончаний без внешних NLP-зависимостей."""
    token = token.lower().replace("ё", "е")
    if len(token) <= 4:
        return token

    # Срезаем типичные окончания и суффиксы; короткие основы не оставляем.
    suffixes = (
        "иями", "ями", "ами", "ого", "ему", "ыми", "ими", "иях",
        "ать", "ять", "ить", "еть", "ешь", "ете", "ют", "ут",
        "ала", "яли", "или", "ила", "или", "ать", "ять",
        "ами", "ями", "ах", "ях", "ов", "ев", "ей",
        "ам", "ям", "ом", "ем", "ой", "ый", "ий", "ая", "яя",
        "ое", "ее", "ые", "ие", "ую", "юю", "а", "я", "ы", "и",
        "у", "ю", "е", "о",
    )
    for suffix in suffixes:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[:-len(suffix)]
    return token


def _tokens(text: str) -> list[str]:
    return [
        normalized
        for raw in _TOKEN_RE.findall(text)
        if (normalized := _normalize_token(raw)) and normalized not in _STOPWORDS
    ]


def _read_document(path: Path) -> tuple[str, str]:
    content = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(content)
    doc_id = path.stem
    if match:
        for line in match.group(1).splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() == "id":
                doc_id = value.strip().strip("\"'")
                break
        content = content[match.end():]
    return doc_id, content.strip()


def _split_sections(content: str) -> list[str]:
    """Делит документ по Markdown-заголовкам, сохраняя заголовок в чанке"""
    matches = list(_HEADING_RE.finditer(content))
    if not matches:
        return [content] if content.strip() else []

    chunks = []
    if content[:matches[0].start()].strip():
        chunks.append(content[:matches[0].start()].strip())

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        chunk = content[match.start():end].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def _load_chunks(kb_dir: Path) -> list[dict[str, str]]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        doc_id, content = _read_document(path)
        for index, chunk in enumerate(_split_sections(content)):
            chunks.append({
                "id": doc_id,
                "chunk_id": f"{doc_id}#{index}",
                "text": chunk,
            })
    if not chunks:
        raise ValueError(f"В каталоге {kb_dir} не найдены Markdown-документы базы знаний")
    return chunks


class Retriever:
    """BM25-поиск по Markdown-фрагментам базы знаний."""

    def __init__(self, kb_dir: str | Path):
        self.kb_dir = Path(kb_dir)
        if not self.kb_dir.is_dir():
            raise FileNotFoundError(f"Каталог базы знаний не найден: {self.kb_dir}")

        self.chunks = _load_chunks(self.kb_dir)
        self.tokenized = [_tokens(item["text"]) for item in self.chunks]
        self.avgdl = sum(map(len, self.tokenized)) / max(len(self.tokenized), 1)
        self.doc_freq: dict[str, int] = {}
        for document in self.tokenized:
            for term in set(document):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

    def retrieve(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """
        Возвращает top-k фрагментов:
        [{"id": document_id, "chunk_id": ..., "text": ..., "score": float}, ...].
        """
        if not isinstance(query, str):
            raise TypeError("query должен быть строкой")
        if not isinstance(k, int):
            raise TypeError("k должен быть целым числом")
        if k <= 0 or not query.strip():
            return []

        query_terms = _tokens(query)
        if not query_terms:
            return []

        total_docs = len(self.chunks)
        k1, b = 1.5, 0.75
        scored = []

        for index, document in enumerate(self.tokenized):
            if not document:
                continue
            term_freq: dict[str, int] = {}
            for term in document:
                term_freq[term] = term_freq.get(term, 0) + 1

            doc_len = len(document)
            score = 0.0
            matched_terms = set()
            for term in set(query_terms):
                frequency = term_freq.get(term, 0)
                if not frequency:
                    continue
                matched_terms.add(term)
                df = self.doc_freq.get(term, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * doc_len / self.avgdl)
                score += idf * frequency * (k1 + 1) / denominator

            # Не возвращаем документы, совпавшие только по одному общему слову
            # в длинном запросе: это снижает число ложных результатов.
            if score > 0 and len(matched_terms) / len(set(query_terms)) >= 0.6:
                item = self.chunks[index]
                scored.append({
                    "id": item["id"],
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "score": float(score),
                })

        scored.sort(key=lambda item: (-item["score"], item["id"], item["chunk_id"]))
        return scored[:k]


# функция для использования без ручного создания объекта
_DEFAULT_RETRIEVER: Retriever | None = None


def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Ищет по data/kb относительно корня проекта."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        project_root = Path(__file__).resolve().parents[1]
        _DEFAULT_RETRIEVER = Retriever(project_root / "data" / "kb")
    return _DEFAULT_RETRIEVER.retrieve(query, k)
