#!/usr/bin/env python3
"""Проверка структуры eval/testset.jsonl для чекпоинта 2."""
import json
import sys
from collections import Counter
from pathlib import Path

ALLOWED_TYPES = {"typical", "complex", "no_answer"}
ALLOWED_DOC_IDS = {
    "delivery_terms", "delivery_cost", "pickup_points", "order_status",
    "order_change", "order_cancel", "returns_general", "returns_nonreturnable",
    "returns_process", "refunds", "payment_methods", "defective_goods",
    "promo_codes", "escalation",
}

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/testset.jsonl")
    rows = []
    errors = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"строка {line_no}: некорректный JSON: {exc}")
            continue

        required = {"question", "relevant_doc_ids", "type"}
        if set(row) != required:
            errors.append(f"строка {line_no}: ожидались поля {sorted(required)}, получены {sorted(row)}")
            continue
        if not isinstance(row["question"], str) or not row["question"].strip():
            errors.append(f"строка {line_no}: question должен быть непустой строкой")
        if not isinstance(row["relevant_doc_ids"], list):
            errors.append(f"строка {line_no}: relevant_doc_ids должен быть списком")
        else:
            unknown = set(row["relevant_doc_ids"]) - ALLOWED_DOC_IDS
            if unknown:
                errors.append(f"строка {line_no}: неизвестные id документов: {sorted(unknown)}")
            if row["type"] == "no_answer" and row["relevant_doc_ids"]:
                errors.append(f"строка {line_no}: для no_answer relevant_doc_ids должен быть пустым")
            if row["type"] != "no_answer" and not row["relevant_doc_ids"]:
                errors.append(f"строка {line_no}: для отвечаемого вопроса нужен хотя бы один эталонный id")
        if row["type"] not in ALLOWED_TYPES:
            errors.append(f"строка {line_no}: неизвестный type {row['type']!r}")
        rows.append(row)

    if errors:
        print("\\n".join(errors))
        return 1

    counts = Counter(row["type"] for row in rows)
    print(f"OK: {len(rows)} тестов")
    for kind in sorted(ALLOWED_TYPES):
        print(f"  {kind}: {counts[kind]}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
