"""Юнит-тесты метрик: python -m pytest eval/test_metrics.py  (или python eval/test_metrics.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.run_eval import hit_at_k, normalize_doc_id, parse_hits, reciprocal_rank  # noqa: E402


def test_hit_and_rr():
    retrieved = ["a", "b", "c"]
    assert hit_at_k(retrieved, {"b"}, 3) == 1.0
    assert hit_at_k(retrieved, {"c"}, 2) == 0.0
    assert reciprocal_rank(retrieved, {"b"}, 3) == 0.5
    assert reciprocal_rank(retrieved, {"x"}, 3) == 0.0
    assert reciprocal_rank(retrieved, {"c", "a"}, 3) == 1.0


def test_parse_hits_formats_and_dedup():
    hits = parse_hits([{"id": "doc#1", "score": 0.9}, ("doc::2", 0.8), {"doc_id": "other", "score": 0.1}])
    assert hits == [("doc", 0.9), ("other", 0.1)]
    assert normalize_doc_id("returns_policy#3") == "returns_policy"


if __name__ == "__main__":
    test_hit_and_rr()
    test_parse_hits_formats_and_dedup()
    print("ok")
