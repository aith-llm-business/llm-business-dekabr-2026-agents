"""Тесты без сети: python -m unittest economics.test_economics"""

import json
import unittest

from economics.pipeline import FatalAPIError, RunResult, is_solved, parse_decision, run_pipeline
from economics.run_models import make_record
from economics.summarize import quantile, summarize
from eval.run_eval import Case

GOOD = json.dumps({"action": "answer", "reply": "Ответ", "sources": ["refunds"]})
CASE = Case(id="q01", question="?", relevant={"refunds"}, type="typical")


def retrieve(question, k):
    return [{"id": "refunds", "text": "текст", "score": 1.0}]


def body(text, tokens_in=100, tokens_out=10):
    return 200, {"model": "m", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out}}


def run(*responses):
    queue = list(responses)
    return run_pipeline("?", "m", lambda payload: queue.pop(0), retrieve, sleep=lambda s: None)


class PipelineTest(unittest.TestCase):
    def test_success(self):
        record = make_record(run(body(GOOD)), CASE, "m", 1, {})
        self.assertTrue(record["solved"])
        self.assertEqual((record["input_tokens"], record["output_tokens"], record["total_tokens"]), (100, 10, 110))

    def test_retry_and_repair_are_counted(self):
        record = make_record(run((503, {"error": "x"}), body("не json"), body(GOOD, 150, 20)), CASE, "m", 1, {})
        self.assertEqual((record["llm_calls"], record["total_tokens"], record["status"]), (3, 280, "ok"))
        self.assertIsNone(record["error"])

    def test_failures(self):
        self.assertEqual(run(*[(500, {"error": "x"})] * 3).error, "http_500")
        self.assertEqual(run(body(""), body("")).error, "invalid_json")
        self.assertEqual(len(run((400, {"error": "x"})).calls), 1)
        with self.assertRaises(FatalAPIError):
            run((402, {"error": "лимит"}))

    def test_missing_usage_is_not_zero(self):
        status, data = body(GOOD)
        del data["usage"]
        self.assertIsNone(make_record(run((status, data)), CASE, "m", 1, {})["total_tokens"])

    def test_parse_decision(self):
        self.assertIsNotNone(parse_decision(f"Вот {{ответ}}:\n```json\n{GOOD}\n```"))
        self.assertIsNone(parse_decision('{"action": "refund", "reply": "x", "sources": []}'))
        self.assertIsNone(parse_decision(None))

    def test_is_solved(self):
        def result(action, *sources):
            return RunResult(status="ok", action=action, sources=list(sources))
        self.assertTrue(is_solved(result("escalate"), set(), "no_answer"))
        self.assertFalse(is_solved(result("answer", "refunds"), set(), "no_answer"))
        self.assertFalse(is_solved(result("answer", "promo_codes"), {"refunds"}, "typical"))
        self.assertFalse(is_solved(result("escalate", "refunds"), {"refunds"}, "typical"))
        self.assertTrue(is_solved(result("escalate", "escalation"), {"refunds", "escalation"}, "complex"))

    def test_quantiles(self):
        self.assertEqual(quantile([4, 1, 3, 2], 0.5), 2.5)
        self.assertAlmostEqual(quantile(list(range(1, 101)), 0.95), 95.05)
        rows = [make_record(run(body(GOOD)), CASE, "m", 1, {}),
                make_record(run((400, {"error": "x"})), CASE, "m", 2, {})]
        summary = summarize(rows)[0]
        self.assertEqual((summary["runs"], summary["solved"], summary["errors"], summary["runs_without_usage"]),
                         (2, 1, 1, 1))

    def test_connection_errors_are_reported_separately(self):
        def row(seconds, *statuses):
            record = make_record(run(body(GOOD)), CASE, "m", 1, {})
            return record | {"duration_s": seconds, "calls": [{"http_status": s} for s in statuses]}
        summary = summarize([row(1.0, 200), row(3.0, 429, 200), row(40.0, 0, 200)])[0]
        self.assertEqual(summary["connection_error_runs"], 1)
        self.assertEqual(summary["duration_s_p50"], 3.0)
        self.assertEqual(summary["duration_s_no_conn_error_p50"], 2.0)


if __name__ == "__main__":
    unittest.main()
