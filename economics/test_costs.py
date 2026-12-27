"""Тесты без сети: python -m unittest economics.test_costs"""

import unittest

from economics.costs import calculate, call_cost, fixed_rub, monthly, run_cost, target_load

PRICES = {"usd_rub": {"rate": 100.0},
          "official": {"m": {"input": 1.0, "cached_input": 0.1, "cache_write": 1.25, "output": 5.0}},
          "fixed_rub_per_month": [{"rub": 500}, {"rub": 300}],
          "load": {"orders_per_month": 1000, "requests_per_100_orders": 30}}
LOST = {"input_tokens": None, "output_tokens": None, "http_status": 0}


def call(tokens_in, tokens_out, cached=0, written=0, cost=None):
    usage = {"prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written}}
    if cost is not None:
        usage["cost"] = cost
    return {"input_tokens": tokens_in, "output_tokens": tokens_out, "usage_raw": usage}


def row(*calls, model="m", solved=True, repeat=1):
    return {"model": model, "solved": solved, "repeat": repeat, "calls": list(calls),
            "input_tokens": sum(c["input_tokens"] or 0 for c in calls), "cached_input_tokens": 0}


class CostsTest(unittest.TestCase):
    def test_cache_is_not_counted_twice(self):
        cost = call_cost(call(1000, 100, cached=500, written=300), PRICES["official"]["m"])
        self.assertAlmostEqual(cost, (200 * 1.0 + 500 * 0.1 + 300 * 1.25 + 100 * 5.0) / 1e6)

    def test_all_calls_of_a_run_are_summed(self):
        self.assertAlmostEqual(run_cost(row(LOST, call(1000, 100), call(1200, 100)), PRICES), 0.0032)

    def test_gateway_cost_is_used_and_missing_price_is_an_error(self):
        self.assertEqual(run_cost(row(call(1000, 100, cost=0.5), model="x"), PRICES), 0.5)
        with self.assertRaises(ValueError):
            run_cost(row(call(1000, 100), model="x"), PRICES)

    def test_failed_runs_raise_the_cost_of_a_solved_task(self):
        # Пример из задания: 10 запусков стоят 90 ₽, решено 9 задач, одна стоит 10 ₽.
        rows = [row(call(1, 1, cost=0.09), model="x", solved=i > 0) for i in range(10)]
        self.assertAlmostEqual(calculate(rows, PRICES)[0]["per_solved"], 10.0)

    def test_no_solved_tasks(self):
        item = calculate([row(call(1, 1, cost=0.09), model="x", solved=False)], PRICES)[0]
        self.assertIsNone(item["per_solved"])
        self.assertAlmostEqual(item["total_usd"], 0.09)

    def test_monthly_budget(self):
        self.assertEqual(target_load(PRICES), 300)
        self.assertEqual(monthly(2.0, 300, fixed_rub(PRICES)), 1400)


if __name__ == "__main__":
    unittest.main()
