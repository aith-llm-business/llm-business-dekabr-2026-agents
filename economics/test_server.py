"""Тесты без сети: python -m unittest economics.test_server"""

import unittest

from economics.server import (cheaper_range, electricity_rub, first_cheaper_load, intersection,
                              local_seconds, one_server_fixed, render_svg, servers_needed)

HW = {
    "purchase_rub": [{"rub": 3600}, {"rub": 3600}],
    "life_months": 36,
    "maintenance_share_per_year": 0.12,
    "hosting": {"rub": 100},
    "electricity": {"rub_per_kwh": 10},
    "power_w": {"idle": 100, "load": 500},
    "hours_per_month": 10,
    "speed": {"prefill_tok_s": 1000, "decode_tok_s": 100},
    "overhead_s": 0.5,
}


class ServerTest(unittest.TestCase):
    def test_second_server_after_capacity(self):
        self.assertEqual(servers_needed(0, 100), 1)
        self.assertEqual(servers_needed(100, 100), 1)
        self.assertEqual(servers_needed(101, 100), 2)

    def test_local_time_uses_published_speed(self):
        self.assertAlmostEqual(local_seconds(2000, 50, HW), 2 + 0.5 + 0.5)

    def test_idle_and_load_electricity(self):
        work = {"seconds_per_solved": 3600}
        # 1 задача = 1 час нагрузки, остальные 9 ч простой.
        self.assertAlmostEqual(electricity_rub(1, work, HW), (100 * 9 + 500 * 1) / 1000 * 10)

    def test_fixed_monthly_cost(self):
        fixed = one_server_fixed(HW)
        self.assertEqual(fixed["purchase"], 7200)
        self.assertAlmostEqual(fixed["amortization"], 200)
        self.assertAlmostEqual(fixed["maintenance"], 72)
        self.assertAlmostEqual(fixed["idle_electricity"], 10)
        self.assertAlmostEqual(fixed["fixed"], 382)

    def test_no_savings_inside_capacity(self):
        cross = intersection(50_000, 0.01, 2_140)
        self.assertGreater(cross, 10_000)
        self.assertEqual(cheaper_range(8_000, cross),
                         "в пределах мощности одного сервера экономии нет")
        self.assertIsNone(intersection(50_000, 0, 2_140))
        work = {"capacity": 100, "seconds_per_solved": 1}
        hw = HW | {"utilization_cap": 1, "hours_per_month": 10, "hosting": {"rub": 100}}
        self.assertIsNone(first_cheaper_load(0.01, 50, work, hw, 400))

    def test_graph_labels_currency_load_and_capacity(self):
        api = [{"model": "qwen/qwen4-35b-a3b", "per_solved": 0.01}]
        work = {"capacity": 100, "seconds_per_solved": 1}
        hw = HW | {"utilization_cap": 1}
        svg = render_svg(api, work, hw, 50, 30, 200)
        self.assertIn("₽", svg)
        self.assertIn("ожидаемые 30", svg)
        self.assertIn("мощность 1 сервера", svg)
        self.assertIn("пересечений нет", svg)
        self.assertIn("точки пересечения: нет", svg)
        self.assertIn("только API, ₽", svg)
        self.assertIn("qwen/qwen4-35b-a3b", svg)
        self.assertIn("свой сервер, Qwen4", svg)


if __name__ == "__main__":
    unittest.main()
