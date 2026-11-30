import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import nonspending as ns
from grade import score_case
from sft_data import FROZEN_SUITES


class NonSpendingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = ns.frozen_contents(FROZEN_SUITES)
        cls.cases, cls.users, cls.stats = ns.build(5, 1, 30, 0.5, cls.frozen)

    def test_every_kind_renders_in_every_home_locale(self):
        rng = random.Random(0)
        for user in self.users:
            for kind in ns.KINDS:
                for _ in range(40):
                    self.assertTrue(ns.message(rng, user, kind).strip())

    def test_messages_are_new_and_never_spending(self):
        contents = [c["content"] for c in self.cases]
        self.assertEqual(len(contents), len(set(contents)))
        self.assertFalse(set(contents) & self.frozen)
        self.assertEqual({c["homeLocale"] for c in self.cases}, {u["home"] for u in self.users})
        self.assertEqual(set(self.stats) - {"repeat_redrawn"}, set(ns.KINDS))
        for case in self.cases:
            self.assertFalse(case["gold"]["isSpending"])
            self.assertEqual(case["expectedStatus"], "not_spending")

    def test_deterministic(self):
        again, users, _ = ns.build(5, 1, 30, 0.5, self.frozen)
        self.assertEqual((again, users), (self.cases, self.users))

    def test_graded_right_only_when_not_spending(self):
        users = {u["id"]: u for u in self.users}
        case = self.cases[0]
        draft = {"is_spending": False, "merchant": "", "payment_instrument": "", "total_amount": "",
                 "amount_minor": None, "currency": case["gold"]["currencyCode"], "date": "", "time": "",
                 "category": "", "proposed_category": "", "tags": [], "proposed_tag": "", "note": "",
                 "confidence": 0.9}
        right = score_case(case, {"status": "not_spending", "draft": draft}, users[case["user"]])
        self.assertEqual(right["record_all"], 1.0)
        draft = {**draft, "is_spending": True, "merchant": "Tesco", "amount_minor": 1000}
        wrong = score_case(case, {"status": "needs_review", "draft": draft}, users[case["user"]])
        self.assertEqual(wrong["record_core"], 0.0)


if __name__ == "__main__":
    unittest.main()
