import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cord_receipts as cr
from grade import score_case
from suite import load_suite


def word(text, x, y):
    return {"quad": {"x1": x, "y1": y, "x2": x + 40, "y2": y, "x3": x + 40, "y3": y + 12, "x4": x, "y4": y + 12},
            "text": text, "is_key": 0, "row_id": y}


def ground_truth(items, total, sub_total=None):
    lines, y = [], 10
    for name, price in items:
        lines.append({"words": [word(name, 10, y), word(price, 200, y)], "category": "menu.nm", "group_id": y})
        y += 20
    lines.append({"words": [word("TOTAL", 10, y), word(total.get("total_price", ""), 200, y)],
                  "category": "total.total_price", "group_id": y})
    parse = {"menu": [{"nm": n, "price": p} for n, p in items], "total": total}
    if sub_total:
        parse["sub_total"] = sub_total
    return json.dumps({"gt_parse": parse, "valid_line": lines, "meta": {}})


class RupiahTests(unittest.TestCase):
    def test_grouping_and_cents(self):
        for raw, minor in (("59.000", 5_900_000), ("1,591,600", 159_160_000), ("1.591.600", 159_160_000),
                           ("25,000.00", 2_500_000), ("45.000,00", 4_500_000), ("Rp 12.500", 1_250_000),
                           (18000, 1_800_000)):
            self.assertEqual(cr.rupiah(raw), minor, raw)

    def test_nothing_to_read(self):
        for raw in ("", "-5.000", "0", None, "abc"):
            self.assertIsNone(cr.rupiah(raw), raw)


class ReceiptTests(unittest.TestCase):
    def test_a_meal_keeps_its_total_and_traits(self):
        stats = Counter()
        receipt = cr.receipt_from(ground_truth([("NASI GORENG", "25.000"), ("ES TEH", "5.000")],
                                               {"total_price": "33.000", "cashprice": "50.000",
                                                "changeprice": "17.000"},
                                               {"subtotal_price": "30.000", "tax_price": "3.000"}), "k", stats)
        self.assertEqual(receipt["amount"], 3_300_000)
        self.assertEqual(receipt["text"].splitlines()[0], "NASI GORENG 25.000")
        self.assertTrue({"cash_and_change_printed", "tax_or_service_added"} <= set(receipt["traits"]))
        self.assertNotIn("total_not_in_text", receipt["traits"])

    def test_dropped(self):
        stats = Counter()
        self.assertIsNone(cr.receipt_from(ground_truth([("KOPI", "10.000")], {}), "a", stats))
        no_total = json.dumps({"gt_parse": {"menu": []}, "valid_line": []})
        self.assertIsNone(cr.receipt_from(no_total, "b", stats))
        several = json.dumps({"gt_parse": {"total": [{"total_price": "1"}, {"total_price": "2"}]}, "valid_line": []})
        self.assertIsNone(cr.receipt_from(several, "c", stats))
        cash_only = ground_truth([("KOPI", "10.000")], {"cashprice": "20.000"})
        self.assertIsNone(cr.receipt_from(cash_only, "d", stats))
        self.assertEqual(stats, Counter({"dropped:unreadable_total": 2, "dropped:no_total": 1,
                                         "dropped:several_totals": 1}))

    def test_the_total_paid_when_none_is_labelled(self):
        for total, sub, paid in (({"cashprice": "50.000", "changeprice": "14.000"}, {}, 3_600_000),
                                 ({"total_etc": "20.000", "cashprice": "50.000"}, {}, 2_000_000),
                                 ({"creditcardprice": "3,112,800"}, {}, 311_280_000),
                                 ({"cashprice": "36.000"}, {"subtotal_price": "36.000"}, 3_600_000)):
            self.assertEqual(cr.paid_total(total, sub)[0], paid, total)
        self.assertEqual(cr.paid_total({"total_price": ["55,834", "55,800"]}, {}), (None, None))

    def test_only_a_meal_has_its_category_graded(self):
        self.assertTrue(cr.is_meal([{"nm": "NASI GORENG"}, {"nm": "ES TEH"}, {"nm": "KRP"}]))
        self.assertTrue(cr.is_meal({"nm": "ICED LATTE"}))
        self.assertFalse(cr.is_meal([{"nm": "TT"}, {"nm": "ORI SLMN"}]))
        self.assertFalse(cr.is_meal([{"nm": "SOSRO TEH BOTOL 350ML"}, {"nm": "AQUA"}]))
        self.assertFalse(cr.is_meal([{"nm": "- TICKET CP"}]))


class SuiteTests(unittest.TestCase):
    def test_gold_wants_no_merchant_no_date_and_the_total(self):
        receipts = [cr.receipt_from(ground_truth([(f"NASI {i}", "10.000")], {"total_price": f"{i + 1}0.000"}),
                                    f"k{i}", Counter()) for i in range(10)]
        cases, users = cr.build_split(receipts, "dev-cord", 61, 4)
        self.assertEqual((len(cases), len(users)), (10, 3))
        self.assertTrue(all(not u["records"] and u["localCurrency"] == "IDR" for u in users))
        for case in cases:
            gold = case["gold"]
            self.assertEqual((gold["merchant"], gold["merchantAccepted"], gold["purchaseDate"], gold["purchaseTime"]),
                             ("", [], "", ""))
            self.assertEqual(gold["currencyCode"], "IDR")
            self.assertEqual(gold["categoryMode"], "listed")
            self.assertTrue(gold["categoryAccepted"] and set(gold["categoryAccepted"]) <= {"Dining", "Coffee"})
        self.assertEqual(cr.build_split(receipts, "dev-cord", 61, 4), (cases, users))

    def test_built_from_a_parquet_folder(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow isn't installed")
        source, out = tempfile.mkdtemp(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, source)
        self.addCleanup(shutil.rmtree, out)
        os.makedirs(os.path.join(source, "data"))
        rows = [ground_truth([(f"NASI {i}", "10.000")], {"total_price": f"{i + 1}0.000"}) for i in range(5)]
        rows.append(ground_truth([("- TICKET CP", "60.000")], {"total_price": "60.000"}))
        for split, part in (("train", rows[:4]), ("validation", rows[3:5]), ("test", rows[5:])):
            pq.write_table(pa.table({"ground_truth": part}), os.path.join(source, "data", f"{split}-0.parquet"))
        sys.argv = ["cord_receipts.py", "--source", source, "--out-dir", out]
        with contextlib.redirect_stdout(io.StringIO()):
            cr.main()
        train_meta, train_cases, _ = load_suite(os.path.join(out, "train-cord"))
        eval_meta, eval_cases, users = load_suite(os.path.join(out, "dev-cord"))
        self.assertEqual((train_meta["cases"], eval_meta["cases"]), (3, 3))
        self.assertFalse({c["content"] for c in train_cases} & {c["content"] for c in eval_cases})
        self.assertEqual(eval_meta["licence"], "CC-BY-4.0")
        case = next(c for c in eval_cases if c["gold"]["categoryAccepted"])
        draft = {"is_spending": True, "merchant": "", "payment_instrument": "", "amount_minor":
                 case["gold"]["amountMinorUnits"], "currency": "IDR", "date": "", "time": "",
                 "category": case["gold"]["categoryAccepted"][0], "proposed_category": "", "tags": [],
                 "proposed_tag": "", "note": "", "confidence": 0.9}
        scores = score_case(case, {"status": "needs_review", "draft": draft}, users[case["user"]])
        self.assertEqual(scores["record_all"], 1.0)
        ticket = next(c for c in eval_cases if "TICKET" in c["content"])
        self.assertEqual((ticket["gold"]["categoryMode"], ticket["gold"]["categoryAccepted"]), ("any", []))
        draft = {**draft, "amount_minor": ticket["gold"]["amountMinorUnits"], "category": "Shopping"}
        scores = score_case(ticket, {"status": "needs_review", "draft": draft}, users[ticket["user"]])
        self.assertEqual(scores["category"], 1.0)


if __name__ == "__main__":
    unittest.main()
