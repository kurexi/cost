import unittest

from spending_agent import tools
from spending_agent.ledger import Snapshot
from tests.fixtures import record, sample_ledger


class CalculatorTests(unittest.TestCase):
    def test_exact_decimal_sum(self):
        self.assertEqual(tools.calculator({"expression": "4.50 + 3.25 + 1.20"}).message, "4.50 + 3.25 + 1.20 = 8.95")

    def test_precedence_and_parentheses(self):
        self.assertIn("= 14", tools.calculator({"expression": "2 + 3 * 4"}).message)
        self.assertIn("= 20", tools.calculator({"expression": "(2 + 3) * 4"}).message)

    def test_currency_symbol_is_an_instructive_error(self):
        answer = tools.calculator({"expression": "£4 + 2"})
        self.assertEqual(answer.summary, "invalid expression")
        self.assertIn("Unsupported character", answer.message)

    def test_division_by_zero_answers(self):
        self.assertEqual(tools.calculator({"expression": "1 / 0"}).summary, "invalid expression")


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = sample_ledger().snapshot()

    def test_records_need_a_condition(self):
        self.assertEqual(tools.query_records(self.snapshot, {}).summary, "invalid query")

    def test_records_by_merchant_group_spellings(self):
        answer = tools.query_records(self.snapshot, {"merchant": "tesco"})
        self.assertIn("Tesco, filed under Groceries: 3 records", answer.message)
        self.assertIn("Tesco Cafe, filed under Coffee", answer.message)
        self.assertNotIn("about weekly", answer.message)
        self.assertIn("latest 2026-10-15, 2026-10-08, 2026-10-01", answer.message)
        self.assertIn('Note: "Groceries: eggs"', answer.message)
        self.assertIn("[r4] 2026-10-20 | Tesco Cafe", answer.message)
        self.assertNotIn("[r4]", answer.evidence)

    def test_records_by_id_shows_full_record_and_saved_text(self):
        from spending_agent.ledger import Record
        saved = Record(id="s012", date="2026-10-01", time="08:15", merchant="Costa",
                       payment_instrument="Monzo", amount_minor=450, currency="GBP",
                       category="Coffee", tags=["Work"], note="Flat white",
                       content="Monzo alert: -£4.50 at COSTA", created_at="2026-10-02")
        snapshot = Snapshot(records=[saved], categories=["Coffee"], tags=["Work"])
        for query in ("s012", "[s012]"):
            answer = tools.query_records(snapshot, {"id": query})
            self.assertEqual(answer.summary, "record s012")
            self.assertIn("Saved record [s012]", answer.message)
            self.assertIn("2026-10-01 08:15 (recorded 2026-10-02)", answer.message)
            self.assertIn("Monzo alert: -£4.50 at COSTA", answer.message)
        missing = tools.query_records(snapshot, {"id": "nope"})
        self.assertEqual(missing.summary, "no records")
        self.assertIn('No record in the ledger has id "nope"', missing.message)

    def test_records_by_short_or_cjk_text(self):
        snapshot = Snapshot(records=[record("cjk", "2026-10-01", "ノルメストア", 253, note="牛乳", currency="JPY"),
                                     record("ltd", "2026-10-02", "Tesco Ltd", 500, currency="GBP")],
                            categories=[], tags=[])
        self.assertIn("ノルメストア", tools.query_records(snapshot, {"text": "牛乳"}).message)
        self.assertIn("Tesco Ltd", tools.query_records(snapshot, {"text": "Ltd"}).message)

    def test_records_show_tags(self):
        self.assertIn("tagged Health (2)", tools.query_records(self.snapshot, {"merchant": "PureGym"}).message)

    def test_records_by_exact_amount(self):
        answer = tools.query_records(self.snapshot, {"amount": "24.99"})
        self.assertIn("PureGym", answer.message)
        self.assertNotIn("Tesco", answer.message)

    def test_records_rejects_bad_date(self):
        self.assertIn("2026-03-31", tools.query_records(self.snapshot, {"from": "last week"}).message)

    def test_records_no_match_discourages_variations(self):
        self.assertIn("don't try variations", tools.query_records(self.snapshot, {"merchant": "Waitrose"}).message)

    def test_categories_listed_without_pattern(self):
        answer = tools.query_categories(self.snapshot, {})
        self.assertIn("- Eating Out: no records yet.", answer.message)
        self.assertIn("- Groceries: 5 records", answer.message)

    def test_categories_fuzzy(self):
        self.assertIn("Groceries", tools.query_categories(self.snapshot, {"pattern": "grocries"}).message)

    def test_merchants_show_filing_and_instrument(self):
        answer = tools.query_merchants(self.snapshot, {"pattern": "M&S"})
        self.assertIn("filed under Groceries (1)", answer.message)
        self.assertIn("paid with Monzo", answer.message)
        self.assertIn("  [r5] 2026-09-12 | 8.99 GBP", answer.message)
        self.assertNotIn("[r5]", answer.evidence)

    def merchant_line(self, *records):
        snapshot = Snapshot(records=list(records), categories=[], tags=[])
        return tools.query_merchants(snapshot, {"pattern": "Primark"}).evidence

    def test_merchants_show_a_change_of_category(self):
        line = self.merchant_line(record("a", "2026-10-03", "Primark", 100, "Shopping"),
                                  *(record(f"b{n}", f"2026-09-0{n}", "Primark", 100, "Clothing") for n in (1, 2, 3)),
                                  record("c", "2026-10-02", "Primark", 100, "Shopping"),
                                  record("d", "2026-10-04", "Primark", 100))
        self.assertIn("filed under Clothing (3), Shopping (2), the latest 2 under Shopping;", line)

    def test_merchants_on_the_same_day_go_by_filing_order(self):
        line = self.merchant_line(record("a", "2026-10-01", "Primark", 100, "Clothing"),
                                  record("b", "2026-10-01", "Primark", 100, "Shopping"),
                                  record("c", "someday", "Primark", 100, "Clothing"))
        self.assertIn("filed under Clothing (2), Shopping (1), the latest one under Shopping;", line)

    def test_merchants_with_one_category_show_no_latest(self):
        line = self.merchant_line(record("a", "2026-10-01", "Primark", 100, "Clothing"),
                                  record("b", "2026-10-02", "Primark", 100, "Clothing"))
        self.assertEqual(line, "- Primark: 2 records; filed under Clothing (2); each 1.00 GBP; last 2026-10-02.")

    def test_merchants_show_tags(self):
        line = self.merchant_line(record("a", "2026-10-01", "Primark", 100, "Clothing", tags=("Work", "Japan Trip")),
                                  record("b", "2026-10-02", "Primark", 100, "Clothing", tags=("Work",)))
        self.assertIn("filed under Clothing (2); tagged Work (2), Japan Trip (1); each", line)

    def test_merchants_need_a_pattern(self):
        self.assertEqual(tools.query_merchants(self.snapshot, {}).summary, "invalid query")

    def test_tags_have_a_shape(self):
        answer = tools.query_tags(self.snapshot, {})
        self.assertIn("Japan Trip: 2 records; first 2026-08-02, last 2026-08-05", answer.message)
        self.assertIn("Health: 2 records; first 2026-03-01, last 2026-09-01", answer.message)
        self.assertIn("- Work: no records yet.", answer.message)
        single = Snapshot(records=[record("t1", "2026-09-15", "Cafe", 300, tags=("Trip",))],
                          categories=[], tags=["Trip"])
        self.assertIn("Trip: 1 record; on 2026-09-15", tools.query_tags(single, {}).message)

    def test_bad_dates_never_raise(self):
        snapshot = Snapshot(records=[record("x", "someday", "Tesco", 100, "Groceries", tags=("Odd",))],
                            categories=["Groceries"], tags=["Odd"])
        self.assertIn("undated", tools.query_tags(snapshot, {"pattern": "odd"}).message)
        self.assertIn("Tesco", tools.query_merchants(snapshot, {"pattern": "tesco"}).message)
        self.assertIn("Tesco", tools.query_records(snapshot, {"merchant": "tesco"}).message)


class MemoryTests(unittest.TestCase):
    def test_append_to_empty(self):
        memory, answer = tools.memory_append("", {"text": "Monzo is a card, not a shop."})
        self.assertEqual(memory, "Monzo is a card, not a shop.")
        self.assertEqual(answer.summary, "appended")

    def test_append_adds_a_line(self):
        memory, _ = tools.memory_append("one", {"text": "two"})
        self.assertEqual(memory, "one\ntwo")

    def test_append_over_limit_is_refused_not_truncated(self):
        memory, answer = tools.memory_append("x" * 990, {"text": "y" * 20})
        self.assertIsNone(memory)
        self.assertIn("1000-character limit", answer.message)

    def test_replace_exact_passage(self):
        memory, _ = tools.memory_replace("Tesco cafe is Coffee.\nUser is in UK.", {"old": "UK", "new": "Japan"})
        self.assertEqual(memory, "Tesco cafe is Coffee.\nUser is in Japan.")

    def test_replace_empty_new_removes_the_line(self):
        memory, answer = tools.memory_replace("a\nb\nc", {"old": "b", "new": ""})
        self.assertEqual(memory, "a\nc")
        self.assertEqual(answer.summary, "removed")

    def test_replace_missing_or_ambiguous_passage_refused(self):
        self.assertIsNone(tools.memory_replace("abc", {"old": "zzz", "new": "y"})[0])
        memory, answer = tools.memory_replace("ab ab", {"old": "ab", "new": "y"})
        self.assertIsNone(memory)
        self.assertEqual(answer.summary, "refused, ambiguous")


if __name__ == "__main__":
    unittest.main()
