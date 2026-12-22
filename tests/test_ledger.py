import os
import unittest

from spending_agent.ledger import Ledger
from tests.fixtures import record, sample_ledger


class LedgerTests(unittest.TestCase):
    def test_record_round_trip(self):
        ledger = sample_ledger(records=[record("a", "2026-11-01", "Lawson", 820, "Groceries",
                                               tags=("Japan Trip", "Work"), currency="JPY", note="onigiri, tea")])
        [back] = ledger.records()
        self.assertEqual((back.amount_minor, back.currency, back.tags), (820, "JPY", ["Japan Trip", "Work"]))
        self.assertEqual(back.note, "onigiri, tea")

    def test_categories_and_tags_include_those_used(self):
        snapshot = sample_ledger(categories=("Groceries",), tags=()).snapshot()
        self.assertIn("Travel", snapshot.categories)
        self.assertIn("Japan Trip", snapshot.tags)

    def test_create_is_idempotent(self):
        ledger = sample_ledger(records=[])
        again = Ledger.create(ledger.folder, ["groceries", "Pets"], ["work"])
        self.assertEqual(again.category_titles().count("Groceries"), 1)
        self.assertIn("Pets", again.category_titles())
        self.assertEqual(len(again.tag_names()), 1)

    def test_memory_writes_keep_history(self):
        ledger = sample_ledger(records=[])
        ledger.write_memory("first", "s1")
        ledger.write_memory("second", "s2")
        self.assertEqual(ledger.memory(), "second")
        self.assertEqual([row["text"] for row in ledger.memory_history()], ["first", "second"])

    def test_session_transcript_saved(self):
        ledger = sample_ledger(records=[])
        ledger.save_session("abc", {"status": "ok"})
        self.assertTrue(os.path.exists(os.path.join(ledger.folder, "sessions", "abc.json")))

    def test_a_record_can_be_replaced_or_removed(self):
        ledger = sample_ledger(records=[record("a", "2026-11-01", "Lawson", 820, "Groceries"),
                                        record("b", "2026-11-02", "Tesco", 450, "Groceries")])
        fixed = record("a", "2026-11-01", "Lawson", 920, "Groceries")
        self.assertTrue(ledger.replace_record("a", fixed))
        self.assertEqual([(r.id, r.amount_minor) for r in ledger.records()], [("a", 920), ("b", 450)])
        self.assertTrue(ledger.replace_record("b"))
        self.assertEqual([r.id for r in ledger.records()], ["a"])
        self.assertFalse(ledger.replace_record("missing"))

    def test_categories_and_tags_can_be_added_once(self):
        ledger = Ledger.create(sample_ledger(records=[]).folder + "-blank")
        ledger.add_category("Groceries")
        ledger.add_category("groceries")
        ledger.add_tag("Japan Trip")
        ledger.add_tag("japan trip")
        self.assertEqual(ledger.category_titles(), ["Groceries"])
        self.assertEqual(ledger.tag_names(), ["Japan Trip"])

    def test_spaces_around_a_name_do_not_make_it_new(self):
        ledger = Ledger.create(sample_ledger(records=[]).folder + "-spaces")
        for name in ("Groceries", " Groceries ", "  "):
            ledger.add_category(name)
            ledger.add_tag(name)
        for file in ("categories.csv", "tags.csv"):
            with open(ledger.path(file), encoding="utf-8") as f:
                self.assertEqual(len(f.read().splitlines()), 2)

    def test_a_replaced_record_is_stamped_like_an_added_one(self):
        ledger = sample_ledger(records=[record("a", "2026-11-01", "Lawson", 820, "Groceries")])
        fixed = record("a", "2026-11-01", "Lawson", 920, "Groceries")
        fixed.created_at = ""
        ledger.replace_record("a", fixed)
        self.assertTrue(ledger.records()[0].created_at)


if __name__ == "__main__":
    unittest.main()
