import csv
import os
import unittest
from datetime import date

from spending_agent import duplicates
from spending_agent.draft import RecordDraft
from spending_agent.ledger import REVIEW_FIELDS, Record
from spending_agent.session import SessionConfig, run_session
from tests.fixtures import ScriptedBackend, answer_text, sample_ledger

NOTICE = "Monzo: you paid 4.50 GBP to COSTA COFFEE on 03/05/2026"
RECEIPT = "COSTA COFFEE\n12 High Street\n{date}\nFlat white  4.50\nTotal  4.50\nVISA\nThank you"


def draft(**fields):
    return RecordDraft(**{"merchant": "Costa Coffee", "amount_minor": 450, "currency": "GBP", "date": "2026-05-03",
                          **fields})


def saved(id="bank", date="2026-05-03", content=NOTICE, amount=450, merchant="Costa Coffee", seen=None, **fields):
    return Record(id=id, date=date, amount_minor=amount, currency="GBP", merchant=merchant, content=content,
                  created_at=seen or date, **fields)


def found(new, content, today, *records):
    return [match.record for match in duplicates.find(new, content, today, records)]


class DuplicateTests(unittest.TestCase):
    def test_a_dated_receipt_scanned_a_week_after_the_bank_notice(self):
        content = RECEIPT.format(date="03/05/2026 08:12")
        self.assertEqual(found(draft(), content, "2026-05-10", saved()), ["bank"])

    def test_an_undated_receipt_has_no_cutoff(self):
        for today in ("2026-05-04", "2026-05-17", "2026-06-30"):
            self.assertEqual(found(draft(date=today), RECEIPT.format(date=""), today, saved()), ["bank"])

    def test_an_undated_receipt_cannot_match_a_later_payment(self):
        self.assertEqual(found(draft(date="2026-04-20"), RECEIPT.format(date=""), "2026-04-20", saved()), [])

    def test_the_payment_still_missing_its_receipt_is_the_match(self):
        has_receipt = saved("scanned", "2026-05-01", RECEIPT.format(date="01/05/2026"))
        self.assertEqual(found(draft(date="2026-05-10"), RECEIPT.format(date=""), "2026-05-10", has_receipt, saved()),
                         ["bank"])

    def test_a_bank_notice_after_an_undated_receipt(self):
        receipt = saved("scan", "2026-05-04", RECEIPT.format(date=""))
        self.assertEqual(found(draft(), NOTICE, "2026-05-04", receipt), ["scan"])

    def test_another_shop_name_needs_the_same_day(self):
        content = RECEIPT.format(date="03/05/2026")
        self.assertEqual(found(draft(), content, "2026-05-10", saved(merchant="Whitbread")), ["bank"])
        self.assertEqual(found(draft(date="2026-05-10"), RECEIPT.format(date=""), "2026-05-10",
                               saved(merchant="Whitbread")), [])

    def test_a_tip_added_by_the_bank(self):
        content = RECEIPT.format(date="03/05/2026")
        self.assertEqual(found(draft(), content, "2026-05-10", saved(amount=520)), ["bank"])
        self.assertEqual(found(draft(), content, "2026-05-10", saved(amount=900)), [])

    def test_two_fares_on_one_day_are_two_payments(self):
        first = saved(content="Bus 4.50 on 03/05/2026 08:01", time="08:01")
        self.assertEqual(found(draft(time="17:40"), "Bus 4.50 on 03/05/2026 17:40", "2026-05-03", first), [])

    def test_the_same_price_next_week_is_another_payment(self):
        content = RECEIPT.format(date="10/05/2026")
        self.assertEqual(found(draft(date="2026-05-10"), content, "2026-05-10", saved()), [])

    def test_missing_or_broken_details_never_raise(self):
        blank = draft(merchant="", amount_minor=None, currency="", date="2026-02-30")
        self.assertEqual(found(blank, "", "", saved(), Record("x", "someday", 0, "")), [])
        self.assertEqual(found(None, "", "2026-05-03", saved()), [])
        self.assertEqual(found(draft(is_spending=False), NOTICE, "2026-05-03", saved()), [])

    def test_printed_dates_in_the_seven_locales(self):
        day = date(2026, 5, 3)
        for text in ("03/05/2026", "05/03/26", "2026-05-03", "3 May 2026", "May 3, 2026", "03.05.26", "3. Mai 2026",
                     "3 mai 2026", "3 de mayo de 2026", "2026年5月3日", "5月3日"):
            self.assertTrue(duplicates.prints_date(text, day), text)
        for text in ("", "Total 4.50", "13/05/2026", "Till 3 receipt 5"):
            self.assertFalse(duplicates.prints_date(text, day), text)


class DuplicateSessionTests(unittest.TestCase):
    def setUp(self):
        self.ledger = sample_ledger(records=[saved()])

    def run_receipt(self):
        answer = answer_text(merchant="Costa Coffee", totalAmount="4.50", purchaseDate="2026-05-10")
        return run_session(self.ledger, RECEIPT.format(date=""), ScriptedBackend(answer=answer),
                           SessionConfig(today="2026-05-10"))

    def test_a_possible_duplicate_goes_to_review_and_nothing_is_removed(self):
        result = self.run_receipt()
        self.assertEqual([match.record for match in result.possible_duplicates], ["bank"])
        self.assertEqual(result.status, "needs_review")
        self.assertIn("may already be recorded", result.reason)
        self.assertEqual(self.ledger.review()[0]["possible_duplicates"], "bank")
        self.assertEqual(len(self.ledger.records()), 1)
        self.assertIn("no date to compare", duplicates.describe(result.possible_duplicates[0]))

    def test_an_older_review_file_gains_the_column(self):
        with open(self.ledger.path("review.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS[:-1])
            writer.writeheader()
            writer.writerow({"session": "old", "content": "two\nlines, kept"})
        self.run_receipt()
        old, new = self.ledger.review()
        self.assertEqual((old["session"], old["content"], old["possible_duplicates"]), ("old", "two\nlines, kept", ""))
        self.assertEqual(new["possible_duplicates"], "bank")
        self.assertFalse(os.path.exists(self.ledger.path("review.csv.tmp")))


if __name__ == "__main__":
    unittest.main()
