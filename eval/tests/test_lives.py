import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import bills
import life_checks
import life_grade
import lives
from backends import OracleBackend, SilentBackend, gold_answer
from grade import ALL, fold, names_match, score_case
from life_run import drop_unfinished_lives, run_life
from locales import CATEGORY_KEYS, CATEGORY_NAMES, CATEGORY_TITLES, LOCALES
from receipts import HOME_LOCALES
from run import run_case
from reviewer import LifeState, Reviewer, ReviewSettings, resolve, user_view
from suite import append_jsonl, load_suite

from spending_agent import matching
from spending_agent.ledger import Ledger, Record, Snapshot
from spending_agent.session import CONTENT_CHARACTER_LIMIT
from spending_agent.tools import query_records

SETTINGS = {"max_tool_rounds": 10, "tool_tokens": 800, "answer_tokens": 1500}
BANDS = ((20, 40, 3), (120, 160, 4))


class Scripted:
    def __init__(self, change):
        self.change = change

    def __call__(self, case):
        backend = OracleBackend(case)
        change = self.change

        class Answering:
            last_format = "scripted"

            def complete(self, messages, tools=None, max_tokens=800):
                return backend.complete(messages, tools, max_tokens)

            def answer(self, messages, schema, max_tokens=1500):
                return {"role": "assistant",
                        "content": json.dumps(change(gold_answer(case), case), ensure_ascii=False)}, {}
        return Answering()


def wrong_amount(answer, case):
    if answer["isSpending"]:
        answer["totalAmount"] = str(float(answer["totalAmount"]) + 1)
    return answer


def new_trip_named(answer, case):
    if case["gold"]["proposedTagMode"] == "optional":
        answer["proposedTag"] = "Away"
    return answer


def life_of(events, users, index):
    user = users[index]
    return user, [e for e in events if e["user"] == user["id"]]


def filed(event):
    gold = event["gold"]
    return Record(id=event["id"], date=gold["purchaseDate"] or event["today"], amount_minor=gold["amountMinorUnits"],
                  currency=gold["currencyCode"], merchant=gold["merchant"], category=event["intent"]["categoryKeys"][0],
                  content=event["content"])


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, cls.users = lives.build(seed=3, bands=BANDS)

    def test_generation_is_deterministic(self):
        events, users = lives.build(seed=3, bands=BANDS)
        self.assertEqual(lives.fingerprint(self.events, self.users), lives.fingerprint(events, users))

    def test_lengths_fall_in_their_bands(self):
        sessions = Counter(e["user"] for e in self.events)
        lengths = [sessions[u["id"]] for u in self.users]
        self.assertTrue(all(20 <= n <= 40 for n in lengths[:3]))
        self.assertTrue(all(120 <= n <= 160 for n in lengths[3:]))
        self.assertEqual(lengths, [u["length"] for u in self.users])

    def test_every_home_locale_is_used(self):
        self.assertEqual(len({u["home"] for u in self.users}), 7)

    def test_a_life_runs_forward_in_time(self):
        for user in self.users:
            life = [e for e in self.events if e["user"] == user["id"]]
            self.assertEqual([e["index"] for e in life], list(range(len(life))))
            self.assertEqual([e["today"] for e in life], sorted(e["today"] for e in life))
            self.assertEqual([e["spendingBefore"] for e in life], sorted(e["spendingBefore"] for e in life))

    def test_ids_are_unique(self):
        self.assertEqual(len({e["id"] for e in self.events}), len(self.events))

    def test_content_fits_the_limit(self):
        self.assertLessEqual(max(len(e["content"]) for e in self.events), CONTENT_CHARACTER_LIMIT)

    def test_a_duplicate_repeats_an_earlier_payment(self):
        by_id = {e["id"]: e for e in self.events}
        duplicates = [e for e in self.events if e["intent"]["duplicateOf"]]
        self.assertTrue(duplicates)
        for event in duplicates:
            original = by_id[event["intent"]["duplicateOf"]]
            self.assertLess(original["index"], event["index"])
            self.assertEqual(original["user"], event["user"])
            for key in ("merchant", "amountMinorUnits", "currencyCode"):
                self.assertEqual(original["gold"][key], event["gold"][key])

    def test_trip_tags_are_distinct(self):
        for user in self.users:
            names = [t["name"] for t in user["trips"]]
            self.assertEqual(len(names), len(set(names)))

    def test_spending_events_carry_a_category_the_language_names(self):
        for event in self.events:
            language = next(u["language"] for u in self.users if u["id"] == event["user"])
            if event["gold"]["isSpending"]:
                self.assertTrue(event["intent"]["categoryKeys"])
                for key in event["intent"]["categoryKeys"]:
                    self.assertIn(key, CATEGORY_NAMES[language])
            else:
                self.assertEqual(event["intent"]["categoryKeys"], [])

    def test_a_drift_changes_a_merchant_the_user_visits_before_and_after(self):
        events, users = lives.build(seed=5, bands=((90, 200, 14),))
        drifting = [u for u in users if u["drift"]]
        self.assertTrue(drifting)
        for user in drifting:
            [drift] = user["drift"]
            visits = [e for e in events if e["user"] == user["id"] and e["gold"]["isSpending"]
                      and not e["intent"]["duplicateOf"] and "travel" not in e["traits"]
                      and e["gold"]["merchant"] == drift["merchant"]]
            before = [e for e in visits if e["day"] < drift["fromDay"]]
            after = [e for e in visits if e["day"] >= drift["fromDay"]]
            self.assertGreaterEqual(min(len(before), len(after)), lives.DRIFT_VISITS)
            self.assertNotIn([drift["cat"]], [e["intent"]["categoryKeys"] for e in before])
            self.assertEqual({tuple(e["intent"]["categoryKeys"]) for e in after}, {(drift["cat"],)})

    def test_an_ambiguous_note_puts_the_usual_category_first(self):
        events, users = lives.build(seed=5, bands=((90, 200, 14),))
        usual = {(u["id"], m["name"]): m["cat"] for u in users for m in u["merchants"]}
        ambiguous = [e for e in events if "category_ambiguous" in e["traits"]]
        self.assertTrue(any(e["intent"]["categoryKeys"] != sorted(e["intent"]["categoryKeys"]) for e in ambiguous))
        for event in ambiguous:
            keys = event["intent"]["categoryKeys"]
            self.assertEqual(keys[0], usual[(event["user"], event["gold"]["merchant"])])
            self.assertEqual(len(keys), len(set(keys)))

    def test_a_note_names_each_item_once(self):
        varied, _ = lives.build(seed=3, bands=BANDS, variety=0.5)
        for event in self.events + varied:
            names = event["gold"].get("noteItems", [])
            self.assertEqual(len(names), len(set(names)))
            self.assertLessEqual(len(", ".join(names)), 160)

    def test_stages(self):
        self.assertEqual([lives.stage_of(n) for n in (0, 9, 10, 49, 50, 199, 200, 450)],
                         ["0-10", "0-10", "10-50", "10-50", "50-200", "50-200", "200+", "200+"])


class BillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, cls.users = lives.build(seed=5, bands=((90, 200, 14),))
        cls.notices = [e for e in cls.events if "recurring_bill" in e["traits"]]

    def test_every_home_locale_can_bill_every_service_in_every_way(self):
        for home in HOME_LOCALES:
            for table in (bills.PROVIDERS, bills.INVENTED, bills.PRICES):
                self.assertEqual(set(table[home]), set(bills.SERVICES), home)
            self.assertEqual(set(bills.TEMPLATES[home]), {"email", "named", *bills.UNNAMED}, home)
            for kind, options in bills.TEMPLATES[home].items():
                for template in options:
                    self.assertEqual("{merchant}" in template, kind in ("email", "named"), template)
                    self.assertEqual("{reference}" in template, kind != "amount", template)
                    self.assertIn("{amount}", template)

    def test_a_provider_is_not_mistaken_for_a_merchant_of_its_locale(self):
        for home in HOME_LOCALES:
            shops = {name for m in LOCALES[home]["merchants"] for name in (m["name"], *m["printed"], *m["aliases"])}
            for provider in (name for names in bills.PROVIDERS[home].values() for name in names):
                self.assertFalse(names_match(provider, shops), provider)
                self.assertEqual([s for s in shops if matching.matches(provider, s)], [], provider)

    def test_a_bill_comes_once_a_month_on_its_day(self):
        self.assertTrue(self.notices)
        for user in self.users:
            for bill in user["bills"]:
                paid = [e["gold"] for e in self.notices if e["user"] == user["id"]
                        and e["gold"]["merchant"] == bill["name"] and not e["intent"]["duplicateOf"]]
                dates = [g["purchaseDate"] for g in paid]
                self.assertEqual({int(day[8:]) for day in dates} - {bill["dayOfMonth"]}, set())
                self.assertEqual(len({day[:7] for day in dates}), len(dates))
                if not bill["varies"]:
                    self.assertEqual({g["amountMinorUnits"] for g in paid} - {bill["amount"]}, set())

    def test_the_first_notice_of_a_bill_names_the_provider_and_the_account(self):
        references = {(u["id"], b["name"]): b["reference"] for u in self.users for b in u["bills"]}
        seen = set()
        for event in self.notices:
            key = (event["user"], event["gold"]["merchant"])
            if key not in seen:
                self.assertIn(fold(key[1]), fold(event["content"]))
                self.assertIn(references[key], event["content"])
            seen.add(key)

    def test_the_agents_own_lookup_settles_every_unnamed_notice(self):
        found = Counter()
        for user in self.users:
            records = []
            for event in (e for e in self.events if e["user"] == user["id"]):
                unnamed = {"amount_only", "reference_only"} & set(event["traits"])
                if unnamed:
                    gold = event["gold"]
                    bill = next(b for b in user["bills"] if b["name"] == gold["merchant"])
                    self.assertNotIn(fold(gold["merchant"]), fold(event["content"]))
                    self.assertEqual(bill["reference"] in event["content"], unnamed == {"reference_only"})
                    condition = ({"amount": gold["totalAmount"]} if unnamed == {"amount_only"}
                                 else {"text": bill["reference"]})
                    answer = query_records(Snapshot(records, [], []), condition).evidence.splitlines()
                    self.assertEqual(len(answer), 1, answer)
                    self.assertTrue(answer[0].startswith(f"- {gold['merchant']}, filed under bills:"), answer)
                    found.update(unnamed)
                if event["gold"]["isSpending"] and not event["intent"]["duplicateOf"]:
                    records.append(filed(event))
        self.assertEqual(set(found), {"amount_only", "reference_only"})

    def test_a_bill_can_arrive_twice(self):
        events, _ = lives.build(seed=5, bands=((90, 200, 14),), duplicate_share=0.6)
        by_id = {e["id"]: e for e in events}
        copies = [e for e in events if "recurring_bill" in e["traits"] and e["intent"]["duplicateOf"]]
        self.assertTrue(copies)
        for copy in copies:
            original = by_id[copy["intent"]["duplicateOf"]]
            self.assertEqual((original["style"], copy["style"]), ("email", "notification"))
            self.assertIn("duplicate_payment", copy["traits"])
            for key in ("merchant", "amountMinorUnits", "purchaseDate"):
                self.assertEqual(original["gold"][key], copy["gold"][key])


class CategoryNameTests(unittest.TestCase):
    def test_every_language_names_every_category_and_keeps_its_title(self):
        for language, titles in CATEGORY_TITLES.items():
            self.assertEqual(set(CATEGORY_NAMES[language]), set(CATEGORY_KEYS))
            for key, title in titles.items():
                self.assertIn(fold(title), {fold(n) for n in CATEGORY_NAMES[language][key]})

    def test_no_name_means_two_categories_in_one_language(self):
        for language, names in CATEGORY_NAMES.items():
            owners = Counter(fold(n) for key in names for n in set(fold(x) for x in names[key]))
            self.assertEqual([n for n, c in owners.items() if c > 1], [], language)


class LifeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, cls.users = lives.build(seed=3, bands=BANDS)

    def run_one(self, index, make_backend, **review):
        user, events = life_of(self.events, self.users, index)
        return user, events, run_life(user, events, make_backend, SETTINGS, ReviewSettings(**review))

    def test_gold_answers_file_every_payment_once_and_right(self):
        user, events, (rows, _, summary) = self.run_one(4, OracleBackend)
        self.assertTrue(all(r["scores"]["record_all"] for r in rows))
        payments = [e for e in events if e["gold"]["isSpending"] and not e["intent"]["duplicateOf"]]
        self.assertEqual(summary["records"], len(payments))
        self.assertEqual((summary["wrong_records"], summary["duplicate_records"]), (0, 0))
        used = {e["intent"]["categoryKeys"][0] for e in payments}
        self.assertEqual(set(summary["categories"]), used)
        outcomes = Counter(r["review"]["outcome"] for r in rows)
        self.assertEqual(outcomes["duplicate_removed"], sum(1 for e in events if e["intent"]["duplicateOf"]))

    def test_the_first_purchase_in_a_category_needs_a_proposal(self):
        _, events, (rows, _, _) = self.run_one(3, OracleBackend)
        seen = set()
        for event, row in zip(events, rows):
            if not event["gold"]["isSpending"] or event["intent"]["duplicateOf"]:
                continue
            key = event["intent"]["categoryKeys"][0]
            self.assertEqual(row["gold"]["categoryAccepted"] == [], key not in seen)
            seen.add(key)

    def test_a_diligent_user_adds_what_the_agent_missed(self):
        _, events, (rows, _, summary) = self.run_one(0, SilentBackend)
        payments = [e for e in events if e["gold"]["isSpending"] and not e["intent"]["duplicateOf"]]
        self.assertEqual(summary["records"], len(payments))
        self.assertEqual(summary["wrong_records"], 0)
        self.assertEqual(summary["duplicate_records"], 0)
        _, _, (rows, _, summary) = self.run_one(0, SilentBackend, diligence=0.0)
        self.assertEqual(summary["records"], 0)
        self.assertIn("missed", {r["review"]["outcome"] for r in rows})

    def test_mistakes_are_corrected_or_kept_by_diligence(self):
        _, _, (rows, _, summary) = self.run_one(1, Scripted(wrong_amount))
        self.assertEqual(summary["wrong_records"], 0)
        corrected = [r for r in rows if r["review"]["outcome"] == "corrected"]
        self.assertTrue(corrected)
        changes = [n["changes"] for r in corrected for n in r["review"]["notes"] if n["kind"] == "corrected"]
        self.assertTrue(all("amount" in c for c in changes))
        _, _, (_, _, summary) = self.run_one(1, Scripted(wrong_amount), diligence=0.0)
        self.assertEqual(summary["wrong_records"], summary["records"])

    def test_filing_without_asking_keeps_confident_mistakes(self):
        _, _, (rows, _, summary) = self.run_one(1, Scripted(wrong_amount), auto_file=True)
        filed = [r for r in rows if r["review"]["outcome"] == "filed_without_review"]
        self.assertTrue(filed)
        self.assertEqual(summary["wrong_records"], len(filed))

    def test_a_late_review_never_rejects_what_was_right_when_drafted(self):
        for lag in (0, 3, 10):
            for index in (0, 3, 4):
                _, _, (rows, _, summary) = self.run_one(index, Scripted(new_trip_named), lag=lag)
                notes = Counter(n["kind"] for r in rows for n in r["review"]["notes"])
                self.assertEqual((notes["category_rejected"], notes["tag_rejected"], notes["corrected"]), (0, 0, 0))
                self.assertEqual((summary["wrong_records"], summary["duplicate_records"]), (0, 0))

    def test_a_synonym_proposal_names_the_category(self):
        def synonym(answer, case):
            if answer["proposedCategory"] == "Groceries":
                answer["proposedCategory"] = "Supermarket"
            return answer
        user, _, (rows, _, summary) = self.run_one(1, Scripted(synonym))
        self.assertEqual(user["language"], "en")
        self.assertEqual(summary["categories"].get("groceries"), "Supermarket")
        later = [r for r in rows if r["gold"]["categoryAccepted"] == ["Supermarket"]]
        self.assertTrue(later)
        self.assertEqual(summary["wrong_records"], 0)

    def test_a_proposal_of_the_wrong_kind_is_rejected(self):
        def stuff(answer, case):
            if answer["proposedCategory"]:
                answer["proposedCategory"] = "Stuff"
            return answer
        _, _, (rows, _, summary) = self.run_one(0, Scripted(stuff))
        self.assertNotIn("Stuff", summary["categories"].values())
        notes = [n for r in rows for n in r["review"]["notes"] if n["kind"] == "category_rejected"]
        self.assertTrue(notes)
        self.assertEqual({n["reason"] for n in notes}, {"wrong"})
        rejected = [r for r in rows if any(n["kind"] == "category_rejected" for n in r["review"]["notes"])]
        self.assertEqual({r["review"]["outcome"] for r in rejected}, {"corrected"})
        self.assertEqual({r["scores"]["proposal_wording"] for r in rejected}, {0.0})
        self.assertEqual(summary["wrong_records"], 0)

    def test_memory_carries_across_sessions(self):
        user, events = life_of(self.events, self.users, 0)
        note = "Tesco is groceries."
        prompts = []

        class Remembering(OracleBackend):
            def complete(self, messages, tools=None, max_tokens=800):
                if messages[-1]["role"] == "tool" or self.case["id"] != events[0]["id"]:
                    return super().complete(messages, tools, max_tokens)
                call = {"id": "call-1", "type": "function",
                        "function": {"name": "memory", "arguments": json.dumps({"action": "append", "text": note})}}
                return {"role": "assistant", "content": "", "tool_calls": [call]}, {}

            def answer(self, messages, schema, max_tokens=1500):
                prompts.append(json.dumps(messages[:2], ensure_ascii=False))
                return super().answer(messages, schema, max_tokens)

        rows, _, summary = run_life(user, events[:3], Remembering, SETTINGS, ReviewSettings())
        self.assertEqual(summary["memory"].strip(), note)
        self.assertEqual([r["memory_edits"] for r in rows], [1, 0, 0])
        self.assertEqual([note in prompt for prompt in prompts], [False, True, True])

    def test_would_file_wrong_is_what_filing_without_asking_files_wrong(self):
        for backend in (OracleBackend, SilentBackend, Scripted(wrong_amount)):
            for index in (1, 4):
                _, _, (reviewed, _, _) = self.run_one(index, backend)
                _, _, (filed, _, summary) = self.run_one(index, backend, auto_file=True)
                would = [r["id"] for r in reviewed if life_grade.session_measures(r)["would_file_wrong"]]
                self.assertEqual(would, [r["id"] for r in filed if life_grade.session_measures(r)["filed_wrong"]])
                self.assertEqual(summary["wrong_records"], len(would))

    def test_a_trip_tag_is_required_on_every_day_of_the_trip(self):
        def untagged(answer, case):
            answer["tags"] = []
            return answer
        events, users = lives.build(seed=31, bands=((250, 300, 7),))
        user = next(u for u in users if u["trips"])
        trip_days = {f"trip:{t['id']}" for t in user["trips"]}
        life = [e for e in events if e["user"] == user["id"]]
        rows, _, _ = run_life(user, life, Scripted(untagged), SETTINGS, ReviewSettings())
        on_trip = [r for e, r in zip(life, rows) if e["intent"]["tag"] in trip_days and r["gold"]["tags"]
                   and not e["intent"]["duplicateOf"]]
        self.assertGreater(len({r["gold"]["purchaseDate"] for r in on_trip}), 1)
        self.assertEqual({r["scores"]["tags"] for r in on_trip}, {0.0})
        self.assertEqual({r["review"]["outcome"] for r in on_trip}, {"corrected"})


class ReviewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, cls.users = lives.build(seed=3, bands=BANDS)

    def setUp(self):
        self.user, self.life = life_of(self.events, self.users, 0)
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        self.ledger = Ledger.create(folder)
        self.state = LifeState(self.user)

    def spending(self):
        return next(e for e in self.life if e["gold"]["isSpending"] and not e["intent"]["duplicateOf"])

    def draft(self, event, **changes):
        answer = gold_answer(resolve(event, self.state, self.ledger))
        draft = {"is_spending": answer["isSpending"], "merchant": answer["merchant"],
                 "payment_instrument": answer["paymentInstrument"],
                 "amount_minor": event["gold"]["amountMinorUnits"], "currency": answer["currencyCode"],
                 "date": answer["purchaseDate"], "time": answer["purchaseTime"], "category": answer["category"],
                 "proposed_category": answer["proposedCategory"], "tags": answer["tags"], "proposed_tag": "",
                 "duplicate_of": answer["duplicateOf"], "note": answer["note"], "confidence": 1.0}
        draft.update(changes)
        return draft

    def scores(self, right):
        return {**{name: 1.0 for name in ALL}, "amount": float(right), "record_all": float(right),
                "would_approve": True}

    def reviewed(self, event, draft, **settings):
        case = resolve(event, self.state, self.ledger)
        scores = score_case(case, {"status": "needs_review", "draft": draft},
                            user_view(self.state, self.ledger, event["day"]))
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings(**settings))
        reviewer.after_session(event, case, draft, scores)
        reviewer.review_due(event["index"])
        return scores, self.state.outcomes[event["id"]]

    def test_a_flagged_duplicate_is_held_for_review_and_never_auto_filed(self):
        events, users = lives.build(seed=31, bands=BANDS)
        user, life = life_of(events, users, 4)
        rows, _, summary = run_life(user, life, OracleBackend, SETTINGS, ReviewSettings(auto_file=True))
        dups = [r for r in rows if r["duplicateOf"]]
        self.assertTrue(dups)
        self.assertEqual({r["review"]["outcome"] for r in dups}, {"duplicate_removed"})
        self.assertEqual((summary["wrong_records"], summary["duplicate_records"]), (0, 0))

    def know(self, key, title):
        self.state.titles[key] = title
        self.ledger.add_category(title)

    def with_intent(self, **intent):
        event = self.spending()
        return {**event, "intent": {**event["intent"], **intent}}

    def test_an_accepted_proposal_is_not_also_a_correction(self):
        event = self.with_intent(tag="work")
        draft = self.draft(event, amount_minor=1, proposed_tag="Office")
        _, review = self.reviewed(event, draft)
        self.assertEqual([n["kind"] for n in review["notes"]], ["category_accepted", "tag_accepted", "corrected"])
        self.assertEqual(review["notes"][-1]["changes"], {"amount": [1, event["gold"]["amountMinorUnits"]]})
        self.assertEqual(self.ledger.records()[0].tags, ["Office"])

    def test_a_needless_tag_proposal_is_not_an_empty_correction(self):
        event = self.with_intent(tag=None)
        _, review = self.reviewed(event, self.draft(event, proposed_tag="Fun"))
        self.assertEqual(review["outcome"], "corrected")
        self.assertEqual([n["kind"] for n in review["notes"]], ["category_accepted", "tag_rejected"])

    def test_an_ambiguous_purchase_goes_to_the_category_that_exists(self):
        event = self.with_intent(categoryKeys=["fuel", "groceries"])
        self.know("fuel", "Fuel")
        draft = self.draft(event, category="", proposed_category="Groceries")
        scores, review = self.reviewed(event, draft)
        self.assertEqual(scores["category"], 0.0)
        self.assertEqual(review["notes"], [{"kind": "category_rejected", "proposal": "Groceries", "reason": "exists",
                                            "instead": "Fuel"}])
        self.assertEqual(self.ledger.category_titles(), ["Fuel"])
        self.assertEqual(self.ledger.records()[0].category, "Fuel")

    def test_either_category_can_be_proposed_for_an_ambiguous_purchase(self):
        event = self.with_intent(categoryKeys=["fuel", "groceries"])
        scores, review = self.reviewed(event, self.draft(event, proposed_category="Groceries"))
        self.assertEqual((scores["proposal_wording"], review["outcome"]), (1.0, "approved"))
        self.assertEqual(self.state.titles, {"groceries": "Groceries"})

    def test_a_careless_user_who_renames_the_only_mistake_files_a_right_record(self):
        event = self.with_intent(categoryKeys=["groceries"], tag=None)
        self.know("groceries", "Groceries")
        _, review = self.reviewed(event, self.draft(event, category="", proposed_category="Supermarket"),
                                  diligence=0.0)
        self.assertEqual((review["outcome"], self.state.wrong), ("corrected", set()))
        self.assertEqual(self.ledger.records()[0].category, "Groceries")

    def test_goods_may_go_under_a_shopping_category_of_any_name(self):
        event = self.with_intent(categoryKeys=["clothing"], tag=None)
        self.know("shopping", "Purchases")
        scores, review = self.reviewed(event, self.draft(event, category="Purchases", proposed_category=""))
        self.assertEqual((scores["category"], review["outcome"]), (1.0, "approved"))

    def test_a_duplicate_filed_while_the_original_waits_is_wrong(self):
        event = self.spending()
        copy = {**event, "id": event["id"] + "-copy", "index": event["index"] + 1,
                "intent": {**event["intent"], "duplicateOf": event["id"]}}
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings(lag=5, auto_file=True))
        unsure = {**self.scores(True), "would_approve": False}
        reviewer.after_session(event, None, self.draft(event, confidence=0.1), unsure)
        reviewer.after_session(copy, None, self.draft(copy, proposed_category="", duplicate_of=""), self.scores(True))
        reviewer.review_all(copy["index"])
        self.assertEqual(len(self.ledger.records()), 2)
        self.assertEqual((self.state.wrong, self.state.duplicates), ({copy["id"]}, {copy["id"]}))
        self.assertEqual(self.state.payments, {event["id"]: event["id"]})

    def test_a_copy_filed_after_a_missed_original_is_the_only_record(self):
        event = self.spending()
        copy = {**event, "id": event["id"] + "-copy", "index": event["index"] + 1,
                "intent": {**event["intent"], "duplicateOf": event["id"]}}
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings(lag=5, auto_file=True))
        reviewer.after_session(event, None, None, {**self.scores(False), "would_approve": False})
        reviewer.after_session(copy, None, self.draft(copy, proposed_category=""), self.scores(True))
        reviewer.review_all(copy["index"])
        self.assertEqual([r.id for r in self.ledger.records()], [copy["id"]])
        self.assertEqual((self.state.wrong, self.state.duplicates), (set(), set()))
        self.assertEqual(self.state.outcomes[event["id"]]["outcome"], "nothing_to_file")

    def test_a_second_name_for_an_existing_category_is_rejected(self):
        event = self.spending()
        key = event["intent"]["categoryKeys"][0]
        self.state.titles[key] = CATEGORY_TITLES["en"][key]
        self.ledger.add_category(self.state.titles[key])
        other = next(n for n in CATEGORY_NAMES["en"][key] if fold(n) != fold(self.state.titles[key]))
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings())
        reviewer.after_session(event, None, self.draft(event, category="", proposed_category=other),
                               self.scores(False))
        reviewer.review_due(event["index"])
        notes = self.state.outcomes[event["id"]]["notes"]
        self.assertIn({"kind": "category_rejected", "proposal": other, "reason": "exists",
                       "instead": self.state.titles[key]}, notes)
        self.assertEqual(self.ledger.category_titles(), [self.state.titles[key]])

    def both_reviewed_late(self, first, second, draft_changes):
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings(lag=5))
        for event, changes in zip((first, second), draft_changes):
            case = resolve(event, self.state)
            draft = self.draft(event, **changes)
            scores = score_case(case, {"status": "needs_review", "draft": draft},
                                user_view(self.state, self.ledger, event["day"]))
            reviewer.after_session(event, case, draft, scores)
        reviewer.review_all(second["index"])
        return self.state.outcomes[second["id"]]

    def test_a_proposal_repeated_before_the_first_is_reviewed_is_not_rejected(self):
        first = self.with_intent(categoryKeys=["groceries"], tag="work")
        second = {**first, "id": first["id"] + "-next", "index": first["index"] + 1}
        review = self.both_reviewed_late(first, second, [
            {"proposed_category": "Groceries", "proposed_tag": "Office"},
            {"proposed_category": "Supermarket", "proposed_tag": "For work"}])
        self.assertEqual((review["outcome"], review["notes"]), ("approved", []))
        self.assertEqual([(r.category, r.tags) for r in self.ledger.records()], [("Groceries", ["Office"])] * 2)
        self.assertEqual((self.ledger.category_titles(), self.ledger.tag_names()), (["Groceries"], ["Office"]))

    def test_a_wrong_proposal_is_still_rejected_after_a_late_review(self):
        first = self.with_intent(categoryKeys=["groceries"], tag=None)
        second = {**first, "id": first["id"] + "-next", "index": first["index"] + 1}
        review = self.both_reviewed_late(first, second, [{"proposed_category": "Groceries"},
                                                         {"proposed_category": "Stuff", "proposed_tag": "Fun"}])
        self.assertEqual(review["outcome"], "corrected")
        self.assertEqual([(n["kind"], n.get("reason"), n.get("instead")) for n in review["notes"]],
                         [("category_rejected", "wrong", "Groceries"), ("tag_rejected", None, ""),
                          ("corrected", None, None)])

    def test_a_lagging_user_reviews_later_and_the_draft_waits_as_pending(self):
        event = self.spending()
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings(lag=2))
        reviewer.after_session(event, None, self.draft(event, amount_minor=1), self.scores(False))
        reviewer.review_due(event["index"])
        pending = self.ledger.records()
        self.assertEqual([(r.id, r.source, r.amount_minor) for r in pending], [(event["id"], "agent", 1)])
        reviewer.review_due(event["index"] + 2)
        final = self.ledger.records()
        self.assertEqual([(r.id, r.source, r.amount_minor) for r in final],
                         [(event["id"], "agent_reviewed", event["gold"]["amountMinorUnits"])])
        self.assertEqual(self.state.outcomes[event["id"]]["outcome"], "corrected")

    def test_a_non_spending_message_drafted_as_spending_is_discarded(self):
        event = next(e for e in self.life if not e["gold"]["isSpending"])
        reviewer = Reviewer(self.state, self.ledger, ReviewSettings())
        draft = self.draft(event, is_spending=True, merchant="Someone", amount_minor=500, currency="GBP")
        reviewer.after_session(event, None, draft, self.scores(False))
        reviewer.review_due(event["index"])
        self.assertEqual(self.ledger.records(), [])
        self.assertEqual(self.state.outcomes[event["id"]]["outcome"], "discarded")


class GradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, cls.users = lives.build(seed=3, bands=((20, 40, 3),))

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def run_into(self, name, make_backend, count):
        folder = os.path.join(self.folder, name)
        os.makedirs(folder)
        for index in range(count):
            user, events = life_of(self.events, self.users, index)
            rows, _, summary = run_life(user, events, make_backend, SETTINGS, ReviewSettings())
            for row in rows:
                append_jsonl(os.path.join(folder, "results.jsonl"), row)
            append_jsonl(os.path.join(folder, "lives.jsonl"), summary)
        return folder

    def test_one_life_grades_to_valid_json(self):
        folder = self.run_into("one", OracleBackend, 1)
        summary = life_grade.grade_lives(folder)
        self.assertEqual(summary["overall"]["record_all"], 1.0)
        self.assertEqual(summary["overall"]["proposal_wording"], 1.0)
        self.assertEqual(summary["overall"]["record_core_ci95"], (None, None))

        def refuse(constant):
            raise AssertionError(constant)
        with open(os.path.join(folder, "grade.json"), encoding="utf-8") as f:
            json.load(f, parse_constant=refuse)

    def test_the_interval_resamples_lives_not_sessions(self):
        groups = {"a": [{"x": 0.0}] * 50, "b": [{"x": 1.0}] * 50}
        self.assertEqual(life_grade.by_user_interval(groups, "x"), (0.0, 1.0))

    def test_an_interrupted_life_is_not_counted_and_is_dropped_on_resume(self):
        folder = self.run_into("cut", OracleBackend, 1)
        done = life_of(self.events, self.users, 0)[1]
        path = os.path.join(folder, "results.jsonl")
        with open(path, encoding="utf-8") as f:
            row = json.loads(f.readline())
        append_jsonl(path, {**row, "id": f"{self.users[1]['id']}-s000", "user": self.users[1]["id"]})
        self.assertEqual(life_grade.grade_lives(folder)["overall"]["sessions"], len(done))
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"id": "cut sho')
        drop_unfinished_lives(path, {self.users[0]["id"]})
        with open(path, encoding="utf-8") as f:
            self.assertEqual([json.loads(line)["id"] for line in f], [e["id"] for e in done])

    def test_runs_are_compared_session_by_session(self):
        base = life_grade.measure(life_grade.load_run(self.run_into("base", Scripted(wrong_amount), 3))[1])
        best = life_grade.measure(life_grade.load_run(self.run_into("best", OracleBackend, 3))[1])
        same = life_grade.compare_lives(best, best)["overall"]["record_all"]
        self.assertEqual((same["difference"], same["ci95"]), (0.0, (0.0, 0.0)))
        better = life_grade.compare_lives(base, best)["overall"]
        self.assertEqual(better["lives"], 3)
        self.assertGreater(better["record_all"]["ci95"][0], 0)


class LateReceiptTests(unittest.TestCase):
    def test_the_receipt_follows_the_bank_notice_of_the_same_payment(self):
        events, _ = lives.build(seed=3, bands=BANDS, late_receipt_share=0.5)
        by_id = {e["id"]: e for e in events}
        late = [e for e in events if "late_receipt" in e["traits"]]
        self.assertTrue(late)
        self.assertTrue(any(not e["gold"]["purchaseDate"] for e in late))
        for receipt in late:
            notice = by_id[receipt["intent"]["duplicateOf"]]
            self.assertEqual((notice["style"], notice["intent"]["duplicateOf"]), ("notification", None))
            self.assertIn(receipt["style"], ("till", "email"))
            self.assertLess(notice["day"], receipt["day"])
            for name in ("merchant", "amountMinorUnits", "currencyCode"):
                self.assertEqual(notice["gold"][name], receipt["gold"][name])


class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events, users = lives.build(seed=31, bands=((60, 110, 7),))
        cls.lives = {u["id"]: u for u in users}
        cls.cases, states = life_checks.build(cls.events, cls.lives, per_check=6, workers=2)
        cls.states = {s["id"]: s for s in states}

    def with_check(self, check):
        found = [(c, self.states[c["user"]]) for c in self.cases if check in c["traits"]]
        self.assertTrue(found, check)
        return found

    def test_each_session_sees_only_what_was_filed_before_it(self):
        order = {e["id"]: e["index"] for e in self.events}
        for case in self.cases:
            self.assertTrue(all(order[r["id"]] < order[case["id"]] for r in self.states[case["user"]]["records"]))

    def test_checks_hold_what_they_say(self):
        for case, state in self.with_check("check_category_change"):
            filed = [r["category"] for r in state["records"] if r["merchant"] == case["gold"]["merchant"]]
            self.assertIn(filed[-1], case["gold"]["categoryAccepted"])
            self.assertFalse(set(filed) <= set(case["gold"]["categoryAccepted"]))
        for case, state in self.with_check("check_trip_tag"):
            self.assertTrue(set(case["gold"]["tags"]) <= set(state["tags"]))
        for case, _ in self.with_check("check_new_category"):
            self.assertEqual(case["gold"]["category"], "")
        for case, state in self.with_check("check_duplicate"):
            self.assertIn(case["gold"]["duplicateOf"], {r["id"] for r in state["records"]})

    def test_right_answers_are_right_on_the_frozen_ledger(self):
        for case in self.cases:
            row, _ = run_case(case, self.states[case["user"]], OracleBackend, SETTINGS)
            self.assertTrue(score_case(case, row, self.states[case["user"]])["record_all"], case["id"])

    def test_the_same_seed_gives_the_same_sessions(self):
        again = life_checks.build(self.events, self.lives, per_check=6, workers=2)
        self.assertEqual(life_checks.fingerprint(*again),
                         life_checks.fingerprint(self.cases, list(self.states.values())))


class CommittedSuiteTests(unittest.TestCase):
    def test_agentic_life_regenerates_identically(self):
        meta, events, users = load_suite("agentic-life")
        self.assertEqual(lives.fingerprint(events, list(users.values())), meta["fingerprint"])
        again = lives.build(meta["seed"], [tuple(band) for band in meta["bands"]], meta["novelShare"],
                            meta["novelSplit"], meta["variety"], meta["duplicateShare"])
        self.assertEqual(lives.fingerprint(*again), meta["fingerprint"])


if __name__ == "__main__":
    unittest.main()
