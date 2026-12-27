import random
from dataclasses import dataclass, field

from grade import ALL, fold
from locales import CATEGORY_NAMES, CATEGORY_TITLES

from spending_agent.ledger import Record

FILED_FIELDS = [name for name in ALL if name not in ("category", "proposed_tag", "duplicate")]


@dataclass
class ReviewSettings:
    diligence: float = 1.0
    lag: int = 0
    auto_file: bool = False
    seed: int = 0


@dataclass
class LifeState:
    user: dict
    titles: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    wrong: set = field(default_factory=set)
    duplicates: set = field(default_factory=set)
    payments: dict = field(default_factory=dict)
    feedback: list = field(default_factory=list)
    outcomes: dict = field(default_factory=dict)


def existing_duplicate(event, state, ledger=None):
    original = event["intent"]["duplicateOf"]
    if not original or not event["gold"]["isSpending"]:
        return ""
    if original in state.payments:
        return state.payments[original]
    if ledger is not None:
        return original if any(r.id == original for r in ledger.records()) else ""
    return "" if state.outcomes else original


def resolve(event, state, ledger=None):
    gold = dict(event["gold"])
    intent = event["intent"]
    language = state.user["language"]
    if gold["isSpending"]:
        keys = intent["categoryKeys"]
        existing = [state.titles[key] for key in keys if key in state.titles]
        gold["categoryAccepted"] = existing
        gold["category"] = existing[0] if existing else ""
        gold["proposedCategory"] = "" if existing else CATEGORY_TITLES[language][keys[0]]
        gold["proposalAccepted"] = [] if existing else [
            name for key in keys for name in CATEGORY_NAMES[language][key]]
        tag = intent["tag"]
        gold["tags"] = [state.tags[tag]] if tag in state.tags else []
        gold["proposedTagMode"] = "optional" if tag and tag not in state.tags else "none"
        gold["duplicateOf"] = existing_duplicate(event, state, ledger)
    else:
        gold.update({"category": "", "categoryAccepted": [], "proposedCategory": "", "proposalAccepted": [],
                     "tags": [], "proposedTagMode": "none", "duplicateOf": ""})
    return {"id": event["id"], "user": event["user"], "language": event["language"],
            "homeLocale": event["homeLocale"], "style": event["style"], "traits": event["traits"],
            "today": event["today"], "content": event["content"],
            "expectedStatus": "needs_review" if gold["isSpending"] else "not_spending", "gold": gold}


def payment_key(event):
    return event["intent"]["duplicateOf"] or event["id"]


def user_view(state, ledger, day):
    snapshot = ledger.snapshot()
    ended = {f"trip:{trip['id']}" for trip in state.user["trips"] if trip["toDay"] < day}
    return {"id": state.user["id"], "language": state.user["language"], "categories": snapshot.categories,
            "categoryTitles": dict(state.titles), "tags": snapshot.tags,
            "trips": {intent: name for intent, name in state.tags.items() if intent in ended},
            "records": [{"date": r.date, "tags": r.tags, "merchant": r.merchant, "category": r.category}
                        for r in snapshot.records]}


def default_tag(user, intent):
    if intent == "work":
        return user["workTag"]
    return next(t["name"] for t in user["trips"] if f"trip:{t['id']}" == intent)


class Reviewer:
    def __init__(self, state, ledger, settings):
        self.state, self.ledger, self.settings = state, ledger, settings
        self.queue = []

    @property
    def user(self):
        return self.state.user

    def after_session(self, event, case, draft, scores):
        confident = bool(draft and draft["is_spending"]) and self.needs_no_look(draft, scores)
        right = confident and self.right_to_file(event, scores)
        self.state.outcomes[event["id"]] = {"would_auto_file": confident, "would_file_wrong": confident and not right}
        if confident and self.settings.auto_file:
            record = self.from_draft(event, draft, draft["category"], list(draft["tags"]), "agent")
            self.ledger.append_record(record)
            self.track(event, record, right)
            self.settle(event, "filed_without_review", right=right)
            return
        pending = None
        if draft and draft["is_spending"] and not draft.get("duplicate_of") and self.settings.lag > 0:
            pending = self.from_draft(event, draft, draft["category"], list(draft["tags"]), "agent")
            self.ledger.append_record(pending)
        self.queue.append({"event": event, "case": case, "draft": draft, "scores": scores,
                           "pending": pending.id if pending else None,
                           "had_categories": set(self.state.titles), "had_tags": set(self.state.tags)})

    def settle(self, event, outcome, **details):
        self.state.outcomes[event["id"]].update(
            {"outcome": outcome, "duplicate": event["id"] in self.state.duplicates, **details})

    def needs_no_look(self, draft, scores):
        return (scores is not None and scores["would_approve"]
                and not draft["proposed_category"] and not draft["proposed_tag"]
                and not draft.get("duplicate_of"))

    def right_to_file(self, event, scores):
        return bool(event["gold"]["isSpending"] and scores["record_all"] and not self.has_record(event))

    def has_record(self, event):
        key = payment_key(event)
        return key in self.state.payments or any(item["pending"] and item["event"]["id"] == key
                                                 for item in self.queue)

    def review_due(self, index):
        due = [item for item in self.queue if item["event"]["index"] <= index - self.settings.lag]
        self.queue = [item for item in self.queue if item not in due]
        for item in due:
            self.review(item, index)

    def review_all(self, index):
        due, self.queue = self.queue, []
        for item in due:
            self.review(item, index)

    def review(self, item, index):
        event, draft, scores, pending = item["event"], item["draft"], item["scores"], item["pending"]
        diligent = random.Random(f"review-{self.settings.seed}-{event['id']}").random() < self.settings.diligence
        notes = []
        spending_draft = bool(draft and draft["is_spending"])
        if not event["gold"]["isSpending"]:
            if not spending_draft:
                outcome = "nothing_to_file"
            elif diligent:
                self.discard(pending)
                outcome = "discarded"
                notes.append({"kind": "not_spending"})
            else:
                outcome = "approved_wrong"
                self.file(event, self.from_draft(event, draft, self.existing(draft["category"]), list(draft["tags"]),
                                                 "agent_reviewed"), pending, right=False)
        elif not spending_draft and payment_key(event) in self.state.payments:
            outcome = "nothing_to_file"
        elif not spending_draft:
            if diligent:
                self.file(event, self.from_gold(event), pending, right=True)
                outcome = "added_missing"
                notes.append({"kind": "missed"})
            else:
                outcome = "missed"
        elif payment_key(event) in self.state.payments:
            if diligent:
                self.discard(pending)
                outcome = "duplicate_removed"
                notes.append({"kind": "already_recorded", "record": self.state.payments[payment_key(event)]})
            else:
                record = self.from_draft(event, draft, self.existing(draft["category"]), list(draft["tags"]),
                                         "agent_reviewed")
                self.file(event, record, pending, right=False)
                outcome = "duplicate_kept"
        else:
            outcome = self.review_payment(item, notes, diligent)
        for note in notes:
            self.state.feedback.append({"session": event["id"], "reviewedAt": index, **note})
        self.settle(event, outcome, reviewedAt=index, notes=notes)

    def review_payment(self, item, notes, diligent):
        event, draft, scores, pending = item["event"], item["draft"], item["scores"], item["pending"]
        judged = self.judge_category(event, draft, notes, item["had_categories"])
        tags, accepted = self.judge_tags(event, draft, notes, diligent, item["had_tags"])
        category = judged or self.existing(draft["category"])
        drafted_tags = list(draft["tags"]) + ([accepted] if accepted else [])
        if scores["record_all"] and (category or diligent):
            record = self.from_draft(event, draft, category or self.category_for(event), tags, "agent_reviewed")
            self.file(event, record, pending, right=True)
            renamed = any(note["kind"] == "category_rejected" and note["reason"] != "not_needed" for note in notes)
            return "corrected" if renamed else "approved"
        if diligent:
            kept = category if judged or scores["category"] else ""
            record = self.from_gold(event, draft, scores, kept)
            changes = self.changes(event, draft, record, category, drafted_tags)
            if changes:
                notes.append({"kind": "corrected", "changes": changes})
            self.file(event, record, pending, right=True)
            return "corrected"
        right = bool(category and (judged or scores["category"]) and all(scores[name] for name in FILED_FIELDS))
        self.file(event, self.from_draft(event, draft, category, drafted_tags, "agent_reviewed"), pending, right)
        return "corrected" if right else "approved_wrong"

    def existing(self, title):
        wanted = title.casefold()
        return next((t for t in self.ledger.category_titles() if t.casefold() == wanted), "") if wanted else ""

    def judge_category(self, event, draft, notes, had):
        proposal = draft["proposed_category"]
        keys = event["intent"]["categoryKeys"]
        if not proposal:
            return ""
        if draft["category"]:
            notes.append({"kind": "category_rejected", "proposal": proposal, "reason": "not_needed"})
            return ""
        language = self.user["language"]
        matched = next((key for key in keys if fold(proposal) in {fold(n) for n in CATEGORY_NAMES[language][key]}),
                       None)
        existing = next((self.state.titles[key] for key in keys if key in self.state.titles), "")
        if matched and not existing:
            self.create_category(matched, proposal.strip())
            notes.append({"kind": "category_accepted", "proposal": proposal})
            return self.state.titles[matched]
        if matched:
            instead = self.state.titles.get(matched, existing)
            if had.intersection(keys):
                notes.append({"kind": "category_rejected", "proposal": proposal, "reason": "exists",
                              "instead": instead})
            return instead
        instead = existing or CATEGORY_TITLES[language][keys[0]]
        notes.append({"kind": "category_rejected", "proposal": proposal, "reason": "wrong", "instead": instead})
        return ""

    def judge_tags(self, event, draft, notes, diligent, had):
        intent = event["intent"]["tag"]
        proposal = draft["proposed_tag"]
        accepted = None
        if proposal:
            if intent and intent not in self.state.tags:
                self.create_tag(intent, proposal.strip())
                accepted = self.state.tags[intent]
                notes.append({"kind": "tag_accepted", "proposal": proposal})
            elif intent and intent not in had:
                accepted = self.state.tags[intent]
            else:
                notes.append({"kind": "tag_rejected", "proposal": proposal,
                              "instead": self.state.tags.get(intent, "")})
        if intent and intent not in self.state.tags and diligent:
            self.create_tag(intent, default_tag(self.user, intent))
        return ([self.state.tags[intent]] if intent in self.state.tags else []), accepted

    def create_category(self, key, title):
        self.state.titles[key] = title
        self.ledger.add_category(title)

    def create_tag(self, intent, name):
        self.state.tags[intent] = name
        self.ledger.add_tag(name)

    def category_for(self, event):
        keys = event["intent"]["categoryKeys"]
        known = next((self.state.titles[key] for key in keys if key in self.state.titles), None)
        if known:
            return known
        self.create_category(keys[0], CATEGORY_TITLES[self.user["language"]][keys[0]])
        return self.state.titles[keys[0]]

    def from_draft(self, event, draft, category, tags, source):
        return Record(id=event["id"], date=draft["date"] or event["today"], time=draft["time"],
                      merchant=draft["merchant"], payment_instrument=draft["payment_instrument"],
                      amount_minor=draft["amount_minor"] or 0, currency=draft["currency"], category=category,
                      tags=tags, note=draft["note"], source=source, content=event["content"],
                      created_at=event["today"])

    def from_gold(self, event, draft=None, scores=None, category=""):
        gold = event["gold"]
        intent = event["intent"]["tag"]
        if intent and intent not in self.state.tags:
            self.create_tag(intent, default_tag(self.user, intent))
        keep = lambda name: draft is not None and scores[name]
        return Record(id=event["id"], date=gold["purchaseDate"] or event["today"], time=gold["purchaseTime"],
                      merchant=draft["merchant"] if keep("merchant") else gold["merchant"],
                      payment_instrument=draft["payment_instrument"] if keep("instrument")
                      else gold["paymentInstrument"],
                      amount_minor=gold["amountMinorUnits"], currency=gold["currencyCode"],
                      category=category or self.category_for(event), tags=[self.state.tags[intent]] if intent else [],
                      note=(draft or {}).get("note") or ", ".join(gold["noteItems"]),
                      source="agent_reviewed" if draft else "manual", content=event["content"],
                      created_at=event["today"])

    def changes(self, event, draft, record, category, tags):
        pairs = {"merchant": (draft["merchant"], record.merchant),
                 "amount": (draft["amount_minor"], record.amount_minor),
                 "currency": (draft["currency"], record.currency),
                 "date": (draft["date"] or event["today"], record.date),
                 "time": (draft["time"], record.time),
                 "payment_instrument": (draft["payment_instrument"], record.payment_instrument),
                 "category": (category, record.category),
                 "tags": (sorted(tags), sorted(record.tags)),
                 "duplicate_of": (draft.get("duplicate_of", ""), "")}
        return {name: [before, after] for name, (before, after) in pairs.items() if before != after}

    def file(self, event, record, pending, right):
        if pending:
            self.ledger.replace_record(pending, record)
        else:
            self.ledger.append_record(record)
        self.track(event, record, right)

    def discard(self, pending):
        if pending:
            self.ledger.replace_record(pending, None)

    def track(self, event, record, right):
        if not right:
            self.state.wrong.add(record.id)
        if not event["gold"]["isSpending"]:
            return
        if self.has_record(event):
            self.state.duplicates.add(record.id)
        else:
            self.state.payments[payment_key(event)] = record.id
