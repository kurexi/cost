#!/usr/bin/env python3
import argparse
import bisect
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import date, datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

import bills
import make_suite
import nonspending
import receipts as v1
import tills
from locales import instrument_name
from novel_names import world_for

from spending_agent.session import CONTENT_CHARACTER_LIMIT

LIVES_VERSION = 3
DEFAULT_BANDS = ((20, 60, 15), (60, 250, 15), (250, 500, 15))
EVENTS_PER_DAY = 1.4
NON_SPENDING_SHARE = 0.1
TRAVEL_SHARE_ON_TRIP = 0.85
WORK_CATEGORIES = ("transport", "coffee", "dining", "fuel")
DRIFT_TARGETS = {"groceries": ["home"], "home": ["shopping"], "shopping": ["home", "clothing"],
                 "coffee": ["dining"], "dining": ["entertainment", "coffee"], "clothing": ["shopping"],
                 "kids": ["shopping"], "pets": ["shopping"], "health": ["shopping"], "entertainment": ["dining"],
                 "fuel": ["transport"], "transport": []}
DRIFT_VISITS = 2
LATE_RECEIPT_DAYS = (1, 20)


def parse_band(text):
    span, _, count = text.partition(":")
    low, _, high = span.partition("-")
    low, high, count = int(low), int(high), int(count or 1)
    if not 1 <= low <= high or count < 1:
        raise argparse.ArgumentTypeError(f"bad band {text!r}: want LOW-HIGH:COUNT, e.g. 20-60:15")
    return low, high, count


def log_uniform(low, high, share):
    return min(high, int(math.exp(math.log(low) + share * (math.log(high + 1) - math.log(low)))))


def card_locale(world, locale, cards):
    return {**world[locale], "instruments": cards, "invented": lambda rng: rng.choice(cards),
            "instrument_suffixes": [""]}


def make_habits(rng, seed, home, index, length, novel_share, split):
    world = world_for(seed, home, index, novel_share, split)
    loc = world[home]
    language = loc["language"]
    days = max(1, round(length / EVENTS_PER_DAY))
    start = date(2026, 1, 1) + timedelta(days=rng.randint(0, 540))
    pool = list(loc["merchants"])
    kept = rng.sample(pool, rng.randint(math.ceil(0.6 * len(pool)), len(pool)))
    early = max(3, round(0.4 * len(kept)))
    merchants = []
    for rank, merchant in enumerate(kept):
        merchants.append({
            "name": merchant["name"], "cat": merchant["cat"], "weight": round(1 / (rank + 1) ** 0.9, 4),
            "fromDay": 0 if rank < early else rng.randint(1, max(1, days - 1)),
            "mixedShare": round(rng.uniform(0.3, 0.5), 2) if merchant["mixed"] and rng.random() < 0.6 else 0.0,
        })
    plain = [m for m in merchants if m["mixedShare"] == 0.0]
    workable = [m for m in plain if m["cat"] in WORK_CATEGORIES]
    work = rng.choice(workable)["name"] if workable and rng.random() < 0.4 else None
    trips = []
    destinations = rng.sample(v1.TRAVEL[home], len(v1.TRAVEL[home]))
    for destination in destinations[:rng.randint(0, min(3, days // 60))]:
        begin = rng.randint(7, max(7, days - 7))
        end = begin + rng.randint(3, 9)
        if any(begin <= t["toDay"] + 3 and t["fromDay"] <= end + 3 for t in trips):
            continue
        trips.append({"locale": destination, "fromDay": begin, "toDay": end,
                      "name": make_suite.TRIP_NAME[language].format(
                          country=make_suite.COUNTRY[destination][language])})
    trips = [{"id": f"t{number + 1}", **trip} for number, trip in enumerate(sorted(trips, key=lambda t: t["fromDay"]))]
    movable = [m for m in plain if DRIFT_TARGETS.get(m["cat"]) and m["name"] != work
               and m["fromDay"] <= round(0.15 * days)]
    drifts = []
    if days >= 60 and rng.random() < 0.5:
        drifts = [{"merchant": m["name"], "fromDay": rng.randint(round(0.3 * days), round(0.8 * days)),
                   "cat": rng.choice(DRIFT_TARGETS[m["cat"]])} for m in rng.sample(movable, len(movable))]
    cards = sorted({instrument_name(rng, loc) for _ in range(rng.randint(1, 3))})
    return {
        "id": f"{home}-L{seed}-{index:03d}", "home": home, "language": language, "localCurrency": loc["currency"],
        "preferences": [v1.LOCAL_CURRENCY_PREFERENCE] if rng.random() < 0.3 else [],
        "start": start.isoformat(), "days": days, "length": length, "cards": cards,
        "merchants": merchants, "workMerchant": work, "workTag": make_suite.WORK[language],
        "trips": trips, "drift": [],
        "bills": bills.make_bills(rng, home, merchants, cards, days, novel_share, split),
        "world": {"seed": seed, "index": index, "novelShare": novel_share, "split": split},
    }, world, drifts


def merchant_entry(world, locale, name):
    return next(m for m in world[locale]["merchants"] if m["name"] == name)


def trip_on(user, day):
    return next((t for t in user["trips"] if t["fromDay"] <= day <= t["toDay"]), None)


def category_key(user, merchant, cat, day):
    for change in user["drift"]:
        if change["merchant"] == merchant and day >= change["fromDay"]:
            return change["cat"]
    return cat


def pick_home_merchant(rng, user, day):
    open_now = [m for m in user["merchants"] if m["fromDay"] <= day]
    return rng.choices(open_now, [m["weight"] for m in open_now])[0]


def purchase_moment(rng, today, style):
    back = {"till": [0, 0, 0, 1, 2], "wallet": [0, 0, 1], "email": [0, 0, 1], "notification": [0]}.get(style, [0])
    day = today - timedelta(days=rng.choice(back))
    return datetime(day.year, day.month, day.day, rng.randint(7, 22), rng.randint(0, 59))


def distinct_names(items):
    return list(dict.fromkeys(name for name, _ in items))


def render(rng, loc, locale, merchant, pool, cat_key, items, when, today, style, variety):
    traits = []
    if style == "till":
        if variety and rng.random() < variety:
            content, total, has_date, has_time, instrument, names = tills.render_varied_till(
                rng, loc, locale, merchant, pool, cat_key, when, traits)
            return content, total, has_date, has_time, instrument, list(dict.fromkeys(names)), traits, when
        roll = rng.random()
        if roll < 0.25:
            items = [(name, rng.randint(low, high)) for name, low, high in
                     (rng.choice(pool) for _ in range(rng.randint(10, 30)))]
            traits.append("many_items")
        content, total, has_date, has_time, instrument = v1.render_till(rng, loc, merchant, items, when, traits)
        if roll >= 0.25 and roll < 0.55:
            longer = make_suite.lengthen_till(rng, locale, content, total, traits)
            if len(longer) <= CONTENT_CHARACTER_LIMIT:
                content = longer
                traits.append("long_content")
        return content, total, has_date, has_time, instrument, distinct_names(items), traits, when
    if style == "email":
        content, total, has_date, has_time, instrument = v1.render_email(rng, loc, merchant, items, when, traits)
        if rng.random() < 0.5:
            longer = make_suite.lengthen_email(rng, loc, content)
            if len(longer) <= CONTENT_CHARACTER_LIMIT:
                content = longer
                traits.append("long_content")
        return content, total, has_date, has_time, instrument, distinct_names(items), traits, when
    total = sum(price for _, price in items)
    if style == "notification":
        content, total, has_date, has_time, instrument = v1.render_notification(rng, loc, merchant, total, when,
                                                                                 traits)
    elif style == "wallet":
        content, total, has_date, has_time, instrument = v1.render_wallet(rng, loc, merchant, total, when, traits)
    else:
        content, total, day = v1.render_casual(rng, loc, merchant, total, today, traits)
        has_date, has_time = day is not None, False
        when = datetime(day.year, day.month, day.day) if day else when
        instrument = {"mode": "either", "gold": "", "accepted": []}
        items = []
    return content, total, has_date, has_time, instrument, distinct_names(items), traits, when


def spending_gold(loc, merchant, total, has_date, has_time, instrument, note_items, when):
    return {
        "isSpending": True, "merchant": merchant["name"],
        "merchantAccepted": sorted({merchant["name"], *merchant["printed"], *merchant["aliases"]}),
        "paymentInstrument": instrument["gold"] if instrument["mode"] == "exact" else "",
        "paymentInstrumentMode": instrument["mode"], "paymentInstrumentAccepted": instrument["accepted"],
        "totalAmount": v1.gold_amount_string(total, loc["currency"]), "amountMinorUnits": total,
        "currencyCode": loc["currency"], "purchaseDate": when.date().isoformat() if has_date else "",
        "purchaseTime": f"{when.hour:02d}:{when.minute:02d}" if has_time else "",
        "noteItems": note_items,
    }


def spending_event(rng, user, world, day, today, variety):
    trip = trip_on(user, day)
    traits = []
    if trip and rng.random() < TRAVEL_SHARE_ON_TRIP:
        locale = trip["locale"]
        merchant = rng.choice([m for m in world[locale]["merchants"] if not m["online"]])
        keys, tag = [merchant["cat"]], f"trip:{trip['id']}"
        kind, items_pool = merchant["cat"], merchant["items"]
        traits.append("travel")
    else:
        locale = user["home"]
        habit = pick_home_merchant(rng, user, day)
        merchant = merchant_entry(world, locale, habit["name"])
        keys = [category_key(user, habit["name"], habit["cat"], day)]
        kind, items_pool = habit["cat"], merchant["items"]
        if habit["mixedShare"] and rng.random() < habit["mixedShare"]:
            kind, items_pool = merchant["mixed"]
            keys = [kind]
            traits.append("secondary_kind")
        if habit["mixedShare"]:
            traits.append("mixed_merchant")
        if any(change["merchant"] == habit["name"] and day >= change["fromDay"] for change in user["drift"]):
            traits.append("drifted")
        tag = "work" if habit["name"] == user["workMerchant"] else None
    if merchant.get("invented"):
        traits.append("invented_merchant")
    loc = card_locale(world, locale, user["cards"])
    if merchant["online"]:
        style = rng.choices(["email", "notification", "wallet"], [0.6, 0.2, 0.2])[0]
    else:
        style = rng.choices(["till", "notification", "wallet", "casual"], [0.55, 0.17, 0.15, 0.13])[0]
    items = v1.pick_items(rng, items_pool, rng.randint(1, 4))
    when = purchase_moment(rng, today, style)
    content, total, has_date, has_time, instrument, note_items, more, when = render(
        rng, loc, locale, merchant, items_pool, kind, items, when, today, style, variety)
    if style == "casual" and "mixed_merchant" in traits:
        habit = next(m for m in user["merchants"] if m["name"] == merchant["name"])
        keys = list(dict.fromkeys([category_key(user, habit["name"], habit["cat"], day), merchant["mixed"][0]]))
        traits.append("category_ambiguous")
    gold = spending_gold(loc, merchant, total, has_date, has_time, instrument, note_items, when)
    payment = {"locale": locale, "merchant": merchant["name"], "total": total, "when": when.isoformat(),
               "style": style}
    return {"language": loc["language"], "style": style, "traits": sorted(set(traits + more)), "content": content,
            "gold": gold, "intent": {"categoryKeys": keys, "tag": tag, "duplicateOf": None}}, payment


def bill_notice(rng, user, world, bill, total, when, kind):
    loc = world[user["home"]]
    content, instrument = bills.render(rng, user["home"], loc, bill, total, when, kind)
    payee = {"name": bill["name"], "printed": [bill["name"].upper()], "aliases": []}
    return {"language": loc["language"], "style": "email" if kind == "email" else "notification",
            "traits": sorted(bills.traits(bill, kind)), "content": content,
            "gold": spending_gold(loc, payee, total, True, False, instrument, [], when),
            "intent": {"categoryKeys": [bills.CATEGORY], "tag": None, "duplicateOf": None}}


def bill_event(rng, user, world, bill, when, payees):
    total = bills.amount_due(rng, bill)
    seen_before = any(bill["name"] in names for names in payees.values())
    kind = bills.notice_kind(rng, seen_before, payees.get(total) == {bill["name"]})
    return (bill_notice(rng, user, world, bill, total, when, kind),
            {"bill": bill, "total": total, "when": when.isoformat()})


def duplicate_event(rng, user, world, original, payment):
    if "bill" in payment:
        body = bill_notice(rng, user, world, payment["bill"], payment["total"],
                           datetime.fromisoformat(payment["when"]), "named")
        return {**body, "traits": sorted([*body["traits"], "duplicate_payment"]),
                "intent": {**original["intent"], "duplicateOf": original["id"]}}
    locale = payment["locale"]
    merchant = merchant_entry(world, locale, payment["merchant"])
    paid_with = original["gold"]["paymentInstrument"]
    loc = card_locale(world, locale, [paid_with] if paid_with in user["cards"] else user["cards"])
    when = datetime.fromisoformat(payment["when"])
    traits = ["duplicate_payment"]
    content, total, has_date, has_time, instrument = v1.render_notification(rng, loc, merchant, payment["total"],
                                                                             when, traits)
    gold = spending_gold(loc, merchant, total, has_date, has_time, instrument, [], when)
    return {"language": loc["language"], "style": "notification",
            "traits": sorted(set(traits + [t for t in original["traits"] if t in ("travel", "invented_merchant")])),
            "content": content, "gold": gold,
            "intent": {**original["intent"], "duplicateOf": original["id"]}}


def non_spending_event(rng, user, merchants):
    kind = rng.choice(nonspending.KINDS)
    content = " ".join(nonspending.message(rng, {"home": user["home"], "language": user["language"],
                                                 "records": [{"merchant": m} for m in merchants]}, kind).split())
    gold = nonspending.gold_for(user)
    for key in ("categoryAccepted", "tags", "proposedTagMode"):
        gold.pop(key, None)
    return {"language": user["language"], "style": "non_spending",
            "traits": ["non_spending", f"non_spending_{kind}"], "content": content, "gold": gold,
            "intent": {"categoryKeys": [], "tag": None, "duplicateOf": None}}


def notice_before_receipt(rng, user, world, receipt, payment):
    notice = duplicate_event(rng, user, world, {**receipt, "id": None}, payment)
    return {**notice, "traits": [t for t in notice["traits"] if t != "duplicate_payment"]}


def late_receipt(receipt, notice_id):
    return {**receipt, "traits": sorted([*receipt["traits"], "duplicate_payment", "late_receipt"]),
            "intent": {**receipt["intent"], "duplicateOf": notice_id}}


def make_events(rng, user, world, variety, duplicate_share, late_receipt_share=0.0):
    start = date.fromisoformat(user["start"])
    days = sorted(rng.randrange(user["days"]) for _ in range(user["length"]))
    events, recent, spending = [], [], 0
    waiting, payees = bills.due(user), {}
    unscanned = []
    for index, day in enumerate(days):
        today = start + timedelta(days=day)
        seen = sorted({m["name"] for m in user["merchants"] if m["fromDay"] <= day})
        candidates = [(event, payment) for event, payment, paid_day in recent
                      if day - paid_day <= 5 and event["style"] in ("till", "email")
                      and "cash_change" not in event["traits"]]
        payment = kept = None
        if unscanned and unscanned[0][0] <= day:
            _, notice_id, receipt = unscanned.pop(0)
            body = late_receipt(receipt, notice_id)
        elif waiting and waiting[0][0] <= day:
            due_day, bill = waiting.pop(0)
            when = datetime.fromisoformat(user["start"]) + timedelta(days=due_day)
            body, payment = bill_event(rng, user, world, bill, when, payees)
        elif candidates and rng.random() < duplicate_share:
            original, paid = rng.choice(candidates)
            recent = [r for r in recent if r[0] is not original]
            body = duplicate_event(rng, user, world, original, paid)
        elif rng.random() < NON_SPENDING_SHARE:
            body = non_spending_event(rng, user, seen)
        else:
            body, payment = spending_event(rng, user, world, day, today, variety)
            if (late_receipt_share and body["style"] in ("till", "email")
                    and not {"cash_change", "mixed_merchant"} & set(body["traits"])
                    and rng.random() < late_receipt_share):
                kept, body = body, notice_before_receipt(rng, user, world, body, payment)
                payment = None
        event = {"id": f"{user['id']}-s{index:03d}", "user": user["id"], "index": index, "day": day,
                 "today": today.isoformat(), "homeLocale": user["home"], "spendingBefore": spending, **body}
        if kept:
            unscanned.append((day + rng.randint(*LATE_RECEIPT_DAYS), event["id"], kept))
            unscanned.sort(key=lambda late: late[0])
        if payment:
            recent = [r for r in recent if day - r[2] <= 5] + [(event, payment, day)]
            payees.setdefault(payment["total"], set()).add(event["gold"]["merchant"])
        if event["gold"]["isSpending"] and not event["intent"]["duplicateOf"]:
            spending += 1
        events.append(event)
    return events


def drift_shows(events, drift):
    visits = [e["day"] for e in events if e["gold"]["isSpending"] and not e["intent"]["duplicateOf"]
              and "travel" not in e["traits"] and e["gold"]["merchant"] == drift["merchant"]]
    before = sum(1 for day in visits if day < drift["fromDay"])
    return min(before, len(visits) - before) >= DRIFT_VISITS


def make_life(seed, index, user, world, drifts, variety, duplicate_share, late_receipt_share=0.0):
    def events():
        return make_events(random.Random(f"lives-{seed}-events-{index}"), user, world, variety, duplicate_share,
                           late_receipt_share)

    life = events()
    shown = next((drift for drift in drifts if drift_shows(life, drift)), None)
    if shown is None:
        return life
    user["drift"] = [shown]
    return events()


def lengths(rng, bands):
    out = []
    for low, high, count in bands:
        shares = [(slot + rng.random()) / count for slot in range(count)]
        rng.shuffle(shares)
        out += [log_uniform(low, high, share) for share in shares]
    return out


def build(seed, bands=DEFAULT_BANDS, novel_share=0.5, split="eval", variety=0.0, duplicate_share=0.05,
          late_receipt_share=0.0):
    rng = random.Random(f"lives-{seed}")
    users, events = [], []
    for index, length in enumerate(lengths(rng, bands)):
        home = v1.HOME_LOCALES[index % len(v1.HOME_LOCALES)]
        habit_rng = random.Random(f"lives-{seed}-habits-{index}")
        user, world, drifts = make_habits(habit_rng, seed, home, index, length, novel_share, split)
        life = make_life(seed, index, user, world, drifts, variety, duplicate_share, late_receipt_share)
        user["categoryKeys"] = sorted({k for e in life for k in e["intent"]["categoryKeys"]})
        users.append(user)
        events += life
    return events, users


def fingerprint(events, users):
    blob = json.dumps({"cases": events, "users": users}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def describe(events, users):
    sessions = Counter(e["user"] for e in events)
    return {
        "lives": len(users), "sessions": len(events),
        "length": {"min": min(sessions.values()), "median": sorted(sessions.values())[len(sessions) // 2],
                   "max": max(sessions.values())},
        "styles": dict(Counter(e["style"] for e in events)),
        "traits": dict(Counter(t for e in events for t in e["traits"]).most_common()),
        "homes": dict(Counter(u["home"] for u in users)),
        "trips": sum(len(u["trips"]) for u in users), "drift": sum(len(u["drift"]) for u in users),
        "bills": sum(len(u["bills"]) for u in users),
        "workMerchant": sum(1 for u in users if u["workMerchant"]),
        "stages": dict(Counter(stage_of(e["spendingBefore"]) for e in events)),
    }


STAGES = ((0, "0-10"), (10, "10-50"), (50, "50-200"), (200, "200+"))


def stage_of(spending_before):
    return STAGES[bisect.bisect_right([low for low, _ in STAGES], spending_before) - 1][1]


def write(folder, name, events, users, settings):
    os.makedirs(folder, exist_ok=True)
    for file, rows in (("cases.jsonl", events), ("users.jsonl", users)):
        with open(os.path.join(folder, file), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"name": name, "kind": "lives", "version": LIVES_VERSION, **settings,
            "cases": len(events), "users": len(users), "fingerprint": fingerprint(events, users),
            **describe(events, users)}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Generate simulated user lives: blank-start users and their events.")
    ap.add_argument("--name", required=True, help="suite name, e.g. agentic-life or train-lives")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--band", type=parse_band, action="append",
                    help="LOW-HIGH:COUNT lives with log-uniform lengths in [LOW, HIGH]; repeat it "
                         "(default 20-60:15 60-250:15 250-500:15)")
    ap.add_argument("--novel-share", type=float, default=0.5,
                    help="share of merchants and item names invented for each user")
    ap.add_argument("--novel-split", choices=("train", "eval"), default="eval",
                    help="the half of the invented names to draw from: train for training lives, eval for a test suite")
    ap.add_argument("--variety", type=float, default=0.0, help="share of tills rendered in tills.py's varied layouts")
    ap.add_argument("--duplicate-share", type=float, default=0.05,
                    help="chance that a payment made as a till or email comes again as a bank notification")
    ap.add_argument("--late-receipt-share", type=float, default=0.0,
                    help="chance that a till or email arrives 1 to 20 days after the bank notice of the same payment")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "suites"))
    args = ap.parse_args()
    bands = tuple(args.band or DEFAULT_BANDS)
    events, users = build(args.seed, bands, args.novel_share, args.novel_split, args.variety, args.duplicate_share,
                          args.late_receipt_share)
    settings = {"seed": args.seed, "bands": [list(b) for b in bands], "novelShare": args.novel_share,
                "novelSplit": args.novel_split, "variety": args.variety, "duplicateShare": args.duplicate_share}
    if args.late_receipt_share:
        settings["lateReceiptShare"] = args.late_receipt_share
    meta = write(os.path.join(args.out_dir, args.name), args.name, events, users, settings)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
