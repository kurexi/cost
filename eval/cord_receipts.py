#!/usr/bin/env python3
import argparse
import glob
import json
import os
import random
import re
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

from real_receipts import HERE, lines_from_words, write_suite
from locales import CATEGORY_TITLES

from spending_agent.money import decimal_string
from spending_agent.session import CONTENT_CHARACTER_LIMIT

DATASET = "naver-clova-ix/cord-v2"
LICENCE = "CC-BY-4.0"
ATTRIBUTION = ("CORD: A Consolidated Receipt Dataset for Post-OCR Parsing, Park et al., 2019, "
               "https://github.com/clovaai/cord")
CURRENCY = "IDR"
LANGUAGE = "en"
FOOD_KINDS = ("dining", "coffee")
ALWAYS = ("groceries", "dining", "transport", "shopping")
FOOD_WORDS = frozenset("""
nasi ayam mie mi bakso sate soto es ice teh tea kopi coffee jus juice latte cappuccino americano espresso milk
susu coklat chocolate choco roti bread cake donut doughnut burger pizza fries kentang goreng bakar rice noodle
noodles chicken beef sapi ikan fish udang shrimp sambal tahu tempe sayur soup sup dimsum siomay martabak
pisang bubur kwetiau bihun lontong gado pecel rendang nugget sosis sausage egg telur keju cheese matcha boba
lemon mineral aqua water cream waffle pancake croissant sandwich salad pasta spaghetti steak wings sushi ramen
udon dumpling bao smoothie frappe mocha caramel vanilla hazelnut cookies cookie muffin tart pie bun buns toast
potato pork babi bebek duck kambing lamb tuna salmon bbq grill fried crispy spicy pedas manis original float
soda cola coke sprite fanta lychee leci mango mangga strawberry avocado alpukat melon orange jeruk lime thai
green black brown sugar gula aren honey madu yakult yogurt tiramisu brownies brownie pudding jelly mochi
onigiri bento katsu teriyaki curry kari laksa gyoza takoyaki cheesecake sundae mcflurry dessert snack menu
paket combo set meal lunch dinner breakfast ricebowl bowl wrap kebab taco hotdog corndog popcorn tteokbokki
kimchi bulgogi rawon gudeg pempek otak cireng batagor seblak cimol cilok kerupuk krupuk peyek
grilled calamari squid cumi crab kepiting lobster oyster scallop chips dine drink drinks beverage iced hot
minum minuman makan makanan
""".split())
RETAIL = re.compile(r"\d\s?(?:ml|gr|g|kg|ltr|lt|l)\b|tablet|kapsul|sachet|sabun|shampoo|tissue|tisu|pampers|plastik|"
                    r"ticket|tiket|solar|pertalite|pertamax|parkir", re.I)
SPLITS = {"train": "train", "validation": "eval", "dev": "eval", "test": "eval"}
AMOUNT = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?(?![\d])|(?<![\d.,])\d+(?:[.,]\d{2})?(?![\d.,])")


def rupiah(raw):
    if not isinstance(raw, (str, int, float)):
        return None
    text = re.sub(r"(?i)\brp\.?|idr", "", str(raw)).strip()
    if text.startswith("-") or text.startswith("("):
        return None
    digits = "".join(c for c in text if c.isdigit() or c in ".,")
    if not digits or not any(c.isdigit() for c in digits):
        return None
    decimal = re.fullmatch(r"(.*)[.,](\d{2})", digits)
    whole, cents = (decimal.group(1), decimal.group(2)) if decimal else (digits, "00")
    whole = whole.replace(".", "").replace(",", "")
    try:
        value = Decimal(whole or "0") * 100 + Decimal(cents)
    except InvalidOperation:
        return None
    return int(value) if value > 0 else None


def amounts_in(text):
    return {value for match in AMOUNT.finditer(text) if (value := rupiah(match.group(0)))}


def words_of(valid_line):
    words = []
    for line in valid_line or []:
        for word in line.get("words", []):
            quad, text = word.get("quad") or {}, str(word.get("text", "")).strip()
            xs = [quad[k] for k in ("x1", "x2", "x3", "x4") if k in quad]
            ys = [quad[k] for k in ("y1", "y2", "y3", "y4") if k in quad]
            if text and xs and ys:
                words.append((min(xs), min(ys), max(xs), max(ys), text))
    return words


def read_parquet(path):
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["ground_truth"])
    return table.column("ground_truth").to_pylist()


def ground_truths(source):
    found = []
    for path in sorted(glob.glob(os.path.join(source, "**", "*.parquet"), recursive=True)):
        split = next((s for s in SPLITS if os.path.basename(path).startswith(s)), None)
        if split:
            found += [(split, raw, f"{os.path.basename(path)}#{index}") for index, raw in enumerate(read_parquet(path))]
    if found:
        return found
    for path in sorted(glob.glob(os.path.join(source, "**", "json", "*.json"), recursive=True)):
        split = next((s for s in SPLITS if f"{os.sep}{s}{os.sep}" in path), None)
        if split:
            with open(path, encoding="utf-8") as f:
                found.append((split, f.read(), os.path.relpath(path, source)))
    return found


def paid_total(total, sub):
    if isinstance(total.get("total_price"), list):
        return None, None
    for key in ("total_price", "total_etc"):
        if total.get(key) is not None:
            return rupiah(total[key]), key
    cash, change = rupiah(total.get("cashprice")), rupiah(total.get("changeprice"))
    if cash and change and cash > change:
        return cash - change, "cash_less_change"
    cards = [rupiah(total.get(k)) for k in ("creditcardprice", "emoneyprice") if total.get(k)]
    if len(cards) == 1 and cards[0] and not cash:
        return cards[0], "card"
    if cash and not change and rupiah(sub.get("subtotal_price")) == cash:
        return cash, "cash_equal_to_subtotal"
    return None, None


def is_meal(menu):
    items = [menu] if isinstance(menu, dict) else [i for i in menu or [] if isinstance(i, dict)]
    names = [str(item.get("nm", "")) for item in items]
    if not names or any(RETAIL.search(name) for name in names):
        return False
    food = sum(any(w in FOOD_WORDS for w in re.findall(r"[a-z]+", name.lower())) for name in names)
    return food * 2 >= len(names)


def receipt_from(raw, key, stats):
    data = json.loads(raw) if isinstance(raw, str) else raw
    parse = data.get("gt_parse") or {}
    total = parse.get("total")
    if not isinstance(total, dict):
        stats["dropped:no_total" if total is None else "dropped:several_totals"] += 1
        return None
    sub = parse.get("sub_total") if isinstance(parse.get("sub_total"), dict) else {}
    amount, source = paid_total(total, sub)
    if amount is None:
        stats["dropped:unreadable_total"] += 1
        return None
    if source != "total_price":
        stats[f"total_from:{source}"] += 1
    text = lines_from_words(words_of(data.get("valid_line")))
    if not text.strip():
        stats["dropped:no_text"] += 1
        return None
    meal = is_meal(parse.get("menu"))
    traits = ["real_receipt", "cord", "no_merchant_printed", "no_date_printed"]
    if not meal:
        traits.append("category_not_graded")
        stats["category_not_graded"] += 1
    if amount not in amounts_in(text):
        traits.append("total_not_in_text")
        stats["total_not_in_text"] += 1
    if any(total.get(k) for k in ("creditcardprice", "emoneyprice")):
        traits.append("paid_by_card_or_wallet")
    if any(total.get(k) for k in ("cashprice", "changeprice")):
        traits.append("cash_and_change_printed")
    if any(sub.get(k) for k in ("tax_price", "service_price")):
        traits.append("tax_or_service_added")
    if len(text) > CONTENT_CHARACTER_LIMIT:
        traits.append("over_limit")
    return {"key": key, "text": text, "amount": amount, "traits": traits, "meal": meal}


def make_user(rng, user_id, titles):
    kinds = set(ALWAYS) | set(rng.sample([k for k in titles if k not in ALWAYS], rng.randint(2, 5)))
    if rng.random() < 0.5:
        kinds.add("coffee")
    return {"id": user_id, "home": "real", "language": LANGUAGE, "localCurrency": CURRENCY, "preferences": [],
            "categories": [titles[k] for k in titles if k in kinds], "tags": [], "records": [], "memory": "",
            "memoryKind": "empty", "memoryWrongAbout": None, "memoryHelpsWith": [], "workMerchant": None,
            "trips": {}}


def build_split(receipts, name, seed, cases_per_user):
    rng = random.Random(f"{seed}-{name}")
    titles = CATEGORY_TITLES[LANGUAGE]
    order = list(receipts)
    rng.shuffle(order)
    users, cases = [], []
    for start in range(0, len(order), cases_per_user):
        user = make_user(rng, f"{name}-u{len(users):04d}", titles)
        users.append(user)
        meal_titles = [titles[k] for k in FOOD_KINDS if titles[k] in user["categories"]]
        for index, receipt in enumerate(order[start:start + cases_per_user]):
            today = date(2019, 1, 1) + timedelta(days=rng.randint(0, 364))
            over = "over_limit" in receipt["traits"]
            accepted = meal_titles if receipt["meal"] else []
            cases.append({
                "id": f"{user['id']}-{index:04d}", "user": user["id"], "language": LANGUAGE, "homeLocale": "real",
                "style": "till", "traits": sorted(set(receipt["traits"])), "today": today.isoformat(),
                "content": receipt["text"], "expectedStatus": "rejected_too_long" if over else "needs_review",
                "source": receipt["key"],
                "gold": {"isSpending": True, "merchant": "", "merchantAccepted": [], "paymentInstrument": "",
                         "paymentInstrumentMode": "either", "paymentInstrumentAccepted": [],
                         "totalAmount": decimal_string(receipt["amount"], CURRENCY),
                         "amountMinorUnits": receipt["amount"], "currencyCode": CURRENCY, "purchaseDate": "",
                         "purchaseTime": "", "category": accepted[0] if accepted else "",
                         "categoryMode": "listed" if accepted else "any", "proposedCategory": "",
                         "proposalAccepted": [], "noteItems": [], "categoryAccepted": accepted, "tags": [],
                         "proposedTagMode": "none"}})
    rng.shuffle(cases)
    return cases, users


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help=f"folder holding {DATASET} (its data/*.parquet) or CORD's json")
    ap.add_argument("--train-name", default="train-cord", help="must start with train, so only it is trained on")
    ap.add_argument("--eval-name", default="dev-cord")
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--cases-per-user", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "suites"))
    args = ap.parse_args()
    if not args.train_name.startswith("train"):
        raise SystemExit("--train-name must start with train")
    if args.eval_name.startswith("train"):
        raise SystemExit("--eval-name must not start with train: the trainers would accept it")

    stats, parts = Counter(), {"train": [], "eval": []}
    seen = set()
    for split, raw, key in sorted(ground_truths(args.source), key=lambda found: SPLITS[found[0]] != "eval"):
        stats[f"read:{split}"] += 1
        receipt = receipt_from(raw, key, stats)
        if receipt is None:
            continue
        digest = re.sub(r"\s+", " ", receipt["text"].lower())
        if digest in seen:
            stats["dropped:duplicate"] += 1
            continue
        seen.add(digest)
        parts[SPLITS[split]].append(receipt)
    print(json.dumps(dict(sorted(stats.items())), indent=1))
    if not parts["train"] and not parts["eval"]:
        raise SystemExit(f"no usable receipts under {args.source}: download {DATASET} there first")
    common = {"seed": args.seed, "dataset": DATASET, "licence": LICENCE, "attribution": ATTRIBUTION,
              "defaultCurrency": CURRENCY, "language": LANGUAGE, "casesPerUser": args.cases_per_user,
              "conversion": dict(stats)}
    for name, part in ((args.train_name, "train"), (args.eval_name, "eval")):
        receipts = parts[part]
        if not receipts:
            print(f"{name}: no receipts")
            continue
        cases, users = build_split(receipts, name, args.seed, args.cases_per_user)
        meta = write_suite(os.path.join(args.out_dir, name), name, cases, users,
                           {**common, "receipts": len(receipts), "cordSplits": sorted(s for s, p in SPLITS.items()
                                                                                       if p == part)})
        print(name, json.dumps({k: meta[k] for k in ("cases", "users", "receipts", "fingerprint")}))


if __name__ == "__main__":
    main()
