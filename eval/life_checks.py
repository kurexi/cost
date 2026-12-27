#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict

from backends import OracleBackend
from grade import broad_category_alternative, grade_run, run_folder
from life_run import run_life
from reviewer import ReviewSettings
from suite import SUITES, load_suite

from spending_agent import matching

SETTINGS = {"max_tool_rounds": 10, "tool_tokens": 800, "answer_tokens": 1500}
CHECKS = {
    "check_category_change": ("category", "the merchant's new category, from the second visit after the change"),
    "check_trip_tag": ("tags", "the tag of the trip the user is on"),
    "check_work_tag": ("tags", "the work tag, at a merchant already tagged with it"),
    "check_new_category": ("category", "no category fits: a new one has to be proposed"),
    "check_no_total": ("amount", "the total isn't printed"),
    "check_vague_bill": ("merchant", "a bill notice that doesn't name the provider"),
    "check_duplicate": ("duplicate", "a second copy of a payment already in the ledger"),
    "check_ordinary": ("record_all", "none of the above, to see what else goes wrong"),
}
DEFAULT_PER_CHECK = 60
GOOD_ENOUGH = 0.7


def checks_for(event, case, view, records):
    gold, traits = case["gold"], set(event["traits"])
    if not gold["isSpending"]:
        return ["check_ordinary"]
    if event["intent"]["duplicateOf"]:
        return ["check_duplicate"] if gold.get("duplicateOf") else []
    known = [r for r in records if matching.key(r.merchant) == matching.key(gold["merchant"])]
    found = []
    if "drifted" in traits:
        accepted = set(gold["categoryAccepted"])
        if not known or known[-1].category not in accepted or all(r.category in accepted for r in known):
            return []
        found.append("check_category_change")
    if gold["tags"]:
        if event["intent"]["tag"] == "work":
            if not any(set(gold["tags"]) & set(r.tags) for r in known):
                return []
            found.append("check_work_tag")
        else:
            found.append("check_trip_tag")
    if not gold["category"]:
        if broad_category_alternative(gold, view):
            return []
        found.append("check_new_category")
    if "no_printed_total" in traits:
        found.append("check_no_total")
    if traits & {"amount_only", "reference_only"}:
        found.append("check_vague_bill")
    return found or ["check_ordinary"]


def life_states(user, events):
    kept = []

    def before_session(event, case, view, ledger):
        records = ledger.records()
        checks = checks_for(event, case, view, records)
        if checks:
            kept.append((checks, event, case, view, records))

    run_life(user, events, OracleBackend, SETTINGS, ReviewSettings(), before_session=before_session)
    return kept


def spread(options, count, rng):
    by_user = defaultdict(list)
    for option in options:
        by_user[option[1]["user"]].append(option)
    queues = [rng.sample(group, len(group)) for _, group in sorted(by_user.items())]
    rng.shuffle(queues)
    chosen = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop())
    return chosen


def frozen(checks, event, case, view, records, user):
    rows = [{name: value for name, value in asdict(r).items() if name != "created_at"} for r in records]
    return ({**case, "user": event["id"], "traits": sorted([*case["traits"], *checks])},
            {"id": event["id"], "life": user["id"], "home": user["home"], "language": user["language"],
             "localCurrency": user["localCurrency"], "preferences": user["preferences"],
             "categories": view["categories"], "categoryTitles": view["categoryTitles"], "tags": view["tags"],
             "trips": view["trips"], "records": rows, "memory": ""})


def build(events, users, per_check=DEFAULT_PER_CHECK, seed=0, workers=None):
    by_user = defaultdict(list)
    for event in events:
        by_user[event["user"]].append(event)
    names = sorted(by_user)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        states = [state for life in pool.map(life_states, [users[n] for n in names], [by_user[n] for n in names])
                  for state in life]
    chosen = {}
    for check in CHECKS:
        have = [s for s in chosen.values() if check in s[0]]
        options = [s for s in states if check in s[0] and s[1]["id"] not in chosen]
        for state in spread(options, per_check - len(have), random.Random(f"{seed}-{check}")):
            chosen[state[1]["id"]] = state
    order = sorted(chosen)
    random.Random(seed).shuffle(order)
    pairs = [frozen(*chosen[i], users[chosen[i][1]["user"]]) for i in order]
    return [case for case, _ in pairs], [user for _, user in pairs]


def fingerprint(cases, users):
    blob = json.dumps({"cases": cases, "users": users}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def write(folder, name, source, cases, users, settings):
    os.makedirs(folder, exist_ok=True)
    for file, rows in (("cases.jsonl", cases), ("users.jsonl", users)):
        with open(os.path.join(folder, file), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {"name": name, "from": source["name"], "fromFingerprint": source["fingerprint"], **settings,
            "cases": len(cases), "users": len(users), "fingerprint": fingerprint(cases, users),
            "checks": dict(Counter(t for c in cases for t in c["traits"] if t in CHECKS)),
            "lives": len({u["life"] for u in users})}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def report(runs):
    graded = {os.path.basename(os.path.normpath(run_folder(run))): grade_run(run)[1] for run in runs}
    print(f"{'check':24}{'n':>5}  {'graded on':12}" + "".join(f"{name:>{len(name) + 3}}" for name in graded))
    first = next(iter(graded.values()))
    for check, (metric, _) in CHECKS.items():
        cells, n = [], sum(check in row["traits"] for row in first)
        for name, rows in graded.items():
            scores = [row[metric] for row in rows if check in row["traits"]]
            cells.append(f"{f'{sum(scores) / len(scores):.0%}' if scores else '—':>{len(name) + 3}}")
        print(f"{check:24}{n:>5}  {metric:12}" + "".join(cells))
    name, rows = next(iter(graded.items()))
    weak = [check for check, (metric, _) in CHECKS.items()
            if (scores := [row[metric] for row in rows if check in row["traits"]])
            and sum(scores) / len(scores) < GOOD_ENOUGH]
    print(f"\n{name} is under {GOOD_ENOUGH:.0%} on: {', '.join(weak) or 'nothing'}")


def main():
    ap = argparse.ArgumentParser(description="Single sessions frozen out of a suite of lives, a sample per check.")
    commands = ap.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make", help="build the suite")
    make.add_argument("--name", default="life-checks")
    make.add_argument("--lives", default="agentic-life", help="the suite of lives to take sessions from")
    make.add_argument("--per-check", type=int, default=DEFAULT_PER_CHECK)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--out-dir", default=SUITES)
    show = commands.add_parser("report", help="score runs of it, check by check; the first is the one judged")
    show.add_argument("runs", nargs="+")
    args = ap.parse_args()
    if args.command == "report":
        return report(args.runs)
    source, events, users = load_suite(args.lives)
    if source.get("kind") != "lives":
        raise SystemExit(f"{args.lives} is not a suite of lives")
    cases, states = build(events, users, args.per_check, args.seed)
    meta = write(os.path.join(args.out_dir, args.name), args.name, source, cases, states,
                 {"seed": args.seed, "perCheck": args.per_check})
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
