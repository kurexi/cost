#!/usr/bin/env python3
import argparse
import json
import os
import random

from real_receipts import HERE, write_suite
from sft_data import FROZEN_SUITES
from suite import load_suite


def frozen_contents():
    contents = set()
    for name in FROZEN_SUITES:
        try:
            contents |= {case["content"] for case in load_suite(name)[1]}
        except SystemExit:
            continue
    return contents


def parse_part(text):
    name, _, count = text.partition(":")
    if not name or not (count == "all" or count.isdigit()):
        raise SystemExit(f"--part {text!r}: write it as <suite>:<cases> or <suite>:all")
    return name, None if count == "all" else int(count)


def mix(parts, seed, excluded=frozenset()):
    cases, users, taken = [], {}, {}
    for name, count in parts:
        meta, part_cases, part_users = load_suite(name)
        pool = [case for case in part_cases if case["content"] not in excluded]
        if count is not None:
            if count > len(pool):
                raise SystemExit(f"{name} has {len(pool)} usable cases, not {count}")
            pool = random.Random(f"{seed}-{name}").sample(pool, count)
        for case in pool:
            user = part_users[case["user"]]
            if users.setdefault(user["id"], user) is not user:
                raise SystemExit(f"user {user['id']} is in two parts")
        cases += pool
        taken[name] = {"fingerprint": meta["fingerprint"], "cases": len(pool)}
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("a case id is in two parts")
    random.Random(f"{seed}-order").shuffle(cases)
    return cases, list(users.values()), taken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--part", action="append", required=True, type=parse_part,
                    help="<suite>:<cases> draws that many cases from the suite, <suite>:all takes all of them")
    ap.add_argument("--exclude", action="append", default=[],
                    help="a suite whose contents are left out, as the frozen suites' always are")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "suites"))
    args = ap.parse_args()
    excluded = frozen_contents()
    for name in args.exclude:
        excluded |= {case["content"] for case in load_suite(name)[1]}
    cases, users, taken = mix(args.part, args.seed, excluded)
    meta = write_suite(os.path.join(args.out_dir, args.name), args.name, cases, users,
                       {"seed": args.seed, "parts": taken, "excluded": args.exclude})
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
