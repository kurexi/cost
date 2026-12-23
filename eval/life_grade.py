#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from grade import BOOTSTRAP_RESAMPLES, run_folder
from lives import STAGES
from suite import read_jsonl

STAGE_NAMES = [name for _, name in STAGES]
RATES = ("record_core", "record_all", "proposal_wording", "filed_wrong", "would_file_wrong", "duplicate_filed",
         "duplicate_drafted", "duplicate_flagged", "false_duplicate_flag", "missed", "unreviewed", "corrected", "category_accepted", "category_rejected", "failed")
COSTS = ("tool_call_count", "wasted_calls", "memory_edits", "completion_tokens", "prompt_tokens", "seconds")
COMPARED = ("record_core", "record_all", "filed_wrong", "would_file_wrong", "duplicate_filed", "missed", "failed",
            "tool_call_count", "completion_tokens", "seconds")


def session_measures(row):
    scores = row["scores"] or {}
    review = row.get("review") or {}
    outcome = review.get("outcome", "")
    flagged = float(bool(row["possibleDuplicates"])) if "possibleDuplicates" in row else None
    notes = Counter(note["kind"] for note in review.get("notes", []))
    return {
        "record_core": scores.get("record_core", 0.0), "record_all": scores.get("record_all", 0.0),
        "proposal_wording": scores.get("proposal_wording"),
        "filed_wrong": float(outcome in ("approved_wrong", "duplicate_kept")
                             or outcome == "filed_without_review" and not review.get("right")),
        "would_file_wrong": float(bool(review.get("would_file_wrong"))),
        "duplicate_filed": float(bool(review.get("duplicate"))),
        "duplicate_drafted": float(bool(row.get("duplicateOf")) and bool(row.get("draft"))
                                   and bool(row["draft"]["is_spending"])),
        "duplicate_flagged": flagged if row.get("duplicateOf") else None,
        "false_duplicate_flag": None if row.get("duplicateOf") else flagged,
        "missed": float(row["gold"]["isSpending"] and outcome in ("missed", "added_missing")),
        "unreviewed": float(outcome == "filed_without_review"),
        "corrected": float(outcome == "corrected"),
        "category_accepted": float(notes["category_accepted"]),
        "category_rejected": float(notes["category_rejected"]),
        "failed": float(row.get("status") == "failed"),
        **{key: float(row.get(key) or 0) for key in COSTS},
    }


def mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else None


def by_user_interval(groups, key, seed=0):
    users = [(sum(row[key] for row in rows), len(rows)) for rows in groups.values() if rows]
    if len(users) < 2:
        return (None, None)
    rng = random.Random(seed)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [users[rng.randrange(len(users))] for _ in users]
        means.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    means.sort()
    return means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def by_user(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["user"]].append(row)
    return groups


def summarize(measured):
    groups = by_user(measured)
    out = {"sessions": len(measured), "lives": len(groups)}
    if not measured:
        return out
    for key in RATES + COSTS:
        out[key] = mean(measured, key)
    for key in ("record_core", "filed_wrong"):
        out[key + "_ci95"] = by_user_interval(groups, key)
    return out


def load_run(folder):
    lives = {life["user"]: life for life in read_jsonl(os.path.join(folder, "lives.jsonl"))}
    rows = {row["id"]: row for row in read_jsonl(os.path.join(folder, "results.jsonl")) if row["user"] in lives}
    return list(lives.values()), list(rows.values())


def measure(rows):
    return [{"id": r["id"], "user": r["user"], "stage": r["stage"], **session_measures(r)} for r in rows]


def grade_lives(folder):
    lives, rows = load_run(folder)
    measured = measure(rows)
    records = sum(life["records"] for life in lives)
    wrong = sum(life["wrong_records"] for life in lives)
    summary = {"overall": summarize(measured),
               "by_stage": {stage: summarize([m for m in measured if m["stage"] == stage]) for stage in STAGE_NAMES},
               "outcomes": dict(Counter((r.get("review") or {}).get("outcome", "") for r in rows)),
               "end_of_life": {
                   "lives": len(lives), "records": records, "wrong_records": wrong,
                   "duplicate_records": sum(life["duplicate_records"] for life in lives),
                   "wrong_share": wrong / max(1, records),
                   "memory_used": sum(1 for life in lives if life["memory"].strip()) / max(1, len(lives)),
               }}
    with open(os.path.join(folder, "grade.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, allow_nan=False)
    return summary


def compare_lives(base, other):
    by_id = {m["id"]: m for m in base}
    pairs = [(by_id[m["id"]], m) for m in other if m["id"] in by_id]
    differences = [{"user": a["user"], "stage": a["stage"], **{key: b[key] - a[key] for key in COMPARED}}
                   for a, b in pairs]
    out = {}
    for stage in ("overall",) + tuple(STAGE_NAMES):
        rows = [d for d in differences if stage in ("overall", d["stage"])]
        if rows:
            groups = by_user(rows)
            out[stage] = {"sessions": len(rows), "lives": len(groups),
                          **{key: {"difference": mean(rows, key), "ci95": by_user_interval(groups, key)}
                             for key in COMPARED}}
    return out


def shown(value, places=3):
    return "—" if value is None else f"{value:.{places}f}"


def print_summary(summary):
    o = summary["overall"]
    if not o.get("sessions"):
        print("nothing graded yet")
        return
    lo, hi = o["record_core_ci95"]
    print(f"{o['lives']} lives, {o['sessions']} sessions   "
          f"record_core {o['record_core']:.3f} [{shown(lo)}, {shown(hi)}]   record_all {o['record_all']:.3f}   filed wrong {o['filed_wrong']:.3f}   "
          f"would file wrong unreviewed {o['would_file_wrong']:.3f}")
    print(f"failed {o['failed']:.3f}   memory edits {o['memory_edits']:.2f}   proposed categories: "
          f"{o['category_accepted']:.3f} accepted, {o['category_rejected']:.3f} rejected per session; "
          f"an accepted name in {shown(o['proposal_wording'])} of the sessions that needed one")
    print(f"duplicates: {shown(o['duplicate_flagged'])} of second copies flagged, "
          f"{shown(o['false_duplicate_flag'], 4)} of other sessions flagged by mistake")
    end = summary["end_of_life"]
    print(f"end of life: {end['records']} records, {end['wrong_records']} wrong ({end['wrong_share']:.1%}), "
          f"{end['duplicate_records']} duplicates; memory used in {end['memory_used']:.0%} of lives")
    print(f"review outcomes: {summary['outcomes']}")
    print()
    columns = ("record_core", "record_all", "proposal_wording", "filed_wrong", "would_file_wrong", "duplicate_filed",
               "missed", "tool_call_count", "seconds")
    print(f"{'stage':10}{'lives':>6}{'n':>7} " + " ".join(f"{c[:11]:>11}" for c in columns))
    for name, a in [("overall", o)] + list(summary["by_stage"].items()):
        if a.get("sessions"):
            print(f"{name:10}{a['lives']:>6}{a['sessions']:>7} " + " ".join(f"{shown(a[c]):>11}" for c in columns))


def print_comparison(comparison, base, other):
    if not comparison:
        print("the runs share no finished lives")
        return
    print(f"{other} − {base}, sessions paired, 95% intervals bootstrapped by user (* = excludes zero)")
    for stage, row in comparison.items():
        print(f"\n{stage}: {row['lives']} lives, {row['sessions']} sessions")
        for key in COMPARED:
            lo, hi = row[key]["ci95"]
            mark = "*" if lo is not None and (lo > 0 or hi < 0) else ""
            print(f"  {key:18}{row[key]['difference']:>+10.3f}  [{shown(lo)}, {shown(hi)}] {mark}")


def read_meta(folder):
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Grade a run of lives by stage of life, with intervals by user.")
    ap.add_argument("run", help="run name under runs/, or a run folder")
    ap.add_argument("--against", help="a baseline run of the same suite to compare with, paired by session")
    args = ap.parse_args()
    folder = run_folder(args.run)
    print_summary(grade_lives(folder))
    if args.against:
        base = run_folder(args.against)
        metas = read_meta(base), read_meta(folder)
        if metas[0]["suite_fingerprint"] != metas[1]["suite_fingerprint"]:
            raise SystemExit(f"{args.against} ran on suite {metas[0]['suite_fingerprint']}, {args.run} on "
                             f"{metas[1]['suite_fingerprint']}: not comparable")
        for key in ("contract", "agent_code", "review"):
            if metas[0].get(key) != metas[1].get(key):
                print(f"note: {key} differs: {args.against} {metas[0].get(key)}, {args.run} {metas[1].get(key)}")
        print()
        print_comparison(compare_lives(measure(load_run(base)[1]), measure(load_run(folder)[1])), args.against,
                         args.run)


if __name__ == "__main__":
    main()
