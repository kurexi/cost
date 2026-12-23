#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict

from grade import score_case
from lives import stage_of
from reviewer import LifeState, Reviewer, ReviewSettings, resolve, user_view
from run import SETTINGS, agent_code_fingerprint, backend_factory, session_costs
from suite import RUNS, append_jsonl, load_suite, read_jsonl

from spending_agent import draft as contract
from spending_agent.ledger import Ledger
from spending_agent.session import SessionConfig, run_session


def life_of_session(session_id):
    return session_id.rpartition("-s")[0]


def drop_unfinished_lives(path, finished):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as source, open(path + ".tmp", "w", encoding="utf-8") as kept:
        for line in source:
            try:
                session = json.loads(line)["id"]
            except ValueError:
                continue
            if life_of_session(session) in finished:
                kept.write(line)
    os.replace(path + ".tmp", path)


def life_summary(user, state, ledger, rows):
    records = ledger.records()
    ids = {r.id for r in records}
    return {"user": user["id"], "home": user["home"], "sessions": len(rows), "records": len(records),
            "wrong_records": len(state.wrong & ids), "duplicate_records": len(state.duplicates & ids),
            "categories": dict(sorted(state.titles.items())), "tags": dict(sorted(state.tags.items())),
            "memory": ledger.memory(), "feedback": len(state.feedback)}


def run_life(user, events, make_backend, settings, review, keep_folder=None, before_session=None):
    folder = keep_folder or tempfile.mkdtemp(prefix="life-")
    try:
        ledger = Ledger.create(folder)
        state = LifeState(user)
        reviewer = Reviewer(state, ledger, review)
        rows, transcripts = [], []
        for event in events:
            case = resolve(event, state)
            view = user_view(state, ledger, event["day"])
            if before_session:
                before_session(event, case, view, ledger)
            config = SessionConfig(today=event["today"], local_currency=user["localCurrency"],
                                   preferences=list(user["preferences"]), max_tool_rounds=settings["max_tool_rounds"],
                                   tool_tokens=settings["tool_tokens"], answer_tokens=settings["answer_tokens"])
            started = time.time()
            result = run_session(ledger, event["content"], make_backend(case), config, session_id=event["id"])
            seconds = time.time() - started
            with open(ledger.path(os.path.join("sessions", f"{result.session_id}.json")), encoding="utf-8") as f:
                transcript = json.load(f)
            row = {"id": event["id"], "user": user["id"], "index": event["index"],
                   "stage": stage_of(event["spendingBefore"]), "status": result.status, "reason": result.reason,
                   "draft": transcript["draft"], "seconds": round(seconds, 2), **session_costs(transcript)}
            scores = score_case(case, row, view)
            row["scores"] = scores
            row["gold"] = case["gold"]
            row["duplicateOf"] = event["intent"]["duplicateOf"]
            row["possibleDuplicates"] = [match["record"] for match in transcript["possible_duplicates"]]
            reviewer.after_session(event, case, transcript["draft"], scores, row["possibleDuplicates"])
            reviewer.review_due(event["index"])
            rows.append(row)
            transcripts.append({"id": event["id"], **transcript})
        reviewer.review_all(events[-1]["index"] if events else 0)
        for row in rows:
            row["review"] = state.outcomes.get(row["id"])
        return rows, transcripts, life_summary(user, state, ledger, rows)
    finally:
        if keep_folder is None:
            shutil.rmtree(folder, ignore_errors=True)


def report(done, total, summary, elapsed):
    remaining = elapsed / done * (total - done)
    print(f"[{done}/{total}] {summary['user']:<18} {summary['sessions']:>4} sessions  "
          f"{summary['records']:>4} records  {summary['wrong_records']:>3} wrong  "
          f"{summary['duplicate_records']:>3} duplicates  ~{remaining / 60:.0f} min left", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run the agent through whole user lives, reviewed by the oracle user.")
    ap.add_argument("--suite", default="agentic-life")
    ap.add_argument("--name", required=True, help="run name; results go to runs/<name>/")
    ap.add_argument("--backend", choices=("openai", "oracle", "silent"), default="openai")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tool-rounds", type=int, default=SessionConfig.max_tool_rounds)
    ap.add_argument("--tool-tokens", type=int, default=SessionConfig.tool_tokens)
    ap.add_argument("--answer-tokens", type=int, default=SessionConfig.answer_tokens)
    ap.add_argument("--auto-file", action="store_true",
                    help="file drafts the grader would approve (confidence 0.8+, an existing category, no proposal) "
                         "without review")
    ap.add_argument("--diligence", type=float, default=1.0, help="share of reviewed mistakes the user corrects")
    ap.add_argument("--lag", type=int, default=0, help="sessions that pass before the user reviews a draft")
    ap.add_argument("--users", nargs="*", help="run only these lives")
    ap.add_argument("--limit", type=int, help="run only the first N lives")
    ap.add_argument("--restart", action="store_true", help="discard an existing run of the same name")
    ap.add_argument("--workers", type=int, default=1, help="lives in flight at once")
    args = ap.parse_args()

    suite_meta, events, users = load_suite(args.suite)
    if suite_meta.get("kind") != "lives":
        raise SystemExit(f"{args.suite} is not a suite of lives; make one with lives.py")
    chosen = [u for u in users if not args.users or u in set(args.users)][:args.limit]
    folder = os.path.join(RUNS, args.name)
    if args.restart:
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)
    review = ReviewSettings(diligence=args.diligence, lag=args.lag, auto_file=args.auto_file,
                            seed=suite_meta["seed"])
    settings = {"backend": args.backend, "model": args.model or args.backend, "base_url": args.base_url,
                "reasoning_effort": args.reasoning_effort, "temperature": args.temperature,
                "max_tool_rounds": args.max_tool_rounds, "tool_tokens": args.tool_tokens,
                "answer_tokens": args.answer_tokens}
    meta = {"name": args.name, "kind": "lives", "suite": suite_meta["name"],
            "suite_fingerprint": suite_meta["fingerprint"], "contract": contract.contract_fingerprint(),
            "agent_code": agent_code_fingerprint(), **settings, "review": asdict(review),
            "lives_planned": len(chosen), "seconds": 0.0, "workers": args.workers}
    meta_path = os.path.join(folder, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            previous = json.load(f)
        for key in ("suite_fingerprint", "contract", "review") + SETTINGS:
            if previous.get(key) != meta.get(key):
                raise SystemExit(f"runs/{args.name} was run with {key}={previous.get(key)!r}, not "
                                 f"{meta.get(key)!r}. Use another --name, or --restart to discard it.")
        if previous.get("agent_code") != meta["agent_code"]:
            print(f"warning: the agent's code changed since runs/{args.name} started "
                  f"({previous.get('agent_code')} → {meta['agent_code']}); the finished lives ran on the old code")
            meta["agent_code"] = previous.get("agent_code")
        meta["seconds"] = previous.get("seconds", 0.0)

    lives_path = os.path.join(folder, "lives.jsonl")
    done = {row["user"] for row in read_jsonl(lives_path)}
    todo = [u for u in chosen if u not in done]
    for file in ("results.jsonl", "transcripts.jsonl"):
        drop_unfinished_lives(os.path.join(folder, file), done)
    print(f"{len(chosen)} lives, {len(done & set(chosen))} already done, {len(todo)} to run "
          f"(suite {suite_meta['name']} {suite_meta['fingerprint']}, contract {meta['contract']})")
    by_user = {}
    for event in events:
        by_user.setdefault(event["user"], []).append(event)
    make_backend = backend_factory(args)
    started = time.time()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = [pool.submit(run_life, users[u], by_user.get(u, []), make_backend, settings, review)
                   for u in todo]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            rows, transcripts, summary = future.result()
            for row in rows:
                append_jsonl(os.path.join(folder, "results.jsonl"), row)
            for transcript in transcripts:
                append_jsonl(os.path.join(folder, "transcripts.jsonl"), transcript)
            append_jsonl(lives_path, summary)
            report(index, len(todo), summary, time.time() - started)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        print("\ninterrupted; rerun the same command to resume (lives in flight are run again from the start)")
    finally:
        meta["seconds"] = round(meta["seconds"] + time.time() - started, 1)
        meta["lives_done"] = len(read_jsonl(lives_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
