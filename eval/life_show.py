#!/usr/bin/env python3
import argparse

from suite import load_suite


def show(user, events, full):
    print(f"{user['id']}  {user['home']}  {user['length']} sessions over {user['days']} days from {user['start']}")
    print(f"  cards: {', '.join(user['cards'])}   preferences: {user['preferences'] or 'none'}")
    print(f"  work merchant: {user['workMerchant'] or 'none'} (tag {user['workTag']})")
    for trip in user["trips"]:
        print(f"  trip {trip['id']}: {trip['name']} ({trip['locale']}), days {trip['fromDay']}-{trip['toDay']}")
    for change in user["drift"]:
        print(f"  drift: {change['merchant']} filed as {change['cat']} from day {change['fromDay']}")
    for bill in user["bills"]:
        amount = f"{'about ' if bill['varies'] else ''}{bill['amount']} minor units"
        print(f"  bill: {bill['name']} ({bill['service']}), {amount} on day {bill['dayOfMonth']} of the month, "
              f"from day {bill['fromDay']}, ref {bill['reference']}, {bill['card']}")
    print("  merchants:")
    for m in user["merchants"]:
        mixed = f", mixed {m['mixedShare']}" if m["mixedShare"] else ""
        print(f"    {m['name']:<28} {m['cat']:<14} weight {m['weight']:<6} from day {m['fromDay']}{mixed}")
    print()
    for e in events:
        g, intent = e["gold"], e["intent"]
        what = (f"{g['merchant']} {g['totalAmount']} {g['currencyCode']} -> {'/'.join(intent['categoryKeys'])}"
                if g["isSpending"] else "not spending")
        extra = " ".join(x for x in (intent["tag"] and f"tag={intent['tag']}",
                                     intent["duplicateOf"] and f"dup of {intent['duplicateOf'][-4:]}") if x)
        print(f"{e['index']:>4} {e['today']} stage {e['spendingBefore']:>3}  {e['style']:<12} {what} {extra}")
        if full:
            print("      " + e["content"].replace("\n", "\n      "))
        else:
            print("      " + e["content"][:110].replace("\n", " / "))


def main():
    ap = argparse.ArgumentParser(description="Print a generated life: the user's hidden habits, then every event.")
    ap.add_argument("--suite", default="agentic-life")
    ap.add_argument("users", nargs="*", help="life ids; default: the first life of every home locale")
    ap.add_argument("--full", action="store_true", help="print each event's whole content")
    args = ap.parse_args()
    _, events, users = load_suite(args.suite)
    chosen = args.users or list({u["home"]: u["id"] for u in reversed(list(users.values()))}.values())
    for user_id in chosen:
        show(users[user_id], [e for e in events if e["user"] == user_id], args.full)
        print("\n" + "=" * 100 + "\n")


if __name__ == "__main__":
    main()
