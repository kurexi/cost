import re
from dataclasses import dataclass, field
from datetime import date

from . import matching
from .money import money

ENOUGH_EVIDENCE = 5
MAX_CANDIDATES = 3
SAME_AMOUNT = 3
SAME_MERCHANT = 2
SAME_DAY = 3
NEXT_DAY = 2
SAME_TEXT = 5
OTHER_TIME = -3
FAR_DATE = -4
TIP_SHARE = 0.25
POSTING_DAYS = 3
SAME_TIME_MINUTES = 60

MONTHS = ("jan ene janv", "feb fev", "mar mrz maerz marz", "apr abr avr", "may mai", "jun juin", "jul juil",
          "aug ago aou", "sep", "oct okt", "nov", "dec dez dic")
AMOUNT = re.compile(r"\d[\d.,' ]*")
CLOCK = re.compile(r"^(\d{1,2}):(\d{2})")


@dataclass
class PossibleDuplicate:
    record: str
    score: int
    merchant: str = ""
    amount_minor: int = 0
    currency: str = ""
    date: str = ""
    evidence: list = field(default_factory=list)


def _day(text):
    try:
        return date.fromisoformat((text or "")[:10])
    except ValueError:
        return None


def prints_date(content, day):
    text = matching.folded(content)
    d, m = rf"0?{day.day}", rf"0?{day.month}"
    names = "|".join(MONTHS[day.month - 1].split())
    between = r"\s*[./\-年月]\s*"
    forms = (rf"(?<!\d){d}{between}{m}(?!\d)", rf"(?<!\d){m}{between}{d}(?!\d)",
             rf"(?<!\d){d}(?:st|nd|rd|th|er|\.)?\s*(?:de\s+)?(?:{names})",
             rf"(?:{names})[a-z]*\.?\s*{d}(?!\d)")
    return any(re.search(form, text) for form in forms)


def known_day(text, content, seen_on):
    day, seen = _day(text), _day(seen_on)
    if day is None or not content or seen is None or abs((seen - day).days) > 1:
        return day
    return day if prints_date(content, day) else None


def is_receipt(content, amount_minor):
    lines = [line for line in (content or "").splitlines() if line.strip()]
    if not lines or not amount_minor:
        return None
    digits = str(amount_minor)
    prices = [d for line in lines for d in (re.sub(r"\D", "", found) for found in AMOUNT.findall(line)) if d]
    return len(lines) >= 7 or prices.count(digits) >= 2


def _minutes(text):
    found = CLOCK.match(text or "")
    return int(found[1]) * 60 + int(found[2]) if found else None


def _amount(new, new_is_receipt, record, record_is_receipt):
    if not new:
        return 0, "no amount to compare"
    if new == record.amount_minor:
        return SAME_AMOUNT, "same amount"
    if new_is_receipt is not None and record_is_receipt is not None and new_is_receipt != record_is_receipt:
        receipt, charged = (new, record.amount_minor) if new_is_receipt else (record.amount_minor, new)
        if receipt < charged <= receipt * (1 + TIP_SHARE):
            return -1, "charged a little more than the receipt, as with a tip"
    return None, ""


def _merchant(new, saved):
    if not matching.key(new) or not matching.key(saved):
        return 0, "no merchant to compare"
    if matching.matches(new, saved) or matching.matches(saved, new):
        return SAME_MERCHANT, "same merchant"
    return -1, "another merchant name"


def _date(new_day, new_seen, saved_day, saved_seen):
    if new_day and saved_day:
        gap = abs((new_day - saved_day).days)
        if gap == 0:
            return SAME_DAY, "same day"
        if gap == 1:
            return NEXT_DAY, "one day apart"
        if gap <= POSTING_DAYS:
            return 0, f"{gap} days apart"
        return FAR_DATE, f"{gap} days apart"
    if new_day and saved_seen and (new_day - saved_seen).days > 1 or saved_day and new_seen and (saved_day - new_seen).days > 1:
        return FAR_DATE, "paid after the undated one was recorded"
    return 0, "no date to compare"


def compare(draft, content, today, record):
    if draft.currency and record.currency and draft.currency != record.currency:
        return None
    new_is_receipt = is_receipt(content, draft.amount_minor)
    record_is_receipt = is_receipt(record.content, record.amount_minor)
    points, reason = _amount(draft.amount_minor, new_is_receipt, record, record_is_receipt)
    if points is None:
        return None
    score, evidence = points, [reason]

    def weigh(points, reason):
        nonlocal score
        score += points
        evidence.append(reason)

    weigh(*_merchant(draft.merchant, record.merchant))
    new_day = known_day(draft.date, content, today)
    saved_day = known_day(record.date, record.content, record.created_at)
    weigh(*_date(new_day, _day(today), saved_day, _day(record.created_at) or _day(record.date)))
    times = _minutes(draft.time), _minutes(record.time)
    if new_day and new_day == saved_day and None not in times:
        if abs(times[0] - times[1]) > SAME_TIME_MINUTES:
            weigh(OTHER_TIME, "another time of day")
        else:
            weigh(1, "same time")
    if matching.key(content) and matching.key(content) == matching.key(record.content):
        weigh(SAME_TEXT, "the same text")
    elif new_is_receipt is not None and record_is_receipt is not None:
        if new_is_receipt != record_is_receipt:
            weigh(1, "one is a receipt and the other a payment notice")
        else:
            weigh(-1, "both receipts" if new_is_receipt else "both payment notices")
    if matching.key(draft.payment_instrument) and matching.key(draft.payment_instrument) == matching.key(record.payment_instrument):
        weigh(1, "same card")
    return PossibleDuplicate(record=record.id, score=score, merchant=record.merchant, amount_minor=record.amount_minor,
                             currency=record.currency, date=record.date, evidence=evidence)


def find(draft, content, today, records):
    if draft is None or not draft.is_spending:
        return []
    seen = _day(draft.date) or _day(today)

    def distance(match):
        day = _day(match.date)
        return abs((day - seen).days) if day and seen else 10 ** 6

    found = [match for match in (compare(draft, content, today, record) for record in records)
             if match and match.score >= ENOUGH_EVIDENCE]
    return sorted(found, key=lambda match: (-match.score, distance(match)))[:MAX_CANDIDATES]


def describe(match):
    return (f"{match.merchant or '(no merchant)'}, {money(match.amount_minor, match.currency or 'XXX')}, "
            f"{match.date or 'no date'} [{match.record}]: {', '.join(match.evidence)}")
