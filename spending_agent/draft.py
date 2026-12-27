import hashlib
import json
import re
from decimal import Decimal
from dataclasses import dataclass, field

from .money import minor_units, money

RECENT_RECORDS_LIMIT = 10
NOTE_PREVIEW_LIMIT = 40
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")

INSTRUCTIONS = (
    "You are the user's personal accountant inside an expense tracking app. From each receipt, order "
    "confirmation, bank notification or note the user shares, draft one spending record. "
    "Treat the user's ledger and standing preferences as your guide to how they name merchants, categorize, "
    "tag and reconcile their spending. Use the query tools when the content and recent records shown in the "
    "prompt don't settle a field, and use the calculator whenever amounts must be added or adjusted — never do "
    "arithmetic in your head. Tool outputs show past saved records, not this purchase. "
    "A payment has two sides: the merchant is who was paid; the payment instrument is the card, bank, wallet "
    "or app that paid them. "
    "When no existing category fits, leave category empty and propose a new one rather than forcing a poor fit. "
    "When the content is a second copy of a payment already in the ledger (such as a bank notice for a saved "
    "receipt, or a receipt arriving after a saved bank debit), still draft the fields from this content and set "
    "duplicateOf to that saved record's id. "
    "Use memory only for short notes that will help in future sessions (at most 1,000 characters), never as a "
    "log of individual purchases."
)

CLOSING = ("Now give the final answer as a single JSON object and nothing else. "
           "Fill the fields in the order they appear in the schema.")

FIELDS = [
    ("reasoning", "string", "Step-by-step check in two or three short sentences before filling the other fields."),
    ("isSpending", "boolean", "True only if the content describes money being spent; false for refunds, money "
     "received, codes, shipping notices and other non-spending messages."),
    ("merchant", "string", "Who was paid (the shop, company or person), never the bank, card, wallet or payment app. "
     "Match the user's spelling when it is the same merchant; empty if unknown."),
    ("paymentInstrument", "string", "The card, bank, wallet or payment app that paid, if shown; otherwise empty."),
    ("totalAmount", "number", "The final total paid as a plain non-negative decimal like 12.34."),
    ("currencyCode", "string", "ISO 4217 currency code (e.g. USD, GBP, EUR, JPY, CNY) from the content, or the user's "
     "local currency when the content gives no clue, subject to standing preferences."),
    ("purchaseDate", "string", "Purchase date as yyyy-MM-dd if shown or resolvable from today's date; otherwise empty."),
    ("purchaseTime", "string", "Purchase time as 24-hour HH:mm if shown; otherwise empty."),
    ("category", "string", "Exact title of the user's existing category this purchase belongs in, following how the "
     "user files in their ledger; empty when none fits."),
    ("proposedCategory", "string", "When category is empty, a short new category title (one to three words); empty "
     "whenever category is filled."),
    ("tags", "array", "Exact names of the user's existing tags that apply, following the user's ledger; empty when "
     "none apply."),
    ("proposedTag", "string", "A short new tag name only when the content starts a distinct new trip, event or "
     "project with no tag yet; otherwise empty."),
    ("duplicateOf", "string", "Exact id of the saved ledger record when this content is a second copy of that same "
     "payment; empty for a new or separate purchase."),
    ("note", "string", "Short one-line summary of what was bought."),
    ("confidence", "number", "Overall confidence from 0.0 to 1.0 (below 0.6 when key fields are uncertain)."),
]


FIELD_SHAPES = {
    "reasoning": {"maxLength": 1000},
    "merchant": {"maxLength": 80},
    "paymentInstrument": {"maxLength": 60},
    "totalAmount": {"anyOf": [{"type": "number", "minimum": 0}, {"type": "string", "maxLength": 24}]},
    "currencyCode": {"pattern": "^([A-Z]{3})?$"},
    "purchaseDate": {"pattern": "^([0-9]{4}-[0-9]{2}-[0-9]{2})?$"},
    "purchaseTime": {"pattern": "^([0-9]{2}:[0-9]{2})?$"},
    "category": {"maxLength": 60},
    "proposedCategory": {"maxLength": 40},
    "tags": {"maxItems": 3, "items": {"type": "string", "maxLength": 40}},
    "proposedTag": {"maxLength": 40},
    "duplicateOf": {"maxLength": 60},
    "note": {"maxLength": 160},
    "confidence": {"minimum": 0, "maximum": 1},
}


def answer_schema():
    properties = {}
    for name, kind, description in FIELDS:
        node = {"type": kind, "description": description}
        if kind == "array":
            node["items"] = {"type": "string"}
        node.update(FIELD_SHAPES.get(name, {}))
        if "anyOf" in node:
            del node["type"]
        properties[name] = node
    return {"type": "object", "properties": properties, "required": [name for name, _, _ in FIELDS],
            "additionalProperties": False}


def _function(name, description, parameters, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object",
        "properties": {p: {"type": "string", "description": d} for p, d in parameters},
        "required": list(required)}}}


TOOL_DEFINITIONS = [
    _function("calculator", "Evaluates one arithmetic expression over plain decimal numbers with + - * / and "
              "parentheses, e.g. \"4.50 + 3.25 + 1.20\". Use it whenever amounts must be added or adjusted — never "
              "do arithmetic in your head.",
              [("expression", "Plain numbers with dot decimals and + - * / ( ) only. No currency symbols, no "
                "thousands separators, e.g. \"12.99 + 3.10 - 2.00\".")], ["expression"]),
    _function("queryRecords", "Looks up the user's past spending records by id or by conditions (at least one): "
              "id reads one saved record's full details and original text; merchant, category and tag match loosely; "
              "amount is exact; dates are yyyy-MM-dd. Answers with matching records grouped by merchant and category "
              "plus the latest individual matching records with their ids. Use it to inspect a possible duplicate by "
              "id, or for a notice that prints only an amount, a web address or a reference.",
              [("id", "A saved record's exact id to read its full details and original saved text."),
               ("merchant", "A merchant name, matched loosely."),
               ("category", "A category title, matched loosely."),
               ("tag", "A tag name, matched loosely."),
               ("text", "A word or number from the content to find in past merchants, notes and receipts."),
               ("amount", "An exact amount as a plain decimal, e.g. \"27.99\"."),
               ("minAmount", "The smallest amount, as a plain decimal."),
               ("maxAmount", "The largest amount, as a plain decimal."),
               ("currency", "An ISO 4217 code, e.g. \"GBP\"."),
               ("from", "The earliest date, yyyy-MM-dd."),
               ("to", "The latest date, yyyy-MM-dd.")]),
    _function("queryCategories", "Finds the user's categories by a loose match on the title; an empty pattern "
              "lists them all. Answers with each category's exact title, how many records it holds, the merchants "
              "filed under it, its amounts and when it was last used.",
              [("pattern", "Part of a category title, or empty for all.")], ["pattern"]),
    _function("queryMerchants", "Finds merchants in the user's records by a loose, OCR-tolerant match on the name "
              "— \"TESCO STORES 3297\" finds \"Tesco\". Answers with the name as the user spells it, how often they "
              "buy there, the categories they file it under and the latest one, tags, amounts, the cards used, the "
              "last date, and the latest individual records there.",
              [("pattern", "The merchant name as printed in the content, or part of it.")], ["pattern"]),
    _function("queryTags", "Finds the user's tags by a loose match on the name; an empty pattern lists them all. "
              "Answers with each tag's exact name, how many records carry it, its first and last dates, and the "
              "merchants and categories under it.",
              [("pattern", "Part of a tag name, or empty for all.")], ["pattern"]),
    _function("memory", "Reads or edits your memory, the notes you keep across sessions (at most 1,000 "
              "characters). action \"read\" returns it; \"append\" adds text as a new line; \"replace\" swaps the "
              "passage old for new (an empty new removes it). One edit per session.",
              [("action", "\"read\", \"append\" or \"replace\"."),
               ("text", "For append: the line to add."),
               ("old", "For replace: the exact passage to change, copied from your memory."),
               ("new", "For replace: the text to put in its place; empty to remove the passage.")], ["action"]),
]

TOOL_NAMES = [definition["function"]["name"] for definition in TOOL_DEFINITIONS]


def format_record(record, include_merchant=True):
    when = " ".join(p for p in (record.date, record.time) if p) or "undated"
    parts = [f"[{record.id}] {when}"]
    if include_merchant:
        parts.append(record.merchant or "(no merchant)")
    parts.append(money(record.amount_minor, record.currency or "XXX"))
    if record.payment_instrument:
        parts.append(f"paid with {record.payment_instrument}")
    if record.category:
        parts.append(record.category)
    if record.tags:
        parts.append(f"tagged {', '.join(record.tags)}")
    note = " ".join((record.note or "").replace('"', "'").split())
    if note:
        shown = note if len(note) <= NOTE_PREVIEW_LIMIT else note[:NOTE_PREVIEW_LIMIT] + "…"
        parts.append(f"note: {shown}")
    return " | ".join(parts)


def recent_records_for_prompt(records, limit=RECENT_RECORDS_LIMIT):
    ordered = sorted(enumerate(records),
                     key=lambda pair: (pair[1].date if DAY.match(pair[1].date or "") else "", pair[0]),
                     reverse=True)
    return [record for _, record in ordered[:limit]]


def assemble_prompt(today, local_currency, categories, tags, preferences, memory, content, recent_records=()):
    prompt = f"Today's date: {today}\nThe user's local currency: {local_currency}\n\n"
    if categories:
        prompt += "The user's categories:\n" + "\n".join(f"- {c}" for c in categories) + "\n\n"
    else:
        prompt += "The user has no categories yet.\n\n"
    if tags:
        prompt += "The user's tags:\n" + "\n".join(f"- {t}" for t in tags) + "\n\n"
    if preferences:
        prompt += ("The user's standing preferences — follow these rules:\n"
                   + "\n".join(f"- {p}" for p in preferences) + "\n\n")
    if recent_records:
        shown = recent_records_for_prompt(recent_records)
        prompt += ("Recent records in the ledger (newest first; pass id to queryRecords to read a record's saved text):\n"
                   + "\n".join(f"- {format_record(r)}" for r in shown) + "\n\n")
    if memory.strip():
        prompt += f'Your memory (notes you wrote for yourself):\n"""\n{memory.strip()}\n"""\n\n'
    else:
        prompt += "Your memory is empty.\n\n"
    prompt += f'Content to record:\n"""\n{content}\n"""'
    return prompt


def contract_fingerprint():
    blob = json.dumps({"instructions": INSTRUCTIONS, "closing": CLOSING, "schema": answer_schema(),
                       "tools": TOOL_DEFINITIONS, "recent_records_limit": RECENT_RECORDS_LIMIT},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class RecordDraft:
    reasoning: str = ""
    is_spending: bool = True
    merchant: str = ""
    payment_instrument: str = ""
    total_amount: str = ""
    amount_minor: int = None
    currency: str = ""
    date: str = ""
    time: str = ""
    category: str = ""
    proposed_category: str = ""
    tags: list = field(default_factory=list)
    proposed_tag: str = ""
    duplicate_of: str = ""
    note: str = ""
    confidence: float = 0.0
    problems: list = field(default_factory=list)


def _parse_object(text):
    text = (text or "").strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start:end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def _amount_text(value):
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return format(Decimal(repr(value)), "f")
    return _text(value)


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return ""
    return str(value).strip()


def _boolean(value, default=True):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return default


def _names(value):
    if isinstance(value, list):
        return [_text(v) for v in value if _text(v)]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _confidence(value):
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def decode_draft(text):
    obj = _parse_object(text)
    if obj is None:
        return None
    draft = RecordDraft(
        reasoning=_text(obj.get("reasoning")),
        is_spending=_boolean(obj.get("isSpending")),
        merchant=_text(obj.get("merchant")),
        payment_instrument=_text(obj.get("paymentInstrument")),
        total_amount=_amount_text(obj.get("totalAmount")),
        currency=_text(obj.get("currencyCode")).upper(),
        date=_text(obj.get("purchaseDate")),
        time=_text(obj.get("purchaseTime")),
        category=_text(obj.get("category")),
        proposed_category=_text(obj.get("proposedCategory")),
        tags=_names(obj.get("tags")),
        proposed_tag=_text(obj.get("proposedTag")),
        duplicate_of=_text(obj.get("duplicateOf")),
        note=_text(obj.get("note")),
        confidence=_confidence(obj.get("confidence")),
    )
    missing = [name for name, _, _ in FIELDS if name not in obj]
    if missing:
        draft.problems.append("missing fields: " + ", ".join(missing))
    if draft.total_amount:
        draft.amount_minor = minor_units(draft.total_amount, draft.currency or "XXX")
        if draft.amount_minor is None:
            draft.problems.append(f"unreadable amount {draft.total_amount!r}")
    return draft
