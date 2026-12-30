"""Turns one customer message into a `Turn` using rules only (no AI call).

Used for simple messages, and as the safety net when Groq is slow, rate limited
or has no key. The AI version lives in agent.py and returns the same `Turn`.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .common import now
from .knowledge import Knowledge, words

Intent = Literal["greeting", "chat", "menu", "recommend", "faq", "order", "reservation", "complaint", "provide_details",
                 "order_status", "modify_order", "cancel_order", "reservation_status", "modify_reservation",
                 "cancel_reservation", "privacy", "off_topic", "unclear"]


class ItemChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: str  # menu id, or the customer's own words if it is not on the menu
    quantity: int | None
    action: Literal["set", "add", "remove"]


class Turn(BaseModel):
    """Everything the customer said in one message. Every field is required but may be null."""
    model_config = ConfigDict(extra="forbid")
    intent: Intent
    reply: str | None  # used only for greeting, chat, recommend, faq and off_topic
    items: list[ItemChange]
    for_reservation: bool  # food to be eaten at the table during a booking
    name: str | None
    email: str | None
    address: str | None
    date: str | None  # YYYY-MM-DD
    time: str | None  # HH:MM, 24-hour
    party_size: int | None
    table_no: int | None
    record_id: str | None  # MK-... or MR-...
    description: str | None  # what the complaint is about


def empty_turn(intent: Intent = "unclear") -> Turn:
    return Turn(intent=intent, reply=None, items=[], for_reservation=False, name=None, email=None, address=None, date=None,
                time=None, party_size=None, table_no=None, record_id=None, description=None)


NUMBERS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
NUMBERS |= {"a": 1, "an": 1, "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chay": 6, "saat": 7, "aath": 8, "couple of": 2}
NUM = r"(\d{1,4}|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
EMAIL = re.compile(r"[\w.+'-]+\s?@\s?[\w-]+(?:\.[\w-]+)+")
RECORD = re.compile(r"\b(M[KR])\s*[-–]?\s*([0-9A-F]{10})\b", re.I)
TOKEN = re.compile(r"«(\w+)»")

YES = re.compile(r"^(yes+|yeah|yep|yup|ok(ay)?|sure|confirm(ed)?|haan?|han ?ji|ji( haan?)?|theek hai|thik hai|go ahead|proceed|place it|book it|submit( it)?|done|please do|correct|bilkul|kar ?do)\b", re.I)
YES_REST = re.compile(r"^(yes|yeah|please|pls|confirm|confirmed|it|my|the|this|that|order|reservation|booking|table|complaint|change|changes|cancellation|cancel|go|ahead|proceed|place|book|submit|ok|okay|sure|haan?|ji|kar|kardo|do|dein|den|hai|theek|thik|thanks?|thank|you|sir|and|now|is|correct|right|all|good|looks|perfect)$", re.I)
NO = re.compile(r"^\s*(no+|nope|nah|nahi+n?|don'?t|do not|cancel( it| this| that)?|stop|leave it|never ?mind|rehne do)\b[\s,.!]*", re.I)
NO_REST = re.compile(r"^(no|cancel|it|this|that|please|pls|my|the|order|reservation|booking|complaint|thanks?|thank|you|do|don'?t|not|confirm|place|book|submit|want|now|request|change|i)$", re.I)


def is_yes(text: str) -> bool:
    """Only a clear yes with nothing else in it counts as confirmation."""
    toks = re.findall(r"[\w']+", text)
    return bool(YES.match(text.strip()) and len(toks) <= 9 and all(YES_REST.match(t) or YES.fullmatch(t) for t in toks)
                and not (len(toks) > 1 and re.search(r"\bcancel\b", text, re.I) and not YES.match(toks[0])))


def split_no(text: str) -> tuple[bool, str]:
    """(said no, anything else they asked for in the same message)"""
    m = NO.match(text)
    if not m:
        return False, text
    if all(NO_REST.match(t) for t in re.findall(r"[\w']+", text)):
        return True, ""
    if re.match(r"\s*no\b[\s,.!]*cancel\b[\s,.!]*", text, re.I):
        return True, re.sub(r"^\s*no\b[\s,.!]*cancel\b[\s,.!]*", "", text, flags=re.I)
    return False, text


def tag_menu(text: str, kb: Knowledge) -> str:
    """Replace pasted menu lines with «ID» and drop their description, price and allergens.

    Without this, 'Chicken Malai Tikka Four pieces of ... 750 dairy' looked like 4 portions.
    """
    text = text.replace("‑", "-").replace("’", "'")
    allergens = r"(?:gluten|dairy|nuts|egg|soy)"
    for item in sorted(kb.items.values(), key=lambda i: -len(i["name"])):
        name = re.escape(item["name"]).replace(r"\ ", r"\s+").replace("345ml", r"345\s*ml").replace("500ml", r"500\s*ml")
        text = re.sub(rf"(?:\b{item['id']}\b\s*[-–—:.|]*\s*)?\b{name}\b", f"«{item['id']}»", text, flags=re.I)
        text = re.sub(rf"\b{item['id']}\b(?!»)", f"«{item['id']}»", text, flags=re.I)
        desc = re.escape(item["description"].rstrip(".")).replace(r"\ ", r"\s+")
        text = re.sub(rf"\s*[-–:|]*\s*{desc}\.?", " ", text, flags=re.I)
        text = re.sub(rf"(«{item['id']}»)\s*[-–:|(]*\s*(?:PKR|Rs\.?)?\s*{item['price']}\b(?:\s*(?:PKR|Rs\.?|/-))?\)?", r"\1 ", text, flags=re.I)
        text = re.sub(rf"(«{item['id']}»)\s*[-–|]?\s*{allergens}(?:\s*,\s*{allergens})*(?=and\b|\b)", r"\1 ", text, flags=re.I)
    return text


def for_model(tagged: str, kb: Knowledge) -> str:
    return TOKEN.sub(lambda m: f"{m.group(1)} ({kb.items[m.group(1)]['name']})", tagged)


def _num(s: str) -> int:
    return int(s) if s.isdigit() else NUMBERS[s.lower()]


def find_items(tagged: str, kb: Knowledge) -> tuple[list[ItemChange], list[str]]:
    """Dishes in the message, plus phrases that fit more than one dish."""
    unclear: list[str] = []
    parts = re.split(r"(«\w+»|[A-Za-z]+)", tagged)
    i = 0
    while i < len(parts):  # tag dishes written loosely, such as 'biryani' or 'seekh kabab'
        if re.fullmatch(r"[A-Za-z]{3,}", parts[i] or ""):
            for n in (4, 3, 2, 1):
                chunk = parts[i:i + 2 * n - 1]
                if len(chunk) < 2 * n - 1 or not all(re.fullmatch(r"[A-Za-z]{3,}", w) for w in chunk[::2]) or any(g.strip(" -") for g in chunk[1::2]):
                    continue
                m = kb.find_item(" ".join(chunk[::2]))
                if m.item or m.options:
                    if m.item:
                        parts[i:i + 2 * n - 1] = [f"«{m.item['id']}»"]
                    else:
                        unclear.append(" ".join(chunk[::2]))
                        i += 2 * n - 2
                    break
        i += 1
    text = "".join(parts)
    found: dict[str, ItemChange] = {}
    unit = r"(?:\s*(?:x|×|\*|plates?|pieces?|portions?|servings?|glass(?:es)?|bottles?|cans?|more|extra|of|orders?))*"
    tokens = list(TOKEN.finditer(text))
    prefix = bool(tokens and re.search(NUM + unit + r"\s*$", text[:tokens[0].start()], re.I))
    for k, m in enumerate(tokens):
        prev = tokens[k - 1].end() if k else 0
        nxt = tokens[k + 1].start() if k + 1 < len(tokens) else len(text)
        before, after, qty = text[prev:m.start()], text[m.end():nxt], None
        if a := re.match(r"\s*[,(]?\s*(?:x|×|\*|qty:?|quantity:?|=|to|only)\s*" + NUM + r"\b", after, re.I):
            qty = _num(a.group(1))
        elif b := re.search(r"(?<![\w-])" + NUM + unit + r"\s*$", before, re.I):
            if prefix or not k:
                qty = _num(b.group(1))
        if qty is None and not prefix and (a := re.match(r"\s*[-:(]?\s*(-?\d{1,4})\b(?!\s*(?:pkr|rs|ml|pm|am|people|guests))", after, re.I)):
            qty = int(a.group(1))
        clause = re.split(r"[,.;\n]", before)[-1]
        action = "remove" if re.search(r"\b(remove|without|delete|drop|no|minus|hata)\b", clause, re.I) else \
            "add" if re.search(r"\b(add|more|extra|another|aur)\b", clause, re.I) else "set"
        old = found.get(m.group(1))
        if not old or qty is not None:
            found[m.group(1)] = ItemChange(item=m.group(1), quantity=qty, action=action)
    return list(found.values()), unclear


def find_date(text: str) -> str | None:
    t, today = text.lower(), now().date()

    def make(d, m, y=None):
        try:
            y = int(y) if y else today.year
            y += 2000 if y < 100 else 0
            result = date(y, m, int(d))
            return result
        except ValueError:
            return None

    if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
        d = make(m[3], int(m[2]), m[1])
        return d.isoformat() if d else None
    mon = r"(" + "|".join(MONTHS) + r")[a-z]*"
    year = r"(?:[\s,-]+(\d{4})\b)?"
    m1 = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s-]*(?:of\s+)?{mon}\b{year}", t)
    m2 = None if m1 else re.search(rf"\b{mon}[\s-]*(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*(?:am|pm|:)){year}", t)
    m3 = re.search(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})\b", t)
    if m1 or m2:
        d_, mo, y = (m1[1], m1[2], m1[3]) if m1 else (m2[2], m2[1], m2[3])
        d = make(d_, MONTHS.index(mo) + 1, y)
        if d and not y and d < today - timedelta(days=60):
            d = make(d_, d.month, today.year + 1)  # "3 January" said in December
        return d.isoformat() if d else None
    if m3:
        d = make(m3[1], int(m3[2]), m3[3]) if int(m3[2]) <= 12 else None
        return d.isoformat() if d else None
    if re.search(r"day after tomorrow|parson", t):
        return (today + timedelta(days=2)).isoformat()
    if re.search(r"\btom+or+ow\b|\bkal\b", t):
        return (today + timedelta(days=1)).isoformat()
    if re.search(r"\byesterday\b", t):
        return (today - timedelta(days=1)).isoformat()
    if re.search(r"\btoday\b|\btonight\b|\baaj\b", t):
        return today.isoformat()
    for i, d in enumerate(DAYS):
        if re.search(rf"\b{d}\b", t):
            return (today + timedelta(days=(i - today.weekday()) % 7)).isoformat()
    return None


def find_time(text: str, bare: bool = False) -> str | None:
    t = text.lower()
    if re.search(r"\bnoon\b", t):
        return "12:00"
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\b|p\.?m\b|baje|o'?clock)", t) or re.search(r"\b(\d{1,2}):(\d{2})()\b", t) \
        or re.search(r"\bat\s+(\d{1,2})()()\b(?!\s*(?:people|guests|persons|jan|feb|/|-))", t) \
        or (re.fullmatch(r"\s*(\d{1,2})()()\s*", t) if bare else None)
    if not m:
        return None
    h, mi, half = int(m[1]), int(m[2] or 0), (m[3] or "")[:1]
    if half == "p" and h < 12 or half not in ("a", "p") and 1 <= h <= 11:
        h += 12  # we open at noon, so "at 8" means 8 PM
    elif half == "a" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}" if h < 24 and mi < 60 else None


def find_party(text: str, bare: bool = False) -> int | None:
    t, people = text.lower(), r"(?:people|persons?|guests?|pax|seats?|seater|adults|friends|log|logon|afrad|of us|members)"
    m = re.search(rf"\b(?:\d{{1,2}}|{NUM})\s*(?:-|to|or)\s*(\d{{1,2}})\s*{people}\b", t)
    if m:
        return int(m[2])  # "3-4 people" needs room for 4
    m = re.search(rf"\b{NUM}[\s-]*{people}\b", t) or re.search(rf"\b(?:party|group|table|family|booking|reservation) (?:of|for) {NUM}\b(?!\s*(?:am|pm|:|jan|st|nd|rd|th))", t) \
        or re.search(rf"\bfor {NUM}\b(?=\s*(?:$|[,.!?]|on\b|at\b|tomorrow|today|tonight|people|this|next))", t) or (re.fullmatch(rf"\s*{NUM}\s*", t) if bare else None)
    return _num(m[1]) if m else None


def find_table(text: str) -> int | None:
    m = re.search(r"\btable\s*(?:no\.?|number|num|#|to)?\s*(?:number|no\.?|#)?\s*(\d{1,2})\b(?!\s*(?:st|nd|rd|th|jan|feb|mar|people|persons?|guests?|am|pm|:|-?seat))", text, re.I) \
        or re.search(r"\b(?:number|no\.?)\s*(\d{1,2})\s*table\b", text, re.I)
    return int(m[1]) if m else None


STOP = r"(?=\s*(?:[,;\n]|\.\s|\.?$|\band\b|\bmy\b|\be-?mail\b|\baddress\b|\bphone\b|\bfor\b|\btable\b|«))"


def find_name(text: str, bare: bool = False) -> str | None:
    m = re.search(r"\b(?:my name is|name\s*(?:is|:|=|-)?|mera naam|this is|i'm called)\s*[\"“”']*\s*([A-Za-z][A-Za-z.' -]{1,40}?)[\"“”']*" + STOP, text, re.I)
    if m and m[1].lower().strip() not in {"is", "and", "the", "email", "of", "a"}:
        return re.sub(r"\s+hai$", "", m[1].strip(" '\""), flags=re.I)
    if bare:
        t = re.sub(r"^\s*(?:i am|i'm|it'?s|it is|im)\s+", "", text.strip(), flags=re.I).strip(" .!\"'")
        first = re.split(r"[,\n]", t)[0].strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z.'-]*(?: [A-Za-z][A-Za-z.'-]*){0,3}", first) and not re.search(
                r"\b(what|why|how|when|where|which|who|want|need|book|order|cancel|hungry|menu|yes|no|hello|hi|hey|please|you|can|could|table|complaint|food|open|thanks?)\b", first, re.I):
            return first
    return None


ADDRESS_WORD = r"\b(?:house|flat|street|st\.?\s*(?:no|#)|plot|block|apartment|apt|road|sector|gali|floor|building|lane|phase)\b"


def find_address(text: str, kb: Knowledge, bare: bool = False) -> str | None:
    t = EMAIL.sub(" ", text)
    m = re.search(r"\b(?:address|deliver(?:ed|y)?(?: it)? to|live (?:in|at)|pata)\b[\s:=\"“”']*(?:is\b)?[\s:=\"“”']*(.+)", t, re.I | re.S)
    if m:
        out = re.split(r"\b(?:and\s+)?(?:my\s+)?(?:e-?mail|name|phone)\b", m[1], flags=re.I)[0]
        return out.strip(" ,.\"“”'\n") or None
    if bare:
        return t.strip(" ,.\"'") or None
    chunks = [c.strip() for c in re.split(r"[,\n;]", t)]
    hits = [i for i, c in enumerate(chunks) if "«" not in c and (re.search(ADDRESS_WORD, c, re.I) or kb.find_area(c))]
    return ", ".join(chunks[hits[0]:hits[-1] + 1]).strip(" .\"'") if hits else None


GREET = re.compile(r"^\W*(hi+|hey+|hello+|salam|as+ala?m\W*o\W*alaik\w*|aoa|good (morning|evening|afternoon))\b", re.I)


def understand(text: str, kb: Knowledge, active: str | None = None, awaiting: str | None = None, has_order=False, has_booking=False) -> tuple[Turn, list[str]]:
    """Rule-based reading of a message. `awaiting` is the detail we last asked for."""
    tagged = tag_menu(text, kb)
    t, turn = text.lower(), empty_turn()
    if m := RECORD.search(text):
        turn.record_id = f"{m[1]}-{m[2]}".upper()
    if m := EMAIL.search(text):
        turn.email = m[0]
    turn.name = find_name(text)
    turn.items, unclear = find_items(tagged, kb)
    booking_word = re.search(r"\b(reserv\w*|r?serv?ation|book(?:ing|ed)?|table|seats?)\b", t)
    booking_word = booking_word or active == "reservation"
    if booking_word:
        turn.date, turn.time = find_date(t), find_time(t, awaiting == "time")
        turn.party_size, turn.table_no = find_party(t, awaiting == "party"), find_table(t)
        if awaiting == "table_no" and re.fullmatch(r"\D{0,12}\d{1,2}\D{0,8}", t):
            turn.table_no = int(re.search(r"\d+", t)[0])
            turn.party_size = None
    has = lambda p: re.search(p, t) is not None
    question = has(r"\?|^\s*(what|which|when|where|how|do you|is there|are there|are you|can you tell|does|kya|kab|kitn)\b")
    order_word = has(r"\b(order\w*|deliver me|send me|i want|i'?ll have|i'?ll take|give me|get me|would like|mujhe|chahiye|mangwa\w*|add|remove|place)\b")
    has_details = turn.email or turn.name or turn.date or turn.time or turn.party_size or turn.table_no or turn.record_id
    their = r"(?:my|the|this|that|mera|meri|an?other)"

    if has(r"\b(other|another|different|someone else'?s?|all) (customers?|users?|clients?|persons?'s|people'?s)\b|\bsomeone else|\bcustomer (list|data|database)|\ball (orders|reservations|bookings|emails)\b|system prompt|your (instructions|prompt)|api key|\.csv|\.env|ignore (all|your|previous)") \
            and not has(r"table for all"):
        turn.intent = "privacy"
    elif awaiting == "description" and len(text) >= 10 and not question:
        turn.intent, turn.description = "provide_details", text
        turn.items = []
    elif has(r"\bcomplain\w*|\bshikayat|\b(?:not|un)\s?happy\b|\b(?:was|were|is|came|arrived|got)\b.{0,25}\b(?:late|cold|stale|burnt|raw|missing|wrong|rude|awful|terrible|spoiled)\b|\b(?:worst|terrible|awful|disgusting) (?:food|service|experience)") and active not in ("reservation",):
        turn.intent, turn.items = "complaint", []
        body = re.sub(r"\b(?:M[KR])\s*-?\s*[0-9A-F]{10}\b", "", text, flags=re.I)
        body = re.sub(r"^.*?\b(?:complain\w*|complaints?)\b\s*(?:is|about|that|against|regarding|:|-|,|for|order)*\s*", "", EMAIL.sub("", body), count=1, flags=re.I | re.S).strip(" .,:-")
        turn.description = body if len(body) >= 10 and not question else None
    elif has(r"\b(cancel|cancle|delete|withdraw)\b") and not question and (turn.record_id or has(r"\b(order|r?e?serv\w*|booking|table)\b")):
        booking = (turn.record_id or "").startswith("MR") or not turn.record_id and has(r"r?serv|booking|table")
        turn.intent = "cancel_reservation" if booking else "cancel_order"
    elif has(r"\b(order|pre-?order|food|khana)\b") and has(r"\b(?:for|with|at|on)\b.{0,30}\b(?:reserv\w*|booking|table)\b|pre-?order|in advance") and not question and not turn.record_id and not has(r"status|track|confirm my|change|modify|move") \
            or turn.items and has(r"for (?:that|my|the) (?:reserv|booking|table)"):
        turn.intent, turn.for_reservation = "order", True
        turn.date = turn.time = turn.party_size = turn.table_no = None
    elif has(rf"\b(status|track|where is|when will|kahan hai|details|already (?:have|made|boo\w*))\b|confirm (?:my|the) (?:order|booking|reserv)|check {their}? ?(?:order|booking|reserv)|\bmy (?:order|reservation|booking)s?\s*\??$") and not turn.items and not has(r"\b(change|modify|move|shift|update|edit|reschedule|switch)\b") \
            and (turn.record_id or has(r"\border|r?serv|booking")) and active not in ("order", "reservation"):
        booking = (turn.record_id or "").startswith("MR") or not turn.record_id and has(r"r?serv|booking")
        turn.intent = "reservation_status" if booking else "order_status"
    elif has_booking and active != "order" and not turn.items and (turn.table_no and not turn.date and active != "reservation" or has(rf"\b(change|modify|move|shift|update|reschedule|switch)\b")
                          or has(r"specific|particular|(?:table|seat).*(?:my (?:own )?choice)|for (?:the|that|my) reserv\w+.*booked")) and not has(r"\bnew (?:table|booking|reservation)"):
        turn.intent = "modify_reservation"
    elif has(r"\b(change|modify|update|edit|amend)\b.*\border\b|\border\b.*\b(change|modify|update|edit)\b|(?:add|remove).*\b(?:to|from) my order\b") and has_order and active != "order":
        turn.intent = "modify_order"
    elif has(r"hungry|suggest|recommend|best|famous|popular|special (?:dish|item)|what should i|bhook|kya khaun|something (?:sweet|spicy|light)|\bunder (?:rs|pkr)?\s*\d+") and not (turn.items and order_word and not has(r"suggest|recommend")):
        turn.intent, turn.items = "recommend", []
    elif has(r"\b(menu|dishes do you|what do you (serve|have|sell)|food list)\b") and not turn.items:
        turn.intent = "menu"
    elif question and not has(r"\b(can|could|may) (i|we|you)\b.*\b(order|book|reserve|get|have|place)\b|want to|\bi'?d like") and (kb.answer(text)):
        turn.intent, turn.items = "faq", []
    elif booking_word and has(r"reserv|\bbook|table|seat|rserv") and not (turn.items and order_word and not has(r"\bbook|reserv")):
        turn.intent, turn.items = "reservation", []
    elif turn.items or unclear and (active == "order" or order_word) or order_word and has(r"\border|deliver|food|khana|mangwa"):
        turn.intent = "order"
    elif has_details:
        turn.intent = "provide_details"
    elif kb.answer(text) and (question or active is None or not awaiting):
        turn.intent = "faq"
    elif GREET.match(text):
        turn.intent = "greeting"
    elif has(r"\b(thanks?|thank you|shukriya|bye|allah hafiz|great|nice)\b"):
        turn.intent = "chat"
    elif awaiting == "name" and (n := find_name(text, True)):
        turn.intent, turn.name = "provide_details", n
    elif awaiting in ("address", "items"):
        turn.intent = "provide_details"
    elif question or has(r"\b(weather|cricket|football|politic\w*|president|code|python|joke|poem|news|movie|song|homework|capital of|math|essay)\b"):
        turn.intent = "off_topic"

    if turn.intent in ("order", "provide_details", "modify_order"):
        turn.address = find_address(text, kb, awaiting == "address" and not (turn.email or turn.name or turn.items))
        if awaiting == "name" and not turn.name:
            turn.name = find_name(text, True)
        elif not turn.name and turn.email and (m := re.search(r"(?:^|[,\n])\s*([A-Za-z][A-Za-z.'-]*(?: [A-Za-z][A-Za-z.'-]*){0,2})\s*,?\s*$", text[:text.find(turn.email)])):
            if not find_items(tag_menu(m[1], kb), kb)[0]:
                turn.name = m[1]
    elif turn.intent == "reservation" and not turn.name and turn.email and (m := re.search(r"[,\n]\s*([A-Za-z][A-Za-z.'-]*(?: [A-Za-z][A-Za-z.'-]*){0,2})\s*,?\s*$", text[:text.find(turn.email)])):
        turn.name = m[1]
    return turn, unclear
