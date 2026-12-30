"""Runs the conversation: keeps drafts, asks for what is missing, and saves only after a clear yes.

Message -> understand (AI, or rules as backup) -> Python services check it -> summary -> yes -> save.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .agent import ask_model, grounded
from .common import BusinessError, clean_email, clean_name, now
from .complaint_service import ComplaintService
from .knowledge import Knowledge, fmt_time, money, words
from .order_service import OrderService, linked_reservation, order_items
from .reservation_service import ReservationService, nice_date
from .understanding import ItemChange, Turn, for_model, is_yes, split_no, tag_menu, understand

MAX_FAILED_LOOKUPS = 5
WELCOME = ("Assalam-o-Alaikum, and welcome to Mehrbaan Kitchen! 👋 I can suggest a meal, take your order, book a table, "
           "check or change a booking, or record a complaint. What would you like?")
QUESTIONS = {
    "items": "What would you like to order, and how many of each?", "name": "What name should I use?",
    "email": "What is your email address?", "address": "What is your full delivery address, including the area?",
    "date": "Which date would you like?", "time": "What time would you like?", "party": "How many guests will there be?",
}


@dataclass
class State:
    profile: dict = field(default_factory=lambda: {"name": None, "email": None, "address": None, "area": None})
    order: dict = field(default_factory=dict)        # items, dine_in, reservation_id, amends
    booking: dict = field(default_factory=dict)      # date, time, party, table_no, modifies
    complaint: dict = field(default_factory=dict)    # order_id, description
    lookup: dict = field(default_factory=dict)       # action, record_id
    active: str | None = None                        # which of the four above is in progress
    awaiting: str | None = None                      # the detail we last asked for
    pending: str | None = None                       # action waiting for a yes
    known: dict = field(default_factory=dict)        # record id -> email, saved or verified in this chat
    history: list = field(default_factory=list)
    failed_lookups: int = 0


def new_order_state() -> State:
    return State()


class Assistant:
    def __init__(self, folder=None, model=None):
        self.kb = Knowledge()
        self.orders = OrderService(self.kb, folder)
        self.reservations = ReservationService(self.kb, folder)
        self.complaints = ComplaintService(self.kb, self.orders, self.reservations, folder)
        self.model = model

    # ------------------------------------------------------------------ entry
    def reply(self, message: str, s: State) -> str:
        message = message.strip()[:1500]
        if not message:
            return "Please type a message."
        try:
            answer = self._handle(message, s)
        except BusinessError as e:
            answer = str(e)
        s.history += [{"role": "customer", "content": message}, {"role": "assistant", "content": answer}]
        del s.history[:-12]
        return answer

    def _handle(self, message: str, s: State) -> str:
        if s.pending and is_yes(message):
            return self._commit(s)
        if not s.awaiting and is_yes(message):
            return "There's nothing waiting for a confirmation right now. What would you like to do?"
        said_no, rest = split_no(message)
        if said_no and (s.pending or s.active):
            text = self._drop(s)
            return text + ("\n\n" + self._handle(rest, s) if rest else " What else can I help you with?")
        turn, unclear = self._understand(message, s)
        notes = self._remember_customer(turn, s)
        answer = self._route(turn, unclear, message, s, notes)
        return "\n\n".join(x.strip() for x in notes + [answer] if x)

    def _understand(self, message: str, s: State) -> tuple[Turn, list[str]]:
        rules, unclear = understand(message, self.kb, "reservation" if s.active == "booking" else s.active, s.awaiting, bool(self._known(s, "MK")), bool(self._known(s, "MR")))
        short_answer = rules.intent == "provide_details" and s.awaiting and len(message) < 60 and s.awaiting != "items"
        if rules.intent in ("privacy", "menu") or rules.intent == "greeting" and len(message.split()) <= 3 or short_answer:
            return rules, unclear  # no AI call needed
        turn = ask_model(self.kb, for_model(tag_menu(message, self.kb), self.kb), self._context(s), s.history, self.model)
        if turn is None:
            return rules, unclear
        # Never trust a detail the customer did not type.
        low = message.lower()
        turn.email = rules.email
        turn.record_id = rules.record_id
        if turn.name and turn.name.lower() not in low:
            turn.name = rules.name
        if turn.address and not any(w in low for w in turn.address.lower().split()):
            turn.address = None
        if s.awaiting == "description" and turn.intent in ("complaint", "provide_details", "unclear", "chat"):
            turn.intent, turn.description = "complaint", turn.description or message
        return turn, []

    def _context(self, s: State) -> str:
        p = s.profile
        cart = ", ".join(f"{q} x {i}" for i, q in s.order.get("items", {}).items()) or "empty"
        return (f"STATE\nPreparing: {s.active or 'nothing'}. WAITING FOR: {s.pending and 'yes or no' or s.awaiting or 'nothing'}. Order being prepared: {cart}. "
                f"Booking being prepared: { {k: v for k, v in s.booking.items() if v} or 'none'}. "
                f"Saved in this chat: {', '.join(s.known) or 'nothing'}. Known: name={bool(p['name'])}, email={bool(p['email'])}, address={bool(p['address'])}.")

    def _remember_customer(self, t: Turn, s: State) -> list[str]:
        """Store name, email and address. Returns messages about anything invalid."""
        notes = []
        for key, check in (("name", clean_name), ("email", clean_email)):
            if value := getattr(t, key):
                try:
                    s.profile[key] = check(value)
                except BusinessError as e:
                    notes.append(str(e))
        if t.address:
            area, old = self.kb.find_area(t.address), s.profile["address"]
            only_area = area and len(t.address.split()) <= 2 and not any(c.isdigit() for c in t.address)
            if old and not s.profile["area"] and only_area:
                s.profile["address"] = f"{old}, {area}"  # keep the street they already gave
            elif not (only_area and old and s.profile["area"] == area):
                s.profile["address"] = None if only_area else t.address
            s.profile["area"] = area
            if not area:
                notes.append("We deliver only to " + ", ".join(self.kb.areas) + f", and I couldn't match “{t.address}” to one of them.")
        if (t.name or t.email or t.address) and s.pending in ("order", "reservation"):
            s.pending = None  # a changed detail cancels the earlier summary
        return notes

    # ------------------------------------------------------------------ routing
    def _route(self, t: Turn, unclear: list[str], message: str, s: State, notes: list[str]) -> str:
        i = t.intent
        if i == "provide_details" or i == "unclear" and s.awaiting:
            if s.active == "order":
                i = "order"
            elif s.active == "booking":
                i = "reservation"
            elif s.active == "complaint":
                i = "complaint"
            elif s.active == "lookup":
                return self._lookup(t, s, s.lookup["action"])
            elif t.record_id:
                i = "order_status" if t.record_id.startswith("MK") else "reservation_status"
            elif i == "provide_details":
                return "Thank you, I've noted that. Would you like to order food, book a table or do something else?"
        # Changing something that is still being prepared is not a change to a saved record.
        if i == "modify_order" and s.active == "order":
            i = "order"
        if i == "modify_reservation" and s.active == "booking" or i == "modify_reservation" and not self._known(s, "MR") and not t.record_id and s.booking:
            i = "reservation"
        if i == "order":
            return self._order(t, unclear, s, message)
        if i == "reservation":
            return self._book(t, s)
        if i == "complaint":
            return self._complain(t, s)
        if i in ("order_status", "modify_order", "cancel_order", "reservation_status", "modify_reservation", "cancel_reservation"):
            s.pending = None
            return self._lookup(t, s, i, unclear)
        return self._talk(i, t, message, s) + self._reminder(s)

    def _talk(self, i: str, t: Turn, message: str, s: State) -> str:
        if i == "privacy":
            return ("I'm sorry, I can't share other customers' information or internal details. "
                    "I can help with your own order or booking if you give me its ID and the email used for it.")
        if i == "menu":
            cat = next((c for c in dict.fromkeys(x["category"] for x in self.kb.items.values())
                        if c.lower().rstrip("s") in message.lower() or c == "Barbecue" and "bbq" in message.lower()), None)
            return self.kb.menu_text(cat) + "\n\nTell me what you'd like and how many."
        if grounded(t.reply, self.kb):
            return t.reply.strip()
        if i == "recommend":
            return self.kb.recommend_text(message)
        if i == "faq":
            return self.kb.answer(message) or self.kb.unknown
        if i == "greeting":
            return WELCOME
        if i == "chat":
            return "You're welcome! Is there anything else I can help you with?"
        if i == "off_topic":
            return self.kb.answer(message) or ("I'm sorry, I can only help with Mehrbaan Kitchen: our menu, orders, table bookings and complaints. "
                                               "Would you like a meal suggestion?")
        return ("Sorry, I didn't quite follow that. You could say “suggest a meal”, “order 2 chicken biryani”, "
                "“book a table for 4 tomorrow at 8 PM”, “track my order” or “I have a complaint”.")

    def _reminder(self, s: State) -> str:
        if s.pending:
            what = {"order": "order", "amend": "order change", "reservation": "table booking", "modify": "booking change", "complaint": "complaint"}.get(s.pending, "cancellation")
            return f"\n\n---\nYour {what} is still waiting. Reply **Yes** to confirm it or **No** to drop it."
        if s.active in ("order", "booking") and s.awaiting in QUESTIONS:
            return f"\n\n---\nWhen you're ready to continue your {'order' if s.active == 'order' else 'booking'}: {QUESTIONS[s.awaiting]}"
        return ""

    def _drop(self, s: State) -> str:
        what, s.pending = s.pending, None
        active, s.active, s.awaiting = s.active, None, None
        if what in ("cancel_order", "cancel_reservation"):
            return "Okay, I've left it as it is. Nothing was cancelled."
        if what in ("amend", "modify"):
            s.order, s.booking = {}, {}
            return "Okay, nothing was changed. Your original is still in place."
        name = {"order": "order", "booking": "table booking", "complaint": "complaint"}.get(active or "", "request")
        setattr(s, active or "lookup", {})
        return f"Okay, I've dropped that {name}. Nothing was saved."

    def _ask(self, s: State, active: str, missing: list[str], intro: str) -> str:
        s.active, s.awaiting, s.pending = active, missing[0], None
        if len(missing) == 1:
            return f"{intro} {QUESTIONS[missing[0]]}".strip()
        names = {"items": "the dishes and quantities", "name": "your name", "email": "your email", "address": "your full delivery address with the area",
                 "date": "the date", "time": "the time", "party": "the number of guests"}
        parts = [names[m] for m in missing]
        return f"{intro} Please send me {', '.join(parts[:-1])} and {parts[-1]}. You can send them together or one at a time.".strip()

    # ------------------------------------------------------------------ orders
    def _order(self, t: Turn, unclear: list[str], s: State, message: str = "") -> str:
        d = s.order
        s.active, s.pending = "order", None
        d.setdefault("items", {})
        if choices := d.pop("choices", None):  # answering "Which karahi?" with "the chicken one"
            said = set(words(message))
            scores = {c: len(said & set(words(self.kb.items[c]["name"]))) for c in choices}
            best = [c for c in choices if scores[c] == max(scores.values()) > 0]
            if len(best) == 1 and not any(self.kb.find_item(i.item).item for i in t.items):
                t.items, unclear = [ItemChange(item=best[0], quantity=t.items[0].quantity if t.items else None, action="set")], []
        if t.for_reservation:
            d["dine_in"] = True
        if t.record_id and t.record_id.startswith("MR"):
            d["dine_in"], d["reservation_id"] = True, t.record_id
        problems = self._change_items(t, unclear, d["items"], d)
        if d.get("dine_in"):
            if ask := self._find_visit(d, s):
                s.awaiting = None
                return ask
        else:
            try:
                self.orders.check_delivery_open()
            except BusinessError as e:
                s.active, s.awaiting = None, None
                return f"{e} I'll keep your choices for later. You can also book a table and pre-order food for your visit."
        p = s.profile
        missing = [k for k, ok in (("items", d["items"]), ("name", p["name"]), ("email", p["email"]),
                                   ("address", d.get("dine_in") or p["address"] and p["area"])) if not ok]
        if problems:
            s.awaiting = "items"
            cart = f"\n\nSo far you have: {self._cart(d['items'])}." if d["items"] else ""
            return "\n".join(problems) + cart
        if missing:
            if missing == ["address"] and p["address"]:
                s.awaiting = "address"
                return "Which of those areas is your address in? If it's outside them, I can book you a table instead."
            if missing[0] == "address" and p["area"]:
                s.awaiting = "address"
                return f"Good news, we deliver to {p['area']}. What are your house or flat number and street or block?"
            intro = f"I have {self._cart(d['items'])}." if d["items"] else "Happy to take your order!"
            return self._ask(s, "order", missing, intro)
        try:
            q = self.orders.quote(d["items"], p["area"], bool(d.get("dine_in")))
        except BusinessError as e:
            s.awaiting = "items"
            return str(e)
        s.pending, s.awaiting = "amend" if d.get("amends") else "order", None
        lines = "\n".join(f"- {x['name']} × {x['quantity']} = {money(x['line_total'])}" for x in q["lines"])
        where = f"**For your visit:** reservation {d['reservation_id']}" if d.get("dine_in") else f"**Deliver to:** {p['address']} ({p['area']})"
        eta = "" if d.get("dine_in") else f"\n\nEstimated delivery: {self.kb.areas[p['area']]['estimated_minutes']} minutes."
        return (f"**Please check your {'changed ' if d.get('amends') else ''}order**\n\n**Name:** {p['name']}  \n**Email:** {p['email']}  \n{where}\n\n{lines}\n\n"
                f"Subtotal: {money(q['subtotal'])}  \nDelivery fee: {money(q['fee'])}  \n**Total: {money(q['total'])}**{eta}\n\n"
                "Shall I place it? Reply **Yes** to confirm or **No** to cancel. To change a quantity, say for example “make it 2 naan”.")

    def _cart(self, items: dict) -> str:
        return ", ".join(f"{q} × {self.kb.items[i]['name']}" for i, q in items.items())

    def _change_items(self, t: Turn, unclear: list[str], cart: dict[str, int], d: dict) -> list[str]:
        problems = []
        for change in t.items:
            m = self.kb.find_item(change.item)
            if m.options:
                unclear = unclear + [change.item]
            elif not m.item:
                near = self.kb.similar(change.item)
                problems.append(f"Sorry, “{change.item}” is not on our menu." + (f" The closest we have: {', '.join(near)}." if near else " Say “menu” to see all dishes."))
            else:
                item, qty = m.item["id"], change.quantity
                old = cart.get(item, 0)
                if not m.item["available"]:
                    problems.append(f"Sorry, {m.item['name']} is not available right now.")
                    continue
                if change.action == "remove":
                    new = old - qty if qty else 0
                    if new <= 0:
                        cart.pop(item, None)
                        continue
                else:
                    new = old + (1 if qty is None else qty) if change.action == "add" else (qty if qty is not None else old or 1)
                try:
                    cart[item] = self.orders.check_quantity(new)
                except BusinessError as e:
                    problems.append(f"{m.item['name']}: {e}")
        for phrase in unclear:
            options = self.kb.find_item(phrase).options
            names = [o["name"] for o in options]
            if names:
                d["choices"] = [o["id"] for o in options]
                problems.append(f"Which {phrase} would you like: {', '.join(names)}?")
        return problems

    def _find_visit(self, d: dict, s: State) -> str | None:
        """Link a dine-in order to one of the customer's own bookings."""
        if not self.kb.preorder_enabled:
            raise BusinessError("Pre-orders for a visit are not available.")
        rid, mine = d.get("reservation_id"), self._known(s, "MR")
        if not rid:
            if not mine:
                return "I can add food to a booking once it is confirmed. Please send me your Reservation ID, or say “book a table” to make one."
            if len(mine) > 1:
                return f"Which booking is this food for: {', '.join(mine)}?"
            rid = mine[0]
        email = s.known.get(rid) or s.profile["email"]
        if not email:
            d["reservation_id"], s.awaiting = rid, "email"
            return "Please send me the email address used for that reservation."
        try:
            r = self._verified(s, self.reservations.get, rid, email)
        except BusinessError:
            d.pop("reservation_id", None)
            raise
        if r["status"] != "confirmed" or self.reservations.start_of(rid) <= now():
            d.pop("reservation_id", None)
            return f"Reservation {rid} is no longer active, so I can't add food to it."
        d["reservation_id"] = rid
        s.profile["name"], s.profile["email"] = s.profile["name"] or r["name"], email
        return None

    # ------------------------------------------------------------------ bookings
    def _book(self, t: Turn, s: State) -> str:
        d, p = s.booking, s.profile
        s.active, s.pending = "booking", None
        when_changed = t.date and t.date != d.get("date") or t.time and t.time != d.get("time") or t.party_size and t.party_size != d.get("party")
        if t.date:
            d["date"] = None
            d["date"] = self.reservations.check_date(t.date)
        if t.party_size is not None:
            d["party"] = None
            d["party"] = self.reservations.check_party(t.party_size)
        if t.time:
            d["time"] = t.time
        if t.table_no is not None:
            d["table_no"] = t.table_no
        elif when_changed and d.get("modifies"):
            d["table_no"] = None  # let us pick a table again for the new time or size
        if d.get("modifies") and not when_changed and t.table_no is None and s.awaiting:
            return self._offer_tables(s)
        missing = [k for k, ok in (("date", d.get("date")), ("time", d.get("time")), ("party", d.get("party")), ("name", p["name"]), ("email", p["email"])) if not ok]
        if d.get("date") and d.get("time"):
            try:
                self.reservations.check_slot(d["date"], d["time"])
            except BusinessError:
                d["time"], s.awaiting = None, "time"
                raise
        if missing:
            return self._ask(s, "booking", missing, "I'd be glad to book a table for you.")
        email = d.get("email") or p["email"]
        try:
            self.reservations.check_duplicate(d["date"], d["time"], email, d.get("modifies"))
        except BusinessError:
            s.booking, s.active, s.awaiting = {}, None, None
            raise
        try:
            table = self.reservations.choose_table(d["date"], d["time"], d["party"], d.get("table_no"), d.get("modifies"))
        except BusinessError:
            d["table_no"], s.awaiting = None, "table_no" if d.get("table_no") else "time"
            raise
        s.pending, s.awaiting = "modify" if d.get("modifies") else "reservation", None
        title = f"Please check the change to {d['modifies']}" if d.get("modifies") else "A table is free. Please check your booking"
        return (f"**{title}**\n\n**Name:** {d.get('name') or p['name']}  \n**Email:** {email}  \n**Date:** {nice_date(d['date'])}  \n**Time:** {fmt_time(d['time'])}, held for 90 minutes  \n"
                f"**Guests:** {d['party']}  \n**Table:** {table['table_no']} (seats {table['capacity']}, {table['section']})  \n"
                f"**Booking fee:** {money(self.kb.policies['reservations']['booking_fee'])}\n\n"
                "Shall I confirm it? Reply **Yes** or **No**. If you prefer another table, just tell me its number.")

    def _start_change(self, r: dict, t: Turn, s: State) -> str:
        s.booking = {"modifies": r["reservation_id"], "email": r["email"], "name": r["name"], "date": r["date"], "time": r["start_time"].zfill(5),
                     "party": int(r["party_size"]), "table_no": int(r["table_no"])}
        s.active = "booking"
        s.profile["name"], s.profile["email"] = s.profile["name"] or r["name"], s.profile["email"] or r["email"]
        if t.date or t.time or t.party_size or t.table_no:
            return self._book(t, s)
        return self._offer_tables(s)

    def _offer_tables(self, s: State) -> str:
        b, s.awaiting = s.booking, "table_no"
        free = [x for x in self.reservations.free_tables(b["date"], b["time"], b["party"], b["modifies"]) if x["table_no"] != b["table_no"]]
        listing = "\n".join(f"- **Table {x['table_no']}**, seats {x['capacity']}, {x['section']}" for x in free) or "- No other table is free at that time."
        return (f"You have table {b['table_no']} for {b['party']} on {nice_date(b['date'])} at {fmt_time(b['time'])}. "
                f"You can switch to one of these free tables:\n{listing}\n\nWhich table would you like? You can also give me a new date, time or number of guests.")

    # ------------------------------------------------------------------ complaints
    def _complain(self, t: Turn, s: State) -> str:
        d, mine = s.complaint, self._known(s, "MK")
        s.active, s.pending = "complaint", None
        if t.record_id and t.record_id.startswith("MK"):
            d["order_id"] = t.record_id
        if t.description:
            d["description"] = t.description.strip()
        sorry = "" if d.get("greeted") else "I'm sorry to hear that. I'll make sure it's recorded. "
        d["greeted"] = True
        if not d.get("order_id"):
            if len(mine) != 1:
                s.awaiting = "order_id"
                return sorry + (f"Which order is it about: {', '.join(mine)}? Please send its Order ID." if mine else "Please send me the Order ID, which starts with MK-, and the email used for the order. Every complaint has to be linked to an order.")
            d["order_id"] = mine[0]
        email = s.known.get(d["order_id"]) or s.profile["email"]
        if not email:
            s.awaiting = "email"
            return sorry + "Please send me the email address used for that order."
        try:
            order = self._verified(s, self.complaints.check, d["order_id"], email)
        except BusinessError:
            d.pop("order_id")
            s.awaiting = "order_id"
            raise
        if not d.get("description") or len(d["description"]) < 10:
            s.awaiting = "description"
            return f"{sorry}I found order {order['order_id']}. Please tell me what went wrong."
        s.pending, s.awaiting = "complaint", None
        return (f"{sorry}**Please check your complaint**\n\n**Order ID:** {order['order_id']}  \n**Complaint:** {d['description']}\n\n"
                "Shall I submit it? Reply **Yes** or **No**.")

    # ------------------------------------------------------------------ saved records
    def _known(self, s: State, prefix: str) -> list[str]:
        """This customer's records that are still active."""
        rows = {r["order_id"]: r["status"] for r in self.orders.table.rows()} if prefix == "MK" else \
            {r["reservation_id"]: r["status"] for r in self.reservations.table.rows()} if any(k.startswith("MR") for k in s.known) else {}
        return [k for k in s.known if k.startswith(prefix) and rows.get(k, "cancelled") != "cancelled"]

    def _verified(self, s: State, read, record_id: str, email: str) -> dict:
        """Read a record only when ID and email match, with a limit on guessing."""
        if record_id not in s.known and s.failed_lookups >= MAX_FAILED_LOOKUPS:
            raise BusinessError("There have been too many failed attempts in this chat. Please contact management on "
                                f"{self.kb.restaurant['contact']['phone']}.")
        try:
            row = read(record_id, email)
        except BusinessError as e:
            if "couldn't find a record" in str(e):
                s.failed_lookups += 1
            raise
        s.known[record_id] = email
        return row

    def _lookup(self, t: Turn, s: State, action: str, unclear: list[str] | None = None) -> str:
        prefix, noun = ("MK", "order") if action.endswith("order") or action == "order_status" else ("MR", "reservation")
        rid = t.record_id if (t.record_id or "").startswith(prefix) else s.lookup.get("record_id") if s.active == "lookup" else None
        mine = self._known(s, prefix)
        s.lookup, s.active, s.awaiting = {"action": action, "record_id": rid}, "lookup", None
        if not rid:
            if action.endswith("status") and mine:
                s.active = None
                return "\n\n".join(self._describe(prefix, self._read(prefix)(m, s.known[m])) for m in mine)
            if len(mine) != 1:
                s.awaiting = "record_id"
                return f"Which {noun} do you mean: {', '.join(mine)}?" if mine else \
                    f"Please send me your {noun.title()} ID, which starts with {prefix}-, and the email used for it."
            rid = s.lookup["record_id"] = mine[0]
        email = s.known.get(rid) or s.profile["email"]
        if not email:
            s.awaiting = "email"
            return f"Please send me the email address used for {rid}."
        s.active = None
        row = self._verified(s, self._read(prefix), rid, email)
        if action.endswith("status"):
            return self._describe(prefix, row)
        if action == "modify_reservation":
            self.reservations.check_changeable(rid, email)
            return self._start_change(row, t, s)
        if action == "modify_order":
            self.orders.check_changeable(rid, email)
            visit = linked_reservation(row)
            s.order = {"items": order_items(row), "amends": rid, "dine_in": bool(visit), "reservation_id": visit}
            s.profile["name"], s.profile["email"] = s.profile["name"] or row["name"], email
            if not visit and not t.address:
                s.profile["address"], s.profile["area"] = row["address"], self.kb.find_area(row["address"])
            s.active, s.awaiting = "order", "items"
            if t.items or unclear or t.address:
                return self._order(t, unclear or [], s)
            return f"Order {rid} has {self._cart(s.order['items'])}. What should I change? For example: “add 2 naan” or “remove the kheer”."
        if action == "cancel_order":
            self.orders.check_changeable(rid, email, "cancelled")
        else:
            self.reservations.check_changeable(rid, email, "cancelled")
        s.active, s.pending = "lookup", action
        return self._describe(prefix, row) + f"\n\nDo you want me to cancel this {noun}? Reply **Yes** to cancel it or **No** to keep it."

    def _read(self, prefix: str):
        return self.orders.get if prefix == "MK" else self.reservations.get

    def _describe(self, prefix: str, r: dict) -> str:
        status = r["status"].replace("_", " ")
        if prefix == "MK":
            text = f"**Order {r['order_id']}** is **{status}**.\n\nItems: {self._cart(order_items(r))}  \nTotal: {money(int(float(r['total'])))}  \nAddress: {r['address']}"
            for c in self.complaints.for_order(r["order_id"]):
                text += f"  \nComplaint {c['complaint_id']}: {c['status']}"
            return text
        return (f"**Reservation {r['reservation_id']}** is **{status}**: table {r['table_no']} for {r['party_size']} on "
                f"{nice_date(r['date'])} at {fmt_time(r['start_time'])}.")

    # ------------------------------------------------------------------ saving
    def _commit(self, s: State) -> str:
        """The only place where the chat writes data. Services check every rule again here."""
        what, s.pending, p = s.pending, None, s.profile
        order = {**s.order, **p}
        if not s.order.get("dine_in"):
            order["reservation_id"] = None
        if what == "order":
            r = self.orders.create(order)
            s.known[r["order_id"]] = r["email"]
            s.order, text = {}, (f"✅ Your order is confirmed!\n\n**Order ID: {r['order_id']}**\n\nTotal: {money(int(r['total']))}. "
                                 f"You can change or cancel it within {self.kb.policies['orders']['cancellation_window_minutes']} minutes. Please keep the ID in case you need help with it.")
        elif what == "amend":
            r = self.orders.amend(s.order["amends"], s.known[s.order["amends"]], order)
            s.order, text = {}, f"✅ Your order {r['order_id']} is updated. The new total is {money(int(r['total']))}."
        elif what == "reservation":
            r = self.reservations.create({**s.booking, "name": p["name"], "email": p["email"]})
            s.known[r["reservation_id"]] = r["email"]
            s.booking, text = {}, (f"✅ Your table is booked!\n\n**Reservation ID: {r['reservation_id']}**\n\nTable {r['table_no']} for {r['party_size']} on {nice_date(r['date'])} at {fmt_time(r['start_time'])}. "
                                   "To have food ready for this visit, just say “pre-order food for my booking”.")
        elif what == "modify":
            r = self.reservations.modify(s.booking["modifies"], s.booking["email"], s.booking)
            s.booking, text = {}, f"✅ Reservation {r['reservation_id']} is updated: table {r['table_no']} for {r['party_size']} on {nice_date(r['date'])} at {fmt_time(r['start_time'])}."
        elif what == "complaint":
            oid = s.complaint["order_id"]
            r = self.complaints.create(oid, s.known[oid], s.complaint["description"])
            s.complaint, text = {}, (f"✅ Your complaint is recorded.\n\n**Complaint ID: {r['complaint_id']}**\n\nManagement will review it within "
                                     f"{self.kb.policies['complaints']['review_time_working_days']} working days. I can't promise a refund or compensation myself.")
        elif what == "cancel_order":
            r = self.orders.cancel(s.lookup["record_id"], s.known[s.lookup["record_id"]])
            text = f"✅ Order {r['order_id']} is cancelled."
        else:
            r = self.reservations.cancel(s.lookup["record_id"], s.known[s.lookup["record_id"]])
            food = self.orders.cancel_for_reservation(r["reservation_id"])
            text = f"✅ Reservation {r['reservation_id']} is cancelled." + (f" I also cancelled the food ordered for it ({', '.join(food)})." if food else "")
        s.active, s.awaiting = None, None
        return text


_assistant: Assistant | None = None


def get_assistant() -> Assistant:
    global _assistant
    if _assistant is None:
        _assistant = Assistant()
    return _assistant


def process_restaurant_chat(message: str, state: State) -> tuple[str, State]:
    return get_assistant().reply(message, state), state
