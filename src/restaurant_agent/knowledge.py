"""Loads the knowledge base and answers factual questions from it.

Nothing in here is generated: every price, time and policy comes from
knowledge_base/*.json, so the agent cannot invent facts.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "knowledge_base"
AREA_ALIASES = {  # other ways customers write the areas in operations.json
    "Gulshan-e-Iqbal": ["gulshan iqbal", "gulshan"], "Gulistan-e-Johar": ["gulistan johar", "johar", "jauhar"],
    "PECHS": ["pechs society"], "Federal B Area": ["fb area", "f b area", "federal b"],
}

_GENERIC = {"special", "fresh", "soft", "drink", "crispy", "garden", "vegetable", "white", "ml", "345ml", "500ml", "345", "500"}
_WORD_FIXES = {
    "kabab": "kebab", "kabob": "kebab", "dal": "daal", "dhal": "daal", "lentil": "daal",
    "noodle": "chow", "chowmein": "chow", "biriyani": "biryani", "briyani": "biryani",
    "nan": "naan", "salan": "handi", "veg": "vegetable", "veggie": "vegetable", "tika": "tikka",
    "tukra": "tukray", "tukda": "tukray", "khir": "kheer", "bottle": "", "cold": "soft",
}


def fmt_time(hhmm: str) -> str:
    h, m = map(int, hhmm.split(":"))
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def money(amount: int) -> str:
    return f"PKR {amount:,}"


def words(text: str) -> list[str]:
    """Lower-case words, singular, with common spelling variants folded together."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        w = _WORD_FIXES.get(w, w)
        if w:
            out.append(w)
    return out


def _same(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.84)


@dataclass
class Match:
    item: dict | None = None
    options: list[dict] = field(default_factory=list)  # more than one dish fits


class Knowledge:
    def __init__(self, folder: Path = KB_DIR):
        def load(name):
            return json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))

        self.menu, self.operations = load("menu"), load("operations")
        self.policies, self.restaurant = load("policies"), load("restaurant")
        tables = load("tables")
        self.tables = sorted(tables["tables"], key=lambda t: (t["capacity"], t["table_no"]))
        self.max_party = tables["maximum_online_party_size"]
        self.items = {i["item_id"]: {**i, "id": i["item_id"], "category": c["name"]}
                      for c in self.menu["categories"] for i in c["items"]}
        self.delivery = self.operations["delivery"]
        self.areas = {a["area"]: a for a in self.delivery["areas"]}
        self.allergen_notice = next((str(v) for k, v in self.menu.items() if "allergen" in k), "Please ask staff about allergens.")
        self.unknown = (f"I don't have that information in our restaurant records, so I'd rather not guess. "
                        f"You can ask management on {self.restaurant['contact']['phone']} or {self.restaurant['contact']['email']}.")
        for item in self.items.values():
            if not isinstance(item["price"], int) or item["price"] <= 0:
                raise ValueError(f"Bad price for {item['id']} in menu.json")
        self._item_words = {i: words(d["name"]) for i, d in self.items.items()}

    @property
    def preorder_enabled(self) -> bool:
        return self.policies.get("dine_in_preorder", {}).get("enabled", False)

    # ---------- menu lookup ----------
    def find_item(self, phrase: str) -> Match:
        code = re.sub(r"[^A-Z0-9]", "", phrase.upper())
        if code in self.items:
            return Match(self.items[code])
        for item in self.items.values():
            if words(item["name"]) == words(phrase):
                return Match(item)
        query = words(phrase)
        if not query or all(w in _GENERIC for w in query) and query != ["soft", "drink"]:
            return Match()
        hits = [self.items[i] for i, ws in self._item_words.items()
                if all(any(_same(q, w) for w in ws) for q in query)]
        return Match(hits[0]) if len(hits) == 1 else Match(options=hits)

    def similar(self, phrase: str) -> list[str]:
        """Real dishes that share a word with something we don't sell."""
        q = words(phrase)
        hits = [self.items[i]["name"] for i, ws in self._item_words.items() if any(_same(a, b) for a in q for b in ws)]
        return hits[:4] or get_close_matches(phrase.title(), [i["name"] for i in self.items.values()], 3, 0.5)

    def find_area(self, text: str) -> str | None:
        """Match a supported delivery area, tolerating spelling such as 'Gulshen-e-iqbal'."""
        toks = re.findall(r"[a-z0-9]+", text.lower().replace("p.e.c.h.s", "pechs").replace("f.b", "fb"))
        for name in self.areas:
            key = re.sub(r"[^a-z0-9]", "", name.lower())
            for n in (1, 2, 3, 4):
                for i in range(len(toks) - n + 1):
                    if SequenceMatcher(None, "".join(toks[i:i + n]), key).ratio() >= 0.87:
                        return name
        for name in self.areas:
            for alias in AREA_ALIASES.get(name, []):
                a = re.findall(r"[a-z0-9]+", alias.lower())
                for i in range(len(toks) - len(a) + 1):
                    follow = toks[i + len(a)] if i + len(a) < len(toks) else ""
                    # "Gulshan-e-Hadeed" and "Johar Town" are different places.
                    if toks[i:i + len(a)] == a and follow not in {"e", "town", "hadeed", "maymar"}:
                        return name
        return None

    # ---------- factual answers ----------
    def hours_text(self) -> str:
        h = self.operations["opening_hours"]
        lines = [f"- **{d.title()}:** {fmt_time(o)} – {fmt_time(c)}" for d, (o, c) in ((d, (x['open'], x['close'])) for d, x in h.items())]
        return "**Opening hours (Karachi time)**\n" + "\n".join(lines)

    def menu_text(self, category: str | None = None) -> str:
        out = []
        for cat in dict.fromkeys(i["category"] for i in self.items.values()):
            if category and cat != category:
                continue
            out.append(f"**{cat}**\n\n| Code | Dish | Price | Allergens |\n|---|---|---|---|")
            for i in self.items.values():
                if i["category"] == cat:
                    name = i["name"] + ("" if i["available"] else " *(unavailable)*")
                    out[-1] += (f"\n| {i['id']} | **{name}** – {i['description']} | {money(i['price'])} | "
                                f"{', '.join(i['allergens']) or '–'} |")
        return "\n\n".join(out) + f"\n\n*{self.allergen_notice} Prices include tax.*"

    def delivery_text(self) -> str:
        d = self.delivery
        lines = [f"- **{a['area']}:** {money(a['fee'])}, about {a['estimated_minutes']} minutes" for a in d["areas"]]
        return ("**We deliver to**\n" + "\n".join(lines) +
                f"\n\nThe minimum order is {money(d['minimum_order'])} and the last delivery order is at {fmt_time(d['last_delivery_order'])}.")

    def tables_text(self) -> str:
        lines = [f"- **Table {t['table_no']}:** seats {t['capacity']}, {t['section']}" for t in sorted(self.tables, key=lambda t: t["table_no"])]
        r = self.policies["reservations"]
        return ("**Our tables**\n" + "\n".join(lines) + f"\n\nA booking holds the table for {r['duration_minutes']} minutes. "
                f"You can book up to {r['advance_booking_days']} days ahead for at most {self.max_party} guests, "
                f"and the latest start is {fmt_time(self.operations['reservation']['last_start_time'])}.")

    def policies_text(self) -> str:
        o, r, c = (self.policies[k] for k in ("orders", "reservations", "complaints"))
        return ("**Our policies**\n"
                f"- Orders can be changed or cancelled within {o['cancellation_window_minutes']} minutes of confirmation.\n"
                f"- Reservations need {r['cancellation_notice_hours']} hours' notice to change or cancel.\n"
                f"- Complaints need a valid Order ID and must be made within {c['reporting_window_hours']} hours. "
                f"They are reviewed within {c['review_time_working_days']} working days.\n"
                "- I can't approve refunds, discounts or free items.\n" + ("- With a confirmed reservation you can pre-order food for your visit, with no delivery fee."
                   if self.preorder_enabled else ""))

    def item_text(self, item: dict) -> str:
        allergens = ", ".join(item["allergens"]) or "none listed"
        return (f"**{item['name']}** ({item['id']}) is {money(item['price'])}. {item['description']} "
                f"Listed allergens: {allergens}. {self.allergen_notice}")

    def recommend_text(self, text: str = "") -> str:
        t = text.lower()
        pool = [i for i in self.items.values() if i["available"]]
        meaty = ("chicken", "beef")
        budget = re.search(r"(?:under|below|within|less than|budget(?: of| is)?)\s*(?:pkr|rs\.?)?\s*([\d,]{3,})", t)
        cap = int(budget.group(1).replace(",", "")) if budget else None
        if cap:
            pool = [i for i in pool if i["price"] <= cap]
        if re.search(r"\bveg|vegetarian|no meat|without meat", t):
            picks = [i for i in pool if not any(m in (i["name"] + i["description"]).lower() for m in meaty)
                     and i["category"] in ("Starters", "Main Course")]
            lead = "These dishes have no meat listed in their description:"
        elif (meat := next((m for m in meaty if re.search(rf"\b{m}\b", t)), None)):
            picks = [i for i in pool if meat in i["name"].lower()][:4]
            lead = f"Here are some {meat} dishes from our menu:"
        elif re.search(r"sweet|dessert|meetha", t):
            picks, lead = [i for i in pool if i["category"] == "Desserts"], "For something sweet:"
        elif re.search(r"\bdrink|thirst|beverage", t):
            picks, lead = [i for i in pool if i["category"] == "Drinks"], "To drink, we have:"
        else:
            picks = [i for i in pool if i["id"] in ("MN03", "BBQ01", "MN01", "MN06")] or pool[:4]
            lead = "I'd be happy to help you choose. Here are a few good options for different appetites:"
        if not picks:
            return "I couldn't find a dish on our menu that fits that. Would you like to see the full menu?"
        lines = [f"- **{i['name']}**, {money(i['price'])}: {i['description']}" for i in picks]
        return (lead + "\n" + "\n".join(lines) +
                "\n\nTell me which one you'd like and how many, or tell me your budget or whether you prefer chicken, beef or vegetarian.")

    def answer(self, text: str) -> str | None:
        """Direct answer to a factual question, or None when no topic matches."""
        t = text.lower()
        if re.search(r"allerg|gluten|dairy|\bnuts?\b|\begg|\bsoy", t):
            m = self._mentioned(t)
            if m:
                return self.item_text(m)
            return self.allergen_notice + " The menu lists the allergens for each dish."
        if re.search(r"\b(open|opening|close|closing|closed|hours?|timings?|kab khul)", t):
            return self.hours_text()
        if re.search(r"deliver|delivery", t) or self.find_area(t):
            return self.delivery_text()
        if re.search(r"refund|discount|free item|compensat|coupon|\boffers?\b", t):
            return ("I can't approve refunds, discounts or free items, and none are listed in our records. "
                    "If something was wrong with an order, I can record a complaint for management to review.")
        if re.search(r"polic|cancel", t):
            return self.policies_text()
        if re.search(r"\btables?\b|seat|capacity", t):
            return self.tables_text()
        r = self.restaurant
        if re.search(r"\bparking\b", t):
            return "Parking: " + self.operations["dine_in"]["parking"]
        if re.search(r"\bhalal|alcohol|vegetarian option", t):
            f = r["food_preferences"]
            return (f"Our food is {'halal' if f['halal_food'] else 'not certified halal'}. Vegetarian options are "
                    f"{'available' if f['vegetarian_options'] else 'not available'}, and alcohol is {'served' if f['alcohol_served'] else 'not served'}.")
        if re.search(r"\b(where|address|location|located|kahan)\b", t):
            return f"{r['name']} is at {r['location']['address']}. {r['location']['note']}"
        if re.search(r"\b(pay|payments?|cash|cards?)\b", t):
            return "We accept: " + ", ".join(r["payment_methods"]) + "."
        if re.search(r"\b(phone|contact|call|manager|management|human|staff|support)\b", t):
            return f"You can reach management on {r['contact']['phone']} or {r['contact']['email']}."
        if re.search(r"\b(wifi|wi-fi|easypaisa|jazzcash|whatsapp|music|smoking|birthday|catering|halls?)\b", t):
            return self.unknown
        m = self._mentioned(t)
        return self.item_text(m) if m else None

    def _mentioned(self, text: str) -> dict | None:
        toks = re.findall(r"[a-z0-9]+", text)
        for n in (4, 3, 2, 1):
            for i in range(len(toks) - n + 1):
                m = self.find_item(" ".join(toks[i:i + n]))
                if m.item:
                    return m.item
        return None

    def prompt_text(self) -> str:
        """Compact copy of the knowledge base for the model prompt."""
        items = "\n".join(f"{i['id']}|{i['name']}|{i['price']}|{i['description']}|{','.join(i['allergens']) or '-'}"
                          + ("" if i["available"] else "|UNAVAILABLE") for i in self.items.values())
        facts = "\n".join(re.sub(r"[*]", "", s) for s in (self.hours_text(), self.delivery_text(), self.tables_text(), self.policies_text()))
        r, f = self.restaurant, self.restaurant["food_preferences"]
        return (f"MENU (id|name|PKR|description|allergens), tax included\n{items}\n{self.allergen_notice}\n\n{facts}\n\n"
                f"{r['name']}: {r['description']} Address: {r['location']['address']} ({r['location']['note']}) "
                f"Services: {', '.join(r['services'])}. Parking: {self.operations['dine_in']['parking']} "
                f"Payment: {', '.join(r['payment_methods'])}. Halal: {f['halal_food']}. Alcohol served: {f['alcohol_served']}. "
                f"Contact: {r['contact']['phone']}, {r['contact']['email']}. Booking fee: PKR {self.policies['reservations']['booking_fee']}.")

    def numbers(self) -> set[int]:
        return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", self.prompt_text()) if n.replace(",", "").isdigit()}
