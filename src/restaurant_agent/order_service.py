"""Orders: price calculation, delivery rules, saving, status, changes and cancellation."""
from __future__ import annotations

import json
import re

from .common import LOCK, BusinessError, CsvTable, clean_email, clean_name, clean_text, minutes_since, new_id, now
from .knowledge import Knowledge, fmt_time, money

COLUMNS = ["order_id", "name", "email", "address", "items", "quantity", "total", "status", "created_at"]
STATUSES = ["confirmed", "preparing", "out_for_delivery", "completed", "cancelled"]
NOT_FOUND = "I couldn't find a record matching that ID and email address. Please check both and try again."


class OrderService:
    def __init__(self, kb: Knowledge, folder=None):
        self.kb, self.table = kb, CsvTable("orders.csv", COLUMNS, folder)

    def check_delivery_open(self) -> None:
        t, d = now(), self.kb.delivery
        opens = self.kb.operations["opening_hours"][t.strftime("%A").lower()]["open"]
        if not d["enabled"]:
            raise BusinessError("Home delivery is not available at the moment.")
        if not opens <= t.strftime("%H:%M") <= d["last_delivery_order"]:
            raise BusinessError(f"Delivery is closed right now. Today we take delivery orders from {fmt_time(opens)} to {fmt_time(d['last_delivery_order'])}.")

    def check_quantity(self, qty) -> int:
        limit = self.kb.delivery["maximum_quantity_per_item"]
        if isinstance(qty, bool) or not isinstance(qty, int) or not 1 <= qty <= limit:
            raise BusinessError(f"The quantity for each dish must be a whole number from 1 to {limit}.")
        return qty

    def quote(self, items: dict[str, int], area: str | None = None, dine_in: bool = False) -> dict:
        if not items:
            raise BusinessError("Your order is empty.")
        lines = []
        for item_id, qty in items.items():
            item = self.kb.items.get(item_id)
            if not item:
                raise BusinessError(f"{item_id} is not on our menu.")
            if not item["available"]:
                raise BusinessError(f"{item['name']} is not available at the moment.")
            self.check_quantity(qty)
            lines.append({"item_id": item_id, "name": item["name"], "quantity": qty,
                          "unit_price": item["price"], "line_total": item["price"] * qty})
        subtotal, fee = sum(x["line_total"] for x in lines), 0
        if not dine_in:
            if area not in self.kb.areas:
                raise BusinessError("We deliver only to " + ", ".join(self.kb.areas) + ".")
            minimum = self.kb.delivery["minimum_order"]
            if subtotal < minimum:
                raise BusinessError(f"The minimum delivery order is {money(minimum)} and your items come to {money(subtotal)}. "
                                    f"Please add at least {money(minimum - subtotal)} more.")
            fee = self.kb.areas[area]["fee"]
        return {"lines": lines, "subtotal": subtotal, "fee": fee, "total": subtotal + fee}

    def _row(self, d: dict) -> dict:
        """Validate everything again just before saving. d: name, email, address, area, items, reservation_id"""
        dine_in = bool(d.get("reservation_id"))
        if not dine_in:
            self.check_delivery_open()
        q = self.quote(d["items"], d.get("area"), dine_in)
        address = (f"Dine-in pre-order for reservation {d['reservation_id']}" if dine_in
                   else clean_text(d.get("address") or "", "delivery address", 8, 200))
        return {"name": clean_name(d["name"]), "email": clean_email(d["email"]), "address": address,
                "items": json.dumps(q["lines"], ensure_ascii=False), "quantity": json.dumps({x["name"]: x["quantity"] for x in q["lines"]}, ensure_ascii=False),
                "total": q["total"]}

    def create(self, d: dict) -> dict:
        with LOCK:
            row = {"order_id": new_id("MK"), **self._row(d), "status": "confirmed", "created_at": now().isoformat(timespec="seconds")}
            self.table.add(row)
        return row

    def exists(self, order_id: str) -> bool:
        return any(r["order_id"] == order_id for r in self.table.rows())

    def get(self, order_id: str, email: str) -> dict:
        """Only the owner can read a record. A wrong ID and a wrong email look the same."""
        for r in self.table.rows():
            if r["order_id"] == order_id.strip().upper() and r["email"].lower() == email.lower():
                return r
        raise BusinessError(NOT_FOUND)

    def _check_window(self, r: dict, action: str) -> None:
        limit = self.kb.policies["orders"]["cancellation_window_minutes"]
        if r["status"] != "confirmed":
            raise BusinessError(f"Order {r['order_id']} is already {r['status'].replace('_', ' ')}, so it can't be {action}.")
        if minutes_since(r["created_at"]) > limit:
            raise BusinessError(f"Order {r['order_id']} can't be {action} because our {limit}-minute window has passed.")

    def check_changeable(self, order_id: str, email: str, action: str = "changed") -> dict:
        r = self.get(order_id, email)
        self._check_window(r, action)
        return r

    def amend(self, order_id: str, email: str, d: dict) -> dict:
        with LOCK:
            r = self.check_changeable(order_id, email)
            changes = self._row({**d, "email": r["email"]})
            self.table.update("order_id", r["order_id"], changes)
        return {**r, **changes}

    def cancel(self, order_id: str, email: str) -> dict:
        with LOCK:
            r = self.check_changeable(order_id, email, "cancelled")
            self.table.update("order_id", r["order_id"], {"status": "cancelled"})
        return {**r, "status": "cancelled"}

    def cancel_for_reservation(self, reservation_id: str) -> list[str]:
        done = []
        with LOCK:
            for r in self.table.rows():
                if r["address"].endswith(reservation_id) and r["status"] == "confirmed":
                    self.table.update("order_id", r["order_id"], {"status": "cancelled"})
                    done.append(r["order_id"])
        return done


def order_items(row: dict) -> dict[str, int]:
    try:
        return {x["item_id"]: int(x["quantity"]) for x in json.loads(row["items"])}
    except (ValueError, KeyError, TypeError):
        return {}


def linked_reservation(row: dict) -> str | None:
    m = re.search(r"Dine-in pre-order for reservation (MR-[0-9A-F]{10})$", row["address"])
    return m.group(1) if m else None
