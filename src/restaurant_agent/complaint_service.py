"""Complaints: must belong to a real order owned by the customer, within 24 hours."""
from __future__ import annotations

from datetime import datetime, timedelta

from .common import LOCK, BusinessError, CsvTable, clean_text, new_id, now
from .knowledge import Knowledge
from .order_service import OrderService, linked_reservation
from .reservation_service import ReservationService

COLUMNS = ["complaint_id", "order_id", "description", "status", "created_at"]


class ComplaintService:
    def __init__(self, kb: Knowledge, orders: OrderService, reservations: ReservationService, folder=None):
        self.kb, self.orders, self.reservations = kb, orders, reservations
        self.table = CsvTable("complaints.csv", COLUMNS, folder)

    def check(self, order_id: str, email: str) -> dict:
        order = self.orders.get(order_id, email)
        begins = datetime.fromisoformat(order["created_at"])
        res = linked_reservation(order)
        if res and (visit := self.reservations.start_of(res)):
            begins = max(begins, visit)  # a pre-order's 24 hours start at the visit
        hours = self.kb.policies["complaints"]["reporting_window_hours"]
        if now() - begins > timedelta(hours=hours):
            raise BusinessError(f"Complaints must be made within {hours} hours of the order, and that time has passed for {order['order_id']}.")
        return order

    def create(self, order_id: str, email: str, description: str) -> dict:
        with LOCK:
            order = self.check(order_id, email)
            row = {"complaint_id": new_id("MC"), "order_id": order["order_id"],
                   "description": clean_text(description, "complaint", 10, 1000),
                   "status": "open", "created_at": now().isoformat(timespec="seconds")}
            self.table.add(row)
        return row

    def for_order(self, order_id: str) -> list[dict]:
        return [r for r in self.table.rows() if r["order_id"] == order_id]
