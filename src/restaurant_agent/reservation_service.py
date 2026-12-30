"""Reservations: 90-minute holds, smallest suitable table, no overlaps, alternatives."""
from __future__ import annotations

from datetime import date, datetime, timedelta

from .common import LOCK, TZ, BusinessError, CsvTable, clean_email, clean_name, new_id, now
from .knowledge import Knowledge, fmt_time
from .order_service import NOT_FOUND

COLUMNS = ["reservation_id", "name", "email", "date", "start_time", "party_size", "table_no", "status"]
ACTIVE = {"confirmed"}


def nice_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%A}, {d.day} {d:%B %Y}"


class ReservationService:
    def __init__(self, kb: Knowledge, folder=None):
        self.kb, self.table = kb, CsvTable("reservations.csv", COLUMNS, folder)
        self.hold = timedelta(minutes=kb.policies["reservations"]["duration_minutes"])

    def check_party(self, size) -> int:
        if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= self.kb.max_party:
            raise BusinessError(f"Online bookings are for 1 to {self.kb.max_party} guests, and tables can't be joined.")
        return size

    def check_date(self, day: str) -> str:
        try:
            d = date.fromisoformat(day)
        except ValueError:
            raise BusinessError("I couldn't read that date. Please send it like 3 January 2027.")
        limit = self.kb.policies["reservations"]["advance_booking_days"]
        if d < now().date():
            raise BusinessError("That date has already passed. Please choose a future date.")
        if d > now().date() + timedelta(days=limit):
            raise BusinessError(f"We take bookings up to {limit} days ahead. Please choose an earlier date.")
        return day

    def check_slot(self, day: str, time: str) -> datetime:
        self.check_date(day)
        try:
            start = datetime.fromisoformat(f"{day}T{time}").replace(tzinfo=TZ)
        except ValueError:
            raise BusinessError("I couldn't read that time. Please send it like 7:30 PM.")
        opens = self.kb.operations["opening_hours"][start.strftime("%A").lower()]["open"]
        last = self.kb.operations["reservation"]["last_start_time"]
        if start <= now():
            raise BusinessError("That time has already passed. Please choose a later time.")
        if not opens <= start.strftime("%H:%M") <= last:
            raise BusinessError(f"On {start:%A} bookings can start from {fmt_time(opens)} to {fmt_time(last)}. Please choose a time in that range.")
        return start

    def _start(self, r: dict) -> datetime:
        return datetime.fromisoformat(f"{r['date']}T{r['start_time'].zfill(5)}").replace(tzinfo=TZ)

    def _overlapping(self, start: datetime, skip: str | None = None) -> list[dict]:
        return [r for r in self.table.rows() if r["status"].lower() in ACTIVE and r["reservation_id"] != skip
                and self._start(r) < start + self.hold and start < self._start(r) + self.hold]

    def free_tables(self, day: str, time: str, party: int, skip: str | None = None) -> list[dict]:
        start = self.check_slot(day, time)
        self.check_party(party)
        busy = {int(r["table_no"]) for r in self._overlapping(start, skip)}
        return [t for t in self.kb.tables if t["capacity"] >= party and t["table_no"] not in busy]

    def alternatives(self, day: str, time: str, party: int, skip: str | None = None) -> list[tuple[str, str]]:
        base, found = datetime.fromisoformat(f"{day}T{time}"), []
        steps = [s * m for m in range(30, 241, 30) for s in (1, -1)] + [1440, 2880]
        for step in steps:
            t = base + timedelta(minutes=step)
            slot = (t.date().isoformat(), t.strftime("%H:%M"))
            if abs(step) < 1440 and slot[0] != day:
                continue
            try:
                if self.free_tables(*slot, party, skip):
                    found.append(slot)
            except BusinessError:
                continue
            if len(found) == 3:
                break
        return sorted(found)

    def choose_table(self, day: str, time: str, party: int, table_no: int | None = None, skip: str | None = None) -> dict:
        """Smallest free table, or the customer's own choice if it is big enough and free."""
        free = self.free_tables(day, time, party, skip)
        if table_no is not None:
            wanted = next((t for t in self.kb.tables if t["table_no"] == table_no), None)
            if not wanted:
                raise BusinessError(f"We don't have a table {table_no}. Our tables are numbered 1 to {len(self.kb.tables)}.")
            if wanted["capacity"] < party:
                raise BusinessError(f"Table {table_no} seats {wanted['capacity']}, which is too small for {party} guests.")
            if wanted in free:
                return wanted
            others = ", ".join(f"table {t['table_no']} (seats {t['capacity']})" for t in free)
            raise BusinessError(f"Table {table_no} is already booked at that time. " + (f"These are free: {others}." if others else self._full(day, time, party, skip)))
        if free:
            return free[0]
        raise BusinessError(self._full(day, time, party, skip))

    def _full(self, day, time, party, skip) -> str:
        alts = self.alternatives(day, time, party, skip)
        text = f"No table for {party} is free on {nice_date(day)} at {fmt_time(time)}, because each booking holds a table for 90 minutes. "
        return text + ("The nearest free times are " + "; ".join(f"{nice_date(d)} at {fmt_time(t)}" for d, t in alts) + ". Which would you like?"
                       if alts else "Please try another date.")

    def check_duplicate(self, day: str, time: str, email: str, skip: str | None = None) -> None:
        for r in self._overlapping(self.check_slot(day, time), skip):
            if r["email"].lower() == email.lower():
                raise BusinessError(f"You already have a table at that time: {r['reservation_id']}, table {r['table_no']} at {fmt_time(r['start_time'])}. "
                                    "I can change that booking for you, for example “change my table to number 3” or “move it to 8 PM”.")

    def create(self, d: dict) -> dict:
        email, name = clean_email(d["email"]), clean_name(d["name"])
        with LOCK:  # check and save together, so two people can't take the same table
            self.check_duplicate(d["date"], d["time"], email)
            t = self.choose_table(d["date"], d["time"], d["party"], d.get("table_no"))
            row = {"reservation_id": new_id("MR"), "name": name, "email": email, "date": d["date"], "start_time": d["time"],
                   "party_size": d["party"], "table_no": t["table_no"], "status": "confirmed"}
            self.table.add(row)
        return row

    def get(self, reservation_id: str, email: str) -> dict:
        for r in self.table.rows():
            if r["reservation_id"] == reservation_id.strip().upper() and r["email"].lower() == email.lower():
                return r
        raise BusinessError(NOT_FOUND)

    def start_of(self, reservation_id: str) -> datetime | None:
        return next((self._start(r) for r in self.table.rows() if r["reservation_id"] == reservation_id), None)

    def check_changeable(self, reservation_id: str, email: str, action: str = "changed") -> dict:
        r = self.get(reservation_id, email)
        hours = self.kb.policies["reservations"]["cancellation_notice_hours"]
        if r["status"].lower() not in ACTIVE:
            raise BusinessError(f"Reservation {r['reservation_id']} is already {r['status']}.")
        if self._start(r) - now() < timedelta(hours=hours):
            raise BusinessError(f"Reservation {r['reservation_id']} can't be {action} because we need {hours} hours' notice.")
        return r

    def modify(self, reservation_id: str, email: str, d: dict) -> dict:
        with LOCK:
            r = self.check_changeable(reservation_id, email)
            self.check_duplicate(d["date"], d["time"], r["email"], r["reservation_id"])
            t = self.choose_table(d["date"], d["time"], d["party"], d.get("table_no"), r["reservation_id"])
            changes = {"date": d["date"], "start_time": d["time"], "party_size": d["party"], "table_no": t["table_no"]}
            self.table.update("reservation_id", r["reservation_id"], changes)
        return {**r, **changes}

    def cancel(self, reservation_id: str, email: str) -> dict:
        with LOCK:
            r = self.check_changeable(reservation_id, email, "cancelled")
            self.table.update("reservation_id", r["reservation_id"], {"status": "cancelled"})
        return {**r, "status": "cancelled"}
