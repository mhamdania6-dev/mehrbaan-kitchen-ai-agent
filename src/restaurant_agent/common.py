"""Shared pieces: business errors, the restaurant clock, input checks and safe CSV storage."""
from __future__ import annotations

import csv
import os
import re
import secrets
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from email_validator import EmailNotValidError, validate_email

TZ = ZoneInfo("Asia/Karachi")
DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parents[2] / "data")
LOCK = threading.RLock()  # makes "check the table is free, then save" one atomic step
_started = datetime.now(TZ)


class BusinessError(ValueError):
    """A rule was broken. The message is safe to show to the customer."""


def now() -> datetime:
    """Karachi time. DEMO_NOW (e.g. 2026-12-31T19:00) lets you demo after closing time."""
    demo = os.getenv("DEMO_NOW", "").strip()
    if demo:
        return datetime.fromisoformat(demo).replace(tzinfo=TZ) + (datetime.now(TZ) - _started)
    return datetime.now(TZ)


def new_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(5).upper()}"


def clean_email(value: str) -> str:
    value = re.sub(r"\s*@\s*", "@", value.strip())
    try:
        return validate_email(value, check_deliverability=False).normalized.lower()
    except EmailNotValidError:
        raise BusinessError(f"“{value}” doesn't look like a valid email address. Please send it like name@gmail.com.")


def clean_name(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" .,\"'“”")
    if not 2 <= len(value) <= 60 or not re.fullmatch(r"[^\W\d_][^\d_@<>=|{}]*", value):
        raise BusinessError("Please give me a name using letters only.")
    return value


def clean_text(value: str, label: str, low: int, high: int) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) < low:
        raise BusinessError(f"Please give me a little more detail for the {label}.")
    return value[:high]


class CsvTable:
    def __init__(self, filename: str, columns: list[str], folder: Path | None = None):
        self.path, self.columns = (folder or DATA_DIR) / filename, columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or not self.path.stat().st_size:
            self._write([])

    def rows(self) -> list[dict]:
        with LOCK, self.path.open(encoding="utf-8-sig", newline="") as f:
            return [{k: self._plain(v or "") for k, v in r.items() if k} for r in csv.DictReader(f)]

    def add(self, row: dict) -> None:
        with LOCK:
            self._write(self.rows() + [row])

    def update(self, key: str, value: str, changes: dict) -> None:
        with LOCK:
            rows = self.rows()
            for r in rows:
                if r[key] == value:
                    r.update({k: str(v) for k, v in changes.items()})
            self._write(rows)

    def _write(self, rows: list[dict]) -> None:
        # Write a temp file, then swap it in, so a crash never leaves half a file.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, self.columns, extrasaction="ignore")
            w.writeheader()
            w.writerows({k: self._safe(v) for k, v in r.items()} for r in rows)
        os.replace(tmp, self.path)

    @staticmethod
    def _safe(v):  # stop Excel from running a cell as a formula
        v = str(v)
        return "'" + v if v[:1] in "=+-@" and v else v

    @staticmethod
    def _plain(v):
        return v[1:] if len(v) > 1 and v[0] == "'" and v[1] in "=+-@" else v


def minutes_since(iso: str) -> float:
    then = datetime.fromisoformat(iso)
    then = then if then.tzinfo else then.replace(tzinfo=TZ)
    return (now() - then) / timedelta(minutes=1)
