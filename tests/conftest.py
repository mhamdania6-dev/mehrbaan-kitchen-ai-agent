import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["DEMO_NOW"] = "2026-12-30T19:00"  # Wednesday evening, restaurant open
os.environ["GROQ_API_KEY"] = ""  # tests never call the real API

from src.restaurant_agent.conversation_service import Assistant, State  # noqa: E402


class Chat:
    """Drives the assistant like a customer and gives access to the saved rows."""
    def __init__(self, folder, model=None):
        self.bot, self.state = Assistant(folder, model), State()

    def say(self, *messages):
        for m in messages:
            answer = self.bot.reply(m, self.state)
        return answer

    def new_customer(self):
        self.state = State()

    orders = property(lambda self: self.bot.orders.table.rows())
    bookings = property(lambda self: self.bot.reservations.table.rows())
    complaints = property(lambda self: self.bot.complaints.table.rows())


@pytest.fixture
def chat(tmp_path):
    return Chat(tmp_path)


@pytest.fixture
def clock(monkeypatch):
    """Move the restaurant clock."""
    return lambda value: monkeypatch.setenv("DEMO_NOW", value)
