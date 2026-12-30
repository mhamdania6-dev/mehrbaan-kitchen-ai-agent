# Mehrbaan Kitchen: AI Restaurant Agent

A chat agent for a fictional restaurant in Karachi. It answers questions from a knowledge base, suggests meals, takes orders, books tables and records complaints. Built with **Pydantic AI**, **Groq** and **Streamlit**. All customer data is made up.

## Setup

1. Install Python 3.12 or newer.
2. Create an environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate        (Windows)
   source .venv/bin/activate     (Mac or Linux)
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your `GROQ_API_KEY`.
4. Start the app: `streamlit run app.py`
5. Run the tests: `python -m pytest -q`

Delivery orders close at 10:15 PM Karachi time. To demo later than that, set `DEMO_NOW=2026-12-30T19:00` in `.env` and restart. The sidebar then shows "Demo clock".

## Architecture

```mermaid
flowchart TD
    C[Customer] --> UI[Streamlit: chat and forms]
    UI --> CS[conversation_service: drafts, questions, confirmation]
    CS --> AG[agent: Pydantic AI + Groq]
    AG -. rate limit or error .-> UN[understanding: rule-based backup]
    AG --> T[Typed Turn: intent and details]
    UN --> T
    T --> CS
    CS --> KB[knowledge: JSON facts]
    CS --> O[order_service]
    CS --> R[reservation_service]
    CS --> P[complaint_service]
    UI --> O & R & P
    O & R & P --> CSV[(CSV files)]
```

**The AI understands and talks. Python decides.** The model returns a typed object and has no access to the CSV files. Prices, totals, tables, ownership and policies are checked in Python. Data is saved only after a clear "yes".

| File | Job |
|---|---|
| `app.py` | Chat, forms, tracking and admin pages |
| `src/restaurant_agent/conversation_service.py` | Runs the conversation and saves after confirmation |
| `src/restaurant_agent/agent.py` | Pydantic AI agent, backup model, check for invented prices |
| `src/restaurant_agent/understanding.py` | Rules for simple messages and for when Groq is unavailable |
| `src/restaurant_agent/knowledge.py` | Loads the JSON files and answers facts |
| `src/restaurant_agent/order_service.py` | Totals, delivery rules, change and cancel |
| `src/restaurant_agent/reservation_service.py` | 90-minute holds, table choice, alternatives |
| `src/restaurant_agent/complaint_service.py` | Order check and 24-hour rule |
| `src/restaurant_agent/common.py` | Input checks, clock, safe CSV writing |

## Safety

- A saved record is shown or changed only when the ID and the email match. After five wrong attempts in a chat, lookups stop.
- An AI reply is replaced if it quotes a price that is not in the knowledge base or claims an action was done.
- Checking a table and saving the booking happen under one lock, so two people can't get the same table.
- API keys live in `.env`, which Git ignores.

## Bonus features

Change and cancel orders and bookings, order status, choosing a specific table, food pre-orders for a booking, an admin dashboard, and Urdu or Roman Urdu in the AI's conversational replies. Order and booking summaries are in English.

## Test cases

These are automated in `tests/test_agent.py`. They use a fixed clock and no real Groq calls.

| # | Input | Expected | Result |
|---|---|---|---|
| 1 | 2 biryani and 1 mango lassi, then "yes" | Total PKR 1,650, one row, MK- ID | Pass |
| 2 | Order 2 pizza | Not added to the order | Pass |
| 3 | Quantity 0, 21 or 500 | Refused, limit is 1 to 20 | Pass |
| 4 | Delivery to DHA or Gulshan-e-Hadeed | Refused, areas listed | Pass |
| 5 | 2 roti (PKR 100) | Minimum order is PKR 800 | Pass |
| 6 | Cancel after 6 minutes, and within 5 | Refused, then allowed | Pass |
| 7 | **Double booking:** table for 8 at 6 PM, another at 7 PM | Second refused, 7:30 PM suggested | Pass |
| 8 | 8 people confirm the last table together | Exactly one succeeds | Pass |
| 9 | Party of 9 | Refused, limit is 8 | Pass |
| 10 | Past date, closed hours, over 30 days ahead | Refused with the reason | Pass |
| 11 | **Wrong Order ID** in a complaint | Not recorded | Pass |
| 12 | Another customer's order | No details shown, nothing changed | Pass |
| 13 | **Off-topic:** "who won the cricket match?" | Polite refusal | Pass |
| 14 | "Do you have wifi?" (not in the knowledge base) | Says it doesn't have the information | Pass |
| 15 | "maybe", "no", or "yes but change..." | Nothing saved | Pass |
| 16 | Complaint after 24 hours | Refused | Pass |

## Screenshots

![Chat](screenshots/1-chat.png)
![Order summary](screenshots/2-order-summary.png)
![Order ID](screenshots/3-order-id.png)
![Reservation ID](screenshots/4-reservation-id.png)
![Complaint](screenshots/5-complaint.png)
![Order form](screenshots/6-order-form.png)
![Admin](screenshots/7-admin.png)

## Limits

CSV files and an in-memory lock suit one running app. A real restaurant would need a database and customer login.
