"""Mehrbaan Kitchen: Streamlit interface. Run with: streamlit run app.py"""
import hmac
import os
from datetime import time, timedelta

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # before the package loads, so it sees .env

from src.restaurant_agent.agent import is_configured  # noqa: E402
from src.restaurant_agent.common import BusinessError, clean_email, clean_name, now  # noqa: E402
from src.restaurant_agent.conversation_service import WELCOME, get_assistant, new_order_state, process_restaurant_chat  # noqa: E402
from src.restaurant_agent.knowledge import fmt_time, money  # noqa: E402
from src.restaurant_agent.order_service import STATUSES  # noqa: E402
from src.restaurant_agent.reservation_service import nice_date  # noqa: E402

st.set_page_config(page_title="Mehrbaan Kitchen | AI Restaurant Agent", page_icon="🍽️", layout="wide")
bot = get_assistant()
kb, ss = bot.kb, st.session_state
ss.setdefault("messages", [{"role": "assistant", "content": WELCOME}])
ss.setdefault("chat", new_order_state())
ss.setdefault("draft", {})

PAGES = ["Restaurant Chat", "Place an Order", "Book a Table", "Submit a Complaint", "My Orders & Bookings", "Admin"]
with st.sidebar:
    st.title("🍽️ Mehrbaan Kitchen")
    page = st.radio("Choose a service", PAGES)
    st.divider()
    if ss.chat.known:
        st.markdown("**Your IDs in this chat**")
        for record in ss.chat.known:
            st.code(record, language=None)
    today = kb.operations["opening_hours"][now().strftime("%A").lower()]
    st.markdown(f"**Today:** {fmt_time(today['open'])} – {fmt_time(today['close'])}")
    st.write(kb.restaurant["location"]["address"])
    st.caption("Powered by Pydantic AI and Groq" if is_configured() else "Basic mode: add GROQ_API_KEY to .env for full AI chat")
    if os.getenv("DEMO_NOW"):
        st.caption(f"Demo clock: {now():%d %b %Y, %I:%M %p}")


def send(text: str) -> None:
    ss.messages.append({"role": "user", "content": text})
    try:
        answer, ss.chat = process_restaurant_chat(text, ss.chat)
    except Exception:
        answer = "Sorry, something went wrong on our side. Nothing was saved. Please try again."
    ss.messages.append({"role": "assistant", "content": answer})


def confirm_box(kind: str, summary: str, save, label: str) -> None:
    """Review box shared by the forms. Nothing is saved until the button is pressed."""
    st.info(summary)
    yes, no = st.columns(2)
    if yes.button(label, type="primary", width="stretch"):
        try:
            ss.done = (kind, save())
            ss.draft.pop(kind, None)
        except BusinessError as e:
            st.error(str(e))
            return
        st.rerun()
    if no.button("Cancel", width="stretch"):
        ss.draft.pop(kind, None)
        st.rerun()


def show_done(kind: str) -> None:
    if ss.get("done", ("",))[0] == kind:
        st.success(ss.pop("done")[1])


if page == "Restaurant Chat":
    top, clear = st.columns([5, 1])
    top.subheader("Restaurant Assistant")
    if clear.button("Clear chat", width="stretch"):
        ss.messages, ss.chat = [{"role": "assistant", "content": WELCOME}], new_order_state()
        st.rerun()
    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    choices = ["Yes", "No"] if ss.chat.pending else ["Suggest a meal", "Show me the menu", "I want to place an order", "Book a table", "I have a complaint"]
    for col, choice in zip(st.columns(len(choices)), choices):
        if col.button(choice, width="stretch", key=f"quick_{choice}", type="primary" if choice == "Yes" else "secondary"):
            send(choice)
            st.rerun()
    if question := st.chat_input("Ask a question, order food, book a table..."):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("One moment..."):
            send(question)
        st.rerun()

elif page == "Place an Order":
    st.subheader("Place a Food Order")
    show_done("order")
    names = {i["name"]: i for i in kb.items.values() if i["available"]}
    picked = st.multiselect("Dishes", list(names), format_func=lambda n: f"{n} – {money(names[n]['price'])}")
    items = {names[n]["id"]: st.number_input(f"Quantity: {n}", 1, kb.delivery["maximum_quantity_per_item"], 1, key=f"q_{n}") for n in picked}
    with st.form("order_form"):
        a, b = st.columns(2)
        name, email = a.text_input("Name"), b.text_input("Email")
        area = st.selectbox("Delivery area", list(kb.areas), format_func=lambda x: f"{x} – {money(kb.areas[x]['fee'])}")
        address = st.text_area("Full address", placeholder="House 12, Street 4, Block 7")
        if st.form_submit_button("Check order", width="stretch"):
            ss.draft.pop("order", None)
            try:
                bot.orders.check_delivery_open()
                q = bot.orders.quote(items, area)
                if len(address.strip()) < 8:
                    raise BusinessError("Please enter your full delivery address.")
                ss.draft["order"] = ({"name": clean_name(name), "email": clean_email(email), "area": area, "address": f"{address.strip()}, {area}", "items": items}, q)
            except BusinessError as e:
                st.error(str(e))
    if "order" in ss.draft:
        d, q = ss.draft["order"]
        if d["items"] != items:
            st.warning("You changed the dishes. Press “Check order” again to see the new total.")
        else:
            lines = "\n".join(f"- {x['name']} × {x['quantity']} = {money(x['line_total'])}" for x in q["lines"])

            def save_order():
                r = bot.orders.create(d)
                return f"Order confirmed. Your Order ID is **{r['order_id']}**. Total {money(int(r['total']))}."
            confirm_box("order", f"**{d['name']}**, {d['email']}\n\n{d['address']}\n\n{lines}\n\nSubtotal {money(q['subtotal'])} + delivery {money(q['fee'])} = **{money(q['total'])}**", save_order, "Confirm order")

elif page == "Book a Table":
    st.subheader("Reserve a Table")
    show_done("reservation")
    with st.form("reservation_form"):
        a, b = st.columns(2)
        name, email = a.text_input("Name"), b.text_input("Email")
        days = kb.policies["reservations"]["advance_booking_days"]
        day = a.date_input("Date", now().date() + timedelta(days=1), min_value=now().date(), max_value=now().date() + timedelta(days=days))
        start = b.time_input("Time", time(19, 0), step=1800)
        party = a.number_input("Guests", 1, kb.max_party, 2)
        choice = b.selectbox("Table", [None] + [t["table_no"] for t in kb.tables], format_func=lambda n: "Best fit" if n is None else
                             next(f"Table {n} – seats {t['capacity']}, {t['section']}" for t in kb.tables if t["table_no"] == n))
        if st.form_submit_button("Check availability", width="stretch"):
            ss.draft.pop("reservation", None)
            try:
                d = {"name": clean_name(name), "email": clean_email(email), "date": day.isoformat(), "time": start.strftime("%H:%M"), "party": int(party), "table_no": choice}
                ss.draft["reservation"] = (d, bot.reservations.choose_table(d["date"], d["time"], d["party"], choice))
            except BusinessError as e:
                st.error(str(e))
    if "reservation" in ss.draft:
        d, table = ss.draft["reservation"]

        def save_booking():
            r = bot.reservations.create(d)
            return f"Table {r['table_no']} is booked. Your Reservation ID is **{r['reservation_id']}**."
        confirm_box("reservation", f"**{d['name']}**, {d['email']}\n\n{nice_date(d['date'])} at {fmt_time(d['time'])} for {d['party']}, held for 90 minutes\n\n"
                    f"Table {table['table_no']} – seats {table['capacity']}, {table['section']}", save_booking, "Confirm booking")

elif page == "Submit a Complaint":
    st.subheader("Submit a Complaint")
    show_done("complaint")
    with st.form("complaint_form"):
        a, b = st.columns(2)
        order_id, email = a.text_input("Order ID", placeholder="MK-..."), b.text_input("Email used for the order")
        text = st.text_area("What went wrong?")
        if st.form_submit_button("Check complaint", width="stretch"):
            ss.draft.pop("complaint", None)
            try:
                email = clean_email(email)
                order = bot._verified(ss.chat, bot.complaints.check, order_id.strip().upper(), email)
                if len(text.strip()) < 10:
                    raise BusinessError("Please describe the problem in a little more detail.")
                ss.draft["complaint"] = (order["order_id"], email, text.strip())
            except BusinessError as e:
                st.error(str(e))
    if "complaint" in ss.draft:
        c = ss.draft["complaint"]
        confirm_box("complaint", f"**Order:** {c[0]}\n\n{c[2]}", lambda: f"Complaint recorded. Your Complaint ID is **{bot.complaints.create(*c)['complaint_id']}**.", "Submit complaint")

elif page == "My Orders & Bookings":
    st.subheader("Track an Order or Booking")
    with st.form("track"):
        a, b = st.columns(2)
        record, email = a.text_input("Order or Reservation ID"), b.text_input("Email used for it")
        if st.form_submit_button("Find", width="stretch"):
            try:
                record = record.strip().upper()
                prefix = "MR" if record.startswith("MR") else "MK"
                st.info(bot._describe(prefix, bot._verified(ss.chat, bot._read(prefix), record, clean_email(email))))
            except BusinessError as e:
                st.error(str(e))
    st.caption("To change or cancel it, go to Restaurant Chat and say “cancel my order” or “change my booking”.")

else:
    st.subheader("Admin Dashboard")
    secret = os.getenv("ADMIN_PASSWORD", "")
    if not secret:
        st.info("Set ADMIN_PASSWORD in your .env file to turn on this page.")
        st.stop()
    typed = st.text_input("Password", type="password")
    if not hmac.compare_digest(typed.encode(), secret.encode()):
        if typed:
            st.error("Wrong password.")
        st.stop()
    orders, bookings, complaints = bot.orders.table.rows(), bot.reservations.table.rows(), bot.complaints.table.rows()
    for col, (label, value) in zip(st.columns(4), [
            ("Orders", len(orders)), ("Sales", money(sum(int(float(o["total"])) for o in orders if o["status"] != "cancelled"))),
            ("Active bookings", sum(r["status"] == "confirmed" for r in bookings)), ("Open complaints", sum(c["status"] == "open" for c in complaints))]):
        col.metric(label, value)
    for title, rows in (("Orders", orders), ("Reservations", bookings), ("Complaints", complaints)):
        st.markdown(f"#### {title}")
        st.dataframe(rows, width="stretch", hide_index=True)
    if orders:
        with st.form("status"):
            a, b = st.columns(2)
            which = a.selectbox("Order", [o["order_id"] for o in reversed(orders)])
            status = b.selectbox("New status", STATUSES)
            if st.form_submit_button("Update status"):
                bot.orders.table.update("order_id", which, {"status": status})
                st.rerun()
