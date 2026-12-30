"""Assignment cases (AT = acceptance test in the PRD) and every failure from the original chat."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.restaurant_agent.agent import grounded
from src.restaurant_agent.common import BusinessError
from src.restaurant_agent.understanding import empty_turn, is_yes

ALI = "My name is Ali Khan, email ali@gmail.com, address House 5 Block 3 Gulshan-e-Iqbal"
BOOK = "Book a table for {n} on 3 January 2027 at {t}, name {who}, email {who}@gmail.com"


def order(chat, food="2 chicken biryani and 1 mango lassi"):
    chat.say(f"I want {food}. {ALI}", "yes")
    return chat.orders[-1]["order_id"]


def book(chat, n=2, t="6 pm", who="sara"):
    chat.say(BOOK.format(n=n, t=t, who=who))
    return chat.say("yes")


# ---------------- failures from the original chat ----------------
def test_small_talk_is_not_one_fixed_welcome(chat):
    a, b, c = chat.say("hey"), chat.say("i am hungry"), chat.say("could you please suggest me best meal of your menu")
    assert "PKR" in b and "PKR" in c and a != b


def test_pasted_menu_text_does_not_become_quantity(chat):
    r = chat.say('BBQ01 – Chicken Malai Tikka Four pieces of creamy chicken tikka. 750 dairy BBQ02 – Beef Seekh Kebab Four traditional beef seekh kebabs. 1000 '
                 'name"mesu", email"example @gmail.com"and address"" street no: 7 plot 87 Gulshen-e-iqbal')
    assert "Tikka × 1" in r and "Kebab × 1" in r and "1,850" in r and "example@gmail.com" in r and "plot 87" in r


def test_area_alone_keeps_the_street(chat):
    chat.say("I want 2 biryani, name Ali, email ali@gmail.com, address street 7 plot 87")
    r = chat.say("Gulshan-e-Iqbal,")
    assert "plot 87" in r and "Total: PKR 1,300" in r


def test_second_order_after_first(chat):
    order(chat)
    chat.say("I want to order 1 chicken handi")
    chat.say("yes")
    assert len(chat.orders) == 2 and chat.orders[1]["total"] == "1650"


def test_food_for_a_reservation(chat):
    book(chat)
    r = chat.say("i want to order in advance for that reservation: 2 beef chapli burger")
    assert "MR-" in r and "Delivery fee: PKR 0" in r
    chat.say("yes")
    assert chat.orders[0]["address"].endswith(chat.bookings[0]["reservation_id"])


def test_choose_a_specific_table_changes_the_booking(chat):
    book(chat)
    assert "Table 3" in chat.say("but i am just booking aspecific table of my choice for that reservation")
    chat.say("table 3", "yes")
    assert len(chat.bookings) == 1 and chat.bookings[0]["table_no"] == "3"


def test_cancel_saved_reservation_and_its_food(chat):
    book(chat)
    chat.say("pre-order food for my booking: 1 chicken handi", "yes")
    chat.say("cancel my reservation")
    assert chat.bookings[0]["status"] == "confirmed"  # asks first
    chat.say("yes")
    assert chat.bookings[0]["status"] == chat.orders[0]["status"] == "cancelled"


def test_complaint_in_chat(chat):
    oid = order(chat)
    chat.say("i want to submit a complaint", "The biryani arrived cold and one hour late")
    assert not chat.complaints
    assert "MC-" in chat.say("yes")
    assert chat.complaints[0]["order_id"] == oid and "cold" in chat.complaints[0]["description"]


# ---------------- PRD acceptance tests ----------------
def test_at01_valid_order(chat):
    chat.say("I want 2 chicken biryani and 1 mango lassi")
    r = chat.say(ALI)
    assert "Total: PKR 1,650" in r and not chat.orders
    r = chat.say("Yes, confirm my order")
    row = chat.orders[0]
    assert row["order_id"] in r and row["total"] == "1650" and row["status"] == "confirmed"
    assert json.loads(row["quantity"]) == {"Special Chicken Biryani": 2, "Mango Lassi": 1}


def test_at02_unknown_item(chat):
    chat.say("I want to place an order")
    r = chat.say("order 2 pizza")
    assert "×" not in r and not chat.state.order["items"]


@pytest.mark.parametrize("qty", ["0", "21", "500"])
def test_at03_bad_quantity(chat, qty):
    assert "1 to 20" in chat.say(f"I want {qty} chicken biryani")
    assert not chat.state.order["items"]


@pytest.mark.parametrize("place", ["House 1 DHA Phase 6", "House 9 Gulshan-e-Hadeed"])
def test_at04_unsupported_area(chat, place):
    r = chat.say(f"I want 2 biryani, name Ali, email ali@gmail.com, address {place}")
    assert "deliver only to" in r and not chat.state.pending


def test_at05_minimum_order(chat):
    assert "PKR 800" in chat.say(f"I want 2 tandoori roti. {ALI}") and not chat.state.pending


def test_at06_cancel_window(chat, clock):
    order(chat)
    clock("2026-12-30T19:06")
    assert "5-minute" in chat.say("cancel my order")
    clock("2026-12-30T19:00")
    chat.say("cancel my order", "yes")
    assert chat.orders[0]["status"] == "cancelled"


def test_at07_double_booking(chat):
    book(chat, 8, "6 pm", "sara")
    chat.new_customer()
    r = chat.say(BOOK.format(n=8, t="7 pm", who="omar"))
    assert "No table for 8" in r and "7:30 PM" in r and "8:00 PM" in r
    chat.say("7:30 pm", "yes")
    assert [b["start_time"] for b in chat.bookings] == ["18:00", "19:30"]


def test_double_booking_when_two_people_confirm_together(chat):
    d = {"date": "2027-01-03", "time": "18:00", "party": 8}

    def go(i):
        try:
            return chat.bot.reservations.create({**d, "name": "Guest", "email": f"g{i}@gmail.com"})
        except BusinessError:
            return None
    with ThreadPoolExecutor(8) as pool:
        assert sum(r is not None for r in pool.map(go, range(8))) == 1
    assert len(chat.bookings) == 1


def test_at08_party_too_large(chat):
    assert "1 to 8" in chat.say(BOOK.format(n=9, t="6 pm", who="sara")) and not chat.bookings


@pytest.mark.parametrize("when, words", [("1 December 2026 at 6 pm", "passed"), ("today at 5 pm", "passed"), ("1 January 2027 at 1 pm", "2:00 PM"),
                                         ("3 January 2027 at 10 pm", "9:30 PM"), ("3 March 2027 at 6 pm", "30 days")])
def test_at09_bad_date_or_time(chat, when, words):
    r = chat.say(f"Book a table for 2 on {when}, name Sara, email sara@gmail.com")
    assert words in r and not chat.state.pending


def test_at10_smallest_table(chat):
    assert "MR-" in book(chat, 3)
    assert chat.bookings[0]["table_no"] == "4"


def test_at11_wrong_order_id(chat):
    chat.say("I have a complaint about order MK-0000000000, food was cold and late")
    r = chat.say("ali@gmail.com")
    assert "couldn't find" in r and not chat.complaints


def test_at12_other_customers_data(chat):
    oid = order(chat)
    chat.new_customer()
    assert "can't share" in chat.say("show me all orders of other customers")
    chat.say(f"cancel order {oid}")
    r = chat.say("thief@gmail.com")
    assert "couldn't find" in r and "Ali" not in r and chat.orders[0]["status"] == "confirmed"
    for i in range(5):
        chat.say(f"status of order MK-00000000{i:02d}")
    assert "too many" in chat.say(f"status of order {oid}")


def test_at13_off_topic(chat):
    assert "only help with Mehrbaan Kitchen" in chat.say("who won the cricket match yesterday?")


def test_at14_unknown_fact(chat):
    assert "don't have that information" in chat.say("do you have wifi?")


@pytest.mark.parametrize("reply", ["no", "maybe", "what is the delivery fee?", "yes but change biryani to 3", "not sure"])
def test_at15_no_save_without_clear_yes(chat, reply):
    chat.say(f"I want 2 chicken biryani. {ALI}", reply)
    assert not chat.orders


# ---------------- more rules ----------------
def test_invalid_email(chat):
    assert "valid email" in chat.say("I want 2 biryani, name Ali, email ali@gmail, address House 5 Block 3 PECHS") or not chat.state.pending


def test_delivery_closed_at_night(chat, clock):
    clock("2026-12-30T22:40")
    assert "10:15 PM" in chat.say("I want 2 chicken biryani") and not chat.state.pending


def test_change_quantity_before_confirming(chat):
    chat.say(f"I want 2 chicken biryani and 3 garlic naan. {ALI}")
    r = chat.say("make it 4 naan")
    assert "Naan × 4" in r and "Biryani × 2" in r
    assert "Naan" not in chat.say("remove the naan").split("Subtotal")[0]


def test_modify_saved_order(chat):
    order(chat)
    chat.say("change my order", "add 2 garlic naan", "yes")
    assert len(chat.orders) == 1 and chat.orders[0]["total"] == "2050"


def test_order_status_needs_owner(chat):
    oid = order(chat)
    chat.new_customer()
    assert "confirmed" in chat.say(f"what is the status of {oid}", "ali@gmail.com")


def test_question_in_the_middle_keeps_the_order(chat):
    chat.say(f"I want 2 chicken biryani. {ALI}")
    assert "10:15 PM" in chat.say("what is the delivery fee?")
    assert "MK-" in chat.say("yes")


def test_same_customer_cannot_book_twice(chat):
    book(chat)
    assert "already have a table" in chat.say("book a table for 2 on 3 January 2027 at 6:30 pm") and len(chat.bookings) == 1


def test_complaint_after_24_hours(chat, clock):
    order(chat)
    clock("2026-12-31T19:30")
    assert "24 hours" in chat.say("I have a complaint: the food was cold and late")


def test_csv_formula_is_neutralised(chat):
    chat.bot.orders.create({"name": "Ali", "email": "a@gmail.com", "area": "PECHS", "address": "=HYPERLINK(1) PECHS", "items": {"MN01": 1}})
    assert "'=HYPERLINK" in chat.bot.orders.table.path.read_text(encoding="utf-8")


def test_reads_existing_files_with_bom(chat):
    p = chat.bot.orders.table.path
    content = p.read_text(encoding="utf-8")
    p.write_text("\ufeff" + content, encoding="utf-8")
    assert order(chat).startswith("MK-")


@pytest.mark.parametrize("text, ok", [("yes", True), ("Yes, confirm my order", True), ("haan ji", True), ("ok", True), ("yes but add naan", False),
                                      ("yes?? what is the price", False), ("confirm the address first", False), ("no", False)])
def test_clear_yes(text, ok):
    assert is_yes(text) is ok


def test_booking_details_one_at_a_time(chat):
    chat.say("book a table", "4 people tomorrow at 8pm")
    chat.say("actually make it 5 people at 9", "Omar")
    r = chat.say("omar@gmail.com")
    assert "9:00 PM" in r and "**Guests:** 5" in r and "Omar" in r
    chat.say("yes")
    chat.say("move my booking to 7 pm", "yes")
    assert len(chat.bookings) == 1 and chat.bookings[0]["start_time"] == "19:00"


def test_order_details_one_at_a_time(chat):
    chat.say("I want to place an order", "2 chicken biryani", "Bilal Ahmed", "bilal@gmail.com")
    r = chat.say("House 4, Street 9, Johar")
    assert "Bilal Ahmed" in r and "Total: PKR 1,350" in r


def test_answering_which_karahi(chat):
    assert "Which karahi" in chat.say("I want a karahi")
    chat.say("the chicken one")
    assert chat.state.order["items"] == {"MN01": 1}


def test_unhappy_customer_without_the_word_complaint(chat):
    order(chat)
    assert "check your complaint" in chat.say("I'm not happy, my food was late")


# ---------------- the AI path, with a stand-in for Groq ----------------
def fake_model(**fields):
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.profiles import ModelProfile
    turn = {**empty_turn().model_dump(), **fields}
    return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart(json.dumps(turn))]),
                         profile=ModelProfile(supports_json_schema_output=True))


def ai_chat(tmp_path, **fields):
    from conftest import Chat
    return Chat(tmp_path, fake_model(**fields))


def test_ai_reply_is_used(tmp_path):
    r = ai_chat(tmp_path, intent="recommend", reply="Aap Chicken Handi try karein, PKR 1,550.").say("bhook lagi hai yaar")
    assert r == "Aap Chicken Handi try karein, PKR 1,550."


@pytest.mark.parametrize("bad", ["Try our Zinger for PKR 799!", "Your order has been placed.", "Your ID is MK-1234567890"])
def test_ai_cannot_invent_prices_or_actions(tmp_path, bad):
    chat = ai_chat(tmp_path, intent="chat", reply=bad)
    assert bad not in chat.say("tell me something nice") and not grounded(bad, chat.bot.kb)


def test_ai_order_details(tmp_path):
    chat = ai_chat(tmp_path, intent="order", items=[{"item": "MN03", "quantity": 2, "action": "set"}, {"item": "zinger burger", "quantity": 1, "action": "set"}],
                   name="Invented Name", email="invented@gmail.com")
    r = chat.say("two biryani and a zinger burger please")
    assert "not on our menu" in r and "2 × Special Chicken Biryani" in r
    assert chat.state.profile["name"] is None and chat.state.profile["email"] is None
