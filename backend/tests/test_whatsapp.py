"""Sending a WhatsApp message only after it has been read back and approved.

Nothing here touches the real WhatsApp, contacts or screen: the screen helper,
the contact lookup and the model are all stand-ins.
"""
import asyncio

import pytest

from agent import brain, router, sending
from storage.conversation import ConversationStorage
from tools import hands, messaging

APPS = ["Calculator", "Notes", "Safari", "WhatsApp"]


# --- Understanding the request ----------------------------------------------

@pytest.mark.parametrize("spoken,contact", [
    ("send your introduction to Asha on WhatsApp", "Asha"),
    ("Send an introduction to Rohan Mehta", "Rohan Mehta"),
    ("introduce yourself to Devika on whatsapp", "Devika"),
])
def test_introduction_requests(spoken, contact):
    assert router.fast_intents(spoken, [], APPS) == [{"tool": "whatsapp_intro", "args": {"contact": contact}}]


@pytest.mark.parametrize("spoken,contact,brief", [
    ("send Asha a whatsapp message asking about the meeting", "Asha", "asking about the meeting"),
    ("Send a message to Rohan on WhatsApp inviting him to lunch", "Rohan", "inviting him to lunch"),
    ("message Devika about the project deadline", "Devika", "about the project deadline"),
    ("send my project partner a message asking for the slides", "my project partner", "asking for the slides"),
])
def test_written_message_requests(spoken, contact, brief):
    assert router.fast_intents(spoken, [], APPS) == [
        {"tool": "whatsapp_write", "args": {"contact": contact, "brief": brief}}]


@pytest.mark.parametrize("spoken", [
    "Introduce yourself!", "send an email to Asha asking about the meeting", "send me a message about it",
    "write a message to my professor asking for leave",
])
def test_not_written_messages(spoken):
    assert router.send_intent(spoken) is None


def test_plain_messages_still_carry_the_words():
    assert router.fast_intents("message Asha saying see you at five", [], APPS) == [
        {"tool": "whatsapp_message", "args": {"contact": "Asha", "message": "See you at five"}}]


@pytest.mark.parametrize("said", ["yes", "Yes.", "send it", "Send the message", "send that", "go ahead",
                                  "confirm", "Jarvis, yes", "Jarvis send it", "yes, send it"])
def test_agreement(said):
    assert sending.is_yes(said) and not sending.is_no(said)


@pytest.mark.parametrize("said", ["no", "cancel", "Cancel the message.", "don't send it", "never mind", "stop"])
def test_refusal(said):
    assert sending.is_no(said) and not sending.is_yes(said)


@pytest.mark.parametrize("said", ["yes send it to Rohan instead", "send it later", "what time is it",
                                  "ok", "okay", "sure", "do it", "yes please", "yeah"])
def test_other_words_are_neither(said):
    assert not sending.is_yes(said)


def test_message_text_is_one_safe_line():
    # A typed line break would press Return in WhatsApp and send early.
    assert sending.clean_text('"Hi\nthere\r\n\tfriend"') == "Hi there friend"
    assert len(sending.clean_text("a " * 500)) <= 400


def test_introduction_is_fixed():
    first = sending.introduction("Asha Rao", "Kiran")
    assert first == sending.introduction("Asha Rao", "Kiran")
    assert first.startswith("Hello Asha, this is JARVIS, Kiran's personal assistant.")
    assert "\n" not in first and sending.clean_text(first) == first


def test_held_message_is_single_use_and_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sending.time, "monotonic", lambda: now[0])
    sending.hold("c1", "Asha", "919000000001", "Hi")
    assert sending.waiting("c1")
    first = sending.take("c1")
    assert first["text"] == "Hi" and not first["expired"]
    assert sending.take("c1") is None
    sending.hold("c1", "Asha", "919000000001", "Hi")
    now[0] += 89
    assert sending.waiting("c1")
    now[0] += 2
    assert not sending.waiting("c1") and sending.take("c1")["expired"]


# --- Reading WhatsApp -------------------------------------------------------

def chat_state(header="Asha Rao", draft="", role="AXTextArea", secure=False, title="WhatsApp"):
    texts = [{"text": title, "title": True},
             {"text": "Asha Rao", "x": 100, "y": 120},           # the chat list, left of the box
             {"text": "Rohan", "x": 100, "y": 180}]
    if header:
        texts.append({"text": header, "x": 600, "y": 60})
    texts.append({"text": "a message far down the chat", "x": 600, "y": 500})
    return {"success": True, "focused": {"role": role, "secure": secure, "value": draft,
                                         "x": 400, "y": 700, "w": 600, "h": 40},
            "window": {"x": 0, "y": 0, "width": 1000, "height": 800}, "texts": texts}


def test_chat_header_ignores_the_chat_list():
    assert "Asha Rao" in hands.chat_header(chat_state())
    assert not hands.chat_is_with(chat_state(header="Rohan"), "Asha Rao", "919000000001")
    assert hands.chat_is_with(chat_state(header="‎asha  rao"), "Asha Rao", "919000000001")
    assert not hands.chat_is_with(chat_state(header="Asha"), "Asha Rao", "919000000001")
    assert hands.chat_is_with(chat_state(header="+91 90000 00001"), "Asha Rao", "919000000001")
    assert not hands.chat_is_with(chat_state(header="+91 90000 00002"), "Asha Rao", "919000000001")
    assert not hands.chat_is_with(chat_state(header=""), "Asha Rao", "919000000001")


def test_draft_is_read_only_from_a_plain_text_box():
    assert hands.draft_in(chat_state(draft="Hi‎ ")) == "Hi"
    assert hands.draft_in(chat_state(draft="Hi", secure=True)) is None
    assert hands.draft_in(chat_state(draft="Hi", role="AXButton")) is None
    empty = chat_state(draft="Type a message")
    empty["focused"]["placeholder"] = "Type a message"
    assert hands.draft_in(empty) == ""


class FakeWhatsApp:
    """The screen helper, with WhatsApp's chat and message box held in memory."""

    def __init__(self, header="Asha Rao", draft="", front=7, mangle=None, sends=True):
        self.header, self.draft, self.front, self.mangle, self.sends = header, draft, front, mangle, sends
        self.calls = []
        self.typed_role = "AXTextArea"

    def __call__(self, command, **payload):
        self.calls.append((command, payload.get("keys") or payload.get("text")))
        if command == "status":
            return {"success": True, "trusted": True}
        if command == "windows":
            return {"success": True, "front_pid": self.front,
                    "windows": [{"app": "‎WhatsApp", "pid": 7, "id": 1, "x": 0, "y": 0,
                                 "width": 1000, "height": 800}]}
        if command == "chat":
            return chat_state(header=self.header, draft=self.draft, role=self.typed_role)
        if command == "type":
            self.draft += self.mangle(payload["text"]) if self.mangle else payload["text"]
        elif command == "key":
            if payload["keys"] == "delete":
                self.draft = ""
            elif payload["keys"] == "return" and self.sends:
                self.draft = ""
        return {"success": True}

    def did(self, command):
        return [value for name, value in self.calls if name == command]


@pytest.fixture
def screen(monkeypatch):
    fake = FakeWhatsApp()
    monkeypatch.setattr(hands, "_helper", fake)
    monkeypatch.setattr(hands, "target", lambda app="": {"app": "WhatsApp", "pid": 7})
    monkeypatch.setattr(hands, "_open_url", lambda url: fake.calls.append(("open", url)))
    monkeypatch.setattr(hands.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(hands, "_typed", {})
    hands.claim()
    return fake


def test_draft_is_typed_into_the_right_chat_after_emptying_the_box(screen):
    screen.draft = "an old draft"
    result = hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "Hello there")
    assert result == {"success": True, "draft": "Hello there", "app": "WhatsApp", "replaced_draft": True}
    assert ("open", "whatsapp://send?phone=919000000001") in screen.calls
    assert screen.did("key") == ["cmd+a", "delete"] and screen.did("type") == ["Hello there"]
    assert "return" not in screen.did("key")


def test_draft_stops_in_the_wrong_chat(screen):
    screen.header = "Rohan"
    result = hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and "Nothing was sent" in result["error"]
    assert screen.did("type") == [] and screen.did("key") == []


def test_draft_stops_when_the_box_holds_something_else(screen):
    screen.mangle = lambda text: text + " extra"
    result = hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and "Nothing was sent" in result["error"]


def test_smart_quotes_are_approved_as_they_appear(screen):
    screen.mangle = lambda text: text.replace("'", "’")
    result = hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "I'm late")
    assert result["success"] and result["draft"] == "I’m late"


@pytest.mark.parametrize("text", ["", "two\nlines", "x" * 501])
def test_draft_refuses_unsafe_text(screen, text):
    assert not hands.prepare_whatsapp_draft("Asha Rao", "919000000001", text)["success"]
    assert screen.did("type") == []


def test_draft_needs_a_real_number(screen):
    assert not hands.prepare_whatsapp_draft("Asha Rao", "12ab", "Hi")["success"]
    assert screen.calls == []


def test_send_presses_return_once_and_checks_the_box_emptied(screen):
    screen.draft = "Hello"
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert result["success"] and result["sent"] and screen.did("key") == ["return"]


@pytest.mark.parametrize("change,code", [
    ({"header": "Rohan"}, "wrong_chat"),
    ({"draft": "Hello!"}, "mismatch"),
    ({"draft": ""}, "mismatch"),
    ({"front": 99}, "not_front"),
])
def test_send_refuses_when_anything_changed(screen, change, code):
    screen.draft = "Hello"
    for key, value in change.items():
        setattr(screen, key, value)
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and result["code"] == code and screen.did("key") == []


def test_send_refuses_outside_a_text_box(screen):
    screen.draft = "Hello"
    screen.typed_role = "AXButton"
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and screen.did("key") == []


def test_send_does_not_claim_success_if_the_text_stays(screen):
    screen.draft, screen.sends = "Hello", False
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and result["error"] == hands.UNCONFIRMED


def test_send_stops_when_the_task_was_halted(screen):
    screen.draft = "Hello"
    hands.halt()
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and screen.did("key") == []


def test_cancel_clears_only_the_text_jarvis_typed(screen):
    screen.draft = "the user's own words"
    assert not hands.clear_whatsapp_draft("Asha Rao", "919000000001", "Hello")["success"]
    assert screen.draft == "the user's own words"
    screen.draft = "Hello"
    assert hands.clear_whatsapp_draft("Asha Rao", "919000000001", "Hello")["success"]
    assert screen.draft == ""


def test_generic_sending_is_still_refused(monkeypatch):
    assert hands.risk_of("WhatsApp", "Send") == "refuse"
    monkeypatch.setattr(hands, "_helper", FakeWhatsApp())
    monkeypatch.setattr(hands, "target", lambda app="": {"app": "WhatsApp", "pid": 7})
    assert not hands.press_keys("return", "WhatsApp")["success"]


def test_the_chat_reader_refuses_other_apps_in_the_helper_source():
    source = (hands._SOURCE_DIR / "main.swift").read_text()
    body = source[source.index('case "chat":'):source.index('case "click":')]
    assert "isWhatsApp" in body and "refused" in body
    reader = source[source.index("func chat(pid"):source.index("// MARK: - Smooth scrolling")]
    assert reader.index("isSecure(element)") < reader.index("kAXValueAttribute")
    assert "print(" not in reader and "NSLog" not in reader


# --- The conversation -------------------------------------------------------

class Model:
    def __init__(self, written="Are we still meeting at four?"):
        self.written = written

    async def chat_json(self, *args, **kwargs):
        raise AssertionError("no routing decision should need the model")

    async def stream_chat(self, messages, options=None, model=None):
        yield self.written


class NoTasks:
    def list_tasks(self, **kwargs):
        return []


@pytest.fixture
def flow(monkeypatch, tmp_path):
    record = {"resolved": [], "typed": [], "sent": [], "cleared": []}
    monkeypatch.setattr(router, "installed_apps", lambda *a, **k: APPS)
    monkeypatch.setattr(messaging, "resolve_contact", lambda name: record["resolved"].append(name) or {
        "success": True, "name": "Asha Rao", "number": "919000000001"})
    monkeypatch.setattr(hands, "prepare_whatsapp_draft", lambda contact, number, text: record["typed"].append(
        text) or {"success": True, "draft": text, "app": "WhatsApp"})
    monkeypatch.setattr(hands, "send_whatsapp_draft", lambda contact, number, text: record["sent"].append(
        (contact, number, text)) or {"success": True, "sent": True, "message": f"Sent to {contact}."})
    monkeypatch.setattr(hands, "clear_whatsapp_draft", lambda contact, number, text: record["cleared"].append(
        text) or {"success": True})
    sending._held.clear()

    def make(facts=(), model=None):
        def forbidden(**kwargs):
            raise AssertionError("the tool-using agent must not run here")
        return brain.Brain(model or Model(), forbidden, forbidden, ConversationStorage(tmp_path / "c.db"),
                           NoTasks(), None, list(facts), [], "")

    def say(agent, text, conv="w"):
        async def run():
            return [event async for event in agent.respond(text, conv)]
        return asyncio.run(run())

    return record, make, say


def spoken(events):
    return "".join(e["text"] for e in events if e["type"] == "delta")


def test_message_is_read_back_then_sent_on_yes(flow):
    record, make, say = flow
    events = say(make(), "Jarvis, message Asha saying see you at five")
    assert {"type": "approval", "kind": "message"} in events
    assert "See you at five" in spoken(events) and record["sent"] == []
    assert "send it" not in spoken(events).lower() and "yes" not in spoken(events).lower()
    events = say(make(), "send it")
    assert record["sent"] == [("Asha Rao", "919000000001", "See you at five")]
    assert "Sent to Asha Rao" in spoken(events)
    # Used once only.
    events = say(make(), "send it")
    assert len(record["sent"]) == 1 and "Nothing is waiting" in spoken(events)


def test_any_other_request_drops_the_message(flow):
    record, make, say = flow
    say(make(), "message Asha saying hi")
    say(make(), "what time is it")
    say(make(), "yes")
    assert record["sent"] == []


def test_cancel_clears_the_box(flow):
    record, make, say = flow
    say(make(), "message Asha saying hi")
    events = say(make(), "cancel")
    assert record["sent"] == [] and record["cleared"] == ["Hi"] and "Nothing was sent" in spoken(events)


def test_late_yes_does_not_send(flow, monkeypatch):
    record, make, say = flow
    say(make(), "message Asha saying hi")
    held = sending._held["w"]
    held["expires"] -= 120
    events = say(make(), "yes")
    assert record["sent"] == [] and "too long" in spoken(events)


def test_introduction_uses_the_template_without_the_model(flow):
    record, make, say = flow

    class Silent(Model):
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("the introduction is fixed text")
            yield ""

    events = say(make(["My name is Kiran"], Silent()), "send your introduction to Asha on WhatsApp")
    assert record["typed"] == [sending.introduction("Asha Rao", "Kiran")]
    assert record["typed"][0] in spoken(events)


def test_written_message_is_shown_in_full_before_approval(flow):
    record, make, say = flow
    events = say(make(model=Model("Are we still\nmeeting at four?")),
                 "send Asha a whatsapp message asking about the meeting")
    assert record["typed"] == ["Are we still meeting at four?"]
    assert "Are we still meeting at four?" in spoken(events) and record["sent"] == []


def test_written_message_with_a_placeholder_is_not_typed(flow):
    record, make, say = flow
    say(make(model=Model("Hi, it's [Your Name] here.")), "send Asha a whatsapp message asking about the meeting")
    assert record["typed"] == [] and not sending.waiting("w")


def test_failed_typing_leaves_nothing_to_approve(flow, monkeypatch):
    record, make, say = flow
    monkeypatch.setattr(hands, "prepare_whatsapp_draft", lambda *a: {"success": False, "error": "Wrong chat."})
    events = say(make(), "message Asha saying hi")
    assert not any(e["type"] == "approval" for e in events) and not sending.waiting("w")


def test_people_from_memory_are_messaged_by_relation(flow):
    record, make, say = flow
    say(make(["Asha is my project partner"]), "message my project partner saying hi")
    assert record["resolved"] == ["Asha"]


def test_unknown_relation_is_asked_about(flow):
    record, make, say = flow
    events = say(make(), "send my project partner a message asking for the slides")
    assert record["resolved"] == [] and "do not know who your project partner is" in spoken(events)


def test_the_agent_tool_still_only_drafts():
    # The tool the model may call is unchanged: it never sends.
    import inspect

    from tools import jarvis_tools
    assert not hasattr(messaging, "hands")
    code = inspect.getsource(jarvis_tools).split('"""', 2)[2]
    assert "send_whatsapp_draft" not in code


def test_a_relation_is_only_replaced_where_it_names_who_to_message(flow, monkeypatch):
    record, make, say = flow
    agent = make(["Rohan is my project partner", "Meera is my sister"])
    assert agent._with_people("message Asha saying my project partner is sick") == \
        "message Asha saying my project partner is sick"
    assert agent._with_people("tell me about my sister") == "tell me about my sister"
    assert agent._with_people("message my sister saying hi") == "message Meera saying hi"
    searched = []

    async def search(request, conv, said=""):
        searched.append(request)
        yield {"type": "route", "route": "search"}

    monkeypatch.setattr(agent, "_search", search)
    monkeypatch.setattr(agent, "_chat", search)
    monkeypatch.setattr(agent, "_act", search)
    say(agent, "tell me about my sister")
    assert all("Meera" not in request for request in searched)


# --- Review fixes ------------------------------------------------------------

@pytest.mark.parametrize("header", ["Asha", "Asha Rao Kumar", "Asha, Rohan, +91 90000 00001",
                                    "+91 90000, 00001", "90000 00001 online"])
def test_only_a_whole_name_or_number_identifies_the_chat(header):
    assert not hands.chat_is_with(chat_state(header=header), "Asha Rao", "919000000001")


@pytest.mark.parametrize("change", [{"search": True}, {"placeholder": "Search"}, {"x": 80, "w": 250}, {"w": None}])
def test_a_search_field_or_left_column_box_is_never_the_message_box(change):
    chat = chat_state(draft="Hi")
    chat["focused"].update(change)
    assert hands.draft_in(chat) is None
    assert not hands.chat_is_with(chat, "Asha Rao", "919000000001")


@pytest.fixture
def contacts(monkeypatch):
    def use(saved, address=()):
        monkeypatch.setattr(messaging, "saved_contacts", lambda: dict(saved))
        monkeypatch.setattr(messaging, "_address_book", lambda name: [
            {"name": n, "phones": [{"label": "mobile", "value": v}]} for n, v in address])
    return use


def test_sending_needs_an_exact_full_or_first_name(contacts):
    contacts({"Natasha Iyer": "+91 90000 00005", "Karthik Rao": "+91 90000 00006"})
    for said in ("Asha", "Kartika", "Natash", "Iyer"):
        assert not messaging.resolve_contact(said)["success"], said
    assert messaging.resolve_contact("Asha")["error"] == "Did you mean Natasha Iyer? Say the full name."
    assert messaging.resolve_contact("Natasha")["name"] == "Natasha Iyer"
    assert messaging.resolve_contact("Kartik")["name"] == "Karthik Rao"
    # A loose saved match must not hide an exact one in Contacts.
    contacts({"Natasha Iyer": "+91 90000 00005"}, [("Asha Rao", "+91 90000 00001")])
    assert messaging.resolve_contact("Asha")["name"] == "Asha Rao"
    contacts({}, [("Asha Rao", "+91 90000 00001"), ("Asha Menon", "+91 90000 00002")])
    assert "several people" in messaging.resolve_contact("Asha")["error"]


def test_a_replaced_draft_is_reported_only_when_it_was_not_jarvis_own(screen):
    assert "replaced_draft" not in hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "First")
    assert "replaced_draft" not in hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "Second")
    screen.draft = "private words"
    assert hands.prepare_whatsapp_draft("Asha Rao", "919000000001", "Third")["replaced_draft"]


def test_read_back_mentions_a_replaced_draft(flow, monkeypatch):
    record, make, say = flow
    monkeypatch.setattr(hands, "prepare_whatsapp_draft", lambda c, n, text: {
        "success": True, "draft": text, "replaced_draft": True})
    assert "I replaced an unsent draft that was there." in spoken(say(make(), "message Asha saying hi"))


@pytest.mark.parametrize("failure", ["helper", "chat_changed"])
def test_every_failure_after_return_says_it_is_unconfirmed(screen, monkeypatch, failure):
    screen.draft = "Hello"

    def helper(command, **payload):
        if command == "key":
            if failure == "helper":
                raise hands.HandsError("My screen helper did not respond.")
            screen(command, **payload)
            screen.header = "Rohan"
            return {"success": True}
        return screen(command, **payload)

    monkeypatch.setattr(hands, "_helper", helper)
    result = hands.send_whatsapp_draft("Asha Rao", "919000000001", "Hello")
    assert not result["success"] and result["error"] == hands.UNCONFIRMED


def test_an_interrupted_send_is_still_recorded(flow):
    record, make, say = flow
    agent = make()
    say(agent, "message Asha saying hi")

    async def run():
        events = agent.respond("send it", "w")
        async for event in events:
            if event["type"] == "tool":       # Return has been pressed
                break
        await events.aclose()

    asyncio.run(run())
    assert agent.conversations.get_bounded_history(conversation_id="w")[-1]["content"] == "Sent to Asha Rao."


# --- said without naming the app, or completed from the turn before ---------------

def test_an_introduction_is_understood_without_naming_the_app():
    said = router.clean_request("You can just send your introduction to Asha.")
    assert router.send_intent(said) == {"tool": "whatsapp_intro", "args": {"contact": "Asha"}}


@pytest.mark.parametrize("said", ["Then him on WhatsApp.", "send it to her on whatsapp", "I already said you earlier.",
                                  "I already told you", "send your introduction to him"])
def test_a_follow_up_reuses_who_and_what(said):
    before = ["You can just send your introduction to Asha.", "In here, we're not so."]
    assert router.message_follow_up(router.clean_request(said), before) == {
        "tool": "whatsapp_intro", "args": {"contact": "Asha"}}


@pytest.mark.parametrize("said,before", [
    ("Then him on WhatsApp.", ["what is the time"]),
    ("tell me about him", ["send your introduction to Asha"]),
    ("who is she and what did they do", ["send your introduction to Asha"]),
    ("what time is it", ["send your introduction to Asha"]),
])
def test_other_talk_is_not_turned_into_a_message(said, before):
    assert router.message_follow_up(said, before) is None


@pytest.mark.parametrize("complaint", ["I don't see any message you write on chat input.",
                                       "Tinges sent high to Asha.", "try again"])
def test_after_failed_typing_a_complaint_tries_again(flow, monkeypatch, complaint):
    record, make, say = flow
    monkeypatch.setattr(hands, "prepare_whatsapp_draft", lambda *a: {"success": False, "error": "Not in front."})
    brain_ = make()
    say(brain_, "send hi to Asha on WhatsApp")
    monkeypatch.setattr(hands, "prepare_whatsapp_draft",
                        lambda contact, number, text: {"success": True, "draft": text, "app": "WhatsApp"})
    events = say(brain_, complaint)
    assert "not typed or sent" in spoken(events) and sending.waiting("w") and record["sent"] == []


@pytest.mark.parametrize("said", ["confirm", "Jarvis, confirmed.", "Jarvis confirm it", "conform",
                                  "yes confirm", "Jarvis, confirm and send", "send it now"])
def test_ways_of_saying_confirm(said):
    assert sending.is_yes(said)


@pytest.mark.parametrize("said", ["confirm the time", "don't confirm", "yes but change it", "ok", "sure"])
def test_what_is_not_a_confirmation(said):
    assert not sending.is_yes(said)
