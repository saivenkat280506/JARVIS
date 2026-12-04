"""Long-term memory: recall, forgetting, updates, people, and choosing what each prompt sees."""
import asyncio
import json

import pytest

from agent import brain, memory_intents, router
from agent.persona import build_chat_prompt, build_system_prompt
from storage import memory
from storage.conversation import ConversationStorage
from storage.memory import MemoryStore
from tools import jarvis_tools


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "memory.json")


def facts_of(store):
    return [f["fact"] for f in store.all()]


def test_a_newer_fact_replaces_the_older_one(store):
    store.add("I live in Nagpur")
    store.add("I like green tea")
    outcome = store.update("I moved to Pune")
    assert outcome == {"added": True, "replaced": ["I live in Nagpur"]}
    assert facts_of(store) == ["I like green tea", "I moved to Pune"]
    store.add("Asha is my project partner")
    store.add("Asha is my team lead")
    assert "Asha is my project partner" not in facts_of(store) and facts_of(store)[-1] == "Asha is my team lead"
    # A second person with the same relation is kept beside the first.
    store.add("Rohan is my friend")
    store.add("Meera is my friend")
    store.add("My brother is a doctor")
    store.add("Arjun is my brother")
    assert {"Rohan is my friend", "Meera is my friend", "My brother is a doctor"} <= set(facts_of(store))


@pytest.mark.parametrize("fact", [
    "My email password is hunter22", "my bank OTP is 482913", "My card number is 4111 1111 1111 1111",
    "my aadhaar is 1234 5678 9012", "My PIN is 4321", "my passport number is Z1234567",
])
def test_secrets_are_never_stored(store, fact):
    with pytest.raises(ValueError):
        store.add(fact)
    assert store.all() == []


def test_remember_tool_refuses_secrets_politely(store, monkeypatch):
    monkeypatch.setattr(jarvis_tools, "default_memory_store", store)
    result = jarvis_tools.remember("my wifi password is opensesame")
    assert result["success"] is False and "password" in result["error"]
    assert jarvis_tools.remember("I live in Nagpur")["message"] == "Remembered."
    assert jarvis_tools.remember("I live in Pune")["replaced"] == ["I live in Nagpur"]


def test_the_file_format_is_unchanged(store):
    store.path.write_text(json.dumps([{"fact": "I like chess", "saved": "2024-01-01"}]))
    store.add("I like tennis")
    data = json.loads(store.path.read_text())
    assert data[0] == {"fact": "I like chess", "saved": "2024-01-01"} and set(data[1]) == {"fact", "saved"}


def test_cap_keeps_who_the_user_is(store, monkeypatch):
    monkeypatch.setattr(memory, "MAX_FACTS", 5)
    store.add("My name is Kiran")
    for number in range(8):
        store.add(f"I enjoy hobby number {number}")
    kept = facts_of(store)
    assert len(kept) == 5 and kept[0] == "My name is Kiran" and kept[-1] == "I enjoy hobby number 7"


def test_people():
    facts = ["Asha is my project partner", "My sister is Meera", "I live in Pune"]
    assert memory.person_for("project partner", facts) == "Asha"
    assert memory.person_for("sister", facts) == "Meera"
    assert memory.relation_of("asha", facts) == "project partner"
    assert memory.person_for("manager", facts) is None


def test_prompts_get_relevant_facts_and_always_who_the_user_is():
    facts = ["My name is Kiran", "I live in Pune", "I like green tea", "My exam is on Monday",
             "Asha is my project partner"] + [f"I enjoy hobby number {n}" for n in range(40)]
    chosen = memory.relevant(facts, "how should I prepare for my exam")
    assert "My exam is on Monday" in chosen and "My name is Kiran" in chosen and "I live in Pune" in chosen
    assert "I like green tea" not in chosen and len(chosen) < 10
    prompt = build_chat_prompt(facts, query="good tea to try?")
    assert "green tea" in prompt and "hobby number 3" not in prompt
    # Without a request, who the user is comes first and recent facts fill the rest.
    system = build_system_prompt(facts)
    assert "My name is Kiran" in system and "hobby number 39" in system and "hobby number 1\n" not in system


@pytest.mark.parametrize("said,call", [
    ("what do you know about me", {"tool": "recall_memory", "args": {"about": "me"}}),
    ("What's my exam", {"tool": "recall_memory", "args": {"mine": "exam"}}),
    ("Who is Asha to me", {"tool": "recall_memory", "args": {"person": "Asha"}}),
    ("who is my project partner", {"tool": "recall_memory", "args": {"relation": "project partner"}}),
    ("where do I live", {"tool": "recall_memory", "args": {"mine": "home city"}}),
    ("forget my home city", {"tool": "forget_memory", "args": {"phrase": "my home city"}}),
    ("forget that my exam is on monday", {"tool": "forget_memory", "args": {"phrase": "my exam is on monday"}}),
])
def test_memory_questions(said, call):
    facts = ["I live in Pune", "My exam is on Monday", "Asha is my project partner"]
    assert memory_intents.memory_intent(said, facts) == call


@pytest.mark.parametrize("said", ["what's my battery", "who is Rohan to me", "who is my manager",
                                  "forget it", "forget about that", "forget the weather"])
def test_questions_memory_cannot_answer_go_elsewhere(said):
    assert memory_intents.memory_intent(said, ["I live in Pune", "Asha is my project partner"]) is None


def test_nothing_is_claimed_without_facts():
    assert memory_intents.memory_intent("what do you know about me", []) is None


def test_recall_answers_in_the_second_person():
    facts = ["I live in Pune", "Asha is my project partner"]
    assert memory_intents.recall(facts, mine="home city")["message"] == "You live in Pune."
    assert memory_intents.recall(facts, person="asha")["message"] == "Asha is your project partner."
    assert memory_intents.recall(facts, relation="project partner")["message"] == "Your project partner is Asha."
    assert "Asha is your project partner." in memory_intents.recall(facts, about="me")["message"]


def test_forgetting_by_voice(store):
    store.add("I live in Pune")
    store.add("My exam is on Monday")
    assert memory_intents.forget(store, "my home city")["forgotten"] == ["I live in Pune"]
    assert not memory_intents.forget(store, "my birthday")["success"]
    assert facts_of(store) == ["My exam is on Monday"]


def test_vague_forgetting_removes_nothing(store):
    for n in range(5):
        store.add(f"My friend number {n} likes cricket")
    assert len(store.forget_about("cricket")) == 5
    assert len(store.all()) == 5


def test_remembering_a_person_is_an_instant_command():
    assert router.fast_intents("remember that Asha is my project partner", [], []) == [
        {"tool": "remember", "args": {"fact": "Asha is my project partner"}}]


def test_voice_recall_and_forget_through_the_brain(tmp_path, store):
    store.add("I live in Pune")
    store.add("Asha is my project partner")

    class NoTasks:
        def list_tasks(self, **kwargs):
            return []

    def forbidden(**kwargs):
        raise AssertionError("memory questions need no agent")

    def ask(text):
        agent = brain.Brain(None, forbidden, forbidden, ConversationStorage(tmp_path / "c.db"), NoTasks(), None,
                            facts_of(store), [], "", memory=store)

        async def run():
            return [e["text"] async for e in _deltas(agent.respond(text, "m"))]
        return "".join(asyncio.run(run()))

    assert "Asha is your project partner" in ask("Who is Asha to me?")
    assert "You live in Pune" in ask("Jarvis, where do I live?")
    assert "Forgotten" in ask("forget my home city")
    assert facts_of(store) == ["Asha is my project partner"]


async def _deltas(events):
    async for event in events:
        if event["type"] == "delta":
            yield event


@pytest.mark.parametrize("said", ["forget about the meeting", "forget the meeting"])
def test_forgetting_several_matches_lists_them_and_deletes_nothing(store, monkeypatch, said):
    store.add("The meeting is on Monday")
    store.add("Rohan runs the meeting")
    call = memory_intents.memory_intent(said, facts_of(store))
    result = memory_intents.forget(store, call["args"]["phrase"])
    assert not result["success"] and "deleted nothing" in result["error"] and "Rohan" in result["error"]
    monkeypatch.setattr(jarvis_tools, "default_memory_store", store)
    assert not jarvis_tools.forget("meeting")["success"]
    assert len(store.all()) == 2


@pytest.mark.parametrize("old,new", [
    ("My sister is allergic to peanuts", "My sister is visiting in May"),
    ("Today is my birthday", "Today is my anniversary"),
    ("Pizza is my favourite food", "Pizza is my comfort food"),
])
def test_statements_that_can_both_be_true_are_both_kept(store, old, new):
    store.add(old)
    store.add(new)
    assert facts_of(store) == [old, new]


@pytest.mark.parametrize("old,new", [("My birthday is on 3 May", "My birthday is on 4 May"),
                                     ("My exam date is Monday", "My exam date is Friday"),
                                     ("Asha is my friend", "Asha is my manager")])
def test_single_valued_facts_are_replaced(store, old, new):
    store.add(old)
    assert store.update(new)["replaced"] == [old]


def test_things_are_not_people():
    for fact in ("Today is my birthday", "Pizza is my favourite food", "My favourite food is Pizza"):
        assert memory.person(fact) is None


@pytest.mark.parametrize("fact", ["my pwd is abc", "the token is abc123", "my API key is abc", "the door code is 4411",
                                  "gate code 22", "my ATM code is 9", "the wifi key is abc", "wifi password abc",
                                  "ghp_abcdef123456", "use sk-abc123", "the pin is 4321", "my number is 4111 1111 1111 1111",
                                  "remember 98765 43210",
                                  "my ID number is 1234 5678 9012", "my policy number is 123456789"])
def test_more_secrets_are_refused(fact):
    assert memory.is_secret(fact)


@pytest.mark.parametrize("fact", ["I pin my notes", "My phone number is +91 90000 00001",
                                  "Asha's mobile is 9000000001", "I finished the task-list"])
def test_ordinary_facts_are_allowed(fact):
    assert not memory.is_secret(fact)
