"""Contract tests for TeleMem's public API — deterministic, offline.

Every promise the docs make about `add`/`add_batch`/`search` is pinned here
with fake LLM/embedder backends, so regressions in the public contract fail
CI without needing an API key.
"""

import json
import os
import re

import numpy as np
import pytest

from telemem import TeleMemory
from telemem.mem0 import Mem0ValidationError
from telemem.utils import chunk_with_context, get_person_prompt, split_rounds


DEFAULT_SUMMARY = "这段内容的摘要是：\n[小明说他每天坐地铁二号线上班。]"


class FakeLLM:
    """Records every call; returns scripted responses or sensible defaults."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [])

    def generate_response(self, messages, response_format=None, **kwargs):
        self.calls.append({"messages": messages, "response_format": response_format})
        if self.responses:
            return self.responses.pop(0)
        if response_format and response_format.get("type") == "json_object":
            # Memory-fusion shape expected by get_update_memory_prompt handlers
            return json.dumps(
                {"stored_memories": [{"summary": "小明每天坐地铁二号线上班"}]},
                ensure_ascii=False,
            )
        return DEFAULT_SUMMARY


class FakeEmbedder:
    """Deterministic (per-process) unit vectors keyed on the input text."""

    def __init__(self, dim=8):
        self.dim = dim

    def embed(self, text, memory_action=None):
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.random(self.dim)
        return (v / np.linalg.norm(v)).tolist()


def make_memory(llm=None):
    """A TeleMemory whose storage backends are replaced by recorders."""
    mem = TeleMemory.__new__(TeleMemory)
    mem.buffer_size = 2
    mem.similarity_threshold = 0.95
    mem.memory_buffer = {}
    mem.buffer_locks = {}
    mem.reranker = None
    mem.llm = llm if llm is not None else FakeLLM()
    mem.embedding_model = FakeEmbedder()

    mem.created = []

    def _create_memory(data, existing_embeddings=None, metadata=None):
        mem.created.append({"data": data, "metadata": metadata})
        return f"id-{len(mem.created)}"

    def _search_vector_store(query, filters, limit, threshold=None):
        return []

    mem._create_memory = _create_memory
    mem._search_vector_store = _search_vector_store
    return mem


# ---------------------------------------------------------------- add()


def test_character_prompt_receives_parsed_dialogue():
    """The per-character extraction prompt must contain the actual dialogue,
    not the repr of a helper function (regression test)."""
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(
        [
            {"role": "user", "content": "Jordan: I take Line 2 to work every day."},
            {"role": "assistant", "content": "Nice, the subway is fast."},
        ],
        user_id="Jordan",
    )
    extraction_user_prompt = llm.calls[0]["messages"][1]["content"]
    assert "<function" not in extraction_user_prompt
    assert "Nice, the subway is fast." in extraction_user_prompt
    assert "Jordan" in extraction_user_prompt


def _msgs(*roles):
    return [{"role": role, "content": f"{role} line {i}"} for i, role in enumerate(roles)]


def _extraction_blocks(llm):
    """(round being summarised, context) of every extraction call, in call order."""
    blocks = []
    for call in llm.calls:
        if call["response_format"] is None:  # merge calls ask for JSON
            text = call["messages"][1]["content"]
            turn, context = re.findall(r"(?:本轮对话|需要你总结的对话|上下文|若干轮对话)\{(.*?)\}", text, re.S)[:2]
            blocks.append((turn.strip().splitlines(), context.strip().splitlines()))
    return blocks


def test_split_rounds_keeps_every_message():
    for roles in (("user", "assistant") * 3, ("assistant", "user", "assistant"),
                  ("user", "assistant", "user"), ("user",), ("assistant",),
                  ("system", "user", "assistant"), ("user", "user", "assistant", "assistant")):
        messages = _msgs(*roles)
        assert [m for r in split_rounds(messages) for m in r] == messages, roles
    assert split_rounds([]) == []


def test_split_rounds_boundaries():
    def shape(*roles):
        return [[m["role"] for m in r] for r in split_rounds(_msgs(*roles))]

    assert shape("user", "assistant", "user", "assistant") == [["user", "assistant"]] * 2
    # consecutive user messages are one turn; several replies stay with it
    assert shape("user", "user", "assistant", "assistant", "user") == [
        ["user", "user", "assistant", "assistant"], ["user"]]
    # a system prompt is never a round of its own
    assert shape("system", "user", "assistant") == [["system", "user", "assistant"]]
    # an assistant message that opens the dialogue is
    assert shape("assistant", "user", "assistant") == [["assistant"], ["user", "assistant"]]


def test_chunk_with_context_ends_each_chunk_with_its_round():
    messages = _msgs(*("user", "assistant") * 5)
    chunks = chunk_with_context(messages, window_size=3)
    assert [c[-2:] for c in chunks] == [messages[i:i + 2] for i in range(0, 10, 2)]
    assert [len(c) for c in chunks] == [2, 4, 6, 8, 8]
    # an unpaired last message is kept (it used to be dropped)
    assert chunk_with_context(_msgs("user", "assistant", "user"))[-1][-1]["content"] == "user line 2"


def test_add_summarises_the_whole_round():
    """The user's message is part of what gets summarised, not only context for
    the assistant's reply."""
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(_msgs("user", "assistant"), user_id="u")
    assert _extraction_blocks(llm) == [(["user: user line 0", "assistant: assistant line 1"], [])]


def test_add_ingests_every_round_with_three_rounds_of_context():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    result = mem.add(_msgs(*("user", "assistant") * 5), user_id="u")
    blocks = _extraction_blocks(llm)
    assert [turn for turn, _ in blocks] == [
        [f"user: user line {i}", f"assistant: assistant line {i + 1}"] for i in range(0, 10, 2)]
    assert [len(context) for _, context in blocks] == [0, 2, 4, 6, 6]
    assert blocks[4][1][0] == "user: user line 2"  # round 1 has left the window
    assert len(result["results"]) == 5


def test_add_of_a_single_round_makes_one_summary_and_one_merge_call():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(_msgs("user", "assistant"), user_id="u")
    assert [c["response_format"] is None for c in llm.calls] == [True, False]


def test_add_does_not_summarise_a_system_prompt_on_its_own():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(_msgs("system", "user", "assistant"), user_id="u")
    assert len(_extraction_blocks(llm)) == 1


def test_add_of_nothing_calls_no_llm():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    assert mem.add([], user_id="u") == {"results": []}
    assert llm.calls == []


def test_add_requires_a_scope_id():
    mem = make_memory()
    with pytest.raises(Mem0ValidationError):
        mem.add("hello")


def test_add_rejects_unknown_memory_type():
    mem = make_memory()
    with pytest.raises(Mem0ValidationError):
        mem.add("hello", user_id="u", memory_type="semantic_banana")


def test_add_without_user_id_stores_in_events_scope():
    """Memories added with no user profile must land in the shared "events"
    scope, where search() (which always includes "events") can find them."""
    mem = make_memory()
    result = mem.add("Team meeting moved to Friday", run_id="run-1")
    assert result["results"], "expected at least one stored memory"
    assert all(c["metadata"]["user_id"] == "events" for c in mem.created)
    assert all(c["metadata"]["run_id"] == "run-1" for c in mem.created)


def test_infer_false_stores_raw_and_never_calls_llm():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    result = mem.add(
        [
            {"role": "system", "content": "you are a bot"},
            {"role": "user", "content": "I moved to Berlin"},
            {"role": "assistant", "content": "Congrats!"},
        ],
        user_id="u1",
        infer=False,
    )
    assert llm.calls == []
    assert [r["memory"] for r in result["results"]] == ["I moved to Berlin", "Congrats!"]
    assert [r["event"] for r in result["results"]] == ["ADD", "ADD"]
    assert mem.created[0]["metadata"]["role"] == "user"
    assert mem.created[1]["metadata"]["role"] == "assistant"
    assert all(c["metadata"]["user_id"] == "u1" for c in mem.created)


def test_prompt_override_becomes_system_prompt():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(
        [{"role": "user", "content": "hello there"}],
        user_id="u",
        prompt="EXTRACT FACTS AS A JSON LIST",
    )
    extraction = llm.calls[0]["messages"]
    assert extraction[0]["content"] == "EXTRACT FACTS AS A JSON LIST"
    assert "hello there" in extraction[1]["content"]


def test_prompt_override_receives_each_round_with_its_context():
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add(_msgs("user", "assistant", "user", "assistant"), user_id="u", prompt="P")
    transcripts = [c["messages"][1]["content"].split() for c in llm.calls if c["response_format"] is None]
    lines = "user: user line 0 assistant: assistant line 1 user: user line 2 assistant: assistant line 3".split()
    assert transcripts == [lines[:8], lines]


def test_procedural_memory_type_delegates_to_mem0():
    mem = make_memory()
    seen = {}

    def fake_procedural(messages, metadata=None, prompt=None):
        seen.update(messages=messages, metadata=metadata, prompt=prompt)
        return {"results": [{"id": "p1", "memory": "proc", "event": "ADD"}]}

    mem._create_procedural_memory = fake_procedural
    result = mem.add(
        [{"role": "user", "content": "step 1: open the valve"}],
        agent_id="agent-1",
        memory_type="procedural_memory",
        prompt="P",
    )
    assert result["results"][0]["id"] == "p1"
    assert seen["prompt"] == "P"
    assert seen["metadata"]["agent_id"] == "agent-1"


# ---------------------------------------------------------------- add_batch()


def test_add_batch_infer_false_stores_raw_per_scope():
    mem = make_memory()
    result = mem.add_batch(
        [[{"role": "user", "content": "fact one"}]],
        user_id=["A", "B"],
        infer=False,
    )
    scopes = {c["metadata"]["user_id"] for c in mem.created}
    assert scopes == {"A", "B", "events"}
    assert len(result["results"]) == 3
    assert all(r["memory"] == "fact one" for r in result["results"])


def test_add_batch_rejects_memory_type():
    mem = make_memory()
    with pytest.raises(Mem0ValidationError):
        mem.add_batch([[{"role": "user", "content": "x"}]], user_id="u", memory_type="procedural_memory")


def test_add_batch_creates_character_and_events_scopes():
    """A single user_id must produce both the character profile and the shared
    "events" scope — the documented dual-write."""
    mem = make_memory()
    result = mem.add_batch(
        [[
            {"role": "user", "content": "Alice: I adopted a cat named Miso."},
            {"role": "assistant", "content": "Miso sounds adorable."},
        ]],
        user_id="Alice",
        run_id="r1",
    )
    scopes = {c["metadata"]["user_id"] for c in mem.created}
    assert scopes == {"Alice", "events"}
    assert result["results"], "expected flushed memories from both scopes"


def test_add_batch_summarises_the_last_round_of_each_chunk():
    """Both speakers of a scene's round are summarised (examples/multi_npc.py),
    and the rounds before it in the chunk are context."""
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    mem.add_batch([_msgs("user", "assistant", "user", "assistant")], run_id="r1")
    assert _extraction_blocks(llm) == [(["user: user line 2", "assistant: assistant line 3"],
                                        ["user: user line 0", "assistant: assistant line 1"])]


def test_add_batch_merges_similar_memories():
    """Two rounds that yield the same summary go through the LLM merge and are
    stored once. This is the flush path taken whenever memories cluster; it
    raised TypeError (misspelled keyword argument) in v1.3.0 to v1.10.1."""
    llm = FakeLLM()
    mem = make_memory(llm=llm)
    result = mem.add_batch(
        [
            [{"role": "user", "content": "I take metro line 2 to work."}],
            [{"role": "user", "content": "As I said, I take metro line 2 to work."}],
        ],
        run_id="r1",
    )
    merges = [c for c in llm.calls if c["response_format"]]
    assert len(merges) == 1
    assert "小明说他每天坐地铁二号线上班" in merges[0]["messages"][1]["content"]
    assert [c["data"] for c in mem.created] == ["小明每天坐地铁二号线上班"]
    assert len(result["results"]) == 1
    assert mem.memory_buffer == {"r1_events": []}


# ---------------------------------------------------------------- search()


def _scope_search_results(per_scope):
    def fake_search(query, filters, limit, threshold=None):
        uid = filters["user_id"]
        return [
            {"id": f"{uid}-{i}", "memory": f"memory {uid} {i}", "score": 0.5 + 0.01 * i}
            for i in range(min(per_scope, limit))
        ]

    return fake_search


def test_search_caps_merged_results_to_limit():
    """user profile + "events" are both searched; the merged result must still
    honor `limit` (highest scores win) even without a reranker."""
    mem = make_memory()
    mem._search_vector_store = _scope_search_results(per_scope=5)
    result = mem.search("q", user_id="alice", limit=5)
    assert len(result["results"]) == 5
    scores = [r["score"] for r in result["results"]]
    assert scores == sorted(scores, reverse=True)


def test_search_includes_events_scope():
    mem = make_memory()
    mem._search_vector_store = _scope_search_results(per_scope=1)
    result = mem.search("q", user_id="alice", limit=10)
    assert {r["source"] for r in result["results"]} == {"alice", "events"}


# ---------------------------------------------------------------- telemetry


def test_mem0_telemetry_is_opt_in():
    import telemem  # noqa: F401 - importing telemem sets the default

    assert "MEM0_TELEMETRY" in os.environ
    if os.environ["MEM0_TELEMETRY"].lower() in ("false", "0", "no"):
        from mem0.memory import telemetry

        assert telemetry.MEM0_TELEMETRY is False


# ------------------------------------------- who the profile is, in add()

PLAIN_CHAT = [
    {"role": "user", "content": "I moved to Hangzhou last week."},
    {"role": "assistant", "content": "Congratulations on the move!"},
    {"role": "user", "content": "I also adopted a cat."},
    {"role": "assistant", "content": "What is the cat called?"},
]

SPEAKER_NOTE = "就是对话中的 user"


def _person_prompts(llm):
    return [c["messages"][1]["content"] for c in llm.calls if c["response_format"] is None]


def test_add_says_the_profile_is_the_user_when_the_dialogue_never_names_it():
    """An ordinary user/assistant chat gives the model no way to tell who
    `user_id` is, so add() says it: the profile is the `user` speaker."""
    llm = FakeLLM()
    make_memory(llm=llm).add(PLAIN_CHAT, user_id="小林")
    prompts = _person_prompts(llm)
    assert len(prompts) == 2
    assert all(SPEAKER_NOTE in p and "“小林”" in p for p in prompts)


def test_add_leaves_the_prompt_alone_when_the_dialogue_names_the_profile():
    named = [
        {"role": "user", "content": "Jordan, did you take the subway today?"},
        {"role": "assistant", "content": "Yes, James, Line 2 as usual."},
    ]
    llm = FakeLLM()
    make_memory(llm=llm).add(named, user_id="Jordan")
    parsed = "user: Jordan, did you take the subway today?\nassistant: Yes, James, Line 2 as usual.\n"
    assert _person_prompts(llm) == [get_person_prompt(parsed, "", "Jordan")[1]]
    assert SPEAKER_NOTE not in _person_prompts(llm)[0]


def test_a_name_anywhere_in_the_call_counts_for_every_round():
    """The profile is named in the first round only: no round gets the note,
    because the profile may be either speaker."""
    messages = [
        {"role": "user", "content": "Jordan, did you take the subway today?"},
        {"role": "assistant", "content": "Yes, Line 2 as usual."},
    ] + [m for _ in range(5) for m in ({"role": "user", "content": "And tomorrow?"},
                                        {"role": "assistant", "content": "The same."})]
    llm = FakeLLM()
    make_memory(llm=llm).add(messages, user_id="jordan")  # the match ignores case
    prompts = _person_prompts(llm)
    assert len(prompts) == 6
    assert not any(SPEAKER_NOTE in p for p in prompts)


def test_a_role_name_as_user_id_needs_no_note():
    """`user_id="user"` (the LongMemEval harness) is already the label of its lines."""
    llm = FakeLLM()
    make_memory(llm=llm).add(PLAIN_CHAT, user_id="user")
    assert not any(SPEAKER_NOTE in p for p in _person_prompts(llm))


def test_no_note_without_a_user_message():
    llm = FakeLLM()
    make_memory(llm=llm).add([{"role": "assistant", "content": "Good morning."}], user_id="小林")
    assert not any(SPEAKER_NOTE in p for p in _person_prompts(llm))


def test_add_batch_never_adds_the_note():
    """add_batch() can profile several characters at once, so it cannot say
    which of them is the `user` speaker. Its prompts are unchanged."""
    llm = FakeLLM()
    make_memory(llm=llm).add_batch([PLAIN_CHAT[:2]], user_id=["小林", "阿青"], run_id="r1")
    assert _person_prompts(llm)
    assert not any(SPEAKER_NOTE in p for p in _person_prompts(llm))


def test_a_prompt_override_is_passed_through_without_the_note():
    llm = FakeLLM()
    make_memory(llm=llm).add(PLAIN_CHAT[:2], user_id="小林", prompt="Extract facts.")
    assert llm.calls[0]["messages"][0]["content"] == "Extract facts."
    assert SPEAKER_NOTE not in llm.calls[0]["messages"][1]["content"]
