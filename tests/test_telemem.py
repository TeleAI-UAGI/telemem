"""Live tests: TeleMem against a real LLM and embedder.

These tests make paid API calls, so ``conftest.py`` leaves this file out
unless ``TELEMEM_RUN_API_TESTS`` is set:

    TELEMEM_RUN_API_TESTS=1 OPENAI_API_KEY=sk-... pytest tests/test_telemem.py -v

Without ``TELEMEM_CONFIG`` they use TeleMem's default configuration, which is
what ``telemem.Memory()`` and the MCP server use when no config is given. A
default model that has stopped working therefore fails here. To test another
provider, point ``TELEMEM_CONFIG`` at its config file:

    TELEMEM_RUN_API_TESTS=1 TELEMEM_CONFIG=config/config.ollama.yaml pytest tests/test_telemem.py -v

Every test gets a store of its own in a temporary directory and a run id of
its own, so nothing is written to the default store and tests do not see each
other's memories. A full run is about 25 LLM calls.

The offline checks of imports, configuration and the package layout are in
``test_basic.py``.
"""

import logging
import os
import uuid

import pytest

import telemem
from telemem.utils import load_config

USER = "小林"
FRIEND = "阿青"

# One fact per round: (what 小林 says, the reply, question, word the answer must contain).
FACTS = [
    ("我上周搬到了杭州，住在西湖区。", "杭州西湖区环境很好，祝你乔迁顺利。", "小林住在哪个城市？", "杭州"),
    ("我养了一只叫豆包的橘猫。", "豆包这个名字很可爱。", "小林的宠物叫什么名字？", "豆包"),
    ("我对花生过敏，吃饭要特别注意。", "记住了，以后推荐菜品会避开花生。", "小林对什么食物过敏？", "花生"),
]


def conversation():
    """The rounds as messages. Each line names its speaker: TeleMem builds a memory
    profile per character, and the summary prompt can only tell who ``user_id`` is
    from the dialogue itself."""
    messages = []
    for said, reply, _, _ in FACTS:
        messages += [{"role": "user", "content": f"{USER}: {said}"},
                     {"role": "assistant", "content": f"{FRIEND}: {reply}"}]
    return messages


def texts(result):
    assert isinstance(result, dict), f"expected a dict with 'results', got {type(result).__name__}"
    return [item["memory"] for item in result["results"]]


class _Errors(logging.Handler):
    """Collects what TeleMem and mem0 log as errors: a failed LLM call is logged, not raised."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def errors():
    handler = _Errors()
    logging.getLogger().addHandler(handler)
    yield handler.messages
    logging.getLogger().removeHandler(handler)


@pytest.fixture
def memory(tmp_path):
    path = os.getenv("TELEMEM_CONFIG")
    config = load_config(path) if path else telemem.TeleMemoryConfig()
    if hasattr(config.vector_store.config, "path"):
        config.vector_store.config.path = str(tmp_path / "store")
    config.history_db_path = str(tmp_path / "history.db")
    mem = telemem.Memory(config=config)
    yield mem
    if hasattr(mem, "close"):
        mem.close()


@pytest.fixture
def run_id():
    return f"live-{uuid.uuid4().hex[:12]}"


def test_add_stores_every_round(memory, run_id, errors):
    result = memory.add(messages=conversation(), user_id=USER, run_id=run_id)

    assert errors == []
    stored = texts(result)
    assert len(stored) >= 2, f"three rounds were given, {len(stored)} memories came back: {stored}"
    assert all(item["id"] for item in result["results"])
    kept = texts(memory.get_all(filters={"user_id": USER, "run_id": run_id}))
    for _, _, _, word in FACTS:
        assert any(word in text for text in kept), f"no stored memory mentions {word!r}: {kept}"


def test_search_finds_each_fact(memory, run_id, errors):
    memory.add(messages=conversation(), user_id=USER, run_id=run_id)

    for _, _, question, word in FACTS:
        hits = texts(memory.search(question, user_id=USER, run_id=run_id, limit=3))
        assert any(word in text for text in hits), f"{question!r} did not retrieve {word!r}: {hits}"
    assert errors == []


def test_plain_chat_is_stored_under_the_user(memory, run_id, errors):
    """An ordinary user/assistant chat never names the profile: add() takes the
    `user` speaker to be `user_id`, and no round is lost for want of a name."""
    for said, reply, _, _ in FACTS:
        result = memory.add(messages=[{"role": "user", "content": said}, {"role": "assistant", "content": reply}],
                            user_id=USER, run_id=run_id)
        assert texts(result), f"nothing was stored for {said!r}"

    for _, _, question, word in FACTS:
        hits = texts(memory.search(question, user_id=USER, run_id=run_id, limit=3))
        assert any(word in text for text in hits), f"{question!r} did not retrieve {word!r}: {hits}"
    assert errors == []


def test_search_does_not_cross_runs(memory, run_id, errors):
    memory.add(messages=conversation()[:2], user_id=USER, run_id=run_id)

    elsewhere = texts(memory.search(FACTS[0][2], user_id=USER, run_id=f"{run_id}-other", limit=3))
    assert elsewhere == []
    assert errors == []


def test_infer_false_stores_the_text_as_given(memory, run_id, errors):
    said = f"{USER}: {FACTS[2][0]}"
    result = memory.add(messages=[{"role": "user", "content": said}], user_id=USER, run_id=run_id, infer=False)

    assert texts(result) == [said]
    hits = texts(memory.search(FACTS[2][2], user_id=USER, run_id=run_id, limit=3))
    assert said in hits
    assert errors == []


def test_add_batch_writes_each_speaker_and_the_events(memory, run_id, errors):
    chunk = [
        {"role": "user", "content": f"{USER}: 我下个月十二号要去成都出差三天。"},
        {"role": "assistant", "content": f"{FRIEND}: 那我帮你照看豆包，你放心去成都。"},
    ]
    memory.add_batch([chunk], user_id=[USER, FRIEND], run_id=run_id)

    assert errors == []
    for scope in (USER, FRIEND, "events"):
        kept = texts(memory.get_all(filters={"user_id": scope, "run_id": run_id}))
        assert kept, f"nothing was stored for {scope!r}"
    found = texts(memory.search("小林要去哪里出差？", user_id=[USER, FRIEND], run_id=run_id, limit=5))
    assert any("成都" in text for text in found), found
