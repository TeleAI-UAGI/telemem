"""Regression tests: config files `load_config` used to trip over, and merge
replies that are not in the format `get_update_memory_prompt` asks for."""

import json
from types import SimpleNamespace

import pytest

from telemem.mem0 import TeleMemory
from telemem.utils import load_config, parse_stored_summaries


# ---------------------------------------------------------------- load_config


@pytest.mark.parametrize("text", ["", "# every setting commented out\n", "---\n"])
def test_an_empty_yaml_config_gives_the_defaults(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    assert load_config(str(path)).buffer_size == 64


@pytest.mark.parametrize("name,text", [
    ("CONFIG.YAML", "buffer_size: 32\n"),
    ("Config.Yml", "buffer_size: 32\n"),
    ("CONFIG.JSON", '{"buffer_size": 32}'),
])
def test_the_config_extension_is_matched_in_any_case(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert load_config(str(path)).buffer_size == 32


@pytest.mark.parametrize("name,text", [
    ("list.yaml", "- buffer_size: 32\n"),
    ("scalar.yaml", "buffer_size\n"),
    ("false.yaml", "false\n"),
    ("empty-list.yaml", "[]\n"),
    ("null.json", "null"),
    ("list.json", "[1]"),
])
def test_a_config_that_is_not_a_mapping_is_refused_by_name(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping") as error:
        load_config(str(path))
    assert name in str(error.value)


# ---------------------------------------------------------------- merge replies

# Replies that parse as JSON but are not {"stored_memories": [{"summary": "<text>"}]}.
MALFORMED_REPLIES = [
    {"stored_memories": [{"summary": None}]},
    {"stored_memories": [{"summary": 7}]},
    {"stored_memories": [{"summary": None}, {"summary": "half of a reply"}]},
    {"stored_memories": ["a bare string"]},
    {"stored_memories": [{"memory": "the wrong key"}]},
    {"stored_memories": None},
    [{"summary": "a list at the top level"}],
]


def make_memory(reply):
    """A TeleMemory with a scripted merge reply and a recording store."""
    mem = TeleMemory.__new__(TeleMemory)
    mem.similarity_threshold = 0.5
    mem.embedding_model = SimpleNamespace(embed=lambda text, mode: [1.0, 0.0])
    mem.llm = SimpleNamespace(generate_response=lambda **kwargs: json.dumps(reply))
    mem.created = []

    def _create_memory(data, existing_embeddings=None, metadata=None):
        mem.created.append(data)
        return f"id-{len(mem.created)}"

    mem._create_memory = _create_memory
    return mem


def buffered_item():
    return {"new_memory": "the new memory", "metadata": {},
            "similar_memories": [{"id": "0", "text": "an older, similar memory"}]}


def test_parse_stored_summaries_reads_the_requested_format():
    reply = {"stored_memories": [{"summary": "kept"}, {"summary": "   "}, {"summary": "also kept"}]}
    assert parse_stored_summaries(json.dumps(reply)) == ["kept", "also kept"]
    assert parse_stored_summaries('{"stored_memories": []}') == []


@pytest.mark.parametrize("reply", MALFORMED_REPLIES)
def test_parse_stored_summaries_refuses_a_malformed_reply(reply):
    with pytest.raises(Exception):
        parse_stored_summaries(json.dumps(reply))


@pytest.mark.parametrize("reply", MALFORMED_REPLIES)
def test_add_batch_keeps_the_new_memory_when_the_merge_reply_is_malformed(reply):
    """A failed merge must neither lose the new memory nor leave the buffer
    full: a flush that raises is retried with the same items on the next call."""
    mem = make_memory(reply)
    mem.memory_buffer = {"run_events": [buffered_item()]}

    results = mem._flush_buffer("run_events")

    assert mem.created == ["the new memory"]
    assert [r["memory"] for r in results] == ["the new memory"]
    assert mem.memory_buffer["run_events"] == []


def test_add_batch_stores_what_a_well_formed_merge_reply_keeps():
    mem = make_memory({"stored_memories": [{"summary": "the merged memory"}, {"summary": "  "}]})
    mem.memory_buffer = {"run_events": [buffered_item()]}
    mem._flush_buffer("run_events")
    assert mem.created == ["the merged memory"]

    mem = make_memory({"stored_memories": []})  # the new memory adds nothing
    mem.memory_buffer = {"run_events": [buffered_item()]}
    assert mem._flush_buffer("run_events") == []
    assert mem.created == []


@pytest.mark.parametrize("reply", MALFORMED_REPLIES)
def test_add_does_not_pass_a_malformed_merge_reply_to_the_store(reply):
    mem = make_memory(reply)
    assert mem._sync_memory_to_vector_store([buffered_item()], {}, {}, True) == []
    assert mem.created == []


def test_add_skips_a_blank_summary():
    mem = make_memory({"stored_memories": [{"summary": " "}, {"summary": "the merged memory"}]})
    results = mem._sync_memory_to_vector_store([buffered_item()], {}, {}, True)
    assert mem.created == ["the merged memory"]
    assert [r["memory"] for r in results] == ["the merged memory"]
