"""Regression tests for load_config and _flush_buffer resilience."""

import json
from types import SimpleNamespace

from telemem.utils import load_config


def test_load_config_handles_empty_yaml_and_uppercase_extension(tmp_path):
    empty_yaml = tmp_path / "EMPTY.YAML"
    empty_yaml.write_text("", encoding="utf-8")
    cfg = load_config(str(empty_yaml))
    assert cfg.buffer_size > 0

    upper_json = tmp_path / "CONFIG.JSON"
    upper_json.write_text(json.dumps({"buffer_size": 32}), encoding="utf-8")
    cfg_json = load_config(str(upper_json))
    assert cfg_json.buffer_size == 32


def test_flush_buffer_ignores_null_or_malformed_summary_entries():
    from telemem.mem0 import TeleMemory

    mem = object.__new__(TeleMemory)
    mem.similarity_threshold = 0.5
    mem.embedding_model = SimpleNamespace(embed=lambda text, mode: [1.0, 0.0])
    mem.llm = SimpleNamespace(
        generate_response=lambda **kwargs: json.dumps(
            {
                "stored_memories": [
                    {"summary": None},
                    {"summary": "   "},
                    "not-a-dict",
                    {"summary": "valid fused memory"},
                ]
            }
        )
    )
    created = []
    mem._create_memory = lambda data, existing_embeddings, metadata: (created.append(data), f"id-{len(created)}")[1]
    mem.memory_buffer = {
        "run1_events": [
            {
                "new_memory": "alpha",
                "metadata": {},
                "similar_memories": [{"id": "old-1", "text": "alpha old"}],
            }
        ]
    }

    res = mem._flush_buffer("run1_events")
    assert created == ["valid fused memory"]
    assert len(res) == 1
    assert mem.memory_buffer["run1_events"] == []
