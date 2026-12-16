"""The LLM model TeleMem uses when an OpenAI config names none.

mem0's built-in default (``gpt-5-mini``) was shut down by OpenAI on 2026-12-11,
so ``telemem.Memory()`` with no config could not make a single call. These
tests are offline: they check the configuration TeleMem hands to mem0.
"""

import mem0.memory.main as mem0_main
from mem0.utils.factory import LlmFactory

from telemem import TeleMemory, TeleMemoryConfig
from telemem.configs import DEFAULT_OPENAI_LLM_MODEL, apply_llm_defaults


def _config(**llm):
    return TeleMemoryConfig(llm=llm) if llm else TeleMemoryConfig()


def test_openai_config_without_a_model_gets_telemems_default():
    config = _config()
    apply_llm_defaults(config)
    assert config.llm.provider == "openai"
    assert config.llm.config["model"] == DEFAULT_OPENAI_LLM_MODEL
    assert DEFAULT_OPENAI_LLM_MODEL != "gpt-5-mini"


def test_default_model_is_sent_without_the_parameters_it_rejects():
    """Current OpenAI models reject ``max_tokens``, which mem0 2.0.x sends to any
    model it does not treat as a reasoning model."""
    config = _config()
    apply_llm_defaults(config)
    llm = LlmFactory.create(config.llm.provider, dict(config.llm.config))
    assert llm.config.model == DEFAULT_OPENAI_LLM_MODEL
    params = llm._get_supported_params(messages=[{"role": "user", "content": "hi"}])
    assert "max_tokens" not in params
    assert params["messages"] == [{"role": "user", "content": "hi"}]


def test_a_configured_model_is_left_alone():
    config = _config(provider="openai", config={"model": "my-model", "temperature": 0.3})
    apply_llm_defaults(config)
    assert config.llm.config == {"model": "my-model", "temperature": 0.3}


def test_other_settings_survive_when_the_model_is_filled_in():
    config = _config(provider="openai", config={"openai_base_url": "http://localhost:1/v1", "is_reasoning_model": False})
    apply_llm_defaults(config)
    assert config.llm.config["model"] == DEFAULT_OPENAI_LLM_MODEL
    assert config.llm.config["openai_base_url"] == "http://localhost:1/v1"
    assert config.llm.config["is_reasoning_model"] is False  # an explicit choice wins


def test_other_providers_are_left_alone():
    config = _config(provider="ollama", config={})
    apply_llm_defaults(config)
    assert config.llm.config == {}


def _record_mem0_init(monkeypatch):
    seen = []

    def fake_init(self, config):
        seen.append(config)
        self.config = config

    monkeypatch.setattr(mem0_main.Memory, "__init__", fake_init)
    return seen


def test_memory_with_no_config_uses_the_default_model(monkeypatch):
    seen = _record_mem0_init(monkeypatch)
    TeleMemory()
    assert seen[0].llm.config["model"] == DEFAULT_OPENAI_LLM_MODEL


def test_memory_fills_in_the_model_of_a_config_it_is_given(monkeypatch):
    seen = _record_mem0_init(monkeypatch)
    TeleMemory(config=_config(provider="openai", config={"temperature": 0.2}))
    assert seen[0].llm.config["model"] == DEFAULT_OPENAI_LLM_MODEL
    assert seen[0].llm.config["temperature"] == 0.2


def test_each_memory_with_no_config_gets_a_config_of_its_own(monkeypatch):
    seen = _record_mem0_init(monkeypatch)
    TeleMemory()
    TeleMemory()
    assert seen[0] is not seen[1]
