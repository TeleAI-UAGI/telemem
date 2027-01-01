# LLM Providers

TeleMem works with **any OpenAI-compatible endpoint**: set `provider: openai` and point
`openai_base_url` at your service. Ready-to-use config examples ship in
[`config/`](https://github.com/TeleAI-UAGI/telemem/tree/main/config):

| Provider | Config file | LLM | Embeddings | Notes |
| -------- | ----------- | --- | ---------- | ----- |
| **Ollama** (fully local) | `config.ollama.yaml` | any local model (e.g. `qwen3:8b`) | `nomic-embed-text`, local | No API key, no cloud |
| **DeepSeek** | `config.deepseek.yaml` | `deepseek-chat` / `deepseek-reasoner` | external (e.g. OpenAI) | `DEEPSEEK_API_KEY` + `OPENAI_API_KEY` |
| **Moonshot (Kimi)** | `config.moonshot.yaml` | `kimi-k2-0905-preview` | external (e.g. OpenAI) | `.cn` and `.ai` endpoints |
| **MiniMax** | `config.minimax.yaml` | `MiniMax-M3.1-Flash` (default) / `MiniMax-M4` / `MiniMax-M3` (1M context) | external (e.g. OpenAI) | global `api.minimax.io` and China `api.minimax.cn`; M4 and Flash use adaptive thinking with max effort by default; temperature is ignored |
| **AI API** ([aiapi.network](https://aiapi.network)) | `config.aiapi.yaml` | `glm-5.3-flash` or another [listed model](https://aiapi.network/pricing.md) | external (e.g. OpenAI) | `AIAPI_NETWORK_API_KEY` + `OPENAI_API_KEY`; the preset turns thinking off |
| **Local Qwen (vLLM etc.)** | `config.yaml` | `qwen3-8b` | `qwen3-8b-embedding` | the configuration used in the Tech Report |
| **OpenAI** | *(default: `Memory()` with no config)* | `gpt-6-luna` | `text-embedding-3-small` | needs `OPENAI_API_KEY` |

## Usage

```python
from telemem.utils import load_config
import telemem as mem0

config = load_config("config/config.ollama.yaml")
memory = mem0.Memory(config=config)
```

Or via the environment for the bundled examples:

```shell
export DEEPSEEK_API_KEY=sk-...
export OPENAI_API_KEY=sk-...  # embeddings
TELEMEM_CONFIG=config/config.deepseek.yaml python examples/quickstart.py
```

Config values may reference environment variables as `${NAME}`. Expansion happens after
YAML/JSON parsing (so a value cannot inject configuration structure), and loading fails with
the missing variable's name if a referenced value is unset. The DeepSeek and AI API examples
use this form for both API keys.

## OpenAI

With no config, TeleMem uses OpenAI: `gpt-6-luna` writes the summaries and `text-embedding-3-small` the
embeddings. An OpenAI LLM config that names no model gets the same default model.

To use another OpenAI model, name it and set `is_reasoning_model: true`:

```yaml
llm:
  provider: openai
  config:
    model: gpt-6.1-terra
    is_reasoning_model: true
    api_key: ${OPENAI_API_KEY}
```

Current OpenAI chat models reject the `max_tokens` parameter, which the supported mem0 versions send unless
the model is marked as a reasoning model. With the flag, the request carries the messages and no sampling
parameters. TeleMem sets it for its default model.

## Fully local (Ollama)

```shell
ollama pull qwen3:8b
ollama pull nomic-embed-text
TELEMEM_CONFIG=config/config.ollama.yaml python examples/quickstart.py
```

Everything — LLM, embeddings, FAISS vector store, JSON metadata — runs on your machine.

!!! tip "Adding a provider"
    Contributions of new provider configs are very welcome — copy an existing
    `config/config.<provider>.yaml`, add offline tests like `tests/test_providers.py`,
    and open a PR. See [issue #9](https://github.com/TeleAI-UAGI/telemem/issues/9).

## Dimension consistency

If your embedder's output dimension differs from the default, pin it in **both** places:

```yaml
embedder:
  config:
    embedding_dims: 768          # what the model outputs
vector_store:
  config:
    embedding_model_dims: 768    # what the FAISS index expects
```
