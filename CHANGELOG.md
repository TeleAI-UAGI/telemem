# Changelog

All notable changes to TeleMem are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Provider config example for AI API (aiapi.network), an OpenAI-compatible API:
  `config/config.aiapi.yaml`, with offline tests and documentation.

### Fixed
- `add_batch()` could raise `AttributeError` while merging similar memories, and
  then merge the same buffered memories again on the next call. This happened
  when the model's merge reply held a summary that was not text, such as
  `{"summary": null}`. Such a reply is now handled like any other failed merge:
  the new memories are stored as they are and the buffer is emptied. `add()`
  passed that summary on to the store; it now treats the reply as a failed
  merge, which stores nothing, and it skips a blank summary as `add_batch()`
  does.
- `load_config()` rejected a config file whose extension was not lower case
  (`CONFIG.YAML`), and failed with an unexplained `TypeError` on an empty YAML
  file. The extension's case is now ignored, and a YAML file that is empty or
  holds only comments gives the default configuration. A file whose top level
  is not a mapping is refused with a `ValueError` that names the file.

### Changed
- LongMemEval harness: every run now checks the judge's verdicts on its own
  answers and reports the result as `summary.judge_checks`. The judge audit
  (`--validate-judge`) shows the judge bare gold answers, so a judge could pass
  it and still reject a sentence that states the gold answer, or accept an
  answer that only says there is no information. The run warns when either
  happens too often. An empty answer is scored as wrong without asking the
  judge, and `summary.empty_answers_n` counts them. The harness revision is
  unchanged: the text shown to the answer model is the same (refs #10).
- LongMemEval harness: every output now records what produced it: the commit, and
  whether the package or harness was modified; the model ids the endpoint returned;
  the dates; and, for `telemem`, the LLM, embedder and settings of the config, without
  keys or endpoint URLs. The run warns when more than one model answered, and when the
  endpoint reported no token usage. The harness revision is unchanged (refs #10).

## [1.11.2] - 2026-12-16

### Fixed
- `add()` on an ordinary user/assistant chat could lose rounds, or store
  memories saying the profile was "not mentioned". The summary prompt names
  `user_id` as the character to focus on, and nothing in such a chat says who
  that is. When the `messages` of a call never mention the `user_id`, `add()` now
  tells the model that the `user` speaker is that character. Nothing changes for
  a dialogue that names the profile anywhere, a `user_id` that is itself a role
  name (`"user"`), `add_batch()`, or a `prompt` override.

## [1.11.1] - 2026-12-16

### Fixed
- `telemem.Memory()` with no config, and the MCP server started without
  `TELEMEM_CONFIG`, could not make an LLM call. They used mem0's built-in default
  model, `gpt-5-mini`, which OpenAI shut down on 2026-12-11. An OpenAI LLM config
  that names no model now gets TeleMem's own default, `gpt-6-luna`
  (`telemem.configs.DEFAULT_OPENAI_LLM_MODEL`), marked `is_reasoning_model` so that
  mem0 does not send it the `max_tokens` parameter it rejects. A configured model,
  and every other provider, is left alone.
- `TeleMemory()` instances created with no config no longer share one config
  object.
- The live tests (`tests/test_telemem.py`, run with `TELEMEM_RUN_API_TESTS=1`)
  could not fail: their functions returned `True`/`False`, so pytest reported them
  as passed whatever the API answered. They are rewritten with assertions, take
  their configuration from `TELEMEM_CONFIG` (TeleMem's default without it) and use
  a temporary store per test.

### Changed
- Requires `mem0ai>=2.0.5` (was `>=2.0`). The default model needs the
  `is_reasoning_model` LLM setting, which mem0 introduced in 2.0.5.
- Docs: the providers page names the default OpenAI models and says how to
  configure another OpenAI model.
- The LangChain and LlamaIndex examples use `gpt-6-luna`. OpenAI shuts down
  `gpt-4.1-mini`, which they named, on 2027-01-14.

## [1.11.0] - 2026-12-15

### Added
- `baselines/telemem/eval_package.py` runs ZH-4O through the installed `telemem`
  package (`add_batch()` and `search()`), with the same rounds, answer prompt and
  scoring as the research evaluation in `eval.py`. It scores the package and lets
  two package versions be compared.

### Changed
- `add()` ingests **every round** of a multi-round `messages` list, with up to
  three earlier rounds as context. Up to 1.10.x it summarized only the last
  message and treated everything before it as context, so a conversation passed
  in one call stored a single memory. A list of N rounds now costs about N
  summarization calls and N merge calls; a single round costs what it did.
  **Migration:** if you pass earlier turns to `add()` only as context for the
  newest one, they are now ingested again on every call, so pass only the new
  rounds. To summarize one round against earlier rounds and nothing else, pass
  them as a single chunk to `add_batch([chunk])`: it summarizes the chunk's last
  round, and with a `user_id` it also writes a shared `"events"` memory.
- The round that is summarized is the whole round (the user turn and the replies
  to it), not just its last message. This applies to `add()` and to each chunk
  of `add_batch()`: the chunk's last round is summarized, the rounds before it
  are context.
- `telemem.utils.chunk_with_context()` builds its chunks from
  `telemem.utils.split_rounds()` and no longer drops an unpaired last message or
  mispairs a dialogue that opens with an assistant message.
- README: the "Internal Workflow of `add()`" section describes the package.
- The evaluation page states that the repository has no ZH-4O run through the
  package yet and points to the script for one.
- LongMemEval harness: `harness_revision` is 3 (`telemem` only; the baselines are
  unchanged from 2), rounds come from `telemem.utils`, and `telemem` outputs
  record `telemem_version`.

## [1.10.2] - 2026-12-15

### Added
- LongMemEval harness outputs record the dataset file's name and sha256 and the
  `--limit` sample used, so a result can be tied to the exact questions it covers.
- LongMemEval harness checkpoints every answered question and continues an
  interrupted run with `--resume`, so an API failure hours into a run no longer
  loses it. `--max-retries` (default 5) sets how often a request is retried.
- LongMemEval harness outputs record `harness_revision` and the system's own
  setting (`top_k`, `grep_char_budget` or `context_char_budget`). The revision is
  now 2: results from before and after the fixes below must not be compared, and
  `--resume` refuses a checkpoint from another revision.
- LongMemEval harness reports `rounds_ingested`, `memories_stored` and
  `ingest_errors` for every `--system telemem` question, so a run in which
  TeleMem logged failed summarisation calls is visible in the output.

### Changed
- The MiniMax preset documents `MiniMax-M4` as an alternative to the default
  `MiniMax-M3.1-Flash`. M4 follows the same thinking rules as Flash (adaptive
  thinking only, `reasoning_effort` from `low` to `max`) and costs about five
  times as much per token, so the default stays on Flash.

### Fixed
- `add_batch()` raised `TypeError` whenever a flush had to merge similar memories
  (two new ones, or a new one and a stored one, at or above
  `similarity_threshold`): `_flush_buffer` passed a keyword argument that
  `get_update_memory_prompt` did not have. Inside the batch the error was logged
  and that flush was abandoned part-way; at the end of the batch it was raised to
  the caller. The bug is in releases 1.3.0 through 1.10.1.
- The test suite in the sdist failed at collection, because two test modules
  need the LongMemEval harness in `baselines/`, which the sdist does not ship.
  They are skipped there.
- LongMemEval harness, `--system telemem`: each session was passed to `add()` as
  one call, which stores a single memory about the session's last message. Of the
  896 evidence turns in LongMemEval-S, 13 are the last message of their session.
  The harness now ingests every round through `add_batch()`, uses a scope name
  that is a speaker in the transcript, and stores and shows the session date.
- LongMemEval harness, `--system grep`: the session date was not shown (it was for
  `full-context`), and selection stopped at the first turn that did not fit
  `--grep-char-budget`, which left 8 questions with no context at the default
  budget. Turns are now grouped under their session date and a turn that does not
  fit is skipped.
- LongMemEval harness: the answer prompt shared by all systems called the context
  "most relevant first", which is true for `telemem` and not for the two
  chronological baselines. The label is removed.
- LongMemEval harness (`baselines/longmemeval/`), three defects found by checking
  it against the official `longmemeval_s_cleaned.json`:
  - `--system full-context` truncated every LongMemEval-S history, because
    `--context-char-budget` defaulted to 400,000 characters and the histories
    are 461k–520k. The default is now no cap; a capped run reports
    `context_truncated_n` and warns that it is not a full-context baseline.
  - `--validate-judge` paired 25 abstention questions with another abstention
    answer and 2 questions with an identical answer, so a judge that followed
    the prompt exactly scored 5.4% wrong-acceptance against the 5% limit. Such
    donors are now skipped, and the output lists both verdicts for every
    question (`pairs`) with a per-type breakdown.
  - `--limit N` took the first N questions, which are a single question type.
    It now draws a seeded sample stratified by type (`--sample-seed`).
- LongMemEval harness no longer crashes when the model returns a reply with no
  content; the answer is recorded as empty.

## [1.10.1] - 2026-10-23

### Security
- Bump the pinned `certifi` to `2026.10.19` in both `requirements.txt` and
  `uv.lock` for [GHSA-6q48-6c7w-9gw2](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)
  (bundled emSign root CAs with compromised intermediate CA keys). The package
  itself does not pin `certifi`; upgrade it in existing environments with
  `pip install -U certifi`.

### Changed
- Default the MiniMax preset to `MiniMax-M3.1-Flash`, with `MiniMax-M3` as the
  current alternative. Refresh regional endpoint and thinking guidance while
  preserving explicit model and endpoint values in existing configurations.
  The preset sets `is_reasoning_model: true`, so mem0 forwards an optional
  `reasoning_effort` and no longer sends its 2000-token `max_tokens` default,
  which could truncate thinking output.
- The MiniMax China endpoint is now documented as `https://api.minimax.cn/v1`,
  following MiniMax's own docs; `api.minimaxi.com` values in existing configs
  are left unchanged.

## [1.10.0] - 2026-08-15

### Added
- **DeepSeek Harness support** through an opt-in Cordis patch
  (`examples/deepseek-harness.cordis.yml`) using the harness's official
  `@deepseek-ai/dsh-mcp-client` interface. The patch launches the pinned TeleMem
  release with `uvx`, exposes all eight tools under the `mcp__telemem__*`
  namespace, forwards DSH's scrubbed credential/config environment explicitly,
  and gives LLM-backed writes a two-minute tool timeout.
- Offline integration-contract tests covering the Cordis patch structure,
  release pin, environment forwarding, and DeepSeek function-name limits.

### Changed
- Config loading now securely expands `${NAME}` environment references after
  YAML/JSON parsing and reports missing variables clearly. The DeepSeek example
  uses `DEEPSEEK_API_KEY` for its LLM and `OPENAI_API_KEY` for embeddings, so the
  same configuration works from DeepSeek Harness without committing secrets.

## [1.9.0] - 2026-08-06

### Changed
- **MCP server migrated to the official MCP Python SDK v2** (`mcp>=2.0.0,<3`),
  which implements the current MCP specification (**2026-07-28**) and still
  serves older `initialize`-handshake clients from the same server. The v1
  SDK's `FastMCP` import path was removed upstream, so the server is now built
  on `mcp.server.mcpserver.MCPServer` and declares server-level metadata
  (`title`, `version`, `website_url`, icon).
- Every MCP tool now carries the standard metadata introduced by the
  2025-11-25/2026-07-28 specs: a human-readable `title`, behavior annotations
  (`readOnlyHint`/`destructiveHint`/`idempotentHint`/`openWorldHint`), and a
  derived output schema; results are emitted as `structuredContent` (wrapped
  under a `"result"` key) alongside the unchanged JSON text content.
- `memory_history` now returns `{"memory_id": ..., "history": [...]}` instead
  of a bare JSON array, so its result fits the structured-output object shape.
- `telemem.mcp.create_server()` no longer takes `host`/`port`; pass them to
  `server.run(transport="streamable-http", host=..., port=...)` instead
  (SDK v2 moved transport settings out of the constructor).
- `--transport sse` is deprecated (the MCP spec deprecated HTTP+SSE); it still
  works but logs a warning. Docs and the Docker image now show
  `streamable-http` for HTTP deployments.
- `examples/mcp_client.py` now uses the SDK v2 high-level `mcp.client.Client`;
  the MCP test suite drives both the modern (2026-07-28, stateless) and the
  legacy initialize-handshake protocol paths.
- `server.json` registry manifest: schema bumped to `2025-12-11`, version
  synced to the package version.

## [1.8.0] - 2026-07-11

### Fixed
- **Character memory extraction**: the per-character prompt received the
  `parse_messages` helper function instead of the parsed current dialogue,
  so character profiles were built from a function repr rather than the
  conversation. Character extraction now sees the actual turn.
- `add()` without a `user_id` now stores memories in the shared `"events"`
  scope (matching `add_batch()`), so `search()` — which always includes
  `"events"` — can actually retrieve them.
- `search(limit=N)` now enforces the limit on the merged result set across
  scopes (highest score first); previously searching a profile plus
  `"events"` without a reranker could return up to `2N` results.

### Added
- `add(infer=False)` and `add_batch(infer=False)` are now honored: message
  contents are stored verbatim with **zero LLM calls**, and the message
  `role` is recorded in metadata.
- `add(prompt=...)` is now honored as a custom extraction prompt (system
  prompt override, raw transcript as the user message); also threaded
  through `add_batch()`.
- `add(memory_type="procedural_memory")` now delegates to mem0's
  procedural-memory pipeline; any other non-None `memory_type` raises a
  validation error instead of being silently ignored.
- `add()` validates that at least one of `user_id`/`agent_id`/`run_id` is
  provided, matching the documented (and mem0's) contract.
- Offline contract test suite (`tests/test_contract.py`): deterministic
  fake-LLM/fake-embedder tests pinning the public behavior of
  `add`/`add_batch`/`search`, character-scope separation, raw ingestion,
  prompt override, and result limits.
- Multi-NPC reference example (`examples/multi_npc.py`): five NPCs live
  through one scene; each gets a private memory profile plus the shared
  `"events"` world-state, then recalls the scene from their own
  perspective.

### Changed
- Inherited mem0/PostHog telemetry is now **disabled by default**
  (`import telemem` sets `MEM0_TELEMETRY=False` unless already set);
  documented in the READMEs and API reference.
- `mem0ai` dependency pinned to the tested `>=2.0,<2.1` range (TeleMem
  extends private mem0 internals, so an unbounded range was unsafe);
  `requirements.txt` regenerated from the tested environment.
- Test functions no longer return values (removes pytest warnings).

## [1.7.1] - 2026-06-12

### Fixed
- MCP registry name uses the canonical GitHub org casing
  (`io.github.TeleAI-UAGI/telemem`) so OIDC namespace authorization and
  the PyPI ownership marker match.

## [1.7.0] - 2026-06-12

### Added
- Published to the official [MCP registry](https://registry.modelcontextprotocol.io)
  as `io.github.teleai-uagi/telemem`: `server.json` manifest, PyPI ownership
  marker, and an OIDC-authenticated publish job in the release workflow.
- New `telemem` console script (alias of `telemem-mcp`) so `uvx telemem`
  runs the MCP server with zero install, per the registry convention.
- Evaluation charter (`docs/evaluation.md`) aligned with
  [*The Benchmark Theatre*](https://essays.bloo-mind.ai/posts/2026-05-20-mem-eval/):
  baselines before architecture, constant base model, deterministic scoring,
  audited judges, multi-seed reporting with Wilson intervals,
  cost/latency as first-class metrics, conflict-of-interest disclosure.
- LongMemEval harness v2 implementing the charter: `--system
  {telemem, full-context, grep}`, `--seeds N` (mean ± std), per-type Wilson
  95% intervals, and `--validate-judge` adversarial judge auditing.
  The charter applies to new runs; existing published results are unchanged
  pending team review.

### Changed
- The MCP SDK (`mcp>=1.6.0`) is now a core dependency — TeleMem is
  MCP-ready out of the box; `telemem[mcp]` remains as a no-op alias.

## [1.6.0] - 2026-06-12

First release published to PyPI: `pip install telemem`.

### Added
- Provider config examples with offline tests: **Ollama** (fully local stack),
  **DeepSeek**, and **Moonshot (Kimi)** — `config/config.<provider>.yaml` +
  `tests/test_providers.py`.
- Framework integration examples: `examples/langchain_memory.py` and
  `examples/llamaindex_memory.py`.
- Documentation site at https://teleai-uagi.github.io/telemem/ (mkdocs-material,
  auto-deployed via GitHub Pages).
- LongMemEval evaluation harness: `baselines/longmemeval/run_telemem.py`
  (experimental; results pending).

### Changed
- Moved the research/evaluation variant of `TeleMemory` out of the shipped
  package: `telemem/main.py` → `baselines/telemem/telemem_legacy.py`. It backs
  the ZH-4O benchmark harness (`online_query`, `offline_build_graph_json`) and
  needs `tenacity`/`pytz`, which are not core dependencies. Also fixed the
  broken `eval.py` import in the TeleMem baseline.

## [1.5.0] - 2026-06-12

### Added
- mem0-compatible return values: `Memory.add()` / `add_batch()` now return
  `{"results": [{"id", "memory", "event"}, ...]}` and `Memory.search()` returns
  `{"results": [...]}` (previously `add` returned `None` and `search` returned a
  pre-joined string), making `import telemem as mem0` a true drop-in replacement.
- New `telemem[video]` extra. The default install is now lightweight; the video
  pipeline dependencies (opencv, yt-dlp, nano-vectordb, azure-identity) moved out
  of the core requirements. `telemem[all]` installs everything.
- `telemem.mm_utils` now exposes lazy exports (`MMCoreAgent`, `process_video`,
  `init_single_video_db`, `decode_video_to_frames`, `extract_choice_from_msg`),
  with a clear install hint when the video extras are missing.
- GitHub Actions CI (pytest on Python 3.10–3.12 + package build check) and a
  tag-triggered PyPI release workflow using trusted publishing.
- `CONTRIBUTING.md`, `CITATION.cff`, issue and pull-request templates.

### Fixed
- `Mem0ValidationError` was raised but never imported (a `NameError` on invalid
  `messages` input).
- `_sync_memory_to_vector_store` returned an always-empty list due to a variable
  typo; stored memories are now reported back to the caller.
- `from telemem.mm_utils import MMCoreAgent` (as documented in the README) did
  not work because `mm_utils/__init__.py` was empty.
- Importing `telemem` no longer mutates `sys.path` or the root logging level.

## [1.4.0] - 2026-06-11

### Added
- Model Context Protocol (MCP) server: `telemem-mcp` with 8 tools
  (`add_memory`, `search_memories`, `get_memories`, `get_memory`,
  `update_memory`, `delete_memory`, `delete_all_memories`, `memory_history`)
  over stdio / SSE / streamable-http ([docs/MCP.md](docs/MCP.md)).
- uv-managed environment with committed `uv.lock`.

## [1.3.0] - 2026-01-28

- Stability improvements; TeleMem Tech Report updated to v4 on arXiv.

## [1.2.0] - 2026-01-09

- Core improvements; MiniMax provider support via OpenAI-compatible API.

## [1.1.0] - 2025-12-31

- Memobase and RAG baselines; evaluation harness improvements.

## [1.0.0] - 2025-12-05

- Initial public release: character-aware long-term memory, LLM-based semantic
  clustering and deduplication, FAISS + JSON dual storage, batch writing, and
  the multimodal video pipeline (`add_mm` / `search_mm`).
