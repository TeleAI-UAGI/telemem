# TeleMem on LongMemEval

Harness for evaluating TeleMem on [LongMemEval](https://github.com/xiaowu0162/LongMemEval)
(ICLR'25), built to TeleMem's
[evaluation charter](https://teleai-uagi.github.io/telemem/evaluation/): the goal is not a
leaderboard number but a *defensible* one.

> **Status: experimental.** The harness runs end-to-end; published TeleMem numbers are
> pending — see [issue #10](https://github.com/TeleAI-UAGI/telemem/issues/10).

## What the harness enforces

| Charter principle | Mechanism |
| ----------------- | --------- |
| Baselines before architecture | `--system {telemem, full-context, grep}` — same answer model + prompt, different retrieval. If TeleMem doesn't beat both baselines, the table says so |
| Hold the base model constant | One `--answer-model` and one answer prompt for every system, and every system is shown the session dates; numbers from other vendors' papers are never merged in |
| Audited judge | Judge prompt published verbatim in `run_telemem.py`; `--validate-judge` feeds gold answers (must pass) and wrong-but-topical answers borrowed from another question of the same type (must fail), and reports both acceptance rates plus the two verdicts for every question. Every run then checks the judge's verdicts on its own answers (`judge_checks`) |
| Multi-seed | `--seeds N` (≥5 for headline claims) → mean ± std |
| Noise-floor awareness | Per-type Wilson 95% intervals in every summary; the reporting note forbids claiming wins across overlapping intervals |
| Cost/latency first-class | Ingestion wall-clock, search latency, and token usage in every run |
| Reproducibility | Every output records the commit, the model ids the endpoint returned, the dates, and TeleMem's models and settings |

## Setup

1. Download the dataset per the
   [official instructions](https://github.com/xiaowu0162/LongMemEval#dataset). The current
   release names the file `longmemeval_s_cleaned.json`; the commands below use the shorter
   `longmemeval_s.json`. Every output records the file's name and sha256, so results can be
   tied to the exact file.
2. `uv sync` at the repo root; have an OpenAI-compatible endpoint for the answer/judge model.

## Run

```shell
# 0. Audit the judge first — judged scores are untrustworthy without this
python run_telemem.py --data longmemeval_s.json --validate-judge \
    --answer-base-url http://localhost:8081/v1 --answer-model qwen3-8b

# 1. The two baselines every comparison needs
python run_telemem.py --data longmemeval_s.json --system full-context \
    --answer-base-url http://localhost:8081/v1 --answer-model qwen3-8b \
    --output results/full_context.json
python run_telemem.py --data longmemeval_s.json --system grep \
    --answer-base-url http://localhost:8081/v1 --answer-model qwen3-8b \
    --output results/grep.json

# 2. TeleMem, multi-seed
python run_telemem.py --data longmemeval_s.json --system telemem \
    --telemem-config ../../config/config.yaml \
    --answer-base-url http://localhost:8081/v1 --answer-model qwen3-8b \
    --seeds 5 --output results/telemem.json
```

## Reading the output

`summary.accuracy_mean ± accuracy_std` across seeds; `accuracy_by_type_pooled` with
Wilson 95% intervals and per-type `n`. Per the charter: single-seed numbers are
preliminary, and a gap between two systems whose intervals overlap is noise, not a win.

Every output also records `dataset`, `dataset_sha256` and `subset` (the `--limit` sample,
or `null` for the full file), the system's own setting (`top_k`, `grep_char_budget` or
`context_char_budget`) and `harness_revision`. The revision goes up whenever the text a
system puts in front of the answer model changes. Only compare results that have the same
revision, unless the table below says the system did not change between them; an output
without the field is revision 1. `telemem` outputs also record `telemem_version`.

| Revision | Change |
| -------- | ------ |
| 1 | Up to commit `f11d21c` |
| 2 | `telemem` ingests every round instead of one memory per session. `telemem` and `grep` are shown session dates, as `full-context` already was. `grep` skips a turn that does not fit its budget instead of stopping there. The answer prompt no longer calls the context "most relevant first", which was true only of `telemem` |
| 3 | `telemem` only: the package summarises a whole round, where it used to summarise the round's last message with the user's message as context. `full-context` and `grep` are unchanged from revision 2 |

`summary.run_record` says what produced the answers. It is counted over the questions, so
it stays correct for a run that was stopped and resumed:

- `answer_models_returned` and `judge_models_returned`: the model ids in the endpoint's
  replies, which can differ from the one asked for (an alias, or a fallback). The run
  warns when more than one model answered.
- `commits`: the commit of the checkout, with `-modified` appended when a tracked file in
  `telemem/` or `baselines/longmemeval/` differs from it. Publish `git diff` with such a run.
- `first_answer_at` and `last_answer_at`, in UTC.

A `null` value counts questions that have none, such as those from a checkpoint written
before these fields existed. Each question also carries its own values. `telemem` outputs
add `telemem_settings`: the LLM and embedder (provider, model and sampling settings), the
vector store's provider, `buffer_size` and `similarity_threshold`, read from
`--telemem-config` when the command starts. Keys and endpoint URLs are not copied. If
`tokens` is zero the run warns, because the output then cannot show whether the endpoint
cut the prompts.

The judge audit writes `gold_acceptance` and `wrong_but_topical_acceptance` overall and
`by_type`, and `pairs` lists both verdicts for every question, so any acceptance can be
traced. A wrong answer is never borrowed from a question with the same answer, and an
abstention question never gets another abstention as its wrong answer: a correct judge
has to accept both, and they would be counted against it.

The audit shows the judge bare gold answers, so it cannot tell how the judge treats the
sentences a system writes. A judge can pass the audit and still reject "You stop checking
email by 7 pm" against the gold answer "7 pm". Every run therefore reports two checks of
the verdicts on its own answers, in `summary.judge_checks`. Neither needs a model, and both
look only at answerable questions:

- `gold_verbatim`: answers that state a short gold answer (four words at most) word for
  word and do not abstain. `rejected` counts the ones the judge marked wrong. A few are
  right to reject, because an answer can name the gold answer and assert something else;
  above 10% the judge is too strict for these answers.
- `bare_abstention`: answers that only say there is no information. `accepted` counts the
  ones the judge marked correct. Above 5% the judge is too lenient.

Each check lists the question ids that went the other way, to be read by hand. The run
prints a warning when a check is over its limit, and its judged accuracy should then not
be reported. `summary.empty_answers_n` counts answers with no text; they are scored as
wrong without asking the judge.

## How TeleMem is fed

`add_batch()` writes one summary per chunk: the chunk's last round (a user turn and the
replies to it), with the rounds before it as context. The harness therefore passes every
round of a session, with up to three earlier rounds as context
(`telemem.utils.chunk_with_context`), through `add_batch(..., user_id="user")`. That writes the user's
character memories and the shared `events` memories, which `search()` reads together. Each
question gets a fresh store. The session date is stored with every memory and shown next
to it in the answer prompt.

A LongMemEval-S history has about 249 rounds, and each round costs two summarisation calls
plus any merge calls. One pass over the 500 questions is about 249,000 calls to the LLM in
your TeleMem config, and the dialogue text sent in those calls is about six times what one
`full-context` pass sends. Try `--limit 20` before a full run.

Each result records `rounds_ingested`, `memories_stored` and `ingest_errors`. TeleMem logs
a failed summarisation call and carries on, so that round has no memory; `ingest_errors`
counts those log entries, and the summary adds them up as `ingest_errors_n`. A run where it
is above zero has an incomplete memory store.

## Subsets and context size

- `--limit N` draws a sample stratified by question type. The dataset file is grouped by
  type, so its first N questions are a single type. `--sample-seed` fixes the draw, and the
  output lists every sampled `question_id`. Use the same `--limit` and `--sample-seed` for
  every system you compare; subset numbers are preliminary.
- `full-context` sends the whole history. LongMemEval-S histories run 460k–520k characters
  (about 115k tokens), so the answer model needs a 128k-token context window.
  `--context-char-budget N` caps the history for a smaller model, keeping the most recent
  characters. The summary then reports `context_truncated_n`, and a run where it is above
  zero is not a full-context baseline.

## Long runs

Questions are answered one at a time, so 500 long prompts take hours. Each answered
question is saved to a checkpoint next to `--output` (`<output>.seed<N>.partial.json`).
If a run stops, repeat the same command with `--resume` and it continues from the next
question; the checkpoints are removed once the final output is written. `--resume` refuses
a checkpoint written with a different system, model, dataset file or sample. Transient
API errors are retried `--max-retries` times (default 5) before the run stops.

## Caveats

- The built-in judge is a simplified replication of LongMemEval's official evaluation.
  Output keeps `question_id` + `hypothesis`, so feed it to the official `evaluate_qa.py`
  for paper-grade numbers — and run `--validate-judge` for whichever judge you use.
  The official script's judge is `gpt-4o`. Its prompts with another model are a different,
  unaudited judge: check its labels the same way (`judge_checks()` in `run_telemem.py`
  takes any list of results with a `correct` field).
- Token usage covers answer/judge calls; TeleMem's internal summarization/clustering
  calls go through your configured LLM endpoint — meter them there for full-cost accounting.
- The grep baseline is a simplified, non-agentic approximation of Letta's
  filesystem-and-grep result (keyword overlap scoring, no iterative search). It is a
  floor, not a faithful reproduction. `--grep-char-budget` counts the matched turns; the
  session date lines are added on top.
- `--system telemem` measures the `telemem` package in this checkout through its public
  `add_batch()` and `search()`, with the LLM, embedder and store of `--telemem-config`.
  The output records the package version and that config's models and settings.
- TeleMem's built-in summarisation prompts are written in Chinese, and the character
  prompt asks for a Chinese sentence. On LongMemEval the stored memories can therefore be
  Chinese while the questions and the answer prompt are English.
