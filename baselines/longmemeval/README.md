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
| Hold the base model constant | One `--answer-model` for every system; numbers from other vendors' papers are never merged in |
| Audited judge | Judge prompt published verbatim in `run_telemem.py`; `--validate-judge` feeds gold answers (must pass) and wrong-but-topical answers borrowed from another question of the same type (must fail), and reports both acceptance rates plus the two verdicts for every question |
| Multi-seed | `--seeds N` (≥5 for headline claims) → mean ± std |
| Noise-floor awareness | Per-type Wilson 95% intervals in every summary; the reporting note forbids claiming wins across overlapping intervals |
| Cost/latency first-class | Ingestion wall-clock, search latency, and token usage in every run |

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
or `null` for the full file).

The judge audit writes `gold_acceptance` and `wrong_but_topical_acceptance` overall and
`by_type`, and `pairs` lists both verdicts for every question, so any acceptance can be
traced. A wrong answer is never borrowed from a question with the same answer, and an
abstention question never gets another abstention as its wrong answer: a correct judge
has to accept both, and they would be counted against it.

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
- Token usage covers answer/judge calls; TeleMem's internal summarization/clustering
  calls go through your configured LLM endpoint — meter them there for full-cost accounting.
- The grep baseline is a simplified, non-agentic approximation of Letta's
  filesystem-and-grep result (keyword overlap scoring, no iterative search). It is a
  floor, not a faithful reproduction.
