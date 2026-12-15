#!/usr/bin/env python3
"""ZH-4O through the `telemem` package.

eval.py runs the research pipeline (telemem_legacy.py). This script runs the
same benchmark through the installed `telemem` package instead: add_batch() to
ingest, search() to retrieve. Everything else is kept as in eval.py, so that the
two results differ only in the memory system:

  - the dialogue is turned into messages the same way (speaker_a is "user",
    speaker_b is "assistant", each line prefixed with the speaker's name);
  - the rounds are built the same way (consecutive messages of one speaker
    merged, then user -> assistant pairs) and each is ingested with three
    earlier rounds as context;
  - the answer prompt, the answer model settings and the scoring are the same.

Usage (from this directory, with the endpoints of config.yaml running):

    python eval_package.py                  # all 28 conversations
    python eval_package.py --limit 2        # a quick check on the first two
    python eval_package.py --workers 4      # four conversations at a time
    python eval_package.py --skip-ingest    # answer again from the existing stores

With a hosted OpenAI-compatible endpoint, give the config's LLM and embedder
`api_key: ${OPENAI_API_KEY}` and add
`--answer-base-url ... --answer-model ... --answer-api-key-env OPENAI_API_KEY
--answer-extra-body '{}'` (the default extra body is a vLLM flag).

Each conversation gets a store of its own, as in the research pipeline. mem0's
FAISS store rewrites the whole index on every insert and filters a search only
after taking the nearest neighbours, so one store for all 28 conversations would
be slow and would retrieve less than it was asked for.

A run can be repeated after an interruption: finished conversations are skipped
and an unfinished one is ingested again from the start. --redo-errors ingests
again the conversations in which TeleMem logged errors.

The script imports whichever `telemem` is installed and uses only add_batch()
and search(). To compare package versions, run it once per
environment with a different --workdir: for example an environment with
`pip install telemem==1.10.2`, and one with this checkout installed
(`uv sync`, or `pip install -e .` at the repository root).
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # eval_score.py; `telemem` itself is whichever version is installed

from eval_score import extract_choice  # noqa: E402

CONTEXT_ROUNDS = 3  # event_chunk_size / person_chunk_size in telemem_legacy.py

# Same text and settings as EvalModel.answer_question_batch; a test checks it.
ANSWER_PROMPT = (
    "阅读以下信息，并基于材料回答最后的问题。\n"
    "材料：{memories}\n"
    "问题：{question}\n"
    "请严格在<eoe>后输出你的答案，答案只能是一个英文字母（A-Z 或 a-z），不要输出任何多余内容。\n"
    "格式示例：<eoe>A"
)


# --------------------------------------------------------------------------- #
#                          Dialogue -> rounds                                 #
# --------------------------------------------------------------------------- #

def dialogue_messages(conversation):
    """The conversation as role/content messages, as EvalModel builds them."""
    speaker_a, speaker_b = conversation["speaker_a"], conversation["speaker_b"]
    messages = []
    for key, chats in conversation.items():
        if key in ("speaker_a", "speaker_b") or "date" in key or "timestamp" in key:
            continue
        for chat in chats:
            if chat["speaker"] == speaker_a:
                messages.append({"role": "user", "content": f"{speaker_a}: {chat['text']}"})
            elif chat["speaker"] == speaker_b:
                messages.append({"role": "assistant", "content": f"{speaker_b}: {chat['text']}"})
            else:
                raise ValueError(f"Unknown speaker: {chat['speaker']}")
    return messages


def research_rounds(messages):
    """Rounds as telemem_legacy.TeleMemory.add() builds them.

    Consecutive messages of one speaker are merged, then every user message
    that is followed by an assistant message forms a round. A message with no
    partner (an assistant message that opens the dialogue, a user message that
    ends it) is left out, as it is there.
    """
    merged = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1] = {"role": message["role"],
                          "content": merged[-1]["content"] + "\n" + message["content"]}
        else:
            merged.append(dict(message))

    rounds, i = [], 0
    while i < len(merged) - 1:
        if merged[i]["role"] == "user" and merged[i + 1]["role"] == "assistant":
            rounds.append([merged[i], merged[i + 1]])
            i += 2
        else:
            i += 1
    return rounds


def round_chunks(rounds, context_rounds=CONTEXT_ROUNDS):
    """One add_batch() chunk per round: up to `context_rounds` earlier rounds, then the round."""
    return [[m for r in rounds[max(0, i - context_rounds):i + 1] for m in r]
            for i in range(len(rounds))]


# --------------------------------------------------------------------------- #
#                          Memory: ingest / retrieve                          #
# --------------------------------------------------------------------------- #

def build_memory(config_path, store_dir):
    """The package's Memory with the LLM and embedder of the config and a store in `store_dir`."""
    import telemem
    from telemem.utils import load_config

    config = load_config(str(config_path))
    config.vector_store.config.path = os.path.join(store_dir, "faiss_db")
    config.history_db_path = os.path.join(store_dir, "history.db")
    return telemem.Memory(config=config)


class StoreFactory:
    """Opens the store of one conversation; `fresh` empties it first."""

    def __init__(self, config_path, workdir):
        self.config_path, self.workdir = config_path, workdir

    def __call__(self, sample_id, fresh=False):
        store_dir = os.path.join(self.workdir, "db", sample_id)
        if fresh:  # anything in it is from an interrupted run
            shutil.rmtree(store_dir, ignore_errors=True)
        os.makedirs(store_dir, exist_ok=True)
        return build_memory(self.config_path, store_dir)


class ClientFactory:
    def __init__(self, args):
        key = os.getenv(args.answer_api_key_env, "") if args.answer_api_key_env else args.answer_api_key
        self.kwargs = dict(base_url=args.answer_base_url, api_key=key or "EMPTY", max_retries=5)

    def __call__(self):
        return OpenAI(**self.kwargs)


def speakers(item):
    return [item["conversation"]["speaker_a"], item["conversation"]["speaker_b"]]


class _ErrorCounter(logging.Handler):
    """Counts the errors TeleMem logs: add_batch() logs a failed round and carries on."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record):
        self.count += 1


def ingest(memory, item):
    """One conversation: a profile per speaker plus shared events, under its own run_id."""
    chunks = round_chunks(research_rounds(dialogue_messages(item["conversation"])))
    errors = _ErrorCounter()
    telemem_log = logging.getLogger("telemem")
    telemem_log.addHandler(errors)
    t0 = time.time()
    try:
        added = memory.add_batch(chunks, user_id=speakers(item), run_id=item["sample_id"])
    finally:
        telemem_log.removeHandler(errors)
    return {"rounds": len(chunks), "memories_stored": len((added or {}).get("results", [])),
            "ingest_errors": errors.count, "ingest_secs": round(time.time() - t0, 1)}


def retrieve(memory, item, question, top_k):
    """The top_k memories for a question, across both speakers' profiles and the events."""
    result = memory.search(question, user_id=speakers(item), run_id=item["sample_id"], limit=top_k)
    hits = result.get("results", []) if isinstance(result, dict) else []
    return "\n".join(hit["memory"] for hit in hits[:top_k] if hit.get("memory"))


# --------------------------------------------------------------------------- #
#                          Answer / score                                     #
# --------------------------------------------------------------------------- #

# What EvalModel sends to its vLLM server; pass --answer-extra-body '{}' to a hosted endpoint.
RESEARCH_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def answer(client, model, memories, question, extra_body=None):
    request = dict(
        model=model,
        messages=[{"role": "system",
                   "content": ANSWER_PROMPT.format(memories=memories, question=question)}],
        temperature=0.0,
    )
    if extra_body is None:
        extra_body = RESEARCH_EXTRA_BODY
    if extra_body:
        request["extra_body"] = extra_body
    response = client.chat.completions.create(**request)
    return response.choices[0].message.content or ""


def score(results):
    """Accuracy over answered questions, counted as eval_score.evaluation_acc counts it."""
    total = correct = 0
    for rows in results.values():
        for row in rows:
            if row.get("answer") is None or not row.get("response"):
                continue
            total += 1
            correct += extract_choice(row["response"]) == row["answer"].upper()
    return {"questions": total, "correct": correct, "accuracy": correct / total if total else 0.0}


# --------------------------------------------------------------------------- #
#                          Run                                                #
# --------------------------------------------------------------------------- #

def _load(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def _save(path, payload):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def process_conversation(args, idx, item, ingest_it, open_memory, make_client):
    """Ingest one conversation if asked to, then answer its questions."""
    memory = open_memory(item["sample_id"], fresh=ingest_it)
    stats = ingest(memory, item) if ingest_it else None
    client = make_client()
    rows = []
    for qa in item["qa"]:
        question = (qa.get("question") or "").strip()
        if not question:
            continue
        t0 = time.time()
        memories = retrieve(memory, item, question, args.top_k)
        t1 = time.time()
        response = answer(client, args.answer_model, memories, question, args.answer_extra_body)
        rows.append({
            "sample_id": item["sample_id"], "question": question, "answer": qa.get("answer", ""),
            "category": qa.get("category", -1), "evidence": qa.get("evidence", []),
            "response": response, "memories": memories,
            "memory_time": t1 - t0, "response_time": time.time() - t1,
        })
    return idx, stats, rows


def _in_worker(job):
    """Process-pool entry point: the real store and answer client."""
    args, idx, item, ingest_it = job
    os.environ.setdefault("TQDM_DISABLE", "1")
    return process_conversation(args, idx, item, ingest_it,
                                StoreFactory(args.config, args.workdir), ClientFactory(args))


def run(args, open_memory=None, make_client=None):
    """Run the benchmark. `open_memory` and `make_client` replace the real store and
    answer client in tests; with them the conversations are processed in this process."""
    import telemem
    import telemem.utils

    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)
    if args.limit:
        data = data[: args.limit]
    os.makedirs(args.workdir, exist_ok=True)
    run_path = os.path.join(args.workdir, "run.json")
    result_path = os.path.join(args.workdir, "result.json")

    state = _load(run_path, {"ingested": {}})
    state.update(
        telemem_version=telemem.__version__,
        # Releases up to 1.10.2 summarise a chunk's last message; later ones its last round.
        summarised_unit="round" if hasattr(telemem.utils, "split_rounds") else "last message",
        top_k=args.top_k, answer_model=args.answer_model, data=os.path.basename(args.data),
    )

    def needs_ingest(sample_id):
        if args.skip_ingest:
            return False
        done = state["ingested"].get(sample_id)
        return done is None or (args.redo_errors and done.get("ingest_errors", 0) > 0)

    jobs = [(args, idx, item, needs_ingest(item["sample_id"])) for idx, item in enumerate(data)]
    in_process = open_memory is not None or make_client is not None or args.workers <= 1
    if in_process:
        open_memory = open_memory or StoreFactory(args.config, args.workdir)
        make_client = make_client or ClientFactory(args)
        finished = (process_conversation(*job, open_memory, make_client) for job in jobs)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        finished = (f.result() for f in as_completed([pool.submit(_in_worker, job) for job in jobs]))

    results = {}
    try:
        for idx, stats, rows in finished:
            sample_id = data[idx]["sample_id"]
            if stats is not None:
                state["ingested"][sample_id] = stats
                _save(run_path, state)
                print(f"[ingest] {sample_id}: {stats}", flush=True)
            results[idx] = rows
            # Same layout as eval.py's result/result.json: conversation index -> rows.
            _save(result_path, {str(i): results[i] for i in sorted(results)})
            print(f"[answer] {sample_id}: {score({idx: rows})}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    state["score"] = score(results)
    state["ingest_errors_n"] = sum(v.get("ingest_errors", 0) for v in state["ingested"].values())
    _save(run_path, state)
    if state["ingest_errors_n"]:
        print(f"WARNING: TeleMem logged {state['ingest_errors_n']} errors while ingesting; "
              "each one can mean a round with no memory. --redo-errors ingests those "
              "conversations again.", file=sys.stderr)
    return state


def main():
    parser = argparse.ArgumentParser(description="ZH-4O through the telemem package")
    parser.add_argument("--data", default=str(HERE.parents[1] / "data" / "zh4o" / "data.json"))
    parser.add_argument("--config", default=str(HERE / "config.yaml"),
                        help="TeleMem config: the LLM and embedder to use (default: config.yaml here)")
    parser.add_argument("--workdir", default="runs/package",
                        help="Stores, result.json and run.json go here; use one per package version")
    parser.add_argument("--workers", type=int, default=1,
                        help="Conversations processed at a time, each in its own process")
    parser.add_argument("--top-k", type=int, default=15,
                        help="Memories per question. The Tech Report reads the top 5 from each of its "
                             "three stores; search() ranks the three scopes together, so 15 is the "
                             "same budget (eval.py passes 10 seeds to its graph retrieval)")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N conversations (0 = all)")
    parser.add_argument("--skip-ingest", action="store_true", help="Answer from the stores already in --workdir")
    parser.add_argument("--redo-errors", action="store_true",
                        help="Ingest again the conversations in which TeleMem logged errors")
    parser.add_argument("--answer-base-url", default="http://localhost:8081/v1")
    parser.add_argument("--answer-model", default="qwen3-8b")
    parser.add_argument("--answer-api-key", default="EMPTY")
    parser.add_argument("--answer-api-key-env", default=None,
                        help="Read the answer endpoint's key from this environment variable instead")
    parser.add_argument("--answer-extra-body", type=json.loads, default=None,
                        help="JSON sent with each answer request (default: the vLLM flag eval.py sends; "
                             "'{}' for none)")
    args = parser.parse_args()

    os.environ.setdefault("TQDM_DISABLE", "1")  # TeleMem draws a progress bar per conversation
    state = run(args)
    print(json.dumps({k: v for k, v in state.items() if k != "ingested"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
