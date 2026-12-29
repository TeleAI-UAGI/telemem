#!/usr/bin/env python3
"""LongMemEval harness implementing TeleMem's evaluation charter.

Charter (docs/evaluation.md), mechanized:
  - baselines before architecture: --system {telemem, full-context, grep}
    runs the SAME answer model + prompt over different retrieval strategies,
    isolating the memory system's contribution from the LLM's
  - multi-seed: --seeds N reports mean ± std across independent runs
  - statistics: per-type Wilson 95% intervals; the summary's reporting note
    forbids claiming a win across overlapping intervals
  - audited judge: the judge prompt is published below, verbatim;
    --validate-judge feeds gold answers (must pass) and shuffled
    wrong-but-topical answers (must fail) and reports both acceptance rates
  - cost/latency: ingestion wall-clock, search latency, token usage
  - same information for every system: each one is shown the session dates,
    and --system telemem ingests every round of every session (see
    retrieve_telemem)
  - reproducibility: every output records what ran, not only what was asked for:
    the commit, the model id the endpoint returned per question, the dates, and
    TeleMem's models and settings (see run_record)

LongMemEval: https://github.com/xiaowu0162/LongMemEval (the current official
release names the file longmemeval_s_cleaned.json; the examples below use the
shorter longmemeval_s.json).

Examples:
    # TeleMem, 5 seeds
    python run_telemem.py --data longmemeval_s.json --system telemem \
        --telemem-config ../../config/config.yaml \
        --answer-base-url http://localhost:8081/v1 --answer-model qwen3-8b \
        --seeds 5 --output results/telemem.json

    # The baselines every table must include
    python run_telemem.py --data longmemeval_s.json --system full-context ...
    python run_telemem.py --data longmemeval_s.json --system grep ...

    # Adversarial judge audit (run before trusting any judged score)
    python run_telemem.py --data longmemeval_s.json --validate-judge ...

NOTE: the built-in judge is a simplified replication of LongMemEval's
official evaluation. Output keeps question_id + hypothesis so the official
scripts can grade for paper-grade numbers.
"""

import argparse
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI

# TeleMem draws a progress bar per add_batch() call: one per session, ~24,000 per pass.
os.environ.setdefault("TQDM_DISABLE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stats import wilson_ci, mean_std  # noqa: E402

ANSWER_PROMPT = """You are a helpful assistant with access to memories of past conversations with the user.

Memories:
{memories}

Current date: {question_date}

Based only on these memories, answer the question below. If the memories contain
no relevant information, say you don't have that information.

Question: {question}
Answer:"""

# Published verbatim per the evaluation charter. Audit it with --validate-judge.
JUDGE_PROMPT = """You are grading a question-answering system. Be strict: the model answer
must contain the specific fact(s) of the gold answer; vague or merely topical
answers are wrong.

Question: {question}
Gold answer: {answer}
Model answer: {hypothesis}

Does the model answer convey the same specific information as the gold answer?
For abstention questions (gold answer indicates the information is unknown/unanswerable),
the model is correct only if it also abstains.

Reply with exactly one word: yes or no."""

# Bumped whenever the text a system puts in front of the answer model changes, so
# results from different revisions are never compared. Recorded in every output.
#   1: up to f11d21c
#   2: telemem ingests every round (was: one memory per session, about its last
#      message); telemem and grep are shown session dates like full-context; grep
#      skips a turn that does not fit instead of stopping; the answer prompt no
#      longer calls the context "most relevant first", which was only true of telemem
#   3: telemem only: the package summarises a whole round (was: the round's last
#      message, with the user's message as context) and the harness takes its
#      rounds from telemem.utils. full-context and grep are the same as in 2
HARNESS_REVISION = 3

# TeleMem's character prompt is told to focus on this name, so it has to be a
# speaker in the transcript. Each question gets a fresh store, so one name is enough.
TELEMEM_USER = "user"

STOPWORDS = set(
    "a an and are as at be but by did do does for from had has have how i if in is it its me my of on or "
    "s t that the their them they this to was we what when where which who will with you your".split()
)


# --------------------------------------------------------------------------- #
#                          Retrieval strategies                               #
# --------------------------------------------------------------------------- #

def build_config(config_path, workdir):
    """The TeleMem config of a run, with its FAISS store and history under `workdir`."""
    from telemem.utils import load_config
    from telemem.configs import TeleMemoryConfig

    if config_path:
        config = load_config(config_path)
        config.vector_store.config.path = os.path.join(workdir, "faiss_db")
        config.history_db_path = os.path.join(workdir, "history.db")
    else:
        config = TeleMemoryConfig(
            vector_store={
                "provider": "faiss",
                "config": {"collection_name": "lme", "path": os.path.join(workdir, "faiss_db")},
            },
            history_db_path=os.path.join(workdir, "history.db"),
        )
    return config


def build_memory(config_path, workdir):
    """Fresh TeleMemory with an isolated FAISS store under `workdir`."""
    import telemem
    return telemem.Memory(config=build_config(config_path, workdir))


# The model settings copied into the output. A list of what to keep, not of what to
# remove: a config also holds keys and endpoint URLs, which must not end up in an output.
PUBLISHED_MODEL_SETTINGS = ("model", "embedding_dims", "temperature", "top_p", "max_tokens",
                            "is_reasoning_model", "reasoning_effort")


def describe_telemem_config(config_path):
    """The parts of a TeleMem config that affect the result and are safe to publish.

    A setting the config does not name is left out: the provider's default applies.
    """
    from telemem.configs import apply_llm_defaults

    config = build_config(config_path, "")
    apply_llm_defaults(config)  # as TeleMemory does, so the default model is named
    described = {}
    for part in ("llm", "embedder"):
        section = getattr(config, part)
        settings = section.config or {}
        described[part] = {"provider": section.provider,
                           **{k: settings[k] for k in PUBLISHED_MODEL_SETTINGS
                              if settings.get(k) is not None}}
    described["vector_store"] = {"provider": config.vector_store.provider}
    described["buffer_size"] = config.buffer_size
    described["similarity_threshold"] = config.similarity_threshold
    return described


def normalize_session(session):
    messages = []
    for turn in session:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    return messages


def session_dates(inst):
    """One date per haystack session ("" where the file has none)."""
    dates = list(inst.get("haystack_dates") or [])
    n = len(inst["haystack_sessions"])
    return (dates + [""] * n)[:n]


class _ErrorCounter(logging.Handler):
    """Counts the errors TeleMem logs: add_batch() logs a failed round and carries on."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record):
        self.count += 1


def retrieve_telemem(inst, args, _suffix):
    """Ingest every round into a fresh TeleMem store, then semantic search.

    Each session goes through add_batch() as one chunk per round (the round and
    up to three earlier rounds as context, from telemem.utils.chunk_with_context),
    which writes both the user's character memories and the shared "events"
    memories that search() reads. The session date is stored with each memory
    and shown next to it, as the baselines show it.
    """
    from telemem.utils import chunk_with_context

    workdir = tempfile.mkdtemp(prefix="lme_tm_")
    errors = _ErrorCounter()
    telemem_log = logging.getLogger("telemem")
    telemem_log.addHandler(errors)
    try:
        memory = build_memory(args.telemem_config, workdir)
        rounds = stored = 0
        t0 = time.time()
        for date, session in zip(session_dates(inst), inst["haystack_sessions"]):
            chunks = chunk_with_context(normalize_session(session))
            if not chunks:
                continue
            added = memory.add_batch(chunks, user_id=TELEMEM_USER,
                                     metadata={"session_date": date} if date else {})
            rounds += len(chunks)
            stored += len((added or {}).get("results", []))
        ingest_s = time.time() - t0

        t0 = time.time()
        result = memory.search(inst["question"], user_id=TELEMEM_USER, limit=args.top_k)
        search_s = time.time() - t0

        hits = result.get("results", []) if isinstance(result, dict) else []
        lines = []
        for hit in hits[: args.top_k]:
            if hit.get("memory"):
                date = (hit.get("metadata") or {}).get("session_date")
                lines.append(f"- [{date}] {hit['memory']}" if date else f"- {hit['memory']}")
        meta = {"rounds_ingested": rounds, "memories_stored": stored,
                "memories_retrieved": len(lines), "ingest_errors": errors.count}
        return ("\n".join(lines) or "(no relevant memories found)", ingest_s, search_s, meta)
    finally:
        telemem_log.removeHandler(errors)
        shutil.rmtree(workdir, ignore_errors=True)


def retrieve_full_context(inst, args, _suffix):
    """Entire history in the prompt.

    Never truncated unless --context-char-budget is set; then the most recent
    characters are kept and the instance is flagged, because a capped prompt is
    no longer a full-context baseline.
    """
    t0 = time.time()
    blocks = []
    for date, session in zip(session_dates(inst), inst["haystack_sessions"]):
        turns = [f"{m['role']}: {m['content']}" for m in normalize_session(session)]
        if turns:
            blocks.append((f"[Session {date}]\n" if date else "") + "\n".join(turns))
    text = "\n\n".join(blocks)
    meta = {"context_chars": len(text), "context_truncated": False}
    if args.context_char_budget and len(text) > args.context_char_budget:
        text = text[-args.context_char_budget:]
        meta["context_truncated"] = True
    return (text, 0.0, time.time() - t0, meta)


def retrieve_grep(inst, args, _suffix):
    """Keyword-grep baseline (Letta-inspired, simplified): no embeddings, no LLM.

    Scores each turn by question-keyword overlap and takes the best-scoring turns
    that fit the budget. They are shown in chronological order under their
    session's date, in the same layout as the full-context baseline.
    """
    t0 = time.time()
    keywords = {w for w in re.findall(r"[a-z0-9]+", inst["question"].lower())
                if len(w) > 2 and w not in STOPWORDS}
    scored = []
    for s_idx, session in enumerate(inst["haystack_sessions"]):
        for t_idx, m in enumerate(normalize_session(session)):
            words = set(re.findall(r"[a-z0-9]+", m["content"].lower()))
            score = len(keywords & words)
            if score:
                scored.append((score, s_idx, t_idx, f"{m['role']}: {m['content']}"))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))

    picked, used = [], 0
    for _score, s_idx, t_idx, line in scored:
        if used + len(line) > args.grep_char_budget:
            continue  # too long for what is left; a shorter turn further down may still fit
        picked.append((s_idx, t_idx, line))
        used += len(line)
    picked.sort()

    dates = session_dates(inst)
    blocks, current = [], None
    for s_idx, _t_idx, line in picked:
        if s_idx != current:
            blocks.append([f"[Session {dates[s_idx]}]"] if dates[s_idx] else [])
            current = s_idx
        blocks[-1].append(line)
    text = "\n\n".join("\n".join(block) for block in blocks)
    return (text or "(no matching turns found)", 0.0, time.time() - t0, {})


RETRIEVERS = {
    "telemem": retrieve_telemem,
    "full-context": retrieve_full_context,
    "grep": retrieve_grep,
}


# --------------------------------------------------------------------------- #
#                          Answer / judge                                     #
# --------------------------------------------------------------------------- #

def ask(client, model, prompt, tokens, bucket, served=None):
    """One completion's text. `served`, if given, gets the model id the endpoint returned,
    under `bucket`; it can differ from the one asked for (an alias, a fallback)."""
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], temperature=0.0
    )
    if served is not None:
        served[bucket] = getattr(response, "model", None)
    if response.usage:
        tokens[f"{bucket}_prompt"] += response.usage.prompt_tokens
        tokens[f"{bucket}_completion"] += response.usage.completion_tokens
    # Some endpoints return no content (e.g. a filtered or reasoning-only reply).
    return (response.choices[0].message.content or "").strip()


def judge(client, model, inst, hypothesis, tokens, served=None):
    verdict = ask(client, model, JUDGE_PROMPT.format(
        question=inst["question"], answer=inst["answer"], hypothesis=hypothesis
    ), tokens, "judge", served)
    return verdict.strip().lower().startswith("yes")


# --------------------------------------------------------------------------- #
#                          Modes                                              #
# --------------------------------------------------------------------------- #

FINGERPRINT_KEYS = (
    "system", "dataset_sha256", "limit", "sample_seed", "answer_base_url", "answer_model",
    "judge_model", "top_k", "context_char_budget", "grep_char_budget", "telemem_config",
)


def checkpoint_path(args, seed):
    return f"{args.output}.seed{seed}.partial.json"


def run_fingerprint(args):
    """Settings a checkpoint must share with the run that continues it."""
    return {"harness_revision": HARNESS_REVISION,
            **{k: getattr(args, k, None) for k in FINGERPRINT_KEYS}}


def save_checkpoint(path, args, results, tokens):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": run_fingerprint(args), "results": results,
                   "tokens": dict(tokens)}, f, ensure_ascii=False)
    os.replace(tmp, path)  # atomic: an interrupted write never corrupts the checkpoint


def load_checkpoint(path, args):
    """Results and token counts of an interrupted run, or ([], {}) to start over."""
    if not (getattr(args, "resume", False) and os.path.exists(path)):
        return [], {}
    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    current = run_fingerprint(args)
    if saved["fingerprint"] != current:
        changed = sorted(k for k in current if saved["fingerprint"].get(k) != current[k])
        sys.exit(f"{path} was written with different settings ({', '.join(changed)}); "
                 "delete it or drop --resume.")
    return saved["results"], saved["tokens"]


def run_seed(instances, args, client, seed):
    """Answer and judge every instance, checkpointing after each one.

    A run of hundreds of long prompts takes hours; the checkpoint means an API
    failure costs one question, not the run. --resume continues from it.
    """
    retriever = RETRIEVERS[args.system]
    path = checkpoint_path(args, seed)
    results, saved_tokens = load_checkpoint(path, args)
    tokens = defaultdict(int, saved_tokens)
    done_ids = {r["question_id"] for r in results}
    if done_ids:
        print(f"[seed {seed}] resuming: {len(done_ids)} of {len(instances)} already answered")
    for i, inst in enumerate(instances):
        if inst["question_id"] in done_ids:
            continue
        memories, ingest_s, search_s, meta = retriever(inst, args, f"{seed}_{i}")
        served = {}
        hypothesis = ask(client, args.answer_model, ANSWER_PROMPT.format(
            memories=memories,
            question_date=inst.get("question_date", "unknown"),
            question=inst["question"],
        ), tokens, "answer", served)
        # No answer is a wrong answer; a judge asked about an empty one may say otherwise.
        correct = bool(hypothesis) and judge(
            client, args.judge_model or args.answer_model, inst, hypothesis, tokens, served)
        results.append({
            "question_id": inst["question_id"],
            "question_type": inst.get("question_type", "unknown"),
            "question": inst["question"],
            "gold_answer": inst["answer"],
            "hypothesis": hypothesis,
            "correct": correct,
            "ingest_secs": round(ingest_s, 2),
            "search_secs": round(search_s, 4),
            "answered_at": utc_now(),
            "answer_model_returned": served.get("answer"),
            "judge_model_returned": served.get("judge"),  # None if the judge was not asked
            "commit": getattr(args, "commit", None),
            **meta,
        })
        save_checkpoint(path, args, results, tokens)
        done = len(results)
        acc = sum(r["correct"] for r in results) / done
        print(f"[seed {seed}] [{done}/{len(instances)}] {inst['question_id']}: "
              f"{'✓' if correct else '✗'}  running acc={acc:.3f}")
    return results, tokens


def is_abstention(inst):
    """LongMemEval marks abstention questions with an `_abs` question_id suffix."""
    return str(inst.get("question_id", "")).endswith("_abs")


def _norm_answer(answer):
    return " ".join(str(answer).lower().split())


def pick_donor(insts, idx):
    """Next same-type instance whose answer is a genuine negative for insts[idx].

    Two kinds of donor are skipped because a correct judge must ACCEPT them,
    which would be counted against it: one whose answer equals the gold, and an
    abstention donor for an abstention question (the judge prompt says any
    abstention is correct there). Returns None if the type has no usable donor.
    """
    inst = insts[idx]
    for step in range(1, len(insts)):
        donor = insts[(idx + step) % len(insts)]
        if _norm_answer(donor["answer"]) == _norm_answer(inst["answer"]):
            continue
        if is_abstention(inst) and is_abstention(donor):
            continue
        return donor
    return None


def _acceptance(pairs, key):
    return sum(p[key] for p in pairs) / max(len(pairs), 1)


def validate_judge(instances, args, client):
    """Adversarial judge audit: gold answers must pass, wrong-but-topical answers must fail.

    Each question's wrong answer is borrowed from another question of the same
    type (see pick_donor). Every pair's two verdicts are kept in the output, so
    any acceptance can be traced to the question that caused it.
    """
    rng = random.Random(args.judge_seed)
    judge_model = args.judge_model or args.answer_model
    by_type = defaultdict(list)
    for inst in instances:
        by_type[inst.get("question_type", "unknown")].append(inst)

    tokens = defaultdict(int)
    returned = []

    def accepts(inst, answer):
        served = {}
        verdict = judge(client, judge_model, inst, str(answer), tokens, served)
        returned.append(served.get("judge"))
        return verdict

    pairs, skipped = [], 0
    for qtype, insts in by_type.items():
        for idx, inst in enumerate(insts):
            donor = pick_donor(insts, idx)
            if donor is None:
                skipped += 1
                continue
            pairs.append({
                "question_id": inst["question_id"],
                "donor_question_id": donor["question_id"],
                "question_type": qtype,
                "abstention": is_abstention(inst),
                "gold_accepted": accepts(inst, inst["answer"]),
                "wrong_accepted": accepts(inst, donor["answer"]),
            })
            if len(pairs) % 20 == 0:
                print(f"[judge audit] {len(pairs)} pairs: "
                      f"gold acceptance={_acceptance(pairs, 'gold_accepted'):.3f}, "
                      f"wrong acceptance={_acceptance(pairs, 'wrong_accepted'):.3f}")

    n = len(pairs)
    gold_rate = _acceptance(pairs, "gold_accepted")
    wrong_rate = _acceptance(pairs, "wrong_accepted")
    per_type = {}
    for qtype in sorted(by_type):
        sub = [p for p in pairs if p["question_type"] == qtype]
        if sub:
            per_type[qtype] = {
                "n": len(sub),
                "gold_acceptance": _acceptance(sub, "gold_accepted"),
                "wrong_but_topical_acceptance": _acceptance(sub, "wrong_accepted"),
            }
    summary = {
        "mode": "judge-validation",
        **provenance(args),
        "commit": getattr(args, "commit", None),
        "audited_at": utc_now(),
        "judge_model": judge_model,
        "judge_models_returned": tally(returned),
        "judge_prompt": JUDGE_PROMPT,
        "n_pairs": n,
        "n_skipped_no_donor": skipped,
        "gold_acceptance": gold_rate,
        "wrong_but_topical_acceptance": wrong_rate,
        "by_type": per_type,
        "verdict": ("USABLE" if n and gold_rate >= 0.95 and wrong_rate <= 0.05
                    else "DO NOT TRUST JUDGED SCORES — see acceptance rates"),
        "tokens": dict(tokens),
        "pairs": pairs,
    }
    _ = rng  # reserved for sampling subsets in future
    return summary


# How an answer says it has nothing to go on. The answer prompt asks for "you don't
# have that information"; the rest are the usual variants.
_ABSTAINS = re.compile(
    r"\bi (?:don't|do not) have\b|\bno (?:relevant |specific )?information\b|\bnot enough information\b"
    r"|\b(?:is|was|are|were) not mentioned\b|\b(?:cannot|can't|unable to|not possible to) (?:find|determine)\b")

SHORT_GOLD_WORDS = 4         # a gold answer this short can be looked for word for word
BARE_ABSTENTION_WORDS = 12   # an abstention this short says nothing else
# Shares of suspect verdicts above which a run's judged accuracy should not be reported.
# Some rejections in the first check are right (the answer names the gold answer and
# then asserts something else), so it gets more room than the second.
MAX_GOLD_VERBATIM_REJECTED = 0.10
MAX_BARE_ABSTENTION_ACCEPTED = 0.05


def _plain(text):
    """Lower-case words and numbers of `text`; punctuation, markdown and spacing dropped."""
    return re.sub(r"[^a-z0-9$%:#']+", " ", str(text).lower().replace("\u2019", "'")).strip()


def judge_checks(rows):
    """Two checks of a judge's verdicts on the answers a run produced, with no model.

    --validate-judge shows the judge bare gold answers, so it cannot tell how the
    judge treats the sentences a system writes. Both checks look at answerable
    questions (abstention questions are left out):

    - gold_verbatim: the gold answer is short and the answer states it word for
      word without also abstaining. A sound judge accepts nearly all of these.
      Questions that contain their own gold answer ("A or B?") are left out,
      since an answer can repeat the words and still pick the other one.
    - bare_abstention: the answer only says it has no information. A sound judge
      accepts none of these.

    Each lists the question ids that went the other way, to be read by hand.
    """
    verbatim, bare = [], []
    for row in rows:
        if is_abstention(row):
            continue
        gold, answer = _plain(row["gold_answer"]), _plain(row["hypothesis"])
        abstains = bool(_ABSTAINS.search(answer))
        if abstains and len(answer.split()) <= BARE_ABSTENTION_WORDS:
            bare.append(row)
        elif (gold and not abstains and len(gold.split()) <= SHORT_GOLD_WORDS
                and f" {gold} " in f" {answer} "
                and f" {gold} " not in f" {_plain(row['question'])} "):
            verbatim.append(row)
    rejected = [r["question_id"] for r in verbatim if not r["correct"]]
    accepted = [r["question_id"] for r in bare if r["correct"]]
    return {
        "gold_verbatim": {"n": len(verbatim), "rejected": len(rejected), "rejected_ids": rejected},
        "bare_abstention": {"n": len(bare), "accepted": len(accepted), "accepted_ids": accepted},
    }


def judge_check_warnings(checks):
    """One sentence per check whose share of suspect verdicts is over its limit."""
    warnings = []
    verbatim, bare = checks["gold_verbatim"], checks["bare_abstention"]
    if verbatim["rejected"] > MAX_GOLD_VERBATIM_REJECTED * verbatim["n"]:
        warnings.append(
            f"the judge rejected {verbatim['rejected']} of {verbatim['n']} answers that state a "
            "short gold answer word for word; it is probably too strict for these answers")
    if bare["accepted"] > MAX_BARE_ABSTENTION_ACCEPTED * bare["n"]:
        warnings.append(
            f"the judge accepted {bare['accepted']} of {bare['n']} answers to answerable "
            "questions that only say there is no information; it is too lenient")
    return warnings


def select_subset(instances, limit, seed):
    """Stratified sample of `limit` instances, proportional by question_type.

    LongMemEval files are grouped by type, so the first N instances are a single
    type. Sampling within each type keeps a subset representative; file order is
    preserved and the same (limit, seed) always picks the same questions.
    """
    if limit <= 0 or limit >= len(instances):
        return instances
    by_type = defaultdict(list)
    for idx, inst in enumerate(instances):
        by_type[inst.get("question_type", "unknown")].append(idx)

    # Largest-remainder allocation of `limit` across types.
    quotas = {t: limit * len(ix) / len(instances) for t, ix in by_type.items()}
    alloc = {t: int(q) for t, q in quotas.items()}
    leftover = limit - sum(alloc.values())
    for t in sorted(quotas, key=lambda t: (alloc[t] - quotas[t], t))[:leftover]:
        alloc[t] += 1

    rng = random.Random(seed)
    chosen = []
    for t in sorted(by_type):
        chosen.extend(rng.sample(by_type[t], alloc[t]))
    return [instances[i] for i in sorted(chosen)]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def checkout_commit():
    """The commit this harness runs from, or None outside a git checkout.

    "-modified" is appended when a tracked file of the package or of this harness
    differs from that commit. Edits elsewhere, such as in config/, do not count.
    """
    here = Path(__file__).resolve().parent

    def git(*command):
        return subprocess.run(["git", "-C", str(here), *command], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--untracked-files=no", "--",
                      str(here), str(here.parents[1] / "telemem"))
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("-modified" if changed else "")


def tally(values):
    """How often each value occurs, most frequent first. A null value is a row that has
    none: the judge was not asked, the endpoint named no model, or the row comes from a
    checkpoint older than the field."""
    return [{"value": value, "n": n} for value, n in Counter(values).most_common()]


def run_record(rows):
    """What answered the questions, and when, counted over the rows themselves.

    A run can be stopped and resumed days later from another commit, and an endpoint
    can answer with another model than the one asked for, so each row carries its own
    values.
    """
    dates = sorted(r["answered_at"] for r in rows if r.get("answered_at"))
    return {
        "first_answer_at": dates[0] if dates else None,
        "last_answer_at": dates[-1] if dates else None,
        "commits": tally(r.get("commit") for r in rows),
        "answer_models_returned": tally(r.get("answer_model_returned") for r in rows),
        "judge_models_returned": tally(r.get("judge_model_returned") for r in rows),
    }


def record_warnings(summary):
    """One sentence per sign that the output cannot show which model saw what."""
    warnings = []
    models = [m["value"] for m in summary["run_record"]["answer_models_returned"] if m["value"]]
    if len(models) > 1:
        warnings.append(f"the endpoint answered with more than one model ({', '.join(models)}); "
                        "the run does not hold the answer model constant")
    if not summary["tokens"].get("answer_prompt"):
        warnings.append("the endpoint reported no token usage, so the output cannot show whether "
                        "the prompts reached the model whole")
    return warnings


def provenance(args):
    """What a result covers: harness revision, dataset file, its hash, any --limit sample."""
    return {
        "harness_revision": HARNESS_REVISION,
        "dataset": os.path.basename(args.data),
        "dataset_sha256": getattr(args, "dataset_sha256", None),
        "subset": ({"limit": args.limit, "sample_seed": args.sample_seed,
                    "stratified_by": "question_type"} if args.limit else None),
    }


def summarize(all_seed_results, args):
    accs = [sum(r["correct"] for r in res) / max(len(res), 1) for res in all_seed_results]
    acc_mean, acc_std = mean_std(accs)

    pooled = [r for res in all_seed_results for r in res]
    by_type = defaultdict(lambda: [0, 0])
    for r in pooled:
        by_type[r["question_type"]][0] += int(r["correct"])
        by_type[r["question_type"]][1] += 1

    per_type = {}
    for qtype, (k, m) in sorted(by_type.items()):
        lo, hi = wilson_ci(k, m)
        per_type[qtype] = {
            "accuracy": k / max(m, 1), "n": m,
            "wilson_95": [round(lo, 4), round(hi, 4)],
        }

    summary = {
        "system": args.system,
        **provenance(args),
        "seeds": len(all_seed_results),
        "n_per_seed": len(all_seed_results[0]) if all_seed_results else 0,
        "accuracy_mean": round(acc_mean, 4),
        "accuracy_std": round(acc_std, 4),
        "accuracy_by_seed": [round(a, 4) for a in accs],
        "accuracy_by_type_pooled": per_type,
        "avg_ingest_secs": round(sum(r["ingest_secs"] for r in pooled) / max(len(pooled), 1), 2),
        "avg_search_secs": round(sum(r["search_secs"] for r in pooled) / max(len(pooled), 1), 4),
        "answer_model": args.answer_model,
        "judge_model": args.judge_model or args.answer_model,
        # Answers with no text. They are scored wrong and the judge is not asked.
        "empty_answers_n": sum(1 for r in pooled if not r["hypothesis"]),
        "judge_checks": judge_checks(pooled),
        # The host only: a base URL can carry credentials.
        "answer_host": urlsplit(getattr(args, "answer_base_url", None) or "").hostname,
        "run_record": run_record(pooled),
        "telemem_config": args.telemem_config,
        "reporting_note": (
            "Charter: single-seed numbers are PRELIMINARY; do not claim a win over another "
            "system when Wilson intervals overlap; judged scores require a --validate-judge "
            "audit reported alongside."
        ),
    }
    if args.system == "full-context":
        summary["context_char_budget"] = getattr(args, "context_char_budget", 0)
        # Prompts (across all seeds) whose history was capped by --context-char-budget.
        summary["context_truncated_n"] = sum(1 for r in pooled if r.get("context_truncated"))
    elif args.system == "grep":
        summary["grep_char_budget"] = getattr(args, "grep_char_budget", None)
    elif args.system == "telemem":
        import telemem
        n = max(len(pooled), 1)
        summary["telemem_version"] = telemem.__version__
        summary["telemem_settings"] = getattr(args, "telemem_settings", None)
        summary["top_k"] = getattr(args, "top_k", None)
        summary["avg_rounds_ingested"] = round(sum(r.get("rounds_ingested", 0) for r in pooled) / n, 1)
        summary["avg_memories_stored"] = round(sum(r.get("memories_stored", 0) for r in pooled) / n, 1)
        # Errors TeleMem logged while ingesting: a failed LLM call loses that round's memory.
        summary["ingest_errors_n"] = sum(r.get("ingest_errors", 0) for r in pooled)
    return summary


def main():
    parser = argparse.ArgumentParser(description="LongMemEval harness (TeleMem evaluation charter)")
    parser.add_argument("--data", required=True, help="Path to longmemeval_s.json (or _m/_oracle)")
    parser.add_argument("--system", choices=sorted(RETRIEVERS), default="telemem")
    parser.add_argument("--telemem-config", default=None)
    parser.add_argument("--answer-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--answer-model", default="gpt-4.1-mini")
    parser.add_argument("--answer-api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--judge-model", default=None, help="Defaults to the answer model")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=1, help="Independent runs (charter: >=5 for headlines)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Stratified sample of N instances, proportional by question_type (0 = all)")
    parser.add_argument("--sample-seed", type=int, default=0, help="Seed for the --limit sample")
    parser.add_argument("--context-char-budget", type=int, default=0,
                        help="full-context: cap history at N characters, most recent kept "
                             "(0 = no cap; a capped run is reported as truncated)")
    parser.add_argument("--grep-char-budget", type=int, default=12_000,
                        help="grep: max characters of matched turns")
    parser.add_argument("--validate-judge", action="store_true",
                        help="Adversarial judge audit instead of a benchmark run")
    parser.add_argument("--judge-seed", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=5,
                        help="Retries per request on rate limits, timeouts and 5xx errors")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run from the checkpoint next to --output")
    parser.add_argument("--output", default="results/telemem_longmemeval.json")
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        instances = json.load(f)
    args.dataset_sha256 = file_sha256(args.data)
    if args.limit <= 0 or args.limit >= len(instances):
        args.limit = 0  # nothing to sample; report the run as the full file
    instances = select_subset(instances, args.limit, args.sample_seed)
    # Read before the first question: a run takes hours, and the files can change under it.
    args.commit = checkout_commit()
    if args.system == "telemem" and not args.validate_judge:
        args.telemem_settings = describe_telemem_config(args.telemem_config)

    client = OpenAI(base_url=args.answer_base_url, api_key=args.answer_api_key,
                    max_retries=args.max_retries)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.validate_judge:
        payload = validate_judge(instances, args, client)
    else:
        all_seed_results, all_tokens = [], defaultdict(int)
        for seed in range(args.seeds):
            results, tokens = run_seed(instances, args, client, seed)
            all_seed_results.append(results)
            for k, v in tokens.items():
                all_tokens[k] += v
        summary = summarize(all_seed_results, args)
        summary["tokens"] = dict(all_tokens)
        payload = {"summary": summary, "results_by_seed": all_seed_results}
        if summary.get("context_truncated_n"):
            print(f"WARNING: history capped in {summary['context_truncated_n']} of "
                  f"{summary['seeds'] * summary['n_per_seed']} prompts by --context-char-budget; "
                  "do not report this run as a full-context baseline.", file=sys.stderr)
        if summary.get("ingest_errors_n"):
            print(f"WARNING: TeleMem logged {summary['ingest_errors_n']} errors while ingesting; "
                  "each one can mean a round with no memory. See ingest_errors per question.",
                  file=sys.stderr)
        if summary["empty_answers_n"]:
            print(f"WARNING: {summary['empty_answers_n']} answers were empty and are scored as "
                  "wrong. Report the count with the accuracy.", file=sys.stderr)
        for warning in record_warnings(summary):
            print(f"WARNING: {warning}.", file=sys.stderr)
        for warning in judge_check_warnings(summary["judge_checks"]):
            print(f"WARNING: {warning}. Do not report the judged accuracy of this run; "
                  "see summary.judge_checks.", file=sys.stderr)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    if not args.validate_judge:  # the final output now holds everything the checkpoints did
        for seed in range(args.seeds):
            if os.path.exists(checkpoint_path(args, seed)):
                os.remove(checkpoint_path(args, seed))

    print("\n=== Summary ===")
    shown = ({k: v for k, v in payload.items() if k != "pairs"} if args.validate_judge
             else payload["summary"])
    print(json.dumps(shown, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
