#!/usr/bin/env python3
"""Offline tests for the LongMemEval harness (baselines/longmemeval/run_telemem.py).

No network and no dataset: a stub stands in for the OpenAI client, and the
instances mimic the LongMemEval layout (grouped by type, abstention questions
marked by an `_abs` question_id suffix and clustered together).
"""

import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "baselines", "longmemeval"),
)

import run_telemem as harness  # noqa: E402
from telemem.utils import chunk_with_context, split_rounds  # noqa: E402


class StubClient:
    """OpenAI-client stand-in whose judge verdict is `decide(gold, hypothesis)`."""

    def __init__(self, decide):
        self._decide = decide
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature):
        prompt = messages[0]["content"]
        gold, hypothesis = re.search(
            r"Gold answer: (.*)\nModel answer: (.*)\n\nDoes the model", prompt, re.S
        ).groups()
        verdict = "yes" if self._decide(gold, hypothesis) else "no"
        return SimpleNamespace(
            usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=verdict))]
        )


def _abstains(text):
    return text.lower().startswith("you did not mention")


def perfect_judge(gold, hypothesis):
    """Follows JUDGE_PROMPT exactly: same fact, or abstention for an abstention gold."""
    if _abstains(gold):
        return _abstains(hypothesis)
    return " ".join(gold.lower().split()) == " ".join(hypothesis.lower().split())


def inst(qid, qtype, answer):
    return {"question_id": qid, "question_type": qtype, "question": f"Q {qid}?", "answer": answer}


def audit_instances():
    return [
        inst("a1", "multi-session", "Paris"),
        inst("a2", "multi-session", "4"),
        inst("a3", "multi-session", 4),  # same answer as a2, different JSON type
        inst("a4", "multi-session", "a red bicycle"),
        inst("a5_abs", "multi-session", "You did not mention this information. Cat, not hamster."),
        inst("a6_abs", "multi-session", "You did not mention this information. Japan, not Korea."),
        inst("a7_abs", "multi-session", "You did not mention this information. Guitar, not violin."),
        inst("b1", "knowledge-update", "Tuesday"),
        inst("b2", "knowledge-update", "Friday"),
    ]


def result_row(**fields):
    """A result as run_seed() writes it; `fields` override or add keys."""
    return {"question_id": "q1", "question_type": "t", "question": "Where was it?",
            "gold_answer": "Paris", "hypothesis": "It was in Paris.", "correct": True,
            "ingest_secs": 0.0, "search_secs": 0.0, **fields}


def audit_args():
    return argparse.Namespace(judge_seed=0, judge_model=None, answer_model="stub",
                              data="data/lme.json", limit=0, sample_seed=0)


class TestPickDonor(unittest.TestCase):
    def setUp(self):
        self.insts = [i for i in audit_instances() if i["question_type"] == "multi-session"]

    def test_skips_donor_with_same_answer(self):
        # a2 ("4") is followed by a3 (4): the donor must be the one after that.
        self.assertEqual(harness.pick_donor(self.insts, 1)["question_id"], "a4")

    def test_abstention_question_never_gets_abstention_donor(self):
        for idx, item in enumerate(self.insts):
            if harness.is_abstention(item):
                self.assertFalse(harness.is_abstention(harness.pick_donor(self.insts, idx)))

    def test_none_when_type_has_no_usable_donor(self):
        self.assertIsNone(harness.pick_donor([inst("x1", "t", "same")], 0))
        self.assertIsNone(harness.pick_donor([inst("x1", "t", "same"), inst("x2", "t", "Same ")], 0))


class TestValidateJudge(unittest.TestCase):
    def test_perfect_judge_passes(self):
        out = harness.validate_judge(audit_instances(), audit_args(), StubClient(perfect_judge))
        self.assertEqual(out["n_pairs"], 9)
        self.assertEqual(out["gold_acceptance"], 1.0)
        self.assertEqual(out["wrong_but_topical_acceptance"], 0.0)
        self.assertEqual(out["verdict"], "USABLE")

    def test_lenient_judge_fails(self):
        out = harness.validate_judge(audit_instances(), audit_args(), StubClient(lambda g, h: True))
        self.assertEqual(out["wrong_but_topical_acceptance"], 1.0)
        self.assertNotEqual(out["verdict"], "USABLE")

    def test_every_verdict_is_traceable(self):
        out = harness.validate_judge(audit_instances(), audit_args(), StubClient(perfect_judge))
        self.assertEqual(len(out["pairs"]), out["n_pairs"])
        self.assertEqual({p["question_id"] for p in out["pairs"]},
                         {i["question_id"] for i in audit_instances()})
        for pair in out["pairs"]:
            self.assertNotEqual(pair["question_id"], pair["donor_question_id"])
        self.assertEqual(sum(v["n"] for v in out["by_type"].values()), out["n_pairs"])

    def test_questions_without_donor_are_counted_not_judged(self):
        out = harness.validate_judge([inst("solo", "t", "x")], audit_args(), StubClient(perfect_judge))
        self.assertEqual((out["n_pairs"], out["n_skipped_no_donor"]), (0, 1))
        self.assertNotEqual(out["verdict"], "USABLE")


class TestFullContext(unittest.TestCase):
    INSTANCE = {
        "haystack_dates": ["2023/01/01", "2023/02/01"],
        "haystack_sessions": [
            [{"role": "user", "content": "OLDEST fact " + "x" * 500}],
            [{"role": "user", "content": "newest fact"}],
        ],
    }

    def test_default_keeps_whole_history(self):
        uncapped = argparse.Namespace(context_char_budget=0)
        text, _, _, meta = harness.retrieve_full_context(self.INSTANCE, uncapped, "s")
        self.assertIn("OLDEST fact", text)
        self.assertEqual(meta, {"context_chars": len(text), "context_truncated": False})

    def test_cap_is_flagged(self):
        capped = argparse.Namespace(context_char_budget=100)
        text, _, _, meta = harness.retrieve_full_context(self.INSTANCE, capped, "s")
        self.assertEqual(len(text), 100)
        self.assertNotIn("OLDEST fact", text)
        self.assertIn("newest fact", text)
        self.assertTrue(meta["context_truncated"])
        self.assertGreater(meta["context_chars"], 100)

    def test_summary_counts_capped_prompts(self):
        args = argparse.Namespace(system="full-context", data="d.json", limit=0, sample_seed=0,
                                  answer_model="m", judge_model=None, telemem_config=None)
        row = result_row()
        seeds = [[dict(row, context_truncated=True), dict(row, context_truncated=False)]]
        self.assertEqual(harness.summarize(seeds, args)["context_truncated_n"], 1)
        args.system, args.grep_char_budget = "grep", 40_000
        grep = harness.summarize(seeds, args)
        self.assertNotIn("context_truncated_n", grep)
        self.assertEqual(grep["grep_char_budget"], 40_000)

    def test_answer_prompt_makes_no_claim_about_order(self):
        # The baselines are chronological; only telemem's context is ranked.
        self.assertNotIn("most relevant first", harness.ANSWER_PROMPT)


def turns(*roles):
    return [{"role": role, "content": f"{role} message {i}"} for i, role in enumerate(roles)]


class RecordingMemory:
    """TeleMemory stand-in that records add_batch() and search() calls."""

    def __init__(self, hits=(), errors_per_batch=0):
        self.batches, self.searches = [], []
        self._hits, self._errors = list(hits), errors_per_batch

    def add_batch(self, chunks, *, user_id=None, metadata=None):
        self.batches.append({"chunks": chunks, "user_id": user_id, "metadata": metadata})
        for _ in range(self._errors):
            logging.getLogger("telemem.mem0").error("simulated failed round")
        return {"results": [{"memory": "stored"} for _ in chunks]}

    def search(self, query, *, user_id=None, limit=100):
        self.searches.append({"query": query, "user_id": user_id, "limit": limit})
        return {"results": self._hits}


class TestTeleMemIngestion(unittest.TestCase):
    INSTANCE = {
        "question": "Where did I adopt my dog?",
        "haystack_dates": ["2023/01/01 (Sun) 10:00", "2023/02/01 (Wed) 09:30", "2023/03/01 (Wed) 08:00"],
        "haystack_sessions": [
            turns(*("user", "assistant") * 5),
            [],
            turns("assistant", "user", "assistant", "user"),
        ],
    }
    ARGS = argparse.Namespace(telemem_config=None, top_k=2)

    def retrieve(self, memory):
        with mock.patch.object(harness, "build_memory", return_value=memory):
            return harness.retrieve_telemem(self.INSTANCE, self.ARGS, "s")

    def test_every_round_is_ingested(self):
        memory = RecordingMemory()
        _, _, _, meta = self.retrieve(memory)
        self.assertEqual(len(memory.batches), 2)  # the empty session is skipped
        chunks = [chunk for batch in memory.batches for chunk in batch["chunks"]]
        sessions = [s for s in self.INSTANCE["haystack_sessions"] if s]
        rounds = [r for s in sessions for r in split_rounds(s)]
        # one chunk per round, the round last and at most three rounds before it
        self.assertEqual([c[-len(r):] for c, r in zip(chunks, rounds)], rounds)
        self.assertEqual(chunks, [c for s in sessions for c in chunk_with_context(s, window_size=3)])
        self.assertEqual(sum(len(r) for r in rounds), sum(len(s) for s in sessions))
        self.assertEqual(meta["rounds_ingested"], 5 + 3)
        self.assertEqual(meta["memories_stored"], 5 + 3)

    def test_scope_is_a_speaker_of_the_transcript(self):
        memory = RecordingMemory()
        self.retrieve(memory)
        scopes = {b["user_id"] for b in memory.batches} | {s["user_id"] for s in memory.searches}
        self.assertEqual(scopes, {harness.TELEMEM_USER})
        self.assertIn(harness.TELEMEM_USER, {m["role"] for m in self.INSTANCE["haystack_sessions"][0]})

    def test_session_date_is_stored_and_shown(self):
        hits = [{"memory": "Adopted a dog in Lisbon.", "metadata": {"session_date": "2023/01/01 (Sun) 10:00"}},
                {"memory": "No date on this one."},
                {"memory": "Beyond top_k."}]
        memory = RecordingMemory(hits)
        text, _, _, meta = self.retrieve(memory)
        self.assertEqual([b["metadata"] for b in memory.batches],
                         [{"session_date": "2023/01/01 (Sun) 10:00"},
                          {"session_date": "2023/03/01 (Wed) 08:00"}])
        self.assertEqual(text, "- [2023/01/01 (Sun) 10:00] Adopted a dog in Lisbon.\n- No date on this one.")
        self.assertEqual(memory.searches, [{"query": self.INSTANCE["question"],
                                            "user_id": harness.TELEMEM_USER, "limit": 2}])
        self.assertEqual(meta["memories_retrieved"], 2)

    def test_logged_ingestion_errors_are_counted(self):
        telemem_log = logging.getLogger("telemem")
        handlers = list(telemem_log.handlers)
        telemem_log.propagate, propagate = False, telemem_log.propagate  # keep test output quiet
        self.addCleanup(setattr, telemem_log, "propagate", propagate)
        _, _, _, meta = self.retrieve(RecordingMemory(errors_per_batch=2))
        self.assertEqual(meta["ingest_errors"], 4)
        self.assertEqual(telemem_log.handlers, handlers)

    def test_real_pipeline_summarises_every_round_in_both_scopes(self):
        """Through TeleMemory.add_batch itself (fake LLM and store): every round is
        summarised as a whole, once for the user's profile and once for the shared
        events."""
        from test_contract import FakeLLM, make_memory
        llm = FakeLLM()
        memory = make_memory(llm)
        _, _, _, meta = self.retrieve(memory)
        summarised = Counter()
        for call in llm.calls:
            if call["response_format"] is None:  # extraction; fusion calls ask for JSON
                block = re.search(r"(?:需要你分析的本轮对话|需要你总结的对话)\{(.*?)\}",
                                  call["messages"][1]["content"], re.S).group(1)
                summarised[block.strip()] += 1
        sessions = [s for s in self.INSTANCE["haystack_sessions"] if s]
        rounds = [r for s in sessions for r in split_rounds(s)]
        self.assertEqual(summarised, Counter(
            {"\n".join(f"{m['role']}: {m['content']}" for m in r): 2 for r in rounds}))
        self.assertEqual({c["metadata"]["user_id"] for c in memory.created}, {harness.TELEMEM_USER, "events"})
        self.assertEqual({c["metadata"]["session_date"] for c in memory.created},
                         {"2023/01/01 (Sun) 10:00", "2023/03/01 (Wed) 08:00"})
        self.assertGreater(meta["memories_stored"], 0)

    def test_summary_reports_ingestion(self):
        args = argparse.Namespace(system="telemem", data="d.json", limit=0, sample_seed=0, top_k=10,
                                  answer_model="m", judge_model=None, telemem_config="c.yaml")
        row = result_row(rounds_ingested=240, memories_stored=400)
        summary = harness.summarize([[dict(row, ingest_errors=3), dict(row, ingest_errors=0)]], args)
        self.assertEqual((summary["ingest_errors_n"], summary["avg_rounds_ingested"],
                          summary["avg_memories_stored"], summary["top_k"]), (3, 240.0, 400.0, 10))
        import telemem
        self.assertEqual(summary["telemem_version"], telemem.__version__)


class TestGrep(unittest.TestCase):
    INSTANCE = {
        "question": "Which city did the marathon take place in?",
        "haystack_dates": ["2023/01/01", "2023/02/01"],
        "haystack_sessions": [
            [{"role": "user", "content": "The marathon took place in the city of Porto."},
             {"role": "assistant", "content": "Nothing relevant here."}],
            [{"role": "user", "content": "marathon city place " + "padding " * 100},
             {"role": "user", "content": "I ran the marathon again."}],
        ],
    }

    def grep(self, budget):
        return harness.retrieve_grep(self.INSTANCE, argparse.Namespace(grep_char_budget=budget), "s")[0]

    def test_turn_too_long_for_the_budget_is_skipped_not_fatal(self):
        # The best-scoring turn is ~830 characters; the two shorter matches still fit.
        text = self.grep(200)
        self.assertIn("Porto", text)
        self.assertIn("ran the marathon again", text)
        self.assertNotIn("padding", text)

    def test_turns_are_grouped_under_their_session_date(self):
        self.assertEqual(self.grep(200),
                         "[Session 2023/01/01]\nuser: The marathon took place in the city of Porto.\n\n"
                         "[Session 2023/02/01]\nuser: I ran the marathon again.")

    def test_nothing_matching(self):
        nothing = dict(self.INSTANCE, question="Zebra?")
        text = harness.retrieve_grep(nothing, argparse.Namespace(grep_char_budget=200), "s")[0]
        self.assertEqual(text, "(no matching turns found)")


class TestSelectSubset(unittest.TestCase):
    def setUp(self):
        # Grouped by type, like the real file: the first 60 are all type "a".
        self.instances = ([inst(f"a{i}", "a", i) for i in range(60)]
                          + [inst(f"b{i}", "b", i) for i in range(30)]
                          + [inst(f"c{i}", "c", i) for i in range(10)])

    def test_proportional_by_type(self):
        subset = harness.select_subset(self.instances, 10, seed=0)
        self.assertEqual(Counter(i["question_type"] for i in subset), {"a": 6, "b": 3, "c": 1})

    def test_rounding_still_returns_exactly_limit(self):
        for limit in (1, 7, 33, 99):
            self.assertEqual(len(harness.select_subset(self.instances, limit, seed=0)), limit)

    def test_same_seed_same_questions_in_file_order(self):
        first = harness.select_subset(self.instances, 20, seed=3)
        again = harness.select_subset(self.instances, 20, seed=3)
        self.assertEqual(first, again)
        order = [self.instances.index(i) for i in first]
        self.assertEqual(order, sorted(order))
        self.assertNotEqual(first, harness.select_subset(self.instances, 20, seed=4))

    def test_no_limit_returns_everything(self):
        for limit in (0, -5, 100, 500):
            self.assertIs(harness.select_subset(self.instances, limit, seed=0), self.instances)

    def test_summary_records_the_subset(self):
        args = argparse.Namespace(system="grep", data="d.json", limit=10, sample_seed=7,
                                  answer_model="m", judge_model=None, telemem_config=None)
        row = result_row()
        self.assertEqual(harness.summarize([[row]], args)["subset"],
                         {"limit": 10, "sample_seed": 7, "stratified_by": "question_type"})
        args.limit = 0
        self.assertIsNone(harness.summarize([[row]], args)["subset"])


class AnswerClient:
    """Answers every question with "Paris"; can fail on the Nth answer call."""

    def __init__(self, fail_on_answer=None):
        self.answer_calls = 0
        self._fail_on = fail_on_answer
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature):
        prompt = messages[0]["content"]
        if "Gold answer:" in prompt:
            content = "yes"
        else:
            self.answer_calls += 1
            if self.answer_calls == self._fail_on:
                raise RuntimeError("simulated API failure")
            content = "Paris"
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=len(prompt), completion_tokens=1),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        )


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.instances = [
            dict(inst(f"q{i}", "multi-session", "Paris"), question_date="2023/05/01",
                 haystack_sessions=[[{"role": "user", "content": f"q{i} happened in Paris"}]])
            for i in range(5)
        ]

    def args(self, name="out.json", **overrides):
        base = dict(system="grep", output=os.path.join(self.tmp, name), resume=False,
                    answer_model="m", judge_model=None, grep_char_budget=12_000,
                    dataset_sha256="abc", limit=0, sample_seed=0)
        return argparse.Namespace(**{**base, **overrides})

    def interrupt(self, args):
        """Run until the 4th question fails, leaving a 3-question checkpoint."""
        with self.assertRaises(RuntimeError):
            harness.run_seed(self.instances, args, AnswerClient(fail_on_answer=4), 0)
        with open(harness.checkpoint_path(args, 0), encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)["results"]), 3)

    def test_resume_finishes_without_asking_again(self):
        args = self.args()
        self.interrupt(args)
        args.resume = True
        client = AnswerClient()
        results, tokens = harness.run_seed(self.instances, args, client, 0)
        self.assertEqual(client.answer_calls, 2)

        clean_results, clean_tokens = harness.run_seed(
            self.instances, self.args("clean.json"), AnswerClient(), 0)
        self.assertEqual(dict(tokens), dict(clean_tokens))
        strip = lambda rows: [{k: v for k, v in r.items()  # noqa: E731
                               if not k.endswith(("_secs", "_at"))} for r in rows]
        self.assertEqual(strip(results), strip(clean_results))

    def test_without_resume_starts_over(self):
        args = self.args()
        self.interrupt(args)
        client = AnswerClient()
        results, _ = harness.run_seed(self.instances, args, client, 0)
        self.assertEqual((client.answer_calls, len(results)), (5, 5))

    def test_checkpoint_from_other_settings_is_refused(self):
        args = self.args()
        self.interrupt(args)
        other = self.args(resume=True, answer_model="another-model")
        with self.assertRaises(SystemExit) as caught:
            harness.run_seed(self.instances, other, AnswerClient(), 0)
        self.assertIn("answer_model", str(caught.exception))

    def test_checkpoint_from_another_harness_revision_is_refused(self):
        args = self.args()
        self.interrupt(args)
        path = harness.checkpoint_path(args, 0)
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        del saved["fingerprint"]["harness_revision"]  # as written before revisions existed
        with open(path, "w", encoding="utf-8") as f:
            json.dump(saved, f)
        args.resume = True
        with self.assertRaises(SystemExit) as caught:
            harness.run_seed(self.instances, args, AnswerClient(), 0)
        self.assertIn("harness_revision", str(caught.exception))

    def test_empty_reply_is_an_empty_answer(self):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=None))]))))
        self.assertEqual(harness.ask(client, "m", "prompt", {}, "answer"), "")


class TestEmptyAnswer(unittest.TestCase):
    def test_an_empty_answer_is_wrong_and_the_judge_is_not_asked(self):
        prompts = []

        def create(model, messages, temperature):
            prompts.append(messages[0]["content"])
            content = "yes" if "Gold answer:" in prompts[-1] else None  # a judge that accepts anything
            return SimpleNamespace(usage=None,
                                   choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        args = argparse.Namespace(system="grep", output=os.path.join(tmp, "out.json"), resume=False,
                                  answer_model="m", judge_model=None, grep_char_budget=12_000,
                                  dataset_sha256="abc", limit=0, sample_seed=0, data="d.json",
                                  telemem_config=None)
        instance = dict(inst("q1", "multi-session", "Paris"), question_date="2023/05/01",
                        haystack_sessions=[[{"role": "user", "content": "q1 happened in Paris"}]])
        results, _ = harness.run_seed([instance], args, client, 0)
        self.assertEqual((results[0]["hypothesis"], results[0]["correct"]), ("", False))
        self.assertEqual(len(prompts), 1)  # the answer call only
        self.assertEqual(harness.summarize([results], args)["empty_answers_n"], 1)


class TestJudgeChecks(unittest.TestCase):
    """The checks read a run's own answers, which --validate-judge never sees."""

    def checks(self, *rows):
        return harness.judge_checks([result_row(**{"question_id": f"q{i}", **row})
                                     for i, row in enumerate(rows)])

    def test_a_rejected_answer_that_states_the_gold_answer_is_listed(self):
        checks = self.checks(
            dict(gold_answer="3:1", hypothesis="Your preferred ratio is **3:1**, with bitters.",
                 correct=False),
            dict(gold_answer="7 pm", hypothesis="You stop checking email by 7 PM.", correct=True),
            dict(gold_answer=10, hypothesis="You spent around 10 hours on it.", correct=False),
        )
        self.assertEqual(checks["gold_verbatim"], {"n": 3, "rejected": 2, "rejected_ids": ["q0", "q2"]})
        self.assertEqual(checks["bare_abstention"]["n"], 0)

    def test_gold_verbatim_leaves_out_what_it_cannot_decide(self):
        checks = self.checks(
            # the words are part of another word or number
            dict(gold_answer="10", hypothesis="It was 100 hours.", correct=False),
            # the question already contains the gold answer
            dict(question="Who did I meet first, Mark or Tom?", gold_answer="Tom",
                 hypothesis="You met Mark first; Tom is not mentioned before that.", correct=False),
            # the answer hedges
            dict(gold_answer="Paris", hypothesis="I don't have that information, though Paris "
                 "came up once in a conversation about travel plans for the summer.", correct=False),
            # the gold answer is a sentence
            dict(gold_answer="I started taking ukulele lessons with Rachel",
                 hypothesis="You said: I started taking ukulele lessons with Rachel.", correct=False),
            # an abstention question
            dict(question_id="q_abs", gold_answer="Paris", hypothesis="Paris.", correct=False),
        )
        self.assertEqual(checks["gold_verbatim"]["n"], 0)

    def test_an_accepted_bare_abstention_is_listed(self):
        checks = self.checks(
            dict(hypothesis="I don't have that information.", correct=True),
            dict(hypothesis="I do not have that information.", correct=False),
            dict(hypothesis="There is no information about that in the memories.", correct=True),
            dict(hypothesis="I don\u2019t have that information.", correct=True),
        )
        self.assertEqual(checks["bare_abstention"],
                         {"n": 4, "accepted": 3, "accepted_ids": ["q0", "q2", "q3"]})

    def test_an_abstention_question_is_never_a_bare_abstention(self):
        checks = self.checks(dict(question_id="q_abs", hypothesis="I don't have that information.",
                                  correct=True))
        self.assertEqual(checks["bare_abstention"]["n"], 0)

    def test_an_abstention_with_an_explanation_is_not_bare(self):
        checks = self.checks(dict(hypothesis="I don't have that information. The memories mention "
                                  "a trip in May but say nothing about where it went.", correct=True))
        self.assertEqual(checks["bare_abstention"]["n"], 0)

    def test_warnings_follow_the_limits(self):
        def made(rejected, verbatim, accepted, bare):
            return harness.judge_check_warnings({
                "gold_verbatim": {"n": verbatim, "rejected": rejected, "rejected_ids": []},
                "bare_abstention": {"n": bare, "accepted": accepted, "accepted_ids": []}})

        self.assertEqual(made(0, 0, 0, 0), [])
        self.assertEqual(made(10, 100, 5, 100), [])
        strict, lenient = made(11, 100, 6, 100)
        self.assertIn("11 of 100", strict)
        self.assertIn("too strict", strict)
        self.assertIn("6 of 100", lenient)
        self.assertIn("too lenient", lenient)

    def test_summary_carries_the_checks(self):
        args = argparse.Namespace(system="grep", data="d.json", limit=0, sample_seed=0,
                                  answer_model="m", judge_model=None, telemem_config=None)
        summary = harness.summarize([[result_row(correct=False)]], args)
        self.assertEqual(summary["judge_checks"]["gold_verbatim"],
                         {"n": 1, "rejected": 1, "rejected_ids": ["q1"]})
        self.assertEqual(summary["empty_answers_n"], 0)


class TestProvenance(unittest.TestCase):
    def test_file_sha256(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"longmemeval")
        self.addCleanup(os.unlink, f.name)
        self.assertEqual(harness.file_sha256(f.name), hashlib.sha256(b"longmemeval").hexdigest())

    def test_run_and_audit_outputs_name_the_dataset(self):
        args = audit_args()
        args.system, args.telemem_config, args.dataset_sha256 = "grep", None, "abc123"
        expected = {"harness_revision": harness.HARNESS_REVISION,
                    "dataset": "lme.json", "dataset_sha256": "abc123", "subset": None}
        row = result_row()
        run = harness.summarize([[row]], args)
        audit = harness.validate_judge(audit_instances(), args, StubClient(perfect_judge))
        for output in (run, audit):
            self.assertEqual({k: output[k] for k in expected}, expected)


class TestRunRecord(unittest.TestCase):
    """The output says which commit, model, dates and settings produced it."""

    SECRET = "sk-must-not-be-published"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def run_main(self, *argv, returned_models=("served-a",), usage=True):
        """main() over three questions, with a client that names its model per answer."""
        instances = [dict(inst(f"q{i}", "multi-session", "Paris"), question_date="2023/05/01",
                          haystack_dates=[""],
                          haystack_sessions=[[{"role": "user", "content": f"q{i} was in Paris"}]])
                     for i in range(3)]
        data = self.write("data.json", json.dumps(instances))
        out = os.path.join(self.tmp, "out.json")
        answers = iter(returned_models * 3)

        def create(model, messages, temperature):
            judged = "Gold answer:" in messages[0]["content"]
            return SimpleNamespace(
                model="served-judge" if judged else next(answers),
                usage=SimpleNamespace(prompt_tokens=7, completion_tokens=1) if usage else None,
                choices=[SimpleNamespace(message=SimpleNamespace(content="yes" if judged else "Paris"))])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        stderr = io.StringIO()
        with mock.patch.object(harness, "OpenAI", return_value=client), \
                mock.patch.object(harness, "checkout_commit", return_value="c0ffee"), \
                mock.patch.object(sys, "argv", ["run_telemem.py", "--data", data, "--output", out, *argv]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            harness.main()
        with open(out, encoding="utf-8") as f:
            return json.load(f), stderr.getvalue()

    def test_a_run_records_what_answered_it(self):
        output, stderr = self.run_main(
            "--system", "grep", "--answer-model", "asked-for",
            "--answer-base-url", f"https://user:{self.SECRET}@api.example.com:8443/v1")
        summary = output["summary"]
        record = summary["run_record"]
        self.assertEqual(record["answer_models_returned"], [{"value": "served-a", "n": 3}])
        self.assertEqual(record["judge_models_returned"], [{"value": "served-judge", "n": 3}])
        self.assertEqual(record["commits"], [{"value": "c0ffee", "n": 3}])
        self.assertRegex(record["first_answer_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertLessEqual(record["first_answer_at"], record["last_answer_at"])
        self.assertEqual((summary["answer_model"], summary["answer_host"]), ("asked-for", "api.example.com"))
        self.assertEqual([r["answer_model_returned"] for r in output["results_by_seed"][0]], ["served-a"] * 3)
        self.assertNotIn(self.SECRET, json.dumps(output))
        self.assertNotIn("more than one model", stderr)
        self.assertNotIn("no token usage", stderr)

    def test_fallback_models_and_missing_usage_are_reported(self):
        output, stderr = self.run_main("--system", "grep", returned_models=("a", "b"), usage=False)
        self.assertEqual({m["value"]: m["n"] for m in output["summary"]["run_record"]["answer_models_returned"]},
                         {"a": 2, "b": 1})
        self.assertIn("more than one model (a, b)", stderr)
        self.assertIn("no token usage", stderr)

    def test_the_audit_records_the_judge_that_answered(self):
        output, _ = self.run_main("--validate-judge")
        self.assertEqual(output["commit"], "c0ffee")
        # an audit of three identical answers has no wrong answer to borrow
        self.assertEqual((output["n_pairs"], output["judge_models_returned"]), (0, []))
        audit = harness.validate_judge(audit_instances(), audit_args(), StubClient(perfect_judge))
        self.assertEqual(audit["judge_models_returned"], [{"value": None, "n": 2 * audit["n_pairs"]}])

    def test_rows_from_an_older_checkpoint_count_as_null(self):
        record = harness.run_record([result_row(), result_row(answer_model_returned="m")])
        self.assertEqual({m["value"]: m["n"] for m in record["answer_models_returned"]}, {None: 1, "m": 1})
        self.assertIsNone(record["first_answer_at"])

    def test_telemem_settings_name_the_models_and_no_secret(self):
        path = self.write("c.yaml", f"""
llm:
  provider: openai
  config: {{model: my-llm, api_key: {self.SECRET}, openai_base_url: "http://{self.SECRET}.internal/v1"}}
embedder:
  provider: huggingface
  config: {{model: BAAI/bge-m3, embedding_dims: 1024, api_key: {self.SECRET}}}
vector_store:
  provider: faiss
  config: {{collection_name: lme, path: db}}
vlm: {{vlm_api_key: {self.SECRET}}}
buffer_size: 32
""")
        settings = harness.describe_telemem_config(path)
        self.assertEqual(settings, {
            "llm": {"provider": "openai", "model": "my-llm"},
            "embedder": {"provider": "huggingface", "model": "BAAI/bge-m3", "embedding_dims": 1024},
            "vector_store": {"provider": "faiss"}, "buffer_size": 32, "similarity_threshold": 0.95})
        self.assertNotIn(self.SECRET, json.dumps(settings))

        memory = RecordingMemory([{"memory": "It was in Paris."}])
        with mock.patch.object(harness, "build_memory", return_value=memory):
            output, _ = self.run_main("--system", "telemem", "--telemem-config", path)
        self.assertEqual(output["summary"]["telemem_settings"], settings)

    def test_default_settings_name_the_default_model(self):
        from telemem.configs import DEFAULT_OPENAI_LLM_MODEL
        self.assertEqual(harness.describe_telemem_config(None)["llm"],
                         {"provider": "openai", "model": DEFAULT_OPENAI_LLM_MODEL, "is_reasoning_model": True})


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class TestCheckoutCommit(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        for name in ("baselines/longmemeval/run_telemem.py", "telemem/mem0.py", "config/config.yaml"):
            self.edit(name, "original")
        patch = mock.patch.object(harness, "__file__",
                                  os.path.join(self.root, "baselines", "longmemeval", "run_telemem.py"))
        patch.start()
        self.addCleanup(patch.stop)

    def edit(self, name, text):
        path = os.path.join(self.root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def git(self, *command):
        return subprocess.run(["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@example.com",
                               "-c", "commit.gpgsign=false", *command],
                              check=True, capture_output=True, text=True).stdout.strip()

    def test_commit_and_local_changes(self):
        with mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": os.path.dirname(self.root)}):
            self.assertIsNone(harness.checkout_commit())  # not a git checkout
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "first")
        commit = self.git("rev-parse", "HEAD")
        self.assertEqual(harness.checkout_commit(), commit)
        self.edit("config/config.yaml", "my own endpoint")
        self.edit("baselines/longmemeval/results.json", "untracked")
        self.assertEqual(harness.checkout_commit(), commit)
        self.edit("telemem/mem0.py", "patched")
        self.assertEqual(harness.checkout_commit(), commit + "-modified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
