#!/usr/bin/env python3
"""Offline tests for the LongMemEval harness (baselines/longmemeval/run_telemem.py).

No network and no dataset: a stub stands in for the OpenAI client, and the
instances mimic the LongMemEval layout (grouped by type, abstention questions
marked by an `_abs` question_id suffix and clustered together).
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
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
        row = {"question_type": "t", "correct": True, "ingest_secs": 0.0, "search_secs": 0.0}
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


class TestRounds(unittest.TestCase):
    def test_no_message_is_dropped(self):
        for roles in (("user", "assistant") * 3, ("assistant", "user", "assistant"),
                      ("user", "assistant", "user"), ("user",), ("user", "user", "assistant"),
                      ("assistant", "assistant")):
            messages = turns(*roles)
            rounds = harness.split_rounds(messages)
            self.assertEqual([m for r in rounds for m in r], messages, roles)

    def test_a_round_starts_at_each_user_message(self):
        rounds = harness.split_rounds(turns("assistant", "user", "assistant", "user"))
        self.assertEqual([[m["role"] for m in r] for r in rounds],
                         [["assistant"], ["user", "assistant"], ["user"]])

    def test_every_round_ends_exactly_one_chunk(self):
        messages = turns(*("user", "assistant") * 6)
        chunks = harness.round_chunks(messages)
        self.assertEqual([c[-1] for c in chunks], messages[1::2])
        self.assertEqual(max(len(c) for c in chunks), 2 * (harness.CONTEXT_ROUNDS + 1))

    def test_same_chunks_as_telemem_on_alternating_sessions(self):
        from telemem.utils import chunk_with_context
        messages = turns(*("user", "assistant") * 6)
        self.assertEqual(harness.round_chunks(messages),
                         chunk_with_context(messages, window_size=harness.CONTEXT_ROUNDS))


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
        closing = [chunk[-1] for batch in memory.batches for chunk in batch["chunks"]]
        sessions = [s for s in self.INSTANCE["haystack_sessions"] if s]
        self.assertEqual(closing, [r[-1] for s in sessions for r in harness.split_rounds(s)])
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
        """Through TeleMemory.add_batch itself (fake LLM and store): the message a
        memory is written about is the closing message of each round, once for the
        user's profile and once for the shared events."""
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
        closing = [r[-1] for s in sessions for r in harness.split_rounds(s)]
        self.assertEqual(summarised, Counter({f"{m['role']}: {m['content']}": 2 for m in closing}))
        self.assertEqual({c["metadata"]["user_id"] for c in memory.created}, {harness.TELEMEM_USER, "events"})
        self.assertEqual({c["metadata"]["session_date"] for c in memory.created},
                         {"2023/01/01 (Sun) 10:00", "2023/03/01 (Wed) 08:00"})
        self.assertGreater(meta["memories_stored"], 0)

    def test_summary_reports_ingestion(self):
        args = argparse.Namespace(system="telemem", data="d.json", limit=0, sample_seed=0, top_k=10,
                                  answer_model="m", judge_model=None, telemem_config="c.yaml")
        row = {"question_type": "t", "correct": True, "ingest_secs": 0.0, "search_secs": 0.0,
               "rounds_ingested": 240, "memories_stored": 400}
        summary = harness.summarize([[dict(row, ingest_errors=3), dict(row, ingest_errors=0)]], args)
        self.assertEqual((summary["ingest_errors_n"], summary["avg_rounds_ingested"],
                          summary["avg_memories_stored"], summary["top_k"]), (3, 240.0, 400.0, 10))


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
        row = {"question_type": "t", "correct": True, "ingest_secs": 0.0, "search_secs": 0.0}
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
        strip = lambda rows: [{k: v for k, v in r.items() if not k.endswith("_secs")} for r in rows]  # noqa: E731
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
        row = {"question_type": "t", "correct": True, "ingest_secs": 0.0, "search_secs": 0.0}
        run = harness.summarize([[row]], args)
        audit = harness.validate_judge(audit_instances(), args, StubClient(perfect_judge))
        for output in (run, audit):
            self.assertEqual({k: output[k] for k in expected}, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
