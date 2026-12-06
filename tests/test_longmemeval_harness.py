#!/usr/bin/env python3
"""Offline tests for the LongMemEval harness (baselines/longmemeval/run_telemem.py).

No network and no dataset: a stub stands in for the OpenAI client, and the
instances mimic the LongMemEval layout (grouped by type, abstention questions
marked by an `_abs` question_id suffix and clustered together).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace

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
        args.system = "grep"
        self.assertNotIn("context_truncated_n", harness.summarize(seeds, args))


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
        expected = {"dataset": "lme.json", "dataset_sha256": "abc123", "subset": None}
        row = {"question_type": "t", "correct": True, "ingest_secs": 0.0, "search_secs": 0.0}
        run = harness.summarize([[row]], args)
        audit = harness.validate_judge(audit_instances(), args, StubClient(perfect_judge))
        for output in (run, audit):
            self.assertEqual({k: output[k] for k in expected}, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
