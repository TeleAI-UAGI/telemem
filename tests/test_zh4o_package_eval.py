#!/usr/bin/env python3
"""Offline tests for baselines/telemem/eval_package.py (ZH-4O through the package).

No LLM, no store: stand-ins record what the script asks of TeleMemory and of
the answer model.
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

BASELINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "baselines", "telemem")
sys.path.insert(0, BASELINE)

import eval_package as ev  # noqa: E402


def conversation(*lines, a="甲", b="乙"):
    """A ZH-4O conversation; each line is (speaker, text)."""
    return {"speaker_a": a, "speaker_b": b, "session_1_date_time": "2024-01-01",
            "session_1": [{"speaker": s, "dia_id": f"D1:{i}", "text": t} for i, (s, t) in enumerate(lines)]}


def item(sample_id, *lines, qa=()):
    return {"sample_id": sample_id, "conversation": conversation(*lines), "qa": list(qa)}


TALK = (("甲", "我养了一只猫"), ("乙", "它叫什么"), ("甲", "叫年糕"), ("乙", "好名字"))


class StubMemory:
    def __init__(self, errors_per_batch=0):
        self.batches, self.searches, self.opened = [], [], []
        self._errors = errors_per_batch

    def open(self, sample_id, fresh=False):
        """Stands in for StoreFactory: every conversation gets this same stub."""
        self.opened.append((sample_id, fresh))
        return self

    def add_batch(self, chunks, *, user_id=None, run_id=None):
        self.batches.append({"chunks": chunks, "user_id": user_id, "run_id": run_id})
        for _ in range(self._errors):
            logging.getLogger("telemem.mem0").error("simulated failed round")
        return {"results": [{"memory": "m"}] * (3 * len(chunks))}

    def search(self, query, *, user_id=None, run_id=None, limit=100):
        self.searches.append({"query": query, "user_id": user_id, "run_id": run_id, "limit": limit})
        return {"results": [{"memory": "年糕是甲的猫"}, {"memory": ""}, {"memory": "乙夸了名字"},
                            {"memory": "超出 top_k"}]}



class StubClient:
    """Answer model stand-in: always replies with `reply`."""

    def __init__(self, reply="<eoe>A"):
        self.requests = []
        self._reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))])


class TestDialogue(unittest.TestCase):
    def test_messages_are_built_as_the_research_eval_builds_them(self):
        self.assertEqual(ev.dialogue_messages(conversation(*TALK[:2])), [
            {"role": "user", "content": "甲: 我养了一只猫"},
            {"role": "assistant", "content": "乙: 它叫什么"},
        ])
        with self.assertRaises(ValueError):
            ev.dialogue_messages(conversation(("丙", "路人")))

    def test_rounds_merge_one_speakers_run_and_pair_user_with_assistant(self):
        roles = ["assistant", "user", "user", "assistant", "assistant", "user", "assistant", "user"]
        messages = [{"role": r, "content": f"m{i}"} for i, r in enumerate(roles)]
        rounds = ev.research_rounds(messages)
        self.assertEqual([[m["content"] for m in r] for r in rounds],
                         [["m1\nm2", "m3\nm4"], ["m5", "m6"]])  # m0 and m7 have no partner

    def test_each_chunk_ends_with_its_round_and_has_three_rounds_of_context(self):
        rounds = [[{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
                  for i in range(5)]
        chunks = ev.round_chunks(rounds)
        self.assertEqual([c[-2:] for c in chunks], rounds)
        self.assertEqual([len(c) for c in chunks], [2, 4, 6, 8, 8])


class TestMemoryCalls(unittest.TestCase):
    def test_ingest_gives_each_speaker_a_profile_in_the_conversations_run(self):
        memory = StubMemory(errors_per_batch=2)
        log = logging.getLogger("telemem")
        log.propagate, propagate = False, log.propagate  # keep test output quiet
        self.addCleanup(setattr, log, "propagate", propagate)
        stats = ev.ingest(memory, item("zh4o-1", *TALK))
        self.assertEqual(len(memory.batches), 1)
        batch = memory.batches[0]
        self.assertEqual((batch["user_id"], batch["run_id"]), (["甲", "乙"], "zh4o-1"))
        self.assertEqual([c[-1]["content"] for c in batch["chunks"]], ["乙: 它叫什么", "乙: 好名字"])
        self.assertEqual({k: stats[k] for k in ("rounds", "memories_stored", "ingest_errors")},
                         {"rounds": 2, "memories_stored": 6, "ingest_errors": 2})

    def test_retrieve_searches_both_profiles_within_the_run(self):
        memory = StubMemory()
        text = ev.retrieve(memory, item("zh4o-1", *TALK), "猫叫什么？", top_k=3)
        self.assertEqual(memory.searches, [{"query": "猫叫什么？", "user_id": ["甲", "乙"],
                                            "run_id": "zh4o-1", "limit": 3}])
        self.assertEqual(text, "年糕是甲的猫\n乙夸了名字")


class TestAnswerAndScore(unittest.TestCase):
    def test_prompt_and_settings_match_the_research_eval(self):
        with open(os.path.join(BASELINE, "EvalModel.py"), encoding="utf-8") as f:
            research = f.read()
        for line in ev.ANSWER_PROMPT.split("\n"):
            fragment = line.replace("{memories}", "").replace("{question}", "")
            self.assertIn(fragment, research)
        client = StubClient()
        ev.answer(client, "qwen3-8b", "材料内容", "问题内容")
        request = client.requests[0]
        self.assertEqual(request["messages"], [{"role": "system", "content": ev.ANSWER_PROMPT.format(
            memories="材料内容", question="问题内容")}])
        self.assertEqual((request["temperature"], request["extra_body"]),
                         (0.0, {"chat_template_kwargs": {"enable_thinking": False}}))
        for setting in ('model="qwen3-8b"', "temperature=0.0", '"enable_thinking": False',
                        '{"role": "system", "content": answer_prompt}'):
            self.assertIn(setting, research)

    def test_extra_body_can_be_dropped_for_a_hosted_endpoint(self):
        client = StubClient()
        ev.answer(client, "m", "材料", "问题", extra_body={})
        ev.answer(client, "m", "材料", "问题", extra_body={"reasoning_effort": "none"})
        self.assertNotIn("extra_body", client.requests[0])
        self.assertEqual(client.requests[1]["extra_body"], {"reasoning_effort": "none"})

    def test_score_counts_as_eval_score_does(self):
        rows = [{"answer": "A", "response": "<eoe>A"}, {"answer": "b", "response": "<eoe>B"},
                {"answer": "C", "response": "<eoe>D"}, {"answer": "A", "response": ""}]
        self.assertEqual(ev.score({"0": rows[:2], "1": rows[2:]}),
                         {"questions": 3, "correct": 2, "accuracy": 2 / 3})


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        data = [item("zh4o-1", *TALK, qa=[{"question": "猫叫什么？A 年糕 B 汤圆", "answer": "A"},
                                          {"question": "  ", "answer": "B"}]),
                item("zh4o-2", *TALK, qa=[{"question": "谁养猫？A 乙 B 甲", "answer": "B"}])]
        self.data_path = os.path.join(self.tmp, "data.json")
        with open(self.data_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def args(self, **overrides):
        base = dict(data=self.data_path, workdir=os.path.join(self.tmp, "run"), top_k=10, limit=0,
                    skip_ingest=False, redo_errors=False, workers=1, answer_model="qwen3-8b",
                    answer_extra_body=None)
        return argparse.Namespace(**{**base, **overrides})

    def run_with(self, memory, client=None, **overrides):
        client = client or StubClient()
        return ev.run(self.args(**overrides), open_memory=memory.open, make_client=lambda: client)

    def read(self, name):
        with open(os.path.join(self.tmp, "run", name), encoding="utf-8") as f:
            return json.load(f)

    def test_result_has_the_research_evals_layout_and_a_score(self):
        import telemem
        memory = StubMemory()
        state = self.run_with(memory, StubClient("<eoe>A"))
        result = self.read("result.json")
        self.assertEqual(list(result), ["0", "1"])
        self.assertEqual([len(rows) for rows in result.values()], [1, 1])  # the blank question is skipped
        self.assertEqual({"sample_id", "question", "answer", "response", "memories"} - set(result["0"][0]), set())
        self.assertEqual(state["score"], {"questions": 2, "correct": 1, "accuracy": 0.5})
        recorded = self.read("run.json")
        self.assertEqual((recorded["telemem_version"], recorded["summarised_unit"]),
                         (telemem.__version__, "round"))
        self.assertEqual([b["run_id"] for b in memory.batches], ["zh4o-1", "zh4o-2"])

    def test_each_conversation_gets_its_own_emptied_store(self):
        memory = StubMemory()
        self.run_with(memory)
        self.assertEqual(memory.opened, [("zh4o-1", True), ("zh4o-2", True)])
        factory = ev.StoreFactory("config.yaml", os.path.join(self.tmp, "stores"))
        leftover = os.path.join(self.tmp, "stores", "db", "zh4o-1", "left-by-an-interrupted-run")
        os.makedirs(leftover)
        with mock.patch.object(ev, "build_memory", side_effect=lambda config, store: store) as build:
            store = factory("zh4o-1", fresh=True)
            other = factory("zh4o-2")
        self.assertFalse(os.path.exists(leftover))
        self.assertNotEqual(store, other)
        self.assertEqual(build.call_count, 2)

    def test_a_second_run_does_not_ingest_again(self):
        self.run_with(StubMemory())
        again = StubMemory()
        self.run_with(again)
        self.assertEqual(again.batches, [])
        self.assertEqual(again.opened, [("zh4o-1", False), ("zh4o-2", False)])
        self.assertEqual(len(again.searches), 2)

    def test_an_interrupted_conversation_is_emptied_and_ingested_again(self):
        self.run_with(StubMemory(), limit=1)  # only zh4o-1 is marked done
        memory = StubMemory()
        self.run_with(memory)
        self.assertEqual(memory.opened, [("zh4o-1", False), ("zh4o-2", True)])
        self.assertEqual([b["run_id"] for b in memory.batches], ["zh4o-2"])

    def test_redo_errors_ingests_only_the_conversations_that_logged_errors(self):
        log = logging.getLogger("telemem")
        log.propagate, propagate = False, log.propagate
        self.addCleanup(setattr, log, "propagate", propagate)
        state = self.run_with(StubMemory(errors_per_batch=1), limit=1)
        self.assertEqual(state["ingest_errors_n"], 1)
        memory = StubMemory()
        state = self.run_with(memory, redo_errors=True)
        self.assertEqual(memory.opened, [("zh4o-1", True), ("zh4o-2", True)])
        self.assertEqual(state["ingest_errors_n"], 0)
        untouched = StubMemory()
        self.run_with(untouched, redo_errors=True)
        self.assertEqual(untouched.batches, [])

    def test_skip_ingest_only_answers(self):
        memory = StubMemory()
        self.run_with(memory, skip_ingest=True)
        self.assertEqual(memory.batches, [])
        self.assertEqual(memory.opened, [("zh4o-1", False), ("zh4o-2", False)])

    def test_answer_key_is_read_from_the_named_variable_only(self):
        args = argparse.Namespace(answer_base_url="http://localhost:8081/v1", answer_api_key="EMPTY",
                                  answer_api_key_env=None)
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "from-the-environment"}):
            self.assertEqual(ev.ClientFactory(args).kwargs["api_key"], "EMPTY")
            args.answer_api_key_env = "OPENAI_API_KEY"
            self.assertEqual(ev.ClientFactory(args).kwargs["api_key"], "from-the-environment")


if __name__ == "__main__":
    unittest.main(verbosity=2)
