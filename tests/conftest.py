"""Pytest configuration for the TeleMem test suite.

Tests that talk to a real LLM/embedding endpoint are skipped unless
TELEMEM_RUN_API_TESTS is set, so the default suite (and CI) runs offline:

    TELEMEM_RUN_API_TESTS=1 OPENAI_API_KEY=sk-... pytest tests/
"""

import os

collect_ignore = []

# The evaluation harnesses live in baselines/, which the sdist does not ship.
_BASELINES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baselines")
if not os.path.isdir(_BASELINES):
    collect_ignore += ["test_eval_stats.py", "test_longmemeval_harness.py",
                       "test_zh4o_package_eval.py"]

if not os.getenv("TELEMEM_RUN_API_TESTS"):
    # test_telemem.py exercises add/search against a live LLM endpoint;
    # test_minimax.py's integration classes need MINIMAX_API_KEY.
    collect_ignore.append("test_telemem.py")

# Memory() instantiation requires an API key to construct the OpenAI client,
# even though no network call is made. Provide a placeholder for offline runs.
os.environ.setdefault("OPENAI_API_KEY", "sk-telemem-offline-tests")
