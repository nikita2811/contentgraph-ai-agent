"""
DeepEval evaluation suite (Gemini judge).

Metrics
-------
* FaithfulnessMetric      - output grounded in retrieval context
* AnswerRelevancyMetric   - output addresses the input question
* KeywordCoverageMetric   - expected keywords present in output (custom)

Setup
-----
    python -m pip install google-genai python-dotenv

    .env in the project root:
        GOOGLE_API_KEY=your-gemini-key
        GEMINI_MODEL_NAME=gemini-3.1-flash-lite

Scores are written to scores_latest.json (see conftest.py). Faithfulness and
relevancy are gated by regression_guard.py, not by thresholds in this file.

Run locally (from the project root)
-----------------------------------
    python -m pytest evals/test_rag.py -v
    python evals/regression_guard.py --scores scores_latest.json
    python -m pytest evals/test_rag.py -v -k TestKeywordCoverage   # no API calls

Run in CI
---------
See .github/workflows/eval-regression.yml (set GOOGLE_API_KEY as a secret).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Load before importing deepeval so its settings see these values.
load_dotenv(PROJECT_ROOT / ".env")

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from evals.keyword_coverage import KeywordCoverageMetric

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET_PATH = PROJECT_ROOT / "datasets" / "goldens.json"

KEYWORD_THRESHOLD = float(os.getenv("KEYWORD_THRESHOLD", "0.7"))

JUDGE_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-3.1-flash-lite")


# ---------------------------------------------------------------------------
# Simulated RAG pipeline (replace with your real pipeline)
# ---------------------------------------------------------------------------

def run_pipeline(input_text: str, retrieval_context: list[str]) -> str:
    """
    Placeholder: returns the first 600 characters of the retrieval context.

    It ignores the question, so faithfulness should score high but answer
    relevancy and keyword coverage may fail. Replace it with your real call.
    """
    return " ".join(retrieval_context)[:600]


# ---------------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------------

def load_goldens() -> list[dict]:
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def judge_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        pytest.fail("GOOGLE_API_KEY is not set")
    return GeminiModel(model=JUDGE_MODEL_NAME, api_key=api_key, temperature=0)


@pytest.fixture(scope="session")
def faithfulness_metric(judge_model):
    return FaithfulnessMetric(
        model=judge_model,
        include_reason=True,
    )


@pytest.fixture(scope="session")
def relevancy_metric(judge_model):
    return AnswerRelevancyMetric(
        model=judge_model,
        include_reason=True,
    )


@pytest.fixture(scope="session")
def keyword_metric():
    return KeywordCoverageMetric(threshold=KEYWORD_THRESHOLD)


# ---------------------------------------------------------------------------
# Parametrised test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("golden", load_goldens(), ids=lambda g: g["id"])
def test_rag_pipeline(
    golden,
    faithfulness_metric,
    relevancy_metric,
    keyword_metric,
    record_score,
):
    """Score one golden. Only keyword coverage can fail the test here."""
    actual_output = run_pipeline(
        input_text=golden["input"],
        retrieval_context=golden["retrieval_context"],
    )

    test_case = LLMTestCase(
        input=golden["input"],
        actual_output=actual_output,
        expected_output=golden.get("expected_output"),
        retrieval_context=golden["retrieval_context"],
        metadata={"keywords": golden.get("keywords", [])},
    )

    for name, metric in (
        ("faithfulness", faithfulness_metric),
        ("answer_relevancy", relevancy_metric),
        ("keyword_coverage", keyword_metric),
    ):
        metric.measure(test_case)
        record_score(name, metric.score, metric.is_successful())
        print(f"{name}: {metric.score:.3f}")

    assert keyword_metric.is_successful(), (
        f"keyword coverage {keyword_metric.score:.3f} is below {KEYWORD_THRESHOLD}"
    )


# ---------------------------------------------------------------------------
# Custom metric unit tests (no LLM judge)
# ---------------------------------------------------------------------------

class TestKeywordCoverage:
    """Unit tests for the custom metric - no API calls."""

    def _case(self, output: str, keywords: list[str]) -> LLMTestCase:
        return LLMTestCase(
            input="test",
            actual_output=output,
            metadata={"keywords": keywords},
        )

    def test_full_coverage(self):
        metric = KeywordCoverageMetric(threshold=1.0)
        case = self._case("Paris is the capital of France.", ["Paris", "capital", "France"])
        metric.measure(case)
        assert metric.is_successful()
        assert metric.score == 1.0

    def test_partial_coverage(self):
        # 1 of 3 keywords matched, so the score is about 0.33
        case = self._case("Paris is a city.", ["Paris", "capital", "France"])

        strict = KeywordCoverageMetric(threshold=0.5)
        strict.measure(case)
        assert not strict.is_successful()

        lenient = KeywordCoverageMetric(threshold=0.3)
        lenient.measure(case)
        assert lenient.is_successful()

    def test_zero_coverage_fails(self):
        metric = KeywordCoverageMetric(threshold=0.5)
        case = self._case("The sky is blue.", ["Paris", "capital", "France"])
        metric.measure(case)
        assert not metric.is_successful()
        assert metric.score == 0.0

    def test_case_insensitive(self):
        metric = KeywordCoverageMetric(threshold=1.0)
        case = self._case("PHOTOSYNTHESIS converts sunlight.", ["photosynthesis", "Sunlight"])
        metric.measure(case)
        assert metric.is_successful()

    def test_no_keywords_skipped(self):
        metric = KeywordCoverageMetric(threshold=1.0)
        case = self._case("Some output.", [])
        metric.measure(case)
        assert metric.is_successful()  # vacuously passes