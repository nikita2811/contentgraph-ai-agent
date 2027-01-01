"""Collects metric scores and writes scores_latest.json for regression_guard.py."""
import json
from collections import defaultdict
from pathlib import Path

import pytest

SCORES_PATH = Path(__file__).resolve().parent.parent / "scores_latest.json"
_scores: dict[str, list[tuple[float, bool]]] = defaultdict(list)


def pytest_sessionstart(session):
    # Never let the guard read scores left over from an earlier run.
    SCORES_PATH.unlink(missing_ok=True)


@pytest.fixture
def record_score():
    def record(name: str, score: float, passed: bool) -> None:
        _scores[name].append((score, passed))

    return record


def pytest_sessionfinish(session, exitstatus):
    if not _scores:
        return
    summary = {
        name: {
            "mean": sum(s for s, _ in rows) / len(rows),
            "min": min(s for s, _ in rows),
            "pass_rate": sum(p for _, p in rows) / len(rows),
        }
        for name, rows in _scores.items()
    }
    SCORES_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")