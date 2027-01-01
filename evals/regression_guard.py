"""
Regression guard for DeepEval metrics.

Compares the latest scores with scores_baseline.json and fails the CI run
if any metric's mean or pass rate drops by more than REGRESSION_TOLERANCE.

Usage
-----
    python evals/regression_guard.py --scores scores_latest.json
    python evals/regression_guard.py --scores scores_latest.json --update-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASELINE_PATH = Path(__file__).resolve().parent.parent / "scores_baseline.json"
REGRESSION_TOLERANCE = 0.05


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_baseline(scores: dict) -> None:
    BASELINE_PATH.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"  Baseline saved to {BASELINE_PATH}")


def check_regression(latest: dict, baseline: dict) -> list[str]:
    failures = [
        f"{metric} is in the baseline but missing from the latest scores"
        for metric in baseline
        if metric not in latest
    ]
    for metric, stats in latest.items():
        if metric not in baseline:
            print(f"  [new]  {metric}: no baseline yet")
            continue
        for key in ("mean", "pass_rate"):
            new_val = stats.get(key)
            old_val = baseline[metric].get(key)
            if new_val is None or old_val is None:
                continue
            drop = old_val - new_val
            status = "✓" if drop <= REGRESSION_TOLERANCE else "✗"
            print(
                f"  [{status}] {metric}.{key}: "
                f"{old_val:.3f} → {new_val:.3f}  (Δ={-drop:+.3f})"
            )
            if drop > REGRESSION_TOLERANCE:
                failures.append(
                    f"{metric}.{key} dropped {drop:.3f} "
                    f"(baseline={old_val:.3f}, latest={new_val:.3f}, "
                    f"tolerance={REGRESSION_TOLERANCE})"
                )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True, help="Path to latest scores JSON")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write latest scores as the new baseline",
    )
    args = parser.parse_args()

    latest = load_json(Path(args.scores))
    if not latest:
        sys.exit(f"No scores found in {args.scores}")
    baseline = load_json(BASELINE_PATH)

    print("\n=== Regression check ===")
    if not baseline:
        print("  No baseline found, creating one from the current run.")
        save_baseline(latest)
        return

    failures = check_regression(latest, baseline)

    if args.update_baseline:
        save_baseline(latest)

    if failures:
        print("\n=== REGRESSION DETECTED ===")
        for failure in failures:
            print(f"  {failure}")
        sys.exit(1)
    print("\n  All metrics within tolerance. ✓")


if __name__ == "__main__":
    main()