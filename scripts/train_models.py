#!/usr/bin/env python3
"""Train and save the production models for every series.

Run from the repository root::

    python scripts/train_models.py                 # all + top-10 countries
    python scripts/train_models.py --series all,united_kingdom
    python scripts/train_models.py --clean         # rebuild the ingestion cache too

Artifacts land in ``models/sl-<series>-1_0.joblib`` and each run is appended to
``logs/train-prod.log`` (JSON lines).  A summary of the run is written to
``reports/training_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aavail import config, model  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AAVAIL revenue models")
    parser.add_argument("--series", default=None, help="comma-separated series ids (default all)")
    parser.add_argument("--model-name", default=None, help="auto | candidate | baseline name")
    parser.add_argument("--data-dir", default=None, help="invoice JSON directory (default cs-train)")
    parser.add_argument("--clean", action="store_true", help="rebuild the ingestion cache")
    parser.add_argument("--test", action="store_true", help="use the fast isolated test environment")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = _parse_args(argv)
    series = [s.strip() for s in args.series.split(",") if s.strip()] if args.series else None
    summary = model.model_train(
        data_dir=args.data_dir,
        test=True if args.test else None,
        series=series,
        clean=args.clean,
        model_name=args.model_name,
        verbose=True,
    )

    reports = config.reports_dir()
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / ("training_summary_test.json" if summary["test"] else "training_summary.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("saved", out)
    print(f"trained {len(summary['series'])} series in {summary['runtime']} "
          f"(model_version {summary['model_version']})")
    return summary


if __name__ == "__main__":
    main()
