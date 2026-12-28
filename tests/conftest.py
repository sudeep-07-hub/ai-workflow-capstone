"""Pytest configuration for the AAVAIL test suite.

The suite runs with ``AAVAIL_ENV=test`` and every generated artifact is
redirected into ``tests/_output/`` so tests exercise the real code paths
without ever touching production models or logs.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "_output"

os.environ["AAVAIL_ENV"] = "test"
os.environ["AAVAIL_TEST_OUTPUT_DIR"] = str(OUT)
os.environ["AAVAIL_CACHE_DIR"] = str(OUT / "cache")
os.environ["AAVAIL_MODEL_DIR"] = str(OUT / "models")
os.environ["AAVAIL_LOG_DIR"] = str(OUT / "logs")
os.environ["AAVAIL_REPORTS_DIR"] = str(OUT / "reports")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def ts_data():
    """Daily series for ``all`` plus the top-10 countries (cached)."""
    from aavail import ingestion

    return ingestion.fetch_ts(ROOT / "cs-train")


@pytest.fixture(scope="session")
def trained_test_models():
    """Train a small, fast test-mode model set once per test session."""
    from aavail import model

    return model.model_train(test=True, verbose=False)
