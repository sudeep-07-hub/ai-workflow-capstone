"""Central configuration for the AAVAIL forecasting service.

All paths are resolved lazily through functions so tests (or a deployment)
can redirect them with environment variables without re-importing the package.

Environment variables
---------------------
``AAVAIL_ENV``                   ``prod`` (default) or ``test``
``AAVAIL_DATA_DIR``              training invoice JSON directory   (default: cs-train/)
``AAVAIL_PRODUCTION_DATA_DIR``   production invoice JSON directory (default: cs-production/)
``AAVAIL_CACHE_DIR``             daily CSV cache root              (default: data/cache/)
``AAVAIL_MODEL_DIR``             model artifacts                   (default: models/, or
                                 models_test/ when ``AAVAIL_ENV=test``)
``AAVAIL_LOG_DIR``               JSON-lines audit logs             (default: logs/, or
                                 logs_test/ when ``AAVAIL_ENV=test``)
``AAVAIL_REPORTS_DIR``           generated figures and metrics     (default: reports/)
"""

from __future__ import annotations

import os
from pathlib import Path

#: repository root (parent of the ``aavail`` package)
REPO_ROOT = Path(__file__).resolve().parents[1]

#: model / service metadata
MODEL_VERSION = "1.0"
MODEL_VERSION_NOTE = "AAVAIL 30-day-ahead monthly revenue forecaster"

#: modelling constants
TOP_N_COUNTRIES = 10
HORIZON_DAYS = 30
MIN_HISTORY_DAYS = 90
LOOKBACK_WINDOWS = (7, 14, 30, 60, 90)

#: monitoring thresholds, in percent error on the 30-day revenue forecast
MONITOR_WARN_MAPE = 20.0
MONITOR_DRIFT_MAPE = 30.0

#: API defaults
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5000


def is_test_env() -> bool:
    """True when the service runs in the isolated ``test`` configuration."""
    return os.environ.get("AAVAIL_ENV", "prod").strip().lower() == "test"


def _env_path(name: str, default: Path) -> Path:
    """Read a path override from ``name`` or fall back to ``default``."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


def data_dir() -> Path:
    """Directory holding the training invoice JSON files."""
    return _env_path("AAVAIL_DATA_DIR", REPO_ROOT / "cs-train")


def production_data_dir() -> Path:
    """Directory holding the post-training (production) invoice JSON files."""
    return _env_path("AAVAIL_PRODUCTION_DATA_DIR", REPO_ROOT / "cs-production")


def cache_dir() -> Path:
    """Root directory for cached daily time-series CSV files."""
    return _env_path("AAVAIL_CACHE_DIR", REPO_ROOT / "data" / "cache")


def model_dir() -> Path:
    """Model artifact directory (``models_test/`` when ``AAVAIL_ENV=test``)."""
    if is_test_env() and not os.environ.get("AAVAIL_MODEL_DIR"):
        return REPO_ROOT / "models_test"
    return _env_path("AAVAIL_MODEL_DIR", REPO_ROOT / "models")


def log_dir() -> Path:
    """Audit-log directory (``logs_test/`` when ``AAVAIL_ENV=test``)."""
    if is_test_env() and not os.environ.get("AAVAIL_LOG_DIR"):
        return REPO_ROOT / "logs_test"
    return _env_path("AAVAIL_LOG_DIR", REPO_ROOT / "logs")


def reports_dir() -> Path:
    """Directory for generated figures, metrics and reports."""
    return _env_path("AAVAIL_REPORTS_DIR", REPO_ROOT / "reports")


def test_output_dir() -> Path:
    """Throw-away output directory used by the test suite."""
    return _env_path("AAVAIL_TEST_OUTPUT_DIR", REPO_ROOT / "tests" / "_output")


def model_prefix(test: bool) -> str:
    """Filename prefix of saved models: ``sl`` (prod) or ``test-sl`` (test)."""
    return "test-sl" if test else "sl"


def model_filename(series: str, version: str = MODEL_VERSION, test: bool = False) -> str:
    """Canonical model filename, e.g. ``sl-all-1_0.joblib``."""
    version_tag = str(version).replace(".", "_")
    return f"{model_prefix(test)}-{series}-{version_tag}.joblib"
