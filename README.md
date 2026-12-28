# AAVAIL — AI Workflow Capstone: 30-Day Revenue Forecasting Service

End-to-end implementation of the IBM AI Enterprise Workflow capstone for
**AAVAIL**, a subscription video-streaming company. Management wants a service
that predicts monthly revenue for the **next 30 days** — for all countries
combined and for a single country — so that budget, staffing and content
decisions can be made from a number instead of a spreadsheet.

The repository covers the complete workflow: **data ingestion and EDA → model
comparison and iteration → a Flask API, tests and Docker → post-production
monitoring** on the unseen Aug–Dec 2019 invoices.

![Monthly revenue](reports/eda_monthly_revenue.png)

## Reports

| Part | Report | Main deliverables |
|---|---|---|
| 1 — Data investigation | [`docs/part1-data-story.md`](docs/part1-data-story.md) | business opportunity, testable hypotheses, ideal data, ingestion module, EDA findings |
| 2 — Model iteration | [`docs/part2-modeling.md`](docs/part2-modeling.md) | 30-day-ahead features, candidates + baselines, time-ordered holdout, iterations, per-series selection |
| 3 — Production | [`docs/part3-production.md`](docs/part3-production.md) | Flask API, audit logs, 72 tests, Dockerfile, CI, post-production monitoring |
| **Final report** | [`docs/final-report.md`](docs/final-report.md) | consolidated findings, limitations, recommendations, artifact map |

The original brief is kept in [`docs/assignment-brief.md`](docs/assignment-brief.md).

## Key results

**Data (Part 1).** 21 monthly invoice files → 611 days, 815,011 rows,
**$3.9M revenue** (2017-11-28 → 2019-07-31), 43 countries. The **United Kingdom
earns 90.0%** of revenue (top-10: 97.76%); revenue peaks in **Nov–Dec 2018**
($335k, $365k); Tuesdays are strongest ($10.6k/day) and Saturdays are
effectively zero ($17/day); daily revenue correlates 0.40–0.53 with purchases,
views, streams and invoices.

**Models (Part 2).** Target = revenue over `[d, d + 30 days)`; features =
trailing revenue windows (7/14/30/60/90 days), the same window one year
earlier, 30-day mean invoices/views and month-of-year encodings. On the
time-ordered holdout (last 90 feature rows):

| `all` countries | RMSE | MAPE |
|---|---:|---:|
| naive last 30 days (baseline) | **28,589** | 13.5% |
| random forest (selected candidate) | 45,534 | 21.6% |
| gradient boosting | 54,325 | 25.6% |
| seasonal naive (baseline) | 52,053 | 25.5% |
| ridge | 82,441 | 40.2% |

Iterations (delta target, log target, momentum features, longer lookbacks,
ensemble) are logged in `reports/part2_iterations.json`; the delta target
closes the gap (31.5k) but does not beat persistence on this holdout. The
selected candidate still **beats the naive baseline on 7 of the 10 country
series** (e.g. Singapore 0.16×, France 0.42×, Eire 0.53×). Per-series families:
random forest 6, gradient boosting 3, ridge 2.

**Production (Part 3).** `python scripts/train_models.py` retrains all 11
series on all rows → `models/sl-<series>-1_0.joblib` + `logs/train-prod.log`.
The Flask API serves `/health`, `/train`, `/predict` and `/logfile`; the test
suite has **72 tests** (all passing) with test/production isolation; Docker
trains the models at build time and bundles the tests. On the unseen
`cs-production` months (2019-08-01 → 2019-12-06):

| Monitoring view | MAPE | RMSE | Bias | Status |
|---|---:|---:|---:|---|
| First-of-month forecasts (4) | 27.58% | 80,700 | −12.0% | `warn` |
| Daily rolling forecasts (99 starts) | 19.65% | 66,091 | −8.4% | `ok` |
| Monthly retraining simulation | 20.38% | 68,839 | −8.6% | `warn` |

The model under-forecast the Sep–Nov 2019 ramp (month-start November APE
41.3%); monthly retraining did not fix the drift. Details and business-metric
interpretation are in `docs/part3-production.md` and `docs/final-report.md`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1 — ingest the training invoices into cached daily series; EDA
python -m aavail.ingestion --data-dir cs-train --verbose
python scripts/eda_report.py

# Part 2 — holdout comparison, iteration log, train production models
python scripts/model_report.py
python scripts/iteration_experiments.py
python scripts/train_models.py

# Part 3 — post-production monitoring; serve the API
python scripts/monitoring_report.py
python -m aavail.api                      # http://0.0.0.0:5000

# tests (isolated test environment: tests/_output, test-sl-* artifacts)
./run_tests.sh                            # 72 passed
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | liveness + environment + available model series |
| `/train` | POST / GET | (re)train models; body/query: `series`, `model_name`, `clean`, `test` |
| `/predict?series=all` | GET | forecast all countries combined |
| `/predict?series=united_kingdom&date=2019-07-01` | GET | forecast one country for a date (slug or display name) |
| `/predict/<series>` | GET | path variant, e.g. `/predict/united_kingdom` |
| `/logfile?kind=train|predict|monitor&limit=50` | GET | tail of the JSON-lines audit log |

```bash
curl http://localhost:5000/health
curl "http://localhost:5000/predict?series=all"
# {"series":"all","country":"all countries","target_date":"2019-08-01", ...,
#  "prediction":159722.98,"model":"random_forest","model_version":"1.0"}
curl "http://localhost:5000/predict/united_kingdom?date=2019-07-01"
curl -X POST http://localhost:5000/train -H 'Content-Type: application/json' \
     -d '{"series":["all"]}'
curl "http://localhost:5000/logfile?kind=predict&limit=5"
```

Errors are JSON: 400 for bad/out-of-range dates or parameters, 404 for an
unknown series (with the `available` list), 409 when a series has no trained
model yet, 405 for a wrong method, 500 for data-source errors.

## Docker

```bash
docker build -t aavail-capstone .
docker run --rm -p 5000:5000 aavail-capstone
curl http://localhost:5000/health

# run the bundled unit tests inside the image
docker run --rm aavail-capstone python -m pytest -q tests
```

The image installs `requirements.txt`, copies the API, tests, reports and
starter data, trains the 11 production models during the build, exposes port
5000 with a `/health` HEALTHCHECK and starts `python -m aavail.api`.

## Repository layout

```
aavail/                        Python package (the service)
  config.py                    lazy paths, environment overrides, thresholds
  errors.py                    package exception types
  ingestion.py                 invoice JSON -> daily series (+ CSV cache, CLI)
  features.py                  30-day-ahead feature engineering (no leakage)
  model.py                     candidates, baselines, holdout, bundles, predict
  logging_utils.py             JSON-lines train/predict/monitor logs
  monitoring.py                post-production evaluation + retraining simulation
  api.py                       Flask API (/health, /train, /predict, /logfile)
scripts/
  eda_report.py                Part 1 figures + part1_metrics.json
  model_report.py              Part 2 holdout comparison figures + metrics
  iteration_experiments.py     Part 2 iteration log
  train_models.py              train/save production models
  monitoring_report.py         Part 3 monitoring metrics + figures
reports/                       generated figures and metrics JSON (committed)
docs/                          part reports, final report, original brief
tests/                         72 pytest tests (isolated test environment)
cs-train/                      starter data: monthly invoices 2017-11 .. 2019-07
cs-production/                 starter data: monthly invoices 2019-08 .. 2019-12
solution-guidance/             reference notes shipped with the original brief
Dockerfile, .dockerignore, requirements.txt, run_tests.sh
.github/workflows/tests.yml    CI: pytest on push / PR
```

`cs-train/`, `cs-production/`, `solution-guidance/` and
`docs/assignment-brief.md` are the starter material from
[`aavail/ai-workflow-capstone`](https://github.com/aavail/ai-workflow-capstone).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AAVAIL_ENV` | `prod` | `test` switches model/log dirs to test variants |
| `AAVAIL_DATA_DIR` | `cs-train/` | training invoice JSON folder |
| `AAVAIL_PRODUCTION_DATA_DIR` | `cs-production/` | production invoice JSON folder |
| `AAVAIL_CACHE_DIR` | `data/cache/` | daily CSV cache |
| `AAVAIL_MODEL_DIR` | `models/` | model artifacts |
| `AAVAIL_LOG_DIR` | `logs/` | JSON-lines audit logs |
| `AAVAIL_REPORTS_DIR` | `reports/` | generated figures and metrics |
| `AAVAIL_HOST` / `AAVAIL_PORT` | `0.0.0.0` / `5000` | API bind address |

## Generated artifacts (committed)

`reports/eda_monthly_revenue.png`, `eda_top_countries.png`,
`eda_daily_revenue.png`, `eda_weekday_revenue.png`, `part1_metrics.json`;
`model_comparison.png`, `baseline_comparison.png`,
`model_vs_baseline_by_series.png`, `part2_metrics.json`,
`part2_iterations.json`, `training_summary.json`;
`monitoring_actual_vs_predicted.png`, `monitoring_daily_tracking.png`,
`monitoring_error_over_time.png`, `monitoring_retraining.png`,
`part3_metrics.json`.

Model artifacts (`models/`), logs (`logs/`) and the daily cache
(`data/cache/`) are generated, gitignored, and recreated by the scripts above.

## Verification notes

* `./run_tests.sh` → **72 passed** locally (≈25 s), in the isolated test
  environment.
* The API was exercised against a running server (`/health`, `/predict`,
  `/predict/<series>?date=`, unknown-series 404, `/train`, `/logfile`).
* The monitoring script was run on the real `cs-production` data and wrote the
  metrics, figures and a `monitor` log event.
* The Docker image was built and run locally (Colima + Docker engine on arm64):
  `docker build -t aavail-capstone .` succeeded, the container's `/health`
  healthcheck reached `healthy`, `/predict` answered for all countries and a
  single country, and `docker run --rm aavail-capstone ./run_tests.sh` passed
  72 tests. The GitHub Actions workflow runs the same tests on every push/PR.

## License

MIT — see [`LICENSE`](LICENSE).
