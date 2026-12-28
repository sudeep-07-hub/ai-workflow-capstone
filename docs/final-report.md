# Final report — AAVAIL 30-day revenue forecasting service

*Consolidated summary of the IBM AI Enterprise Workflow capstone for AAVAIL.
The detailed, part-by-part reports are in [`part1-data-story.md`](part1-data-story.md),
[`part2-modeling.md`](part2-modeling.md) and
[`part3-production.md`](part3-production.md).*

---

## 1. Executive summary

AAVAIL, a subscription video-streaming company, needs to forecast **the revenue
it will earn over the next 30 days** — for all countries combined and for a
single country — as a self-service service that managers can query for any
date. This repository delivers the whole workflow:

1. **Data investigation** — a reusable ingestion module turns 21 months of
   monthly invoice JSON exports (815,011 rows, $3.9M revenue) into gap-free
   daily series for `all` + the top-10 countries; hypotheses were stated,
   tested and visualised (4 EDA figures).
2. **Model iteration and selection** — a 30-day-ahead supervised formulation
   with leakage-free trailing-window features; three candidate learners (ridge,
   random forest, gradient boosting) and two baselines (naive last 30 days,
   seasonal naive) scored on the same time-ordered holdout; iterations over
   target transforms, momentum features, lookback windows and an ensemble are
   logged; the selected family is retrained on all rows for all 11 series.
3. **Production service** — a Flask API (`/health`, `/train`, `/predict`,
   `/logfile`), JSON-lines audit logs, 72 unit tests with test/production
   isolation, a Dockerfile that trains the models at build time and bundles the
   tests, a GitHub Actions workflow, and a post-production monitoring
   analysis on the unseen Aug–Dec 2019 invoices.

**The headline findings.**

* The business is extremely concentrated: the **United Kingdom earns 90.0%**
  of revenue (top-10 countries: 97.76%); revenue peaks in **November–December**
  and AAVAIL earns essentially nothing on Saturdays.
* For the aggregate series, **30-day revenue behaves close to a random walk**:
  the naive "repeat the last 30 days" baseline had the lowest holdout RMSE
  (28.6k vs 45.5k for the best candidate, random forest). The model family
  still beat persistence on **7 of the 10 country series** (e.g. Singapore
  0.16×, France 0.42×, Eire 0.53×).
* On the unseen production months the production model (random forest) scored
  **MAPE 19.65% on daily rolling forecasts (`ok`)** and **27.58% on
  first-of-month forecasts (`warn`)**; it had much lower bias than persistence
  (−8.4% vs −21.6% daily), but it **under-forecast the Sep–Nov 2019 revenue
  ramp** (month-start November APE 41%). Monthly retraining did not fix that
  drift by itself.
* In dollar terms the typical 30-day forecast miss is **$52k–$69k** (about
  20–30% of a ~$232–240k window). The forecast is useful for level and
  direction, not for dollar-exact commitments during a ramp.

## 2. Part 1 — what the data showed

* **Data:** 21 training files (2017-11-28 → 2019-07-31, 611 days, 815,011
  rows, $3,914,197.37, 43 countries) and 5 production files (2019-08-01 →
  2019-12-06, 128 days, 252,359 rows, $1,048,406.26).
* **Data quality issues handled in ingestion:** camelCase / `total_price`
  column aliases, letter-prefixed invoice ids (`C489587`), 3 negative-revenue
  credit days, 116 zero-revenue days (mostly Saturdays), partial first/last
  months, and country series that start later than the aggregate (Hong Kong
  428 days, Singapore 448 days).
* **Findings:** UK 90.0% of revenue; Nov–Dec 2018 peak ($335k, $365k); Jan
  2019 ≈ Jan 2018 (+2.4%); Tuesday strongest ($10.6k/day), Saturday ~$17/day;
  daily revenue correlates 0.40–0.53 with purchases, views, streams and
  invoices; top-10 countries cover 97.76% of revenue.
* **Deliverables:** [`aavail/ingestion.py`](../aavail/ingestion.py),
  [`scripts/eda_report.py`](../scripts/eda_report.py),
  [`reports/part1_metrics.json`](../reports/part1_metrics.json), four EDA
  figures, 17 ingestion tests.

## 3. Part 2 — models, iterations and selection

* **Target:** revenue over `[d, d + 30 days)`; one row per forecast start date
  (492 rows for `all`, 2018-02-26 → 2019-07-02).
* **Features:** trailing revenue sums (7/14/30/60/90 days), the same 30-day
  window one year earlier, 30-day mean unique invoices and views, cyclical
  month encodings. A test perturbs revenue after `d` and asserts the feature
  row does not move.
* **Validation:** most recent 90 feature rows per series (2019-04-04 →
  2019-07-02 for `all`) used as a time-ordered holdout.
* **Holdout result for `all`:** naive last 30 days **28,589** RMSE (MAPE
  13.5%) is the strongest; random forest 45,534 (21.6%), gradient boosting
  54,325 (25.6%), seasonal naive 52,053 (25.5%), ridge 82,441 (40.2%). The
  selected candidate is random forest.
* **Iterations:** delta target (`y − prev_30`) improves RF to 31,452; momentum
  features to 31,578; log target 48,777; +180-day lookback 50,656 (RF) / 48,568
  (GB); ensemble 59,060. No candidate beats the naive baseline on this holdout
  — recorded transparently in every bundle, log and report.
* **Per series:** random forest selected for 6, gradient boosting for 3, ridge
  for 2; the candidate beats the naive baseline for 7 of 11 series.
* **Deployment:** `python scripts/train_models.py` retrains all 11 series on all
  rows (≈11 s) → `models/sl-<series>-1_0.joblib` + `logs/train-prod.log` +
  `reports/training_summary.json`. Default forecast for `all` on 2019-08-01:
  **$159,722.98**.

## 4. Part 3 — production service and monitoring

* **API:** `/health`, `/train` (POST JSON or GET), `/predict` (query or
  `/predict/<series>`, optional `date`; accepts slugs or display names),
  `/logfile?kind=train|predict|monitor`. JSON errors with 400/404/405/409/500
  semantics; every prediction and training run is logged as one JSON line.
* **Tests:** **72 passed in ~25 s** (`./run_tests.sh`), covering ingestion (17),
  features (8), model (13), logging (8), API (17) and monitoring (9). Test
  artifacts are isolated under `tests/_output/` with the `test-sl-` prefix and
  `*-test.log` streams.
* **Docker:** `Dockerfile` (python:3.12-slim) installs dependencies, copies the
  repo (API, models code, tests, data), trains the 11 production models during
  the build, exposes `:5000` with a `/health` HEALTHCHECK, and runs
  `python -m aavail.api`. `.dockerignore` trims the build context. The image
  was built and exercised locally via Colima: build succeeded, the container
  healthcheck reached `healthy`, `/predict` answered for all countries and one
  country, and the bundled `./run_tests.sh` passed 72 tests inside the image.
  GitHub Actions runs the test suite on every push/PR
  (`.github/workflows/tests.yml`).
* **Post-production evaluation** on `cs-production` (2019-08-01 → 2019-12-06,
  99 fully observed forecast starts):

  | View | MAPE | RMSE | Bias | Naive MAPE | Status |
  |---|---:|---:|---:|---:|---|
  | First-of-month (4 forecasts) | 27.58% | 80,700 | −12.0% | 27.27% | `warn` |
  | Daily rolling (99 starts) | 19.65% | 66,091 | −8.4% | 25.17% | `ok` |
  | Monthly retraining simulation | 20.38% | 68,839 | −8.6% | 25.17% | `warn` |

  Month-start forecasts: Aug 14.9% APE, Sep 31.1%, Oct 23.0%, Nov 41.3%;
  forecast total $816k vs actual $927k (−12.0%) — the model systematically
  under-predicted the Sep–Nov ramp (Aug $139k → Nov $325k, +134%). The naive
  baseline had slightly lower monthly RMSE but much larger under-bias (−16.3%
  over the four months). Retraining monthly did not remove the drift (it
  switched model families and still missed November).

## 5. Limitations

* One time-ordered holdout of 90 rows per series; earlier periods of the
  training data (the Nov–Dec 2018 spike) are much more volatile, so the
  holdout score is one draw.
* Only 21 months / one full annual cycle; year-lag features are zero for the
  first 12 months.
* Small-country series are sparse and bursty (Singapore, Hong Kong, Portugal);
  their MAPE is unstable, so RMSE is the fair comparison.
* Production data ends 2019-12-06 → four first-of-month forecasts and 99
  (overlapping) daily windows; the daily scores are correlated and descriptive.
* No customer lifecycle, pricing, marketing-spend or content-release data:
  the model cannot anticipate demand shifts such as the 2019 ramp.
* The service has no authentication (internal tool) and no load-test harness;
  the brief's expected usage is a handful of managers.
* Docker verification ran in a local Colima VM on arm64; small platform/library
  differences can flip a near-tie model selection at build time, so per-series
  families in a fresh image may differ marginally from the reported local run.

## 6. Recommendations and next steps

1. **Model:** add leading indicators / trend-aware features (recent 7-vs-30
   day momentum already helps; marketing spend, content calendar, pricing) and
   consider a hybrid that blends the candidate with the naive baseline, whose
   errors are more evenly spread around the ramp.
2. **Monitoring:** keep the 20%/30% MAPE thresholds; alert on the rolling
   monitor log; extend monitoring to the top countries (the code is
   series-parameterised); compare every new model against the baseline on the
   same windows.
3. **Retraining:** retrain on a schedule but gate the automatic family switch
   (October/November switched from random forest to gradient boosting and lost
   accuracy); keep a model registry/version bump per retrain.
4. **Operations:** add authentication and a production WSGI server (gunicorn)
   in the container, structured log rotation, and a load smoke test.
5. **Data:** extend the history and capture refunds/credits explicitly so
   negative days can be modelled rather than absorbed.

## 7. Reproduce everything

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m aavail.ingestion --data-dir cs-train   # Part 1 cache
python scripts/eda_report.py                     # Part 1 figures + metrics
python scripts/model_report.py                   # Part 2 holdout comparison
python scripts/iteration_experiments.py          # Part 2 iteration log
python scripts/train_models.py                   # Part 2 production models
python scripts/monitoring_report.py              # Part 3 monitoring
python -m aavail.api                             # serve the API on :5000
./run_tests.sh                                   # 72 tests
```

## 8. Artifact map

| Artifact | What it shows |
|---|---|
| `docs/part1-data-story.md` | business opportunity, hypotheses, ideal data, ingestion, EDA |
| `reports/eda_*.png`, `reports/part1_metrics.json` | Part 1 figures and supporting numbers |
| `docs/part2-modeling.md` | approach, candidates, validation, iterations, selection |
| `reports/model_comparison.png`, `baseline_comparison.png`, `model_vs_baseline_by_series.png` | Part 2 figures |
| `reports/part2_metrics.json`, `reports/part2_iterations.json`, `reports/training_summary.json` | Part 2 metrics and iteration log |
| `docs/part3-production.md` | API, logging, TDD, Docker, post-production analysis |
| `reports/monitoring_*.png`, `reports/part3_metrics.json` | Part 3 monitoring figures and numbers |
| `tests/` | 72 pytest tests |
| `Dockerfile`, `.github/workflows/tests.yml`, `run_tests.sh` | container + CI + test runner |
