# Part 2 — Model iteration and selection

*Deliverable for Part 2 of the IBM AI Enterprise Workflow capstone: state the
modelling approaches compared, iterate on features / target transformations /
model families, select and re-train the chosen approach on all data, and
summarise the findings.*

---

## 1. Forecasting approach

The business question from Part 1 is a single, fixed-horizon forecast: **the
revenue earned over the 30 days starting on a requested date `d`**. That is
turned into a supervised learning problem, following the suggestion in the
brief:

* **Target** — `y(d) = sum(revenue[d : d + 30 days])`. For a first-of-month
  date this is that month's revenue.
* **One row per forecast start date** — the training data gives one row for
  every day from 2018-02-26 to 2019-07-02 (492 rows for `all`), where a row is
  the information a manager would have known before `d` plus the target.
* **Features** — computed strictly from data *before* `d` (a leakage test in
  `tests/test_features.py` perturbs all revenue on/after `d` and checks the
  feature row does not change):

| Feature | Definition | Why |
|---|---|---|
| `prev_7`, `prev_14`, `prev_30`, `prev_60`, `prev_90` | revenue summed over the trailing N days before `d` | recent level and momentum at several time scales |
| `prev_year_30` | revenue over the same 30-day window one year earlier (0 when unavailable) | annual seasonality seen in Part 1 (Nov–Dec peak) |
| `recent_invoices_30` | mean daily unique invoices over the previous 30 days | activity signal (correlation 0.40 in Part 1) |
| `recent_views_30` | mean daily stream views over the previous 30 days | activity signal (correlation 0.48 in Part 1) |
| `month_sin`, `month_cos` | cyclical month-of-year of the forecast start | smooth monthly seasonality |

A forecast for the next month (2019-08-01 with the training data) is possible
because the feature builder appends one day past the last observation.

*Alternatives considered.* Recursive and ensemble multi-horizon forecasting
(the brief mentions them for projecting three or more months ahead) solve a
problem the business has not asked for: the target is a single 30-day window.
Time-series models such as ARIMA or exponential smoothing were not needed
either — a supervised model on engineered revenue-history features captures
persistence directly, and the same feature matrix scores simple baselines.
The supervised approach keeps the pipeline simple to test, retrain and serve.

## 2. Models compared

All approaches are scored on the **same holdout rows**:

| Approach | What it is | Role |
|---|---|---|
| `ridge` | `StandardScaler` + `RidgeCV` (alphas 0.1/1/10/100 picked by internal CV) | regularised linear model; interpretable reference |
| `random_forest` | `RandomForestRegressor(n_estimators=300, min_samples_leaf=3)`, seed 42 | non-linear, robust to collinearity; candidate |
| `gradient_boosting` | `GradientBoostingRegressor(n_estimators=350, lr=0.05, max_depth=2, min_samples_leaf=4, subsample=0.9)` | shallow boosted trees, regularised for a small dataset |
| `naive_last_30` | baseline: forecast = revenue of the previous 30 days (`prev_30`) | what the business can do today ("repeat last month") |
| `seasonal_naive` | baseline: forecast = same 30-day window one year earlier (`prev_year_30`, fallback `prev_30`) | captures seasonality without learning |

`model_name='auto'` selects the **candidate** with the lowest holdout RMSE and
refits it on all rows. The baselines are scored on the same folds and travel
inside every model bundle and training log so that every report can show what
machine learning adds over simple persistence. `model_name` can also be set to
a specific candidate or baseline.

## 3. Validation design

* **Time-ordered holdout** — the most recent 90 feature rows per series
  (2019-04-04 → 2019-07-02 for `all`; 90 forecasts covering windows into
  August 2019). No shuffling: a random split would train on the future and
  test on the past. The model family is fitted on the earlier rows and scored
  on the holdout rows; the chosen model is then refitted on **all** rows for
  deployment.
* **Metrics** — RMSE (USD of 30-day revenue), MAE, MAPE (%) and bias (% of
  total actual, sign shows systematic over/under-prediction).
* **Selection rule** — lowest holdout RMSE among the three candidates.
* **Limitation** — one 90-day holdout is a single draw. Its window (April–July
  2019) is a fairly stable, rising period; earlier periods in the training data
  contain the November–December 2018 spike and are much harder. Part 3 adds a
  completely unseen evaluation on the production months (Aug–Nov 2019), which
  is the honest final test.

## 4. Iteration: transformations, features and ensembles

`scripts/iteration_experiments.py` re-scores the following changes on the
same `all`-countries holdout (results in
[`reports/part2_iterations.json`](../reports/part2_iterations.json)):

| Experiment | Holdout RMSE | MAPE | Bias | Takeaway |
|---|---:|---:|---:|---|
| baseline: `naive_last_30` | 28,589 | 13.5% | −4.1% | **best score on this holdout** |
| baseline: `seasonal_naive` | 52,053 | 25.5% | −11.2% | seasonality alone is worse |
| candidate: `ridge` (full features) | 82,441 | 40.2% | −40.6% | collinear features + extrapolation hurt |
| candidate: `random_forest` | 45,534 | 21.6% | −18.2% | best candidate |
| candidate: `gradient_boosting` | 54,325 | 25.6% | −25.8% | worse than RF here |
| RF, delta target (`y − prev_30`) | 31,452 | 14.6% | −12.6% | much better: learns a correction to persistence |
| RF, log target (`log1p(y)`) | 48,777 | 23.1% | −22.0% | no gain |
| RF + momentum/yoy-ratio features | 31,578 | 15.2% | −15.3% | similar gain to the delta target |
| GB + momentum/yoy-ratio features | 54,493 | 26.5% | −27.0% | no gain |
| RF, +180-day lookback window | 50,656 | 25.3% | −25.9% | longer window hurts (fewer rows, stale signal) |
| GB, +180-day lookback window | 48,568 | 24.5% | −25.0% | no gain |
| mean of ridge + RF + GB | 59,060 | 28.7% | −28.2% | ridge drags the ensemble down |

**What the iterations taught us.**

1. The target transformation matters more than the learner. Asking the model to
   predict the *change* from the last 30 days (or giving it momentum features)
   cut the random forest's RMSE from 45.5k to 31.5k — it moved the model toward
   persistence, which is the dominant signal.
2. Still, **no candidate beat the naive persistence baseline on the aggregate
   holdout** (28.6k). Thirty-day revenue behaves close to a random walk with
   drift at this scale; the ML candidates overfit the volatile 2018 history
   (large negative bias, −18% to −41%) and do not generalise to the calmer
   April–July 2019 window.
3. The ensemble and the expanded lookbacks did not help; the linear model on
   the full collinear feature set was the weakest.
4. The selected production candidate for `all` is therefore the plain random
   forest (the best candidate by the stated rule), and the baseline comparison
   is kept inside the bundle, the logs and every monitoring report. The
   service makes the gap visible instead of hiding it; Part 3 quantifies it on
   unseen production months.

## 5. Per-series results

![Model comparison](../reports/model_comparison.png)
![Model vs baseline on the holdout](../reports/baseline_comparison.png)

| Series | Selected candidate | Holdout RMSE | Holdout MAPE | Naive RMSE | Naive MAPE | RMSE ratio |
|---|---|---:|---:|---:|---:|---:|
| all | random_forest | 45,534 | 21.6% | 28,589 | 13.5% | 1.59 |
| united_kingdom | random_forest | 38,626 | 20.1% | 26,112 | 12.7% | 1.48 |
| eire | gradient_boosting | 2,865 | 44.6% | 5,416 | 130.9% | 0.53 |
| germany | ridge | 604 | 18.2% | 931 | 29.3% | 0.65 |
| france | random_forest | 542 | 21.5% | 1,277 | 62.3% | 0.42 |
| norway | random_forest | 1,341 | 99.5% | 991 | 117.9% | 1.35 |
| spain | ridge | 423 | 72.4% | 345 | 47.6% | 1.23 |
| hong_kong | random_forest | 2,763 | 1623.7% | 3,529 | 1962.3% | 0.78 |
| portugal | random_forest | 3,902 | 105.4% | 5,416 | 1466.5% | 0.72 |
| singapore | gradient_boosting | 1,331 | 38.4% | 8,152 | 1265.3% | 0.16 |
| netherlands | gradient_boosting | 261 | 186.5% | 372 | 231.3% | 0.70 |

![Model vs baseline by series](../reports/model_vs_baseline_by_series.png)

**Findings.**

* Selected families: random forest 6 series, gradient boosting 3, ridge 2
  (`reports/part2_metrics.json → selected_counts`).
* **Machine learning beats the naive baseline on 7 of the 11 series**
  (Singapore 0.16×, France 0.42×, Eire 0.53×, Germany 0.65×, Netherlands 0.70×,
  Portugal 0.72×, Hong Kong 0.78×) and loses on 4 — the aggregate, the UK,
  Norway and Spain. The aggregate is dominated by the UK, so the two look
  alike.
* The small country series are **sparse and bursty**: for example Singapore
  earns nothing in most months and then $12,310 in one month; Hong Kong and
  Portugal have holdout MAPE above 100% because their 30-day revenue is close
  to zero on many dates. MAPE is therefore not comparable across series;
  RMSE (and the ratio chart) is the fair comparison.
* Six country histories are shorter than the full 611 days, which reduces both
  training rows and holdout coverage for Hong Kong (309 rows) and Singapore
  (329 rows).

## 6. Re-training the selected approach on all data

`aavail.model.model_train` (run via `scripts/train_models.py`) trains the
selected family for every series on **all** feature rows and saves one
artifact per series:

```bash
python scripts/train_models.py
# ... trained all  model=random_forest  rows=492 holdout_rmse=45534 ...
# ... trained united_kingdom ... (11 series in ~11 s)
# saved reports/training_summary.json
```

* Artifacts: `models/sl-<series>-1_0.joblib` (`all`, `united_kingdom`, `eire`,
  `germany`, `france`, `norway`, `spain`, `hong_kong`, `portugal`, `singapore`,
  `netherlands`). Each bundle holds the fitted estimator (or nothing for a
  baseline), the feature list, the chosen family, the validation scores, the
  candidate and baseline holdout scores, the training date range, the target
  mean/std, and the model version/note.
* Each training run appends one JSON line per series to `logs/train-prod.log`
  (series, dates, metrics, runtime, model, version, artifact), which the API
  exposes through `/logfile?kind=train`.
* Prediction for any series and date is `model.model_predict(series, date)`;
  the default date is the first day after the last observation (2019-08-01 for
  series that end on 2019-07-31). Example after training:

  ```
  model_predict("all")            -> 159,722.98 for 2019-08-01  (random_forest)
  model_predict("united_kingdom") -> 152,114.65 for 2019-08-01  (random_forest)
  ```

## 7. Reproduce

```bash
python -m aavail.ingestion --data-dir cs-train     # daily series + cache
python scripts/model_report.py                     # part2_metrics.json + 3 figures
python scripts/iteration_experiments.py            # part2_iterations.json
python scripts/train_models.py                     # models/ + training_summary.json
pytest -q tests                                    # model / feature tests
```

Artifacts: `reports/model_comparison.png`,
`reports/baseline_comparison.png`, `reports/model_vs_baseline_by_series.png`,
`reports/part2_metrics.json`, `reports/part2_iterations.json`,
`reports/training_summary.json`.

## 8. Next steps (to Part 3)

The selected models and the feature builder are ready to be served: the API
takes a series and a date, builds the single feature row and returns the
30-day forecast, logging every prediction. Part 3 wraps this in Flask, tests
it, containerises it, and uses the unseen `cs-production` months to monitor
whether the holdout picture holds — and whether the naive baseline stays as
strong on genuinely future data.
