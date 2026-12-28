# Part 1 — Data Investigation: the AAVAIL revenue story

*Deliverable for Part 1 of the IBM AI Enterprise Workflow capstone. It follows the
brief in [`assignment-brief.md`](assignment-brief.md): restate the business
opportunity, state testable hypotheses, describe the ideal data before looking
at the files, ingest the data with a reusable Python module, and report the
exploratory findings with visualisations.*

---

## 1. The business opportunity, restated

AAVAIL is a subscription video-streaming company. Management has to make
forward-looking decisions — how much to budget for content and operations, how
to staff teams, and what revenue to plan against — and it currently relies on
manual reporting of what has already happened. The opportunity is to turn the
historical invoice exports into a **self-service 30-day revenue forecast**:

* given a **country** (or all countries combined) and a **start date**, return
  the revenue AAVAIL expects to earn over the following **30 days**;
* the forecast must be available for any date a manager asks about — some plan
  at month end (forecasting the next calendar month), others on the 15th — not
  only for "today";
* the tool should be a service (an API) that managers or internal dashboards
  can call, backed by a model that is retrained and monitored, not a one-off
  spreadsheet.

**Business metric.** Revenue in USD over the 30-day forecast window. The value
of the service is that a manager can rely on the number, so the quality metric
is forecast error on future, unseen months (MAPE and RMSE), measured against a
simple "repeat the last 30 days" baseline.

## 2. Testable hypotheses

The brief asks for hypotheses that can be checked with data. Each one below is
tested in this report (or in Part 2 where it is a modelling question) and the
result is stated with the test.

| # | Hypothesis | Test | Result |
|---|---|---|---|
| H1 | Days with more purchases, invoices, streams and views earn more revenue, so activity counts are informative features. | Pearson correlation of daily revenue with the four activity counts. | **Supported, moderately.** Correlations are 0.40–0.53 (views 0.482, purchases 0.525, streams 0.422, invoices 0.404). Activity is useful but noisy. |
| H2 | Revenue has a repeating monthly/seasonal pattern, peaking around November–December. | Monthly totals over the 21 training months; same-month comparisons across the two years. | **Partly supported.** Nov–Dec 2018 is a clear peak ($335k, $365k) and Jan 2019 is almost identical to Jan 2018 ($188k vs $184k, +2.4%), but only one full year is available, so a stable annual cycle is plausible rather than proven. |
| H3 | Revenue is concentrated in a few countries, so a small number of models covers the business. | Share of total revenue by country. | **Strongly supported.** The top-10 countries earn **97.76%** of revenue; the United Kingdom alone earns **90.0%** ($3.52M of $3.91M). |
| H4 | Revenue depends on the day of the week. | Mean daily revenue by weekday. | **Strongly supported.** Tuesday is the best day ($10,582) and Saturday is effectively zero ($17); Sunday is the weakest active day ($3,647). |
| H5 | Some country series do not cover the full training window, so per-country models need per-country validation. | Lengths and date ranges of the cached daily series. | **Supported.** 5 of the 11 series cover all 611 days; Hong Kong (428 days) and Singapore (448 days) start only in April 2018, and six other countries start on slightly later dates. |
| H6 | A model trained on engineered features can beat naive persistence ("repeat the last 30 days") at forecasting the next 30 days. | Time-ordered holdout comparison of candidate models and baselines (Part 2). | **Tested in Part 2** — see [`part2-modeling.md`](part2-modeling.md). |

## 3. The ideal data (stated before reading the files)

Before opening the exports it is worth writing down what data the business
question actually requires, so the ingestion and feature work can be measured
against it.

**Ideal data:**

1. **Transaction-level revenue records** — one row per invoice line, with the
   date, country, customer, invoice id, stream/content id, amount (price) and
   number of views. Transaction rows are needed because revenue is a sum over
   a window and country-level questions require filtering by country.
2. **A daily calendar of at least two years** — one year to estimate the
   seasonal pattern (the same 30-day window a year earlier) and 90+ trailing
   days to build trailing revenue features from the first usable forecast date.
   A year-over-year comparison also needs a matching prior year for the months
   being forecast.
3. **Consistent, clean identifiers** — country names that do not change
   spelling between exports, invoice ids that match across files, one currency,
   and a time zone/date convention that is explicit.
4. **Complete coverage** — every calendar day represented (or an explicit
   zero), so that a rolling 30-day window always covers 30 days.
5. **A future holdout period with known labels** — data after the training
   cut-off to test and monitor forecasts honestly.
6. **Enough volume per modelled country** — a country with a handful of
   invoices a month cannot support its own reliable model; it can be grouped
   into "all countries" instead.
7. **Context for the business metric** — refunds/credits, pricing changes,
   customer churn or acquisition counts, so that unusual movements can be
   explained rather than silently learned as signal.

**Why these matter for this task.** The target is the revenue over
`[start date, start date + 30 days)`. That makes the data a daily time series
problem: features are trailing sums/means over windows, the target is a forward
sum, and validation must be **time-ordered** (train on the past, test on the
future) rather than a random split. Country-level forecasts multiply the
requirement: each country's series is shorter, smaller and noisier than the
aggregate.

## 4. What the data actually provides, and how it is ingested

### 4.1 The exports

| | Training data (`cs-train/`) | Production data (`cs-production/`) |
|---|---|---|
| Files | 21 monthly JSON files | 5 monthly JSON files |
| Rows | 815,011 invoice rows | 252,359 invoice rows |
| Date range | 2017-11-28 → 2019-07-31 (611 days) | 2019-08-01 → 2019-12-06 (128 days) |
| Countries | 43 | 32 |
| Revenue | $3,914,197.37 | $1,048,406.26 |

The exports are lists of invoice records with columns `country`, `customer_id`,
`invoice`, `price`, `stream_id`, `times_viewed`, `year`, `month`, `day` — but
not uniformly named:

* some files use `total_price` instead of `price` (e.g. `invoices-2017-12.json`);
* some use `StreamID` and `TimesViewed` instead of `stream_id` / `times_viewed`
  (e.g. `invoices-2018-01.json`);
* 15,467 training invoice ids carry a letter prefix such as `C489587`, so the
  same invoice would not match across rows unless the letters are removed;
* the first training month starts on **28 November 2017** and the last
  production month ends on **6 December 2019** — both are partial months;
* a handful of days have **negative revenue** (credits/refunds): 3 days in
  training, the largest −$44,990 on 2018-04-26; 116 days have zero revenue
  (mostly Saturdays, see H4);
* `customer_id` is missing for a large share of rows; it is not used by the
  model and is kept as nullable.

### 4.2 The ingestion module (`aavail/ingestion.py`)

The ingestion code is a Python module, not a notebook, so the same functions
are used by the EDA script, the model, the API and the tests.

| Function | Purpose |
|---|---|
| `list_invoice_files(data_dir)` | Validate the folder and return its sorted JSON files. |
| `normalise_columns(df)` | Map camelCase / `total_price` variants to one schema; reject duplicate or missing columns. |
| `fetch_data(data_dir)` | Read every file, clean invoice ids to digits, coerce and validate numeric columns and calendar dates, sort by date and add `invoice_date`. |
| `top_countries(df, n=10)` | Rank countries by total revenue. |
| `aggregate_daily(df, country=None)` | Aggregate invoice rows to one row per calendar day: revenue, purchases, unique invoices, unique streams, total views. Days with no invoices are reindexed in with zeros. |
| `fetch_ts(data_dir, clean=False, countries=None)` | Cache the daily series for `all` + the top-10 countries as `ts-<slug>.csv` plus `manifest.json` under `data/cache/<dir>-ts/`; rebuild automatically when the source file list changes. |
| `combine_ts(train_ts, prod_ts)` | Stack training and production daily series per country; raises if the two overlap in time. |

Error handling is part of the deliverable: missing folders, empty folders,
malformed JSON, missing or duplicated columns, non-numeric prices/views,
invalid calendar dates and missing countries all raise `DataSourceError` with
a message naming the problem (and the file where relevant). The test suite
covers each of these paths (`tests/test_ingestion.py`).

Run it from the repository root:

```bash
python -m aavail.ingestion --data-dir cs-train --verbose
# ... cached series all / united_kingdom / eire / germany / france / norway /
#     spain / hong_kong / portugal / singapore / netherlands  (611 days for `all`)
```

The resulting `all` daily series is 611 rows, 2017-11-28 → 2019-07-31,
$3,914,197.37 total revenue; the ten country series are each cached with the
same columns (some cover fewer days — H5).

## 5. Findings with visualisations

All numbers below are written to [`reports/part1_metrics.json`](../reports/part1_metrics.json)
by [`scripts/eda_report.py`](../scripts/eda_report.py); the figures are in
`reports/`.

### 5.1 Revenue has a clear seasonal shape (H2)

![Monthly revenue](../reports/eda_monthly_revenue.png)

* 21 months, **$3,914,197.37** total, **$186,390** mean per month.
* Peak: **December 2018, $365,052**; November 2018 is close behind ($335,171).
* Troughs: November 2017 ($41,153 — only three days of data), July 2018
  ($108,379) and February 2018 ($116,345).
* January 2019 ($188,111) is almost identical to January 2018 ($183,680,
  +2.4%), which is consistent with a stable annual pattern; 21 months is not
  enough to estimate a full seasonal model with confidence, which is why the
  model later leans on trailing windows and a year-ago window rather than on
  month dummies alone.

### 5.2 The business is concentrated in the United Kingdom (H3)

![Top-10 countries](../reports/eda_top_countries.png)

* **United Kingdom: $3,521,514 — 90.0% of all revenue.**
* EIRE 2.7%, Germany 1.3%, France 1.0%, Norway 1.0%, then Spain, Hong Kong,
  Portugal, Singapore and Netherlands at 0.3–0.4% each.
* The top-10 countries cover **97.76%** of revenue; the remaining 33 countries
  are a thin tail. Modelling `all` is therefore dominated by the UK, and a
  forecast for `all` is close to a forecast for the UK.

### 5.3 The daily series is spiky, with credits and quiet weekends (H1, H4)

![Daily revenue](../reports/eda_daily_revenue.png)

* Mean daily revenue $6,406, median $5,024 — the mean is pulled up by spikes.
* Maximum $170,304 on **4 December 2018**; minimum **−$44,990** on 2018-04-26.
  Three days are negative (refund/credit days) and 116 days are exactly zero.
  The negative days matter for modelling: the model predicts *net* revenue and
  predictions are floored at zero, but a single credit day can dominate an
  RMSE.
* The 30-day rolling mean moves between roughly $2.8k and $18k a day; the level
  shifts around November–December 2018 and settles back in 2019.

![Weekday revenue](../reports/eda_weekday_revenue.png)

* Tuesday $10,582 > Thursday $8,309 > Monday $7,906 > Friday $7,710 >
  Wednesday $6,623 > Sunday $3,647 > **Saturday $17**.
* AAVAIL earns almost nothing on Saturdays, so a day-of-week effect exists;
  the 30-day aggregate mostly averages it out (four or five of each weekday).

### 5.4 Activity counts move with revenue (H1)

| Daily metric | Correlation with daily revenue |
|---|---|
| `purchases` (invoice lines) | 0.525 |
| `total_views` | 0.482 |
| `unique_streams` | 0.422 |
| `unique_invoices` | 0.404 |

Activity counts are positively associated with revenue, but the correlation is
moderate — the average transaction size and the mix of countries vary from day
to day. They are useful as features (the model uses 30-day mean invoices and
views as two of its features), but not as a substitute for revenue history.

## 6. What this means for Part 2

1. **Target:** revenue summed over the 30 days starting on the forecast date,
   `[d, d + 30)`. For a first-of-month date this is that month's revenue.
2. **Features:** trailing revenue sums over 7/14/30/60/90 days before `d`, the
   same 30-day window one year earlier (to capture seasonality), mean daily
   invoices and views over the previous 30 days, and cyclical month-of-year
   encodings. All features use data strictly before `d`.
3. **Scope:** one model per series — `all` plus the top-10 countries — so a
   manager can ask for the total or for their country.
4. **Validation:** time-ordered holdout of the most recent ~90 feature rows;
   the same folds are used to score simple baselines (repeat the last 30 days;
   repeat the same window a year earlier) alongside the candidate learners.
5. **Expectation from the EDA:** the series is volatile and dominated by the
   UK, so the naive baseline may be hard to beat. The honest comparison is the
   point of Part 2; the report will state whichever model actually wins on the
   time-ordered holdout.

## 7. Limitations and data-quality notes

* **21 months only**, with the first month partial (28–30 November 2017) and
  no data before that; a year-lag feature is unavailable for the first 12
  months.
* **Production data ends 6 December 2019**, so only four complete 30-day
  windows starting on a first-of-month date exist for monitoring
  (2019-08-01, 2019-09-01, 2019-10-01, 2019-11-01).
* **Negative and zero days** (3 negative, 116 zero) are genuine business
  events (credits, days with no sales). Predictions are floored at zero.
* **UK dominance** makes the aggregate series effectively a UK series; the
  small top-10 countries have short histories and noisy targets.
* **No customer lifecycle or price data**: churn, acquisition and price changes
  cannot be modelled directly; the features are revenue and activity history.
* **Country name spellings** are used as-is in the source (`EIRE`, `USA`,
  `Hong Kong`); `slugify` gives stable series ids and the cache manifest keeps
  the display names.
* **No explicit currency or time-zone fields**; the amounts are treated as a
  single currency (USD) and dates as calendar dates, as in the brief.
