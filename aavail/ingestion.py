"""Data ingestion: monthly invoice JSON exports -> tidy daily time series.

The monthly exports are not perfectly uniform.  Column names alternate
between snake_case and camelCase (``stream_id``/``StreamID``,
``times_viewed``/``TimesViewed``), the revenue column is sometimes called
``total_price``, and some invoice ids carry a letter prefix (``C489587``).
``fetch_data`` normalises all of that into one schema, cleans the invoice ids
and returns every invoice row sorted by date.

``aggregate_daily`` collapses invoice rows into one row per calendar day
(revenue, number of purchases, unique invoices, unique streams, views) and
``fetch_ts`` caches those daily series -- for all countries combined and for
the top-10 revenue countries -- as CSV files next to a JSON manifest.  The
cache is rebuilt automatically when the source file list changes.

Entry points
------------
``fetch_data(data_dir)``           validated raw invoice rows for all files
``aggregate_daily(df, country=)``  gap-free daily series for one scope
``fetch_ts(data_dir)``             dict of daily series (``all`` + top-10)
``combine_ts(train, production)``  stack disjoint daily series
``python -m aavail.ingestion``     CLI that builds and describes the cache
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from aavail import config
from aavail.errors import DataSourceError

#: canonical invoice columns after normalisation
RAW_COLUMNS = [
    "country",
    "customer_id",
    "invoice",
    "price",
    "stream_id",
    "times_viewed",
    "year",
    "month",
    "day",
]

#: canonical daily time-series columns
DAILY_COLUMNS = [
    "date",
    "purchases",
    "unique_invoices",
    "unique_streams",
    "total_views",
    "year_month",
    "revenue",
]

#: lower-cased / punctuation-stripped source names -> canonical names
_ALIASES = {
    "country": "country",
    "customerid": "customer_id",
    "invoice": "invoice",
    "price": "price",
    "totalprice": "price",
    "streamid": "stream_id",
    "timesviewed": "times_viewed",
    "year": "year",
    "month": "month",
    "day": "day",
}


def slugify(name: str) -> str:
    """Normalise a country name into a URL/model friendly series id."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"cannot derive a series id from {name!r}")
    return slug


def list_invoice_files(data_dir: str | Path) -> list[Path]:
    """Return the sorted JSON files in ``data_dir``, validating the folder."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DataSourceError(f"invoice data directory does not exist: {data_dir}")
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json")
    if not files:
        raise DataSourceError(f"no JSON invoice files found in: {data_dir}")
    return files


def _alias_key(column: object) -> str:
    """Compact lookup key for a column name (lowercase, alphanumerics only)."""
    return re.sub(r"[^a-z0-9]+", "", str(column).strip().lower())


def normalise_columns(df: pd.DataFrame, source: str = "") -> pd.DataFrame:
    """Rename known column variants to the canonical schema and validate it."""
    rename: dict[object, str] = {}
    for column in df.columns:
        target = _ALIASES.get(_alias_key(column))
        if target is not None:
            rename[column] = target
    out = df.rename(columns=rename)

    duplicated = sorted({str(c) for c in out.columns[out.columns.duplicated()]})
    if duplicated:
        raise DataSourceError(
            f"duplicate columns after normalisation: {duplicated} ({source or 'input'})"
        )

    missing = [column for column in RAW_COLUMNS if column not in out.columns]
    if missing:
        raise DataSourceError(
            f"missing required column(s) {missing} in {source or 'input'}; "
            f"found {list(df.columns)}"
        )
    return out[RAW_COLUMNS].copy()


def read_invoice_file(path: str | Path) -> pd.DataFrame:
    """Read one monthly invoice JSON file into the canonical schema."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DataSourceError(f"invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise DataSourceError(f"{path.name} does not contain a non-empty list of invoices")
    return normalise_columns(pd.DataFrame(records), source=path.name)


def fetch_data(data_dir: str | Path) -> pd.DataFrame:
    """Load, validate and clean every invoice file in ``data_dir``.

    Returns all invoice rows sorted by date with the raw columns plus
    ``invoice_date``.  Letter/punctuation prefixes are stripped from invoice
    ids, numeric columns are coerced and checked, and calendar dates are
    validated.  Raises :class:`DataSourceError` for any data problem.
    """
    files = list_invoice_files(data_dir)
    frames = [read_invoice_file(path) for path in files]
    df = pd.concat(frames, ignore_index=True)

    # invoice ids: keep digits only so 'C489587' matches '489587'
    invoice = df["invoice"].astype(str).str.replace(r"\D+", "", regex=True)
    empty_invoice = int((invoice == "").sum())
    if empty_invoice:
        raise DataSourceError(
            f"{empty_invoice} invoice id(s) contain no digits and cannot be cleaned"
        )
    df["invoice"] = invoice

    df["country"] = df["country"].astype(str).str.strip()
    bad_country = (df["country"] == "") | df["country"].str.lower().isin({"nan", "none"})
    if bad_country.any():
        raise DataSourceError(f"{int(bad_country.sum())} row(s) have a missing country")

    df["stream_id"] = df["stream_id"].astype(str).str.strip()

    for column in ("price", "times_viewed", "customer_id"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("price", "times_viewed"):
        bad = int(df[column].isna().sum())
        if bad:
            raise DataSourceError(f"{bad} row(s) have a non-numeric {column}")
    df["times_viewed"] = df["times_viewed"].astype(np.int64)
    df["price"] = df["price"].astype(float)

    for column in ("year", "month", "day"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
        bad = int(df[column].isna().sum())
        if bad:
            raise DataSourceError(f"{bad} row(s) have a non-numeric {column}")
    if not df["month"].between(1, 12).all():
        raise DataSourceError("month values outside 1..12")
    if not df["day"].between(1, 31).all():
        raise DataSourceError("day values outside 1..31")
    years = df["year"].astype(int)
    if years.min() < 2000 or years.max() > 2100:
        raise DataSourceError(f"year outside the plausible range: {years.min()}..{years.max()}")

    df["invoice_date"] = pd.to_datetime(
        df[["year", "month", "day"]].astype(int), errors="coerce"
    )
    bad_dates = int(df["invoice_date"].isna().sum())
    if bad_dates:
        raise DataSourceError(f"{bad_dates} row(s) have an invalid calendar date")

    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)

    df = df.sort_values(["invoice_date", "invoice", "stream_id"], kind="mergesort")
    df = df.reset_index(drop=True)
    return df[RAW_COLUMNS + ["invoice_date"]]


def top_countries(df: pd.DataFrame, n: int = config.TOP_N_COUNTRIES) -> list[str]:
    """Countries ranked by total invoice revenue, highest first."""
    if "country" not in df.columns or "price" not in df.columns:
        raise DataSourceError("top_countries needs the raw 'country' and 'price' columns")
    totals = df.groupby("country", observed=True)["price"].sum().sort_values(ascending=False)
    return [str(name) for name in totals.index[:n]]


def aggregate_daily(df: pd.DataFrame, country: str | None = None) -> pd.DataFrame:
    """Aggregate invoice rows into a gap-free daily time series.

    When ``country`` is given only its rows are used.  Days without invoices
    are kept with zeros so any trailing window spans the same number of
    calendar days for every date.
    """
    if "invoice_date" not in df.columns:
        raise DataSourceError(
            "aggregate_daily expects the output of fetch_data() with an 'invoice_date' column"
        )
    if country is not None:
        mask = df["country"] == country
        if not mask.any():
            raise DataSourceError(f"country {country!r} not found in the invoice data")
        df = df[mask]

    grouped = df.groupby("invoice_date", sort=True).agg(
        purchases=("price", "size"),
        unique_invoices=("invoice", "nunique"),
        unique_streams=("stream_id", "nunique"),
        total_views=("times_viewed", "sum"),
        revenue=("price", "sum"),
    )
    full_range = pd.date_range(
        df["invoice_date"].min(), df["invoice_date"].max(), freq="D", name="invoice_date"
    )
    grouped = grouped.reindex(full_range, fill_value=0)
    daily = grouped.reset_index().rename(columns={"invoice_date": "date"})

    for column in ("purchases", "unique_invoices", "unique_streams", "total_views"):
        daily[column] = daily[column].astype(np.int64)
    daily["revenue"] = daily["revenue"].astype(float)
    daily["year_month"] = daily["date"].dt.strftime("%Y-%m")
    return daily[DAILY_COLUMNS]


#: compatibility alias for the name used in the starter ``cslib.py``
convert_to_ts = aggregate_daily


# --------------------------------------------------------------------------- #
# CSV cache
# --------------------------------------------------------------------------- #
def _cache_root(data_dir: Path, cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return config.cache_dir() / f"{data_dir.name}-ts"


def _manifest_path(cache_root: Path) -> Path:
    return cache_root / "manifest.json"


def _read_daily_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    for column in ("purchases", "unique_invoices", "unique_streams", "total_views"):
        df[column] = df[column].astype(np.int64)
    df["revenue"] = df["revenue"].astype(float)
    df["year_month"] = df["year_month"].astype(str)
    return df[DAILY_COLUMNS]


def _write_daily_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["revenue"] = out["revenue"].round(6)
    out.to_csv(path, index=False)


def read_cache_manifest(data_dir: str | Path, cache_dir: str | Path | None = None) -> dict:
    """Read the manifest describing which series are cached for a data dir."""
    data_dir = Path(data_dir)
    path = _manifest_path(_cache_root(data_dir, cache_dir))
    if not path.exists():
        raise DataSourceError(f"no ingestion cache manifest at {path}; run fetch_ts() first")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def series_countries(
    data_dir: str | Path, cache_dir: str | Path | None = None
) -> dict[str, str]:
    """Map cached series ids (e.g. ``united_kingdom``) to display names."""
    manifest = read_cache_manifest(data_dir, cache_dir)
    return dict(manifest.get("series", {}))


def _cache_is_current(
    manifest: dict | None, source_names: list[str], cache_root: Path, requested: list[str] | None
) -> bool:
    if manifest is None or manifest.get("source_files") != source_names:
        return False
    cached = manifest.get("series", {})
    needed = requested if requested is not None else list(cached)
    return set(needed).issubset(cached) and all(
        (cache_root / f"ts-{sid}.csv").exists() for sid in needed
    )


def fetch_ts(
    data_dir: str | Path,
    clean: bool = False,
    countries: list[str] | None = None,
    cache_dir: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load daily series for ``all`` plus the top-10 revenue countries.

    Parameters
    ----------
    data_dir : directory with monthly invoice JSON files.
    clean : rebuild the CSV cache even when a current manifest exists.
    countries : optionally build these country series (names or slugs)
        instead of the top-10 by revenue in ``data_dir`` (``all`` is always
        included).  Used to build the production cache for the countries
        modelled on the training data.
    cache_dir : override the cache location (default ``data/cache/<dir>-ts``).
    verbose : print what is being (re)built.

    Returns
    -------
    dict with ``'all'`` first, then one key per country slug; values are
    daily DataFrames with columns ``DAILY_COLUMNS``.
    """
    data_dir = Path(data_dir)
    files = list_invoice_files(data_dir)
    source_names = [p.name for p in files]
    cache_root = _cache_root(data_dir, cache_dir)
    manifest_path = _manifest_path(cache_root)

    requested: list[str] | None = None
    if countries is not None:
        requested = ["all"] + [slugify(c) for c in countries if slugify(c) != "all"]

    manifest: dict | None = None
    if not clean and manifest_path.exists():
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            manifest = None

    if clean or not _cache_is_current(manifest, source_names, cache_root, requested):
        raw = fetch_data(data_dir)
        names = list(countries) if countries is not None else top_countries(raw)

        resolved: dict[str, str] = {"all": "all countries"}
        for name in names:
            slug = slugify(name)
            if slug == "all":
                continue
            matches = raw.loc[
                raw["country"].str.lower() == str(name).strip().lower(), "country"
            ]
            if matches.empty:
                raise DataSourceError(f"country {name!r} not found in {data_dir}")
            resolved[slug] = str(matches.iloc[0])

        if verbose:
            print(f"... processing {len(files)} invoice files from {data_dir}")
        if cache_root.exists():
            for old in cache_root.glob("ts-*.csv"):
                old.unlink()
        cache_root.mkdir(parents=True, exist_ok=True)

        for slug, country_name in resolved.items():
            daily = aggregate_daily(raw, None if slug == "all" else country_name)
            _write_daily_csv(daily, cache_root / f"ts-{slug}.csv")
            if verbose:
                print(f"... cached series {slug:<18} rows={len(daily)}")

        manifest = {
            "source": str(data_dir),
            "source_files": source_names,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "series": resolved,
        }
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

    series_map: dict[str, str] = dict(manifest["series"])
    use = requested if requested is not None else list(series_map)
    missing = [sid for sid in use if sid not in series_map]
    if missing:
        raise DataSourceError(f"series {missing} not available in cache {cache_root}")

    return {sid: _read_daily_csv(cache_root / f"ts-{sid}.csv") for sid in use}


def combine_ts(
    train_ts: dict[str, pd.DataFrame], prod_ts: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Stack two sets of daily series (training + production) per series id.

    Raises :class:`DataSourceError` when the two sets overlap on any date,
    which would mean training and production data are not disjoint.
    """
    combined: dict[str, pd.DataFrame] = {}
    for sid, train_df in train_ts.items():
        train_copy = train_df.copy()
        train_copy["date"] = pd.to_datetime(train_copy["date"]).dt.normalize()
        if sid not in prod_ts:
            combined[sid] = train_copy.reset_index(drop=True)
            continue

        prod_copy = prod_ts[sid].copy()
        prod_copy["date"] = pd.to_datetime(prod_copy["date"]).dt.normalize()
        overlap = set(train_copy["date"]).intersection(set(prod_copy["date"]))
        if overlap:
            raise DataSourceError(
                f"train and production series '{sid}' overlap on {len(overlap)} date(s)"
            )

        merged = pd.concat([train_copy, prod_copy], ignore_index=True)
        merged = merged.sort_values("date").reset_index(drop=True)
        full = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")
        merged = merged.set_index("date").reindex(full)
        for column in ("purchases", "unique_invoices", "unique_streams", "total_views"):
            merged[column] = merged[column].fillna(0).astype(np.int64)
        merged["revenue"] = merged["revenue"].fillna(0).astype(float)
        merged["year_month"] = merged.index.strftime("%Y-%m")
        merged.index.name = "date"
        combined[sid] = merged.reset_index()[DAILY_COLUMNS]
    return combined


def build_cache_summary(
    data_dir: str | Path, cache_dir: str | Path | None = None
) -> dict:
    """JSON-serialisable description of a cached data directory."""
    data_dir = Path(data_dir)
    manifest = read_cache_manifest(data_dir, cache_dir)
    cache_root = _cache_root(data_dir, cache_dir)
    rows: dict[str, int] = {}
    ranges: dict[str, list[str]] = {}
    for sid in manifest["series"]:
        df = _read_daily_csv(cache_root / f"ts-{sid}.csv")
        rows[sid] = int(len(df))
        ranges[sid] = [str(df["date"].min().date()), str(df["date"].max().date())]
    return {
        "source": manifest["source"],
        "n_files": len(manifest["source_files"]),
        "source_files": manifest["source_files"],
        "generated_at": manifest["generated_at"],
        "series": manifest["series"],
        "rows": rows,
        "ranges": ranges,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest AAVAIL invoice JSON into cached daily series"
    )
    parser.add_argument("--data-dir", default=None, help="invoice JSON directory (default cs-train)")
    parser.add_argument(
        "--all",
        action="store_true",
        help="build the cs-train cache and the cs-production cache for the same countries",
    )
    parser.add_argument("--clean", action="store_true", help="rebuild the CSV cache")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.all:
        train_dir = config.data_dir()
        prod_dir = config.production_data_dir()
        train_ts = fetch_ts(train_dir, clean=args.clean, verbose=True)
        display = [
            read_cache_manifest(train_dir)["series"][sid]
            for sid in train_ts
            if sid != "all"
        ]
        prod_ts = fetch_ts(prod_dir, clean=args.clean, countries=display, verbose=True)
        for label, series in (("train", train_ts), ("prod", prod_ts)):
            for sid, df in series.items():
                if label == "prod" and sid == "all":
                    continue
                print(
                    f"{label + ':' + sid:<24} rows={len(df):<5} "
                    f"{df['date'].min().date()} .. {df['date'].max().date()}"
                )
        return 0

    data_dir = Path(args.data_dir) if args.data_dir else config.data_dir()
    ts = fetch_ts(data_dir, clean=args.clean, verbose=True)
    manifest = read_cache_manifest(data_dir)
    print(f"data dir : {data_dir} ({len(manifest['source_files'])} monthly files)")
    print(f"series   : {', '.join(ts)}")
    for sid, df in ts.items():
        print(
            f"{sid:<18} rows={len(df):<5} revenue={df['revenue'].sum():,.2f} "
            f"{df['date'].min().date()} .. {df['date'].max().date()}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
