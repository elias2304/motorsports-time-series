"""Shared Polars schema contracts and validators for all processed datasets and forecasts.

Covers:
- data/processed/pageviews_long.parquet
- data/processed/events_calendar.parquet
- data/processed/wiki_hist_exog.parquet
- data/processed/series_static.parquet
- results/forecasts/<model>.parquet
"""

from __future__ import annotations

import polars as pl

PAGEVIEWS_LONG_SCHEMA: dict[str, pl.DataType] = {
    "unique_id": pl.String,
    "ds": pl.Date,
    "y": pl.Float64,
}

EVENTS_CALENDAR_SCHEMA: dict[str, pl.DataType] = {
    "unique_id": pl.String,
    "ds": pl.Date,
    "is_race_day": pl.Int8,
    "is_race_weekend": pl.Int8,
    "is_post_race_day": pl.Int8,
    "days_to_next_event": pl.Int16,
    "days_since_last_event": pl.Int16,
    "event_duration_days": pl.Int8,
    "is_flagship_event": pl.Int8,
    "is_season_opener": pl.Int8,
    "is_season_finale": pl.Int8,
    "season_progress": pl.Float32,
    "is_in_season": pl.Int8,
    "is_consecutive_race_week": pl.Int8,
    "is_preseason_or_launch": pl.Int8,
    "is_parent_series_weekend": pl.Int8,
    "event_utc_shift_bucket": pl.Int8,
    "dow_sin": pl.Float32,
    "dow_cos": pl.Float32,
    "doy_sin": pl.Float32,
    "doy_cos": pl.Float32,
    "is_weekend": pl.Int8,
    "is_market_holiday": pl.Int8,
}

WIKI_HIST_EXOG_SCHEMA: dict[str, pl.DataType] = {
    "unique_id": pl.String,
    "ds": pl.Date,
    "views_desktop": pl.Float64,
    "views_mobile_web": pl.Float64,
    "mobile_share": pl.Float32,
    "daily_edits": pl.Float32,
    "edits_rolling_7d": pl.Float32,
    "ecosystem_views_loo": pl.Float64,
    "parent_series_views": pl.Float64,
}

SERIES_STATIC_SCHEMA: dict[str, pl.DataType] = {
    "unique_id": pl.String,
    "discipline": pl.String,
    "primary_market": pl.String,
    "holiday_countries": pl.String,
    "is_feeder_series": pl.Int8,
    "parent_series": pl.String,
    "langlink_count": pl.Int16,
    "core_market_coverage": pl.Float32,
}

FORECAST_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "unique_id": pl.String,
    "split": pl.String,
    "cutoff": pl.Date,
    "ds": pl.Date,
    "horizon": pl.Int16,
    "model": pl.String,
    "y_hat": pl.Float64,
    "y_hat_lo": pl.Float64,
    "y_hat_hi": pl.Float64,
}


def _validate_schema(
    df: pl.DataFrame,
    expected: dict[str, pl.DataType],
    name: str,
    *,
    allow_null_cols: set[str] | None = None,
    key_cols: list[str] | None = None,
    check_daily_grid: bool = False,
) -> None:
    allow_null_cols = allow_null_cols or set()

    missing = [col for col in expected if col not in df.columns]
    extra = [col for col in df.columns if col not in expected]
    if missing:
        raise ValueError(f"[{name}] Missing required columns: {missing}")
    if extra:
        raise ValueError(f"[{name}] Unexpected extra columns: {extra}")

    for col, dtype in expected.items():
        actual_dtype = df.schema[col]
        if actual_dtype != dtype:
            raise TypeError(f"[{name}] Column '{col}' has dtype {actual_dtype}, expected {dtype}")
        if col not in allow_null_cols:
            null_count = df[col].null_count()
            if null_count > 0:
                raise ValueError(f"[{name}] Column '{col}' contains {null_count} null values")

    if key_cols:
        n_unique = df.select(key_cols).n_unique()
        if n_unique != df.height:
            raise ValueError(f"[{name}] Duplicate keys on {key_cols}: {df.height - n_unique} duplicates")

    if check_daily_grid and df.height > 0:
        per_series = (
            df.group_by("unique_id")
            .agg(
                pl.col("ds").min().alias("min_ds"),
                pl.col("ds").max().alias("max_ds"),
                pl.len().alias("n_rows"),
            )
            .with_columns(((pl.col("max_ds") - pl.col("min_ds")).dt.total_days() + 1).alias("expected_rows"))
        )
        bad = per_series.filter(pl.col("n_rows") != pl.col("expected_rows"))
        if bad.height > 0:
            raise ValueError(f"[{name}] Non-contiguous daily grid detected for: {bad.to_dicts()}")


def validate_pageviews_long(df: pl.DataFrame) -> None:
    _validate_schema(
        df,
        PAGEVIEWS_LONG_SCHEMA,
        "pageviews_long",
        key_cols=["unique_id", "ds"],
        check_daily_grid=True,
    )
    if (df["y"] < 0).any():
        raise ValueError("[pageviews_long] Column 'y' contains negative values")


def validate_events_calendar(df: pl.DataFrame) -> None:
    _validate_schema(
        df,
        EVENTS_CALENDAR_SCHEMA,
        "events_calendar",
        key_cols=["unique_id", "ds"],
        check_daily_grid=True,
    )
    binary_cols = [
        "is_race_day",
        "is_race_weekend",
        "is_post_race_day",
        "is_flagship_event",
        "is_season_opener",
        "is_season_finale",
        "is_in_season",
        "is_consecutive_race_week",
        "is_preseason_or_launch",
        "is_parent_series_weekend",
        "is_weekend",
        "is_market_holiday",
    ]
    for col in binary_cols:
        bad = df.filter(~pl.col(col).is_in([0, 1])).height
        if bad > 0:
            raise ValueError(f"[events_calendar] Binary column '{col}' has {bad} values outside {{0, 1}}")
    if df.filter(~pl.col("event_utc_shift_bucket").is_in([-1, 0, 1])).height > 0:
        raise ValueError("[events_calendar] 'event_utc_shift_bucket' must be in {-1, 0, 1}")
    if df.filter((pl.col("days_to_next_event") < 0) | (pl.col("days_to_next_event") > 30)).height > 0:
        raise ValueError("[events_calendar] 'days_to_next_event' must be in [0, 30]")
    if df.filter((pl.col("days_since_last_event") < 0) | (pl.col("days_since_last_event") > 30)).height > 0:
        raise ValueError("[events_calendar] 'days_since_last_event' must be in [0, 30]")


def validate_wiki_hist_exog(df: pl.DataFrame) -> None:
    _validate_schema(
        df,
        WIKI_HIST_EXOG_SCHEMA,
        "wiki_hist_exog",
        key_cols=["unique_id", "ds"],
        check_daily_grid=True,
    )
    for col in ["views_desktop", "views_mobile_web", "daily_edits", "edits_rolling_7d", "ecosystem_views_loo", "parent_series_views"]:
        if (df[col] < 0).any():
            raise ValueError(f"[wiki_hist_exog] Column '{col}' contains negative values")
    if df.filter((pl.col("mobile_share") < 0.0) | (pl.col("mobile_share") > 1.0)).height > 0:
        raise ValueError("[wiki_hist_exog] 'mobile_share' must be in [0, 1]")


def validate_series_static(df: pl.DataFrame) -> None:
    _validate_schema(
        df,
        SERIES_STATIC_SCHEMA,
        "series_static",
        key_cols=["unique_id"],
    )
    if df.filter(~pl.col("is_feeder_series").is_in([0, 1])).height > 0:
        raise ValueError("[series_static] 'is_feeder_series' must be in {0, 1}")


def validate_forecasts(df: pl.DataFrame) -> None:
    _validate_schema(
        df,
        FORECAST_OUTPUT_SCHEMA,
        "forecasts",
        allow_null_cols={"y_hat_lo", "y_hat_hi"},
        key_cols=["unique_id", "split", "cutoff", "ds", "model"],
    )
    if (df["y_hat"] < 0).any():
        raise ValueError("[forecasts] Column 'y_hat' contains negative values")
