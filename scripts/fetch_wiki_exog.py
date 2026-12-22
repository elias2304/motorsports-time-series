"""Fetch Wikipedia-native historical exogenous signals (`data/processed/wiki_hist_exog.parquet`).

Signals built (strictly observed up to T_0, never leaked into future horizons):
- `views_desktop`: daily desktop human pageviews
- `views_mobile_web`: daily mobile-web human pageviews
- `mobile_share`: views_mobile_web / (views_desktop + views_mobile_web + 1)
- `daily_edits`: daily human edit counts (editor-type=user)
- `edits_rolling_7d`: 7-day trailing sum of daily_edits (backward-looking only)
- `ecosystem_views_loo`: leave-one-out sum of daily pageviews across the other 17 series
- `parent_series_views`: daily pageviews of parent series (F1 for F2/F3; NASCAR for ARCA; 0 otherwise)
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import polars as pl
import yaml

from src.data.wikimedia_client import WikimediaClient
from src.schemas import validate_wiki_hist_exog

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAGEVIEWS_PATH = ROOT / "data" / "processed" / "pageviews_long.parquet"
DEFAULT_META_PATH = ROOT / "config" / "series_metadata.yaml"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "processed" / "wiki_hist_exog.parquet"


def build_wiki_hist_exog(
    pageviews_path: Path = DEFAULT_PAGEVIEWS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    cache_dir: Path = ROOT / "data" / "raw" / "cache",
) -> pl.DataFrame:
    pv = pl.read_parquet(pageviews_path).sort(["unique_id", "ds"])
    start: dt.date = pv["ds"].min()  # type: ignore[assignment]
    end: dt.date = pv["ds"].max()  # type: ignore[assignment]
    topics: list[str] = pv["unique_id"].unique().sort().to_list()
    n_days = (end - start).days + 1
    all_dates = [start + dt.timedelta(days=i) for i in range(n_days)]

    meta_cfg = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["series"]
    client = WikimediaClient(cache_dir=cache_dir)

    rows: list[tuple[str, dt.date, float, float, float]] = []
    for slug in topics:
        desktop = client.get_pageviews_daily(slug, start, end, access="desktop")
        mobile = client.get_pageviews_daily(slug, start, end, access="mobile-web")
        edits = client.get_edits_daily(slug, start, end)
        print(
            f"Fetched {slug:35s} | desktop={len(desktop):4d} | mobile={len(mobile):4d} | edit_days={len(edits):4d}"
        )
        for d in all_dates:
            rows.append(
                (
                    slug,
                    d,
                    float(desktop.get(d, 0.0)),
                    float(mobile.get(d, 0.0)),
                    float(edits.get(d, 0.0)),
                )
            )

    raw_df = pl.DataFrame(
        rows,
        schema={
            "unique_id": pl.String,
            "ds": pl.Date,
            "views_desktop": pl.Float64,
            "views_mobile_web": pl.Float64,
            "daily_edits": pl.Float32,
        },
        orient="row",
    ).sort(["unique_id", "ds"])

    # Compute mobile_share and strictly backward-looking 7-day rolling edit sum
    feat_df = raw_df.with_columns(
        (
            pl.col("views_mobile_web")
            / (pl.col("views_desktop") + pl.col("views_mobile_web") + 1.0)
        )
        .cast(pl.Float32)
        .alias("mobile_share"),
        pl.col("daily_edits")
        .rolling_sum(window_size=7, min_samples=1)
        .over("unique_id")
        .cast(pl.Float32)
        .alias("edits_rolling_7d"),
    )

    # Ecosystem leave-one-out daily pageviews from pageviews_long.parquet
    daily_total = pv.group_by("ds").agg(pl.col("y").sum().alias("_total_y"))
    eco_df = (
        pv.join(daily_total, on="ds", how="left")
        .with_columns((pl.col("_total_y") - pl.col("y")).clip(lower_bound=0.0).alias("ecosystem_views_loo"))
        .select(["unique_id", "ds", "ecosystem_views_loo"])
    )

    # Parent-series daily pageviews (F1 -> F2/F3; NASCAR -> ARCA; 0.0 otherwise)
    parent_map_rows = [
        {"unique_id": uid, "_parent_id": str(meta_cfg[uid].get("parent_series", ""))}
        for uid in topics
    ]
    parent_map_df = pl.DataFrame(parent_map_rows)
    parent_pv = pv.select(
        pl.col("unique_id").alias("_parent_id"),
        pl.col("ds"),
        pl.col("y").alias("parent_series_views"),
    )

    out_df = (
        feat_df.join(eco_df, on=["unique_id", "ds"], how="left")
        .join(parent_map_df, on="unique_id", how="left")
        .join(parent_pv, on=["_parent_id", "ds"], how="left")
        .with_columns(
            pl.col("parent_series_views").fill_null(0.0).cast(pl.Float64),
            pl.col("ecosystem_views_loo").fill_null(0.0).cast(pl.Float64),
        )
        .select(
            [
                "unique_id",
                "ds",
                "views_desktop",
                "views_mobile_web",
                "mobile_share",
                "daily_edits",
                "edits_rolling_7d",
                "ecosystem_views_loo",
                "parent_series_views",
            ]
        )
        .sort(["unique_id", "ds"])
    )

    validate_wiki_hist_exog(out_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(output_path)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and build data/processed/wiki_hist_exog.parquet")
    parser.add_argument("--pageviews", type=Path, default=DEFAULT_PAGEVIEWS_PATH)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    df = build_wiki_hist_exog(
        pageviews_path=args.pageviews,
        meta_path=args.meta,
        output_path=args.output,
    )
    print(f"\nSaved {df.height:,} rows ({df['unique_id'].n_unique()} series) to {args.output}")


if __name__ == "__main__":
    main()
