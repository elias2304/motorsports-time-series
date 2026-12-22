"""Build the master clean daily pageviews dataset (`data/processed/pageviews_long.parquet`).

Pulls cached `all-access` human pageviews (`agent=user`) for all 18 canonical series
in `config/topics.yaml` from `2022-01-01` through the requested end date (default: yesterday),
enforces a gap-free daily grid, and validates against `src/schemas.py`.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import polars as pl
import yaml

from src.data.wikimedia_client import WikimediaClient
from src.schemas import validate_pageviews_long

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOPICS_PATH = ROOT / "config" / "topics.yaml"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "processed" / "pageviews_long.parquet"
DEFAULT_START = dt.date(2022, 1, 1)


def load_topics(topics_path: Path = DEFAULT_TOPICS_PATH) -> list[str]:
    topics = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        raise ValueError(f"Expected a YAML list of strings in {topics_path}")
    return topics


def build_pageviews_long(
    start: dt.date = DEFAULT_START,
    end: dt.date | None = None,
    topics_path: Path = DEFAULT_TOPICS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    cache_dir: Path = ROOT / "data" / "raw" / "cache",
) -> pl.DataFrame:
    if end is None:
        end = dt.date.today() - dt.timedelta(days=1)

    topics = load_topics(topics_path)
    client = WikimediaClient(cache_dir=cache_dir)
    n_days = (end - start).days + 1
    all_dates = [start + dt.timedelta(days=i) for i in range(n_days)]

    rows: list[tuple[str, dt.date, float]] = []
    for slug in topics:
        views = client.get_pageviews_daily(slug, start, end, access="all-access")
        missing_days = n_days - len(views)
        print(f"Loaded {slug:35s} | {len(views):4d}/{n_days} days (filled {missing_days} zeros)")
        for day in all_dates:
            rows.append((slug, day, float(views.get(day, 0.0))))

    df = (
        pl.DataFrame(
            rows,
            schema={"unique_id": pl.String, "ds": pl.Date, "y": pl.Float64},
            orient="row",
        )
        .sort(["unique_id", "ds"])
    )
    validate_pageviews_long(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/processed/pageviews_long.parquet")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    parser.add_argument(
        "--end",
        type=dt.date.fromisoformat,
        default=dt.date.today() - dt.timedelta(days=1),
    )
    parser.add_argument("--topics", type=Path, default=DEFAULT_TOPICS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    df = build_pageviews_long(
        start=args.start,
        end=args.end,
        topics_path=args.topics,
        output_path=args.output,
    )
    print(f"\nSaved {df.height:,} rows ({df['unique_id'].n_unique()} series) to {args.output}")


if __name__ == "__main__":
    main()
