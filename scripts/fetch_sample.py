# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "pyyaml>=6.0",
# ]
# ///
"""Phase 0 unblocking script: pull ~2 years of daily Wikipedia pageviews for a
small sample of motorsport articles and write `data/sample/pageviews_sample.parquet`
matching the `pageviews_long.parquet` schema in IMPLEMENTATION_STRATEGY.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
API_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/{article}/daily/{start}/{end}"
)
USER_AGENT = "MotorsportTISProject/1.0 (academic time-series project; contact: team@example.org)"


def fetch_article_views(article: str, start: dt.date, end: dt.date) -> dict[dt.date, float]:
    url = API_URL.format(
        article=urllib.parse.quote(article, safe=""),
        start=start.strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"),
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise

    return {
        dt.datetime.strptime(item["timestamp"][:8], "%Y%m%d").date(): float(item["views"])
        for item in payload.get("items", [])
    }


def build_sample(
    topics_path: Path,
    output_path: Path,
    per_topic: int,
    start: dt.date,
    end: dt.date,
    delay: float,
) -> pl.DataFrame:
    topics: dict[str, list[str]] = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    all_dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]

    rows: list[tuple[str, str, dt.date, float]] = []
    for topic, articles in topics.items():
        for article in articles[:per_topic]:
            views = fetch_article_views(article, start, end)
            print(f"Fetched {topic:15s} | {article:30s} | {len(views):4d} days")
            for day in all_dates:
                rows.append((article, topic, day, views.get(day, 0.0)))
            time.sleep(delay)

    df = (
        pl.DataFrame(
            rows,
            schema={
                "unique_id": pl.String,
                "topic": pl.String,
                "ds": pl.Date,
                "y": pl.Float64,
            },
            orient="row",
        )
        .sort(["unique_id", "ds"])
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return df


def main() -> None:
    yesterday = dt.date.today() - dt.timedelta(days=1)
    default_start = yesterday - dt.timedelta(days=730)

    parser = argparse.ArgumentParser(description="Fetch sample Wikipedia pageviews (Phase 0).")
    parser.add_argument("--topics", type=Path, default=ROOT / "config" / "topics.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "sample" / "pageviews_sample.parquet")
    parser.add_argument("--per-topic", type=int, default=2, help="Number of articles to sample per topic.")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=default_start, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=dt.date.fromisoformat, default=yesterday, help="End date (YYYY-MM-DD).")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between requests in seconds.")
    args = parser.parse_args()

    df = build_sample(
        topics_path=args.topics,
        output_path=args.output,
        per_topic=args.per_topic,
        start=args.start,
        end=args.end,
        delay=args.delay,
    )
    print(f"\nSaved {len(df):,} rows ({df['unique_id'].n_unique()} articles, {df['topic'].n_unique()} topics) to {args.output}")
    print(df.head(5))


if __name__ == "__main__":
    main()
