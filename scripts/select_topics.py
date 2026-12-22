"""CLI entrypoint to execute the 4-step motorsport topic selection pipeline.

Runs strategies/DATA_FETCHING_STRATEGY.md end-to-end and outputs:
- config/topics.yaml
- results/topic_selection/universe_raw.parquet
- results/topic_selection/candidates_scored.parquet
- results/topic_selection/selection_summary.json
- results/topic_selection/SELECTION_REPORT.md
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from src.data.topic_selection import (
    DEFAULT_WEIGHTS,
    build_universe,
    filter_and_score,
    save_outputs,
    select_viable_series,
)
from src.data.wikimedia_client import WikimediaClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    yesterday = dt.date.today() - dt.timedelta(days=1)
    default_start = dt.date(2022, 1, 1)

    parser = argparse.ArgumentParser(
        description="Scientifically select all commercially viable motorsport series (1 canonical Wikipedia page per series)."
    )
    parser.add_argument("--start", type=dt.date.fromisoformat, default=default_start)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=yesterday)
    parser.add_argument("--min-coverage", type=float, default=0.95)
    parser.add_argument("--min-median-views", type=float, default=200.0)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--topics-out", type=Path, default=ROOT / "config" / "topics.yaml")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "topic_selection")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "raw" / "cache")
    args = parser.parse_args()

    client = WikimediaClient(cache_dir=args.cache_dir, min_delay=args.delay)

    # Step 1: Objective Universe
    candidate_sources, defunct_titles = build_universe(client)

    # Steps 2 & 3: Commercial Viability Filter + Weighted Index
    records = filter_and_score(
        client=client,
        candidate_sources=candidate_sources,
        defunct_titles=defunct_titles,
        start=args.start,
        end=args.end,
        min_coverage=args.min_coverage,
        min_median_daily_views=args.min_median_views,
        weights=DEFAULT_WEIGHTS,
    )

    # Select all commercially viable series ranked by weighted score (no arbitrary subsetting)
    selected = select_viable_series(records)

    # Save config/topics.yaml & full scientific audit trail
    save_outputs(
        records=records,
        selected=selected,
        topics_yaml_path=args.topics_out,
        results_dir=args.results_dir,
        start=args.start,
        end=args.end,
        min_coverage=args.min_coverage,
        min_median_daily_views=args.min_median_views,
        weights=DEFAULT_WEIGHTS,
    )

    print(f"\nDone! Wrote {args.topics_out} and scientific report to {args.results_dir / 'SELECTION_REPORT.md'}")


if __name__ == "__main__":
    main()
