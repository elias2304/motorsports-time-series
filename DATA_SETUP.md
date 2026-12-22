# Data Setup Guide (for Tracks B & C)

Because `/data` is gitignored, run the steps below once after pulling to generate all processed Parquet datasets locally under `data/processed/`. All API calls are polite and disk-cached under `data/raw/cache/`, so re-runs are nearly instant.

## 1. Sync Environment

```bash
uv sync
```

## 2. Fetch & Build All Datasets

Run from the repository root:

```bash
# 1. Master daily human pageviews (2022-01-01 to yesterday) -> data/processed/pageviews_long.parquet
uv run python -m src.data.preprocess

# 2. 2022-2027 racing schedules (Wikipedia + Jolpica-F1) -> data/raw/race_schedules.csv
uv run python -m scripts.fetch_schedules

# 3. Validate schedules & build calendar + static metadata ->
#    data/processed/events_calendar.parquet & data/processed/series_static.parquet
uv run python -m src.data.events

# 4. Wikipedia-native historical signals (desktop/mobile views, daily edits, ecosystem & parent views) ->
#    data/processed/wiki_hist_exog.parquet
uv run python -m scripts.fetch_wiki_exog
```

> **Tip:** To inspect a few rows of every generated table, open `notebooks/01_processed_data_preview.ipynb`.

## 3. Output Tables & Join Keys

All tables are validated automatically against `src/schemas.py`.

| File | Role | Join Key | Date Range | Contents |
| :--- | :--- | :--- | :--- | :--- |
| `data/processed/pageviews_long.parquet` | Target (`y`) | `["unique_id", "ds"]` | `2022-01-01` .. yesterday | Gap-free daily human pageviews (`all-access`, `agent=user`) for all 18 series |
| `data/processed/events_calendar.parquet` | `futr_exog` | `["unique_id", "ds"]` | `2022-01-01` .. `2027-02-28` | Race day/weekend/post-race flags, countdowns, flagship/opener/finale, season progress, pre-season/launches, parent-series weekends, UTC shift bucket, cyclical dow/doy, market holidays |
| `data/processed/wiki_hist_exog.parquet` | `hist_exog` | `["unique_id", "ds"]` | `2022-01-01` .. yesterday | `views_desktop`, `views_mobile_web`, `mobile_share`, `daily_edits`, `edits_rolling_7d`, `ecosystem_views_loo`, `parent_series_views` |
| `data/processed/series_static.parquet` | `stat_exog` | `["unique_id"]` | Static (18 rows) | `discipline`, `primary_market`, `holiday_countries`, `is_feeder_series`, `parent_series`, `langlink_count`, `core_market_coverage` |

## 4. No-Leakage Reminder

- **`futr_exog` (`events_calendar.parquet`)**: Known in advance; safe to use for all forecast horizons `h = 1..14`.
- **`hist_exog` (`wiki_hist_exog.parquet`)**: Observed only up to `cutoff` (`T_0`); always filter `ds <= cutoff` and lag before feeding into models.
- **`stat_exog` (`series_static.parquet`)**: Time-invariant series attributes; safe for global models.
