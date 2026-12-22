# Feature Engineering & Data Acquisition Strategy

**Project:** Motorsport Wikipedia Interest Forecasting  
**Companion To:** `strategies/IMPLEMENTATION_STRATEGY.md` & `strategies/DATA_FETCHING_STRATEGY.md`  
**Scope:** Exogenous, historical, and static feature design + reproducible data acquisition for all 18 series in `config/topics.yaml` (`2022-01-01` through `2027-01-31`).

---

## 1. Scientific Design Principles (Leakage & Model Alignment)

To maintain strict scientific validity across rolling-origin backtests and the live January 2027 forecast (`H = 14`, publication window `h = 8..14`), every feature is classified into one of three non-overlapping contracts:

| Feature Type | Availability at Cutoff $T_0$ | Allowed Usage | Nixtla / Tabular Role |
| :--- | :--- | :--- | :--- |
| **Future Exogenous (`futr_exog`)** | Known **in advance** for $T_0 + 1 \dots T_0 + H$ (published calendars, holidays, scheduled releases) | Direct inputs for all forecast horizons $h = 1 \dots H$ | `futr_exog_list` (NHITS), `X_df` (SARIMAX/AutoARIMA), direct features (HGB/Ridge) |
| **Historical Exogenous (`hist_exog`)** | Observed **only up to $T_0$** (mobile share, Wikipedia edits, cross-series traffic, target momentum) | Strictly lagged ($\le T_0$); never read at $T_0 + h$ | `hist_exog_list` (NHITS), lagged features computed strictly before `cutoff` (HGB/Ridge) |
| **Static Covariates (`stat_exog`)** | Time-invariant series properties (discipline, market, tier, parent series) | Global model conditioning across the 18 series | `stat_exog_list` (NHITS), categorical/encoded features (HGB/Ridge) |

> **Hard No-Leakage Rule:** Any race cancellation/rescheduling or breaking news that was *not* known at $T_0$ must not leak into future features, and every rolling/lagged transformation must be computed strictly on `ds <= cutoff`.

---

## 2. Feature Catalog & Output Data Contracts

All processed feature tables are stored in `data/processed/` and joined on `["unique_id", "ds"]` (or `["unique_id"]` for static metadata).

### 2.1 Racing Calendar & Event Features (`data/processed/events_calendar.parquet`) — `futr_exog`

Expands the baseline contract in `IMPLEMENTATION_STRATEGY.md` from 3 columns to a comprehensive, leak-free event calendar covering `2022-01-01` to `2027-02-28` (extra buffer so `days_to_next_event` is accurate through late January 2027).

| Column | Type | Definition | Why It Matters |
| :--- | :--- | :--- | :--- |
| `unique_id` | `str` | Canonical Wikipedia slug from `config/topics.yaml` | Primary join key |
| `ds` | `date` | Daily calendar date (gap-free) | Primary join key |
| `is_race_day` | `int8` | `1` if a championship race/stage occurs on `ds` | Core peak-day driver |
| `is_race_weekend` | `int8` | `1` from official practice/qualifying start through race day (typically Fri–Sun; Thu–Sun for WRC) | Captures full weekend build-up |
| `is_post_race_day` | `int8` | `1` on the day immediately following a race (`days_since_last_event == 1`) | Captures Monday/post-race results & standings lookup hangover |
| `days_to_next_event` | `int16` | Days until next scheduled race day (capped at `30`, `0` on race day) | Captures pre-race anticipation ramp |
| `days_since_last_event` | `int16` | Days since previous race day (capped at `30`, `0` on race day) | Captures asymmetric post-race decay |
| `event_duration_days` | `int8` | Duration of active event (`0` if none; `1`–`4` for sprints/endurance/rally) | Separates 4-day WRC/Le Mans footprints from 1-day rounds |
| `is_flagship_event` | `int8` | `1` during a crown-jewel event (e.g., Le Mans 24h, Indy 500, Daytona 500/24h, Monaco GP, Monte-Carlo, Bathurst 1000) | Prevents extreme predictable outliers from distorting model variance |
| `is_season_opener` | `int8` | `1` during Round 1 weekend of a season | Consistently larger spike than mid-season rounds |
| `is_season_finale` | `int8` | `1` during final round weekend of a season | Championship-deciding spike |
| `season_progress` | `float32` | `round_number / total_rounds` during season (`0.0` in off-season) | Models late-season title-fight interest ramp |
| `is_in_season` | `int8` | `1` between Round 1 and the final round (excluding >21-day summer breaks) | Separates baseline off-season floor from active season |
| `is_consecutive_race_week` | `int8` | `1` if `ds` is in a race weekend within 8 days of the previous round | Captures double-/triple-header momentum vs. fatigue |
| `is_preseason_or_launch` | `int8` | `1` during official pre-season testing (e.g., Roar Before the 24, Bahrain F1 test) or scheduled documentary release | Critical signal during Jan–Feb off-season (especially Jan 2027) |
| `is_parent_series_weekend` | `int8` | `1` if the parent series has a race weekend (F1 → F2/F3; NASCAR Cup → ARCA; `0` otherwise) | Models support-series spillover traffic |
| `event_utc_shift_bucket` | `int8` | Host region UTC bucket on race weekends (`-1`: Americas, `0`: Europe/Africa, `+1`: Asia/Oceania, `0`: non-race) | Explains whether UTC-bucketed Wikimedia spikes land on Sunday or spill into Monday |

### 2.2 General Calendar & Holiday Features (in `events_calendar.parquet`) — `futr_exog`

| Column | Type | Definition | Why It Matters |
| :--- | :--- | :--- | :--- |
| `dow_sin`, `dow_cos` | `float32` | $\sin(2\pi \cdot \text{dow}/7)$, $\cos(2\pi \cdot \text{dow}/7)$ | Smooth weekly periodicity |
| `doy_sin`, `doy_cos` | `float32` | $\sin(2\pi \cdot \text{doy}/365.25)$, $\cos(2\pi \cdot \text{doy}/365.25)$ | Smooth annual seasonality |
| `is_weekend` | `int8` | `1` for Saturday/Sunday | General Wikipedia browsing pattern |
| `is_market_holiday` | `int8` | `1` if `ds` is a public holiday in the series' primary market(s) (e.g., Christmas/New Year, Memorial Day, Golden Week) | Captures holiday dips (critical for Dec 31 → Jan 14) and holiday racing classics |

### 2.3 Wikipedia-Native Historical Signals (`data/processed/wiki_hist_exog.parquet`) — `hist_exog`

Strictly observed up to $T_0$ and lagged when fed into forecasting models.

| Column | Type | Definition | Why It Matters |
| :--- | :--- | :--- | :--- |
| `unique_id` | `str` | Canonical Wikipedia slug | Primary join key |
| `ds` | `date` | Daily calendar date | Primary join key |
| `views_desktop` | `float64` | Daily `desktop` human pageviews (`agent=user`) | Baseline research readership |
| `views_mobile_web` | `float64` | Daily `mobile-web` human pageviews (`agent=user`) | Live-event / casual mobile readership |
| `mobile_share` | `float32` | `views_mobile_web / (views_desktop + views_mobile_web + 1)` | High mobile share signals transient event spikes that decay faster than organic baseline shifts |
| `daily_edits` | `float32` | Daily human edit count on the article (`editor-type=user`) | Edit surges (driver moves, crashes, rule controversies) lead/accompany multi-day reader surges |
| `edits_rolling_7d` | `float32` | 7-day trailing sum of `daily_edits` (computed $\le T_0$) | Smooths sparse daily edit counts |
| `ecosystem_views_loo` | `float64` | Leave-one-out sum of daily pageviews across the other 17 series | Macro motorsport attention & global Wikipedia traffic shifts |
| `parent_series_views` | `float64` | Daily pageviews of parent series (F1 for F2/F3; NASCAR for ARCA; `0` otherwise) | Captures spillover momentum from flagship series |

### 2.4 Target-Derived Momentum Features (Built in Track C `global_tabular.py`) — `hist_exog`

Computed dynamically **inside each cutoff fold** (`ds <= cutoff`) on `log1p(y)` to guarantee zero leakage:
- **Lags:** `lag_1`, `lag_7`, `lag_14`, `lag_21`, `lag_28`, `lag_364` (aligned to same day-of-week 1 year prior).
- **Rolling statistics:** Trailing `7d`, `14d`, `28d` mean, std, and median of `log1p(y)`.
- **Momentum / acceleration ratios:** `rolling_mean_7d - rolling_mean_28d` (log-space ratio) and `y_log_t - y_log_{t-7}` — directly aligned with the **Growth / Momentum KPI**.

### 2.5 Static Series Metadata (`data/processed/series_static.parquet`) — `stat_exog`

| Column | Type | Definition |
| :--- | :--- | :--- |
| `unique_id` | `str` | Canonical Wikipedia slug |
| `discipline` | `str` | `open_wheel`, `motorcycle`, `endurance_gt`, `stock_car`, `touring_car`, `rally` |
| `primary_market` | `str` | `GLOBAL`, `US`, `EU`, `UK`, `JP`, `AU` |
| `holiday_countries` | `str` | Comma-separated ISO codes used for `is_market_holiday` (e.g., `US`, `GB`, `DE`, `JP`, `AU`) |
| `is_feeder_series` | `int8` | `1` for F2, F3, ARCA; `0` otherwise |
| `parent_series` | `str` | `Formula_One` (for F2/F3), `NASCAR_Cup_Series` (for ARCA), or `""` |
| `langlink_count` | `int16` | From `results/topic_selection/candidates_scored.parquet` |
| `core_market_coverage` | `float32` | From `results/topic_selection/candidates_scored.parquet` |

---

## 3. Data Acquisition Plan (How to Get Every Dataset)

A core strength of this plan is that **>90% of the data comes from free, polite, cached Wikimedia APIs** already implemented in `src/data/wikimedia_client.py`, avoiding brittle commercial APIs or rate-limited scrapers.

### 3.1 Racing Schedules (2022–2027) — Semi-Automated Pipeline

**Why semi-automated?** All 18 series have structured season pages on English Wikipedia (covering 2022–2026 and already-published 2027 calendars), but HTML/wikitext table layouts vary slightly across series and years (double-headers, cancelled rounds, multi-day rallies). Fully automated blind scraping risks silent date bugs; fully manual entry is tedious and error-prone.

**Pipeline Architecture:**
```mermaid
flowchart LR
    W["Wikipedia Season Pages<br/>(MediaWiki action=parse API)<br/>2022–2027 for 18 series"] --> S["scripts/fetch_schedules.py<br/>(Extract & normalize tables)"]
    J["Jolpica-F1 Open API<br/>(Optional F1 cross-check)"] --> S
    S --> RAW["data/raw/race_schedules.csv<br/>(Human-auditable, git-tracked)"]
    OVR["config/schedule_overrides.yaml<br/>(Flagships, Jan 2027, Pre-season)"] --> BUILD["src/data/events.py<br/>(Validate & expand to daily grid)"]
    RAW --> BUILD
    META["config/series_metadata.yaml"] --> BUILD
    BUILD --> OUT["data/processed/events_calendar.parquet"]
```

**Step-by-step acquisition:**
1. **Series-to-Season-Page Mapping (`config/series_metadata.yaml`)**: Define each series' Wikipedia season-page naming pattern (e.g., `"{year}_Formula_One_World_Championship"`, `"{year}_MotoGP_World_Championship"`, `"{year}_NASCAR_Cup_Series"`, `"{year}_World_Rally_Championship"`, `"{year}_IMSA_SportsCar_Championship"`, etc.) plus its flagship event keywords (e.g., `["Le Mans"]`, `["Daytona 500"]`, `["Indianapolis 500"]`, `["Monaco"]`, `["Monte Carlo"]`, `["Bathurst 1000"]`, `["24 Hours of Daytona"]`, `["24 Hours of Spa"]`).
2. **Programmatic Fetch via `WikimediaClient` (`scripts/fetch_schedules.py`)**:
   - Extend `WikimediaClient` with `get_page_html(title)` using the MediaWiki Action API (`action=parse&page={title}&prop=text&format=json&formatversion=2`), cached under `data/raw/cache/season_pages/`.
   - Parse calendar tables (using `pandas.read_html` / `lxml` or `beautifulsoup4`) looking for tables containing `Date` + (`Round` / `Race` / `Circuit` / `Event` / `Grand Prix`).
   - For **Formula One**, optionally cross-check against the free, open **Jolpica-F1 API** (`https://api.jolpi.ca/ergast/f1/{year}.json`), which returns exact ISO dates, round numbers, and circuit countries in clean JSON.
   - Normalize every extracted event into a flat, human-readable CSV `data/raw/race_schedules.csv` with schema:
     `unique_id, season, round, event_name, start_date, race_date, country, is_flagship, source`
3. **Human Audit & Freeze (20–30 minutes once)**:
   - Run an automated QA check (`python -m src.data.events --validate`) that flags:
     - Any series/year in 2022–2026 with `0` or anomalously few rounds.
     - Missing **January 2027** events (verify Formula E 2026–27 opener, WRC Rallye Monte-Carlo 2027, IMSA Roar Before the 24 & Rolex 24 at Daytona 2027).
     - Date parsing failures or non-monotonic round dates.
   - Fix edge cases in `config/schedule_overrides.yaml` (so re-running the fetcher never overwrites manual fixes) and commit `data/raw/race_schedules.csv` to git.
4. **Daily Feature Expansion (`src/data/events.py`)**:
   - Expand `race_schedules.csv` + `config/schedule_overrides.yaml` + `config/media_events.yaml` (pre-season tests, *Drive to Survive* release dates) into the daily grid `data/processed/events_calendar.parquet`.
   - Map `country` → `event_utc_shift_bucket` (`Americas = -1`, `Europe/Africa/Middle East = 0`, `Asia/Oceania = +1`).

### 3.2 Wikipedia-Native Historical Exogenous Data (`scripts/fetch_wiki_exog.py`)

Extend `src/data/wikimedia_client.py` with two lightweight methods using the exact same throttling, retry, and disk-caching layer:

1. **Mobile vs. Desktop Pageviews**:
   - Parameterize the existing `PAGEVIEWS_API` URL with `{access}` (`desktop`, `mobile-web`, `all-access`):
     ```text
     https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/{access}/user/{article}/daily/{start}/{end}
     ```
   - Cost: 18 series × 2 access types = **36 cached API calls** (~10 seconds total).
2. **Daily Human Edit Counts**:
   - Add `get_edits_daily(article_slug, start, end)` hitting the Wikimedia Analytics Edits REST API:
     ```text
     https://wikimedia.org/api/rest_v1/metrics/edits/per-page/en.wikipedia/{article}/user/daily/{start}/{end}
     ```
   - Cost: 18 series = **18 cached API calls** (~5 seconds total).
3. **Ecosystem & Parent-Series Aggregations**:
   - Computed directly in `polars` from `data/processed/pageviews_long.parquet` (leave-one-out sum across the other 17 series, plus parent-series join for F2/F3/ARCA).

### 3.3 Public Holidays & Calendar Features

- Add the lightweight `holidays` package (`uv add holidays`) to `pyproject.toml`.
- For each series, generate `is_market_holiday` by taking the union of public holidays for its `holiday_countries` from `config/series_metadata.yaml` (for `GLOBAL` series like F1/MotoGP/WEC/WRC/Formula E, use a compact international core set: `US`, `GB`, `DE` or Christmas/New Year major international holidays so the flag stays sharp rather than firing every week).

### 3.4 Static Metadata (`config/series_metadata.yaml` → `data/processed/series_static.parquet`)

Curate a ~150-line YAML file (`config/series_metadata.yaml`) for all 18 series containing:
- `discipline`, `primary_market`, `holiday_countries`, `is_feeder_series`, `parent_series`
- `season_page_pattern` (for the schedule scraper)
- `flagship_keywords` (for `is_flagship_event`)

Join with `langlink_count` and `core_market_coverage` from `results/topic_selection/candidates_scored.parquet` to write `data/processed/series_static.parquet`.

---

## 4. Model-Specific Feature Routing

Not every model benefits from every feature. To avoid overfitting statistical models while giving ML/DL models maximum signal:

| Model Family | `futr_exog` Used | `hist_exog` Used | `stat_exog` Used |
| :--- | :--- | :--- | :--- |
| **Baselines / AutoETS / MSTL** | None (pure univariate benchmark) | None | None |
| **SARIMAX / AutoARIMA (with X)** | **Compact set (4–5 cols):** `is_race_day`, `is_race_weekend`, `is_post_race_day`, `is_flagship_event`, `is_preseason_or_launch` | None | None |
| **Ridge (Global)** | Full `events_calendar` (with scaled continuous features + cyclical `sin`/`cos`) | Lags + rolling means + `mobile_share` + `edits_rolling_7d` + `ecosystem_views_loo` | One-hot `unique_id`, `discipline`, `primary_market` |
| **HistGradientBoosting (Global)** | Full `events_calendar` (trees handle nonlinear countdowns like `days_to_next_event` natively) | Full lags, momentum ratios, `mobile_share`, `daily_edits`, `edits_rolling_7d`, `ecosystem_views_loo`, `parent_series_views` | Native categorical `unique_id`, `discipline`, `primary_market`, `is_feeder_series`, `langlink_count` |
| **NHITS / MLP (NeuralForecast)** | Full `events_calendar` via `futr_exog_list` | `mobile_share`, `edits_rolling_7d`, `ecosystem_views_loo`, `parent_series_views` via `hist_exog_list` | `discipline`, `primary_market`, `is_feeder_series`, `langlink_count` via `stat_exog_list` |

---

## 5. Phased Implementation & Scientific Ablation Plan

Following the parallel track ownership in `IMPLEMENTATION_STRATEGY.md` (Track A owns data/features; Track B & C consume them):

### Phase 1: Tier-1 Core Features (Highest ROI — Build First)
1. Create `config/series_metadata.yaml` for all 18 series.
2. Build `scripts/fetch_schedules.py` + `data/raw/race_schedules.csv` + `config/schedule_overrides.yaml` (2022–2027).
3. Build `src/data/events.py` → outputs `data/processed/events_calendar.parquet` (core race flags, countdown/hangover, flagship, season phase, cyclical calendar, holidays).
4. Build `data/processed/series_static.parquet`.

### Phase 2: Tier-2 Wikipedia-Native Signals (Fast, Zero External Risk)
1. Extend `src/data/wikimedia_client.py` with `access` parameter (`desktop`, `mobile-web`) and `get_edits_daily()`.
2. Build `scripts/fetch_wiki_exog.py` → outputs `data/processed/wiki_hist_exog.parquet`.

### Phase 3: Scientific Ablation Study (Track C — `03_global_ml_and_dl.ipynb`)
To prove each feature group earns its complexity (avoiding bias and overfitting), evaluate **5 nested feature sets** on the exact same rolling-origin backtest cutoffs (`2026-01-01`, `2026-01-15`, `2026-03-01`, `2026-06-01`, `2026-09-01`, `2026-11-15`) using `HistGradientBoostingRegressor` (and `SARIMAX` for F0 vs. F1):

| Ablation ID | Included Features | Hypothesis Tested |
| :--- | :--- | :--- |
| **F0 (Baseline)** | Target lags + rolling stats + cyclical calendar + `unique_id` | Baseline global ML without domain knowledge |
| **F1 (+ Basic Calendar)** | F0 + `is_race_day`, `is_race_weekend`, `days_to_next_event` | Does a basic race schedule improve point & ranking accuracy? |
| **F2 (+ Rich Calendar)** | F1 + `days_since_last_event`, `is_post_race_day`, `is_flagship_event`, season phase, pre-season, parent-series weekend, UTC bucket, holidays | Do hangover, prestige, season narrative, and feeder coupling reduce spike errors? |
| **F3 (+ Wiki Hist Exog)** | F2 + `mobile_share`, `edits_rolling_7d`, `ecosystem_views_loo`, `parent_series_views` | Do Wikipedia-native leading/decay indicators improve `h = 8..14` accuracy? |
| **F4 (+ Static Metadata)** | F3 + `discipline`, `primary_market`, `is_feeder_series`, `langlink_count` | Does structured cross-series metadata improve generalization? |

**Retention Criterion:** Keep a feature block in the final January 2027 production model only if it improves **backtest MASE / WAPE** *or* **Business KPI ranking accuracy (Spearman's $\rho$ / Top-3 Hit Rate)** without degrading performance on the **January 2026** seasonal mirror cutoffs.

---

## 6. Dependencies & File Additions Summary

| File / Package | Owner | Purpose |
| :--- | :--- | :--- |
| `holidays`, `beautifulsoup4`, `lxml` (`uv add`) | Track A | Country public holidays & Wikipedia calendar table parsing |
| `config/series_metadata.yaml` | Track A | Static metadata, Wikipedia season-page patterns, flagship keywords |
| `config/schedule_overrides.yaml` | Track A | Manual fixes for edge-case rounds + Jan 2027 verification + pre-season tests |
| `config/media_events.yaml` | Track A | Scheduled documentary releases (e.g., *Drive to Survive*) |
| `scripts/fetch_schedules.py` | Track A | Pulls & normalizes 2022–2027 schedules → `data/raw/race_schedules.csv` |
| `scripts/fetch_wiki_exog.py` | Track A | Pulls desktop/mobile views & daily edits → `data/processed/wiki_hist_exog.parquet` |
| `src/data/events.py` | Track A | Validates schedules & builds `data/processed/events_calendar.parquet` + `series_static.parquet` |
| `src/schemas.py` | Shared | Validates all 3 new Parquet schemas (`events_calendar`, `wiki_hist_exog`, `series_static`) |
