# Implementation Strategy: Motorsport Wikipedia Interest Forecasting

**Team:** Thomas Langsteiner, Elias Schweighuber, Marco Hartl  
**Course / Directory:** `tis/projects/`  
**Data Source:** Wikimedia REST API (Daily Pageviews, `en.wikipedia`, `all-access`, `user` agent)  
**Target Verification Window:** January 2027 (live out-of-sample verification)

---

## 1. Executive Summary & Parallelization Philosophy

To allow all three team members to work **independently and in parallel from Day 1** with near-zero merge conflicts, this project follows a **Contract-First, File-Isolated Architecture**:

1. **Short Kickoff (Phase 0, ~2 hours together):** Freeze 3 tiny contracts — the topic/page list (`config/topics.yaml`), the input data schema (`pageviews_long.parquet`), and the model forecast output schema (`results/forecasts/<model>.parquet`) — plus generate a lightweight mock/sample dataset.
2. **Three Independent Parallel Tracks (Phase 1 & 2):** Each team member owns a disjoint set of directories, Python modules, notebooks, and output files. Nobody edits the same files.
3. **Plug-and-Play Integration (Phase 3):** Every forecasting model writes predictions in the exact same Parquet schema to its own file. The shared Evaluation & Business KPI Engine automatically discovers and scores all model files in `results/forecasts/`.

```mermaid
flowchart LR
    P0["Phase 0: Kickoff (2h)<br/>Freeze topics.yaml, Schemas & Split Dates<br/>Generate Sample Data"]

    subgraph Parallel["Parallel Execution (Independent Branches & Folders)"]
        TA["Track A: Data & EDA<br/>API Scraper, Cleaning,<br/>Event Calendar, EDA"]
        TB["Track B: Local & Stat Models<br/>Baselines, AutoARIMA, AutoETS,<br/>MSTL, SARIMAX, Chronos"]
        TC["Track C: Global ML/DL & KPI Engine<br/>Ridge, HGB, NHITS/MLP,<br/>Metrics, KPI & Jan 2027 Verifier"]
    end

    P3["Phase 3: Integration & Report<br/>Run All Models on Final Data,<br/>Freeze Jan 2027 Forecast, Final Slides/Report"]
    P4["Phase 4: Jan 2027 Verification<br/>Fetch Actuals & Verify KPIs"]

    P0 --> TA
    P0 --> TB
    P0 --> TC
    TA -->|Drops final parquet| P3
    TB -->|Drops forecast parquets| P3
    TC -->|Drops forecast parquets + KPI engine| P3
    P3 --> P4
```

> **Unblocking Rule:** Tracks B and C do **not** wait for Track A's full API scraper. In Phase 0, a 20-line script pulls 1–2 years of data for ~10 sample pages (or generates synthetic data with the exact schema). Tracks B and C develop, debug, and test end-to-end against this sample immediately, then swap in Track A's final Parquet file with zero code changes.

---

## 2. Project Directory Structure & Ownership Map

Create the following structure inside motorsports-time-series:

```text
motorsports-time-series/
├── IMPLEMENTATION_STRATEGY.md          # This document
├── config/
│   ├── topics.yaml                     # [Shared - Phase 0] Topic -> Wikipedia article list
│   └── splits.yaml                     # [Shared - Phase 0] Backtest cutoffs, horizon, live cutoff
├── data/
│   ├── raw/                            # [Track A] Cached Wikimedia API responses (gitignored)
│   ├── processed/
│   │   ├── pageviews_long.parquet      # [Track A] Master clean dataset (Nixtla-compatible)
│   │   ├── topic_views_long.parquet    # [Track A] Pre-aggregated topic-level series
│   │   └── events_calendar.parquet     # [Track A] Motorsport race/event exogenous flags
│   └── sample/
│       └── pageviews_sample.parquet    # [Phase 0] Small sample to unblock Tracks B & C
├── src/
│   ├── __init__.py
│   ├── schemas.py                      # [Shared - Phase 0] Column constants & schema validator
│   ├── data/                           # [Track A]
│   │   ├── wikimedia_client.py         # REST API fetcher with retry, rate-limit & caching
│   │   ├── preprocess.py               # Cleaning, missing-day imputation, topic aggregation
│   │   └── events.py                   # Motorsport calendar & exogenous feature builder
│   ├── models/
│   │   ├── baselines.py                # [Track B] Naive, SeasonalNaive, MovingAverage
│   │   ├── statistical.py              # [Track B] AutoARIMA, AutoETS, MSTL, SARIMAX
│   │   ├── foundation.py               # [Track B] Optional Chronos zero-shot benchmark
│   │   ├── global_tabular.py           # [Track C] Ridge, HistGradientBoostingRegressor
│   │   └── global_neural.py            # [Track C] NeuralForecast NHITS / MLP (with MQLoss)
│   └── evaluation/                     # [Track C]
│       ├── metrics.py                  # MAE, RMSE, sMAPE, MASE, WAPE, Pinball Loss
│       ├── kpi.py                      # Newspaper KPIs: Volume, Growth, Rank Correlation
│       └── verify_jan2027.py           # Live verification script for January 2027 actuals
├── notebooks/
│   ├── 01_data_ingestion_and_eda.ipynb # [Track A] Data audit, STL, ADF/KPSS, spikes
│   ├── 02_baselines_and_stat.ipynb     # [Track B] Baselines + StatsForecast + Chronos
│   ├── 03_global_ml_and_dl.ipynb       # [Track C] Feature engineering + Global ML/DL
│   └── 04_final_comparison_and_kpi.ipynb # [All / Track C lead] Unified results & editorial guide
└── results/
    ├── forecasts/                      # One Parquet file per model (no merge conflicts!)
    │   ├── naive.parquet               # [Track B]
    │   ├── snaive.parquet              # [Track B]
    │   ├── autoets.parquet             # [Track B]
    │   ├── autoarima.parquet           # [Track B]
    │   ├── mstl.parquet                # [Track B]
    │   ├── chronos.parquet             # [Track B]
    │   ├── ridge.parquet               # [Track C]
    │   ├── hgb.parquet                 # [Track C]
    │   └── nhits.parquet               # [Track C]
    ├── metrics/                        # [Track C] Summary CSV/Parquet tables
    ├── live_jan2027/                   # [Phase 3] Frozen out-of-sample Jan 2027 forecasts
    └── figures/                        # Saved plots for final report/presentation
```

---

## 3. Shared Contracts (Freeze in Phase 0)

### 3.1 Topic & Article Taxonomy (`config/topics.yaml`)
Because the live verification happens in **January 2027** (off-season for some series, peak season for others), select **6–8 motorsport topics** with **8–12 Wikipedia articles per topic** (~60–90 daily time series total) covering both **year-round high-volume topics** and **January-active topics**:

| Topic | Role in Jan 2027 | Example Wikipedia Articles (`en.wikipedia`) |
| :--- | :--- | :--- |
| `Formula_1` | High baseline + pre-season/launch buzz | `Formula_One`, `2027_Formula_One_World_Championship`, `Max_Verstappen`, `Lewis_Hamilton`, `Scuderia_Ferrari`, `McLaren`, `Mercedes-Benz_in_Formula_One`, `Red_Bull_Racing` |
| `Dakar_Rally` | **Major January spike** | `Dakar_Rally`, `2027_Dakar_Rally`, `Nasser_Al-Attiyah`, `Carlos_Sainz_Sr.`, `Sébastien_Loeb`, `Toby_Price`, `Ricky_Brabec` |
| `WRC` | **Late-Jan Monte Carlo Rally spike** | `World_Rally_Championship`, `Monte_Carlo_Rally`, `Thierry_Neuville`, `Kalle_Rovanperä`, `Sébastien_Ogier`, `Toyota_Gazoo_Racing_WRT`, `Hyundai_Motorsport` |
| `Endurance_IMSA` | **Late-Jan 24h of Daytona spike** | `FIA_World_Endurance_Championship`, `24_Hours_of_Daytona`, `24_Hours_of_Le_Mans`, `IMSA_SportsCar_Championship`, `Porsche_Penske_Motorsport`, `Ferrari_499P` |
| `Formula_E` | **Winter/Jan race calendar** | `Formula_E`, `Pascal_Wehrlein`, `Mitch_Evans`, `Nick_Cassidy`, `Jaguar_TCS_Racing`, `TAG_Heuer_Porsche_Formula_E_Team` |
| `MotoGP` | High baseline + winter testing | `Grand_Prix_motorcycle_racing`, `Marc_Márquez`, `Francesco_Bagnaia`, `Jorge_Martín`, `Ducati_Corse`, `Yamaha_Motor_Racing` |
| `NASCAR` | High US baseline + pre-Daytona 500 | `NASCAR`, `NASCAR_Cup_Series`, `Daytona_500`, `Kyle_Larson`, `Chase_Elliott`, `Hendrick_Motorsports` |
| `IndyCar` | Baseline comparison | `IndyCar_Series`, `Indianapolis_500`, `Álex_Palou`, `Scott_Dixon`, `Team_Penske`, `Chip_Ganassi_Racing` |

> **Tip:** Avoid relying *only* on newly created `2027_*` pages that have short histories; anchor each topic on persistent entities (championship, iconic races, teams, drivers) with 3–5 years of daily history (`2022-01-01` to present).

### 3.2 Input Data Contract (`data/processed/pageviews_long.parquet`)
Matches the `statsforecast` / `neuralforecast` / `polars` conventions used in `tis/hw1`–`hw6`:

| Column | Type | Description |
| :--- | :--- | :--- |
| `unique_id` | `str` | Exact Wikipedia article title (e.g., `Formula_One`) |
| `topic` | `str` | Parent motorsport topic (e.g., `Formula_1`) |
| `ds` | `date` / `datetime64[ns]` | Calendar date (daily, gap-free) |
| `y` | `float64` | Daily human pageviews (`agent=user`, `access=all-access`) |

**Exogenous Calendar Contract (`data/processed/events_calendar.parquet`):**

| Column | Type | Description |
| :--- | :--- | :--- |
| `topic` | `str` | Motorsport topic |
| `ds` | `date` | Calendar date |
| `is_race_day` | `int8` | `1` if a major race/stage for this topic occurs on `ds` |
| `is_race_weekend` | `int8` | `1` for Fri–Sun of a race event (or full rally window) |
| `days_to_next_event` | `int16` | Countdown days to next scheduled event (capped, e.g., at 30) |

### 3.3 Standardized Forecast Output Contract (`results/forecasts/<model>.parquet`)
**Every model across Tracks B and C MUST write its predictions in this exact schema:**

| Column | Type | Description |
| :--- | :--- | :--- |
| `unique_id` | `str` | Article title (bottom level) or topic name (if direct topic model) |
| `topic` | `str` | Parent topic |
| `level` | `str` | `"article"` (bottom-up) or `"topic"` (direct) |
| `split` | `str` | `"backtest"` or `"live_jan2027"` |
| `cutoff` | `date` | Last observed date used to fit/predict (`T_0`) |
| `ds` | `date` | Forecast target date (`T_0 + 1` ... `T_0 + H`) |
| `horizon` | `int16` | Forecast step `1..H` |
| `model` | `str` | Unique model identifier (e.g., `AutoARIMA`, `MSTL`, `HGB`, `NHITS`) |
| `y_hat` | `float64` | Point forecast (clamped `>= 0`) |
| `y_hat_lo` | `float64` | Optional P10 / lower interval (`NaN` if point-only) |
| `y_hat_hi` | `float64` | Optional P90 / upper interval (`NaN` if point-only) |

### 3.4 Forecast Horizon & Validation Splits (`config/splits.yaml`)
The newspaper needs **~1 week preparation time**, so predictions must look **1 to 2 weeks ahead**:
- **Forecast Horizon (`H`):** `14` days (evaluating both the full 14-day window `h = 1..14` and the actionable **publication window `h = 8..14`**, i.e., Week 2 after the 1-week prep time).
- **Backtest Cutoffs (Rolling-Origin Evaluation):** Use 5–6 cutoffs spanning different seasons, **explicitly including January 2026** as a seasonal mirror of January 2027:
  - `2026-01-01` (captures Dakar Rally surge)
  - `2026-01-15` (captures Monte Carlo Rally & Daytona build-up)
  - `2026-03-01` (F1 / MotoGP season openers)
  - `2026-06-01` (Le Mans / mid-season peak)
  - `2026-09-01` (autumn championship race)
  - `2026-11-15` (season finales)
- **Live Verification Cutoff (`live_jan2027`):** Freeze predictions at `cutoff = 2026-12-31` (or the final submission date) forecasting `2027-01-01` through `2027-01-14` (and optionally `2027-01-01` through `2027-01-28` for a 4-week view).

---

## 4. Business KPIs & Evaluation Framework

All KPIs are computed automatically by Track C's `src/evaluation/kpi.py` from the standardized forecast files.

### 4.1 Editorial Business KPIs (Newspaper Decision Support)
For each topic $k$ and target forecast window $W$ (e.g., Week 2: days $t+8 \dots t+14$, or full 14 days $t+1 \dots t+14$), aggregate bottom-level article predictions to topic level:
$$\hat{V}_{k,W} = \sum_{i \in \text{topic } k} \sum_{d \in W} \hat{y}_{i,d}$$

1. **Most Visited Topic (Volume KPI):**
   - Rank topics by $\hat{V}_{k,W}$ (total predicted pageviews in window $W$).
   - Answers: *"Which topic guarantees the largest baseline readership?"*
2. **Most Increased Topic (Growth / Momentum KPI):**
   - Compare predicted future window $\hat{V}_{k,W}$ against the immediately preceding observed baseline window $B$ of equal length (e.g., last 7 or 14 days before `cutoff`):
   $$\text{Growth}_k = \frac{\hat{V}_{k,W} - V_{k,B}}{V_{k,B} + \epsilon} \times 100\%$$
   - Answers: *"Which topic is surging right now and deserves a timely feature article?"*
3. **Editorial Priority Matrix (2×2 Quadrant):**
   - Plot every topic on **Volume (x-axis)** vs. **Growth % (y-axis)** with P10–P90 uncertainty bars (Worst / Normal / Best case, matching `hw6`). Highlight the top-right quadrant ("High Volume + Rising Interest").

### 4.2 Forecasting & Ranking Verification Metrics
Evaluated at **both** Article level and Topic level (bottom-up aggregated):
- **Point Accuracy:** MAE, RMSE, sMAPE, WAPE, and MASE (scaled against Seasonal Naive `m=7`).
- **Probabilistic Accuracy (for quantile models):** Pinball Loss / 80% interval coverage (P10–P90).
- **Decision / Ranking Accuracy (the true Business KPI test!):**
  - **Spearman's $\rho$** between predicted topic ranks and actual topic ranks (for both Volume and Growth).
  - **Top-3 Hit Rate:** Fraction of actual Top-3 topics correctly identified in the predicted Top-3.

---

## 5. Team Task Allocation (3 Parallel Tracks)

Assign one track per team member (**Thomas Langsteiner**, **Elias Schweighuber**, **Marco Hartl**). Every track has balanced engineering, modeling/analysis, and documentation scope.

### Track A: Data Engineering, Exogenous Calendar & EDA
- **Git Branch:** `feat/data-and-eda`
- **Owned Paths:** `src/data/`, `data/`, `notebooks/01_data_ingestion_and_eda.ipynb`
- **Key Tasks:**
  1. **Wikimedia REST API Client (`wikimedia_client.py`):**
     - Endpoint: `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{article}/daily/{start}/{end}`
     - Set a descriptive `User-Agent` header (required by Wikimedia API policy to avoid `403` blocks), implement rate-limiting (~10–20 req/s) and exponential backoff retries, and cache raw responses locally.
     - Pull daily history from `2022-01-01` to the latest available date.
  2. **Cleaning & Validation (`preprocess.py`):**
     - Handle missing dates (fill explicit zeros vs. missing API days), verify URL-encoding / redirects (e.g., `Sébastien_Loeb`), check for API outage anomalies, and validate against `src/schemas.py`.
     - Save `data/processed/pageviews_long.parquet` and `data/processed/topic_views_long.parquet`.
  3. **Motorsport Event Calendar (`events.py`):**
     - Compile a clean calendar of major race weekends/events (2022–Jan 2027) for the selected topics (especially Dakar 2027, Monte Carlo 2027, Daytona 24h 2027, Formula E 2026/27).
     - Generate `data/processed/events_calendar.parquet`.
  4. **EDA Notebook (`01_data_ingestion_and_eda.ipynb`):**
     - Following `hw2` standards: STL decomposition (weekly & yearly seasonality), ADF/KPSS stationarity tests, ACF plots, spike/heavy-tail distribution analysis (justifying `log1p` transforms for modeling), and topic share breakdown.
- **Definition of Done:** Reproducible 1-command data refresh + clean Parquet files + EDA notebook with plots saved to `results/figures/`.

### Track B: Baselines, Statistical & Foundation Models
- **Git Branch:** `feat/baselines-and-stat`
- **Owned Paths:** `src/models/baselines.py`, `src/models/statistical.py`, `src/models/foundation.py`, `notebooks/02_baselines_and_stat.ipynb`, `results/forecasts/{naive,snaive,ma,autoets,autoarima,mstl,sarimax,chronos}.parquet`
- **Key Tasks:**
  1. **Baselines (`baselines.py`):**
     - Naive, Seasonal Naive (`m=7`), and 14-day Rolling Mean across all backtest cutoffs + live cutoff.
  2. **Statistical Models (`statistical.py` using `statsforecast` & `statsmodels`):**
     - `AutoETS` (weekly seasonality `season_length=7`)
     - `AutoARIMA` (`season_length=7`)
     - `MSTL` (`season_length=[7, 365]` — ideal for daily Wikipedia data with both weekly and annual cycles!)
     - Optional: `SARIMAX` or `AutoARIMA` with exogenous race-calendar flags (`is_race_weekend`) and `log1p` target transformation to prevent extreme spikes from distorting variance.
  3. **Foundation Model Benchmark (`foundation.py`, optional stretch):**
     - Zero-shot `Chronos` (`BaseChronosPipeline`, already installed/used in `hw6`) outputting P10 / P50 / P90 forecasts.
  4. **Notebook (`02_baselines_and_stat.ipynb`):**
     - Compare local statistical models on both bottom-level (article) and direct topic-level series; document runtime, residual diagnostics, and failure cases (e.g., sudden event spikes).
- **Definition of Done:** All model forecast Parquet files generated for both `backtest` and `live_jan2027` splits, passing `src/schemas.py` validation.

### Track C: Global ML/DL Models, KPI Engine & Live Verification
- **Git Branch:** `feat/global-ml-and-kpi`
- **Owned Paths:** `src/models/global_tabular.py`, `src/models/global_neural.py`, `src/evaluation/`, `notebooks/03_global_ml_and_dl.ipynb`, `notebooks/04_final_comparison_and_kpi.ipynb`, `results/forecasts/{ridge,hgb,nhits,mlp}.parquet`
- **Key Tasks:**
  1. **Evaluation & KPI Engine (`src/evaluation/metrics.py`, `kpi.py`) — Build FIRST:**
     - Auto-load every `results/forecasts/*.parquet` file.
     - Aggregate article-level forecasts bottom-up to topic level (`sum` per `topic`, `ds`, `cutoff`, `model`).
     - Compute forecasting metrics (MAE, RMSE, sMAPE, MASE, WAPE) and Business KPIs (Volume rank, Growth % rank, Top-3 Hit Rate, Spearman's $\rho$).
     - Building this first lets Tracks B and C immediately score their own models locally!
  2. **Global Tabular ML (`global_tabular.py` using `scikit-learn`):**
     - Train global models across all motorsport articles jointly (`Ridge`, `HistGradientBoostingRegressor`) with `log1p(y)` target, lags (`1, 7, 14, 28, 364`), rolling means/stds, day-of-week/month cyclical features, topic one-hot/ordinal encoding, and Track A's exogenous race calendar features.
     - Use direct multi-horizon or recursive forecasting for `h = 1..14`.
  3. **Global Deep Learning (`global_neural.py` using `neuralforecast`):**
     - Train `NHITS` and/or `MLP` with `MQLoss(level=[80])` to produce calibrated P10 / P50 / P90 forecasts (Worst / Normal / Best case, matching `hw5` & `hw6`).
  4. **January 2027 Live Verifier (`verify_jan2027.py`) & Final Dashboard Notebook (`04_final_comparison_and_kpi.ipynb`):**
     - Unified leaderboard table comparing all models (Track B + Track C) at article & topic levels.
     - Final Newspaper Editorial Recommendation chart (Volume vs. Growth quadrant + Top-3 recommended article topics for Jan 2027).
     - `verify_jan2027.py`: Re-fetches actual Jan 2027 pageviews from Wikimedia API and scores the frozen `results/live_jan2027/` forecasts.
- **Definition of Done:** Working KPI engine, global ML/DL forecast Parquets, unified comparison notebook, and ready-to-run January 2027 verification script.

---

## 6. Execution Timeline & Sync Checkpoints

| Phase | Timing | Who | Milestone / Output |
| :--- | :--- | :--- | :--- |
| **Phase 0: Kickoff & Contracts** | Day 1 (2h) | All 3 together | Agree on `topics.yaml`, `splits.yaml`, `schemas.py`; generate `pageviews_sample.parquet`; merge to `main`. |
| **Phase 1: Independent Build** | Days 2–6 | Track A, B, C in parallel | Track A pulls full 2022–2026 data & calendar; Track B builds baselines + `StatsForecast` on sample; Track C builds KPI engine + Global ML/DL on sample. |
| **Sync Checkpoint 1** | Day 6 (30m) | All 3 | Merge Track A's final `pageviews_long.parquet` & `events_calendar.parquet` + Track C's `src/evaluation/` into `main`. Everyone rebases. |
| **Phase 2: Full Training & Tuning** | Days 7–10 | Track A, B, C in parallel | Track A finalizes EDA notebook & figures; Track B runs all statistical/foundation models on final data; Track C runs global ML/DL models on final data. |
| **Sync Checkpoint 2** | Day 10 (30m) | All 3 | Merge all `results/forecasts/*.parquet` into `main`. Run `04_final_comparison_and_kpi.ipynb` to inspect the full model leaderboard. |
| **Phase 3: Final Forecast & Report** | Days 11–13 | All 3 | Select winning model(s) (or ensemble), freeze `results/live_jan2027/` forecasts with a git tag, assemble final report/slides. |
| **Phase 4: Live Verification** | Late Jan 2027 | Any 1 member | Run `python src/evaluation/verify_jan2027.py` to pull actual Jan 2027 Wikimedia data and verify KPIs & rankings. |

---

## 7. Git Workflow & Conflict Prevention Rules

1. **Never commit directly to `main`** after Phase 0; use feature branches (`feat/data-and-eda`, `feat/baselines-and-stat`, `feat/global-ml-and-kpi`).
2. **Never edit another track's files.** If a shared contract (`topics.yaml`, `schemas.py`) needs a change, post a quick note to the team and merge it as a tiny standalone PR first.
3. **One forecast file per model:** Writing `results/forecasts/<model_name>.parquet` guarantees zero merge conflicts when combining Track B and Track C results.
4. **Environment parity:** Use the existing workspace `uv` environment (`pyproject.toml` already includes `polars`, `pandas`, `statsmodels`, `statsforecast`, `neuralforecast`, `scikit-learn`, `matplotlib`, `scipy`). Add `requests` / `pyyaml` via `uv add` in Phase 0 if needed.
5. **Notebook hygiene:** Keep reusable logic in `src/*.py` modules and keep notebooks thin (import & call `src/` functions + render plots/tables). This avoids messy `.ipynb` merge conflicts.

---

## 8. Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Wikimedia API rate limits / 403 errors** | Scraper fails or gets throttled | Always pass a compliant `User-Agent` header (e.g., `MotorsportTISProject/1.0 (student-email)`), throttle requests, and cache raw JSON per article so reruns don't re-hit the API. |
| **Bot traffic polluting interest** | Artificial spikes unrelated to readers | Query `agent=user` (never `all-agents`) in the Wikimedia REST API URL. |
| **Extreme race-day spikes (heavy tails)** | High RMSE / distorted trend & variance | Apply `np.log1p(y)` transform during model training and `np.expm1(y_hat)` back-transform (clamped `>= 0`); report both RMSE and scale-robust metrics (MAE, MASE, sMAPE). |
| **Wikipedia page redirects or new 2027 pages** | Missing or short history | Validate every title in `topics.yaml` against the API in Phase 0; prioritize established evergreen pages (teams, drivers, series, iconic races) over brand-new season pages. |
| **Off-season flatness in Jan 2027** | No clear "Most Increased Topic" winner | Deliberately include January-active motorsport topics (`Dakar_Rally`, `WRC`, `Endurance_IMSA`, `Formula_E`) alongside `Formula_1`, `MotoGP`, `NASCAR`, and `IndyCar`. |
| **Data leakage in exogenous / lag features** | Inflated backtest accuracy | Strictly compute all rolling/lag features using data `<= cutoff`, and only use *known-in-advance* calendar/scheduled-race dates as future exogenous features. |
