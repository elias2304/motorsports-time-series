# Motorsport Topic Selection Report

**Evaluation Window:** `2022-01-01` to `2026-12-21`  
**Data Source:** English Wikipedia MediaWiki API + Wikimedia Pageviews REST API (`all-access`, `agent=user`)

## 1. Objective Universe & Filtering Funnel

| Stage | Count | Description |
| :--- | ---: | :--- |
| Canonical Wikipedia Candidates (Step 1) | 761 | Collected from 21 motorsport categories & 5 governing-body references |
| Active Motorsport Series (Step 2a) | 403 | Excluded non-series entities, season pages, and defunct series |
| Commercially Viable Series (Step 2b–2c) | 18 | Coverage ≥ 95% and 365d median daily views ≥ 200 (all included in `config/topics.yaml`) |

### Baseline Scale Cutoff Justification

- Across all **403** active motorsport series, the median series receives only **7.0** daily views (75th percentile: **26.0** daily views).
- Setting a hard cutoff at **`median_daily_views_365d >= 200`** (~73,000 organic reader sessions/year) serves two scientific and business purposes:
  1. **Editorial Viability:** Eliminates micro-series whose organic readership cannot sustain dedicated journalist coverage.
  2. **Signal-to-Noise Ratio for Forecasting:** At $N \ge 200$ daily views, baseline Poisson count noise ($1/\sqrt{N} \le 7.1\%$) is low enough for daily time-series models (ARIMA/ETS/MSTL/NHITS) to separate true seasonality and race-weekend effects from random daily count noise.

## 2. Weighted Index Specification & Selected Series (Step 3)

$$\text{Score} = 0.35(\text{Volume}) + 0.25(\text{Growth Rate}) + 0.2(\text{Stability}) + 0.2(\text{Geographic Fit})$$

- **Volume:** Winsorized min-max normalized `log1p(mean_daily_views_365d)`.
- **Growth Rate:** Winsorized min-max normalized annualized growth (%) from OLS regression on `log1p(monthly_mean_daily_views)` over the full history.
- **Stability / Seasonality:** Equal blend of off-season floor ratio (`P10 / P50`) and inverse monthly coefficient of variation (`1 / (1 + CV)`).
- **Geographic Fit:** 60% normalized `log1p(langlink_count)` + 40% coverage across 8 core international/European motorsport markets (`de, fr, es, it, pt, nl, ja, pl`).

### All 18 Commercially Viable Series (Exported to `config/topics.yaml`)

| Rank | Wikipedia Slug | Series | Mean/d (365d) | Med/d (365d) | Growth (%/yr) | Off-Season P10/P50 | Langs | Jan Ratio | Score |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Grand_Prix_motorcycle_racing` | Grand Prix motorcycle racing | 1,449 | 1,085 | +0.1% | 0.75 | 42 | 0.52x | **0.815** |
| 2 | `Formula_One` | Formula One | 5,519 | 4,506 | -4.8% | 0.74 | 118 | 0.59x | **0.756** |
| 3 | `FIA_World_Endurance_Championship` | FIA World Endurance Championship | 819 | 728 | +6.0% | 0.72 | 32 | 0.86x | **0.734** |
| 4 | `NASCAR_Cup_Series` | NASCAR Cup Series | 1,141 | 910 | -0.9% | 0.70 | 31 | 0.73x | **0.710** |
| 5 | `World_Rally_Championship` | World Rally Championship | 758 | 653 | -5.3% | 0.81 | 43 | 1.41x | **0.688** |
| 6 | `Formula_E` | Formula E | 968 | 817 | -11.8% | 0.76 | 47 | 1.20x | **0.606** |
| 7 | `IndyCar_Series` | IndyCar Series | 1,190 | 883 | -6.7% | 0.68 | 32 | 0.61x | **0.598** |
| 8 | `IMSA_SportsCar_Championship` | IMSA SportsCar Championship | 410 | 360 | +11.7% | 0.73 | 16 | 1.52x | **0.576** |
| 9 | `Super_GT` | Super GT | 407 | 375 | -0.1% | 0.78 | 21 | 0.96x | **0.573** |
| 10 | `Supercars_Championship` | Supercars Championship | 458 | 352 | +2.6% | 0.77 | 23 | 0.63x | **0.550** |
| 11 | `Superbike_World_Championship` | Superbike World Championship | 464 | 357 | -1.4% | 0.71 | 29 | 0.58x | **0.534** |
| 12 | `Deutsche_Tourenwagen_Masters` | Deutsche Tourenwagen Masters | 365 | 343 | -6.5% | 0.76 | 34 | 0.87x | **0.510** |
| 13 | `FIA_Formula_2_Championship` | FIA Formula 2 Championship | 996 | 694 | -9.4% | 0.68 | 30 | 0.53x | **0.499** |
| 14 | `Super_Formula_Championship` | Super Formula Championship | 325 | 279 | +6.5% | 0.71 | 21 | 0.68x | **0.477** |
| 15 | `FIA_Formula_3_Championship` | FIA Formula 3 Championship | 370 | 267 | -1.1% | 0.73 | 19 | 0.60x | **0.436** |
| 16 | `British_Touring_Car_Championship` | British Touring Car Championship | 285 | 238 | -2.0% | 0.72 | 16 | 0.82x | **0.435** |
| 17 | `GT_World_Challenge_Europe` | GT World Challenge Europe | 277 | 204 | +9.5% | 0.69 | 9 | 0.81x | **0.419** |
| 18 | `ARCA_Menards_Series` | ARCA Menards Series | 261 | 213 | +3.1% | 0.62 | 5 | 0.83x | **0.175** |
