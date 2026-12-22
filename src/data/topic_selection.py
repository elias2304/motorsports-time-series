"""Objective, bias-minimized motorsport topic selection pipeline.

Implements Steps 1–3 of strategies/DATA_FETCHING_STRATEGY.md aligned with
ABOUT_THE_PROJECT.md and strategies/IMPLEMENTATION_STRATEGY.md:

Step 1: Define the Universe objectively from Wikipedia taxonomy categories
        and major governing bodies (FIA, FIM, IMSA, ACO).
Step 2: Filter for Commercial Viability (active status, English Wikipedia
        canonical page, >=3-5 years continuous pageview history, and a
        mathematically justified baseline scale cutoff).
Step 3: Score & Rank all commercially viable series with a Weighted Index:
        Score = w1(Volume) + w2(Growth Rate) + w3(Stability/Seasonality) + w4(Geographic Fit)
        and export every commercially viable series (1 canonical Wikipedia page
        per series) to config/topics.yaml alongside a full scientific audit trail.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.data.wikimedia_client import WikimediaClient

# ---------------------------------------------------------------------------
# Step 1: Authoritative Wikipedia Taxonomy & Governing Body Sources
# ---------------------------------------------------------------------------
TAXONOMY_CATEGORIES: list[str] = [
    "FIA world championships",
    "FIA championships",
    "FIM world championships",
    "World auto racing series",
    "World motorcycle racing series",
    "Formula racing series",
    "Sports car racing series",
    "Touring car racing series",
    "Stock car racing series",
    "Rally racing series",
    "Rally raid series",
    "Rally raid races",
    "Rallycross racing series",
    "Rallying series",
    "Electric vehicle series",
    "Off-road racing series",
    "Motorcycle road racing series",
    "Motorcycle off-road racing series",
    "Drifting series",
    "International Motor Sports Association",
    "NASCAR series",
]

GOVERNING_BODY_PAGES: list[str] = [
    "List of FIA championships",
    "Fédération Internationale de Motocyclisme",
    "International Motor Sports Association",
    "Automobile Club de l'Ouest",
    "List of NASCAR series",
]

DEFUNCT_CATEGORIES: list[str] = [
    "Defunct auto racing series",
    "Defunct motorcycle racing series",
    "Defunct motorsport competitions",
]

# Core international / European motorsport magazine language editions (for Geographic Fit)
KEY_MARKET_LANGS: tuple[str, ...] = ("de", "fr", "es", "it", "pt", "nl", "ja", "pl")

# Default weighted index weights (must sum to 1.0)
DEFAULT_WEIGHTS: dict[str, float] = {
    "volume": 0.35,
    "growth": 0.25,
    "stability": 0.20,
    "geo_fit": 0.20,
}

# Structural regex filters (purely objective, non-series page exclusions)
_SEASON_RE = re.compile(r"^\d{4}\b|\b\d{4}[–-]\d{2,4}\b|\bseason\b", re.IGNORECASE)
_META_PREFIX_RE = re.compile(
    r"^(List of|History of|Timeline of|Glossary of|Category:|Template:|Portal:|Outline of)\b",
    re.IGNORECASE,
)
_SUBCAT_SKIP_RE = re.compile(
    r"(by country|by continent|by year|by series|drivers|riders|teams|circuits|venues|seasons|"
    r"races|cars|motorcycles|defunct|people|broadcasters|video games|lists|templates|stubs|"
    r"champions|constructors|manufacturers|awards|fatalities|accidents)",
    re.IGNORECASE,
)

# Keywords confirming a Wikipedia page is a motorsport series/championship/rally raid
_SERIES_CAT_KEYWORDS = (
    "racing series",
    "world championships",
    "championships",
    "rally raid races",
    "rally raid series",
    "rallying series",
    "nascar series",
    "electric vehicle series",
    "drifting series",
    "hillclimbing series",
    "kart racing series",
    "one-make series",
)

# Keywords indicating a page is NOT a series itself (person, car class, company, single race, discipline)
_NON_SERIES_CAT_KEYWORDS = (
    "living people",
    "births",
    "deaths",
    "racing drivers",
    "motorcycle racers",
    "motorsport venues",
    "auto racing teams",
    "racing cars",
    "race cars",
    "sports car classifications",
    "car classifications",
    "companies based in",
    "companies listed on",
    "sports governing bodies",
    "motorsport organizations",
    "video games",
    "films",
    "television series",
    "disambiguation",
    "auto races in",
    "formula one grands prix",
    "annual sporting events in",
    "dirt biking",
)

# Keywords indicating a series is defunct/inactive
_DEFUNCT_CAT_KEYWORDS = (
    "defunct",
    "disestablished",
    "former ",
    "recurring sporting events disestablished",
    "abolished",
)


@dataclass
class CandidateRecord:
    """Full audit record for a single candidate motorsport series."""

    title: str
    article_slug: str
    sources: list[str]
    is_series_page: bool
    is_active: bool
    exclusion_reason: str | None
    langlink_count: int
    key_market_coverage: float
    total_days_window: int
    days_with_data: int
    coverage_ratio: float
    first_nonzero_date: str | None
    mean_daily_views: float
    median_daily_views: float
    mean_daily_views_365d: float
    median_daily_views_365d: float
    p10_daily_views: float
    p90_daily_views: float
    annualized_growth_pct: float
    offseason_floor_ratio: float
    monthly_cv: float
    stability_raw: float
    jan_activity_ratio: float
    viable: bool = False
    score_volume: float = 0.0
    score_growth: float = 0.0
    score_stability: float = 0.0
    score_geo_fit: float = 0.0
    weighted_score: float = 0.0


def _is_structural_skip(title: str) -> bool:
    if not title or ":" in title:
        return True
    if _META_PREFIX_RE.search(title):
        return True
    if _SEASON_RE.search(title):
        return True
    return False


def build_universe(client: WikimediaClient) -> tuple[dict[str, set[str]], set[str]]:
    """Step 1: Collect an unbiased master list of candidate motorsport series.

    Returns:
        (candidate_sources, defunct_titles)
        where candidate_sources maps raw Wikipedia title -> set of provenance sources.
    """
    candidate_sources: dict[str, set[str]] = {}

    def _add(title: str, source: str) -> None:
        if _is_structural_skip(title):
            return
        candidate_sources.setdefault(title, set()).add(source)

    # 1a. Crawl authoritative Wikipedia taxonomy categories
    for cat in TAXONOMY_CATEGORIES:
        pages = client.get_category_members(cat, cmtype="page", max_items=300)
        for p in pages:
            _add(p, f"Category:{cat}")

        # Eponymous main articles of series subcategories (e.g. Category:Formula One -> Formula One)
        subcats = client.get_category_members(cat, cmtype="subcat", max_items=150)
        for sc in subcats:
            sc_name = sc.removeprefix("Category:")
            if _SUBCAT_SKIP_RE.search(sc_name):
                continue
            _add(sc_name, f"Subcat:{cat}")

    # 1b. Cross-reference major governing bodies (FIA, FIM, IMSA, ACO, NASCAR)
    for page in GOVERNING_BODY_PAGES:
        links = client.get_page_links(page, max_links=400)
        for link in links:
            low = link.lower()
            if any(
                kw in low
                for kw in (
                    "championship",
                    "series",
                    "cup",
                    "formula",
                    "rally",
                    "motogp",
                    "grand prix",
                    "indycar",
                    "nascar",
                    "dakar",
                    "le mans",
                    "superbike",
                    "motocross",
                    "supercross",
                    "trophy",
                    "tour",
                    "challenge",
                )
            ):
                _add(link, f"GoverningBody:{page}")

    # 1c. Collect explicitly defunct series from Wikipedia defunct categories
    defunct_titles: set[str] = set()
    for dcat in DEFUNCT_CATEGORIES:
        for p in client.get_category_members(dcat, cmtype="page", max_items=500):
            defunct_titles.add(p)

    return candidate_sources, defunct_titles


def _classify_page(meta: dict[str, Any], defunct_titles: set[str]) -> tuple[bool, bool, str | None]:
    """Return (is_series_page, is_active, exclusion_reason)."""
    title = meta["title"]
    cats_lower = [c.lower() for c in meta.get("categories", [])]
    extract = (meta.get("extract") or "").strip()
    extract_lower = extract.lower()

    # Check if structurally excluded after redirect resolution
    if _is_structural_skip(title):
        return False, False, "structural_non_series_after_redirect"

    # Reject non-series entities (people, cars, venues, governing bodies, games)
    if any(any(nk in c for nk in _NON_SERIES_CAT_KEYWORDS) for c in cats_lower):
        # Allow if explicitly in a racing series / world championship category
        if not any("racing series" in c or "world championship" in c for c in cats_lower):
            return False, False, "non_series_entity"

    # Require at least one motorsport series/competition category
    has_series_cat = any(any(sk in c for sk in _SERIES_CAT_KEYWORDS) for c in cats_lower)
    if not has_series_cat:
        return False, False, "not_motorsport_series_category"

    # Reject single one-off races unless they are major multi-stage rally raids or series
    if any("defunct" in c or any(dk in c for dk in _DEFUNCT_CAT_KEYWORDS) for c in cats_lower):
        return True, False, "defunct_category"

    if title in defunct_titles:
        return True, False, "defunct_master_list"

    # Intro extract past-tense check ("X was a ... championship/series" without "is a")
    first_sentence = extract_lower.split(".")[0] if extract_lower else ""
    if (
        re.search(r"\bwas an?\b|\bwas the\b|\bwere a\b", first_sentence)
        and not re.search(r"\bis an?\b|\bis the\b|\bare a\b", first_sentence)
    ):
        return True, False, "defunct_past_tense_intro"

    return True, True, None


def _compute_timeseries_metrics(
    views_map: dict[dt.date, float],
    start: dt.date,
    end: dt.date,
) -> dict[str, Any]:
    """Compute data-quality, volume, growth, stability, and January-activity metrics."""
    total_days = (end - start).days + 1
    all_dates = [start + dt.timedelta(days=i) for i in range(total_days)]
    series = [views_map.get(d, 0.0) for d in all_dates]

    days_with_data = len(views_map)
    coverage_ratio = days_with_data / total_days if total_days > 0 else 0.0

    nonzero_dates = [d for d in all_dates if views_map.get(d, 0.0) > 0]
    first_nonzero = nonzero_dates[0].isoformat() if nonzero_dates else None

    mean_all = statistics.fmean(series) if series else 0.0
    median_all = statistics.median(series) if series else 0.0

    recent_365 = series[-365:] if len(series) >= 365 else series
    mean_365 = statistics.fmean(recent_365) if recent_365 else 0.0
    median_365 = statistics.median(recent_365) if recent_365 else 0.0

    sorted_365 = sorted(recent_365)
    n_r = len(sorted_365)
    p10 = sorted_365[max(0, int(0.10 * (n_r - 1)))] if n_r else 0.0
    p50 = sorted_365[max(0, int(0.50 * (n_r - 1)))] if n_r else 0.0
    p90 = sorted_365[max(0, int(0.90 * (n_r - 1)))] if n_r else 0.0

    # Monthly aggregation for robust growth (OLS on log1p monthly views) & CV
    monthly_totals: dict[tuple[int, int], float] = {}
    monthly_counts: dict[tuple[int, int], int] = {}
    for d, v in zip(all_dates, series):
        ym = (d.year, d.month)
        monthly_totals[ym] = monthly_totals.get(ym, 0.0) + v
        monthly_counts[ym] = monthly_counts.get(ym, 0) + 1

    # Keep only complete months (>= 28 days) to avoid partial-month distortion
    complete_months = [
        (ym, monthly_totals[ym] / monthly_counts[ym])
        for ym in sorted(monthly_totals)
        if monthly_counts[ym] >= 28
    ]

    # OLS slope on log1p(monthly mean daily views) -> annualized growth rate (%)
    annualized_growth_pct = 0.0
    if len(complete_months) >= 12:
        xs = list(range(len(complete_months)))
        ys = [math.log1p(val) for _, val in complete_months]
        x_mean = statistics.fmean(xs)
        y_mean = statistics.fmean(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 0:
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
            annualized_growth_pct = (math.exp(12.0 * slope) - 1.0) * 100.0

    # Stability: off-season floor ratio (P10/P50) + inverse monthly CV
    offseason_floor_ratio = (p10 / p50) if p50 > 0 else 0.0
    month_vals = [val for _, val in complete_months]
    if len(month_vals) >= 12 and statistics.fmean(month_vals) > 0:
        monthly_cv = statistics.pstdev(month_vals) / statistics.fmean(month_vals)
    else:
        monthly_cv = 10.0
    inv_cv = 1.0 / (1.0 + monthly_cv)
    stability_raw = 0.5 * offseason_floor_ratio + 0.5 * inv_cv

    # January activity ratio (diagnostic for Jan 2027 live verification)
    jan_vals = [val for (yr, mo), val in complete_months if mo == 1]
    jan_activity_ratio = (
        (statistics.fmean(jan_vals) / statistics.fmean(month_vals))
        if (jan_vals and month_vals and statistics.fmean(month_vals) > 0)
        else 0.0
    )

    return {
        "total_days_window": total_days,
        "days_with_data": days_with_data,
        "coverage_ratio": coverage_ratio,
        "first_nonzero_date": first_nonzero,
        "mean_daily_views": mean_all,
        "median_daily_views": median_all,
        "mean_daily_views_365d": mean_365,
        "median_daily_views_365d": median_365,
        "p10_daily_views": p10,
        "p90_daily_views": p90,
        "annualized_growth_pct": annualized_growth_pct,
        "offseason_floor_ratio": offseason_floor_ratio,
        "monthly_cv": monthly_cv,
        "stability_raw": stability_raw,
        "jan_activity_ratio": jan_activity_ratio,
    }


def _winsorized_minmax(values: list[float], low_q: float = 0.02, high_q: float = 0.98) -> list[float]:
    """Normalize values to [0, 1] with gentle winsorization to prevent outlier compression."""
    if not values:
        return []
    s = sorted(values)
    n = len(s)
    lo = s[max(0, int(low_q * (n - 1)))]
    hi = s[min(n - 1, int(high_q * (n - 1)))]
    if hi <= lo:
        return [0.5 for _ in values]
    return [max(0.0, min(1.0, (v - lo) / (hi - lo))) for v in values]


def filter_and_score(
    client: WikimediaClient,
    candidate_sources: dict[str, set[str]],
    defunct_titles: set[str],
    start: dt.date,
    end: dt.date,
    min_coverage: float = 0.95,
    min_median_daily_views: float = 200.0,
    weights: dict[str, float] = DEFAULT_WEIGHTS,
) -> list[CandidateRecord]:
    """Steps 2 & 3: Filter for commercial viability and compute weighted index scores."""
    raw_titles = sorted(candidate_sources.keys())
    print(f"[Step 1] Collected {len(raw_titles)} raw candidate titles. Fetching Wikipedia metadata...")
    metadata = client.get_pages_metadata(raw_titles, batch_size=20)
    print(f"[Step 1] Resolved to {len(metadata)} unique canonical English Wikipedia articles.")

    # Map canonical title -> combined provenance sources
    canonical_sources: dict[str, set[str]] = {}
    for raw_t, srcs in candidate_sources.items():
        # Match either exact canonical title or leave provenance fallback
        if raw_t in metadata:
            canonical_sources.setdefault(raw_t, set()).update(srcs)
    for canon_t in metadata:
        canonical_sources.setdefault(canon_t, {"ResolvedRedirect"})

    # Step 2a: Active status & series classification
    active_metas: list[dict[str, Any]] = []
    records: list[CandidateRecord] = []

    for canon_t, meta in sorted(metadata.items()):
        is_series, is_active, reason = _classify_page(meta, defunct_titles)
        langs = set(meta.get("langlinks", []))
        key_cov = sum(1 for k in KEY_MARKET_LANGS if k in langs) / len(KEY_MARKET_LANGS)

        if not (is_series and is_active):
            records.append(
                CandidateRecord(
                    title=canon_t,
                    article_slug=meta["article_slug"],
                    sources=sorted(canonical_sources.get(canon_t, set())),
                    is_series_page=is_series,
                    is_active=is_active,
                    exclusion_reason=reason,
                    langlink_count=meta["langlink_count"],
                    key_market_coverage=key_cov,
                    total_days_window=(end - start).days + 1,
                    days_with_data=0,
                    coverage_ratio=0.0,
                    first_nonzero_date=None,
                    mean_daily_views=0.0,
                    median_daily_views=0.0,
                    mean_daily_views_365d=0.0,
                    median_daily_views_365d=0.0,
                    p10_daily_views=0.0,
                    p90_daily_views=0.0,
                    annualized_growth_pct=0.0,
                    offseason_floor_ratio=0.0,
                    monthly_cv=0.0,
                    stability_raw=0.0,
                    jan_activity_ratio=0.0,
                    viable=False,
                )
            )
            continue
        active_metas.append(meta)

    print(
        f"[Step 2] {len(active_metas)} active motorsport series passed status filter. "
        f"Fetching daily pageviews ({start} to {end})..."
    )

    # Step 2b & 2c: Pageview history completeness & baseline scale cutoff
    for idx, meta in enumerate(active_metas, 1):
        canon_t = meta["title"]
        slug = meta["article_slug"]
        views_map = client.get_pageviews_daily(slug, start=start, end=end)
        ts = _compute_timeseries_metrics(views_map, start=start, end=end)

        langs = set(meta.get("langlinks", []))
        key_cov = sum(1 for k in KEY_MARKET_LANGS if k in langs) / len(KEY_MARKET_LANGS)

        exclusion_reason: str | None = None
        viable = True
        if ts["coverage_ratio"] < min_coverage:
            viable = False
            exclusion_reason = f"insufficient_history (<{min_coverage:.0%}_coverage)"
        elif ts["median_daily_views_365d"] < min_median_daily_views:
            viable = False
            exclusion_reason = f"below_scale_cutoff (<{min_median_daily_views:.0f}_median_daily_views)"

        records.append(
            CandidateRecord(
                title=canon_t,
                article_slug=slug,
                sources=sorted(canonical_sources.get(canon_t, set())),
                is_series_page=True,
                is_active=True,
                exclusion_reason=exclusion_reason,
                langlink_count=meta["langlink_count"],
                key_market_coverage=key_cov,
                viable=viable,
                **ts,
            )
        )
        if idx % 25 == 0 or idx == len(active_metas):
            print(f"  ... fetched pageviews for {idx}/{len(active_metas)} active series")

    # Step 3: Weighted Index Scoring across all commercially viable series
    viable_recs = [r for r in records if r.viable]
    print(f"[Step 3] {len(viable_recs)} series passed commercial viability filters. Computing weighted index...")

    if viable_recs:
        vol_raw = [math.log1p(r.mean_daily_views_365d) for r in viable_recs]
        gro_raw = [r.annualized_growth_pct for r in viable_recs]
        stb_raw = [r.stability_raw for r in viable_recs]
        ll_norm = _winsorized_minmax([math.log1p(r.langlink_count) for r in viable_recs])
        geo_raw = [0.6 * ln + 0.4 * r.key_market_coverage for ln, r in zip(ll_norm, viable_recs)]

        vol_n = _winsorized_minmax(vol_raw)
        gro_n = _winsorized_minmax(gro_raw)
        stb_n = _winsorized_minmax(stb_raw)
        geo_n = _winsorized_minmax(geo_raw)

        for r, vn, gn, sn, fn in zip(viable_recs, vol_n, gro_n, stb_n, geo_n):
            r.score_volume = round(vn, 4)
            r.score_growth = round(gn, 4)
            r.score_stability = round(sn, 4)
            r.score_geo_fit = round(fn, 4)
            r.weighted_score = round(
                weights["volume"] * vn
                + weights["growth"] * gn
                + weights["stability"] * sn
                + weights["geo_fit"] * fn,
                4,
            )

    return records


def select_viable_series(records: list[CandidateRecord]) -> list[CandidateRecord]:
    """Return all commercially viable series ranked by weighted_score descending."""
    return sorted([r for r in records if r.viable], key=lambda r: r.weighted_score, reverse=True)


def save_outputs(
    records: list[CandidateRecord],
    selected: list[CandidateRecord],
    topics_yaml_path: Path,
    results_dir: Path,
    start: dt.date,
    end: dt.date,
    min_coverage: float,
    min_median_daily_views: float,
    weights: dict[str, float],
) -> None:
    """Persist config/topics.yaml, parquet audit tables, JSON summary, and Markdown report."""
    results_dir.mkdir(parents=True, exist_ok=True)
    topics_yaml_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Write config/topics.yaml as a flat list of canonical Wikipedia series slugs (1 series = 1 page)
    yaml_payload: list[str] = [r.article_slug for r in selected]
    header_comment = (
        "# Auto-generated by scripts/select_topics.py following strategies/DATA_FETCHING_STRATEGY.md\n"
        f"# Evaluation window: {start.isoformat()} to {end.isoformat()} | "
        f"Cutoff: median_daily_views_365d >= {min_median_daily_views:.0f}, coverage >= {min_coverage:.0%}\n"
        f"# Weighted Index: {weights}\n"
        "# One canonical English Wikipedia page per selected motorsport series (no subtopics).\n"
        "# Full scientific audit trail: results/topic_selection/SELECTION_REPORT.md\n\n"
    )
    topics_yaml_path.write_text(
        header_comment + yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 2. Write Polars parquet tables for full reproducibility
    df_all = pl.DataFrame(
        [
            {
                **{k: v for k, v in asdict(r).items() if k != "sources"},
                "sources": "; ".join(r.sources),
            }
            for r in records
        ],
        infer_schema_length=None,
    )
    df_all.write_parquet(results_dir / "universe_raw.parquet")

    df_viable = df_all.filter(pl.col("viable")).sort("weighted_score", descending=True)
    df_viable.write_parquet(results_dir / "candidates_scored.parquet")

    # 3. Write machine-readable JSON audit summary
    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "filters": {
            "min_coverage": min_coverage,
            "min_median_daily_views_365d": min_median_daily_views,
        },
        "weights": weights,
        "counts": {
            "universe_canonical": len(records),
            "active_series": sum(1 for r in records if r.is_series_page and r.is_active),
            "commercially_viable": sum(1 for r in records if r.viable),
            "selected_series": len(selected),
        },
        "selected_series": [asdict(r) for r in selected],
    }
    (results_dir / "selection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 4. Write human-readable Markdown scientific report
    _write_markdown_report(
        records=records,
        selected=selected,
        report_path=results_dir / "SELECTION_REPORT.md",
        start=start,
        end=end,
        min_coverage=min_coverage,
        min_median_daily_views=min_median_daily_views,
        weights=weights,
    )


def _write_markdown_report(
    records: list[CandidateRecord],
    selected: list[CandidateRecord],
    report_path: Path,
    start: dt.date,
    end: dt.date,
    min_coverage: float,
    min_median_daily_views: float,
    weights: dict[str, float],
) -> None:
    active_recs = [r for r in records if r.is_series_page and r.is_active]
    viable_recs = sorted([r for r in records if r.viable], key=lambda r: r.weighted_score, reverse=True)
    active_medians = sorted(r.median_daily_views_365d for r in active_recs)
    p50_active = active_medians[len(active_medians) // 2] if active_medians else 0.0
    p75_active = active_medians[int(0.75 * (len(active_medians) - 1))] if active_medians else 0.0

    lines: list[str] = [
        "# Motorsport Topic Selection Report",
        "",
        f"**Evaluation Window:** `{start.isoformat()}` to `{end.isoformat()}`  ",
        "**Data Source:** English Wikipedia MediaWiki API + Wikimedia Pageviews REST API (`all-access`, `agent=user`)",
        "",
        "## 1. Objective Universe & Filtering Funnel",
        "",
        "| Stage | Count | Description |",
        "| :--- | ---: | :--- |",
        f"| Canonical Wikipedia Candidates (Step 1) | {len(records)} | Collected from {len(TAXONOMY_CATEGORIES)} motorsport categories & {len(GOVERNING_BODY_PAGES)} governing-body references |",
        f"| Active Motorsport Series (Step 2a) | {len(active_recs)} | Excluded non-series entities, season pages, and defunct series |",
        f"| Commercially Viable Series (Step 2b–2c) | {len(viable_recs)} | Coverage ≥ {min_coverage:.0%} and 365d median daily views ≥ {min_median_daily_views:.0f} (all included in `config/topics.yaml`) |",
        "",
        "### Baseline Scale Cutoff Justification",
        "",
        f"- Across all **{len(active_recs)}** active motorsport series, the median series receives only **{p50_active:.1f}** daily views (75th percentile: **{p75_active:.1f}** daily views).",
        f"- Setting a hard cutoff at **`median_daily_views_365d >= {min_median_daily_views:.0f}`** (~{int(min_median_daily_views * 365):,} organic reader sessions/year) serves two scientific and business purposes:",
        "  1. **Editorial Viability:** Eliminates micro-series whose organic readership cannot sustain dedicated journalist coverage.",
        f"  2. **Signal-to-Noise Ratio for Forecasting:** At $N \\ge {int(min_median_daily_views)}$ daily views, baseline Poisson count noise ($1/\\sqrt{{N}} \\le {100/math.sqrt(min_median_daily_views):.1f}\\%$) is low enough for daily time-series models (ARIMA/ETS/MSTL/NHITS) to separate true seasonality and race-weekend effects from random daily count noise.",
        "",
        "## 2. Weighted Index Specification & Selected Series (Step 3)",
        "",
        f"$$\\text{{Score}} = {weights['volume']}(\\text{{Volume}}) + {weights['growth']}(\\text{{Growth Rate}}) + {weights['stability']}(\\text{{Stability}}) + {weights['geo_fit']}(\\text{{Geographic Fit}})$$",
        "",
        "- **Volume:** Winsorized min-max normalized `log1p(mean_daily_views_365d)`.",
        "- **Growth Rate:** Winsorized min-max normalized annualized growth (%) from OLS regression on `log1p(monthly_mean_daily_views)` over the full history.",
        "- **Stability / Seasonality:** Equal blend of off-season floor ratio (`P10 / P50`) and inverse monthly coefficient of variation (`1 / (1 + CV)`).",
        f"- **Geographic Fit:** 60% normalized `log1p(langlink_count)` + 40% coverage across 8 core international/European motorsport markets (`{', '.join(KEY_MARKET_LANGS)}`).",
        "",
        f"### All {len(selected)} Commercially Viable Series (Exported to `config/topics.yaml`)",
        "",
        "| Rank | Wikipedia Slug | Series | Mean/d (365d) | Med/d (365d) | Growth (%/yr) | Off-Season P10/P50 | Langs | Jan Ratio | Score |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for idx, r in enumerate(selected, 1):
        lines.append(
            f"| {idx} | `{r.article_slug}` | {r.title} | {r.mean_daily_views_365d:,.0f} | {r.median_daily_views_365d:,.0f} | "
            f"{r.annualized_growth_pct:+.1f}% | {r.offseason_floor_ratio:.2f} | {r.langlink_count} | "
            f"{r.jan_activity_ratio:.2f}x | **{r.weighted_score:.3f}** |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
