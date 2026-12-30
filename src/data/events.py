"""Validate racing schedules and build `events_calendar.parquet` + `series_static.parquet`.

CLI usage:
    python -m src.data.events --validate   # QA audit on race_schedules.csv + overrides
    python -m src.data.events              # Validate and build both Parquet files
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import re
import statistics
from pathlib import Path
from typing import Any

import holidays
import polars as pl
import yaml

from src.schemas import validate_events_calendar, validate_series_static

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOPICS_PATH = ROOT / "config" / "topics.yaml"
DEFAULT_META_PATH = ROOT / "config" / "series_metadata.yaml"
DEFAULT_SCHEDULES_PATH = ROOT / "data" / "raw" / "race_schedules.csv"
DEFAULT_OVERRIDES_PATH = ROOT / "config" / "schedule_overrides.yaml"
DEFAULT_MEDIA_PATH = ROOT / "config" / "media_events.yaml"
DEFAULT_CANDIDATES_PATH = ROOT / "results" / "topic_selection" / "candidates_scored.parquet"
DEFAULT_EVENTS_OUT = ROOT / "data" / "processed" / "events_calendar.parquet"
DEFAULT_STATIC_OUT = ROOT / "data" / "processed" / "series_static.parquet"

CALENDAR_START = dt.date(2022, 1, 1)
CALENDAR_END = dt.date(2027, 2, 28)

AMERICAS_COUNTRIES = {
    "united states", "usa", "u.s.", "u.s.a.", "canada", "mexico", "brazil",
    "argentina", "chile", "colombia", "peru", "uruguay", "paraguay", "ecuador",
}
ASIA_OCEANIA_COUNTRIES = {
    "japan", "australia", "new zealand", "china", "singapore", "malaysia",
    "thailand", "indonesia", "india", "south korea", "korea", "vietnam",
    "macau", "taiwan", "philippines", "kazakhstan",
    # Australian states/territories appearing in Wikipedia Supercars tables
    "new south wales", "victoria", "queensland", "tasmania",
    "northern territory", "south australia", "western australia",
    # Japanese prefectures appearing in Wikipedia Super GT / Super Formula tables
    "prefecture", "shizuoka", "mie", "okayama", "miyagi", "tochigi", "ōita", "oita",
}
EUROPE_AFRICA_ME_COUNTRIES = {
    "united kingdom", "uk", "great britain", "england", "scotland", "wales",
    "germany", "france", "italy", "spain", "portugal", "belgium",
    "netherlands", "austria", "switzerland", "monaco", "hungary",
    "czech republic", "czechia", "poland", "sweden", "finland", "norway",
    "denmark", "estonia", "latvia", "croatia", "greece", "turkey",
    "azerbaijan", "bahrain", "saudi arabia", "qatar", "united arab emirates",
    "uae", "abu dhabi", "south africa", "kenya", "morocco", "san marino",
    # Regional flag labels appearing in Wikipedia MotoGP / WSBK / WRC tables
    "aragon", "catalonia", "emilia-romagna", "valencian community", "europe",
}


def _matches_any_token(text: str, tokens: set[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", text) for tok in tokens)


def country_to_utc_bucket(country: str, default_market: str = "") -> int:
    """Map host country to UTC bucket: -1 Americas, 0 Europe/Africa/ME, +1 Asia/Oceania."""
    c = country.strip().lower()
    if c:
        if _matches_any_token(c, AMERICAS_COUNTRIES):
            return -1
        # Check Asia/Oceania before Europe so 'New South Wales' maps to Australia (+1), not Wales (0)
        if _matches_any_token(c, ASIA_OCEANIA_COUNTRIES):
            return 1
        if _matches_any_token(c, EUROPE_AFRICA_ME_COUNTRIES):
            return 0
    m = default_market.upper()
    if m == "US":
        return -1
    if m in ("JP", "AU"):
        return 1
    return 0


def load_merged_schedules(
    schedules_path: Path = DEFAULT_SCHEDULES_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> list[dict[str, Any]]:
    """Load `race_schedules.csv` and apply `config/schedule_overrides.yaml`."""
    rows: list[dict[str, Any]] = []
    if schedules_path.exists():
        with schedules_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(
                    {
                        "unique_id": row["unique_id"].strip(),
                        "season": int(row["season"]),
                        "round": int(row["round"]),
                        "event_name": row["event_name"].strip(),
                        "start_date": dt.date.fromisoformat(row["start_date"].strip()),
                        "race_date": dt.date.fromisoformat(row["race_date"].strip()),
                        "country": row["country"].strip(),
                        "is_flagship": int(row["is_flagship"]),
                        "source": row["source"].strip(),
                    }
                )

    if overrides_path.exists():
        ovr = yaml.safe_load(overrides_path.read_text(encoding="utf-8")) or {}
        replace_pairs = {
            (str(item["unique_id"]), int(item["season"]))
            for item in (ovr.get("replace_seasons") or [])
        }
        if replace_pairs:
            rows = [r for r in rows if (r["unique_id"], r["season"]) not in replace_pairs]

        remove_triples = {
            (str(item["unique_id"]), int(item["season"]), dt.date.fromisoformat(str(item["race_date"])))
            for item in (ovr.get("remove") or [])
        }
        if remove_triples:
            rows = [r for r in rows if (r["unique_id"], r["season"], r["race_date"]) not in remove_triples]

        for item in (ovr.get("add") or []):
            rows.append(
                {
                    "unique_id": str(item["unique_id"]).strip(),
                    "season": int(item["season"]),
                    "round": int(item["round"]),
                    "event_name": str(item["event_name"]).strip(),
                    "start_date": dt.date.fromisoformat(str(item["start_date"])),
                    "race_date": dt.date.fromisoformat(str(item["race_date"])),
                    "country": str(item.get("country", "")).strip(),
                    "is_flagship": int(item.get("is_flagship", 0)),
                    "source": str(item.get("source", "override")),
                }
            )

    # Deduplicate by (unique_id, season, race_date) and re-number rounds per (unique_id, season)
    by_series_season: dict[tuple[str, int], dict[dt.date, dict[str, Any]]] = {}
    for r in rows:
        key = (r["unique_id"], r["season"])
        bucket = by_series_season.setdefault(key, {})
        rd = r["race_date"]
        if rd not in bucket:
            bucket[rd] = r
        else:
            if r["start_date"] < bucket[rd]["start_date"]:
                bucket[rd]["start_date"] = r["start_date"]
            if r["is_flagship"]:
                bucket[rd]["is_flagship"] = 1
            if r["source"] == "override":
                bucket[rd] = r

    merged: list[dict[str, Any]] = []
    for (_uid, _season), date_map in sorted(by_series_season.items()):
        ordered = sorted(date_map.values(), key=lambda x: x["race_date"])
        for idx, ev in enumerate(ordered, start=1):
            ev["round"] = idx
            merged.append(ev)

    return merged


def validate_schedules(
    topics_path: Path = DEFAULT_TOPICS_PATH,
    schedules_path: Path = DEFAULT_SCHEDULES_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> list[str]:
    """Run automated QA checks on merged racing schedules. Returns list of warnings."""
    topics: list[str] = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    events = load_merged_schedules(schedules_path, overrides_path)

    warnings: list[str] = []
    by_ss: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for ev in events:
        by_ss.setdefault((ev["unique_id"], ev["season"]), []).append(ev)

    # 1. Coverage for 2022-2026
    min_rounds_expected = {
        "FIA_World_Endurance_Championship": 5,
        "Super_Formula_Championship": 5,
        "Super_GT": 6,
    }
    for uid in topics:
        for year in range(2022, 2027):
            evs = by_ss.get((uid, year), [])
            min_r = min_rounds_expected.get(uid, 6)
            if len(evs) == 0:
                warnings.append(f"[MISSING] {uid} season {year}: 0 rounds")
            elif len(evs) < min_r:
                warnings.append(f"[LOW]     {uid} season {year}: only {len(evs)} rounds (expected >= {min_r})")

            # Check monotonic dates and valid start_date <= race_date
            prev_d: dt.date | None = None
            for ev in evs:
                if ev["start_date"] > ev["race_date"]:
                    warnings.append(
                        f"[DATES]   {uid} {year} R{ev['round']}: start_date {ev['start_date']} > race_date {ev['race_date']}"
                    )
                if prev_d is not None and ev["race_date"] < prev_d:
                    warnings.append(
                        f"[ORDER]   {uid} {year} R{ev['round']}: non-monotonic date {ev['race_date']} < {prev_d}"
                    )
                prev_d = ev["race_date"]

    # 2. Check January 2027 flagship/active series
    jan2027_start = dt.date(2027, 1, 1)
    jan2027_end = dt.date(2027, 1, 31)
    jan2027_events = [
        ev for ev in events if jan2027_start <= ev["race_date"] <= jan2027_end
    ]
    jan2027_series = {ev["unique_id"] for ev in jan2027_events}
    for expected_jan in ("Formula_E", "World_Rally_Championship", "IMSA_SportsCar_Championship"):
        if expected_jan not in jan2027_series:
            warnings.append(f"[JAN2027] Missing expected January 2027 event for {expected_jan}")

    print(f"Loaded {len(events):,} merged schedule events across {len({e['unique_id'] for e in events})} series.")
    print(f"January 2027 events found ({len(jan2027_events)}):")
    for ev in sorted(jan2027_events, key=lambda x: x["race_date"]):
        print(f"  - {ev['race_date']} | {ev['unique_id']:30s} | {ev['event_name']} ({ev['country']})")

    if warnings:
        print(f"\nQA Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  {w}")
    else:
        print("\nQA Passed: 0 warnings!")

    return warnings


def build_series_static(
    topics_path: Path = DEFAULT_TOPICS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    candidates_path: Path = DEFAULT_CANDIDATES_PATH,
    output_path: Path = DEFAULT_STATIC_OUT,
) -> pl.DataFrame:
    topics: list[str] = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    meta_cfg: dict[str, dict[str, Any]] = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["series"]

    cand_df = pl.read_parquet(candidates_path)
    cand_map: dict[str, tuple[int, float]] = {}
    for row in cand_df.select(["article_slug", "langlink_count", "key_market_coverage"]).iter_rows(named=True):
        cand_map[str(row["article_slug"])] = (
            int(row["langlink_count"]),
            float(row["key_market_coverage"]),
        )

    rows: list[dict[str, Any]] = []
    for uid in topics:
        m = meta_cfg[uid]
        ll_count, market_cov = cand_map.get(uid, (0, 0.0))
        rows.append(
            {
                "unique_id": uid,
                "discipline": str(m["discipline"]),
                "primary_market": str(m["primary_market"]),
                "holiday_countries": ",".join(str(c) for c in m["holiday_countries"]),
                "is_feeder_series": int(m["is_feeder_series"]),
                "parent_series": str(m.get("parent_series", "")),
                "langlink_count": ll_count,
                "core_market_coverage": market_cov,
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "unique_id": pl.String,
            "discipline": pl.String,
            "primary_market": pl.String,
            "holiday_countries": pl.String,
            "is_feeder_series": pl.Int8,
            "parent_series": pl.String,
            "langlink_count": pl.Int16,
            "core_market_coverage": pl.Float32,
        },
    ).sort("unique_id")

    validate_series_static(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return df


def _build_holiday_sets(meta_cfg: dict[str, dict[str, Any]], years: list[int]) -> dict[str, set[dt.date]]:
    country_cache: dict[str, set[dt.date]] = {}
    out: dict[str, set[dt.date]] = {}
    for uid, m in meta_cfg.items():
        h_dates: set[dt.date] = set()
        for cc in m["holiday_countries"]:
            if cc not in country_cache:
                cal = holidays.country_holidays(cc, years=years)
                country_cache[cc] = set(cal.keys())
            h_dates |= country_cache[cc]
        out[uid] = h_dates
    return out


def build_events_calendar(
    start: dt.date = CALENDAR_START,
    end: dt.date = CALENDAR_END,
    topics_path: Path = DEFAULT_TOPICS_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    schedules_path: Path = DEFAULT_SCHEDULES_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
    media_path: Path = DEFAULT_MEDIA_PATH,
    output_path: Path = DEFAULT_EVENTS_OUT,
) -> pl.DataFrame:
    topics: list[str] = yaml.safe_load(topics_path.read_text(encoding="utf-8"))
    meta_cfg: dict[str, dict[str, Any]] = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["series"]
    events = load_merged_schedules(schedules_path, overrides_path)

    # Pre-season & media events
    media_days: dict[str, set[dt.date]] = {uid: set() for uid in topics}
    if media_path.exists():
        media_cfg = yaml.safe_load(media_path.read_text(encoding="utf-8")) or {}
        for item in (media_cfg.get("media_and_preseason_events") or []):
            uid = str(item["unique_id"])
            if uid not in media_days:
                continue
            d0 = dt.date.fromisoformat(str(item["start_date"]))
            d1 = dt.date.fromisoformat(str(item["end_date"]))
            cur = d0
            while cur <= d1:
                media_days[uid].add(cur)
                cur += dt.timedelta(days=1)

    years = list(range(start.year, end.year + 1))
    holiday_sets = _build_holiday_sets(meta_cfg, years)

    n_days = (end - start).days + 1
    all_dates = [start + dt.timedelta(days=i) for i in range(n_days)]
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    # Group events by unique_id
    events_by_series: dict[str, list[dict[str, Any]]] = {uid: [] for uid in topics}
    for ev in events:
        if ev["unique_id"] in events_by_series:
            events_by_series[ev["unique_id"]].append(ev)

    # First pass: compute per-series daily arrays (so we can look up parent series weekends in pass 2)
    series_arrays: dict[str, dict[str, list[Any]]] = {}

    for uid in topics:
        m = meta_cfg[uid]
        lead_days = int(m.get("weekend_lead_days", 2))
        discipline = str(m["discipline"])
        primary_market = str(m["primary_market"])
        s_events = sorted(events_by_series[uid], key=lambda x: x["race_date"])

        is_race_day = [0] * n_days
        is_race_weekend = [0] * n_days
        event_duration = [0] * n_days
        is_flagship = [0] * n_days
        is_opener = [0] * n_days
        is_finale = [0] * n_days
        is_consec = [0] * n_days
        utc_bucket = [0] * n_days
        is_in_season = [0] * n_days
        season_progress = [0.0] * n_days

        # Group by season to compute opener/finale/season_progress/summer breaks
        by_season: dict[int, list[dict[str, Any]]] = {}
        for ev in s_events:
            by_season.setdefault(ev["season"], []).append(ev)

        all_race_dates: list[dt.date] = []
        post_race_buckets: list[tuple[dt.date, int]] = []

        for _season, sev_list in sorted(by_season.items()):
            sev_list.sort(key=lambda x: x["race_date"])
            if not sev_list:
                continue

            # Group consecutive-day double-headers (<=2 days apart) into a single logical race meeting
            meetings: list[list[dict[str, Any]]] = []
            for ev in sev_list:
                if not meetings or (ev["race_date"] - meetings[-1][-1]["race_date"]).days > 2:
                    meetings.append([ev])
                else:
                    meetings[-1].append(ev)

            total_meetings = len(meetings)
            # Precompute meeting spans: (w_start, w_end, first_race_date, last_race_date)
            meeting_spans: list[tuple[dt.date, dt.date, dt.date, dt.date]] = []

            for idx_m, m_evs in enumerate(meetings):
                first_r: dt.date = m_evs[0]["race_date"]
                last_r: dt.date = m_evs[-1]["race_date"]
                first_s: dt.date = min(ev["start_date"] for ev in m_evs)
                w_start = min(first_s, first_r - dt.timedelta(days=lead_days))
                w_end = last_r
                meeting_spans.append((w_start, w_end, first_r, last_r))

                # Determine race days and duration
                span_days = (last_r - first_s).days + 1
                if discipline == "rally" and first_s < last_r:
                    cur = first_s
                    while cur <= last_r:
                        if cur in date_to_idx:
                            is_race_day[date_to_idx[cur]] = 1
                        all_race_dates.append(cur)
                        cur += dt.timedelta(days=1)
                    dur = min(4, max(1, span_days))
                else:
                    for ev in m_evs:
                        r_date: dt.date = ev["race_date"]
                        if r_date in date_to_idx:
                            is_race_day[date_to_idx[r_date]] = 1
                        all_race_dates.append(r_date)
                    if len(m_evs) > 1:
                        dur = min(4, max(len(m_evs), span_days))
                    else:
                        dur = min(4, max(1, span_days)) if span_days > 1 else 1

                # Consecutive race week check: back-to-back race weeks (3..9 days from previous meeting),
                # never triggered by consecutive days within the same double-header meeting.
                consec_flag = 0
                if idx_m > 0:
                    gap_days = (first_r - meetings[idx_m - 1][-1]["race_date"]).days
                    if 3 <= gap_days <= 9:
                        consec_flag = 1

                bucket_val = country_to_utc_bucket(m_evs[-1]["country"], primary_market)
                opener_flag = 1 if idx_m == 0 else 0
                finale_flag = 1 if idx_m == total_meetings - 1 else 0
                flagship_flag = 1 if any(int(ev["is_flagship"]) for ev in m_evs) else 0

                cur = w_start
                while cur <= w_end:
                    if cur in date_to_idx:
                        di = date_to_idx[cur]
                        is_race_weekend[di] = 1
                        event_duration[di] = max(event_duration[di], dur)
                        is_flagship[di] = max(is_flagship[di], flagship_flag)
                        is_opener[di] = max(is_opener[di], opener_flag)
                        is_finale[di] = max(is_finale[di], finale_flag)
                        is_consec[di] = max(is_consec[di], consec_flag)
                        utc_bucket[di] = bucket_val
                    cur += dt.timedelta(days=1)

                # Propagate host timezone bucket onto the post-race day (e.g. Monday UTC spillover for Americas)
                post_race_buckets.append((w_end + dt.timedelta(days=1), bucket_val))

            # In-season and season_progress (series-adaptive mid-season break threshold)
            inter_gaps = [
                (meeting_spans[i][2] - meeting_spans[i - 1][3]).days
                for i in range(1, total_meetings)
            ]
            if inter_gaps:
                med_gap = statistics.median(inter_gaps)
                break_threshold = max(27, int(round(1.75 * med_gap)))
            else:
                break_threshold = 27

            season_start = meeting_spans[0][0]
            season_end = meeting_spans[-1][1]
            cur = max(start, season_start)
            stop = min(end, season_end)
            m_ptr = 0
            while cur <= stop:
                while m_ptr + 1 < total_meetings and cur >= meeting_spans[m_ptr + 1][0]:
                    m_ptr += 1
                di = date_to_idx[cur]
                in_break = False
                if m_ptr + 1 < total_meetings:
                    prev_last_race = meeting_spans[m_ptr][3]
                    next_start = meeting_spans[m_ptr + 1][0]
                    next_first_race = meeting_spans[m_ptr + 1][2]
                    if (next_first_race - prev_last_race).days > break_threshold and prev_last_race < cur < next_start:
                        in_break = True
                if not in_break:
                    is_in_season[di] = 1
                    season_progress[di] = float(m_ptr + 1) / float(total_meetings)
                cur += dt.timedelta(days=1)

        # Apply host UTC shift bucket on post-race days (without overwriting an active race weekend)
        for post_d, bucket_val in post_race_buckets:
            if post_d in date_to_idx:
                di = date_to_idx[post_d]
                if is_race_weekend[di] == 0:
                    utc_bucket[di] = bucket_val

        # Compute days_to_next_event, days_since_last_event, is_post_race_day
        sorted_rd = sorted(set(all_race_dates))
        days_to_next = [30] * n_days
        days_since_last = [30] * n_days
        is_post_race = [0] * n_days

        if sorted_rd:
            ptr = 0
            n_rd = len(sorted_rd)
            for di, d in enumerate(all_dates):
                while ptr < n_rd and sorted_rd[ptr] < d:
                    ptr += 1
                if ptr < n_rd and sorted_rd[ptr] == d:
                    days_to_next[di] = 0
                    days_since_last[di] = 0
                else:
                    if ptr < n_rd:
                        days_to_next[di] = min(30, (sorted_rd[ptr] - d).days)
                    if ptr > 0:
                        diff_prev = (d - sorted_rd[ptr - 1]).days
                        days_since_last[di] = min(30, diff_prev)
                        if diff_prev == 1:
                            is_post_race[di] = 1

        series_arrays[uid] = {
            "is_race_day": is_race_day,
            "is_race_weekend": is_race_weekend,
            "is_post_race_day": is_post_race,
            "days_to_next_event": days_to_next,
            "days_since_last_event": days_since_last,
            "event_duration_days": event_duration,
            "is_flagship_event": is_flagship,
            "is_season_opener": is_opener,
            "is_season_finale": is_finale,
            "season_progress": season_progress,
            "is_in_season": is_in_season,
            "is_consecutive_race_week": is_consec,
            "event_utc_shift_bucket": utc_bucket,
        }

    # Precompute general calendar features once
    dow_sin = [math.sin(2.0 * math.pi * d.weekday() / 7.0) for d in all_dates]
    dow_cos = [math.cos(2.0 * math.pi * d.weekday() / 7.0) for d in all_dates]
    doy_sin = [math.sin(2.0 * math.pi * d.timetuple().tm_yday / 365.25) for d in all_dates]
    doy_cos = [math.cos(2.0 * math.pi * d.timetuple().tm_yday / 365.25) for d in all_dates]
    is_weekend = [1 if d.weekday() >= 5 else 0 for d in all_dates]

    # Pass 2: assemble DataFrame with parent-series weekend, pre-season/media, and holidays
    dfs: list[pl.DataFrame] = []
    for uid in sorted(topics):
        arr = series_arrays[uid]
        parent = str(meta_cfg[uid].get("parent_series", ""))
        parent_wknd = series_arrays[parent]["is_race_weekend"] if parent and parent in series_arrays else [0] * n_days
        m_days = media_days[uid]
        h_days = holiday_sets[uid]

        df_s = pl.DataFrame(
            {
                "unique_id": [uid] * n_days,
                "ds": all_dates,
                "is_race_day": arr["is_race_day"],
                "is_race_weekend": arr["is_race_weekend"],
                "is_post_race_day": arr["is_post_race_day"],
                "days_to_next_event": arr["days_to_next_event"],
                "days_since_last_event": arr["days_since_last_event"],
                "event_duration_days": arr["event_duration_days"],
                "is_flagship_event": arr["is_flagship_event"],
                "is_season_opener": arr["is_season_opener"],
                "is_season_finale": arr["is_season_finale"],
                "season_progress": arr["season_progress"],
                "is_in_season": arr["is_in_season"],
                "is_consecutive_race_week": arr["is_consecutive_race_week"],
                "is_preseason_or_launch": [1 if d in m_days else 0 for d in all_dates],
                "is_parent_series_weekend": parent_wknd,
                "event_utc_shift_bucket": arr["event_utc_shift_bucket"],
                "dow_sin": dow_sin,
                "dow_cos": dow_cos,
                "doy_sin": doy_sin,
                "doy_cos": doy_cos,
                "is_weekend": is_weekend,
                "is_market_holiday": [1 if d in h_days else 0 for d in all_dates],
            },
            schema={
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
            },
        )
        dfs.append(df_s)

    df = pl.concat(dfs).sort(["unique_id", "ds"])
    validate_events_calendar(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate schedules and build events_calendar + series_static Parquets.")
    parser.add_argument("--validate", action="store_true", help="Only run schedule QA validation.")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=CALENDAR_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=CALENDAR_END)
    args = parser.parse_args()

    validate_schedules()
    if args.validate:
        return

    static_df = build_series_static()
    print(f"\nSaved series_static.parquet: {static_df.height} rows -> {DEFAULT_STATIC_OUT}")

    events_df = build_events_calendar(start=args.start, end=args.end)
    print(f"Saved events_calendar.parquet: {events_df.height:,} rows ({events_df['unique_id'].n_unique()} series) -> {DEFAULT_EVENTS_OUT}")


if __name__ == "__main__":
    main()
