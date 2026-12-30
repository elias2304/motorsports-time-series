"""Semi-automated 2022-2027 motorsport racing schedule fetcher.

Pulls structured season pages from English Wikipedia via WikimediaClient (cached under
`data/raw/cache/season_pages/`) and cross-checks Formula One via the open Jolpica-F1 API.
Outputs a normalized, human-auditable CSV at `data/raw/race_schedules.csv`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
from pathlib import Path
from typing import Any

import yaml
from bs4 import BeautifulSoup, Tag

from src.data.wikimedia_client import WikimediaClient

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_META_PATH = ROOT / "config" / "series_metadata.yaml"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "raw" / "race_schedules.csv"
JOLPICA_F1_URL = "https://api.jolpi.ca/ergast/f1/{year}.json"

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
MONTH_RE = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))

CSV_COLUMNS = [
    "unique_id",
    "season",
    "round",
    "event_name",
    "start_date",
    "race_date",
    "country",
    "is_flagship",
    "source",
]


def _clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", "", text)  # strip Wikipedia footnotes [1], [a]
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_flag_country(cell: Tag | None) -> str:
    if cell is None:
        return ""
    for span in cell.find_all("span", class_=re.compile(r"flagicon")):
        a = span.find("a", title=True)
        if a and a.get("title"):
            return str(a["title"]).strip()
        img = span.find("img", alt=True)
        if img and img.get("alt"):
            return str(img["alt"]).strip()
    for img in cell.find_all("img", alt=True):
        src = str(img.get("src", ""))
        if "Flag_of_" in src and img.get("alt"):
            return str(img["alt"]).strip()
    return ""


def _expand_table(table: Tag) -> list[list[tuple[str, Tag | None]]]:
    """Expand an HTML table resolving rowspan and colspan into a rectangular grid."""
    grid: list[list[tuple[str, Tag | None]]] = []
    spans: dict[tuple[int, int], tuple[str, Tag | None]] = {}

    rows = table.find_all("tr")
    for r_idx, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"], recursive=False)
        row_out: list[tuple[str, Tag | None]] = []
        c_idx = 0
        for cell in cells:
            while (r_idx, c_idx) in spans:
                row_out.append(spans.pop((r_idx, c_idx)))
                c_idx += 1
            text = _clean_text(cell.get_text(" ", strip=True))
            try:
                rowspan = max(1, int(cell.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1
            try:
                colspan = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1
            # Guard against huge bogus rowspan values
            rowspan = min(rowspan, 50)
            colspan = min(colspan, 20)
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr == 0:
                        row_out.append((text, cell))
                    else:
                        spans[(r_idx + dr, c_idx + dc)] = (text, cell)
            c_idx += colspan
        while (r_idx, c_idx) in spans:
            row_out.append(spans.pop((r_idx, c_idx)))
            c_idx += 1
        if row_out:
            grid.append(row_out)
    return grid


def _preceding_heading(table: Tag) -> str:
    prev = table.find_previous(["h2", "h3", "h4"])
    if prev is None:
        return ""
    return _clean_text(prev.get_text(" ", strip=True)).lower()


def _infer_year(month: int, season: int, split_year: bool, explicit_year: int | None = None) -> int:
    if explicit_year is not None:
        return explicit_year
    if split_year and month >= 11:
        return season - 1
    return season


def _safe_date(year: int, month: int, day: int) -> dt.date | None:
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def parse_date_range(
    raw: str,
    season: int,
    split_year: bool = False,
) -> tuple[dt.date, dt.date] | None:
    """Parse a Wikipedia calendar date cell into (start_date, race_date)."""
    s = _clean_text(raw)
    if not s:
        return None
    low = s.lower()
    if any(tok in low for tok in ("tba", "tbc", "tbd", "cancel", "postpon", "unconfirmed")):
        return None

    # Normalize dashes and separators
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")

    # 1) ISO date YYYY-MM-DD (single or range)
    iso_matches = re.findall(r"(\d{4})-(\d{2})-(\d{2})", s)
    if iso_matches:
        dates = [_safe_date(int(y), int(m), int(d)) for y, m, d in iso_matches]
        dates = [d for d in dates if d is not None]
        if dates:
            return min(dates), max(dates)

    # 2) Cross-month DM-DM: e.g. "30 June - 2 July 2023" or "30 June - 2 July"
    m = re.search(
        rf"\b(\d{{1,2}})\s+({MONTH_RE})\.?(?:\s+(\d{{4}}))?\s*-\s*(\d{{1,2}})\s+({MONTH_RE})\.?(?:\s+(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        d1, mo1_s, y1_s, d2, mo2_s, y2_s = m.groups()
        mo1 = MONTH_MAP[mo1_s.lower()]
        mo2 = MONTH_MAP[mo2_s.lower()]
        y2 = _infer_year(mo2, season, split_year, int(y2_s) if y2_s else None)
        y1 = int(y1_s) if y1_s else (y2 - 1 if mo1 > mo2 else y2)
        dt1 = _safe_date(y1, mo1, int(d1))
        dt2 = _safe_date(y2, mo2, int(d2))
        if dt1 and dt2:
            return dt1, dt2

    # 3) Cross-month MD-MD: e.g. "June 30 - July 2, 2023"
    m = re.search(
        rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?:,?\s*(\d{{4}}))?\s*-\s*({MONTH_RE})\.?\s+(\d{{1,2}})(?:,?\s*(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        mo1_s, d1, y1_s, mo2_s, d2, y2_s = m.groups()
        mo1 = MONTH_MAP[mo1_s.lower()]
        mo2 = MONTH_MAP[mo2_s.lower()]
        y2 = _infer_year(mo2, season, split_year, int(y2_s) if y2_s else None)
        y1 = int(y1_s) if y1_s else (y2 - 1 if mo1 > mo2 else y2)
        dt1 = _safe_date(y1, mo1, int(d1))
        dt2 = _safe_date(y2, mo2, int(d2))
        if dt1 and dt2:
            return dt1, dt2

    # 4) Same-month range DM: "20-23 January 2022" or "20 & 21 May" or "20, 21 May"
    m = re.search(
        rf"\b(\d{{1,2}})\s*(?:-|&|,)\s*(\d{{1,2}})\s+({MONTH_RE})\.?(?:,?\s*(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        d1, d2, mo_s, y_s = m.groups()
        mo = MONTH_MAP[mo_s.lower()]
        y = _infer_year(mo, season, split_year, int(y_s) if y_s else None)
        dt1 = _safe_date(y, mo, int(d1))
        dt2 = _safe_date(y, mo, int(d2))
        if dt1 and dt2:
            return min(dt1, dt2), max(dt1, dt2)

    # 5) Same-month range MD: "January 20-23, 2022" or "May 20 & 21"
    m = re.search(
        rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})\s*(?:-|&|,)\s*(\d{{1,2}})(?:,?\s*(\d{{4}}))?",
        s,
        re.IGNORECASE,
    )
    if m:
        mo_s, d1, d2, y_s = m.groups()
        mo = MONTH_MAP[mo_s.lower()]
        y = _infer_year(mo, season, split_year, int(y_s) if y_s else None)
        dt1 = _safe_date(y, mo, int(d1))
        dt2 = _safe_date(y, mo, int(d2))
        if dt1 and dt2:
            return min(dt1, dt2), max(dt1, dt2)

    # 6) Single date DM: "20 March 2022" or "20 March"
    m = re.search(rf"\b(\d{{1,2}})\s+({MONTH_RE})\.?(?:,?\s*(\d{{4}}))?", s, re.IGNORECASE)
    if m:
        d1, mo_s, y_s = m.groups()
        mo = MONTH_MAP[mo_s.lower()]
        y = _infer_year(mo, season, split_year, int(y_s) if y_s else None)
        dt1 = _safe_date(y, mo, int(d1))
        if dt1:
            return dt1, dt1

    # 7) Single date MD: "March 20, 2022" or "March 20"
    m = re.search(rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?:,?\s*(\d{{4}}))?", s, re.IGNORECASE)
    if m:
        mo_s, d1, y_s = m.groups()
        mo = MONTH_MAP[mo_s.lower()]
        y = _infer_year(mo, season, split_year, int(y_s) if y_s else None)
        dt1 = _safe_date(y, mo, int(d1))
        if dt1:
            return dt1, dt1

    return None


def _is_flagship(event_name: str, circuit_text: str, keywords: list[str]) -> int:
    combined = f"{event_name} {circuit_text}".lower()
    for kw in keywords:
        pat = rf"(?<!\w){re.escape(kw.lower())}(?!\w)"
        if re.search(pat, combined):
            return 1
    return 0


_BANNER_STOP_KEYWORDS = (
    "cancel",
    "postpon",
    "unscheduled",
    "not held",
    "dropped",
    "replaced",
    "sources:",
    "references",
)

_NON_RACE_ROW_KEYWORDS = (
    "cancelled",
    "canceled",
    "postponed",
    "pre-season test",
    "official test",
    "prologue",
    "duel at daytona",
    "bluegreen vacations duel",
    "all-star open",
    "all star open",
    "all-star race",
    "all star race",
)

_CITY_TO_COUNTRY_FALLBACK: dict[str, str] = {
    "barcelona": "Spain",
    "montmeló": "Spain",
    "montmelo": "Spain",
    "valencia": "Spain",
    "jerez": "Spain",
    "aragon": "Spain",
    "aragón": "Spain",
    "monza": "Italy",
    "imola": "Italy",
    "misano": "Italy",
    "mugello": "Italy",
    "silverstone": "United Kingdom",
    "donington": "United Kingdom",
    "brands hatch": "United Kingdom",
    "spa-francorchamps": "Belgium",
    "le mans": "France",
    "suzuka": "Japan",
    "fuji": "Japan",
    "motegi": "Japan",
    "phillip island": "Australia",
    "bathurst": "Australia",
    "adelaide": "Australia",
}


def _infer_country_from_text(text: str) -> str:
    low = text.lower()
    for token, country in _CITY_TO_COUNTRY_FALLBACK.items():
        if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", low):
            return country
    return ""


def _score_calendar_table(headers: list[str], heading: str) -> tuple[int, dict[str, int]]:
    """Score a table's likelihood of being the season race calendar and map key columns."""
    h_low = [h.lower() for h in headers]

    # Reject obvious non-calendar tables
    if any(bad in heading for bad in ("testing", "pre-season", "preseason", "cancelled", "standings", "teams and drivers", "entries", "broadcast")):
        return -1, {}
    if any(h in ("pos", "pos.", "driver", "team", "constructor", "manufacturer", "points", "pts") for h in h_low[:3]):
        return -1, {}

    cols: dict[str, int] = {}
    race_col_fallback: int | None = None
    for idx, h in enumerate(h_low):
        if ("start date" in h or h == "race 1") and "start_date" not in cols:
            cols["start_date"] = idx
        elif ("finish date" in h or "end date" in h or h == "race 2") and "end_date" not in cols:
            cols["end_date"] = idx
        elif ("feature" in h and ("date" in h or "race" in h)) and "winner" not in h and "winning" not in h:
            cols.setdefault("feature_date", idx)
        elif ("sprint" in h and ("date" in h or "race" in h)) and "winner" not in h and "winning" not in h:
            cols.setdefault("sprint_date", idx)
        elif "date" in h and "date" not in cols:
            cols["date"] = idx
        elif h in ("round", "rd", "rd.", "no.", "no", "r", "rnd", "rnd.") and "round" not in cols:
            cols["round"] = idx
        elif (
            any(k in h for k in ("grand prix", "e-prix", "eprix", "event", "rally", "race name", "race title"))
            and "winner" not in h
            and "winning" not in h
            and "date" not in h
            and "event" not in cols
        ):
            cols["event"] = idx
        elif (
            "race" in h
            and "winner" not in h
            and "winning" not in h
            and "date" not in h
            and race_col_fallback is None
        ):
            race_col_fallback = idx
        elif any(k in h for k in ("circuit", "track", "venue", "location", "host", "city", "base")) and "circuit" not in cols:
            cols["circuit"] = idx
        elif any(k in h for k in ("country", "nation")) and "country" not in cols:
            cols["country"] = idx

    if "event" not in cols and race_col_fallback is not None:
        cols["event"] = race_col_fallback

    has_date = ("date" in cols) or ("start_date" in cols) or ("feature_date" in cols)
    has_id = ("round" in cols) or ("event" in cols) or ("circuit" in cols)
    if not (has_date and has_id):
        return -1, {}

    score = 10
    if any(k in heading for k in ("calendar", "schedule", "race calendar", "races")):
        score += 30
    elif any(k in heading for k in ("results", "season summary")):
        score += 5
    if "round" in cols:
        score += 10
    if "event" in cols:
        score += 8
    if "circuit" in cols:
        score += 5
    if "start_date" in cols and "end_date" in cols:
        score += 8
    return score, cols


def parse_wikipedia_season_html(
    html: str,
    unique_id: str,
    season: int,
    meta: dict[str, Any],
    source_title: str,
) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table", class_=re.compile(r"wikitable"))

    split_year = bool(meta.get("split_year_season", False))
    default_country = str(meta.get("default_country", ""))
    flagship_keywords: list[str] = list(meta.get("flagship_keywords", []))

    scored: list[tuple[int, list[list[tuple[str, Tag | None]]], dict[str, int], int]] = []
    for tbl in tables:
        grid = _expand_table(tbl)
        if len(grid) < 3:
            continue
        heading = _preceding_heading(tbl)
        # Check if first 2 rows form a multi-row header
        header_rows = 1
        headers = [cell[0] for cell in grid[0]]
        if len(grid) > 2:
            row1_cells = grid[1]
            row1_unique = {c[0] for c in row1_cells if c[0]}
            # If row 1 is all <th> elements AND has >=3 distinct labels (not a section banner), combine row 0 + row 1
            if len(row1_unique) >= 3 and all(c[1] is not None and c[1].name == "th" for c in row1_cells):
                header_rows = 2
                headers = [
                    f"{grid[0][i][0]} {row1_cells[i][0]}".strip()
                    if i < len(grid[0]) and grid[0][i][0] != row1_cells[i][0]
                    else row1_cells[i][0]
                    for i in range(len(row1_cells))
                ]
        score, cols = _score_calendar_table(headers, heading)
        if score > 0:
            scored.append((score, grid, cols, header_rows))

    if not scored:
        return []

    # Sort descending by score; pick the best table that yields valid dated events
    scored.sort(key=lambda x: x[0], reverse=True)

    for _score, grid, cols, header_rows in scored:
        events: list[dict[str, Any]] = []
        round_counter = 0
        for row in grid[header_rows:]:
            if len(row) < 2:
                continue
            # Handle full-row section banners: stop parsing when hitting a Cancelled/Sources footer section
            unique_texts = {c[0] for c in row if c[0]}
            if len(unique_texts) <= 1:
                banner_text = next(iter(unique_texts), "").lower()
                if any(k in banner_text for k in _BANNER_STOP_KEYWORDS):
                    break
                continue
            row_joined = " ".join(c[0] for c in row).lower()
            if any(k in row_joined for k in _NON_RACE_ROW_KEYWORDS):
                continue

            # Parse dates
            parsed: tuple[dt.date, dt.date] | None = None
            if "start_date" in cols and "end_date" in cols and cols["start_date"] < len(row) and cols["end_date"] < len(row):
                p1 = parse_date_range(row[cols["start_date"]][0], season, split_year)
                p2 = parse_date_range(row[cols["end_date"]][0], season, split_year)
                if p1 and p2:
                    parsed = (min(p1[0], p2[0]), max(p1[1], p2[1]))
                elif p1:
                    parsed = p1
                elif p2:
                    parsed = p2
            elif "feature_date" in cols and cols["feature_date"] < len(row):
                p_feat = parse_date_range(row[cols["feature_date"]][0], season, split_year)
                p_spr = parse_date_range(row[cols["sprint_date"]][0], season, split_year) if ("sprint_date" in cols and cols["sprint_date"] < len(row)) else None
                if p_feat and p_spr:
                    parsed = (min(p_spr[0], p_feat[0]), max(p_spr[1], p_feat[1]))
                elif p_feat:
                    parsed = p_feat
            elif "date" in cols and cols["date"] < len(row):
                parsed = parse_date_range(row[cols["date"]][0], season, split_year)

            if parsed is None:
                continue

            start_d, race_d = parsed
            # Sanity check year range
            if not (season - 1 <= race_d.year <= season + 1):
                continue

            # Round number
            round_val = ""
            if "round" in cols and cols["round"] < len(row):
                m_rd = re.search(r"\d+", row[cols["round"]][0])
                if m_rd:
                    round_val = m_rd.group(0)
            if not round_val:
                round_counter += 1
                round_val = str(round_counter)
            else:
                round_counter = int(round_val)

            # Event name & circuit
            event_name = row[cols["event"]][0] if ("event" in cols and cols["event"] < len(row)) else ""
            circuit_text = row[cols["circuit"]][0] if ("circuit" in cols and cols["circuit"] < len(row)) else ""
            if event_name.isdigit():
                event_name = ""
            if not event_name:
                event_name = circuit_text or f"Round {round_val}"
            # Exclude non-championship Clash exhibition races (e.g. NASCAR Busch Light / Cook Out Clash)
            if re.search(r"\bclash\b", event_name.lower()):
                continue

            # Country extraction: prefer explicit country column, then flag icon across row, then default_country, then city fallback
            country = ""
            if "country" in cols and cols["country"] < len(row):
                country = row[cols["country"]][0]
            if not country:
                for check_col in ("country", "circuit", "event"):
                    if check_col in cols and cols[check_col] < len(row):
                        flag_c = _extract_flag_country(row[cols[check_col]][1])
                        if flag_c:
                            country = flag_c
                            break
            if not country:
                for _txt, cell_tag in row:
                    flag_c = _extract_flag_country(cell_tag)
                    if flag_c:
                        country = flag_c
                        break
            if not country:
                country = default_country
            if not country:
                country = _infer_country_from_text(f"{event_name} {circuit_text}")

            events.append(
                {
                    "unique_id": unique_id,
                    "season": season,
                    "round": int(round_val),
                    "event_name": event_name[:120],
                    "start_date": start_d.isoformat(),
                    "race_date": race_d.isoformat(),
                    "country": country,
                    "is_flagship": _is_flagship(event_name, circuit_text, flagship_keywords),
                    "source": f"wikipedia:{source_title}",
                }
            )

        if len(events) >= 3:
            return events

    return []


def fetch_f1_jolpica(client: WikimediaClient, season: int, flagship_keywords: list[str]) -> list[dict[str, Any]]:
    url = JOLPICA_F1_URL.format(year=season)
    try:
        payload = client.get_json_external(url, namespace="jolpica_f1", cache_key=f"f1_{season}")
    except Exception:
        return []
    races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    if not races:
        return []
    events: list[dict[str, Any]] = []
    for r in races:
        race_date_s = r.get("date")
        if not race_date_s:
            continue
        race_d = dt.date.fromisoformat(race_date_s)
        # F1 weekend typically starts 2 days before race_date (Fri-Sun)
        start_d = race_d - dt.timedelta(days=2)
        event_name = str(r.get("raceName", ""))
        circuit_name = str(r.get("Circuit", {}).get("circuitName", ""))
        country = str(r.get("Circuit", {}).get("Location", {}).get("country", ""))
        events.append(
            {
                "unique_id": "Formula_One",
                "season": season,
                "round": int(r.get("round", len(events) + 1)),
                "event_name": event_name,
                "start_date": start_d.isoformat(),
                "race_date": race_d.isoformat(),
                "country": country,
                "is_flagship": _is_flagship(event_name, circuit_name, flagship_keywords),
                "source": f"jolpica-f1:{season}",
            }
        )
    return events


def _format_season_title(pattern: str, year: int) -> str:
    return pattern.format(
        year=year,
        prev_year=year - 1,
        year_short=str(year)[-2:],
    )


def fetch_all_schedules(
    meta_path: Path = DEFAULT_META_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    seasons: list[int] | None = None,
    cache_dir: Path = ROOT / "data" / "raw" / "cache",
) -> list[dict[str, Any]]:
    seasons = seasons or [2022, 2023, 2024, 2025, 2026, 2027]
    meta_cfg = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["series"]
    client = WikimediaClient(cache_dir=cache_dir)

    all_rows: list[dict[str, Any]] = []

    for unique_id, meta in meta_cfg.items():
        pattern = str(meta["season_page_pattern"])
        fallbacks: list[str] = list(meta.get("season_page_fallbacks", []))
        flagship_keywords: list[str] = list(meta.get("flagship_keywords", []))

        for season in seasons:
            events: list[dict[str, Any]] = []

            # Optional Jolpica-F1 primary/cross-check for Formula One
            if unique_id == "Formula_One":
                events = fetch_f1_jolpica(client, season, flagship_keywords)

            if not events:
                primary_title = _format_season_title(pattern, season)
                html = client.get_page_html(primary_title)
                if html:
                    events = parse_wikipedia_season_html(html, unique_id, season, meta, primary_title)

                # If primary page didn't yield enough events and fallbacks exist (e.g. GTWCE Endurance + Sprint)
                if len(events) < 3 and fallbacks:
                    fb_events: list[dict[str, Any]] = []
                    for fb_pat in fallbacks:
                        fb_title = _format_season_title(fb_pat, season)
                        fb_html = client.get_page_html(fb_title)
                        if fb_html:
                            fb_events.extend(
                                parse_wikipedia_season_html(fb_html, unique_id, season, meta, fb_title)
                            )
                    if fb_events:
                        events = fb_events

            # Deduplicate by (unique_id, season, race_date) keeping earliest start_date and flagging flagship
            dedup: dict[str, dict[str, Any]] = {}
            for ev in sorted(events, key=lambda x: (x["race_date"], x["start_date"], x["round"])):
                key = ev["race_date"]
                if key not in dedup:
                    dedup[key] = ev
                else:
                    if ev["start_date"] < dedup[key]["start_date"]:
                        dedup[key]["start_date"] = ev["start_date"]
                    if ev["is_flagship"]:
                        dedup[key]["is_flagship"] = 1

            # Re-number rounds sequentially by race_date for clean monotonicity
            ordered = sorted(dedup.values(), key=lambda x: x["race_date"])
            for idx, ev in enumerate(ordered, start=1):
                ev["round"] = idx
            all_rows.extend(ordered)
            print(f"{unique_id:35s} | {season} | {len(ordered):2d} rounds")

    all_rows.sort(key=lambda x: (x["unique_id"], x["race_date"], x["round"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows):,} schedule rows to {output_path}")
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 2022-2027 motorsport schedules.")
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026, 2027])
    args = parser.parse_args()
    fetch_all_schedules(meta_path=args.meta, output_path=args.output, seasons=args.seasons)


if __name__ == "__main__":
    main()
