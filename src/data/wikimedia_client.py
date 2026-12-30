"""Polite, cached client for the MediaWiki Action API and Wikimedia Pageviews REST API.

Implements:
- Compliant User-Agent header (required by Wikimedia API policy)
- Configurable rate limiting
- Exponential backoff with Retry-After header support for HTTP 429 / 5xx
- Persistent JSON disk caching under data/raw/cache/ so reruns never re-hit the API
- Batched MediaWiki queries (up to 50 titles per request) for categories, redirects,
  langlinks, page creation timestamps, and outgoing links.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_USER_AGENT = (
    "MotorsportTimeSeriesResearch/1.0 "
    "(https://github.com/motorsports-time-series; academic-tis-project@example.edu)"
)
MEDIAWIKI_API = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/{access}/user/{article}/daily/{start}/{end}"
)
EDITS_API = (
    "https://wikimedia.org/api/rest_v1/metrics/edits/per-page/"
    "en.wikipedia/{article}/user/daily/{start}/{end}"
)


class WikimediaClient:
    """Rate-limited, retrying, disk-cached Wikimedia & Wikipedia API client."""

    def __init__(
        self,
        cache_dir: Path | str = Path("data/raw/cache"),
        user_agent: str = DEFAULT_USER_AGENT,
        min_delay: float = 0.25,
        max_retries: int = 6,
        timeout: int = 30,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.user_agent = user_agent
        self.min_delay = min_delay
        self.max_retries = max_retries
        self.timeout = timeout
        self._last_request_ts: float = 0.0

    def _cache_path(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        ns_dir = self.cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{digest}.json"

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)
        self._last_request_ts = time.monotonic()

    def _get_json(self, url: str, namespace: str, cache_key: str) -> dict[str, Any]:
        cache_file = self._cache_path(namespace, cache_key)
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        backoff = 1.5
        for attempt in range(self.max_retries):
            self._throttle()
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
                return payload
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    payload = {"_http_status": 404, "items": []}
                    cache_file.write_text(json.dumps(payload), encoding="utf-8")
                    return payload
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else backoff * (2**attempt)
                    wait_s = min(wait_s, 30.0)
                    time.sleep(wait_s)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                if attempt < self.max_retries - 1:
                    time.sleep(min(backoff * (2**attempt), 30.0))
                    continue
                raise

        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} attempts")

    def mw_query(self, params: dict[str, Any], namespace: str = "mw") -> dict[str, Any]:
        """Execute a single MediaWiki Action API query with caching."""
        full_params = {"action": "query", "format": "json", "formatversion": "2", **params}
        encoded = urllib.parse.urlencode(sorted(full_params.items()))
        url = f"{MEDIAWIKI_API}?{encoded}"
        return self._get_json(url, namespace=namespace, cache_key=encoded)

    def get_category_members(
        self,
        category: str,
        cmtype: str = "page",
        max_items: int = 500,
    ) -> list[str]:
        """Return page/subcat titles belonging to a Wikipedia Category (handles pagination)."""
        cat_title = category if category.startswith("Category:") else f"Category:{category}"
        members: list[str] = []
        cmcontinue: str | None = None

        while len(members) < max_items:
            params: dict[str, Any] = {
                "list": "categorymembers",
                "cmtitle": cat_title,
                "cmtype": cmtype,
                "cmlimit": min(500, max_items - len(members)),
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            data = self.mw_query(params, namespace="categories")
            batch = data.get("query", {}).get("categorymembers", [])
            members.extend(m["title"] for m in batch)
            cmcontinue = data.get("continue", {}).get("cmcontinue")
            if not cmcontinue:
                break
        return members

    def get_page_links(self, title: str, max_links: int = 500) -> list[str]:
        """Return mainspace (ns=0) outgoing Wikipedia links from a given article."""
        links: list[str] = []
        plcontinue: str | None = None

        while len(links) < max_links:
            params: dict[str, Any] = {
                "titles": title,
                "prop": "links",
                "plnamespace": "0",
                "pllimit": min(500, max_links - len(links)),
                "redirects": "1",
            }
            if plcontinue:
                params["plcontinue"] = plcontinue
            data = self.mw_query(params, namespace="links")
            pages = data.get("query", {}).get("pages", [])
            if not pages:
                break
            for link in pages[0].get("links", []):
                links.append(link["title"])
            plcontinue = data.get("continue", {}).get("plcontinue")
            if not plcontinue:
                break
        return links

    def get_pages_metadata(self, titles: list[str], batch_size: int = 20) -> dict[str, dict[str, Any]]:
        """Fetch canonical titles, categories, langlinks count, and short intro extract in batches.

        Returns a mapping: canonical_title -> {
            'title': str,
            'article_slug': str,
            'missing': bool,
            'categories': list[str],
            'langlinks': list[str],
            'langlink_count': int,
            'extract': str,
        }
        """
        results: dict[str, dict[str, Any]] = {}
        unique_titles = list(dict.fromkeys(titles))

        for i in range(0, len(unique_titles), batch_size):
            batch = unique_titles[i : i + batch_size]
            joined = "|".join(batch)

            # Query 1: redirects + categories + intro extract (follow MediaWiki continue tokens)
            pages_by_title: dict[str, dict[str, Any]] = {}
            cat_cont: dict[str, Any] = {}
            while True:
                cat_params: dict[str, Any] = {
                    "titles": joined,
                    "redirects": "1",
                    "prop": "categories|extracts",
                    "clshow": "!hidden",
                    "cllimit": "max",
                    "exintro": "1",
                    "explaintext": "1",
                    "exsentences": "3",
                    "exlimit": "max",
                    **cat_cont,
                }
                cat_data = self.mw_query(cat_params, namespace="meta_cats")
                for page in cat_data.get("query", {}).get("pages", []):
                    t = page.get("title", "")
                    if not t or page.get("missing"):
                        continue
                    entry = pages_by_title.setdefault(
                        t,
                        {"categories": [], "_cat_seen": set(), "extract": ""},
                    )
                    for c in page.get("categories", []):
                        cname = c["title"].removeprefix("Category:")
                        if cname not in entry["_cat_seen"]:
                            entry["_cat_seen"].add(cname)
                            entry["categories"].append(cname)
                    if not entry["extract"] and page.get("extract"):
                        entry["extract"] = page["extract"]
                cont = cat_data.get("continue")
                if not cont:
                    break
                cat_cont = {k: str(v) for k, v in cont.items()}

            # Query 2: langlinks (international reach proxy; follow MediaWiki continue tokens)
            ll_by_title: dict[str, list[str]] = {}
            ll_seen_by_title: dict[str, set[str]] = {}
            ll_cont: dict[str, Any] = {}
            while True:
                ll_params: dict[str, Any] = {
                    "titles": joined,
                    "redirects": "1",
                    "prop": "langlinks",
                    "lllimit": "max",
                    **ll_cont,
                }
                ll_data = self.mw_query(ll_params, namespace="meta_ll")
                for page in ll_data.get("query", {}).get("pages", []):
                    t = page.get("title", "")
                    if not t:
                        continue
                    langs = ll_by_title.setdefault(t, [])
                    seen = ll_seen_by_title.setdefault(t, set())
                    for ll in page.get("langlinks", []):
                        code = ll["lang"]
                        if code not in seen:
                            seen.add(code)
                            langs.append(code)
                cont = ll_data.get("continue")
                if not cont:
                    break
                ll_cont = {k: str(v) for k, v in cont.items()}

            for t, entry in pages_by_title.items():
                langs = ll_by_title.get(t, [])
                results[t] = {
                    "title": t,
                    "article_slug": t.replace(" ", "_"),
                    "missing": False,
                    "categories": entry["categories"],
                    "langlinks": langs,
                    "langlink_count": len(langs),
                    "extract": entry["extract"],
                }

        return results

    def get_pageviews_daily(
        self,
        article_slug: str,
        start: dt.date,
        end: dt.date,
        access: str = "all-access",
    ) -> dict[dt.date, float]:
        """Fetch daily human pageviews (en.wikipedia, user agent) for a given access type.

        Parameters
        ----------
        access : str
            One of ``"all-access"``, ``"desktop"``, ``"mobile-web"``, ``"mobile-app"``.
        """
        slug = article_slug.replace(" ", "_")
        start_s = start.strftime("%Y%m%d")
        end_s = end.strftime("%Y%m%d")
        url = PAGEVIEWS_API.format(
            access=access,
            article=urllib.parse.quote(slug, safe=""),
            start=start_s,
            end=end_s,
        )
        # Preserve original cache key for all-access so existing cache files hit directly.
        cache_key = f"{slug}_{start_s}_{end_s}" if access == "all-access" else f"{access}_{slug}_{start_s}_{end_s}"
        payload = self._get_json(url, namespace="pageviews", cache_key=cache_key)
        return {
            dt.datetime.strptime(item["timestamp"][:8], "%Y%m%d").date(): float(item["views"])
            for item in payload.get("items", [])
        }

    def get_edits_daily(
        self,
        article_slug: str,
        start: dt.date,
        end: dt.date,
    ) -> dict[dt.date, float]:
        """Fetch daily human edit counts (en.wikipedia, editor-type=user)."""
        slug = article_slug.replace(" ", "_")
        start_s = start.strftime("%Y%m%d")
        end_s = end.strftime("%Y%m%d")
        url = EDITS_API.format(
            article=urllib.parse.quote(slug, safe=""),
            start=start_s,
            end=end_s,
        )
        cache_key = f"edits_{slug}_{start_s}_{end_s}"
        payload = self._get_json(url, namespace="edits", cache_key=cache_key)
        out: dict[dt.date, float] = {}
        for item in payload.get("items", []):
            results = item.get("results")
            if isinstance(results, list):
                for row in results:
                    ts = row.get("timestamp", "")
                    if len(ts) >= 10 and "-" in ts[:10]:
                        day = dt.date.fromisoformat(ts[:10])
                    elif len(ts) >= 8:
                        day = dt.datetime.strptime(ts[:8], "%Y%m%d").date()
                    else:
                        continue
                    out[day] = float(row.get("edits", 0.0))
            elif "timestamp" in item and "edits" in item:
                ts = item["timestamp"]
                day = (
                    dt.date.fromisoformat(ts[:10])
                    if (len(ts) >= 10 and "-" in ts[:10])
                    else dt.datetime.strptime(ts[:8], "%Y%m%d").date()
                )
                out[day] = float(item["edits"])
        return out

    def get_page_html(self, title: str, namespace: str = "season_pages") -> str | None:
        """Fetch parsed HTML of a Wikipedia page via MediaWiki action=parse API."""
        full_params = {
            "action": "parse",
            "page": title.replace(" ", "_"),
            "prop": "text",
            "redirects": "1",
            "format": "json",
            "formatversion": "2",
        }
        encoded = urllib.parse.urlencode(sorted(full_params.items()))
        url = f"{MEDIAWIKI_API}?{encoded}"
        payload = self._get_json(url, namespace=namespace, cache_key=encoded)
        if "error" in payload:
            return None
        parse_obj = payload.get("parse", {})
        text = parse_obj.get("text")
        return text if isinstance(text, str) else None

    def get_json_external(self, url: str, namespace: str = "external", cache_key: str | None = None) -> dict[str, Any]:
        """Fetch an external JSON endpoint (e.g. Jolpica-F1) with throttling, retries, and caching."""
        return self._get_json(url, namespace=namespace, cache_key=cache_key or url)
