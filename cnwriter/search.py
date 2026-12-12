"""Web search at $0: raw results only (no LLM-written answers), free tiers that need no card.

Unmetered (no quota we need to ration):
  wikipedia  MediaWiki search API                                    (no key)
  gdelt      GDELT DOC 2.0 news search, max 1 request / 5 s          (no key)
  factcheck  Google Fact Check Tools ClaimReview search              GOOGLE_FACTCHECK_API_KEY (free key)
Metered free tiers (rationed per day so they last until 5 Feb):
  serper     Google results, 2,500 free queries ONCE (no card)       SERPER_API_KEY
  tavily     1,000 free credits per MONTH (no card), include_answer=false   TAVILY_API_KEY
  exa        $10 free credit per MONTH (no card); "lite" search $4/1k = 2,500/month, no page contents   EXA_API_KEY
  langsearch free plan, daily token allowance (unpublished; HTTP 429 when used up), 5 RPS   LANGSEARCH_API_KEY
  (exa and langsearch added 2026-12-12; both plain retrieval, no LLM answers, so bonus-eligible per the contest FAQ)
Excluded: Brave (needs a card since Feb 2026), any paid pack.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests

from .budget import Budget, Quota, QuotaExhausted
from .models import SearchResult
from .store import Store

UA = "cnwriter/0.1 (Community Notes AI writer research; +https://communitynotes.x.com)"
METERED = ("serper", "tavily", "exa", "langsearch")
KEY_ENV = {"serper": "SERPER_API_KEY", "tavily": "TAVILY_API_KEY", "exa": "EXA_API_KEY",
           "langsearch": "LANGSEARCH_API_KEY"}
# HTTP codes meaning "no more queries from this provider for now" (out of credit, rate or daily allowance)
_EXHAUSTED_HTTP = (402, 429)
# Post languages with their own Wikipedia and Fact Check Tools coverage (feed.languages may add more)
WIKI_LANGS = {"en", "ja", "es", "pt", "fr", "de", "it", "nl", "ko", "zh", "ar", "tr", "id", "pl"}


class SearchClient:
    def __init__(self, cfg: Dict[str, Any], budget: Optional[Budget] = None, store: Optional[Store] = None,
                 timeout_s: int = 15):
        self.cfg = cfg
        self.budget = budget
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers["User-Agent"] = UA
        self.free = [p for p in cfg.get("free_providers", ["wikipedia"]) if p in ("wikipedia", "gdelt")]
        self.metered = [p for p in cfg.get("metered_providers", []) if p in METERED and os.getenv(KEY_ENV[p])]
        self.quotas: Dict[str, Quota] = {}
        limits = cfg.get("quotas", {})
        for p in self.metered:
            self.quotas[p] = Quota(store, f"search:{p}", limits.get(p, {})) if store else None
        self.factcheck = bool(cfg.get("factcheck_api")) and bool(os.getenv("GOOGLE_FACTCHECK_API_KEY"))
        self._gdelt_lock = threading.Lock()
        self._gdelt_last = 0.0
        self.metered_per_run = int(cfg.get("metered_per_run", 10 ** 6))
        self._metered_this_run = 0
        self._exhausted: set = set()  # providers that answered 402/429 this run
        self.query_log: List[Dict[str, Any]] = []

    # ---- public ------------------------------------------------------------------------------
    def search_free(self, query: str, n: int = 6, lang: Optional[str] = None) -> List[SearchResult]:
        out: List[SearchResult] = []
        for p in self.free:
            try:
                if p == "wikipedia":
                    out += self._wikipedia(query, 3, lang=lang)
                else:
                    out += getattr(self, f"_{p}")(query, n)
            except (requests.RequestException, KeyError, ValueError) as e:
                self.query_log.append({"provider": p, "query": query, "error": str(e)[:200]})
        return out

    def search_metered(self, query: str, n: int = 6) -> List[SearchResult]:
        """One general web query from the first metered free tier with quota left (else [])."""
        if self._metered_this_run >= self.metered_per_run:
            return []
        for p in self.metered:
            if p in self._exhausted:
                continue
            q = self.quotas.get(p)
            try:
                if q:
                    q.take(1)
                self._metered_this_run += 1
                res = getattr(self, f"_{p}")(query, n)
                self.query_log.append({"provider": p, "query": query, "n": len(res)})
                return res
            except QuotaExhausted:
                continue
            except (requests.RequestException, KeyError, ValueError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in _EXHAUSTED_HTTP:
                    self._exhausted.add(p)
                self.query_log.append({"provider": p, "query": query, "error": str(e)[:200]})
        return []

    def metered_left_today(self) -> float:
        if not self.metered:
            return 0
        # a provider past today's share (e.g. a spread ration that shrank) counts as 0, not negative
        return sum((max(0.0, q.remaining()) if q else float("inf")) for p, q in self.quotas.items()
                   if p not in self._exhausted)

    def metered_available(self) -> bool:
        """True if a metered query may be sent now (per-run allowance and daily/lifetime rations)."""
        return self._metered_this_run < self.metered_per_run and self.metered_left_today() > 0

    def search(self, query: str, n: int = 6) -> List[SearchResult]:
        return self.search_free(query, n) + self.search_metered(query, n)

    def search_factchecks(self, query: str, n: int = 5, lang: Optional[str] = None) -> List[SearchResult]:
        if not self.factcheck:
            return []
        try:
            return self._factcheck(query, n, lang=lang)
        except (requests.RequestException, KeyError, ValueError):
            return []

    # ---- providers ---------------------------------------------------------------------------
    def _serper(self, query: str, n: int) -> List[SearchResult]:
        r = self.session.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": os.environ["SERPER_API_KEY"], "Content-Type": "application/json"},
            data=json.dumps({"q": query, "num": min(10, n)}),  # num <= 10 keeps it at 1 credit
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return [SearchResult(url=it["link"], title=it.get("title", ""), snippet=it.get("snippet", ""),
                             date=it.get("date"), provider="serper", rank=i)
                for i, it in enumerate(r.json().get("organic", [])[:n])]

    def _tavily(self, query: str, n: int) -> List[SearchResult]:
        r = self.session.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
            json={"query": query, "max_results": n, "include_answer": False, "search_depth": "basic"},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return [SearchResult(url=it["url"], title=it.get("title", ""), snippet=(it.get("content") or "")[:500],
                             date=it.get("published_date"), provider="tavily", rank=i)
                for i, it in enumerate(r.json().get("results", [])[:n])]

    def _exa(self, query: str, n: int) -> List[SearchResult]:
        # "lite" is the cheapest type ($4/1k, up to 10 results); no `contents`, so no page text or highlights
        # (we fetch the pages ourselves, which also checks they return 200)
        r = self.session.post(
            "https://api.exa.ai/search",
            headers={"x-api-key": os.environ["EXA_API_KEY"], "Content-Type": "application/json"},
            json={"query": query, "numResults": min(10, n), "type": self.cfg.get("exa_type", "lite")},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return [SearchResult(url=it["url"], title=it.get("title") or "", snippet="",
                             date=(it.get("publishedDate") or "")[:10] or None, provider="exa", rank=i)
                for i, it in enumerate(r.json().get("results", [])[:n]) if it.get("url")]

    def _langsearch(self, query: str, n: int) -> List[SearchResult]:
        # snippets only (no full text), which keeps the token use against the daily allowance small
        r = self.session.post(
            "https://api.langsearch.com/v1/web-search",
            headers={"Authorization": f"Bearer {os.environ['LANGSEARCH_API_KEY']}", "Content-Type": "application/json"},
            json={"query": query, "count": min(10, n), "freshness": "noLimit"},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        rows = ((r.json().get("data") or {}).get("webPages") or {}).get("value") or []
        return [SearchResult(url=it["url"], title=it.get("name") or "", snippet=(it.get("snippet") or "")[:500],
                             date=(it.get("datePublished") or "")[:10] or None, provider="langsearch", rank=i)
                for i, it in enumerate(rows[:n]) if it.get("url")]

    def _wikipedia(self, query: str, n: int, lang: Optional[str] = None) -> List[SearchResult]:
        # 2026-12-04: non-English posts search their own Wikipedia (queries are written in the post's language)
        wiki = lang if lang in WIKI_LANGS else "en"
        r = self.session.get(
            f"https://{wiki}.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": n},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        out = []
        for i, it in enumerate(r.json().get("query", {}).get("search", [])[:n]):
            title = it["title"]
            snippet = it.get("snippet", "").replace('<span class="searchmatch">', "").replace("</span>", "")
            out.append(SearchResult(url=f"https://{wiki}.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                                    title=title, snippet=snippet, provider="wikipedia", rank=i))
        return out

    def _gdelt(self, query: str, n: int) -> List[SearchResult]:
        """GDELT DOC 2.0 article search (global news, last month). Strictly 1 request per 5+ seconds."""
        with self._gdelt_lock:
            wait = 5.5 - (time.monotonic() - self._gdelt_last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params={"query": f"{query} sourcelang:english", "mode": "artlist", "format": "json",
                            "maxrecords": min(25, n * 2), "timespan": "1m", "sort": "hybridrel"},
                    timeout=self.timeout_s,
                )
            finally:
                self._gdelt_last = time.monotonic()
        if r.status_code != 200 or not r.text.lstrip().startswith("{"):
            return []  # rate-limit notice or error text instead of JSON
        out = []
        for i, a in enumerate(r.json().get("articles", [])[:n]):
            if a.get("url"):
                out.append(SearchResult(url=a["url"], title=a.get("title", ""), snippet="",
                                        date=(a.get("seendate") or "")[:8] or None, provider="gdelt", rank=i))
        return out

    def _factcheck(self, query: str, n: int, lang: Optional[str] = None) -> List[SearchResult]:
        r = self.session.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": query, "languageCode": lang if lang in WIKI_LANGS else "en", "pageSize": n,
                    "key": os.environ["GOOGLE_FACTCHECK_API_KEY"]},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        out = []
        for i, claim in enumerate(r.json().get("claims", [])[:n]):
            for rev in claim.get("claimReview", [])[:1]:
                snippet = (f"Claim: {claim.get('text', '')} | Claimant: {claim.get('claimant', '?')} | "
                           f"Rating by {rev.get('publisher', {}).get('name', '?')}: {rev.get('textualRating', '?')}")
                out.append(SearchResult(url=rev["url"], title=rev.get("title", ""), snippet=snippet,
                                        date=rev.get("reviewDate"), provider="factcheck", rank=i))
        return out


class FixtureSearch:
    """Offline search: returns canned results keyed by a substring of the query."""

    def __init__(self, fixture_path: str | Path, metered_only: bool = False):
        self.data: Dict[str, List[Dict[str, Any]]] = json.loads(Path(fixture_path).read_text())
        self.metered_only = metered_only
        self.query_log: List[Dict[str, Any]] = []

    def _lookup(self, query: str) -> List[SearchResult]:
        q = query.lower()
        for key, rows in self.data.items():
            if key.lower() in q:
                return [SearchResult(**r) for r in rows]
        return []

    def search_free(self, query: str, n: int = 6, lang: Optional[str] = None) -> List[SearchResult]:
        self.query_log.append({"kind": "free", "query": query})
        return [] if self.metered_only else self._lookup(query)[:n]

    def search_metered(self, query: str, n: int = 6) -> List[SearchResult]:
        self.query_log.append({"kind": "metered", "query": query})
        return self._lookup(query)[:n] if self.metered_only else []

    def metered_left_today(self) -> float:
        return float("inf")

    def metered_available(self) -> bool:
        return True

    def search(self, query: str, n: int = 6) -> List[SearchResult]:
        return self.search_free(query, n) + self.search_metered(query, n)

    def search_factchecks(self, query: str, n: int = 5, lang: Optional[str] = None) -> List[SearchResult]:
        return []
