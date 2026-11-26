"""Fetch pages, extract readable text, and check links the way X's UrlValidity evaluator does.

X's evaluator marks a note `high` on UrlValidity only if every URL returns HTTP 200 (after
redirects, with a short retry). So a source is only citable if WE got a 200 for it, and the final
note is re-checked right before submission.
"""

from __future__ import annotations

import json
import re
import threading
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from .textutil import domain_of

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)
_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside", "iframe"}
_BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article", "blockquote"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False
        self.meta: Dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta":
            a = dict(attrs)
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key and a.get("content"):
                self.meta[key] = a["content"]
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def extract_text(html_text: str) -> Tuple[str, str, Optional[str]]:
    """Return (title, text, published_date) from HTML."""
    p = _TextExtractor()
    try:
        p.feed(html_text)
    except Exception:  # malformed HTML: keep what we have
        pass
    text = "".join(p.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    # keep sentence-like lines; drop menu crumbs
    lines = [ln for ln in lines if len(ln) > 40 or (ln.endswith(".") and len(ln) > 15)]
    date = None
    for k in ("article:published_time", "datepublished", "date", "og:updated_time", "article:modified_time"):
        if k in p.meta:
            date = p.meta[k][:10]
            break
    title = (p.meta.get("og:title") or p.title or "").strip()
    return title, "\n".join(lines), date


class Fetcher:
    def __init__(self, timeout_s: int = 15, max_chars: int = 5000):
        self.timeout_s = timeout_s
        self.max_chars = max_chars
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
        self._cache: Dict[str, Dict] = {}
        self._lock = threading.Lock()

    def fetch(self, url: str) -> Dict:
        with self._lock:
            if url in self._cache:
                return self._cache[url]
        out = {"url": url, "status": 0, "final_url": url, "title": "", "text": "", "date": None}
        try:
            r = self.session.get(url, timeout=self.timeout_s, allow_redirects=True)
            out["status"] = r.status_code
            out["final_url"] = r.url
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ("html" in ctype or "xml" in ctype or not ctype):
                title, text, date = extract_text(r.text[:2_000_000])
                out.update(title=title, text=text[: self.max_chars * 3], date=date)
            elif r.status_code == 200 and "pdf" in ctype:
                out.update(title=url.rsplit("/", 1)[-1], text="")
        except requests.RequestException as e:
            out["error"] = str(e)[:200]
        with self._lock:
            self._cache[url] = out
        return out

    def url_ok(self, url: str, retries: int = 1) -> bool:
        """HTTP 200 after redirects, like X's UrlValidity evaluator."""
        for _ in range(retries + 1):
            try:
                r = self.session.get(url, timeout=self.timeout_s, allow_redirects=True, stream=True)
                code = r.status_code
                r.close()
                if code == 200:
                    return True
            except requests.RequestException:
                pass
        return False


class FixtureFetcher:
    """Offline fetcher backed by a JSON file {url: {status, title, text, date}}."""

    def __init__(self, fixture_path: str | Path, max_chars: int = 5000):
        self.pages: Dict[str, Dict] = json.loads(Path(fixture_path).read_text())
        self.max_chars = max_chars

    def fetch(self, url: str) -> Dict:
        page = self.pages.get(url)
        if not page:
            return {"url": url, "status": 404, "final_url": url, "title": "", "text": "", "date": None}
        return {"url": url, "final_url": url, "status": page.get("status", 200), "title": page.get("title", ""),
                "text": page.get("text", ""), "date": page.get("date")}

    def url_ok(self, url: str, retries: int = 1) -> bool:
        return self.fetch(url)["status"] == 200


def is_citable_domain(url: str, avoid: List[str]) -> bool:
    d = domain_of(url)
    return bool(d) and not any(d == a or d.endswith("." + a) for a in avoid)
