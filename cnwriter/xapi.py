"""X Community Notes API client (OAuth 1.0a user context), plus an offline fixture client.

Endpoints (docs.x.com/x-api/community-notes):
  GET  /2/notes/search/posts_eligible_for_notes   (test_mode required)
  POST /2/notes/evaluate                          -> data.claim_opinion_score
  POST /2/notes                                   -> data.id
  GET  /2/notes/search/notes_written              (test_mode required)
Rate limits: 90 requests / 15 min across Community Notes endpoints, plus 250/day on POST /2/notes.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .models import Media, MisleadingTag, Post, PostWithContext

API = "https://api.x.com"

# Field names as used by the organisers' starter writer (known to work in Nov 2026), plus a few extras.
TWEET_FIELDS = (
    "author_id,created_at,referenced_tweets,media_metadata,note_tweet,note_request_suggestions,"
    "suggested_source_links_with_counts,lang,possibly_sensitive,entities,attachments,public_metrics"
)
EXPANSIONS = "attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys"
MEDIA_FIELDS = "alt_text,duration_ms,height,media_key,preview_image_url,public_metrics,type,url,width,variants"


class XApiError(RuntimeError):
    def __init__(self, status: int, body: str, path: str):
        super().__init__(f"X API {status} on {path}: {body[:400]}")
        self.status = status
        self.body = body
        self.path = path

    @property
    def is_rate_limited(self) -> bool:
        return self.status == 429

    @property
    def is_writing_limit(self) -> bool:
        b = self.body.lower()
        return self.status in (403, 429) and ("limit" in b or "quota" in b) and not self.is_post_note_limit

    @property
    def is_post_note_limit(self) -> bool:
        """This POST already has as many AI notes as X allows; our own writing limit is untouched.

        Seen 2026-12-06: 403 "Failed to create a note. The number of AI API notes on this post has reached limit."
        It was read as our daily writing limit, so the run stopped and the post would have been drafted again.
        """
        b = self.body.lower()
        return self.status == 403 and "limit" in b and ("on this post" in b or "for this post" in b)

    @property
    def is_not_authorized_for_post(self) -> bool:
        """X refuses notes on this post for good (seen 2026-12-02: 403 "Not authorized to write note for this post")."""
        b = self.body.lower()
        return self.status == 403 and "not authorized" in b and "post" in b

    @property
    def is_duplicate(self) -> bool:
        b = self.body.lower()
        return "already" in b and "note" in b


class XClient:
    """Live client. Needs X_API_KEY, X_API_KEY_SECRET, X_ACCESS_TOKEN, X_ACCESS_TOKEN_SECRET."""

    def __init__(self, timeout_s: int = 30):
        from requests_oauthlib import OAuth1

        missing = [k for k in ("X_API_KEY", "X_API_KEY_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_TOKEN_SECRET")
                   if not os.getenv(k)]
        if missing:
            raise RuntimeError(f"Missing X credentials in environment: {', '.join(missing)}")
        self.auth = OAuth1(
            os.environ["X_API_KEY"],
            os.environ["X_API_KEY_SECRET"],
            os.environ["X_ACCESS_TOKEN"],
            os.environ["X_ACCESS_TOKEN_SECRET"],
        )
        self.timeout_s = timeout_s
        self.session = requests.Session()

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None,
                 body: Optional[Dict[str, Any]] = None, retries: int = 2) -> Dict[str, Any]:
        for attempt in range(retries + 1):
            try:
                resp = self.session.request(method, API + path, params=params, json=body, auth=self.auth,
                                            timeout=self.timeout_s)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                # 2026-12-16: evaluate_note read timeouts (7 in a week) threw away finished drafts. Calls that
                # create notes pass retries=0, so a timeout there is never resent (it could post a duplicate).
                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
            if resp.status_code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise XApiError(resp.status_code, resp.text, path)
            data = resp.json() if resp.text else {}
            if data.get("errors") and not data.get("data"):
                raise XApiError(resp.status_code, json.dumps(data["errors"]), path)
            return data
        raise XApiError(599, "retries exhausted", path)

    # -- endpoints ------------------------------------------------------------------------------
    def posts_eligible(self, test_mode: bool, max_results: int = 100, pagination_token: Optional[str] = None,
                       post_selection: str = "") -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "test_mode": "true" if test_mode else "false",
            "max_results": max(1, min(100, max_results)),
            "tweet.fields": TWEET_FIELDS,
            "expansions": EXPANSIONS,
            "media.fields": MEDIA_FIELDS,
        }
        if pagination_token:
            params["pagination_token"] = pagination_token
        if post_selection:
            params["post_selection"] = post_selection
        return self._request("GET", "/2/notes/search/posts_eligible_for_notes", params=params)

    def evaluate_note(self, post_id: str, note_text: str) -> Optional[float]:
        data = self._request("POST", "/2/notes/evaluate", body={"post_id": post_id, "note_text": note_text})
        score = (data.get("data") or {}).get("claim_opinion_score")
        return float(score) if score is not None else None

    def create_note(self, post_id: str, text: str, tags: List[MisleadingTag], test_mode: bool) -> str:
        payload = {
            "test_mode": bool(test_mode),
            "post_id": post_id,
            "info": {
                "text": text,
                "classification": "misinformed_or_potentially_misleading",
                "misleading_tags": [t.value if hasattr(t, "value") else str(t) for t in tags],
                "trustworthy_sources": True,
            },
        }
        data = self._request("POST", "/2/notes", body=payload, retries=0)
        return str(data["data"]["id"])

    def get_posts(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Read posts by ID (pay-per-use: $0.005 per post returned; needs X API credits)."""
        if not ids:
            return []
        data = self._request("GET", "/2/tweets", params={
            "ids": ",".join(ids[:100]),
            "tweet.fields": "created_at,author_id,text,note_tweet,lang",
            "expansions": "author_id",
            "user.fields": "username",
        })
        users = {u["id"]: u.get("username") for u in (data.get("includes") or {}).get("users", [])}
        out = []
        for t in data.get("data", []) or []:
            text = (t.get("note_tweet") or {}).get("text") or t.get("text", "")
            out.append({"id": str(t["id"]), "text": text, "created_at": t.get("created_at"),
                        "username": users.get(t.get("author_id"))})
        return out

    def notes_written(self, test_mode: bool, max_notes: int = 200) -> List[Dict[str, Any]]:
        notes: List[Dict[str, Any]] = []
        token = None
        while len(notes) < max_notes:
            params = {
                "test_mode": "true" if test_mode else "false",
                "max_results": min(100, max_notes - len(notes)),
                "note.fields": "id,info,status,test_result",
            }
            if token:
                params["pagination_token"] = token
            data = self._request("GET", "/2/notes/search/notes_written", params=params)
            notes.extend(data.get("data", []))
            token = (data.get("meta") or {}).get("next_token")
            if not token:
                break
        return notes


class FixtureXClient:
    """Offline stand-in used by --dry-run --offline and the unit tests. Never touches the network."""

    def __init__(self, fixture_path: str | Path, claim_opinion_score: float = 0.8):
        self.fixture = json.loads(Path(fixture_path).read_text())
        self.claim_opinion_score = claim_opinion_score
        self.created: List[Dict[str, Any]] = []

    def posts_eligible(self, test_mode: bool, max_results: int = 100, pagination_token: Optional[str] = None,
                       post_selection: str = "") -> Dict[str, Any]:
        return self.fixture

    def evaluate_note(self, post_id: str, note_text: str) -> Optional[float]:
        return self.claim_opinion_score

    def create_note(self, post_id: str, text: str, tags: List[MisleadingTag], test_mode: bool) -> str:
        note_id = str(2000000000000000000 + len(self.created))
        self.created.append({"post_id": post_id, "text": text, "tags": tags, "test_mode": test_mode, "id": note_id})
        return note_id

    def notes_written(self, test_mode: bool, max_notes: int = 200) -> List[Dict[str, Any]]:
        return [{"id": c["id"], "info": {"post_id": c["post_id"], "text": c["text"]}} for c in self.created]

    def get_posts(self, ids: List[str]) -> List[Dict[str, Any]]:
        posts = self.fixture.get("x_posts", {})
        return [posts[i] for i in ids if i in posts]


# ---- parsing -----------------------------------------------------------------------------------

def _parse_post(item: Dict[str, Any], media_by_key: Dict[str, Dict[str, Any]]) -> Post:
    media: List[Media] = []
    for key in (item.get("attachments") or {}).get("media_keys", []) or []:
        m = media_by_key.get(key)
        if m:
            media.append(Media(
                media_key=m.get("media_key", key),
                media_type=m.get("type") or m.get("media_type") or "unknown",
                url=m.get("url"),
                preview_image_url=m.get("preview_image_url"),
                alt_text=m.get("alt_text"),
                height=m.get("height"),
                width=m.get("width"),
                duration_ms=m.get("duration_ms"),
            ))
    text = item.get("text", "")
    long_text = (item.get("note_tweet") or {}).get("text")
    if long_text:
        text = long_text
    urls = []
    for u in ((item.get("entities") or {}).get("urls") or []):
        exp = u.get("unwound_url") or u.get("expanded_url")
        if exp:
            urls.append(exp)
    created = item.get("created_at")
    return Post(
        post_id=str(item["id"]),
        author_id=item.get("author_id"),
        created_at=datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None,
        text=text,
        lang=item.get("lang"),
        possibly_sensitive=bool(item.get("possibly_sensitive", False)),
        media=media,
        urls=urls,
        metrics={k: int(v) for k, v in (item.get("public_metrics") or {}).items() if isinstance(v, (int, float))},
    )


def parse_eligible_response(resp: Dict[str, Any]) -> List[PostWithContext]:
    includes = resp.get("includes") or {}
    media_by_key = {m["media_key"]: m for m in includes.get("media", []) if "media_key" in m}
    posts_by_id = {str(t["id"]): t for t in includes.get("tweets", []) if "id" in t}
    out: List[PostWithContext] = []
    for item in resp.get("data", []) or []:
        try:
            post = _parse_post(item, media_by_key)
        except (KeyError, ValueError):
            continue
        quoted = replied = None
        for ref in item.get("referenced_tweets", []) or []:
            ref_item = posts_by_id.get(str(ref.get("id")))
            if not ref_item:
                continue
            try:
                ref_post = _parse_post(ref_item, media_by_key)
            except (KeyError, ValueError):
                continue
            if ref.get("type") == "quoted" and quoted is None:
                quoted = ref_post
            elif ref.get("type") == "replied_to" and replied is None:
                replied = ref_post
        out.append(PostWithContext(
            post=post,
            quoted_post=quoted,
            in_reply_to_post=replied,
            note_request_suggestions=item.get("note_request_suggestions", []) or [],
            suggested_source_links_with_counts=item.get("suggested_source_links_with_counts", []) or [],
        ))
    return out
