"""Data models shared across the pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MisleadingTag(str, Enum):
    factual_error = "factual_error"
    manipulated_media = "manipulated_media"
    outdated_information = "outdated_information"
    missing_important_context = "missing_important_context"
    disputed_claim_as_fact = "disputed_claim_as_fact"
    misinterpreted_satire = "misinterpreted_satire"
    other = "other"


class Media(BaseModel):
    media_key: str
    media_type: str
    url: Optional[str] = None
    preview_image_url: Optional[str] = None
    alt_text: Optional[str] = None
    height: Optional[int] = None
    width: Optional[int] = None
    duration_ms: Optional[int] = None


class Post(BaseModel):
    post_id: str
    author_id: Optional[str] = None
    created_at: Optional[datetime] = None
    text: str
    lang: Optional[str] = None
    possibly_sensitive: bool = False
    media: List[Media] = Field(default_factory=list)
    urls: List[str] = Field(default_factory=list)
    # public_metrics from the feed (free): impression_count, like_count, retweet_count, reply_count, ...
    metrics: Dict[str, int] = Field(default_factory=dict)


class PostWithContext(BaseModel):
    post: Post
    quoted_post: Optional[Post] = None
    in_reply_to_post: Optional[Post] = None
    # Un-vetted user input from note requesters.
    note_request_suggestions: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_source_links_with_counts: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def has_media(self) -> bool:
        posts = [self.post, self.quoted_post, self.in_reply_to_post]
        return any(p is not None and p.media for p in posts)

    @property
    def request_count_hint(self) -> int:
        total = 0
        for s in self.suggested_source_links_with_counts:
            try:
                total += int(s.get("count", 0))
            except (TypeError, ValueError):
                pass
        return total + len(self.note_request_suggestions)


class Triage(BaseModel):
    """Cheap first-pass decision made without any tools."""

    decision: str  # "RESEARCH" | "SKIP"
    skip_reason: str = ""
    demand: str = ""  # A accuracy dispute | B missing context | C provenance/other
    main_claim: str = ""
    search_queries: List[str] = Field(default_factory=list)
    p_note_needed: float = 0.0
    topic: str = "other"


class SearchResult(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""
    date: Optional[str] = None
    provider: str = ""
    rank: int = 0


class Evidence(BaseModel):
    """A fetched source that returned HTTP 200 and is safe to cite."""

    source_id: int
    url: str
    final_url: str = ""
    domain: str = ""
    title: str = ""
    date: Optional[str] = None
    excerpt: str = ""
    provider: str = ""
    from_suggestion: bool = False


class Draft(BaseModel):
    decision: str  # "WRITE NOTE" | "NO NOTE NEEDED" | "NOT ENOUGH EVIDENCE"
    note_body: str = ""  # note text WITHOUT URLs
    source_ids: List[int] = Field(default_factory=list)
    misleading_tags: List[MisleadingTag] = Field(default_factory=list)
    confidence: float = 0.0
    evidence_quotes: List[Dict[str, Any]] = Field(default_factory=list)
    rationale: str = ""
    saw_media: bool = True  # False when the post has media and the drafting model was not shown it
    follow_up_query: str = ""  # 2026-12-12: with NOT ENOUGH EVIDENCE, one search for the missing fact
    provider: str = ""  # which model in the chain wrote the draft


class Verification(BaseModel):
    supported: bool = False
    addresses_main_claim: bool = False
    opinion_or_speculation: bool = True
    post_is_opinion_satire_or_joke: bool = False
    harassment_risk: bool = False
    note_needed: bool = False
    detail_only: bool = False  # post's main claim true, note corrects only secondary details (2026-12-16)
    note_kind: str = ""  # provenance | fabricated | correction | status | context; "" when missing (2026-12-18)
    p_helpful: float = 0.0
    problems: List[str] = Field(default_factory=list)


class Candidate(BaseModel):
    """A note ready to be gated and possibly submitted."""

    post_id: str
    text: str  # final note text: body + URLs
    body: str
    urls: List[str]
    misleading_tags: List[MisleadingTag]
    draft_confidence: float = 0.0
    verifier_p: float = 0.0
    claim_opinion_score: Optional[float] = None
    triage_p: float = 0.0
    score: float = 0.0
    checks: Dict[str, Any] = Field(default_factory=dict)


class PostOutcome(BaseModel):
    post_id: str
    stage: str  # where the pipeline stopped
    decision: str  # submitted | skipped | refused | error | dry_run | capped
    reason: str = ""
    candidate: Optional[Candidate] = None
    note_id: Optional[str] = None
    cost_usd: float = 0.0
    # 2026-12-12: diagnostics for tuning (drafting model, evidence domains, follow-up search, rewrite)
    details: Dict[str, Any] = Field(default_factory=dict)
