"""The writer pipeline: one run = fetch feed, triage, research, draft, self-check, gate, submit.

Fully automated: no human selects, edits or approves individual notes. Humans (and Claude Code)
change only global code, prompts, thresholds and config, with a dated change log.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import prompts
from .budget import Budget, BudgetExceeded, QuotaExhausted
from .config import Config
from .fetch import is_citable_domain
from .llm import PROVIDER_KEY, SAW_IMAGES_KEY
from .models import (Candidate, Draft, Evidence, MisleadingTag, PostOutcome, PostWithContext, SearchResult,
                     Triage, Verification)
from .store import Store, utc_day
from .textutil import (assemble_note, counted_length, describes_media, domain_of, leads_with_pending_status, lint_note,
                       is_homepage_url, normalise_body, quote_found,
                       snowflake_ms)
from .xapi import XApiError, parse_eligible_response

log = logging.getLogger("cnwriter")

_VALID_TAGS = {t.value for t in MisleadingTag}


@dataclass
class RunContext:
    cfg: Config
    x: Any            # XClient | FixtureXClient
    llm: Any          # ChatLLM | FakeLLM
    search: Any       # SearchClient | FixtureSearch
    fetcher: Any      # Fetcher | FixtureFetcher
    store: Store
    budget: Budget
    test_mode: bool = True
    dry_run: bool = False
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6])
    today: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    exemplars: List[str] = field(default_factory=list)
    # 2026-12-04: optional SHADOW chain (the open-weight bonus chain while Grok writes the live notes). It sees
    # the same posts and evidence after the run's submissions, never submits, and logs to shadow-<day>.jsonl.
    shadow_llm: Any = None
    shadow_queue: List[tuple] = field(default_factory=list)


# ---- quota ----------------------------------------------------------------------------------------

def notes_written_since_api(ctx: RunContext, start_s: float) -> Optional[List[float]]:
    """Authoritative times (s) of our notes since start_s from the API, using the note ID's snowflake time."""
    try:
        notes = ctx.x.notes_written(test_mode=ctx.test_mode, max_notes=100)
    except Exception as e:  # noqa: BLE001 - quota check must never crash the run
        log.warning("notes_written failed: %s", e)
        return None
    out = []
    for note in notes:
        try:
            t = snowflake_ms(note["id"]) / 1000
        except (KeyError, ValueError, TypeError):
            continue
        if t >= start_s:
            out.append(t)
    return sorted(out)


def _window_start(ctx: RunContext) -> float:
    """Live: X's writing limit counts the last 24 h, not the UTC day. 2026-12-16 01:04 UTC: the first note of the
    UTC day went through, the next got 403 "reached your daily limit": the 24 h before held 10 notes.
    Test mode keeps the UTC day."""
    now = time.time()
    if ctx.test_mode:
        return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    return now - float(ctx.cfg.get_path("limits.writer_limit_window_h", 24)) * 3600


def already_noted_post_ids(ctx: RunContext) -> set:
    try:
        notes = ctx.x.notes_written(test_mode=ctx.test_mode, max_notes=300)
    except Exception:  # noqa: BLE001
        return set()
    return {str((n.get("info") or {}).get("post_id")) for n in notes if (n.get("info") or {}).get("post_id")}


def remaining_quota(ctx: RunContext, info: Optional[Dict[str, Any]] = None) -> int:
    lim = ctx.cfg.get_path
    daily = int(lim("limits.test_mode_daily_cap", 60)) if ctx.test_mode else min(
        int(lim("limits.competition_daily_cap", 65)), int(lim("limits.writer_daily_limit", 10)))
    start = _window_start(ctx)
    times_local = ctx.store.note_times_since(start, ctx.test_mode)
    times_api = None if ctx.dry_run else notes_written_since_api(ctx, start)
    times = times_api if (times_api is not None and len(times_api) >= len(times_local)) else times_local
    used = len(times)
    if info is not None:
        info["notes_in_window"] = used
        if used >= daily and times and not ctx.test_mode:
            # the slot that frees first: the (used - daily + 1)-th oldest note leaves the window
            free_at = times[used - daily] + float(lim("limits.writer_limit_window_h", 24)) * 3600
            info["next_slot_utc"] = datetime.fromtimestamp(free_at, timezone.utc).strftime("%Y-%m-%dT%H:%M")
    per_run = lim("limits.per_run_note_cap_test", None) if ctx.test_mode else None
    return max(0, min(daily - used, int(per_run or lim("limits.per_run_note_cap", 5))))


def metered_run_allowance(ctx: RunContext) -> Optional[int]:
    """Live mode: share today's metered search ration over the hourly runs left in the UTC day.

    2026-11-29: the first live run used the whole day's ration by 09:00 SGT, so later runs could not
    research the posts that arrived during the day (notes written 1-6 h after a post do best). Only
    a fraction of hourly runs happen (the Mac sleeps), so the share is ration / (hours left x awake
    fraction). Unused ration rolls forward within the day, so late runs may spend more.
    """
    g = ctx.cfg.get_path
    s = ctx.search
    if ctx.test_mode or not g("search.spread_live", True) or not hasattr(s, "metered_left_today"):
        return None
    left = s.metered_left_today()
    if left == float("inf"):
        return None
    now = datetime.now(timezone.utc)
    hours_left = 24.0 - (now.hour + now.minute / 60.0)
    # 2026-12-04: runs every 20 min (3 an hour), so each run gets a third of the old hourly share
    runs_left = max(1.0, hours_left * float(g("search.runs_per_hour", 1)) * float(g("search.spread_awake_fraction", 0.5)))
    floor = int(g("search.metered_per_run_live_min", 4))
    return max(0, min(int(left), max(floor, math.ceil(left / runs_left))))


def post_age_h(p: PostWithContext) -> float:
    ts = p.post.created_at.timestamp() if p.post.created_at else snowflake_ms(p.post.post_id) / 1000
    return max(0.0, (datetime.now(timezone.utc).timestamp() - ts) / 3600)


def research_priority(ctx: RunContext, p: PostWithContext, t: Triage) -> float:
    """Order for spending research: triage p, nudged towards fresh, widely seen posts (2026-12-04).

    Organisers' tips: notes on posts under ~8 h old and on posts with engagement get more ratings, so they
    reach Helpful more often. The nudges are small next to p, which stays the main signal.
    """
    g = ctx.cfg.get_path
    prio = t.p_note_needed
    imp = p.post.metrics.get("impression_count")
    if imp is not None:
        centre = float(g("feed.priority_engagement_centre", 5.0))   # 100K views (feed median ~200K, 4 Dec)
        prio += float(g("feed.priority_engagement_weight", 0.03)) * max(-2.0, min(2.0, math.log10(imp + 1) - centre))
    prio -= float(g("feed.priority_age_per_h", 0.005)) * max(0.0, post_age_h(p) - 6.0)
    return prio


# ---- stages ---------------------------------------------------------------------------------------

def prefilter(ctx: RunContext, p: PostWithContext, noted: set) -> Optional[str]:
    g = ctx.cfg.get_path
    if p.post.post_id in noted:
        return "already_noted"
    st = ctx.store.post_status(p.post.post_id)
    seen = ("submitted", "skipped", "refused") + (("dry_run",) if ctx.dry_run else ())
    if st and st["decision"] in seen:
        return f"seen:{st['decision']}"
    if (st and st["decision"] == "recheck" and st.get("reason") != "no_search_quota"
            and int(st.get("attempts") or 0) >= 3):  # waiting for search quota does not use up retries
        return "seen:recheck_limit"
    if g("feed.skip_possibly_sensitive", True) and (
            p.post.possibly_sensitive or (p.quoted_post and p.quoted_post.possibly_sensitive)):
        return "possibly_sensitive"
    langs = (g("feed.languages_test", []) if ctx.test_mode else g("feed.languages", ["en"])) or []
    if langs and p.post.lang and p.post.lang not in langs and p.post.lang not in ("und", "zxx", "qme", "qam"):
        return f"lang:{p.post.lang}"
    max_age = float(g("feed.max_post_age_hours_test", 96) if ctx.test_mode else g("feed.max_post_age_hours", 48))
    try:
        age_h = (time.time() * 1000 - snowflake_ms(p.post.post_id)) / 3.6e6
        if age_h > max_age:
            return f"too_old:{age_h:.0f}h"
    except ValueError:
        pass
    if not p.post.text.strip() and not p.has_media:
        return "empty"
    return None


def image_urls(ctx: RunContext, p: PostWithContext) -> List[str]:
    # 2026-12-05: passed even when the first provider has no vision. Each provider attaches the images only if it
    # can see them, and otherwise adds a notice that the media is not shown (llm.NO_VISION_NOTICE).
    urls = []
    for post in (p.post, p.quoted_post):
        if not post:
            continue
        for m in post.media:
            u = m.url if m.media_type == "photo" else m.preview_image_url
            if u:
                urls.append(u)
    return urls[:4]


def triage(ctx: RunContext, p: PostWithContext) -> Triage:
    raw = ctx.llm.complete_json("triage", prompts.SYSTEM, prompts.triage_prompt(p, ctx.today), image_urls(ctx, p))
    t = Triage(
        decision=str(raw.get("decision", "SKIP")).upper().strip(),
        skip_reason=str(raw.get("skip_reason", ""))[:200],
        demand=str(raw.get("demand", ""))[:2],
        main_claim=str(raw.get("main_claim", ""))[:400],
        search_queries=[str(q)[:150] for q in (raw.get("search_queries") or []) if str(q).strip()][:4],
        p_note_needed=_num(raw.get("p_note_needed"), 0.0),
        topic=str(raw.get("topic", "other"))[:30].lower(),
    )
    return t


def _num(v: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


def _rank_results(ctx: RunContext, results: List[SearchResult]) -> List[SearchResult]:
    avoid = ctx.cfg.get_path("fetch.avoid_domains", []) or []
    prefer = set(ctx.cfg.get_path("fetch.prefer_domains", []) or [])
    seen = set()
    scored = []
    for r in results:
        url = r.url.split("#")[0]
        if url in seen or not url.startswith("http") or not is_citable_domain(url, avoid):
            continue
        seen.add(url)
        d = domain_of(url)
        base = 0.0
        if r.provider == "factcheck":
            base += 3.0
        if r.provider == "post_link":
            base += 1.0  # 2026-12-12: the page the post itself links to (often the article it misreports)
        if d in prefer or any(d.endswith("." + x) for x in prefer):
            base += 2.0
        if d.endswith(".gov") or d.endswith(".mil") or d.endswith(".edu"):
            base += 1.5
        if r.provider == "wikipedia" or d.endswith("wikipedia.org"):
            base -= 1.0  # background only: often off-topic for breaking claims
        base -= 0.15 * r.rank
        scored.append((base, r))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored]


def research(ctx: RunContext, p: PostWithContext, t: Triage) -> tuple[List[Evidence], str]:
    """Free sources first, metered search only when still thin. Returns (evidence, metered_status).

    metered_status: "not_needed" (free sources were enough), "used", "quota" (wanted, but no metered
    allowance left this run or day) or "low_p" (wanted, but triage p is below search.min_triage_p_for_metered).
    With "quota" or "low_p" and only thin free results, no evidence is returned, so the post is deferred
    or skipped instead of being drafted (and refused for good) on off-topic Wikipedia pages (2026-11-29).
    """
    g = ctx.cfg.get_path
    n_q = int(g("search.queries_per_post", 3))
    n_r = int(g("search.results_per_query", 6))
    results: List[SearchResult] = []
    queries = t.search_queries[:n_q] or ([t.main_claim] if t.main_claim else [])
    # 1) unmetered free sources for every query (Wikipedia, GDELT news, Fact Check Tools)
    lang = (p.post.lang or "en").lower()
    for q in queries:
        results += ctx.search.search_free(q, n_r, lang=lang)
    if t.main_claim:
        results += ctx.search.search_factchecks(t.main_claim[:200], 4, lang=lang)
    # Requesters' suggested links that are not X posts (X post reads cost money and need pay-per-use).
    for s in p.note_request_suggestions:
        link = s.get("source_link") or s.get("url")
        if link and "x.com/" not in link and "twitter.com/" not in link:
            results.append(SearchResult(url=link, title="(suggested by note requester)", provider="suggestion", rank=3))
    # 2026-12-12: pages the post (or the post it quotes) links to; free, and often the article the post misreports.
    # They are fetched with the other results but never count as "enough" and never unlock drafting on their own.
    own = list(p.post.urls) + (list(p.quoted_post.urls) if p.quoted_post else [])
    for link in own[: int(g("research.max_post_links", 3))]:
        if link:
            results.append(SearchResult(url=link, title="(linked in the post)", provider="post_link", rank=1))

    # 2) metered free tiers (Serper one-time 2,500, Tavily 1,000/month) only when still thin, and only for
    #    posts triage rates likely enough to need a note (every submitted note so far had p >= 0.7).
    min_cands = int(g("search.min_candidates_before_metered", 4))

    def enough() -> bool:
        # Wikipedia hits are often off-topic: only news/web/fact-check results count as "enough"
        # (requester suggestions are unverified, so they do not count either; it matches the old order)
        return len([r for r in _rank_results(ctx, results)
                    if r.provider not in ("wikipedia", "suggestion", "post_link")]) >= min_cands

    status = "not_needed"
    if not enough():
        bar = float(g("search.min_triage_p_for_metered", 0.0))
        # 2026-12-07: per-chain floor; the free_bonus triage model scores p higher than Grok (see config)
        by_chain = g("search.min_triage_p_for_metered_by_chain", {}) or {}
        if ctx.cfg.profile_name in by_chain:
            bar = max(bar, float(by_chain[ctx.cfg.profile_name]))
        if t.topic in (g("gates.risky_topics", []) or []):
            bar = max(bar, float(g("search.min_triage_p_for_metered_risky", bar)))
        if t.topic in (g("gates.fan_topics", []) or []):  # 2026-12-19: see config
            bar = max(bar, float(g("search.min_triage_p_for_metered_fan", bar)))
        if lang != "en":  # 2026-12-04: other languages are new in live mode, so they start at the stricter bar
            bar = max(bar, float(g("search.min_triage_p_for_metered_non_en", bar)))
        if t.p_note_needed < bar:
            status = "low_p"
        else:
            for q in queries[: int(g("search.metered_queries_per_post", 1))]:
                if enough():
                    break
                avail = getattr(ctx.search, "metered_available", None)
                if avail is not None and not avail():
                    status = "quota" if status == "not_needed" else status
                    break
                results += ctx.search.search_metered(q, n_r)
                status = "used"
    if status in ("quota", "low_p") and not any(r.provider in ("factcheck", "suggestion") for r in results):
        return [], status

    ranked = _rank_results(ctx, results)
    max_pages = int(g("fetch.max_pages_per_post", 5))
    max_chars = int(g("fetch.max_chars_per_page", 5000))
    candidates = ranked[: max_pages * 2]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda r: (r, ctx.fetcher.fetch(r.url)), candidates))
    evidence: List[Evidence] = read_suggested_x_posts(ctx, p)
    for r, page in pages:
        if page.get("status") != 200:
            continue
        text = page.get("text") or ""
        if len(text) < 200 and len(r.snippet) < 80:
            continue
        excerpt = _best_excerpt(text, t, max_chars) if text else r.snippet
        if r.snippet and r.snippet not in excerpt:
            excerpt = f"(search snippet) {r.snippet}\n{excerpt}"
        evidence.append(Evidence(
            source_id=len(evidence) + 1, url=r.url, final_url=page.get("final_url") or r.url,
            domain=domain_of(page.get("final_url") or r.url), title=(page.get("title") or r.title)[:200],
            date=page.get("date") or r.date, excerpt=excerpt[:max_chars], provider=r.provider,
            from_suggestion=r.provider == "suggestion"))
        if len(evidence) >= max_pages:
            break
    return evidence, status


def follow_up_evidence(ctx: RunContext, p: PostWithContext, t: Triage, query: str,
                       evidence: List[Evidence]) -> tuple[List[Evidence], bool]:
    """2026-12-12: one more search for the fact the drafter said was missing (NOT ENOUGH EVIDENCE was the most common
    refusal on the free chain: 37 of about 150 new posts on 11-12 Dec). Free sources first, then one metered query if
    this run's allowance has any left. New pages are appended after the existing sources, which keep their numbers.
    Returns (evidence, used_metered)."""
    g = ctx.cfg.get_path
    n_r = int(g("search.results_per_query", 6))
    lang = (p.post.lang or "en").lower()
    results: List[SearchResult] = ctx.search.search_free(query, n_r, lang=lang)
    results += ctx.search.search_factchecks(query[:200], 4, lang=lang)
    used = False
    avail = getattr(ctx.search, "metered_available", None)
    if g("research.follow_up_metered", True) and (avail is None or avail()):
        results += ctx.search.search_metered(query, n_r)
        used = True
    have = {e.url for e in evidence} | {e.final_url for e in evidence if e.final_url}
    ranked = [r for r in _rank_results(ctx, results) if r.url not in have and r.provider != "wikipedia"]
    max_new = int(g("research.follow_up_max_pages", 2))
    max_chars = int(g("fetch.max_chars_per_page", 5000))
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda r: (r, ctx.fetcher.fetch(r.url)), ranked[: max_new * 3]))
    out = list(evidence)
    added = 0
    for r, page in pages:
        if added >= max_new:
            break
        if page.get("status") != 200:
            continue
        text = page.get("text") or ""
        if len(text) < 200 and len(r.snippet) < 80:
            continue
        excerpt = _best_excerpt(text, t, max_chars) if text else r.snippet
        if r.snippet and r.snippet not in excerpt:
            excerpt = f"(search snippet) {r.snippet}\n{excerpt}"
        out.append(Evidence(
            source_id=len(out) + 1, url=r.url, final_url=page.get("final_url") or r.url,
            domain=domain_of(page.get("final_url") or r.url), title=(page.get("title") or r.title)[:200],
            date=page.get("date") or r.date, excerpt=excerpt[:max_chars], provider=r.provider,
            from_suggestion=r.provider == "suggestion"))
        added += 1
    return out, used


_X_STATUS_RE = __import__("re").compile(r"(?:twitter\.com|x\.com)/(\w+)/status(?:es)?/(\d+)")


def read_suggested_x_posts(ctx: RunContext, p: PostWithContext) -> List[Evidence]:
    """Read X posts that note requesters suggested as sources (pay-per-use X reads, off by default).

    The top AI writers cite x.com posts in 24% of notes (often the original media or an official
    account). We only cite an X post we have actually read through the API.
    """
    g = ctx.cfg.get_path
    if not g("x_reads.enabled", False) or not hasattr(ctx.x, "get_posts"):
        return []
    links = [s.get("url", "") for s in sorted(p.suggested_source_links_with_counts,
                                                key=lambda s: -_safe_int(s.get("count")))]
    links += [s.get("source_link") or "" for s in p.note_request_suggestions]
    ids, seen = [], set()
    for link in links:
        m = _X_STATUS_RE.search(link or "")
        if m and m.group(2) not in seen and m.group(2) != p.post.post_id:
            seen.add(m.group(2))
            ids.append(m.group(2))
    ids = ids[: int(g("x_reads.max_reads_per_post", 5))]
    if not ids:
        return []
    price = float(g("x_reads.price_per_read", 0.005)) * len(ids)
    category = "x_reads_credits" if g("x_reads.billing", "credits") == "credits" else "x_reads"
    reserved = ctx.budget.reserve(category, price)
    got: List[Dict[str, Any]] = []
    try:
        got = ctx.x.get_posts(ids)
    except Exception as e:  # noqa: BLE001
        log.warning("x reads failed: %s", e)
    finally:
        ctx.budget.settle(category, reserved, float(g("x_reads.price_per_read", 0.005)) * len(got), "get_posts")
    out = []
    for t in got:
        user = t.get("username") or "i"
        out.append(Evidence(source_id=len(out) + 1, url=f"https://x.com/{user}/status/{t['id']}",
                            final_url=f"https://x.com/{user}/status/{t['id']}", domain="x.com",
                            title=f"X post by @{user}", date=(t.get("created_at") or "")[:10] or None,
                            excerpt=t.get("text", "")[:2000], provider="x_read", from_suggestion=True))
    return out


def _best_excerpt(text: str, t: Triage, max_chars: int) -> str:
    """Keep the paragraphs that share the most words with the claim and queries."""
    if len(text) <= max_chars:
        return text
    words = {w.lower().strip(".,:;!?\"'()") for w in (t.main_claim + " " + " ".join(t.search_queries)).split()}
    words = {w for w in words if len(w) > 3}
    paras = [x for x in text.split("\n") if x.strip()]
    scored = sorted(range(len(paras)), key=lambda i: -sum(1 for w in words if w in paras[i].lower()))
    keep, total = set(), 0
    for i in scored:
        if total + len(paras[i]) > max_chars:
            continue
        keep.add(i)
        total += len(paras[i])
    return "\n".join(paras[i] for i in sorted(keep))


def draft(ctx: RunContext, p: PostWithContext, t: Triage, evidence: List[Evidence]) -> Draft:
    target = int(ctx.cfg.get_path("gates.target_chars", 250))
    raw = ctx.llm.complete_json("draft", prompts.SYSTEM,
                                prompts.draft_prompt(p, t.main_claim, evidence, ctx.today, target, ctx.exemplars),
                                image_urls(ctx, p))
    tags = [MisleadingTag(x) for x in (raw.get("misleading_tags") or []) if x in _VALID_TAGS]
    ids = []
    for i in raw.get("source_ids") or []:
        try:
            ids.append(int(i))
        except (TypeError, ValueError):
            pass
    return Draft(
        decision=str(raw.get("decision", "NOT ENOUGH EVIDENCE")).upper().strip(),
        note_body=str(raw.get("note", "") or ""),
        source_ids=ids,
        misleading_tags=tags,
        confidence=_num(raw.get("confidence"), 0.0),
        evidence_quotes=[q for q in (raw.get("evidence_quotes") or []) if isinstance(q, dict)],
        rationale=str(raw.get("rationale", ""))[:300],
        saw_media=bool(raw.get(SAW_IMAGES_KEY, False)) if p.has_media else True,  # no image URLs: not seen
        follow_up_query=str(raw.get("follow_up_query") or "").strip()[:150],
        provider=str(raw.get(PROVIDER_KEY, "")),
    )


def verify(ctx: RunContext, p: PostWithContext, body: str, cited: List[Evidence]) -> Verification:
    raw = ctx.llm.complete_json("verify", prompts.SYSTEM, prompts.verify_prompt(p, body, cited))
    return Verification(
        supported=bool(raw.get("supported", False)),
        addresses_main_claim=bool(raw.get("addresses_main_claim", False)),
        opinion_or_speculation=bool(raw.get("opinion_or_speculation", True)),
        post_is_opinion_satire_or_joke=bool(raw.get("post_is_opinion_satire_or_joke", False)),
        harassment_risk=bool(raw.get("harassment_risk", False)),
        note_needed=bool(raw.get("note_needed", False)),
        detail_only=_is(raw.get("detail_only"), True),
        note_kind=_note_kind(raw.get("note_kind")),
        p_helpful=_num(raw.get("p_helpful"), 0.0),
        problems=[str(x)[:200] for x in (raw.get("problems") or [])][:5],
    )


NOTE_KINDS = ("provenance", "fabricated", "correction", "status", "context")


def _note_kind(v: Any) -> str:
    k = str(v or "").strip().lower()
    return k if k in NOTE_KINDS else ""


def fan_topic_block(ctx: RunContext, t: Triage, v: Verification) -> Optional[str]:
    """Refusal reason for a note on a fan topic (gates.fan_topics) whose main point is not one of
    gates.fan_topic_kinds, else None. A missing or unknown note_kind blocks on these topics.

    2026-12-18: 3 of our 4 Not Helpful notes were on entertainment or sports posts (Vasco loan status, Netflix "300
    titles" counter-example, Avengers runtime "2.5 h, not 3h45"), and 0 of 10 provenance notes on those topics were.
    """
    if not gate(ctx, "fan_topics_provenance_only", True):
        return None
    if t.topic not in (gate(ctx, "fan_topics", []) or []):
        return None
    if v.note_kind in (gate(ctx, "fan_topic_kinds", ["provenance", "fabricated"]) or []):
        return None
    return f"verify:fan_topic:{t.topic}:{v.note_kind or 'unknown'}"


def _is(v: Any, want: bool) -> bool:
    """True only when the model explicitly answered `want` (a bool or "true"/"false"); missing values never match."""
    if isinstance(v, bool):
        return v is want
    return isinstance(v, str) and v.strip().lower() == ("true" if want else "false")


def misses_requested_point(ctx: RunContext, p: PostWithContext, body: str) -> Optional[str]:
    """The requesters' concern when the note neither addresses it nor corrects the post's own main claim, else None.
    Fails open: an error or an unclear answer lets the note through to the remaining checks."""
    try:
        raw = ctx.llm.complete_json("verify", prompts.SYSTEM, prompts.concern_prompt(p, body))
    except Exception as e:  # noqa: BLE001 - a supplementary check must not stop the run
        log.warning("concern check failed for %s: %s", p.post.post_id, e)
        return None
    if _is(raw.get("concern_is_specific"), True) and _is(raw.get("addresses_concern"), False) \
            and _is(raw.get("corrects_main_claim"), False):
        return str(raw.get("concern") or "unnamed").replace("\n", " ")
    return None


def build_candidate(ctx: RunContext, p: PostWithContext, t: Triage, d: Draft,
                    evidence: List[Evidence]) -> tuple[Optional[Candidate], str]:
    """Deterministic checks plus the LLM verifier and X's evaluate_note. Returns (candidate, reason)."""
    g = ctx.cfg.get_path
    target = int(g("gates.target_chars", 250))
    if d.decision != "WRITE NOTE":
        return None, f"draft:{d.decision}:{d.rationale[:160]}"
    if d.confidence < float(gate(ctx, "min_draft_confidence", 0.65)):
        return None, f"low_draft_confidence:{d.confidence:.2f}"
    if not d.misleading_tags:
        return None, "no_tags"
    by_id = {e.source_id: e for e in evidence}
    cited = []
    for i in d.source_ids:
        # 2026-12-13: one link per site. The Vasco note (CRNH) cited the same dongqiudi story twice (de and en pages),
        # which looks like two sources but is one.
        if i in by_id and domain_of(by_id[i].final_url or by_id[i].url) not in {domain_of(e.final_url or e.url) for e in cited}:
            cited.append(by_id[i])
    if gate(ctx, "drop_homepage_sources", True):
        # 2026-12-15: a front page cannot back a specific claim; drop it, and refuse a note left with no other source
        n_before = len(cited)
        cited = [e for e in cited if not is_homepage_url(e.final_url or e.url)]
        if n_before and not cited:
            return None, "homepage_sources_only"
    cited = cited[: int(g("gates.max_sources_cited", 2))]
    if not cited:
        return None, "no_valid_source_ids"

    # Quote check: at least one quote must be found verbatim in a cited (or any) fetched source.
    if g("gates.require_quote_match", True):
        matched = False
        for q in d.evidence_quotes:
            src = by_id.get(_safe_int(q.get("source_id")))
            if src and quote_found(str(q.get("quote", "")), src.excerpt):
                matched = True
                break
        if not matched:
            return None, "quote_not_found_in_source"

    body = normalise_body(d.note_body)
    urls = [e.final_url or e.url for e in cited]
    ok, problems = lint_note(body, urls, target)
    for _ in range(2):
        if not any(pr.startswith(("too_long", "over_target")) for pr in problems):
            break
        raw = ctx.llm.complete_json("draft", prompts.SYSTEM,
                                    prompts.shorten_prompt(body, target - 20, counted_length(assemble_note(body, urls))))
        body = normalise_body(str(raw.get("note", body)))
        ok, problems = lint_note(body, urls, target)
    if not ok:
        return None, "lint:" + ",".join(problems)
    # 2026-12-05: a model that never saw the post's photo or video must not say what it shows (the shadow chain's
    # Groq Qwen, which has no vision, wrote "The images show ..." about images it was never given).
    if p.has_media and not d.saw_media and gate(ctx, "block_unseen_media_claims", True) and describes_media(body):
        return None, "media_claim_without_vision"
    if gate(ctx, "block_pending_status_notes", True) and leads_with_pending_status(body):
        return None, "pending_status_note"  # 2026-12-13: see textutil.leads_with_pending_status

    v = verify(ctx, p, body, cited)
    if not v.supported:
        return None, "verify:unsupported"
    soft = bool(gate(ctx, "soft_verifier", False))
    penalty = 0.0
    if not v.addresses_main_claim:
        if not soft:
            return None, "verify:misses_main_claim"
        penalty += float(gate(ctx, "soft_verifier_penalty", 0.12))
    if v.opinion_or_speculation:
        return None, "verify:opinion_or_speculation"
    if v.post_is_opinion_satire_or_joke:
        if not soft:
            return None, "verify:post_is_opinion_or_satire"
        penalty += float(gate(ctx, "soft_verifier_penalty", 0.12))
    if v.harassment_risk:
        return None, "verify:harassment_risk"
    if not v.note_needed:
        return None, "verify:note_not_needed"  # mining: #1 Not Helpful reason on AI notes
    if v.detail_only and gate(ctx, "block_detail_only_notes", True):
        return None, "verify:detail_only"  # 2026-12-16 (user OK): true post, note fixes only side details
    fan = fan_topic_block(ctx, t, v)
    if fan is not None:
        return None, fan
    if v.p_helpful < float(gate(ctx, "min_verifier_p", 0.6)):
        return None, f"verify:low_p:{v.p_helpful:.2f}"
    # 2026-12-07 (user OK): the note must answer what the requesters flagged, unless it corrects the post's own main
    # claim. Live note 2129815646137708712: both requests said the photo was taken from another account, and the
    # note only said the quoted deal had since expired.
    if gate(ctx, "require_addresses_requests", True) and prompts.request_texts(p):
        missed = misses_requested_point(ctx, p, body)
        if missed is not None:
            return None, f"concern:misses_requested_point:{missed[:120]}"

    # 2026-11-29 (going live): refuse notes whose ONLY sources are video/social/blog hosts. The live dry run
    # drafted a note citing just a YouTube Short; raters tend to mark such sourcing Not Helpful (CRNH lowers WL).
    weak = gate(ctx, "weak_source_domains", []) or []
    if weak and urls and all(any(domain_of(u) == w or domain_of(u).endswith("." + w) for w in weak) for u in urls):
        return None, "weak_sources_only"

    # Every cited URL must return 200 right now (X's UrlValidity check). X posts we read through the
    # API are exempt: x.com serves a JS shell to plain HTTP clients, and X checks its own links.
    for e, u in zip(cited, urls):
        if e.provider == "x_read":
            continue
        if not ctx.fetcher.url_ok(u):
            return None, f"url_not_200:{u[:80]}"

    text = assemble_note(body, urls)
    cos = _evaluate(ctx, p, text)
    thr = float(gate(ctx, "min_claim_opinion_score", 0.0))
    first_cos = None
    if cos is not None and cos < thr:
        # 2026-12-12: one rewrite of the same facts when the score is low but not hopeless; every check runs again
        rw = None
        if gate(ctx, "rewrite_on_low_claim_opinion", False) and cos >= float(gate(ctx, "rewrite_min_claim_opinion", -2.5)):
            rw = rewrite_for_claim_opinion(ctx, p, t, body, cited, urls, target, thr)
        if rw is None:
            return None, f"claim_opinion_low:{cos:.3f}"
        first_cos = cos
        body, text, cos, v = rw

    score = 0.35 * v.p_helpful + 0.25 * d.confidence + 0.15 * t.p_note_needed + 0.25 * (cos if cos is not None else 0.5)
    score -= penalty
    if len({domain_of(u) for u in urls}) >= 2:
        score += 0.05  # mining: 2+ independent links cut the Not Helpful rate by more than half
    cand = Candidate(post_id=p.post.post_id, text=text, body=body, urls=urls, misleading_tags=d.misleading_tags,
                     draft_confidence=d.confidence, verifier_p=v.p_helpful, claim_opinion_score=cos,
                     triage_p=t.p_note_needed, score=round(score, 4),
                     checks={"lint": problems, "chars": counted_length(text), "demand": t.demand, "topic": t.topic,
                             "domains": [domain_of(u) for u in urls], "rationale": d.rationale,
                             "claim_opinion_before_rewrite": first_cos})
    min_score = float(gate(ctx, "min_final_score", 0.55))
    if t.topic in (g("gates.risky_topics", []) or []):
        min_score += float(g("gates.risky_topic_extra", 0.10))  # mining: lowest CRH, highest CRNH topics
    if score < min_score:
        return None, f"low_final_score:{score:.2f}<{min_score:.2f}:{t.topic}"
    return cand, "ok"


def _evaluate(ctx: RunContext, p: PostWithContext, text: str) -> Optional[float]:
    try:
        return ctx.x.evaluate_note(p.post.post_id, text)
    except XApiError as e:
        log.warning("evaluate_note failed for %s: %s", p.post.post_id, e)
        return None


def rewrite_for_claim_opinion(ctx: RunContext, p: PostWithContext, t: Triage, body: str, cited: List[Evidence],
                              urls: List[str], target: int, thr: float) -> Optional[tuple]:
    """Rewrite a note that X's evaluate endpoint scored below `thr`, then re-run lint, the media rule, the verifier,
    the requesters' concern check and evaluate. Returns (body, text, score, verification) or None."""
    raw = ctx.llm.complete_json("draft", prompts.SYSTEM, prompts.rewrite_prompt(p, t.main_claim, body, cited, target),
                                image_urls(ctx, p))
    new = normalise_body(str(raw.get("note") or ""))
    if not new or new == body:
        return None
    ok, problems = lint_note(new, urls, target)
    if not ok and any(pr.startswith(("too_long", "over_target")) for pr in problems):
        raw2 = ctx.llm.complete_json("draft", prompts.SYSTEM,
                                     prompts.shorten_prompt(new, target - 20, counted_length(assemble_note(new, urls))))
        new = normalise_body(str(raw2.get("note", new)))
        ok, problems = lint_note(new, urls, target)
    if not ok:
        return None
    saw = bool(raw.get(SAW_IMAGES_KEY, False)) if p.has_media else True
    if p.has_media and not saw and gate(ctx, "block_unseen_media_claims", True) and describes_media(new):
        return None
    if gate(ctx, "block_pending_status_notes", True) and leads_with_pending_status(new):
        return None
    v = verify(ctx, p, new, cited)
    if not (v.supported and v.addresses_main_claim and not v.opinion_or_speculation and not v.harassment_risk
            and not v.post_is_opinion_satire_or_joke and v.note_needed
            and not (v.detail_only and gate(ctx, "block_detail_only_notes", True))
            and fan_topic_block(ctx, t, v) is None
            and v.p_helpful >= float(gate(ctx, "min_verifier_p", 0.6))):
        return None
    if gate(ctx, "require_addresses_requests", True) and prompts.request_texts(p) \
            and misses_requested_point(ctx, p, new) is not None:
        return None
    text = assemble_note(new, urls)
    cos = _evaluate(ctx, p, text)
    if cos is None or cos < thr:
        return None
    return new, text, cos, v


def gate(ctx: "RunContext", key: str, default: Any) -> Any:
    """gates.<key>, overridden by gates_test.<key> in test mode."""
    if ctx.test_mode:
        v = ctx.cfg.get_path(f"gates_test.{key}")
        if v is not None:
            return v
    return ctx.cfg.get_path(f"gates.{key}", default)


def _safe_int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return -1


# ---- orchestration --------------------------------------------------------------------------------

def fetch_feed(ctx: RunContext) -> List[PostWithContext]:
    g = ctx.cfg.get_path
    posts: List[PostWithContext] = []
    token = None
    pages = int(g("feed.max_pages_test", 10) if ctx.test_mode else g("feed.max_pages", 2))
    selection = (g("feed.post_selection_test", "") if ctx.test_mode else g("feed.post_selection", "")) or ""
    for _ in range(pages):
        resp = ctx.x.posts_eligible(test_mode=ctx.test_mode, max_results=int(g("feed.max_results", 100)),
                                    pagination_token=token, post_selection=selection)
        posts += parse_eligible_response(resp)
        token = (resp.get("meta") or {}).get("next_token")
        if not token:
            break
    return posts


def process_post(ctx: RunContext, p: PostWithContext, t: Triage) -> PostOutcome:
    pid = p.post.post_id
    try:
        evidence, metered = research(ctx, p, t)
        if not evidence:
            if metered == "quota":
                # metered search was unavailable (daily ration or per-run allowance): retry in a later run (2026-11-27)
                ctx.store.mark_post(pid, "research", "recheck", "no_search_quota")
                return PostOutcome(post_id=pid, stage="research", decision="recheck", reason="no_search_quota")
            if metered == "low_p":
                # 2026-11-29: metered search is kept for posts triage rates likely to need a note
                reason = f"low_p_thin_free_evidence:{t.p_note_needed:.2f}"
                ctx.store.mark_post(pid, "research", "skipped", reason)
                return PostOutcome(post_id=pid, stage="research", decision="skipped", reason=reason)
            ctx.store.mark_post(pid, "research", "refused", "no_citable_evidence")
            return PostOutcome(post_id=pid, stage="research", decision="refused", reason="no_citable_evidence")
        d = draft(ctx, p, t, evidence)
        details: Dict[str, Any] = {"drafter": d.provider, "n_evidence": len(evidence), "metered": metered,
                                   "domains": sorted({e.domain for e in evidence})[:8]}
        g = ctx.cfg.get_path
        if (d.decision == "NOT ENOUGH EVIDENCE" and d.follow_up_query and g("research.follow_up", False)
                and t.p_note_needed >= float(g("research.follow_up_min_p", 0.8))):
            more, used = follow_up_evidence(ctx, p, t, d.follow_up_query, evidence)
            details.update(follow_up=d.follow_up_query, follow_up_metered=used, follow_up_new=len(more) - len(evidence))
            if len(more) > len(evidence):
                evidence = more
                d = draft(ctx, p, t, evidence)
                details.update(drafter2=d.provider, decision2=d.decision)
        cand, reason = build_candidate(ctx, p, t, d, evidence)
        if ctx.shadow_llm is not None:
            ctx.shadow_queue.append(("draft", p, t, evidence, {"reason": reason, "text": cand.text if cand else None,
                                                               "score": cand.score if cand else None}))
        if cand is None:
            ctx.store.mark_post(pid, "gate", "refused", reason)
            return PostOutcome(post_id=pid, stage="gate", decision="refused", reason=reason, details=details)
        cand.checks.update({k: v for k, v in details.items() if k != "domains"})
        return PostOutcome(post_id=pid, stage="candidate", decision="candidate", reason="ok", candidate=cand)
    except (BudgetExceeded, QuotaExhausted):
        raise
    except Exception as e:  # noqa: BLE001 - one bad post must not kill the run
        log.exception("post %s failed", pid)
        return PostOutcome(post_id=pid, stage="error", decision="error", reason=str(e)[:300])


_OUT_OF_TIME = "run_time_budget"


def run_once(ctx: RunContext, max_posts: Optional[int] = None) -> Dict[str, Any]:
    g = ctx.cfg.get_path
    t0 = time.time()
    summary: Dict[str, Any] = {"run_id": ctx.run_id, "test_mode": ctx.test_mode, "dry_run": ctx.dry_run,
                               "profile": ctx.cfg.profile_name, "outcomes": []}
    quota = remaining_quota(ctx, summary)
    summary["quota_at_start"] = quota
    if quota <= 0:
        summary["stopped"] = "daily note cap reached"
        summary["seconds"] = round(time.time() - t0, 1)
        _write_log(ctx, summary)  # 2026-12-16: capped runs left no log line, which hid why the night was quiet
        return summary

    posts = fetch_feed(ctx)
    summary["feed_size"] = len(posts)
    noted = set() if ctx.dry_run else already_noted_post_ids(ctx)
    fresh: List[PostWithContext] = []
    for p in posts:
        why = prefilter(ctx, p, noted)
        if why:
            summary["outcomes"].append({"post_id": p.post.post_id, "stage": "prefilter", "decision": "skipped", "reason": why})
            if why in ("possibly_sensitive", "empty") or why.startswith("lang:"):  # age is not persisted
                ctx.store.mark_post(p.post.post_id, "prefilter", "skipped", why)
        else:
            fresh.append(p)
    fresh = fresh[: int(max_posts or g("limits.max_posts_per_run", 60))]
    s = ctx.search
    if fresh and hasattr(s, "metered_left_today") and s.metered_left_today() <= 0:
        # 2026-11-27 (test), 2026-11-29 (live too): research needs metered search; triaging now would
        # only spend LLM credits and defer every post.
        summary["stopped"] = "no metered search quota left today"
        _write_log(ctx, summary)
        return summary
    allowance = metered_run_allowance(ctx)
    if allowance is not None and hasattr(s, "metered_per_run"):
        s.metered_per_run = min(int(s.metered_per_run), allowance)
        summary["metered_allowance"] = s.metered_per_run

    workers = max(1, int(g("limits.concurrency", 4)))
    # 2026-12-15: after this many seconds no new triage or research starts; what is ready is submitted and the run
    # log is written. A slow free chain (Gemma thinking, Qwen out of tokens) ran a run into the 70-min job timeout:
    # killed mid-research, no summary, buffered output lost. Posts not reached stay unmarked for the next run.
    budget_s = float(g("limits.run_time_budget_s", 0) or 0)
    deadline = (t0 + budget_s) if budget_s > 0 else None

    def _out_of_time() -> bool:
        return deadline is not None and time.time() >= deadline

    # Stage 1: triage everything new (cheap, no tools), a few posts at a time.
    # 2026-12-15: a post's triage is cached, so a post deferred to a later run (search share, a run that stopped,
    # research cut short) is not triaged again. 14 Dec: 79 of 249 triages repeated an earlier one.
    cache_s = float(g("limits.triage_cache_hours", 30)) * 3600
    if cache_s > 0:
        ctx.store.purge_triage(cache_s)

    def _triage_one(p: PostWithContext):
        if _out_of_time():
            return p, None, _OUT_OF_TIME
        try:
            t = triage(ctx, p)
            if cache_s > 0:
                ctx.store.put_triage(p.post.post_id, t.model_dump())
            return p, t, None
        except (BudgetExceeded, QuotaExhausted):
            raise
        except Exception as e:  # noqa: BLE001 - LLM/parse failure on one post: skip it this run
            return p, None, str(e)[:200]

    triaged: List[tuple] = []

    def _take(p: PostWithContext, t: Optional[Triage], err: Optional[str]) -> None:
        if ctx.shadow_llm is not None and t is not None:
            ctx.shadow_queue.append(("triage", p, t, None, None))
        if err == _OUT_OF_TIME:
            summary["triage_deferred_time"] = summary.get("triage_deferred_time", 0) + 1
        elif err is not None:
            summary["outcomes"].append({"post_id": p.post.post_id, "stage": "triage", "decision": "error",
                                        "reason": err})
        elif t.decision != "RESEARCH" or t.p_note_needed < float(gate(ctx, "min_triage_p", 0.45)):
            reason = t.skip_reason or f"triage_p:{t.p_note_needed:.2f}"
            ctx.store.mark_post(p.post.post_id, "triage", "skipped", reason)
            summary["outcomes"].append({"post_id": p.post.post_id, "stage": "triage",
                                        "decision": "skipped", "reason": reason})
        else:
            triaged.append((p, t))

    # cached posts first: they need no model, so a triage outage below cannot drop them
    todo: List[PostWithContext] = []
    for p in fresh:
        hit = ctx.store.get_triage(p.post.post_id, cache_s) if cache_s > 0 else None
        if hit is not None:
            _take(p, Triage(**hit), None)
        else:
            todo.append(p)
    summary["triage_cached"] = len(fresh) - len(todo)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for p, t, err in pool.map(_triage_one, todo):
                _take(p, t, err)
    except BudgetExceeded as e:
        summary["stopped"] = f"budget/quota: {e}"
    except QuotaExhausted as e:
        # 2026-12-15: no model left for triage. Posts triaged before that (cached, or earlier in this run) still go
        # to research: the draft and verify models may have quota left (Qwen no longer triages).
        summary["triage_stopped"] = f"budget/quota: {e}"[:600]
        if not triaged:
            summary["stopped"] = summary["triage_stopped"]

    # Stage 2: research the most promising (and freshest) posts first, in small parallel batches,
    # until there are enough candidates to fill the quota.
    # exact p, not rounded: round(0.85, 1) == 0.8 tied the best tier (32% success) with 0.8 (6%) (2026-11-29)
    triaged.sort(key=lambda pt: -research_priority(ctx, pt[0], pt[1]))
    candidates: List[Candidate] = []
    want = max(quota * 2, quota + 2)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(triaged), workers):
                if len(candidates) >= want or summary.get("stopped"):
                    break
                if _out_of_time():
                    summary["research_deferred_time"] = len(triaged) - i
                    break
                batch = triaged[i:i + workers]
                for (p_, t), out in zip(batch, pool.map(lambda pt: process_post(ctx, pt[0], pt[1]), batch)):
                    if out.candidate:
                        candidates.append(out.candidate)
                    else:
                        rec = out.model_dump(exclude={"candidate"})
                        # 2026-11-29: keep triage scores, to calibrate search.min_triage_p_for_metered
                        rec.update(triage_p=t.p_note_needed, topic=t.topic, demand=t.demand,
                                   lang=p_.post.lang, age_h=round(post_age_h(p_), 1), **p_.post.metrics)
                        summary["outcomes"].append(rec)
    except (BudgetExceeded, QuotaExhausted) as e:
        summary["stopped"] = f"budget/quota: {e}"

    # Stage 3: submit the best candidates within quota.
    candidates.sort(key=lambda c: -c.score)
    submitted = 0
    for c in candidates:
        if submitted >= quota:
            ctx.store.mark_post(c.post_id, "submit", "deferred", "quota")  # may be retried next run
            summary["outcomes"].append({"post_id": c.post_id, "stage": "submit", "decision": "capped",
                                        "score": c.score, "text": c.text})
            continue
        rec = {"post_id": c.post_id, "stage": "submit", "score": c.score, "text": c.text,
               "tags": [x.value for x in c.misleading_tags], "claim_opinion": c.claim_opinion_score}
        if ctx.dry_run:
            ctx.store.add_note(c.post_id, None, c.text, ctx.test_mode, True, c.model_dump(mode="json"))
            ctx.store.mark_post(c.post_id, "submit", "dry_run", "")
            rec["decision"] = "dry_run"
            submitted += 1
        else:
            try:
                note_id = ctx.x.create_note(c.post_id, c.text, c.misleading_tags, ctx.test_mode)
                ctx.store.add_note(c.post_id, note_id, c.text, ctx.test_mode, False, c.model_dump(mode="json"))
                ctx.store.mark_post(c.post_id, "submit", "submitted", note_id)
                rec.update(decision="submitted", note_id=note_id)
                submitted += 1
            except XApiError as e:
                rec.update(decision="error", reason=str(e)[:300])
                if e.is_duplicate:
                    ctx.store.mark_post(c.post_id, "submit", "skipped", "duplicate")
                elif e.is_not_authorized_for_post:
                    # permanent: don't research and draft this post again every hour; try the next candidate
                    ctx.store.mark_post(c.post_id, "submit", "skipped", "x_not_authorized_for_post")
                elif e.is_post_note_limit:
                    # 2026-12-06: other AI writers filled this post's AI-note cap; permanent, try the next candidate
                    ctx.store.mark_post(c.post_id, "submit", "skipped", "x_post_ai_note_limit")
                elif e.is_writing_limit or e.is_rate_limited:
                    summary["stopped"] = "writing limit / rate limit hit"
                    summary["outcomes"].append(rec)
                    break
        summary["outcomes"].append(rec)

    summary["submitted"] = submitted
    summary["candidates"] = len(candidates)
    if ctx.shadow_llm is not None and ctx.shadow_queue:
        summary["shadow"] = run_shadow(ctx, float(g("shadow.time_budget_s", 300)))
    summary["spend_today"] = ctx.store.spend_today()
    summary["spend_run"] = round(ctx.store.spend_run(ctx.run_id), 4)
    summary["seconds"] = round(time.time() - t0, 1)
    _write_log(ctx, summary)
    return summary


def run_shadow(ctx: RunContext, budget_s: float) -> Dict[str, Any]:
    """Re-run triage and draft+checks with the shadow chain on this run's posts; log, never submit.

    Draft items go first (they carry the evidence the live run paid for), then triage items. Stops when the
    time budget is used up, so a slow free tier never holds up the next scheduled run for long.
    """
    import dataclasses
    from .llm import RateLimited

    sctx = dataclasses.replace(ctx, llm=ctx.shadow_llm, shadow_llm=None, shadow_queue=[], dry_run=True)
    items = sorted(ctx.shadow_queue, key=lambda it: 0 if it[0] == "draft" else 1)
    ctx.shadow_queue = []
    t_end = time.time() + budget_s
    done = {"draft": 0, "triage": 0, "error": 0, "skipped_time": 0}
    log_dir = ctx.cfg.resolve_path("log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / f"shadow-{utc_day()}.jsonl", "a") as fh:
        for kind, p, t, evidence, live in items:
            if time.time() > t_end:
                done["skipped_time"] += 1
                continue
            rec: Dict[str, Any] = {"ts": time.time(), "run_id": ctx.run_id, "kind": kind, "post_id": p.post.post_id,
                                   "lang": p.post.lang, "live_topic": t.topic, "live_p": t.p_note_needed,
                                   "live_decision": t.decision}
            n_log = len(getattr(ctx.shadow_llm, "usage_log", []))
            try:
                if kind == "triage":
                    st = triage(sctx, p)
                    rec.update(shadow_decision=st.decision, shadow_p=st.p_note_needed, shadow_topic=st.topic)
                else:
                    d = draft(sctx, p, t, evidence)
                    cand, reason = build_candidate(sctx, p, t, d, evidence)
                    rec.update(live=live, shadow_reason=reason, shadow_text=cand.text if cand else None,
                               shadow_score=cand.score if cand else None,
                               shadow_cos=cand.claim_opinion_score if cand else None)
                done[kind] += 1
            except (BudgetExceeded, QuotaExhausted, RateLimited, Exception) as e:  # noqa: BLE001 - shadow only
                rec["error"] = str(e)[:300]
                done["error"] += 1
            rec["providers"] = [u.get("provider") for u in getattr(ctx.shadow_llm, "usage_log", [])[n_log:]]
            fh.write(json.dumps(rec, default=str) + "\n")
    return done


def _write_log(ctx: RunContext, summary: Dict[str, Any]) -> None:
    log_dir = ctx.cfg.resolve_path("log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / f"run-{utc_day()}.jsonl", "a") as fh:
        fh.write(json.dumps(summary, default=str) + "\n")
