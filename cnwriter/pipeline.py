"""The writer pipeline: one run = fetch feed, triage, research, draft, self-check, gate, submit.

Fully automated: no human selects, edits or approves individual notes. Humans (and Claude Code)
change only global code, prompts, thresholds and config, with a dated change log.
"""

from __future__ import annotations

import json
import logging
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
from .models import (Candidate, Draft, Evidence, MisleadingTag, PostOutcome, PostWithContext, SearchResult,
                     Triage, Verification)
from .store import Store, utc_day
from .textutil import assemble_note, counted_length, domain_of, lint_note, normalise_body, quote_found, snowflake_ms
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


# ---- quota ----------------------------------------------------------------------------------------

def notes_written_today_api(ctx: RunContext) -> Optional[int]:
    """Authoritative count of today's (UTC) notes from the API, using the note ID's snowflake time."""
    try:
        notes = ctx.x.notes_written(test_mode=ctx.test_mode, max_notes=100)
    except Exception as e:  # noqa: BLE001 - quota check must never crash the run
        log.warning("notes_written failed: %s", e)
        return None
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000
    n = 0
    for note in notes:
        try:
            if snowflake_ms(note["id"]) >= start:
                n += 1
        except (KeyError, ValueError, TypeError):
            continue
    return n


def already_noted_post_ids(ctx: RunContext) -> set:
    try:
        notes = ctx.x.notes_written(test_mode=ctx.test_mode, max_notes=300)
    except Exception:  # noqa: BLE001
        return set()
    return {str((n.get("info") or {}).get("post_id")) for n in notes if (n.get("info") or {}).get("post_id")}


def remaining_quota(ctx: RunContext) -> int:
    lim = ctx.cfg.get_path
    daily = int(lim("limits.test_mode_daily_cap", 60)) if ctx.test_mode else min(
        int(lim("limits.competition_daily_cap", 65)), int(lim("limits.writer_daily_limit", 10)))
    used_local = ctx.store.notes_today(ctx.test_mode, include_dry_run=False)
    used_api = None if ctx.dry_run else notes_written_today_api(ctx)
    used = max(used_local, used_api or 0)
    return max(0, min(daily - used, int(lim("limits.per_run_note_cap", 12))))


# ---- stages ---------------------------------------------------------------------------------------

def prefilter(ctx: RunContext, p: PostWithContext, noted: set) -> Optional[str]:
    g = ctx.cfg.get_path
    if p.post.post_id in noted:
        return "already_noted"
    st = ctx.store.post_status(p.post.post_id)
    if st and st["decision"] in ("submitted", "skipped", "refused", "dry_run"):
        return f"seen:{st['decision']}"
    if g("feed.skip_possibly_sensitive", True) and (
            p.post.possibly_sensitive or (p.quoted_post and p.quoted_post.possibly_sensitive)):
        return "possibly_sensitive"
    langs = g("feed.languages", ["en"]) or []
    if langs and p.post.lang and p.post.lang not in langs and p.post.lang not in ("und", "zxx", "qme", "qam"):
        return f"lang:{p.post.lang}"
    max_age = float(g("feed.max_post_age_hours", 72))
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
    if not getattr(ctx.llm, "vision", False):
        return []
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
        if d in prefer or any(d.endswith("." + x) for x in prefer):
            base += 2.0
        if d.endswith(".gov") or d.endswith(".mil") or d.endswith(".edu"):
            base += 1.5
        if r.provider == "wikipedia":
            base -= 0.5
        base -= 0.15 * r.rank
        scored.append((base, r))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored]


def research(ctx: RunContext, p: PostWithContext, t: Triage) -> List[Evidence]:
    g = ctx.cfg.get_path
    n_q = int(g("search.queries_per_post", 3))
    n_r = int(g("search.results_per_query", 6))
    results: List[SearchResult] = []
    queries = t.search_queries[:n_q] or ([t.main_claim] if t.main_claim else [])
    # 1) unmetered free sources for every query (Wikipedia, GDELT news, Fact Check Tools)
    for q in queries:
        results += ctx.search.search_free(q, n_r)
    if t.main_claim:
        results += ctx.search.search_factchecks(t.main_claim[:200], 4)
    # 2) metered free tiers (Serper one-time 2,500, Tavily 1,000/month) only when still thin
    min_cands = int(g("search.min_candidates_before_metered", 4))
    for q in queries[: int(g("search.metered_queries_per_post", 1))]:
        if len(_rank_results(ctx, results)) >= min_cands:
            break
        results += ctx.search.search_metered(q, n_r)
    # Requesters' suggested links that are not X posts (X post reads cost money and need pay-per-use).
    for s in p.note_request_suggestions:
        link = s.get("source_link") or s.get("url")
        if link and "x.com/" not in link and "twitter.com/" not in link:
            results.append(SearchResult(url=link, title="(suggested by note requester)", provider="suggestion", rank=3))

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
    return evidence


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
        p_helpful=_num(raw.get("p_helpful"), 0.0),
        problems=[str(x)[:200] for x in (raw.get("problems") or [])][:5],
    )


def build_candidate(ctx: RunContext, p: PostWithContext, t: Triage, d: Draft,
                    evidence: List[Evidence]) -> tuple[Optional[Candidate], str]:
    """Deterministic checks plus the LLM verifier and X's evaluate_note. Returns (candidate, reason)."""
    g = ctx.cfg.get_path
    target = int(g("gates.target_chars", 250))
    if d.decision != "WRITE NOTE":
        return None, f"draft:{d.decision}"
    if d.confidence < float(g("gates.min_draft_confidence", 0.65)):
        return None, f"low_draft_confidence:{d.confidence:.2f}"
    if not d.misleading_tags:
        return None, "no_tags"
    by_id = {e.source_id: e for e in evidence}
    cited = [by_id[i] for i in d.source_ids if i in by_id][: int(g("gates.max_sources_cited", 2))]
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
    if any(pr.startswith(("too_long", "over_target")) for pr in problems):
        raw = ctx.llm.complete_json("draft", prompts.SYSTEM, prompts.shorten_prompt(body, target - 15))
        body = normalise_body(str(raw.get("note", body)))
        ok, problems = lint_note(body, urls, target)
    if not ok:
        return None, "lint:" + ",".join(problems)

    v = verify(ctx, p, body, cited)
    if not v.supported:
        return None, "verify:unsupported"
    if not v.addresses_main_claim:
        return None, "verify:misses_main_claim"
    if v.opinion_or_speculation:
        return None, "verify:opinion_or_speculation"
    if v.post_is_opinion_satire_or_joke:
        return None, "verify:post_is_opinion_or_satire"
    if v.harassment_risk:
        return None, "verify:harassment_risk"
    if not v.note_needed:
        return None, "verify:note_not_needed"  # mining: #1 Not Helpful reason on AI notes
    if v.p_helpful < float(g("gates.min_verifier_p", 0.6)):
        return None, f"verify:low_p:{v.p_helpful:.2f}"

    # Every cited URL must return 200 right now (X's UrlValidity check). X posts we read through the
    # API are exempt: x.com serves a JS shell to plain HTTP clients, and X checks its own links.
    for e, u in zip(cited, urls):
        if e.provider == "x_read":
            continue
        if not ctx.fetcher.url_ok(u):
            return None, f"url_not_200:{u[:80]}"

    text = assemble_note(body, urls)
    cos = None
    try:
        cos = ctx.x.evaluate_note(p.post.post_id, text)
    except XApiError as e:
        log.warning("evaluate_note failed for %s: %s", p.post.post_id, e)
    if cos is not None and cos < float(g("gates.min_claim_opinion_score", 0.0)):
        return None, f"claim_opinion_low:{cos:.3f}"

    score = 0.35 * v.p_helpful + 0.25 * d.confidence + 0.15 * t.p_note_needed + 0.25 * (cos if cos is not None else 0.5)
    if len({domain_of(u) for u in urls}) >= 2:
        score += 0.05  # mining: 2+ independent links cut the Not Helpful rate by more than half
    cand = Candidate(post_id=p.post.post_id, text=text, body=body, urls=urls, misleading_tags=d.misleading_tags,
                     draft_confidence=d.confidence, verifier_p=v.p_helpful, claim_opinion_score=cos,
                     triage_p=t.p_note_needed, score=round(score, 4),
                     checks={"lint": problems, "chars": counted_length(text), "demand": t.demand, "topic": t.topic,
                             "domains": [domain_of(u) for u in urls], "rationale": d.rationale})
    min_score = float(g("gates.min_final_score", 0.55))
    if t.topic in (g("gates.risky_topics", []) or []):
        min_score += float(g("gates.risky_topic_extra", 0.10))  # mining: lowest CRH, highest CRNH topics
    if score < min_score:
        return None, f"low_final_score:{score:.2f}<{min_score:.2f}:{t.topic}"
    return cand, "ok"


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
    for _ in range(int(g("feed.max_pages", 2))):
        resp = ctx.x.posts_eligible(test_mode=ctx.test_mode, max_results=int(g("feed.max_results", 100)),
                                    pagination_token=token, post_selection=g("feed.post_selection", "") or "")
        posts += parse_eligible_response(resp)
        token = (resp.get("meta") or {}).get("next_token")
        if not token:
            break
    return posts


def process_post(ctx: RunContext, p: PostWithContext, t: Triage) -> PostOutcome:
    pid = p.post.post_id
    try:
        evidence = research(ctx, p, t)
        if not evidence:
            ctx.store.mark_post(pid, "research", "refused", "no_citable_evidence")
            return PostOutcome(post_id=pid, stage="research", decision="refused", reason="no_citable_evidence")
        d = draft(ctx, p, t, evidence)
        cand, reason = build_candidate(ctx, p, t, d, evidence)
        if cand is None:
            ctx.store.mark_post(pid, "gate", "refused", reason)
            return PostOutcome(post_id=pid, stage="gate", decision="refused", reason=reason)
        return PostOutcome(post_id=pid, stage="candidate", decision="candidate", reason="ok", candidate=cand)
    except (BudgetExceeded, QuotaExhausted):
        raise
    except Exception as e:  # noqa: BLE001 - one bad post must not kill the run
        log.exception("post %s failed", pid)
        return PostOutcome(post_id=pid, stage="error", decision="error", reason=str(e)[:300])


def run_once(ctx: RunContext, max_posts: Optional[int] = None) -> Dict[str, Any]:
    g = ctx.cfg.get_path
    t0 = time.time()
    summary: Dict[str, Any] = {"run_id": ctx.run_id, "test_mode": ctx.test_mode, "dry_run": ctx.dry_run,
                               "profile": ctx.cfg.profile_name, "outcomes": []}
    quota = remaining_quota(ctx)
    summary["quota_at_start"] = quota
    if quota <= 0:
        summary["stopped"] = "daily note cap reached"
        return summary

    posts = fetch_feed(ctx)
    summary["feed_size"] = len(posts)
    noted = set() if ctx.dry_run else already_noted_post_ids(ctx)
    fresh: List[PostWithContext] = []
    for p in posts:
        why = prefilter(ctx, p, noted)
        if why:
            summary["outcomes"].append({"post_id": p.post.post_id, "stage": "prefilter", "decision": "skipped", "reason": why})
            if why in ("possibly_sensitive", "empty") or why.startswith(("lang:", "too_old")):
                ctx.store.mark_post(p.post.post_id, "prefilter", "skipped", why)
        else:
            fresh.append(p)
    fresh = fresh[: int(max_posts or g("limits.max_posts_per_run", 60))]

    workers = max(1, int(g("limits.concurrency", 4)))

    # Stage 1: triage everything new (cheap, no tools), a few posts at a time.
    def _triage_one(p: PostWithContext):
        try:
            return p, triage(ctx, p), None
        except (BudgetExceeded, QuotaExhausted):
            raise
        except Exception as e:  # noqa: BLE001 - LLM/parse failure on one post: skip it this run
            return p, None, str(e)[:200]

    triaged: List[tuple] = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for p, t, err in pool.map(_triage_one, fresh):
                if err is not None:
                    summary["outcomes"].append({"post_id": p.post.post_id, "stage": "triage", "decision": "error",
                                                "reason": err})
                elif t.decision != "RESEARCH" or t.p_note_needed < float(g("gates.min_triage_p", 0.45)):
                    reason = t.skip_reason or f"triage_p:{t.p_note_needed:.2f}"
                    ctx.store.mark_post(p.post.post_id, "triage", "skipped", reason)
                    summary["outcomes"].append({"post_id": p.post.post_id, "stage": "triage",
                                                "decision": "skipped", "reason": reason})
                else:
                    triaged.append((p, t))
    except (BudgetExceeded, QuotaExhausted) as e:
        summary["stopped"] = f"budget/quota: {e}"

    # Stage 2: research the most promising (and freshest) posts first, in small parallel batches,
    # until there are enough candidates to fill the quota.
    triaged.sort(key=lambda pt: (-round(pt[1].p_note_needed, 1), -int(pt[0].post.post_id)))
    candidates: List[Candidate] = []
    want = max(quota * 2, quota + 2)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(triaged), workers):
                if len(candidates) >= want or summary.get("stopped"):
                    break
                batch = triaged[i:i + workers]
                for out in pool.map(lambda pt: process_post(ctx, pt[0], pt[1]), batch):
                    if out.candidate:
                        candidates.append(out.candidate)
                    else:
                        summary["outcomes"].append(out.model_dump(exclude={"candidate"}))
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
                elif e.is_writing_limit or e.is_rate_limited:
                    summary["stopped"] = "writing limit / rate limit hit"
                    summary["outcomes"].append(rec)
                    break
        summary["outcomes"].append(rec)

    summary["submitted"] = submitted
    summary["candidates"] = len(candidates)
    summary["spend_today"] = ctx.store.spend_today()
    summary["spend_run"] = round(ctx.store.spend_run(ctx.run_id), 4)
    summary["seconds"] = round(time.time() - t0, 1)
    _write_log(ctx, summary)
    return summary


def _write_log(ctx: RunContext, summary: Dict[str, Any]) -> None:
    log_dir = ctx.cfg.resolve_path("log_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / f"run-{utc_day()}.jsonl", "a") as fh:
        fh.write(json.dumps(summary, default=str) + "\n")
