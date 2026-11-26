"""End-to-end dry run on fixtures: feed -> triage -> research -> draft -> checks -> 'submit'."""

import json

from cnwriter.budget import Budget
from cnwriter.config import load_config
from cnwriter.fetch import FixtureFetcher
from cnwriter.llm import FakeLLM
from cnwriter.pipeline import RunContext, run_once
from cnwriter.search import FixtureSearch
from cnwriter.store import Store
from cnwriter.xapi import FixtureXClient, parse_eligible_response


def make_ctx(fixtures_dir, llm_responses, dry_run=True, overrides=None, claim_opinion=0.8):
    cfg = load_config(overrides={"feed": {"max_post_age_hours": 1e12}, **(overrides or {})})

    def responder(stage, user):
        if "Rewrite this Community Note body" in user:
            return {"note": "Shortened note body."}
        for pid, by_stage in llm_responses.items():
            if f"Post ID: {pid}" in user:
                return by_stage[stage]
        raise AssertionError("LLM called for a post that should have been prefiltered:\n" + user[:300])

    store = Store(":memory:")
    budget = Budget(store, cfg["budget"], "test")
    x = FixtureXClient(fixtures_dir / "eligible_posts.json", claim_opinion_score=claim_opinion)
    llm = FakeLLM(responder)
    ctx = RunContext(cfg=cfg, x=x, llm=llm, search=FixtureSearch(fixtures_dir / "search_results.json"),
                     fetcher=FixtureFetcher(fixtures_dir / "pages.json"), store=store, budget=budget,
                     test_mode=True, dry_run=dry_run)
    return ctx


def test_parse_eligible(fixtures_dir):
    posts = parse_eligible_response(json.loads((fixtures_dir / "eligible_posts.json").read_text()))
    assert len(posts) == 6
    assert posts[0].post.media[0].media_type == "photo"
    assert posts[3].quoted_post is not None and posts[3].quoted_post.post_id == "1993456789012340000"
    assert posts[2].post.possibly_sensitive


def test_offline_dry_run_end_to_end(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses)
    s = run_once(ctx)
    by_post = {}
    for o in s["outcomes"]:
        by_post.setdefault(o["post_id"], []).append(o)

    # good note goes through, with the verified URL appended and nothing submitted for real
    good = by_post["1993456789012345601"][-1]
    assert good["decision"] == "dry_run"
    assert "82 minutes" in good["text"] and good["text"].endswith("https://science.example.gov/eclipses/2026-lunar")
    assert "blocked.example.com" not in good["text"] and "x.com" not in good["text"]
    assert ctx.x.created == []

    assert by_post["1993456789012345602"][0]["reason"] == "opinion"              # triage skip
    assert by_post["1993456789012345603"][0]["reason"] == "possibly_sensitive"    # prefilter
    assert by_post["1993456789012345606"][0]["reason"] == "lang:es"               # prefilter
    assert by_post["1993456789012345604"][0]["reason"] == "draft:NOT ENOUGH EVIDENCE"
    assert by_post["1993456789012345605"][0]["reason"] == "quote_not_found_in_source"  # hallucination guard
    assert s["submitted"] == 1


def test_live_submit_respects_quota(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False,
                   overrides={"limits": {"test_mode_daily_cap": 0, "per_run_note_cap": 12}})
    s = run_once(ctx)
    assert s.get("stopped") == "daily note cap reached"
    assert ctx.x.created == []


def test_live_submit_in_test_mode(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False)
    s = run_once(ctx)
    assert s["submitted"] == 1
    assert len(ctx.x.created) == 1 and ctx.x.created[0]["test_mode"] is True
    # second run must not write a second note on the same post
    s2 = run_once(ctx)
    assert s2.get("submitted", 0) == 0
    assert len(ctx.x.created) == 1


def test_low_claim_opinion_blocks(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"gates": {"min_claim_opinion_score": 0.5}},
                   claim_opinion=0.2)
    s = run_once(ctx)
    assert s["submitted"] == 0
    reasons = [o.get("reason", "") for o in s["outcomes"]]
    assert any(r.startswith("claim_opinion_low") for r in reasons)


def test_x_reads_add_requester_suggested_posts_as_evidence(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"x_reads": {"enabled": True, "max_reads_per_post": 3,
                                                                         "price_per_read": 0.005}})
    from cnwriter.pipeline import read_suggested_x_posts
    posts = parse_eligible_response(json.loads((fixtures_dir / "eligible_posts.json").read_text()))
    ev = read_suggested_x_posts(ctx, posts[0])
    assert len(ev) == 1 and ev[0].url == "https://x.com/spaceagency_example/status/1993456789000000000"
    assert abs(ctx.store.spend_today("x_reads_credits") - 0.005) < 1e-9  # organiser credits, not cash
    assert ctx.budget.remaining_cash_today() == 0.0


def test_budget_exhaustion_stops_spending(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"x_reads": {"enabled": True, "price_per_read": 5.0}})
    s = run_once(ctx)
    # x reads would cost $5 per post: budget refuses, the run stops cleanly without submitting
    assert "budget" in s.get("stopped", "")
    assert ctx.store.spend_today() == 0


def test_verifier_note_not_needed_blocks(fixtures_dir, llm_responses):
    import copy
    resp = copy.deepcopy(llm_responses)
    resp["1993456789012345601"]["verify"]["note_needed"] = False
    ctx = make_ctx(fixtures_dir, resp)
    s = run_once(ctx)
    assert s["submitted"] == 0
    assert any(o.get("reason") == "verify:note_not_needed" for o in s["outcomes"])
