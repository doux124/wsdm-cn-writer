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
    import tempfile
    cfg = load_config(overrides={"feed": {"max_post_age_hours": 1e12, "max_post_age_hours_test": 1e12, "languages_test": ["en"]},
                                 "paths": {"state_db": ":memory:", "log_dir": tempfile.mkdtemp(prefix="cnw-test-logs-")},
                                 **(overrides or {})})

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
    # metered bar off, so the p=0.6 fixture post still reaches the draft stage
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0}})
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
    assert by_post["1993456789012345604"][0]["reason"].startswith("draft:NOT ENOUGH EVIDENCE")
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
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"gates": {"min_claim_opinion_score": 0.5}, "gates_test": {"min_claim_opinion_score": 0.5}},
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



def test_verifier_detail_only_blocks_unless_gate_off(fixtures_dir, llm_responses):
    # 2026-12-16 (user OK): a true post whose note only fixes side details (Milan robbery "five men, not two")
    import copy
    resp = copy.deepcopy(llm_responses)
    resp["1993456789012345601"]["verify"]["detail_only"] = True
    s = run_once(make_ctx(fixtures_dir, resp))
    assert s["submitted"] == 0
    assert any(o.get("reason") == "verify:detail_only" for o in s["outcomes"])
    s = run_once(make_ctx(fixtures_dir, copy.deepcopy(resp), overrides={"gates": {"block_detail_only_notes": False}}))
    assert not any(o.get("reason") == "verify:detail_only" for o in s["outcomes"])
    # a verifier that leaves the field out (or answers a non-boolean) never blocks
    resp["1993456789012345601"]["verify"]["detail_only"] = "maybe"
    s = run_once(make_ctx(fixtures_dir, resp))
    assert not any(o.get("reason") == "verify:detail_only" for o in s["outcomes"])

def test_fan_topics_need_a_provenance_note(fixtures_dir, llm_responses):
    # 2026-12-18: on entertainment/sports posts only provenance or fabricated-content notes pass
    import copy
    resp = copy.deepcopy(llm_responses)
    resp["1993456789012345601"]["triage"]["topic"] = "entertainment"
    resp["1993456789012345601"]["verify"]["note_kind"] = "correction"
    s = run_once(make_ctx(fixtures_dir, resp))
    assert any(o.get("reason") == "verify:fan_topic:entertainment:correction" for o in s["outcomes"])
    # a missing kind blocks on a fan topic
    del resp["1993456789012345601"]["verify"]["note_kind"]
    s = run_once(make_ctx(fixtures_dir, copy.deepcopy(resp)))
    assert any(o.get("reason") == "verify:fan_topic:entertainment:unknown" for o in s["outcomes"])
    # provenance passes
    resp["1993456789012345601"]["verify"]["note_kind"] = "provenance"
    s = run_once(make_ctx(fixtures_dir, copy.deepcopy(resp)))
    assert not any(str(o.get("reason", "")).startswith("verify:fan_topic") for o in s["outcomes"])
    # other topics are unaffected, and the gate can be switched off
    resp["1993456789012345601"]["verify"]["note_kind"] = "status"
    resp["1993456789012345601"]["triage"]["topic"] = "science"
    s = run_once(make_ctx(fixtures_dir, copy.deepcopy(resp)))
    assert not any(str(o.get("reason", "")).startswith("verify:fan_topic") for o in s["outcomes"])
    resp["1993456789012345601"]["triage"]["topic"] = "sports"
    s = run_once(make_ctx(fixtures_dir, copy.deepcopy(resp), overrides={"gates": {"fan_topics_provenance_only": False}}))
    assert not any(str(o.get("reason", "")).startswith("verify:fan_topic") for o in s["outcomes"])


class _NoMeteredLeft:
    """Fixture search whose free sources return nothing and whose metered ration is used up."""

    def __init__(self, inner):
        self.inner = inner
        self.metered_calls = 0

    def search_free(self, query, n=6, lang=None):
        return []

    def search_factchecks(self, query, n=5, lang=None):
        return []

    def search_metered(self, query, n=6):
        self.metered_calls += 1
        return self.inner._lookup(query)[:n]

    def metered_left_today(self):
        return 5

    def metered_available(self):
        return False


def test_low_triage_p_skips_metered_search(fixtures_dir, llm_responses):
    # default bar (0.75): the p=0.6 post gets free sources only, and thin free results mean no draft
    ctx = make_ctx(fixtures_dir, llm_responses)
    s = run_once(ctx)
    out = [o for o in s["outcomes"] if o["post_id"] == "1993456789012345604"][0]
    assert out["decision"] == "skipped" and out["reason"].startswith("low_p_thin_free_evidence")
    assert out["triage_p"] == 0.6
    assert ctx.store.post_status("1993456789012345604")["decision"] == "skipped"
    assert s["submitted"] == 1   # the p=0.9 post is unaffected


def test_no_metered_left_defers_instead_of_drafting(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0}})
    ctx.search = _NoMeteredLeft(ctx.search)
    s = run_once(ctx)
    research = {o["post_id"]: o for o in s["outcomes"] if o["stage"] == "research"}
    assert research["1993456789012345601"]["reason"] == "no_search_quota"
    assert research["1993456789012345604"]["reason"] == "no_search_quota"
    assert ctx.search.metered_calls == 0
    assert ctx.store.post_status("1993456789012345601")["decision"] == "recheck"
    assert s["submitted"] == 0


def test_metered_run_allowance_spreads_the_day(fixtures_dir, llm_responses, monkeypatch):
    from datetime import datetime, timezone
    import cnwriter.pipeline as pl

    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"runs_per_hour": 1, "spread_awake_fraction": 0.5}})
    assert pl.metered_run_allowance(ctx) is None          # test mode: no spreading
    ctx.test_mode = False

    class S:
        def __init__(self, left):
            self.left = left

        def metered_left_today(self):
            return self.left

    class FakeDT(datetime):
        now_value = datetime(2026, 11, 29, 1, 0, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.now_value

    monkeypatch.setattr(pl, "datetime", FakeDT)
    ctx.search = S(65)
    assert pl.metered_run_allowance(ctx) == 6              # 65 / (23 h x 0.5)
    FakeDT.now_value = datetime(2026, 11, 29, 23, 30, tzinfo=timezone.utc)
    ctx.search = S(30)
    assert pl.metered_run_allowance(ctx) == 30             # last run of the UTC day may use the rest
    ctx.search = S(2)
    FakeDT.now_value = datetime(2026, 11, 29, 1, 0, tzinfo=timezone.utc)
    assert pl.metered_run_allowance(ctx) == 2              # never more than what is left
    ctx.search = S(float("inf"))
    assert pl.metered_run_allowance(ctx) is None           # unmetered fixture
    # 2026-12-04: runs every 20 min share the same ration 3 ways (floor of 4 per run)
    ctx.cfg = load_config(overrides={"search": {"runs_per_hour": 3, "spread_awake_fraction": 0.5}})
    ctx.search = S(200)
    assert pl.metered_run_allowance(ctx) == 6              # 200 / (23 h x 3 x 0.5) = 5.8
    ctx.search = S(65)
    assert pl.metered_run_allowance(ctx) == 4              # 1.9, raised to the floor
    # 2026-12-06: the default assumes the Mac is awake a quarter of the time, so each run gets twice the share
    ctx.cfg = load_config(overrides={"search": {"runs_per_hour": 3}})
    FakeDT.now_value = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    assert pl.metered_run_allowance(ctx) == 8              # 65 / (12 h x 3 x 0.25) = 7.2


def test_non_english_post_uses_stricter_metered_bar(fixtures_dir, llm_responses):
    import copy
    pid = "1993456789012345604"
    for lang, skipped in (("ja", True), ("en", False)):
        resp = copy.deepcopy(llm_responses)
        resp[pid]["triage"].update(p_note_needed=0.72, topic="other")
        ctx = make_ctx(fixtures_dir, resp, overrides={"search": {"min_triage_p_for_metered": 0.70,
                                                                 "min_triage_p_for_metered_non_en": 0.75},
                                                      "feed": {"max_post_age_hours": 1e12, "max_post_age_hours_test": 1e12,
                                                               "languages_test": ["en", "ja"]}})
        orig = ctx.x.posts_eligible

        def relabel(*a, _orig=orig, _lang=lang, **k):
            r = _orig(*a, **k)
            for item in r.get("data", []):
                if item.get("id") == pid:
                    item["lang"] = _lang
            return r

        ctx.x.posts_eligible = relabel
        s = run_once(ctx)
        out = [o for o in s["outcomes"] if o["post_id"] == pid][0]
        assert out["reason"].startswith("low_p_thin_free_evidence") is skipped, (lang, out["reason"])
        if not skipped:
            continue
        assert out.get("lang") == "ja" and "age_h" in out


def test_research_priority_prefers_fresh_widely_seen_posts(fixtures_dir, llm_responses):
    from datetime import datetime, timedelta, timezone
    from cnwriter.models import Post, PostWithContext, Triage
    import cnwriter.pipeline as pl

    ctx = make_ctx(fixtures_dir, llm_responses)
    now = datetime.now(timezone.utc)

    def pw(hours, imp):
        return PostWithContext(post=Post(post_id="1", text="x", created_at=now - timedelta(hours=hours),
                                         metrics={"impression_count": imp}))

    t = Triage.model_validate(llm_responses["1993456789012345601"]["triage"])
    fresh_big, stale_small = pl.research_priority(ctx, pw(2, 10 ** 6), t), pl.research_priority(ctx, pw(20, 100), t)
    assert fresh_big > t.p_note_needed > stale_small
    assert fresh_big - t.p_note_needed <= 0.031 and t.p_note_needed - stale_small <= 0.131


def test_x_not_authorized_for_post_is_not_retried(fixtures_dir, llm_responses):
    from cnwriter.xapi import XApiError

    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False)
    body = '{"detail":"Failed to create a note. Not authorized to write note for this post.","status":403}'

    def refuse(post_id, text, tags, test_mode):
        raise XApiError(403, body, "/2/notes")

    ctx.x.create_note = refuse
    s = run_once(ctx)
    assert s["submitted"] == 0 and not s.get("stopped")
    assert ctx.store.post_status("1993456789012345601")["reason"] == "x_not_authorized_for_post"
    s2 = run_once(ctx)
    again = [o for o in s2["outcomes"] if o["post_id"] == "1993456789012345601"]
    assert again and again[0]["reason"] == "seen:skipped"


def test_risky_topic_keeps_higher_metered_bar(fixtures_dir, llm_responses):
    # 2026-12-03: p=0.72 clears the general 0.70 bar, but a risky topic (us_politics) needs 0.75
    import copy
    pid = "1993456789012345604"
    for topic, skipped in (("us_politics", True), ("other", False)):
        resp = copy.deepcopy(llm_responses)
        resp[pid]["triage"].update(p_note_needed=0.72, topic=topic)
        ctx = make_ctx(fixtures_dir, resp, overrides={"search": {"min_triage_p_for_metered": 0.70,
                                                                 "min_triage_p_for_metered_risky": 0.75}})
        s = run_once(ctx)
        out = [o for o in s["outcomes"] if o["post_id"] == pid][0]
        assert out["reason"].startswith("low_p_thin_free_evidence") is skipped, (topic, out["reason"])


def test_politics_outside_us_is_risky_at_the_config_bar(fixtures_dir, llm_responses):
    # 2026-12-14: "politics" (politicians outside the US) joins the risky topics, and the risky bar (0.90) sits
    # above the free_bonus floor (0.80), so a p=0.85 post on a divisive topic gets no metered search
    import copy
    pid = "1993456789012345604"
    for topic, skipped in (("politics", True), ("us_politics", True), ("sports", False)):
        resp = copy.deepcopy(llm_responses)
        resp[pid]["triage"].update(p_note_needed=0.85, topic=topic)
        ctx = make_ctx(fixtures_dir, resp)
        s = run_once(ctx)
        out = [o for o in s["outcomes"] if o["post_id"] == pid][0]
        assert out["reason"].startswith("low_p_thin_free_evidence") is skipped, (topic, out["reason"])


def test_multillm_stage_order():
    from cnwriter.llm import MultiLLM

    class P:
        def __init__(self, name):
            self.name, self.usage_log, self.vision = name, [], False

        def complete_json(self, stage, system, user, image_urls=None):
            return {"by": self.name}

    m = MultiLLM([P("a"), P("b"), P("c")], stage_order={"triage": ["c"], "draft": ["b", "a"]})
    assert m.complete_json("triage", "", "")["by"] == "c"
    assert m.complete_json("draft", "", "")["by"] == "b"
    assert m.complete_json("verify", "", "")["by"] == "a"     # no order given: chain order


def test_multillm_sends_image_posts_to_vision_models_first():
    from cnwriter.llm import MultiLLM

    class P:
        def __init__(self, name, vision):
            self.name, self.usage_log, self.vision = name, [], vision

        def complete_json(self, stage, system, user, image_urls=None):
            return {"by": self.name}

    chain = [P("qwen", False), P("gemma31", True), P("gemma26", True)]
    m = MultiLLM(chain, stage_order={"draft": ["qwen", "gemma26", "gemma31"], "verify": ["qwen"]},
                 vision_first={"draft": ["gemma31", "qwen"]})                      # qwen has no vision: ignored
    assert m.complete_json("draft", "", "")["by"] == "qwen"                       # no images: stage order
    assert m.complete_json("draft", "", "", ["https://img"])["by"] == "gemma31"   # images: the named model first
    assert [p.name for p in m._ordered("draft", True)] == ["gemma31", "qwen", "gemma26"]   # then stage order
    assert m.complete_json("verify", "", "", ["https://img"])["by"] == "qwen"     # stage not listed
    assert MultiLLM(chain).complete_json("draft", "", "", ["https://img"])["by"] == "qwen"   # off by default


def test_shadow_chain_logs_and_never_submits(fixtures_dir, llm_responses, tmp_path):
    import json as _json
    from cnwriter.llm import FakeLLM

    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False, overrides={"search": {"min_triage_p_for_metered": 0.0}})
    ctx.cfg.setdefault("paths", {})["log_dir"] = str(tmp_path)
    shadow_calls = []

    def shadow_responder(stage, user):
        shadow_calls.append(stage)
        for pid, by_stage in llm_responses.items():
            if f"Post ID: {pid}" in user:
                return by_stage[stage]
        return {"note": "Shortened note body."}

    ctx.shadow_llm = FakeLLM(shadow_responder)
    s = run_once(ctx)
    assert s["submitted"] == 1 and len(ctx.x.created) == 1          # only the live chain submits
    assert s["shadow"]["draft"] >= 1 and s["shadow"]["triage"] >= 1
    recs = [_json.loads(x) for x in (tmp_path / next(p.name for p in tmp_path.iterdir()
                                                     if p.name.startswith("shadow-"))).read_text().splitlines()]
    kinds = {r["kind"] for r in recs}
    assert kinds == {"triage", "draft"}
    good = [r for r in recs if r["kind"] == "draft" and r["post_id"] == "1993456789012345601"][0]
    assert good["live"]["reason"] == "ok" and good["shadow_reason"] == "ok" and good["shadow_text"]
    assert "draft" in shadow_calls and "triage" in shadow_calls


def test_media_claim_blocked_only_when_drafter_did_not_see_media(fixtures_dir, llm_responses):
    import copy
    resp = copy.deepcopy(llm_responses)
    # post ...601 has a photo; the draft describes it
    resp["1993456789012345601"]["draft"]["note"] = ("The image shows the Moon during the December 1, 2026 eclipse, "
                                                    "which lasts about 82 minutes, not three days.")
    blind = make_ctx(fixtures_dir, resp)  # FakeLLM has no vision
    s = run_once(blind)
    assert any(o.get("reason") == "media_claim_without_vision" for o in s["outcomes"])

    seeing = make_ctx(fixtures_dir, resp)
    seeing.llm.vision = True
    s = run_once(seeing)
    assert not any(o.get("reason") == "media_claim_without_vision" for o in s["outcomes"])


def test_post_ai_note_cap_skips_post_and_keeps_going(fixtures_dir, llm_responses):
    from cnwriter.xapi import XApiError

    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False)
    body = ('{"detail":"Failed to create a note. The number of AI API notes on this post has reached limit.",'
            '"status":403,"title":"Forbidden","type":"about:blank"}')

    def refuse(post_id, text, tags, test_mode):
        raise XApiError(403, body, "/2/notes")

    ctx.x.create_note = refuse
    s = run_once(ctx)
    assert s["submitted"] == 0 and not s.get("stopped")
    assert ctx.store.post_status("1993456789012345601")["reason"] == "x_post_ai_note_limit"
    again = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == "1993456789012345601"]
    assert again and again[0]["reason"] == "seen:skipped"


def test_per_chain_metered_bar(fixtures_dir, llm_responses, monkeypatch):
    # 2026-12-07: the free_bonus chain needs p >= 0.80 for metered search; other chains keep the 0.70 bar
    import copy
    pid = "1993456789012345604"
    for chain, skipped in (("free_bonus", True), ("test_groq_first", False)):
        monkeypatch.setenv("CNW_PROFILE", chain)
        resp = copy.deepcopy(llm_responses)
        resp[pid]["triage"].update(p_note_needed=0.72, topic="other")
        ctx = make_ctx(fixtures_dir, resp, overrides={"search": {"min_triage_p_for_metered": 0.70,
                                                                 "min_triage_p_for_metered_by_chain": {"free_bonus": 0.80}}})
        out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][0]
        assert out["reason"].startswith("low_p_thin_free_evidence") is skipped, (chain, out["reason"])


def test_fan_topics_keep_higher_metered_bar_on_free_bonus(fixtures_dir, llm_responses, monkeypatch):
    # 2026-12-19: free_bonus floor back to 0.70 for English non-risky posts; fan topics keep 0.80
    import copy
    monkeypatch.setenv("CNW_PROFILE", "free_bonus")
    pid = "1993456789012345604"
    for topic, skipped in (("other", False), ("science", False), ("entertainment", True), ("sports", True)):
        resp = copy.deepcopy(llm_responses)
        resp[pid]["triage"].update(p_note_needed=0.70, topic=topic)
        ctx = make_ctx(fixtures_dir, resp)
        out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][0]
        assert out["reason"].startswith("low_p_thin_free_evidence") is skipped, (topic, out["reason"])


def test_note_must_answer_what_requesters_flagged(fixtures_dir, llm_responses):
    # 2026-12-07: refuse a note that ignores the requesters' specific concern unless it corrects the post's own claim
    pid = "1993456789012345601"  # its one request: "Eclipses last about an hour, not days"

    def outcome(answer, overrides=None):
        ctx = make_ctx(fixtures_dir, llm_responses, overrides=overrides)
        base = ctx.llm.responder

        def responder(stage, user):
            if "WHAT THE REQUESTERS FLAGGED" in user:
                assert "Eclipses last about an hour" in user and "PROPOSED NOTE" in user
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return base(stage, user)

        ctx.llm.responder = responder
        out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]
        asked = any("WHAT THE REQUESTERS FLAGGED" in c["user"] for c in ctx.llm.calls)
        return out, asked

    missed = {"concern_is_specific": True, "addresses_concern": False, "corrects_main_claim": False,
              "concern": "eclipse length"}
    out, asked = outcome(missed)
    assert asked and out["reason"] == "concern:misses_requested_point:eclipse length"
    # strings count as answers too
    out, _ = outcome({k: str(v).lower() if isinstance(v, bool) else v for k, v in missed.items()})
    assert out["reason"].startswith("concern:misses_requested_point")
    # passes when the note corrects the post's own claim, addresses the concern, or the concern is vague
    for key, val in (("corrects_main_claim", True), ("addresses_concern", True), ("concern_is_specific", False)):
        out, _ = outcome({**missed, key: val})
        assert out["decision"] == "dry_run", (key, out)
    # fails open: a missing answer or an error lets the note through
    out, _ = outcome({"concern_is_specific": True})
    assert out["decision"] == "dry_run"
    out, _ = outcome(RuntimeError("provider down"))
    assert out["decision"] == "dry_run"
    # the gate can be switched off, and then the check is not asked at all
    out, asked = outcome(missed, overrides={"gates": {"require_addresses_requests": False}})
    assert out["decision"] == "dry_run" and not asked


def test_mediamass_is_never_evidence():
    from cnwriter.config import load_config
    from cnwriter.fetch import is_citable_domain
    avoid = load_config().get_path("fetch.avoid_domains", [])
    assert not is_citable_domain("https://en.mediamass.net/people/someone/deathhoax.html", avoid)
    assert is_citable_domain("https://www.snopes.com/fact-check/x/", avoid)


def test_follow_up_search_when_draft_lacks_evidence(fixtures_dir, llm_responses):
    # 2026-12-12: NOT ENOUGH EVIDENCE + a follow-up query -> one more search, new pages appended, one redraft
    pid = "1993456789012345604"  # Springfield bicycle ban, p=0.6, fixture draft says NOT ENOUGH EVIDENCE
    write = {"decision": "WRITE NOTE", "note": "The Riverton dam inspection found the structure sound, and no "
             "evacuation orders were issued.", "source_ids": [2], "misleading_tags": ["factual_error"],
             "evidence_quotes": [{"source_id": 2, "quote": "no evacuation orders were issued"}], "confidence": 0.8,
             "rationale": "r"}
    verify_ok = llm_responses["1993456789012345601"]["verify"]

    def run(overrides):
        ctx = make_ctx(fixtures_dir, llm_responses, overrides={
            "search": {"min_triage_p_for_metered": 0.0}, **overrides})
        ctx.search.data["dam inspection"] = [{"url": "https://news.example.com/riverton-dam", "title": "Dam",
                                              "snippet": "", "provider": "fixture", "rank": 0}]
        base = ctx.llm.responder

        def responder(stage, user):
            if f"Post ID: {pid}" in user and stage == "draft":
                if "news.example.com/riverton-dam" in user:
                    return write
                return {**llm_responses[pid]["draft"], "follow_up_query": "riverton dam inspection evacuation"}
            if f"Post ID: {pid}" in user and stage == "verify":
                return verify_ok
            return base(stage, user)

        ctx.llm.responder = responder
        out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]
        drafts = [c for c in ctx.llm.calls if c["stage"] == "draft" and f"Post ID: {pid}" in c["user"]]
        return out, len(drafts)

    out, n = run({"research": {"follow_up": True, "follow_up_min_p": 0.5}})
    assert out["decision"] == "dry_run" and "riverton-dam" in out["text"] and n == 2
    # off, or triage p below the bar: no second search or draft
    for research in ({"follow_up": False}, {"follow_up": True, "follow_up_min_p": 0.9}):
        out, n = run({"research": research})
        assert out["reason"].startswith("draft:NOT ENOUGH EVIDENCE") and n == 1, research
        assert "follow_up" not in out["details"]


def test_low_claim_opinion_gets_one_rewrite(fixtures_dir, llm_responses):
    # 2026-12-12: a draft scoring just below the bar is rewritten once and must pass every check again
    pid = "1993456789012345601"

    def run(gates, rewritten_score=0.6, first_score=-1.0):
        ctx = make_ctx(fixtures_dir, llm_responses, overrides={
            "search": {"min_triage_p_for_metered": 0.0}, "gates": gates, "gates_test": {"min_claim_opinion_score": 0.0}})
        ctx.x.evaluate_note = lambda post_id, text: rewritten_score if "Totality lasted" in text else first_score
        base = ctx.llm.responder

        def responder(stage, user):
            if "automatic check predicts raters will not" in user:
                return {"note": "Totality lasted about 82 minutes, not three days."}
            return base(stage, user)

        ctx.llm.responder = responder
        out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]
        asked = any("automatic check predicts raters will not" in c["user"] for c in ctx.llm.calls)
        return out, asked

    out, asked = run({"rewrite_on_low_claim_opinion": True})
    assert asked and out["decision"] == "dry_run" and out["text"].startswith("Totality lasted")
    assert out["claim_opinion"] == 0.6
    out, asked = run({"rewrite_on_low_claim_opinion": True}, rewritten_score=-0.2)   # rewrite still low
    assert asked and out["reason"] == "claim_opinion_low:-1.000"
    out, asked = run({"rewrite_on_low_claim_opinion": True}, first_score=-3.0)       # below the rewrite floor
    assert not asked and out["reason"] == "claim_opinion_low:-3.000"
    out, asked = run({"rewrite_on_low_claim_opinion": False})
    assert not asked and out["reason"] == "claim_opinion_low:-1.000"


def test_post_links_are_fetched_as_evidence(fixtures_dir, llm_responses):
    # 2026-12-12: the page a post links to is evidence, but never counts as "enough" to skip search
    from cnwriter.models import Triage
    from cnwriter.pipeline import fetch_feed, research
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0}})
    p = [x for x in fetch_feed(ctx) if x.post.post_id == "1993456789012345601"][0]
    p.post.urls = ["https://news.example.com/riverton-dam", "https://x.com/someone/status/1"]
    t = Triage(decision="RESEARCH", main_claim="lunar eclipse lasts three days",
               search_queries=["lunar eclipse 2026 duration"], p_note_needed=0.9, topic="science")
    evidence, _ = research(ctx, p, t)
    by_url = {e.url: e.provider for e in evidence}
    assert by_url.get("https://news.example.com/riverton-dam") == "post_link"
    assert "https://x.com/someone/status/1" not in by_url


def test_pending_status_note_and_same_site_links(fixtures_dir, llm_responses):
    # 2026-12-13: a note leading with "not yet ..." is refused; two links to one site count as one source
    pid = "1993456789012345601"

    def run(note, source_ids=(1,), gates=None):
        ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0},
                                                                "gates": gates or {}})
        base = ctx.llm.responder

        def responder(stage, user):
            out = base(stage, user)
            if stage == "draft" and f"Post ID: {pid}" in user and "Rewrite" not in user:
                out = {**out, "note": note, "source_ids": list(source_ids)}
            return out

        ctx.llm.responder = responder
        return [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]

    out = run("NASA has not yet confirmed how long the eclipse will last. Totality will last about 82 minutes.")
    assert out["reason"] == "pending_status_note"
    out = run("NASA has not yet confirmed how long the eclipse will last.", gates={"block_pending_status_notes": False})
    assert out["decision"] == "dry_run"
    # the eclipse page cited twice under two ids: one link in the note
    out = run("Totality will last about 82 minutes, not three days.", source_ids=(1, 1))
    assert out["decision"] == "dry_run" and out["text"].count("https://") == 1


def test_multillm_stage_skip_keeps_a_provider_out_of_a_stage():
    from cnwriter.llm import MultiLLM

    class P:
        def __init__(self, name):
            self.name, self.usage_log, self.vision = name, [], False

        def complete_json(self, stage, system, user, image_urls=None):
            return {"by": self.name}

    m = MultiLLM([P("qwen"), P("gptoss")], stage_order={"triage": ["gptoss", "qwen"]},
                 stage_skip={"triage": ["qwen"]})
    assert [p.name for p in m._ordered("triage")] == ["gptoss"]
    assert m.complete_json("draft", "", "")["by"] == "qwen"          # other stages unaffected


def test_triage_is_cached_between_runs(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses)
    run_once(ctx)
    n1 = sum(1 for c in ctx.llm.calls if c["stage"] == "triage")
    assert n1 > 0
    # forget every decision, as if each post had been deferred: the second run must not triage again
    ctx.store.conn.execute("DELETE FROM posts")
    ctx.store.conn.execute("DELETE FROM notes")
    s2 = run_once(ctx)
    assert sum(1 for c in ctx.llm.calls if c["stage"] == "triage") == n1
    assert s2["triage_cached"] > 0


def test_research_continues_when_triage_runs_out(fixtures_dir, llm_responses):
    from cnwriter.budget import QuotaExhausted
    ctx = make_ctx(fixtures_dir, llm_responses)
    run_once(ctx)                                     # fills the triage cache
    ctx.store.conn.execute("DELETE FROM posts")
    ctx.store.conn.execute("DELETE FROM notes")
    ctx.store.conn.execute("DELETE FROM triage_cache WHERE rowid = (SELECT MIN(rowid) FROM triage_cache)")
    inner = ctx.llm.complete_json

    def no_triage(stage, system, user, image_urls=None):
        if stage == "triage":
            raise QuotaExhausted("all LLM providers unavailable: test")
        return inner(stage, system, user, image_urls)

    ctx.llm.complete_json = no_triage
    s = run_once(ctx)
    assert s.get("triage_stopped", "").startswith("budget/quota")
    assert not s.get("stopped")
    assert any(o.get("stage") in ("research", "gate", "submit") for o in s["outcomes"]) or s["candidates"] > 0


def test_run_time_budget_defers_work_and_still_logs(fixtures_dir, llm_responses):
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"limits": {"run_time_budget_s": 1e-6}})
    calls = []
    inner = ctx.llm.complete_json

    def counting(stage, system, user, image_urls=None):
        calls.append(stage)
        return inner(stage, system, user, image_urls)

    ctx.llm.complete_json = counting
    s = run_once(ctx)
    assert calls == []                                 # out of time before any model call
    assert s["triage_deferred_time"] > 0
    assert "seconds" in s and s["candidates"] == 0     # the run still finished and logged
    assert not [o for o in s["outcomes"] if o.get("stage") in ("triage", "research", "gate")]
    marked = ctx.store.conn.execute("SELECT COUNT(*) FROM posts WHERE stage IN ('triage','research','gate')").fetchone()[0]
    assert marked == 0                                 # nothing marked: the next run picks the posts up
    ctx.cfg["limits"]["run_time_budget_s"] = 0         # next run, no limit: the same posts are processed
    s2 = run_once(ctx)
    assert "triage" in calls
    assert s2["candidates"] > 0 or any(o.get("stage") in ("research", "gate") for o in s2["outcomes"])


def test_homepage_only_sources_are_refused(fixtures_dir, llm_responses, monkeypatch):
    import cnwriter.pipeline as pl
    pid = "1993456789012345601"
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0}})
    monkeypatch.setattr(pl, "is_homepage_url", lambda u: True)
    out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]
    assert out["reason"] == "homepage_sources_only"
    ctx = make_ctx(fixtures_dir, llm_responses, overrides={"search": {"min_triage_p_for_metered": 0.0},
                                                            "gates": {"drop_homepage_sources": False}})
    out = [o for o in run_once(ctx)["outcomes"] if o["post_id"] == pid][-1]
    assert out["decision"] == "dry_run"


def test_live_quota_counts_the_last_24_hours(fixtures_dir, llm_responses):
    # 2026-12-16: X's writing limit is a rolling 24 h; the UTC day let the writer draft notes X then refused
    import time
    from datetime import datetime, timezone
    from cnwriter.pipeline import remaining_quota
    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False,
                   overrides={"limits": {"writer_daily_limit": 2, "per_run_note_cap": 5}})
    ctx.test_mode = False
    now = time.time()
    for i, age_h in enumerate((30, 23, 1)):
        ctx.store.add_note(f"p{i}", f"n{i}", "x", False, False)
        ctx.store.conn.execute("UPDATE notes SET ts=?, day='2000-01-01' WHERE note_id=?", (now - age_h * 3600, f"n{i}"))
    info = {}
    assert remaining_quota(ctx, info) == 0          # 2 notes in the last 24 h, none of them on today's UTC day
    assert info["notes_in_window"] == 2
    assert info["next_slot_utc"] == datetime.fromtimestamp(now + 3600, timezone.utc).strftime("%Y-%m-%dT%H:%M")
    ctx.cfg["limits"]["writer_daily_limit"] = 3
    assert remaining_quota(ctx) == 1


def test_capped_run_still_logs(fixtures_dir, llm_responses):
    import json
    from pathlib import Path
    ctx = make_ctx(fixtures_dir, llm_responses, dry_run=False, overrides={"limits": {"test_mode_daily_cap": 0}})
    s = run_once(ctx)
    assert s["stopped"] == "daily note cap reached"
    logs = list(Path(ctx.cfg["paths"]["log_dir"]).glob("run-*.jsonl"))
    assert logs and json.loads(logs[0].read_text().splitlines()[-1])["stopped"] == "daily note cap reached"
