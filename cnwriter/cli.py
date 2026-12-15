"""Command line entry point.

  python -m cnwriter run --dry-run --offline        # fixtures only, no network, no keys needed
  python -m cnwriter run --dry-run                  # real feed + LLM + search, nothing submitted
  python -m cnwriter run                            # submits (test mode unless TEST_MODE=false)
  python -m cnwriter scores                         # test-mode evaluator scores vs admission bar
  python -m cnwriter scores --live [--verbose]      # live notes and their rating status
  python -m cnwriter status                         # today's spend and notes from the local ledger
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

from .budget import Budget
from .config import ROOT, env_flag, load_config
from .store import Store

FIXTURES = ROOT / "tests" / "fixtures"


def _offline_components(cfg):
    from .fetch import FixtureFetcher
    from .llm import FakeLLM
    from .search import FixtureSearch
    from .xapi import FixtureXClient

    responses = json.loads((FIXTURES / "llm_responses.json").read_text())

    def responder(stage: str, user: str) -> Dict[str, Any]:
        if stage == "draft" and "Rewrite this Community Note body" in user:
            return {"note": user.split("Note: ", 1)[1].split("\n")[0][:200]}
        for post_id, by_stage in responses.items():
            if f"Post ID: {post_id}" in user:
                return by_stage[stage]
        return {"decision": "SKIP", "skip_reason": "unknown fixture"}

    return (FixtureXClient(FIXTURES / "eligible_posts.json"), FakeLLM(responder),
            FixtureSearch(FIXTURES / "search_results.json"), FixtureFetcher(FIXTURES / "pages.json"))


def cmd_run(args) -> int:
    from .pipeline import RunContext, run_once

    cfg = load_config(args.config)
    if args.profile:
        os.environ["CNW_PROFILE"] = args.profile
    test_mode = env_flag("TEST_MODE", True) if args.live is None else not args.live
    dry_run = args.dry_run or args.offline
    db_path = cfg.resolve_path("state_db")
    # dry runs share the main DB so free-tier quota counters (e.g. Serper's one-time 2,500) carry over
    store = Store(":memory:" if args.offline else db_path)
    caps = dict(cfg.get("budget", {}))
    ctx_kwargs = dict(cfg=cfg, store=store, test_mode=test_mode, dry_run=dry_run)
    if args.offline:
        cfg.setdefault("feed", {}).update(max_post_age_hours=1e12, max_post_age_hours_test=1e12)  # fixed fixture IDs
        # 2026-12-06: keep fixture runs out of the live run logs (they showed up as a "submitted" dry run there)
        cfg.setdefault("paths", {})["log_dir"] = str(cfg.resolve_path("log_dir") / "offline")
        x, llm, search, fetcher = _offline_components(cfg)
        budget = Budget(store, caps, "offline")
    else:
        from .fetch import Fetcher
        from .llm import ChatLLM, MultiLLM
        from .search import SearchClient
        from .xapi import XClient

        budget = Budget(store, caps, "pending")
        x = XClient()
        providers = []
        for name, prof in cfg.chain():
            if not os.getenv(prof.get("api_key_env", "")):
                print(f"  (skipping LLM provider {name}: {prof.get('api_key_env')} not set)")
                continue
            providers.append(ChatLLM(prof, cfg.get("llm", {}), budget, store, name=name))
        llm = MultiLLM(providers, stage_order=cfg.get_path(f"chain_stage_order.{cfg.profile_name}", None),
                       vision_first=cfg.get_path(f"chain_vision_first.{cfg.profile_name}", None),
                       stage_skip=cfg.get_path(f"chain_stage_skip.{cfg.profile_name}", None))
        search_cfg = dict(cfg.get("search", {}))
        if test_mode and search_cfg.get("quotas_test"):
            search_cfg["quotas"] = search_cfg["quotas_test"]  # larger daily rations until admission
        search = SearchClient(search_cfg, budget, store)
        fetcher = Fetcher(int(cfg.get_path("fetch.timeout_s", 15)), int(cfg.get_path("fetch.max_chars_per_page", 5000)))
    ctx = RunContext(x=x, llm=llm, search=search, fetcher=fetcher, budget=budget, **ctx_kwargs)
    budget.run_id = ctx.run_id
    # 2026-12-04: shadow chain (live runs only) - the open-weight bonus chain re-judges this run's posts and
    # evidence after submission and logs to shadow-<day>.jsonl; it never submits.
    shadow_name = cfg.get_path("shadow.chain") if cfg.get_path("shadow.enabled", False) else None
    if shadow_name and not args.offline and not test_mode and shadow_name != cfg.profile_name:
        from .llm import ChatLLM, MultiLLM
        names = (cfg.get("chains") or {}).get(shadow_name) or []
        sp = [ChatLLM(cfg.get("profiles", {})[n], cfg.get("llm", {}), budget, store, name=n)
              for n in names if os.getenv(cfg.get("profiles", {})[n].get("api_key_env", ""))]
        if sp:
            ctx.shadow_llm = MultiLLM(sp, stage_order=cfg.get_path(f"chain_stage_order.{shadow_name}", None),
                                      vision_first=cfg.get_path(f"chain_vision_first.{shadow_name}", None),
                                      stage_skip=cfg.get_path(f"chain_stage_skip.{shadow_name}", None))
    ex_path = ROOT / "cnwriter" / "exemplars.json"
    if ex_path.exists():
        ctx.exemplars = json.loads(ex_path.read_text())[:3]
    print(f"cnwriter run {ctx.run_id}: profile={cfg.profile_name} test_mode={test_mode} dry_run={dry_run} "
          f"offline={args.offline}")
    alert = None
    if not args.offline and not test_mode and sys.platform == "darwin" and cfg.get_path("alerts.notify", True):
        from .alert import NetworkAlert
        alert = NetworkAlert(cfg.resolve_path("state_db").parent / "network_alert.json",
                             int(cfg.get_path("alerts.notify_after_failures", 2)),
                             int(cfg.get_path("alerts.repeat_every_failures", 6)))
    try:
        summary = run_once(ctx, max_posts=args.max_posts)
    except Exception as e:
        import requests
        if alert is not None and isinstance(e, requests.exceptions.RequestException):
            alert.failure(e)  # 2026-12-08: tell the user when runs keep failing on the network (VPN down)
        raise
    if alert is not None:
        alert.success()
    _print_summary(summary)
    return 0


def _print_summary(s: Dict[str, Any]) -> None:
    for o in s.get("outcomes", []):
        line = f"[{o.get('decision')}] post {o.get('post_id')} @{o.get('stage')}: {o.get('reason', '')}"
        if o.get("text"):
            line += f"\n    score={o.get('score')} claim_opinion={o.get('claim_opinion')}\n    " + \
                    o["text"].replace("\n", "\n    ")
        print(line)
    keys = ["feed_size", "quota_at_start", "candidates", "submitted", "spend_run", "spend_today", "seconds", "stopped"]
    print("SUMMARY " + json.dumps({k: s.get(k) for k in keys if k in s}))


def cmd_live_scores(args) -> int:
    """Live (public) notes and their rating status (2026-11-29). Stop the job if any turn Not Helpful."""
    from .xapi import XClient

    notes = XClient().notes_written(test_mode=False, max_notes=200)
    status = Counter(str(n.get("status", "?")) for n in notes)
    print(f"{len(notes)} live notes: " + ", ".join(f"{k}={v}" for k, v in status.most_common()))
    for n in notes:
        info = n.get("info") or {}
        print(f"  {n.get('id')} post {info.get('post_id')} [{n.get('status')}] "
              f"https://x.com/i/birdwatch/n/{n.get('id')}")
        if args.verbose:
            print("    " + str(info.get("text", "")).replace("\n", "\n    "))
    bad = [n for n in notes if "not_helpful" in str(n.get("status", "")).lower()]
    if bad:
        print(f"WARNING: {len(bad)} note(s) rated Not Helpful. If any is new, stop the writer: "
              "gh variable set CNW_CLOUD_LIVE --body false --repo doux124/wsdm-cn-writer")
    return 0


def cmd_scores(args) -> int:
    from .xapi import XClient

    if getattr(args, "live", False):
        return cmd_live_scores(args)
    notes = XClient().notes_written(test_mode=True, max_notes=50)
    buckets: Dict[str, Counter] = defaultdict(Counter)
    pending = 0
    for n in notes:
        outs = (n.get("test_result") or {}).get("evaluation_outcome") or []
        if not outs:
            pending += 1
        for o in outs:
            buckets[o["evaluator_type"]][str(o["evaluator_score_bucket"]).lower()] += 1  # X returns "High"
        if args.verbose:
            print(n.get("id"), (n.get("info") or {}).get("post_id"), [(o["evaluator_type"], o["evaluator_score_bucket"]) for o in outs])
    total = len(notes)
    print(f"{total} most recent test notes ({pending} without scores yet)")
    for ev, c in sorted(buckets.items()):
        print(f"  {ev}: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    co, uv, ha = buckets.get("ClaimOpinion", Counter()), buckets.get("UrlValidity", Counter()), buckets.get("HarassmentAbuse", Counter())
    if total:
        checks = {
            "ClaimOpinion high >= 30%": co["high"] / total >= 0.30,
            "ClaimOpinion low <= 30%": co["low"] / total <= 0.30,
            "UrlValidity high >= 95%": uv["high"] / total >= 0.95,
            "HarassmentAbuse high >= 98%": ha["high"] / total >= 0.98,
            "50 notes": total >= 50,
        }
        for k, v in checks.items():
            print(f"  [{'PASS' if v else 'not yet'}] {k}")
    return 0


def cmd_status(args) -> int:
    cfg = load_config(args.config)
    store = Store(cfg.resolve_path("state_db"))
    print(json.dumps({"spend_today": store.spend_summary(), "spend_month": round(store.spend_month(), 4),
                      "free_usage_today": store.usage_summary(),
                      "test_notes_today": store.notes_today(True), "live_notes_today": store.notes_today(False)},
                     indent=1))
    return 0


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    logging.basicConfig(level=os.getenv("CNW_LOG", "WARNING"), format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="cnwriter")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true", help="do everything except submit notes")
    r.add_argument("--offline", action="store_true", help="fixtures only: no network, no keys (implies --dry-run)")
    r.add_argument("--profile", default=None, help="LLM chain or profile from config.yaml (free_bonus, ...)")
    r.add_argument("--max-posts", type=int, default=None)
    live = r.add_mutually_exclusive_group()
    live.add_argument("--live", dest="live", action="store_true", default=None, help="submit visible notes (after admission)")
    live.add_argument("--test", dest="live", action="store_false", help="force test mode")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("scores")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--live", action="store_true", help="live (public) notes and their rating status")
    s.set_defaults(func=cmd_scores)
    st = sub.add_parser("status")
    st.set_defaults(func=cmd_status)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
