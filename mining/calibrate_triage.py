"""Calibrate triage p_note_needed against known outcomes (2026-11-29).

Re-runs ONLY the triage step (no search, no drafting, nothing submitted) on feed posts that the writer
already processed, then tables success rate by p bucket. Used to choose search.min_triage_p_for_metered.

  python mining/calibrate_triage.py --max 250 --out ../data/triage_calibration_YYYY-MM-DD.jsonl

Spends LLM credits through the normal Budget caps. Output holds X post IDs and outcomes only (no post
text) and lives in data/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from cnwriter.budget import Budget  # noqa: E402
from cnwriter.config import load_config  # noqa: E402
from cnwriter.llm import ChatLLM, MultiLLM  # noqa: E402
from cnwriter.pipeline import RunContext, fetch_feed, triage  # noqa: E402
from cnwriter.store import Store  # noqa: E402
from cnwriter.xapi import XClient  # noqa: E402


def outcome(st: dict) -> str | None:
    d, stage, reason = st["decision"], st.get("stage"), st.get("reason") or ""
    if d == "submitted":
        return "submitted"
    if d != "refused":
        return None
    if stage == "research":
        return "no_evidence"
    if reason.startswith("draft:NO NOTE NEEDED"):
        return "no_note_needed"
    if reason.startswith("draft:NOT ENOUGH EVIDENCE"):
        return "not_enough_evidence"
    return "gate_other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="test_grok_credits")
    ap.add_argument("--max", type=int, default=250)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["CNW_PROFILE"] = args.profile
    cfg = load_config(None)
    store = Store(cfg.resolve_path("state_db"))
    budget = Budget(store, dict(cfg.get("budget", {})), "calib-triage")
    providers = [ChatLLM(prof, cfg.get("llm", {}), budget, store, name=name)
                 for name, prof in cfg.chain() if os.getenv(prof.get("api_key_env", ""))]
    llm = MultiLLM(providers)
    x = XClient()

    posts = {}
    for test_mode in (False, True):
        ctx = RunContext(cfg=cfg, x=x, llm=llm, search=None, fetcher=None, store=store, budget=budget,
                         test_mode=test_mode, dry_run=True)
        for p in fetch_feed(ctx):
            posts.setdefault(p.post.post_id, (p, test_mode))
    rows = []
    for pid, (p, tm) in posts.items():
        st = store.post_status(pid)
        oc = outcome(st) if st else None
        if oc and (p.post.lang in ("en", "und", "zxx", None, "")):
            rows.append((p, tm, oc))
    # keep every success, then fill with failures (newest first)
    rows.sort(key=lambda r: (r[2] != "submitted", -int(r[0].post.post_id)))
    rows = rows[: args.max]
    print(f"feed posts {len(posts)}; with known outcome (English) {len(rows)}", flush=True)

    ctx = RunContext(cfg=cfg, x=x, llm=llm, search=None, fetcher=None, store=store, budget=budget,
                     test_mode=False, dry_run=True)

    def one(r):
        p, tm, oc = r
        try:
            t = triage(ctx, p)
            return {"post_id": p.post.post_id, "feed": "test" if tm else "live", "outcome": oc,
                    "decision": t.decision, "p": t.p_note_needed, "demand": t.demand, "topic": t.topic,
                    "has_media": p.has_media, "n_requests": len(p.note_request_suggestions)}
        except Exception as e:  # noqa: BLE001
            return {"post_id": p.post.post_id, "outcome": oc, "error": str(e)[:200]}

    with ThreadPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(one, rows))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in res) + "\n")

    ok = [r for r in res if "p" in r]
    print(f"triaged {len(ok)} (errors {len(res) - len(ok)}); spend this script ${store.spend_run('calib-triage'):.3f}")
    buckets = defaultdict(lambda: defaultdict(int))
    for r in ok:
        b = "SKIP" if r["decision"] != "RESEARCH" else f"{min(int(r['p'] * 20) / 20, 0.95):.2f}"
        buckets[b][r["outcome"]] += 1
    cols = ["submitted", "no_note_needed", "not_enough_evidence", "gate_other", "no_evidence"]
    print("p_bucket  n  " + "  ".join(cols))
    for b in sorted(buckets):
        c = buckets[b]
        n = sum(c.values())
        print(f"{b:>8} {n:3d}  " + "  ".join(f"{c[k]:>{len(k)}d}" for k in cols))
    for thr in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
        keep = [r for r in ok if r["decision"] == "RESEARCH" and r["p"] >= thr]
        s = sum(r["outcome"] == "submitted" for r in keep)
        tot_s = sum(r["outcome"] == "submitted" for r in ok)
        print(f"p>={thr:.2f}: research {len(keep):3d} posts, keeps {s}/{tot_s} successes, "
              f"success rate {s / max(1, len(keep)):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
