"""Compare the shadow (open-weight bonus) chain with the live chain, from logs/shadow-*.jsonl.

    ../.venv/bin/python mining/shadow_report.py [days=3]

Prints, per stage:
  triage: how often the two chains agree on RESEARCH/SKIP, and the p correlation;
  draft:  for posts the live run researched, live outcome vs shadow outcome (both write / only live /
          only shadow / neither), the shadow refusal reasons, and which providers served the calls.
Also lists the shadow notes on posts where live also wrote one, side by side, for a quality read.
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# 2026-12-08: CNW_LOGS points at a pulled cloud copy (deploy/pull_cloud_state.sh), e.g. cloud/latest/logs
LOGS = Path(os.environ.get("CNW_LOGS") or Path(__file__).resolve().parents[1] / "logs")


def load(days: int):
    today = datetime.now(timezone.utc).date()
    out = []
    for i in range(days):
        f = LOGS / f"shadow-{today - timedelta(days=i)}.jsonl"
        if f.exists():
            out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    recs = load(days)
    if not recs:
        print("no shadow records yet")
        return
    errs = [r for r in recs if r.get("error")]
    prov = collections.Counter(p for r in recs for p in r.get("providers", []))
    print(f"{len(recs)} shadow records over {days} day(s); errors {len(errs)}; providers {dict(prov)}")
    for e in collections.Counter(r["error"][:90] for r in errs).most_common(5):
        print("   error:", e)

    tri = [r for r in recs if r["kind"] == "triage" and not r.get("error")]
    if tri:
        agree = sum((r["live_decision"] == r["shadow_decision"]) for r in tri)
        print(f"\nTRIAGE n={len(tri)}: decision agreement {agree / len(tri):.0%}")
        lp = [r["live_p"] for r in tri]
        sp = [r["shadow_p"] for r in tri]
        if len(tri) > 2 and statistics.pstdev(lp) and statistics.pstdev(sp):
            print(f"   p correlation {statistics.correlation(lp, sp):.2f}; mean live {statistics.mean(lp):.2f} "
                  f"shadow {statistics.mean(sp):.2f}")
        hi_l = sum(p >= 0.7 for p in lp)
        hi_s = sum(p >= 0.7 for p in sp)
        print(f"   p>=0.70: live {hi_l}, shadow {hi_s}")

    dr = [r for r in recs if r["kind"] == "draft" and not r.get("error")]
    if dr:
        cell = collections.Counter()
        for r in dr:
            lw = (r.get("live") or {}).get("reason") == "ok"
            sw = r.get("shadow_reason") == "ok"
            cell[("live" if lw else "-") + "/" + ("shadow" if sw else "-")] += 1
        print(f"\nDRAFT n={len(dr)}: {dict(cell)}  (live/shadow = both would write)")
        reasons = collections.Counter((r.get("shadow_reason") or "?").split(":")[0] for r in dr
                                      if r.get("shadow_reason") != "ok")
        print("   shadow refusals:", dict(reasons.most_common(8)))
        for r in dr:
            if (r.get("live") or {}).get("reason") == "ok" or r.get("shadow_reason") == "ok":
                print(f"\n   post {r['post_id']} ({r.get('lang')}, {r.get('live_topic')})")
                print("     LIVE  :", ((r.get("live") or {}).get("text") or (r.get("live") or {}).get("reason", ""))[:300])
                print("     SHADOW:", (r.get("shadow_text") or r.get("shadow_reason", ""))[:300])


if __name__ == "__main__":
    main()
