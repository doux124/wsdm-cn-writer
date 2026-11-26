import pytest

from cnwriter.budget import Budget, BudgetExceeded, Quota, QuotaExhausted
from cnwriter.config import load_config
from cnwriter.store import Store


def test_default_config_is_zero_cash():
    caps = load_config()["budget"]
    for k in ("daily_total_usd", "daily_llm_usd", "daily_search_usd", "per_run_total_usd", "monthly_total_usd"):
        assert caps[k] == 0
    b = Budget(Store(":memory:"), caps, "r")
    assert b.reserve("llm", 0.0) == 0.0          # free calls pass
    with pytest.raises(BudgetExceeded):
        b.reserve("llm", 0.0001)                 # any cash price is refused
    with pytest.raises(BudgetExceeded):
        b.reserve("search", 0.001)


def test_credits_are_capped_separately_from_cash():
    s = Store(":memory:")
    b = Budget(s, {"daily_total_usd": 0, "daily_llm_credits_usd": 1.0, "total_llm_credits_usd": 1.5}, "r")
    r = b.reserve("llm_credits", 0.9)
    b.settle("llm_credits", r, 0.9)
    with pytest.raises(BudgetExceeded):
        b.reserve("llm_credits", 0.2)            # daily credits cap
    assert b.remaining_cash_today() == 0         # credits never count as cash


def test_cash_caps_when_nonzero():
    s = Store(":memory:")
    b = Budget(s, {"daily_llm_usd": 0.10, "daily_total_usd": 1.0, "per_run_total_usd": 1.0,
                   "monthly_total_usd": 5.0}, "r1")
    r = b.reserve("llm", 0.06)
    b.settle("llm", r, 0.06)
    with pytest.raises(BudgetExceeded):
        b.reserve("llm", 0.05)


def test_quota_daily_and_lifetime():
    s = Store(":memory:")
    q = Quota(s, "search:serper", {"per_day": 2, "lifetime": 3})
    q.take()
    q.take()
    with pytest.raises(QuotaExhausted):
        q.take()
    assert s.usage_today("search:serper") == 2


def test_store_notes_and_posts():
    s = Store(":memory:")
    s.add_note("p1", "n1", "text", test_mode=True, dry_run=False)
    s.add_note("p2", None, "text", test_mode=True, dry_run=True)
    assert s.notes_today(True) == 1
    assert s.notes_today(True, include_dry_run=True) == 2
    s.mark_post("p1", "submit", "submitted", "n1")
    assert s.post_status("p1")["decision"] == "submitted"
