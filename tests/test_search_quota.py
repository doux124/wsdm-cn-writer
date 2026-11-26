from cnwriter.models import SearchResult
from cnwriter.search import SearchClient
from cnwriter.store import Store


def test_metered_search_respects_daily_quota_and_run_cap(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "k")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    store = Store(":memory:")
    cfg = {"free_providers": [], "metered_providers": ["serper", "tavily"], "metered_per_run": 3,
           "quotas": {"serper": {"per_day": 2, "lifetime": 2400}}}
    sc = SearchClient(cfg, None, store)
    assert sc.metered == ["serper"]          # tavily skipped: no key
    monkeypatch.setattr(sc, "_serper", lambda q, n: [SearchResult(url="https://a.example.com", provider="serper")])
    assert len(sc.search_metered("q1")) == 1
    assert len(sc.search_metered("q2")) == 1
    assert sc.search_metered("q3") == []     # daily quota of 2 used up
    assert store.usage_today("search:serper") == 2
