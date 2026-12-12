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


def _prior_usage(store, key, n, same_month=True):
    """Usage on an earlier day: counts for the month (if same_month) and lifetime, not for today."""
    from cnwriter.store import utc_month
    store.conn.execute("INSERT INTO usage (day, month, key, n) VALUES (?,?,?,?)",
                       ("earlier", utc_month() if same_month else "earlier", key, n))
    store.conn.commit()


def test_quota_spreads_monthly_pool_over_days_left():
    # 2026-12-12: Tavily's monthly credit is lost at month end, so spread what is left evenly
    import math
    from datetime import datetime, timedelta, timezone
    from cnwriter.budget import Quota
    store = Store(":memory:")
    _prior_usage(store, "search:tavily", 187)
    today = datetime.now(timezone.utc).date()
    first_next = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
    days_left = (first_next - today).days
    q = Quota(store, "search:tavily", {"per_month": 950, "spread_month": True})
    assert q.remaining() == math.ceil((950 - 187) / days_left)
    store.bump_usage("search:tavily", 5)  # today's use does not shrink today's share
    assert q.remaining() == math.ceil((950 - 187) / days_left) - 5
    assert Quota(store, "search:tavily", {"per_month": 950, "spread_month": True, "per_day": 3}).remaining() == -2


def test_quota_spreads_lifetime_pool_until_end_date():
    # 2026-12-12: Serper's one-time 2,500 must last until scoring ends on 5 Feb
    from datetime import datetime, timedelta, timezone
    from cnwriter.budget import Quota
    store = Store(":memory:")
    _prior_usage(store, "search:serper", 866, same_month=False)
    end = datetime.now(timezone.utc).date() + timedelta(days=55)  # 56 days including today
    q = Quota(store, "search:serper", {"lifetime": 2400, "spread_until": end.isoformat()})
    assert q.remaining() == 28  # ceil(1534 / 56)
    store.bump_usage("search:serper", 30)
    assert q.remaining() == -2
    # past the end date, the rest of the pool is available at once (but never more than the lifetime left)
    q2 = Quota(store, "search:serper", {"lifetime": 2400, "spread_until": "2020-01-01"})
    assert q2.remaining() == 2400 - 896


def test_provider_out_of_credit_is_skipped_for_the_run(monkeypatch):
    import requests
    monkeypatch.setenv("EXA_API_KEY", "k")
    monkeypatch.setenv("LANGSEARCH_API_KEY", "k")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    store = Store(":memory:")
    sc = SearchClient({"free_providers": [], "metered_providers": ["serper", "tavily", "exa", "langsearch"],
                       "quotas": {"exa": {"per_day": 50}, "langsearch": {"per_day": 50}}}, None, store)
    assert sc.metered == ["exa", "langsearch"]
    calls = []

    def exa_429(q, n):
        calls.append("exa")
        resp = requests.Response()
        resp.status_code = 429
        raise requests.HTTPError("429", response=resp)

    monkeypatch.setattr(sc, "_exa", exa_429)
    monkeypatch.setattr(sc, "_langsearch", lambda q, n: [SearchResult(url="https://b.example.com", provider="langsearch")])
    assert sc.search_metered("q1")[0].provider == "langsearch"
    assert sc.search_metered("q2")[0].provider == "langsearch"
    assert calls == ["exa"]                      # not asked again after the 429
    assert sc.metered_left_today() == 48         # exa no longer counts toward what is left


def test_exa_and_langsearch_parse_results(monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "k")
    monkeypatch.setenv("LANGSEARCH_API_KEY", "k")
    sc = SearchClient({"free_providers": [], "metered_providers": ["exa", "langsearch"]}, None, Store(":memory:"))
    sent = {}

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def post(url, headers=None, json=None, timeout=None):
        sent[url] = (headers, json)
        if "exa.ai" in url:
            return Resp({"results": [{"url": "https://a.example.com/x", "title": "A", "publishedDate": "2026-12-01T10:00:00Z"},
                                     {"title": "no url"}]})
        return Resp({"code": 200, "data": {"webPages": {"value": [
            {"url": "https://c.example.com/y", "name": "C", "snippet": "text", "datePublished": "2026-12-02T00:00:00Z"}]}}})

    monkeypatch.setattr(sc.session, "post", post)
    exa = sc._exa("query", 6)
    assert [(r.url, r.title, r.date, r.provider) for r in exa] == [("https://a.example.com/x", "A", "2026-12-01", "exa")]
    h, body = sent["https://api.exa.ai/search"]
    assert h["x-api-key"] == "k" and body["type"] == "lite" and "contents" not in body
    ls = sc._langsearch("query", 6)
    assert [(r.url, r.title, r.snippet, r.date) for r in ls] == [("https://c.example.com/y", "C", "text", "2026-12-02")]
    h, body = sent["https://api.langsearch.com/v1/web-search"]
    assert h["Authorization"] == "Bearer k" and body["count"] == 6
