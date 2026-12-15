import json

import pytest

from cnwriter.budget import Budget, BudgetExceeded, QuotaExhausted
from cnwriter.config import load_config
from cnwriter.llm import ChatLLM, FakeLLM, LLMError, MultiLLM, RateLimited, RateLimiter, extract_json
from cnwriter.store import Store

FREE = {"base_url": "https://llm.example.com/v1", "api_key_env": "X", "billing": "free",
        "models": {"draft": "gemma-4-31b-it"}, "json_mode": "none", "limits": {"rpd": 2}}
PAID = {"base_url": "https://llm.example.com/v1", "api_key_env": "X", "billing": "paid",
        "models": {"draft": "m"}, "price_per_mtok": {"input": 0.2, "output": 0.4}}


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def ok(content='{"decision": "WRITE NOTE"}'):
    return lambda *a, **k: _Resp({"choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('<think>{"x": 0}</think> {"a": 3}') == {"a": 3}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_free_provider_counts_requests_and_stops_at_rpd(monkeypatch):
    store = Store(":memory:")
    llm = ChatLLM(FREE, {}, Budget(store, load_config()["budget"], "r"), store, api_key="k", name="g31")
    monkeypatch.setattr(llm.session, "post", ok())
    assert llm.complete_json("draft", "s", "u") == {"decision": "WRITE NOTE"}
    llm.complete_json("draft", "s", "u")
    with pytest.raises(QuotaExhausted):
        llm.complete_json("draft", "s", "u")
    assert store.usage_today("llm:g31") == 2 and store.spend_today() == 0


def test_paid_provider_blocked_by_zero_cash_caps(monkeypatch):
    store = Store(":memory:")
    llm = ChatLLM(PAID, {}, Budget(store, load_config()["budget"], "r"), store, api_key="k")
    monkeypatch.setattr(llm.session, "post", lambda *a, **k: pytest.fail("must not call a paid API"))
    with pytest.raises(BudgetExceeded):
        llm.complete_json("draft", "s", "u")


def test_multillm_falls_back_on_429(monkeypatch):
    store = Store(":memory:")
    a = ChatLLM(FREE, {}, None, store, api_key="k", name="a")
    monkeypatch.setattr(a.session, "post", lambda *x, **k: _Resp({"error": "rate"}, 429))
    b = FakeLLM(lambda stage, user: {"ok": True}, name="b")
    m = MultiLLM([a, b])
    assert m.complete_json("draft", "s", "u") == {"ok": True, "_provider": "b"}  # the answering provider is tagged
    assert m.fallback_log and m.fallback_log[0].startswith("a:")


def test_rate_limiter_waits_then_gives_up():
    t = {"now": 0.0}
    slept = []
    rl = RateLimiter(rpm=2, tpm=1000, max_wait_s=100, clock=lambda: t["now"],
                     sleep=lambda s: (slept.append(s), t.__setitem__("now", t["now"] + s)))
    rl.acquire(100)
    rl.acquire(100)
    rl.acquire(100)          # third request in the minute waits ~60 s
    assert slept and 59 < slept[0] < 61
    with pytest.raises(RateLimited):
        RateLimiter(tpm=500).acquire(600)   # a single request above TPM can never fit


def test_no_vision_provider_is_told_it_cannot_see_the_media(monkeypatch):
    from cnwriter.llm import NO_VISION_NOTICE, SAW_IMAGES_KEY
    sent = []

    def post(*a, **k):
        sent.append(k["json"]["messages"])
        return ok()()

    blind = ChatLLM({**FREE, "limits": {}}, {}, None, None, api_key="k", name="blind")
    monkeypatch.setattr(blind.session, "post", post)
    out = blind.complete_json("draft", "s", "u", ["https://pbs.twimg.com/media/a.jpg"])
    assert out[SAW_IMAGES_KEY] is False and sent[-1][-1]["content"].endswith(NO_VISION_NOTICE)
    assert SAW_IMAGES_KEY not in blind.complete_json("draft", "s", "u")  # no media offered: no flag, no notice
    assert NO_VISION_NOTICE not in sent[-1][-1]["content"]

    seeing = ChatLLM({**FREE, "limits": {}, "vision": True, "image_mode": "url"}, {}, None, None, api_key="k", name="eye")
    monkeypatch.setattr(seeing.session, "post", post)
    out = seeing.complete_json("draft", "s", "u", ["https://pbs.twimg.com/media/a.jpg"])
    parts = sent[-1][-1]["content"]
    assert out[SAW_IMAGES_KEY] is True and any(p.get("type") == "image_url" for p in parts)


def test_tpm_counts_output_only_where_the_provider_does(monkeypatch):
    from cnwriter.llm import ChatLLM

    seen = []

    class R:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "{\"ok\": 1}"}}], "usage": {}}

    for counts, want_out in ((True, 500), (False, 0)):
        llm = ChatLLM({"base_url": "https://example.invalid", "models": {"triage": "m"}, "billing": "free",
                       "limits": {"tpm": 100000, "tpm_counts_output": counts}, "max_output_tokens": {"triage": 500}},
                      {}, api_key="k", name="t")
        monkeypatch.setattr(llm.limiter, "acquire", lambda n: seen.append(n))
        monkeypatch.setattr(llm.session, "post", lambda *a, **k: R())
        llm.complete_json("triage", "sys", "user")
        est = llm._est_tokens(llm._messages("sys", "user", None))
        assert seen[-1] == est + want_out


def test_empty_reply_names_its_finish_reason(monkeypatch):
    import pytest
    from cnwriter.llm import ChatLLM, LLMError

    class R:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {"completion_tokens": 4000}}

    llm = ChatLLM({"base_url": "https://example.invalid", "models": {"draft": "m"}, "billing": "free",
                   "retries": 0, "max_output_tokens": {"draft": 500}}, {}, api_key="k", name="t")
    monkeypatch.setattr(llm.session, "post", lambda *a, **k: R())
    with pytest.raises(LLMError, match=r"empty reply \(finish_reason='length'"):
        llm.complete_json("draft", "sys", "user")
