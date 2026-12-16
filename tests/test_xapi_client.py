"""The live XClient, exercised through a fake transport adapter (no network)."""

import json

import pytest
from requests.adapters import BaseAdapter
from requests.models import Response

from cnwriter.models import MisleadingTag
from cnwriter.xapi import XApiError, XClient


class FakeAdapter(BaseAdapter):
    def __init__(self, routes):
        super().__init__()
        self.routes = routes
        self.sent = []

    def send(self, request, **kwargs):
        self.sent.append(request)
        path = request.path_url.split("?")[0]
        status, payload = self.routes.get((request.method, path), (404, {"title": "Not Found"}))
        r = Response()
        r.status_code = status
        r._content = json.dumps(payload).encode()
        r.headers["content-type"] = "application/json"
        r.url = request.url
        r.request = request
        return r

    def close(self):
        pass


@pytest.fixture
def client(monkeypatch):
    for k in ("X_API_KEY", "X_API_KEY_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_TOKEN_SECRET"):
        monkeypatch.setenv(k, "dummy-" + k.lower())
    return XClient()


def mount(client, routes):
    ad = FakeAdapter(routes)
    client.session.mount("https://", ad)
    return ad


def test_requests_are_oauth1_signed_with_expected_params(client):
    ad = mount(client, {("GET", "/2/notes/search/posts_eligible_for_notes"): (200, {"data": [], "meta": {}})})
    client.posts_eligible(test_mode=True, max_results=50, post_selection="feed_lang:en")
    req = ad.sent[0]
    auth = req.headers["Authorization"]
    auth = auth.decode() if isinstance(auth, bytes) else auth
    assert auth.startswith("OAuth ") and "oauth_signature=" in auth
    assert 'oauth_consumer_key="dummy-x_api_key"' in auth
    assert "test_mode=true" in req.url and "max_results=50" in req.url
    assert "post_selection=feed_lang%3Aen" in req.url  # colon must be escaped (X guide)
    assert "possibly_sensitive" in req.url and "note_request_suggestions" in req.url


def test_create_note_payload(client):
    ad = mount(client, {("POST", "/2/notes"): (200, {"data": {"id": "123"}})})
    nid = client.create_note("999", "Body.\n\nhttps://a.example.com", [MisleadingTag.factual_error], test_mode=True)
    assert nid == "123"
    body = json.loads(ad.sent[0].body)
    assert body == {"test_mode": True, "post_id": "999",
                    "info": {"text": "Body.\n\nhttps://a.example.com",
                             "classification": "misinformed_or_potentially_misleading",
                             "misleading_tags": ["factual_error"], "trustworthy_sources": True}}


def test_evaluate_note(client):
    ad = mount(client, {("POST", "/2/notes/evaluate"): (200, {"data": {"claim_opinion_score": 0.42}})})
    assert client.evaluate_note("999", "text https://a.example.com") == pytest.approx(0.42)
    assert json.loads(ad.sent[0].body) == {"post_id": "999", "note_text": "text https://a.example.com"}


def test_errors_are_classified(client):
    mount(client, {("POST", "/2/notes"): (403, {"detail": "You have reached your daily note writing limit"})})
    with pytest.raises(XApiError) as ei:
        client.create_note("1", "t https://a.example.com", [MisleadingTag.other], True)
    assert ei.value.is_writing_limit


def test_notes_written_paginates(client):
    calls = {"n": 0}
    ad = mount(client, {})

    def send(request, **kw):
        calls["n"] += 1
        payload = {"data": [{"id": str(calls["n"])}], "meta": {"next_token": "t2"} if calls["n"] == 1 else {}}
        r = Response()
        r.status_code = 200
        r._content = json.dumps(payload).encode()
        r.url = request.url
        r.request = request
        return r

    ad.send = send
    notes = client.notes_written(test_mode=True, max_notes=50)
    assert [n["id"] for n in notes] == ["1", "2"]


def test_post_ai_note_cap_is_not_our_writing_limit(client):
    body = {"detail": "Failed to create a note. The number of AI API notes on this post has reached limit.",
            "status": 403, "title": "Forbidden"}
    mount(client, {("POST", "/2/notes"): (403, body)})
    with pytest.raises(XApiError) as ei:
        client.create_note("1", "t https://a.example.com", [MisleadingTag.other], True)
    assert ei.value.is_post_note_limit and not ei.value.is_writing_limit


class FlakyAdapter(FakeAdapter):
    """Times out on the first `fail` sends, then answers from routes."""

    def __init__(self, routes, fail=1):
        super().__init__(routes)
        self.fail = fail

    def send(self, request, **kwargs):
        if self.fail > 0:
            self.fail -= 1
            self.sent.append(request)
            import requests
            raise requests.exceptions.ReadTimeout("Read timed out. (read timeout=30)")
        return super().send(request, **kwargs)


def test_evaluate_note_retries_a_read_timeout(client, monkeypatch):
    monkeypatch.setattr("cnwriter.xapi.time.sleep", lambda s: None)
    ad = FlakyAdapter({("POST", "/2/notes/evaluate"): (200, {"data": {"claim_opinion_score": 0.42}})}, fail=1)
    client.session.mount("https://", ad)
    assert client.evaluate_note("1", "text") == pytest.approx(0.42)
    assert len(ad.sent) == 2


def test_create_note_never_resends_after_a_timeout(client, monkeypatch):
    import requests
    monkeypatch.setattr("cnwriter.xapi.time.sleep", lambda s: None)
    ad = FlakyAdapter({("POST", "/2/notes"): (200, {"data": {"id": "9"}})}, fail=1)
    client.session.mount("https://", ad)
    with pytest.raises(requests.exceptions.ReadTimeout):
        client.create_note("1", "text", [MisleadingTag.factual_error], test_mode=False)
    assert len(ad.sent) == 1
