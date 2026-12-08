import requests

from cnwriter.alert import NetworkAlert, failing_host


def _timeout():
    req = requests.Request("GET", "https://api.x.com/2/notes/search/posts_eligible_for_notes").prepare()
    return requests.exceptions.ReadTimeout("Read timed out", request=req)


def test_alerts_after_two_failures_then_every_six_then_on_recovery(tmp_path):
    sent = []
    a = NetworkAlert(tmp_path / "net.json", notify_after=2, repeat_every=6, sender=lambda t, m: sent.append(m))
    assert failing_host(_timeout()) == "api.x.com"
    for _ in range(8):
        a.failure(_timeout(), now=1796650000.0)
    assert len(sent) == 2 and "2 runs in a row could not reach api.x.com" in sent[0] and sent[1].startswith("8 runs")
    a.success()
    assert len(sent) == 3 and "again after 8 failed runs" in sent[2]
    a.success()  # nothing pending: no banner
    assert len(sent) == 3


def test_single_failure_is_silent_and_recovery_without_banner_is_silent(tmp_path):
    sent = []
    a = NetworkAlert(tmp_path / "net.json", sender=lambda t, m: sent.append(m))
    a.failure(requests.exceptions.ConnectionError("down"))
    a.success()
    assert sent == [] and not (tmp_path / "net.json").read_text().strip("{}")
