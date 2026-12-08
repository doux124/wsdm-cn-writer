"""Desktop alerts when live runs keep failing on the network (2026-12-08).

On the night of 7 to 8 Dec every run from 21:18 to 05:38 SGT crashed reaching api.x.com (the user is in China,
where X is blocked unless the VPN carries the traffic), and nobody knew for 8.5 h. A macOS notification after
a few failed runs in a row lets the user reconnect the VPN. State lives in a small JSON file next to the DB.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

log = logging.getLogger(__name__)


def notify(title: str, message: str) -> None:
    """macOS banner via osascript. Never raises: an alert must not break a run."""
    script = f"display notification {json.dumps(message)} with title {json.dumps(title)}"
    try:
        subprocess.run(["/usr/bin/osascript", "-e", script], timeout=10, check=False, capture_output=True)
    except Exception as e:  # noqa: BLE001
        log.warning("notification failed: %s", e)


def failing_host(err: BaseException) -> str:
    """The host a requests error was talking to, or 'network'."""
    req = getattr(err, "request", None)
    url = getattr(req, "url", None) or ""
    return urlparse(url).hostname or "network"


class NetworkAlert:
    def __init__(self, path: Path, notify_after: int = 2, repeat_every: int = 6,
                 sender: Callable[[str, str], None] = notify):
        self.path, self.after, self.repeat, self.send = Path(path), int(notify_after), int(repeat_every), sender

    def _load(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self, state: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state))

    def failure(self, err: BaseException, now: Optional[float] = None) -> Dict[str, Any]:
        state = self._load()
        n = int(state.get("failures", 0)) + 1
        state.update(failures=n, host=failing_host(err), last=now or time.time())
        state.setdefault("first", state["last"])
        if n >= self.after and (n - self.after) % max(1, self.repeat) == 0:
            since = time.strftime("%H:%M", time.localtime(state["first"]))
            self.send("Community Notes writer",
                      f"{n} runs in a row could not reach {state['host']} (since {since}). Check the VPN.")
            state["notified"] = True
        self._save(state)
        return state

    def success(self) -> None:
        state = self._load()
        if not state.get("failures"):
            return
        if state.get("notified"):
            self.send("Community Notes writer", f"Reaching {state.get('host', 'the network')} again "
                                                f"after {state['failures']} failed runs.")
        self._save({})
