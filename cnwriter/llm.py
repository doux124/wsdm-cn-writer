"""OpenAI-compatible chat clients with free-tier rate limiting and provider fallback.

Each profile in config.yaml is one endpoint (Google AI Studio's Gemini API serving Gemma, Groq,
OpenRouter ":free", xAI with organiser credits...). A profile has a `billing` mode:
  free     - no money; requests/tokens are limited by `limits` (rpm, tpm, rpd) and counted in the store
  credits  - organiser-granted credits (e.g. xAI Grok); capped by budget.daily_llm_credits_usd / total
  paid     - cash. The user's rule is $0, so budget caps block these before any request is sent.
MultiLLM tries the profiles in order and falls back on 429s, exhausted quotas and server errors.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import requests

from .budget import Budget, BudgetExceeded, Quota, QuotaExhausted
from .store import Store

CHARS_PER_TOKEN = 3.5
IMAGE_TOKENS = 600  # rough per-image input cost, for rate limiting and budgeting


class LLMError(RuntimeError):
    pass


class RateLimited(LLMError):
    pass


def extract_json(text: str) -> Dict[str, Any]:
    """Parse the first JSON object in text (tolerates code fences and reasoning preambles)."""
    if not text:
        raise LLMError("empty LLM response")
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise LLMError(f"no JSON object in LLM response: {text[:200]!r}")


class RateLimiter:
    """Sliding 60-second window on requests and (estimated) input tokens."""

    def __init__(self, rpm: Optional[int] = None, tpm: Optional[int] = None, max_wait_s: float = 120.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.rpm = rpm
        self.tpm = tpm
        self.max_wait_s = max_wait_s
        self.clock = clock
        self.sleep = sleep
        self.events: deque = deque()  # (t, tokens)
        self.lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        if self.tpm and tokens > self.tpm:
            raise RateLimited(f"request of ~{tokens} tokens exceeds the {self.tpm} TPM limit")
        waited = 0.0
        while True:
            with self.lock:
                now = self.clock()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                n_req = len(self.events)
                n_tok = sum(t for _, t in self.events)
                ok_req = self.rpm is None or n_req < self.rpm
                ok_tok = self.tpm is None or n_tok + tokens <= self.tpm
                if ok_req and ok_tok:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05 if self.events else 1.0
            if waited + wait > self.max_wait_s:
                raise RateLimited(f"local rate limit: would wait {waited + wait:.0f}s")
            self.sleep(wait)
            waited += wait


def _image_to_data_url(url: str, session: requests.Session, max_bytes: int = 1_500_000) -> Optional[str]:
    try:
        if "pbs.twimg.com/media/" in url and "name=" not in url:
            url = url + ("&" if "?" in url else "?") + "name=small"
        r = session.get(url, timeout=15)
        if r.status_code != 200 or len(r.content) > max_bytes:
            return None
        ctype = r.headers.get("content-type", "image/jpeg").split(";")[0]
        if not ctype.startswith("image/"):
            return None
        return f"data:{ctype};base64," + base64.b64encode(r.content).decode()
    except requests.RequestException:
        return None


class ChatLLM:
    def __init__(self, profile: Dict[str, Any], llm_cfg: Dict[str, Any], budget: Optional[Budget] = None,
                 store: Optional[Store] = None, api_key: Optional[str] = None, name: str = ""):
        self.name = name or profile.get("name", "llm")
        self.base_url = profile["base_url"].rstrip("/")
        self.api_key = api_key or os.getenv(profile.get("api_key_env", ""), "")
        if not self.api_key:
            raise RuntimeError(f"Missing LLM API key env var {profile.get('api_key_env')}")
        self.models: Dict[str, str] = profile["models"]
        self.billing = profile.get("billing", "paid")
        prices = profile.get("price_per_mtok") or {"input": 0, "output": 0}
        self.price_in = float(prices["input"]) / 1e6
        self.price_out = float(prices["output"]) / 1e6
        self.vision = bool(profile.get("vision", False))
        self.image_mode = profile.get("image_mode", "url")  # "url" or "data_url"
        self.json_mode = profile.get("json_mode", "json_object")  # "json_object" or "none"
        self.system_role = profile.get("system_role", True)  # some Gemma endpoints reject system messages
        self.extra_body = profile.get("extra_body") or {}
        self.temperature = float(llm_cfg.get("temperature", 0.2))
        self.max_tokens = llm_cfg.get("max_output_tokens", {})
        self.timeout_s = int(llm_cfg.get("timeout_s", 120))
        self.retries = int(llm_cfg.get("retries", 1))
        self.budget = budget
        lim = profile.get("limits") or {}
        self.limiter = RateLimiter(lim.get("rpm"), lim.get("tpm"), float(lim.get("max_wait_s", 120)))
        self.quota = Quota(store, f"llm:{self.name}", {"per_day": int(lim["rpd"])}) if (store and lim.get("rpd")) else None
        self.token_quota = Quota(store, f"llm_tokens:{self.name}", {"per_day": int(lim["tpd"])}) if (store and lim.get("tpd")) else None
        self.session = requests.Session()
        self.usage_log: List[Dict[str, Any]] = []

    @property
    def category(self) -> str:
        return "llm_credits" if self.billing == "credits" else "llm"

    def _est_tokens(self, messages: List[Dict[str, Any]]) -> int:
        chars, images = 0, 0
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                chars += len(c)
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        chars += len(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        images += 1
        return int(chars / CHARS_PER_TOKEN + images * IMAGE_TOKENS)

    def _messages(self, system: str, user: str, image_urls: Optional[List[str]]) -> List[Dict[str, Any]]:
        content: Any = user
        if image_urls and self.vision:
            parts: List[Dict[str, Any]] = [{"type": "text", "text": user if self.system_role else system + "\n\n" + user}]
            for u in image_urls[:3]:
                src = _image_to_data_url(u, self.session) if self.image_mode == "data_url" else u
                if src:
                    parts.append({"type": "image_url", "image_url": {"url": src}})
            content = parts if len(parts) > 1 else parts[0]["text"]
            if self.system_role:
                return [{"role": "system", "content": system}, {"role": "user", "content": content}]
            return [{"role": "user", "content": content}]
        if self.system_role:
            return [{"role": "system", "content": system}, {"role": "user", "content": content}]
        return [{"role": "user", "content": system + "\n\n" + user}]

    def complete_json(self, stage: str, system: str, user: str, image_urls: Optional[List[str]] = None) -> Dict[str, Any]:
        model = self.models[stage]
        max_tokens = int(self.max_tokens.get(stage, 800))
        messages = self._messages(system, user, image_urls)
        body: Dict[str, Any] = {"model": model, "messages": messages, "temperature": self.temperature,
                                "max_tokens": max_tokens}
        if self.json_mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra_body)
        est_tokens = self._est_tokens(messages)

        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            if self.quota:
                self.quota.take(1)  # raises QuotaExhausted -> MultiLLM falls back
            if self.token_quota and self.token_quota.remaining() < est_tokens + max_tokens:
                raise QuotaExhausted(f"daily token quota exhausted for {self.name}")
            self.limiter.acquire(est_tokens)
            est_usd = est_tokens * self.price_in + 3 * max_tokens * self.price_out
            reserved = self.budget.reserve(self.category, est_usd) if (self.budget and est_usd > 0) else 0.0
            actual = 0.0
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json=body, timeout=self.timeout_s)
                if resp.status_code == 429:
                    raise RateLimited(f"{self.name} HTTP 429: {resp.text[:200]}")
                if resp.status_code >= 400:
                    raise LLMError(f"{self.name} HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                usage = data.get("usage") or {}
                if self.token_quota:
                    self.store_tokens(usage, est_tokens)
                cost = usage.get("cost")
                actual = float(cost) if cost is not None else (
                    usage.get("prompt_tokens", 0) * self.price_in + usage.get("completion_tokens", 0) * self.price_out)
                self.usage_log.append({"stage": stage, "provider": self.name, "model": model, "usage": usage,
                                       "usd": actual, "billing": self.billing})
                text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                return extract_json(text)
            except RateLimited:
                raise
            except (LLMError, requests.RequestException, ValueError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
            finally:
                if self.budget and reserved:
                    self.budget.settle(self.category, reserved, actual, f"{stage}:{self.name}:{model}")
        raise LLMError(f"{self.name}/{stage} failed after retries: {last_err}")

    def store_tokens(self, usage: Dict[str, Any], est: int) -> None:
        n = int(usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)) or est)
        self.token_quota.store.bump_usage(self.token_quota.key, n)


class MultiLLM:
    """Try providers in order; fall back on rate limits, exhausted free quotas and errors.

    Every provider in the chain must serve an open-weight model within the declared size limit
    (<=50B total parameters) during official scoring, so falling back never breaks bonus eligibility.
    """

    def __init__(self, providers: List[Any]):
        if not providers:
            raise RuntimeError("no LLM providers configured (missing API keys?)")
        self.providers = providers
        self.vision = getattr(providers[0], "vision", False)
        self.usage_log: List[Dict[str, Any]] = []
        self.fallback_log: List[str] = []

    def complete_json(self, stage: str, system: str, user: str, image_urls: Optional[List[str]] = None) -> Dict[str, Any]:
        errors = []
        for p in self.providers:
            try:
                out = p.complete_json(stage, system, user, image_urls)
                self.usage_log.extend(getattr(p, "usage_log", [])[-1:])
                return out
            except BudgetExceeded:
                raise
            except (RateLimited, QuotaExhausted, LLMError) as e:
                errors.append(f"{getattr(p, 'name', '?')}: {e}")
                self.fallback_log.append(errors[-1][:200])
                continue
        raise QuotaExhausted("all LLM providers unavailable: " + " | ".join(e[:120] for e in errors))


class FakeLLM:
    """Deterministic offline LLM for tests and --offline dry runs.

    `responder(stage, user_prompt) -> dict` decides the answer. Costs nothing.
    """

    def __init__(self, responder: Callable[[str, str], Dict[str, Any]], vision: bool = False, name: str = "fake"):
        self.responder = responder
        self.vision = vision
        self.name = name
        self.calls: List[Dict[str, Any]] = []
        self.usage_log: List[Dict[str, Any]] = []

    def complete_json(self, stage: str, system: str, user: str, image_urls: Optional[List[str]] = None) -> Dict[str, Any]:
        self.calls.append({"stage": stage, "user": user, "images": image_urls or []})
        return self.responder(stage, user)
