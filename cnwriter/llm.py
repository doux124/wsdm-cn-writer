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

CHARS_PER_TOKEN = 3.0  # conservative: under-estimating made Groq reject a request as too large
IMAGE_TOKENS = 600  # rough per-image input cost, for rate limiting and budgeting
# 2026-12-05: added to the prompt when the post has photos or video that this model is not shown
NO_VISION_NOTICE = ("\n\nIMPORTANT: this post's photos or video are NOT shown to you. Do not say what the media shows, "
                    "depicts or does not show. You may state a fact about the media only when a source says it "
                    "(for example that a source identified the video as AI-generated or from an earlier event).")
SAW_IMAGES_KEY = "_saw_images"  # set on a complete_json result when image URLs were offered: were they attached?
PROVIDER_KEY = "_provider"  # 2026-12-12: set by MultiLLM on every result: the provider that answered


def saw_images(messages: List[Dict[str, Any]]) -> bool:
    return any(isinstance(m.get("content"), list) and any(pt.get("type") == "image_url" for pt in m["content"])
               for m in messages)


class LLMError(RuntimeError):
    pass


class RateLimited(LLMError):
    pass


def extract_json(text: str) -> Dict[str, Any]:
    """Parse the first JSON object in text (tolerates code fences and reasoning preambles)."""
    if not text:
        raise LLMError("empty LLM response")
    text = text.strip()
    # reasoning blocks: <think>..</think> (Qwen), <thought>..</thought> (Gemma 4 on the Gemini API)
    text = re.sub(r"<(think|thought)>.*?</\1>", "", text, flags=re.S).strip()
    if re.match(r"<(think|thought)>", text):  # unclosed: output was cut inside the reasoning
        raise LLMError("LLM output truncated inside its reasoning block (raise max_output_tokens)")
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
        self.max_tokens = {**llm_cfg.get("max_output_tokens", {}), **(profile.get("max_output_tokens") or {})}
        if "openrouter.ai" in self.base_url and self.billing == "free":
            bad = [m for m in self.models.values() if not str(m).endswith(":free")]
            if bad:  # $0 rule: on OpenRouter only ":free" variants are guaranteed to cost nothing
                raise RuntimeError(f"{self.name}: refusing non-free OpenRouter models {bad}")
        self.timeout_s = int(profile.get("timeout_s", llm_cfg.get("timeout_s", 120)))
        self.retries = int(profile.get("retries", llm_cfg.get("retries", 1)))
        self.backoff_s = float(profile.get("backoff_s", llm_cfg.get("backoff_s", 2)))
        self.budget = budget
        lim = profile.get("limits") or {}
        self.limiter = RateLimiter(lim.get("rpm"), lim.get("tpm"), float(lim.get("max_wait_s", 120)))
        # 2026-12-15: Groq counts max_tokens against TPM; the Gemini API counts input tokens only (its docs: "Tokens per
        # minute (input)"). Counting Gemma's 3-4K output caps throttled it to about half its real TPM.
        self.tpm_counts_output = bool(lim.get("tpm_counts_output", True))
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
        if image_urls and self.vision:
            parts: List[Dict[str, Any]] = [{"type": "text", "text": user if self.system_role else system + "\n\n" + user}]
            for u in image_urls[:3]:
                src = _image_to_data_url(u, self.session) if self.image_mode == "data_url" else u
                if src:
                    parts.append({"type": "image_url", "image_url": {"url": src}})
            if len(parts) > 1:
                if self.system_role:
                    return [{"role": "system", "content": system}, {"role": "user", "content": parts}]
                return [{"role": "user", "content": parts}]
        if image_urls:
            # 2026-12-05: the post has media this model will not see (no vision, or every image failed to load)
            user = user + NO_VISION_NOTICE
        if self.system_role:
            return [{"role": "system", "content": system}, {"role": "user", "content": user}]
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
            self.limiter.acquire(est_tokens + (max_tokens if self.tpm_counts_output else 0))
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
                if resp.status_code in (500, 502, 503, 504):
                    raise LLMError(f"{self.name} HTTP {resp.status_code} (overloaded): {resp.text[:120]}")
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
                choice = (data.get("choices") or [{}])[0]
                text = choice.get("message", {}).get("content") or ""
                if not text.strip():
                    # 2026-12-15: Gemma 31B answered '' in a run that then stopped; say why (length? safety?)
                    raise LLMError(f"{self.name} empty reply (finish_reason={choice.get('finish_reason')!r}, "
                                   f"usage={usage})")
                out = extract_json(text)
                if isinstance(out, dict) and image_urls:
                    out[SAW_IMAGES_KEY] = saw_images(messages)
                return out
            except RateLimited:
                raise
            except (LLMError, requests.RequestException, ValueError) as e:
                last_err = e
                if attempt < self.retries:
                    # free tiers often answer 503 "high demand": back off before retrying
                    time.sleep(self.backoff_s * (attempt + 1))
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

    def __init__(self, providers: List[Any], trip_after: int = 2, cooldown_s: float = 900.0,
                 stage_order: Optional[Dict[str, List[str]]] = None,
                 vision_first: Optional[Dict[str, List[str]]] = None,
                 stage_skip: Optional[Dict[str, List[str]]] = None):
        if not providers:
            raise RuntimeError("no LLM providers configured (missing API keys?)")
        self.providers = providers
        # 2026-12-04: optional per-stage provider order (e.g. the high-volume model for triage, the strongest
        # model for draft and verify). Providers not named for a stage keep their chain order after the named ones.
        self.stage_order = stage_order or {}
        # 2026-12-10: {stage: [provider names]}: for a post with images, these providers go first in that stage
        # (in the order given; only vision-capable ones count), then the usual stage order.
        # Shadow 4-10 Dec: of 6 notes Grok wrote and the no-vision Qwen draft missed, 4 were on image/video
        # posts (e.g. "these images are AI-generated" per Snopes: Qwen could not tie the source to the media).
        self.vision_first = {k: list(v or []) for k, v in (vision_first or {}).items()}
        # 2026-12-15: {stage: [provider names]} never used for that stage. On 14 Dec AI Studio Gemma answered 503 from
        # 13:47 UTC, triage fell over to Groq and used up Qwen's 190K tokens, and every run stopped for 10 h. Qwen is
        # the first drafter for text posts and the first verifier, so triage must not spend its tokens.
        self.stage_skip = {k: set(v or []) for k, v in (stage_skip or {}).items()}
        # circuit breaker: a provider that fails `trip_after` times in a row is skipped for `cooldown_s`
        self.trip_after = trip_after
        self.cooldown_s = cooldown_s
        self._fails: Dict[str, int] = {}
        self._down_until: Dict[str, float] = {}
        self._lock = threading.Lock()
        self.vision = getattr(providers[0], "vision", False)
        self.usage_log: List[Dict[str, Any]] = []
        self.fallback_log: List[str] = []

    def _ordered(self, stage: str, has_images: bool = False) -> List[Any]:
        want = self.stage_order.get(stage) or []
        rank = {n: i for i, n in enumerate(want)}
        first = [n for n in self.vision_first.get(stage, [])] if has_images else []
        first = [n for n in first if any(getattr(p, "name", None) == n and getattr(p, "vision", False)
                                         for p in self.providers)]
        skip = self.stage_skip.get(stage, set())
        return sorted([p for p in self.providers if getattr(p, "name", None) not in skip], key=lambda p: (first.index(p.name) if getattr(p, "name", None) in first
                                                     else len(first),
                                                     rank.get(getattr(p, "name", "?"), len(want)),
                                                     self.providers.index(p)))

    def complete_json(self, stage: str, system: str, user: str, image_urls: Optional[List[str]] = None) -> Dict[str, Any]:
        errors = []
        for p in self._ordered(stage, bool(image_urls)):
            name = getattr(p, "name", "?")
            with self._lock:
                if self._down_until.get(name, 0) > time.monotonic():
                    errors.append(f"{name}: circuit open")
                    continue
            try:
                out = p.complete_json(stage, system, user, image_urls)
                if isinstance(out, dict):
                    out[PROVIDER_KEY] = name
                self.usage_log.extend(getattr(p, "usage_log", [])[-1:])
                with self._lock:
                    self._fails[name] = 0
                return out
            except BudgetExceeded:
                raise
            except (RateLimited, QuotaExhausted, LLMError) as e:
                errors.append(f"{name}: {e}")
                self.fallback_log.append(errors[-1][:200])
                with self._lock:
                    self._fails[name] = self._fails.get(name, 0) + 1
                    if isinstance(e, QuotaExhausted) or self._fails[name] >= self.trip_after:
                        self._down_until[name] = time.monotonic() + self.cooldown_s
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
        out = self.responder(stage, user)
        if isinstance(out, dict) and image_urls:
            out = {**out, SAW_IMAGES_KEY: self.vision}
        return out
