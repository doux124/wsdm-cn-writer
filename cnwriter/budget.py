"""Hard spend caps and free-tier quotas.

Two kinds of money:
  * cash      - out-of-pocket spend. The user's rule is $0, so every cash cap defaults to 0.00 and
                any provider with a non-zero cash price is blocked before the first call.
  * credits   - organiser-granted credits (xAI Grok credits, X API credits). Capped separately
                (per day and lifetime) so they last; they are not cash.
Free tiers cost nothing but have request/token/query quotas, tracked as usage counters (Quota).
"""

from __future__ import annotations

import math
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional

from .store import Store

CASH_CAP_KEYS = {
    "llm": "daily_llm_usd",
    "search": "daily_search_usd",
    "x_reads": "daily_x_reads_usd",
}


class BudgetExceeded(RuntimeError):
    pass


class QuotaExhausted(RuntimeError):
    """A free tier's daily/monthly/lifetime allowance is used up (switch provider or stop)."""


def is_credit_category(category: str) -> bool:
    return category.endswith("_credits")


class Budget:
    def __init__(self, store: Store, caps: Dict[str, float], run_id: str):
        self.store = store
        self.caps = caps
        self.run_id = run_id
        self._lock = threading.Lock()
        self._reserved_cash = 0.0
        self._reserved_credits: Dict[str, float] = {}

    def _cap(self, key: str, default: float = 0.0) -> float:
        return float(self.caps.get(key, default))

    def _check_credits(self, category: str, est_usd: float) -> None:
        held = self._reserved_credits.get(category, 0.0)
        day = self.store.spend_today(category) + held
        if day + est_usd > self._cap(f"daily_{category}_usd"):
            raise BudgetExceeded(f"daily {category} cap ${self._cap(f'daily_{category}_usd'):.2f} reached (used ${day:.3f})")
        total = self.store.spend_total(category) + held
        if total + est_usd > self._cap(f"total_{category}_usd"):
            raise BudgetExceeded(f"lifetime {category} cap ${self._cap(f'total_{category}_usd'):.2f} reached (used ${total:.3f})")

    def _check_cash(self, category: str, est_usd: float) -> None:
        cap_key = CASH_CAP_KEYS.get(category)
        if cap_key:
            used = self.store.spend_today(category)
            if used + est_usd > self._cap(cap_key):
                raise BudgetExceeded(f"daily {category} cash cap ${self._cap(cap_key):.2f} reached (used ${used:.3f})")
        cash_today = self._cash_today() + self._reserved_cash
        if cash_today + est_usd > self._cap("daily_total_usd"):
            raise BudgetExceeded(f"daily cash cap ${self._cap('daily_total_usd'):.2f} reached (used ${cash_today:.3f})")
        run = self.store.spend_run(self.run_id) + self._reserved_cash
        if run + est_usd > self._cap("per_run_total_usd"):
            raise BudgetExceeded(f"per-run cash cap ${self._cap('per_run_total_usd'):.2f} reached (used ${run:.3f})")
        month = self.store.spend_month() + self._reserved_cash
        if month + est_usd > self._cap("monthly_total_usd"):
            raise BudgetExceeded(f"monthly cash cap ${self._cap('monthly_total_usd'):.2f} reached (used ${month:.3f})")

    def _cash_today(self) -> float:
        summ = self.store.spend_summary()
        return sum(v for k, v in summ.items() if not is_credit_category(k))

    def reserve(self, category: str, est_usd: float) -> float:
        """Raise BudgetExceeded if est_usd would break a cap; otherwise hold it until settle()."""
        if est_usd <= 0:
            return 0.0
        with self._lock:
            if is_credit_category(category):
                self._check_credits(category, est_usd)
                self._reserved_credits[category] = self._reserved_credits.get(category, 0.0) + est_usd
            else:
                self._check_cash(category, est_usd)
                self._reserved_cash += est_usd
        return est_usd

    def settle(self, category: str, reserved_usd: float, actual_usd: float, detail: str = "") -> None:
        with self._lock:
            if is_credit_category(category):
                self._reserved_credits[category] = max(0.0, self._reserved_credits.get(category, 0.0) - reserved_usd)
            else:
                self._reserved_cash = max(0.0, self._reserved_cash - reserved_usd)
            if actual_usd > 0:
                self.store.add_spend(self.run_id, category, actual_usd, detail)

    def remaining_cash_today(self) -> float:
        return self._cap("daily_total_usd") - self._cash_today()


class Quota:
    """Free-tier allowance for one provider key, e.g. 'llm:gemini:gemma-4-31b-it' or 'search:serper'.

    limits: {"per_day": int, "per_month": int, "lifetime": int}; missing keys mean unlimited.
    Even spreading (2026-12-12), so a pool is neither lost at month end nor used up before the contest ends:
      "spread_month": true          daily cap = what is left of this month's pool / days left in the month
      "spread_until": "YYYY-MM-DD"  daily cap = what is left of the lifetime pool / days left until that date
    Both count from the start of today (UTC) and round up; "per_day", if also given, stays a hard ceiling.
    """

    def __init__(self, store: Store, key: str, limits: Optional[Dict[str, Any]] = None,
                 today: Optional[date] = None):
        self.store = store
        self.key = key
        self.limits = limits or {}
        self._today = today  # tests only
        self._lock = threading.Lock()

    def spread_daily_cap(self) -> Optional[int]:
        today = self._today or datetime.now(timezone.utc).date()
        used_today = self.store.usage_today(self.key)
        caps = []
        if self.limits.get("spread_month") and "per_month" in self.limits:
            last = (date(today.year + (today.month == 12), today.month % 12 + 1, 1) - timedelta(days=1))
            left = self.limits["per_month"] - (self.store.usage_month(self.key) - used_today)
            caps.append(math.ceil(max(0, left) / ((last - today).days + 1)))
        if self.limits.get("spread_until") and "lifetime" in self.limits:
            end = date.fromisoformat(str(self.limits["spread_until"]))
            left = self.limits["lifetime"] - (self.store.usage_total(self.key) - used_today)
            caps.append(math.ceil(max(0, left) / max(1, (end - today).days + 1)))
        return min(caps) if caps else None

    def remaining(self) -> float:
        rem = float("inf")
        if "per_day" in self.limits:
            rem = min(rem, self.limits["per_day"] - self.store.usage_today(self.key))
        spread = self.spread_daily_cap()
        if spread is not None:
            rem = min(rem, spread - self.store.usage_today(self.key))
        if "per_month" in self.limits:
            rem = min(rem, self.limits["per_month"] - self.store.usage_month(self.key))
        if "lifetime" in self.limits:
            rem = min(rem, self.limits["lifetime"] - self.store.usage_total(self.key))
        return rem

    def take(self, n: int = 1) -> None:
        with self._lock:
            if self.remaining() < n:
                raise QuotaExhausted(f"free quota exhausted for {self.key} ({self.limits})")
            self.store.bump_usage(self.key, n)
