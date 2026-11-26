"""Load config.yaml plus environment variables."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


class Config(dict):
    """A dict with dotted-path access: cfg.get_path("budget.daily_total_usd")."""

    def get_path(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def profile_name(self) -> str:
        return os.getenv("CNW_PROFILE") or self.get("active_chain") or self.get("active_profile", "free_bonus")

    def chain(self) -> list:
        """[(name, profile_dict), ...] for the active chain (or a single named profile)."""
        name = self.profile_name
        profiles = self.get("profiles", {})
        names = (self.get("chains") or {}).get(name) or ([name] if name in profiles else None)
        if not names:
            raise KeyError(f"Unknown chain/profile {name!r}; chains={sorted(self.get('chains') or {})}, "
                           f"profiles={sorted(profiles)}")
        return [(n, profiles[n]) for n in names]

    def resolve_path(self, key: str) -> Path:
        p = Path(self.get_path(f"paths.{key}"))
        return p if p.is_absolute() else ROOT / p


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    path = Path(path or os.getenv("CNW_CONFIG") or DEFAULT_CONFIG)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if overrides:
        data = _deep_merge(data, overrides)
    return Config(data)


def env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")
