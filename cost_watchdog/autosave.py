"""Auto-save: fix waste in the proxy instead of only reporting it.

Two savers, both off unless ``autosave.toml`` (path override: AUTOSAVE_FILE)
switches them on for a feature:

    cache   answer an identical request again without calling the provider
    route   send short, easy calls on an expensive model to the cheaper model
            in the price table

This module holds the settings and the routing decision; the cache itself is in
``cache.py``.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import waste
from .fingerprint import estimate_prompt_tokens
from .pricing import lookup

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "autosave.toml"

# Values of the ``saved_by`` column in the call log.
CACHE = "cache"
REROUTE = "reroute"

# Response headers that tell the caller what happened.
CACHE_HEADER = "x-watchdog-cache"        # "hit"
REROUTE_HEADER = "x-watchdog-rerouted"   # "gpt-4o -> gpt-4o-mini"


@dataclass(frozen=True)
class FeatureSettings:
    cache: bool = False
    cache_minutes: float = waste.DUPLICATE_WINDOW.total_seconds() / 60
    route: bool = False


OFF = FeatureSettings()


@dataclass
class AutosaveConfig:
    features: dict[str, FeatureSettings] = field(default_factory=dict)

    def for_feature(self, feature: str) -> FeatureSettings:
        return self.features.get(feature, OFF)


def autosave_path() -> Path:
    return Path(os.environ.get("AUTOSAVE_FILE", DEFAULT_FILE))


_KEYS = {"feature", "cache", "cache_minutes", "route"}


def parse(text: str) -> AutosaveConfig:
    data = tomllib.loads(text)
    features: dict[str, FeatureSettings] = {}
    for i, raw in enumerate(data.get("autosave", []), start=1):
        unknown = set(raw) - _KEYS
        if unknown:
            raise ValueError(f"autosave {i}: unknown setting {sorted(unknown)}; use {sorted(_KEYS)}")
        feature = raw.get("feature")
        if not isinstance(feature, str) or not feature:
            raise ValueError(f"autosave {i}: feature is required (auto-save is switched on per feature)")
        if feature in features:
            raise ValueError(f"autosave {i}: feature {feature!r} is listed twice")
        for key in ("cache", "route"):
            if not isinstance(raw.get(key, False), bool):
                raise ValueError(f"autosave {i}: {key} must be true or false")
        minutes = raw.get("cache_minutes", FeatureSettings.cache_minutes)
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not minutes > 0:
            raise ValueError(f"autosave {i}: cache_minutes must be a positive number")
        features[feature] = FeatureSettings(raw.get("cache", False), float(minutes), raw.get("route", False))
    return AutosaveConfig(features)


_loaded: dict[Path, tuple[float, AutosaveConfig]] = {}


def load(path: Path | None = None) -> AutosaveConfig:
    """Load the settings, re-reading the file only when it changes. No file = all off."""
    path = path or autosave_path()
    if not path.exists():
        return AutosaveConfig()
    mtime = path.stat().st_mtime
    cached = _loaded.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    config = parse(path.read_text(encoding="utf-8"))
    _loaded[path] = (mtime, config)
    return config


# ---- Routing ----

_DATE_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}")


def _priced_exactly(model: str) -> bool:
    """True for a model in the price table or a dated version of one.

    The price lookup matches by prefix, which is fine for logging but would
    also match different products such as ``gpt-4o-audio-preview``.
    """
    found = lookup(model)
    if found is None:
        return False
    rest = model.lower()[len(found[0]):]
    return rest == "" or _DATE_SUFFIX.fullmatch(rest) is not None


def _plain_text(body: dict[str, Any]) -> bool:
    """No tools, images, audio or JSON schema: the token estimate cannot see those."""
    if body.get("tools") or body.get("functions"):
        return False
    if (body.get("response_format") or {}).get("type") == "json_schema":
        return False
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list) and any(part.get("type") != "text" for part in content):
            return False
    return True


def cheaper_model(body: dict[str, Any]) -> str | None:
    """The model to use instead if this is an easy call on an expensive model, else None.

    Uses the waste finder's thresholds. The length of the answer is not known
    before the call, so only calls whose own token limit keeps the answer
    within the threshold count as easy.
    """
    model = body["model"]
    if not _priced_exactly(model):
        return None
    price = lookup(model)[1]
    if price.tier != "expensive" or not price.cheaper_alternative:
        return None
    limit = body.get("max_completion_tokens") or body.get("max_tokens")
    if not limit or limit > waste.EASY_MAX_OUTPUT_TOKENS or (body.get("n") or 1) > 1:
        return None
    if not _plain_text(body) or estimate_prompt_tokens(body["messages"]) > waste.EASY_MAX_INPUT_TOKENS:
        return None
    return price.cheaper_alternative
