# summarize/modes.py
"""Who writes summaries, decided by the user and nobody else.

    off     docstrings and generated outlines only; nothing is sent anywhere
    api     a hosted model: Anthropic, OpenAI, or any OpenAI-compatible service
    local   a model server on this machine (Ollama, LM Studio, llama.cpp, vLLM)
    agent   the user's coding agent, working through the MCP server

Precedence: command-line flags → environment → .repo-insight/config.toml →
~/.config/repo-insight/config.toml. With no mode chosen anywhere, nothing runs:
an API key being present is not a decision to spend it.

    [summaries]
    mode = "api"
    max_cost_usd = 5.0                 # a run estimated above this is refused
    [summaries.api]
    provider = "anthropic"             # anthropic | openai | openai-compatible
    model = "claude-sonnet-5-5"
    [summaries.local]
    runtime = "auto"                   # auto | ollama | llamacpp
    url = "http://localhost:11434/v1"  # a server you already run; else one is managed here
    model = "qwen2.5-coder:7b"         # omit to let the machine's memory decide
    max_minutes = 60                   # refuse a run measured to take longer

Older environment variables still work: REPO_INSIGHT_SUMMARY_BACKEND
(anthropic → api, openai → local with REPO_INSIGHT_SUMMARY_URL, none → off),
REPO_INSIGHT_SUMMARY_URL, REPO_INSIGHT_SUMMARY_MODEL, REPO_INSIGHT_SUMMARY_KEY.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from ..config import load_config
from .llm import (
    DEFAULT_ANTHROPIC_MODEL, AnthropicBackend, BackendError, OpenAICompatibleBackend, openai_backend,
)

MODES = ("off", "api", "local", "agent")
PROVIDERS = ("anthropic", "openai", "openai-compatible")
DEFAULT_MAX_COST_USD = 5.0


@dataclass
class SummarySettings:
    mode: Optional[str] = None         # None: never chosen
    provider: str = "anthropic"
    model: Optional[str] = None
    url: Optional[str] = None
    key: Optional[str] = None
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    runtime: str = "auto"              # local mode: auto | ollama | llamacpp
    model_path: Optional[str] = None   # local mode: a GGUF file of your own
    max_minutes: float = 60.0          # local mode: refuse runs measured to take longer
    gpu: str = "auto"                  # local mode: auto | off (a GPU that crashes under load)

    @property
    def effective_model(self) -> Optional[str]:
        if self.model:
            return self.model
        if self.mode == "api" and self.provider == "anthropic":
            return DEFAULT_ANTHROPIC_MODEL
        return None


def load_settings(repo_root: Optional[str | Path] = None, *, mode: Optional[str] = None,
                  provider: Optional[str] = None, model: Optional[str] = None,
                  max_cost_usd: Optional[float] = None,
                  environ: Optional[Mapping[str, str]] = None) -> SummarySettings:
    environ = os.environ if environ is None else environ
    config = load_config(repo_root, environ=environ)
    settings = SummarySettings(
        mode=config.get("summaries.mode"),
        provider=config.get("summaries.api.provider") or "anthropic",
        max_cost_usd=float(config.get("summaries.max_cost_usd", DEFAULT_MAX_COST_USD)),
    )

    # Legacy environment variables sit between config files and flags.
    legacy = (environ.get("REPO_INSIGHT_SUMMARY_BACKEND") or "").lower()
    if legacy == "none":
        settings.mode = "off"
    elif legacy == "anthropic":
        settings.mode, settings.provider = "api", "anthropic"
    elif legacy == "openai" or (legacy in ("", "auto") and environ.get("REPO_INSIGHT_SUMMARY_URL")
                                and settings.mode is None):
        settings.mode = "local"

    if mode:
        settings.mode = mode
    if provider:
        settings.provider = provider
    if max_cost_usd is not None:
        settings.max_cost_usd = max_cost_usd

    section = "summaries.local" if settings.mode == "local" else "summaries.api"
    settings.url = environ.get("REPO_INSIGHT_SUMMARY_URL") or config.get(f"{section}.url")
    settings.key = environ.get("REPO_INSIGHT_SUMMARY_KEY")
    settings.model = model or environ.get("REPO_INSIGHT_SUMMARY_MODEL") or config.get(f"{section}.model")
    settings.runtime = config.get("summaries.local.runtime") or "auto"
    settings.model_path = config.get("summaries.local.model_path")
    settings.max_minutes = float(config.get("summaries.local.max_minutes", 60.0))
    settings.gpu = str(config.get("summaries.local.gpu") or "auto").lower()
    return settings


def build_backend(settings: SummarySettings):
    """(backend, None) when summaries can run; (None, reason) when they can't."""
    if settings.mode is None:
        return None, "no summary mode chosen"
    if settings.mode not in MODES:
        return None, f"unknown summary mode {settings.mode!r} (choose {', '.join(MODES)})"
    if settings.mode == "off":
        return None, "summaries are off"
    if settings.mode == "agent":
        return None, ("agent mode: summaries are written by your coding agent through the MCP "
                      "server, which cannot drive it from here")

    if settings.mode == "local":
        # Without a server of the user's own, the CLI manages one (summarize/local.py).
        if not settings.url:
            return None, "local mode runs through summarize/local.py, not here"
        if not settings.model:
            return None, "local mode needs a model: set summaries.local.model or pass --model"
        return OpenAICompatibleBackend(settings.url, settings.model, settings.key, name="local"), None

    if settings.provider not in PROVIDERS:
        return None, f"unknown provider {settings.provider!r} (choose {', '.join(PROVIDERS)})"
    if settings.provider == "anthropic":
        try:
            return AnthropicBackend(settings.effective_model), None
        except ImportError:
            return None, "the Anthropic SDK is not installed: pip install 'repo-insight-mcp[llm]'"
        except BackendError as exc:
            return None, str(exc)
    if not settings.model:
        return None, f"the {settings.provider} provider needs a model: pass --model"
    if settings.provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            return None, "the openai provider needs OPENAI_API_KEY"
        return openai_backend(settings.model, key), None
    if not settings.url:
        return None, "the openai-compatible provider needs summaries.api.url"
    return OpenAICompatibleBackend(settings.url, settings.model, settings.key), None


__all__ = ["SummarySettings", "load_settings", "build_backend", "MODES", "PROVIDERS",
           "DEFAULT_MAX_COST_USD"]
