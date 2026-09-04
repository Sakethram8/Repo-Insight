# summarize/llm.py
"""LLM backends for writing node and edge summaries.

  anthropic  — the Anthropic SDK, structured JSON output, default claude-opus-5.
  openai     — any OpenAI-compatible /v1/chat/completions endpoint, so a user
               already running Ollama or LM Studio pays nothing and sends no
               code off their machine.
  none       — summaries come only from docstrings and from agents writing back.

Configuration is environment-driven:

    REPO_INSIGHT_SUMMARY_BACKEND = anthropic | openai | none
    REPO_INSIGHT_SUMMARY_MODEL   = model id for the chosen backend
    REPO_INSIGHT_SUMMARY_URL     = base URL for the openai backend
    REPO_INSIGHT_SUMMARY_KEY     = API key for the openai backend
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"
DEFAULT_OPENAI_MODEL = "qwen2.5-coder"

# USD per million tokens (input, output). Used only for the pre-run estimate the
# CLI prints; unknown models simply report no estimate.
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


class SummaryBackend(Protocol):
    name: str
    model: str

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        """Return the model's JSON response as a dict."""


class Usage:
    """Running token and cost tally for one summarization run."""

    def __init__(self, model: str):
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.requests = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.requests += 1

    @property
    def cost_usd(self) -> Optional[float]:
        price = PRICING.get(self.model)
        if price is None:
            return None
        return (self.input_tokens / 1e6) * price[0] + (self.output_tokens / 1e6) * price[1]

    def describe(self) -> str:
        cost = self.cost_usd
        money = f", ${cost:.4f}" if cost is not None else ""
        return (f"{self.requests} requests, {self.input_tokens:,} in / "
                f"{self.output_tokens:,} out tokens{money}")


class AnthropicBackend:
    """Anthropic SDK with structured JSON output.

    Effort is set to low: writing a one-line description of a code skeleton is a
    simple, high-volume task, and low effort is the sanctioned way to spend less
    per item without changing model.
    """

    def __init__(self, model: str = DEFAULT_ANTHROPIC_MODEL, effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.name = f"anthropic:{model}"
        self.usage = Usage(model)

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        import anthropic

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except anthropic.RateLimitError as exc:
            logger.warning("rate limited: %s", exc)
            raise
        except anthropic.APIStatusError as exc:
            logger.warning("API error %s: %s", exc.status_code, exc.message)
            raise
        except anthropic.APIConnectionError as exc:
            logger.warning("connection error: %s", exc)
            raise

        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            logger.warning("request refused: %s", getattr(response.stop_details, "explanation", ""))
            return {}
        text = next((b.text for b in response.content if b.type == "text"), "")
        return _loads(text)


class OpenAICompatibleBackend:
    """Any OpenAI-compatible chat endpoint — Ollama, LM Studio, llama.cpp, vLLM.

    Local models rarely honour a JSON schema, so the schema is described in the
    prompt and the response is parsed defensively.
    """

    def __init__(self, base_url: str, model: str = DEFAULT_OPENAI_MODEL,
                 api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = f"openai:{model}"
        self.usage = Usage(model)

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        import urllib.request

        payload = json.dumps({
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system + "\n\nRespond with JSON only."},
                {"role": "user", "content": user},
            ],
        }).encode()

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read())

        usage = data.get("usage") or {}
        self.usage.add(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        return _loads(data["choices"][0]["message"]["content"])


def get_summary_backend(prefer: Optional[str] = None,
                        model: Optional[str] = None) -> Optional[SummaryBackend]:
    """Return the configured summary backend, or None when summaries are off."""
    choice = (prefer or os.getenv("REPO_INSIGHT_SUMMARY_BACKEND", "auto")).lower()
    model = model or os.getenv("REPO_INSIGHT_SUMMARY_MODEL")
    url = os.getenv("REPO_INSIGHT_SUMMARY_URL")
    key = os.getenv("REPO_INSIGHT_SUMMARY_KEY")

    if choice == "none":
        return None

    if choice in ("openai", "auto") and url:
        return OpenAICompatibleBackend(url, model or DEFAULT_OPENAI_MODEL, key)

    if choice in ("anthropic", "auto"):
        if choice == "auto" and not (os.getenv("ANTHROPIC_API_KEY")
                                     or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            # An `ant auth login` profile also works, but auto-mode should not
            # start spending money without an explicit signal.
            return None
        try:
            return AnthropicBackend(model or DEFAULT_ANTHROPIC_MODEL)
        except ImportError:
            logger.info("anthropic SDK not installed — pip install 'repo-insight[llm]'")
        except Exception as exc:
            logger.warning("Anthropic backend unavailable: %s", exc)

    return None


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def _loads(text: str) -> dict[str, Any]:
    """Parse JSON from a model response, tolerating fences and stray prose."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    logger.warning("could not parse JSON from model response (%d chars)", len(text))
    return {}


__all__ = [
    "SummaryBackend", "AnthropicBackend", "OpenAICompatibleBackend",
    "get_summary_backend", "Usage", "PRICING",
    "DEFAULT_ANTHROPIC_MODEL", "DEFAULT_OPENAI_MODEL",
]
