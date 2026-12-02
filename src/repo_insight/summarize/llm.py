# summarize/llm.py
"""LLM backends for writing node, edge and roll-up summaries.

  anthropic          the Anthropic SDK with structured JSON output; default
                     claude-sonnet-5-5 at low effort
  openai             OpenAI's hosted API with JSON-schema structured output;
                     the model must be named, there is no default
  openai-compatible  any /v1/chat/completions endpoint: Ollama, LM Studio,
                     llama.cpp, vLLM. Local models rarely honour a schema, so it
                     is described in the prompt and the reply parsed defensively.

Which one runs, and whether any does, is decided in summarize/modes.py from the
user's explicit choice. Nothing here starts spending because a key happens to be
set in the environment.
"""

from __future__ import annotations

import json
import logging
import threading
import re
import urllib.error
import urllib.request
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
OPENAI_URL = "https://api.openai.com/v1"

# USD per million tokens (input, output), for the estimate printed before a run
# and the running tally checked against the cost cap. Unknown models report no
# price. Thinking tokens are billed as output and are not in the estimate.
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),        # prompts up to 100k tokens ($0.50 / $2.50 beyond)
    "claude-haiku-4-5": (1.0, 5.0),
}

# Models that reject the effort parameter (it errors on these rather than being ignored).
_NO_EFFORT = ("claude-haiku-4-5", "claude-sonnet-4-5")
# Models whose safety classifiers can decline a request; `fallbacks: "default"`
# re-runs a declined batch on Anthropic's recommended fallback model server-side.
_FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5",
                    "claude-fable-5-1", "claude-fable-5-2")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class BackendError(RuntimeError):
    """A request that failed. *fatal* means every later request would fail the
    same way (bad credentials, unknown model, a rejected parameter), so the run
    should stop instead of reporting the same error for every batch."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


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
        self._lock = threading.Lock()          # requests may run in parallel

    def add(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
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

    Effort is low where the model accepts it: a one-line description of a code
    skeleton is simple, high-volume work. Thinking stays at the model's default
    (adaptive on current models); max_tokens leaves room for it, since thinking counts
    against the cap and a cut-off response is unparseable JSON.
    """

    def __init__(self, model: str = DEFAULT_ANTHROPIC_MODEL, effort: str = "low"):
        import anthropic

        # Bulk runs meet rate limits; let the SDK back off longer than its default.
        self.client = anthropic.Anthropic(max_retries=5)
        # The SDK only notices missing credentials when a request is built, and
        # then as a bare TypeError; check up front so a run fails once, clearly.
        if not (self.client.api_key or self.client.auth_token or self.client.credentials):
            raise BackendError("no Anthropic credentials: set ANTHROPIC_API_KEY or run "
                               "`ant auth login`", fatal=True)
        self.model = model
        self.effort = effort if not model.startswith(_NO_EFFORT) else None
        self.fallbacks = model in _FALLBACK_MODELS
        self.name = f"anthropic:{model}"
        self.usage = Usage(model)

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        import anthropic

        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort:
            output_config["effort"] = self.effort
        request = dict(model=self.model, max_tokens=max(max_tokens, 16000), system=system,
                       messages=[{"role": "user", "content": user}], output_config=output_config)
        try:
            if self.fallbacks:
                response = self.client.beta.messages.create(
                    **request, betas=[_FALLBACK_BETA], fallbacks="default")
            else:
                response = self.client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise BackendError("Anthropic rejected the credentials: set ANTHROPIC_API_KEY "
                               "or run `ant auth login`", fatal=True) from exc
        except anthropic.PermissionDeniedError as exc:
            raise BackendError(f"the API key cannot use {self.model}: {exc.message}",
                               fatal=True) from exc
        except anthropic.NotFoundError as exc:
            raise BackendError(f"unknown model {self.model!r}: {exc.message}", fatal=True) from exc
        except anthropic.BadRequestError as exc:
            raise BackendError(f"request rejected: {exc.message}", fatal=True) from exc
        except anthropic.RateLimitError as exc:
            raise BackendError(f"rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise BackendError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise BackendError(f"could not reach the API: {exc}") from exc

        self.usage.add(response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            raise BackendError("the model declined this batch")
        if response.stop_reason == "max_tokens":
            raise BackendError("the response was cut off at max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), "")
        return _loads(text)


class OpenAICompatibleBackend:
    """A /v1/chat/completions endpoint.

    *structured* sends the schema as `response_format: json_schema` (OpenAI's
    hosted API honours it strictly). Otherwise the schema is described in the
    prompt and the reply parsed defensively, which is what local servers need.
    """

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None,
                 structured: bool = False, name: str = "openai-compatible"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.structured = structured
        self.name = f"{name}:{model}"
        self.usage = Usage(model)

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model}
        if self.structured:
            body["max_completion_tokens"] = max(max_tokens, 16000)
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "summaries", "schema": schema, "strict": True}}
            body["messages"] = [{"role": "system", "content": system},
                                {"role": "user", "content": user}]
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = 0
            body["response_format"] = {"type": "json_object"}
            body["messages"] = [
                {"role": "system", "content": system + "\n\nRespond with JSON only, shaped like: "
                 + json.dumps(_example(schema))},
                {"role": "user", "content": user},
            ]

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            fatal = exc.code in (400, 401, 403, 404)
            raise BackendError(f"{self.base_url} returned {exc.code}: {detail}", fatal=fatal) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError(f"could not reach {self.base_url}: {exc}",
                               fatal=isinstance(exc, urllib.error.URLError)) from exc

        usage = data.get("usage") or {}
        self.usage.add(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        choice = (data.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise BackendError("the response was cut off at the token limit")
        message = choice.get("message") or {}
        if message.get("refusal"):
            raise BackendError("the model declined this batch")
        return _loads(message.get("content") or "")


def openai_backend(model: str, api_key: str) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(OPENAI_URL, model, api_key, structured=True, name="openai")


def _example(schema: dict) -> Any:
    """A minimal instance of *schema*, to show a local model the expected shape."""
    kind = schema.get("type")
    if kind == "object":
        return {key: _example(value) for key, value in schema.get("properties", {}).items()}
    if kind == "array":
        return [_example(schema.get("items", {}))]
    return "..." if kind == "string" else None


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
    "SummaryBackend", "AnthropicBackend", "OpenAICompatibleBackend", "openai_backend",
    "BackendError", "Usage", "PRICING", "DEFAULT_ANTHROPIC_MODEL", "OPENAI_URL",
]
