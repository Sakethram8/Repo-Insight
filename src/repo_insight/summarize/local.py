# summarize/local.py
"""Running the summary model on this machine.

Three ways, in the order they are tried:

  server     a model server the user already runs (summaries.local.url) — used
             as it is, never started or stopped here
  ollama     Ollama: started if it is installed but not running, the model
             pulled if it is missing, kept loaded for the run, then unloaded;
             a server we started is stopped again
  llamacpp   llama-cpp-python in this process, with a GGUF downloaded from
             Hugging Face (pip install 'repo-insight-mcp[local]')

Which model is a memory fit comes from compute.py. How long a run will actually
take is measured from the model once it is loaded, not guessed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from ..compute import Hardware, ModelTier, probe_hardware, recommend
from .llm import BackendError, OpenAICompatibleBackend, Usage, _loads

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://127.0.0.1:11434"
KEEP_ALIVE = "30m"          # hold the model in memory between batches
START_TIMEOUT = 30.0
DEFAULT_MAX_MINUTES = 60.0


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


class Ollama:
    """Enough of Ollama's HTTP API to run a summarization pass."""

    def __init__(self, host: Optional[str] = None, *, which: Callable = shutil.which,
                 popen: Callable = subprocess.Popen, opener: Callable = urllib.request.urlopen,
                 log_dir: Optional[Path] = None):
        host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
        if "://" not in host:
            host = f"http://{host}"
        self.host = host.rstrip("/")
        self.which, self.popen, self.opener = which, popen, opener
        self.log_dir = log_dir
        self.process = None          # set only when we started the server
        self._log = None

    # -- state ---------------------------------------------------------------

    def version(self) -> Optional[str]:
        try:
            return self._get("/api/version").get("version")
        except BackendError:
            return None

    def installed(self) -> bool:
        return bool(self.which("ollama"))

    def models(self) -> set[str]:
        try:
            return {model["name"] for model in self._get("/api/tags").get("models", [])}
        except BackendError:
            return set()

    def has(self, model: str) -> bool:
        names = self.models()
        return model in names or f"{model}:latest" in names

    # -- lifecycle -----------------------------------------------------------

    def start(self, timeout: float = START_TIMEOUT, sleep: Callable = time.sleep) -> bool:
        """Start `ollama serve` if it isn't running. True if we started it."""
        if self.version():
            return False
        if not self.installed():
            raise BackendError("Ollama is not installed: https://ollama.com/download", fatal=True)
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_dir / "ollama.log", "ab")
        self.process = self.popen(["ollama", "serve"], stdout=self._log or subprocess.DEVNULL,
                                  stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.version():
                return True
            sleep(0.25)
        self.stop()
        raise BackendError(f"`ollama serve` did not come up within {timeout:.0f}s", fatal=True)

    def pull(self, model: str, progress: Optional[Callable[[str], None]] = None) -> None:
        """Download a model, reporting progress as it goes."""
        last = -1
        for update in self._stream("/api/pull", {"model": model}):
            if update.get("error"):
                raise BackendError(f"pulling {model}: {update['error']}", fatal=True)
            total, done = update.get("total") or 0, update.get("completed") or 0
            if progress and total:
                percent = int(done * 100 / total)
                if percent >= last + 5:
                    last = percent
                    progress(f"downloading {model}: {percent}% of {total / 1e9:.1f} GB")
        if progress:
            progress(f"{model} ready")

    def cpu_variant(self, model: str) -> str:
        """A copy of *model* that never touches the GPU. It shares the weights, so it
        costs no disk, and unlike an environment variable it also works on a server
        we did not start."""
        name = model.replace(":", "-").replace("/", "-") + "-cpu"
        self._post("/api/create", {"model": name, "from": model,
                                   "parameters": {"num_gpu": 0}, "stream": False})
        return name

    def preload(self, model: str, keep_alive: str = KEEP_ALIVE) -> None:
        """Load the model and hold it in memory for the run."""
        self._post("/api/generate", {"model": model, "keep_alive": keep_alive})

    def unload(self, model: str) -> None:
        try:
            self._post("/api/generate", {"model": model, "keep_alive": 0})
        except BackendError as exc:
            logger.debug("unloading %s: %s", model, exc)

    def stop(self) -> None:
        """Stop the server, but only if we were the ones who started it."""
        if self.process is None:
            return
        try:
            self.process.terminate()
            self.process.wait(timeout=10)
        except Exception:
            logger.debug("terminating ollama failed", exc_info=True)
        finally:
            self.process = None
            if self._log is not None:
                self._log.close()
                self._log = None

    # -- transport -----------------------------------------------------------

    def _get(self, path: str) -> dict:
        return self._request(path, None)

    def _post(self, path: str, payload: dict) -> dict:
        return self._request(path, payload)

    def _request(self, path: str, payload: Optional[dict]) -> dict:
        request = urllib.request.Request(
            f"{self.host}{path}",
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.opener(request, timeout=300) as response:
                body = response.read()
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise BackendError(f"Ollama at {self.host}: {exc}") from exc
        return json.loads(body or b"{}")

    def _stream(self, path: str, payload: dict) -> Iterator[dict]:
        request = urllib.request.Request(
            f"{self.host}{path}", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with self.opener(request, timeout=3600) as response:
                for line in response:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise BackendError(f"Ollama at {self.host}: {exc}") from exc


# ---------------------------------------------------------------------------
# llama.cpp, in this process
# ---------------------------------------------------------------------------


class LlamaCppBackend:
    """llama-cpp-python. Its grammar enforces the JSON schema, which local
    models otherwise tend to ignore."""

    def __init__(self, model_path: str | Path, n_ctx: int = 8192, n_gpu_layers: int = -1):
        from llama_cpp import Llama

        self.model = Path(model_path).name
        self.name = f"llamacpp:{self.model}"
        self.usage = Usage(self.model)
        self.llama = Llama(model_path=str(model_path), n_ctx=n_ctx,
                           n_gpu_layers=n_gpu_layers, verbose=False)

    def complete_json(self, system: str, user: str, schema: dict,
                      max_tokens: int = 4000) -> dict[str, Any]:
        try:
            response = self.llama.create_chat_completion(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                response_format={"type": "json_object", "schema": schema},
                max_tokens=max_tokens, temperature=0,
            )
        except Exception as exc:                      # llama.cpp raises plain exceptions
            raise BackendError(f"llama.cpp failed: {exc}") from exc
        usage = response.get("usage") or {}
        self.usage.add(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        choice = (response.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            raise BackendError("the response was cut off at the token limit")
        return _loads((choice.get("message") or {}).get("content") or "")


def download_gguf(tier: ModelTier, progress: Optional[Callable[[str], None]] = None) -> Path:
    """Fetch a tier's GGUF from Hugging Face, including every shard of a split file."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise BackendError("llama.cpp needs huggingface-hub: pip install 'repo-insight-mcp[local]'",
                           fatal=True) from exc
    if not tier.gguf_repo:
        raise BackendError(f"{tier.label} has no downloadable GGUF; set summaries.local.model_path",
                           fatal=True)
    files = sorted(name for name in HfApi().list_repo_files(tier.gguf_repo)
                   if name.lower().endswith(".gguf") and tier.gguf_match in name.lower())
    if not files:
        raise BackendError(f"no {tier.gguf_match} file in {tier.gguf_repo}", fatal=True)
    paths = []
    for index, name in enumerate(files, start=1):
        if progress:
            progress(f"downloading {tier.label} ({index}/{len(files)}: {name})")
        paths.append(Path(hf_hub_download(tier.gguf_repo, name)))
    return paths[0]              # llama.cpp finds the other shards beside it


# ---------------------------------------------------------------------------
# Choosing and running a local model
# ---------------------------------------------------------------------------


@dataclass
class LocalPlan:
    runtime: str                       # server | ollama | llamacpp
    model: str
    detail: str
    download_gb: float = 0.0
    needs_download: bool = False
    tier: Optional[ModelTier] = None
    hardware: Optional[Hardware] = None
    cpu_only: bool = False             # the GPU is there but was turned off


def plan_local(settings, *, hardware: Optional[Hardware] = None,
               ollama: Optional[Ollama] = None,
               runtime: str = "auto") -> tuple[Optional[LocalPlan], Optional[str]]:
    """How a local run would happen on this machine, or why it can't."""
    if settings.url:
        if not settings.model:
            return None, "local mode needs a model: set summaries.local.model or pass --model"
        return LocalPlan("server", settings.model, f"your model server at {settings.url}"), None

    hardware = hardware or probe_hardware()
    cpu_only = getattr(settings, "gpu", "auto") == "off"
    set_aside = ""
    if cpu_only:
        set_aside = " (GPU turned off in summaries.local.gpu)" if hardware.gpu or hardware.unified else ""
        hardware = hardware.without_gpu()
    ollama = ollama or Ollama()
    if runtime in ("auto", "ollama") and (ollama.version() or ollama.installed()):
        model, tier = settings.model, None
        if not model:
            tier = recommend(hardware, runtime="ollama")
            if tier is None:
                return None, (f"no local model fits this machine ({hardware.describe()}); "
                              "use --mode api, or point summaries.local.url at a server elsewhere")
            model = tier.ollama
        running = ollama.version() is not None
        return LocalPlan("ollama", model,
                         f"Ollama on {hardware.describe()}{set_aside}"
                         + ("" if running else ", which will be started"),
                         download_gb=tier.download_gb if tier else 0.0,
                         needs_download=not (running and ollama.has(model)),
                         tier=tier, hardware=hardware, cpu_only=cpu_only), None

    if runtime in ("auto", "llamacpp") and _llama_cpp_available():
        path = getattr(settings, "model_path", None)
        if path:
            return LocalPlan("llamacpp", Path(path).name, f"llama.cpp on {hardware.describe()}{set_aside}",
                             hardware=hardware, cpu_only=cpu_only), None
        tier = recommend(hardware, runtime="llamacpp")
        if tier is None:
            return None, (f"no local model fits this machine ({hardware.describe()}); "
                          "use --mode api, or point summaries.local.url at a server elsewhere")
        return LocalPlan("llamacpp", tier.label, f"llama.cpp on {hardware.describe()}{set_aside}",
                         download_gb=tier.download_gb, needs_download=True, tier=tier,
                         hardware=hardware, cpu_only=cpu_only), None

    return None, ("no local runtime found: install Ollama (https://ollama.com/download), "
                  "pip install 'repo-insight-mcp[local]' for llama.cpp, or set summaries.local.url")


@contextmanager
def local_backend(plan: LocalPlan, settings, *, progress: Optional[Callable[[str], None]] = None,
                  ollama: Optional[Ollama] = None, log_dir: Optional[Path] = None):
    """The backend for *plan*, with whatever was started stopped again afterwards."""
    say = progress or (lambda message: None)
    if plan.runtime == "server":
        yield OpenAICompatibleBackend(settings.url, plan.model, settings.key, name="local")
        return

    if plan.runtime == "llamacpp":
        path = getattr(settings, "model_path", None) or download_gguf(plan.tier, say)
        say(f"loading {plan.model}")
        backend = LlamaCppBackend(path, n_gpu_layers=0 if plan.cpu_only else -1)
        try:
            yield backend if plan.cpu_only else _StopOnGpuCrash(backend)
        finally:
            backend.llama = None          # release the weights
        return

    ollama = ollama or Ollama(log_dir=log_dir)
    started = ollama.start()
    loaded = plan.model
    try:
        if not ollama.has(plan.model):
            ollama.pull(plan.model, say)
        if plan.cpu_only:
            loaded = ollama.cpu_variant(plan.model)
        say(f"loading {plan.model}" + (" on the CPU" if plan.cpu_only else ""))
        ollama.preload(loaded)
        backend = OpenAICompatibleBackend(f"{ollama.host}/v1", loaded, name="ollama")
        yield backend if plan.cpu_only else _StopOnGpuCrash(backend)
    finally:
        ollama.unload(loaded)
        if started:
            say("stopping the Ollama server we started")
            ollama.stop()


# What a GPU that cannot run the model looks like from outside: the runtime reports
# its runner died, or the driver's own error comes through.
_GPU_CRASH = re.compile(r"model runner has unexpectedly stopped|ErrorDeviceLost|device lost|vk::|"
                        r"CUDA error|cuda.*out of memory|HSA_STATUS|HIP error|GPU hang", re.I)


def is_gpu_crash(error: Exception | str) -> bool:
    return bool(_GPU_CRASH.search(str(error)))


class _StopOnGpuCrash:
    """Wraps a backend so that a GPU crash ends the run at once. Left alone, every
    later batch fails the same way, each one waiting out the driver's timeout and
    resetting the card again (27 resets in the run where this was found)."""

    def __init__(self, inner):
        self._inner = inner

    def complete_json(self, *args, **kwargs):
        try:
            return self._inner.complete_json(*args, **kwargs)
        except BackendError as exc:
            if is_gpu_crash(exc) and not exc.fatal:
                raise BackendError(str(exc), fatal=True) from exc
            raise

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _probe_items(count: int = 8) -> str:
    """A batch the size of a real one. A one-line probe is not enough: on one AMD
    card it ran fine, and every full 512-token prompt batch then hung the driver."""
    items = []
    for index in range(count):
        code = (f"def step_{index}(records, limit={index + 10}):\n"
                f"    kept = [r for r in records if r.score > limit and not r.archived]\n"
                f"    if not kept:\n        raise LookupError('nothing above the limit')\n"
                f"    kept.sort(key=lambda r: (r.score, r.created), reverse=True)\n"
                f"    return save_batch(kept[:limit], table='results_{index}')\n")
        items.append({"id": f"probe.step_{index}", "code": code})
    return json.dumps(items, indent=1)


def measure_rate(backend, timeout: float = 120.0) -> float:
    """Tokens per second, measured from one request the size of a real batch."""
    schema = {"type": "object", "properties": {"summaries": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "summary": {"type": "string"}},
        "required": ["id", "summary"], "additionalProperties": False}}},
        "required": ["summaries"], "additionalProperties": False}
    started = time.monotonic()
    backend.complete_json(
        "You write one-line summaries of code.",
        "Summarize each item. Return one entry per id.\n\n" + _probe_items(),
        schema, max_tokens=500)
    elapsed = max(time.monotonic() - started, 0.001)
    usage = getattr(backend, "usage", None)
    tokens = (usage.input_tokens + usage.output_tokens) if usage else 0
    return tokens / elapsed if tokens else 0.0


def _llama_cpp_available() -> bool:
    from importlib.util import find_spec

    try:
        return find_spec("llama_cpp") is not None
    except (ImportError, ValueError):
        return False


__all__ = ["Ollama", "LlamaCppBackend", "LocalPlan", "plan_local", "local_backend", "is_gpu_crash",
           "measure_rate", "download_gguf", "DEFAULT_MAX_MINUTES"]
