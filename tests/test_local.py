"""Running the summary model on this machine: what fits, and the runtime around it."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from repo_insight.cli import main
from repo_insight.compute import TIERS, Hardware, estimate_minutes, probe_hardware, recommend
from repo_insight.summarize.llm import BackendError
from repo_insight.summarize.local import (
    LocalPlan, Ollama, download_gguf, local_backend, measure_rate, plan_local,
)
from repo_insight.summarize.modes import load_settings

NVIDIA = "NVIDIA GeForce RTX 4070 Laptop GPU, 8188\nNVIDIA RTX A4000, 16376\n"
ROCM = json.dumps({"card0": {"VRAM Total Memory (B)": "17163091968"}})


class TestHardware:
    def test_the_largest_nvidia_gpu_wins(self):
        hardware = probe_hardware(run=lambda argv: NVIDIA if argv[0] == "nvidia-smi" else "",
                                  which=lambda name: name == "nvidia-smi", platform="linux")
        assert (hardware.gpu, hardware.gpu_memory_mb) == ("NVIDIA RTX A4000", 16376)
        assert hardware.usable_mb == 16376

    def test_amd_vram_is_read_from_rocm_smi(self):
        hardware = probe_hardware(run=lambda argv: ROCM if argv[0] == "rocm-smi" else "",
                                  which=lambda name: name == "rocm-smi", platform="linux")
        assert hardware.gpu == "AMD GPU" and hardware.gpu_memory_mb == 16368

    def test_apple_silicon_is_unified_memory(self):
        answers = {"uname": "arm64\n", "sysctl": "34359738368\n"}
        hardware = probe_hardware(run=lambda argv: answers.get(argv[0], ""),
                                  which=lambda name: False, platform="darwin")
        assert hardware.unified and hardware.ram_mb == 32768
        assert hardware.usable_mb == int(32768 * 0.65)

    def test_a_machine_with_no_gpu_tools_reports_ram_and_cores(self, tmp_path):
        here = "win32" if sys.platform == "win32" else "linux"     # RAM is read from this machine
        hardware = probe_hardware(run=lambda argv: None, which=lambda name: None, platform=here,
                                  sysfs=tmp_path)
        assert hardware.gpu is None and hardware.ram_mb > 0 and hardware.cpus >= 1

    def test_an_amd_card_is_found_without_rocm_installed(self, tmp_path):
        """Found on the build machine: an RX 5600M that Ollama drives through Vulkan
        was reported as "CPU only", because only nvidia-smi and rocm-smi were asked."""
        for card, vram in (("card0", 536870912), ("card1", 6425673728), ("card2", "not a number")):
            (tmp_path / card / "device").mkdir(parents=True)
            (tmp_path / card / "device" / "mem_info_vram_total").write_text(f"{vram}\n", encoding="utf-8")
        hardware = probe_hardware(run=lambda argv: None, which=lambda name: None, platform="linux",
                                  sysfs=tmp_path)
        assert (hardware.gpu, hardware.gpu_memory_mb) == ("AMD GPU", 6128)     # not the 512 MB integrated one
        assert recommend(hardware).ollama == "qwen2.5-coder:7b"
        assert "6 GB VRAM" in hardware.describe()

    def test_an_integrated_gpu_alone_is_not_a_reason_to_pick_a_bigger_model(self, tmp_path):
        (tmp_path / "card0" / "device").mkdir(parents=True)
        (tmp_path / "card0" / "device" / "mem_info_vram_total").write_text("536870912\n", encoding="utf-8")
        hardware = probe_hardware(run=lambda argv: None, which=lambda name: None, platform="linux",
                                  sysfs=tmp_path)
        assert hardware.gpu is None and hardware.gpu_memory_mb == 0

    def test_unreadable_output_never_raises(self, tmp_path):
        (tmp_path / "card0" / "device").mkdir(parents=True)
        (tmp_path / "card0" / "device" / "mem_info_vram_total").write_text("garbage", encoding="utf-8")
        hardware = probe_hardware(run=lambda argv: "garbage", which=lambda name: True,
                                  platform="linux", sysfs=tmp_path)
        assert hardware.gpu_memory_mb == 0


class TestTiers:
    @pytest.mark.parametrize("hardware,expected", [
        (Hardware(gpu="A100", gpu_memory_mb=40_000), "qwen3-coder:30b"),
        (Hardware(gpu="RTX 4070", gpu_memory_mb=12_000), "qwen2.5-coder:14b"),
        (Hardware(gpu="RTX 3060", gpu_memory_mb=8_000), "qwen2.5-coder:7b"),
        (Hardware(unified=True, ram_mb=16_384), "qwen2.5-coder:7b"),
        (Hardware(ram_mb=32_000), "qwen2.5-coder:3b"),        # CPU only: the small one
        (Hardware(ram_mb=4_000), None),
    ])
    def test_the_largest_model_that_fits(self, hardware, expected):
        tier = recommend(hardware)
        assert (tier.ollama if tier else None) == expected

    def test_llamacpp_skips_tiers_with_no_downloadable_gguf(self):
        hardware = Hardware(gpu="A100", gpu_memory_mb=40_000)
        assert recommend(hardware).gguf_repo is None                  # Qwen3-Coder: Ollama only
        assert recommend(hardware, runtime="llamacpp").ollama == "qwen2.5-coder:14b"

    def test_every_tier_has_a_size_and_a_tag(self):
        assert all(tier.ollama and tier.download_gb > 0 for tier in TIERS)

    def test_estimated_minutes_scale_with_the_measured_rate(self):
        assert estimate_minutes(60_000, 0, 100) == 10
        assert estimate_minutes(1_000, 0, 0) == float("inf")


class FakeOllama(Ollama):
    """Ollama with its HTTP and process calls replaced."""

    def __init__(self, running=True, installed=True, models=(), pull_lines=None, **kwargs):
        self.responses = {"/api/version": {"version": "0.5.0"} if running else None,
                          "/api/tags": {"models": [{"name": name} for name in models]}}
        self.calls: list[tuple] = []
        self.pull_lines = pull_lines or [{"status": "pulling", "completed": 5, "total": 10},
                                         {"status": "success", "completed": 10, "total": 10}]
        self.started_processes: list = []
        super().__init__("http://fake:11434", which=lambda name: "ollama" if installed else None,
                         popen=self._popen, **kwargs)

    def _popen(self, argv, **kwargs):
        self.started_processes.append(argv)
        self.responses["/api/version"] = {"version": "0.5.0"}     # it comes up
        return types.SimpleNamespace(terminate=lambda: self.calls.append(("terminate", None)),
                                     wait=lambda timeout=None: 0)

    def _request(self, path, payload):
        self.calls.append((path, payload))
        reply = self.responses.get(path, {})      # unknown paths answer emptily
        if reply is None:                          # None means "server not running"
            raise BackendError(f"Ollama at {self.host}: not running")
        return reply

    def _stream(self, path, payload):
        self.calls.append((path, payload))
        yield from self.pull_lines


class TestOllama:
    def test_a_running_server_is_used_as_it_is(self):
        ollama = FakeOllama(running=True)
        assert ollama.version() == "0.5.0"
        assert ollama.start() is False and ollama.started_processes == []

    def test_an_installed_but_stopped_server_is_started_and_stopped_again(self):
        ollama = FakeOllama(running=False)
        assert ollama.start(sleep=lambda seconds: None) is True
        assert ollama.started_processes == [["ollama", "serve"]]
        ollama.stop()
        assert ("terminate", None) in ollama.calls and ollama.process is None

    def test_a_server_we_did_not_start_is_left_alone(self):
        ollama = FakeOllama(running=True)
        ollama.start()
        ollama.stop()
        assert ("terminate", None) not in ollama.calls

    def test_no_ollama_installed_says_where_to_get_it(self):
        with pytest.raises(BackendError, match="ollama.com") as caught:
            FakeOllama(running=False, installed=False).start()
        assert caught.value.fatal

    def test_pull_reports_progress(self):
        ollama = FakeOllama(models=())
        messages = []
        ollama.pull("qwen2.5-coder:7b", messages.append)
        assert any("%" in message for message in messages) and "ready" in messages[-1]

    def test_a_failed_pull_stops_the_run(self):
        ollama = FakeOllama(pull_lines=[{"error": "no such model"}])
        with pytest.raises(BackendError, match="no such model") as caught:
            ollama.pull("nope")
        assert caught.value.fatal

    def test_models_already_pulled_are_recognised(self):
        ollama = FakeOllama(models=["qwen2.5-coder:7b:latest", "llama3:latest"])
        assert ollama.has("llama3") and not ollama.has("qwen2.5-coder:14b")

    def test_the_model_is_held_in_memory_then_released(self):
        ollama = FakeOllama(models=["m:latest"])
        ollama.preload("m")
        ollama.unload("m")
        payloads = [payload for path, payload in ollama.calls if path == "/api/generate"]
        assert payloads[0]["keep_alive"] == "30m" and payloads[1]["keep_alive"] == 0


class TestPlanning:
    def settings(self, tmp_path, **kwargs):
        settings = load_settings(tmp_path, mode="local", environ={"XDG_CONFIG_HOME": str(tmp_path)})
        for key, value in kwargs.items():
            setattr(settings, key, value)
        return settings

    def test_a_server_of_your_own_is_used_unmanaged(self, tmp_path):
        plan, _ = plan_local(self.settings(tmp_path, url="http://box:11434/v1", model="qwen"))
        assert (plan.runtime, plan.model) == ("server", "qwen") and not plan.needs_download

    def test_ollama_running_with_the_model_needs_no_download(self, tmp_path):
        plan, _ = plan_local(self.settings(tmp_path), hardware=Hardware(gpu="X", gpu_memory_mb=12_000),
                             ollama=FakeOllama(models=["qwen2.5-coder:14b:latest"]))
        assert plan.model == "qwen2.5-coder:14b" and not plan.needs_download
        assert "Ollama" in plan.detail and "will be started" not in plan.detail

    def test_ollama_installed_but_stopped_is_planned_with_a_download(self, tmp_path):
        plan, _ = plan_local(self.settings(tmp_path), hardware=Hardware(ram_mb=32_000),
                             ollama=FakeOllama(running=False))
        assert plan.model == "qwen2.5-coder:3b" and plan.needs_download
        assert "will be started" in plan.detail and plan.download_gb == 1.9

    def test_a_named_model_is_respected(self, tmp_path):
        plan, _ = plan_local(self.settings(tmp_path, model="deepseek-coder:6.7b"),
                             hardware=Hardware(ram_mb=32_000), ollama=FakeOllama(models=[]))
        assert plan.model == "deepseek-coder:6.7b"

    def test_a_machine_too_small_for_any_model_says_so(self, tmp_path):
        plan, reason = plan_local(self.settings(tmp_path), hardware=Hardware(ram_mb=2_000),
                                  ollama=FakeOllama())
        assert plan is None and "no local model fits" in reason

    def test_with_nothing_installed_it_says_what_to_install(self, tmp_path, monkeypatch):
        monkeypatch.setattr("repo_insight.summarize.local._llama_cpp_available", lambda: False)
        plan, reason = plan_local(self.settings(tmp_path), hardware=Hardware(ram_mb=32_000),
                                  ollama=FakeOllama(running=False, installed=False))
        assert plan is None and "ollama.com" in reason and "repo-insight-mcp[local]" in reason

    def test_llamacpp_is_used_when_ollama_is_absent(self, tmp_path, monkeypatch):
        monkeypatch.setattr("repo_insight.summarize.local._llama_cpp_available", lambda: True)
        plan, _ = plan_local(self.settings(tmp_path), hardware=Hardware(gpu="X", gpu_memory_mb=12_000),
                             ollama=FakeOllama(running=False, installed=False))
        assert plan.runtime == "llamacpp" and plan.tier.gguf_repo


class TestRunning:
    def test_the_ollama_run_pulls_loads_and_cleans_up(self, tmp_path):
        ollama = FakeOllama(running=False, models=[])
        plan = LocalPlan("ollama", "qwen2.5-coder:3b", "Ollama", needs_download=True)
        settings = load_settings(tmp_path, mode="local", environ={"XDG_CONFIG_HOME": str(tmp_path)})
        with local_backend(plan, settings, ollama=ollama) as backend:
            assert backend.base_url == "http://fake:11434/v1" and backend.model == "qwen2.5-coder:3b"
        paths = [path for path, _ in ollama.calls]
        assert paths.count("/api/pull") == 1
        keep_alive = [payload["keep_alive"] for path, payload in ollama.calls
                      if path == "/api/generate"]
        assert keep_alive == ["30m", 0]                      # loaded, then released
        assert ("terminate", None) in ollama.calls                # we started it, so we stop it

    def test_an_existing_server_is_neither_pulled_nor_stopped(self, tmp_path):
        ollama = FakeOllama(running=True, models=["qwen2.5-coder:3b:latest"])
        plan = LocalPlan("ollama", "qwen2.5-coder:3b", "Ollama")
        settings = load_settings(tmp_path, mode="local", environ={"XDG_CONFIG_HOME": str(tmp_path)})
        with local_backend(plan, settings, ollama=ollama):
            pass
        assert "/api/pull" not in [path for path, _ in ollama.calls]
        assert ("terminate", None) not in ollama.calls

    def test_the_rate_is_measured_from_the_loaded_model(self, monkeypatch):
        from repo_insight.summarize.llm import Usage

        class Slow:
            usage = Usage("m")

            def complete_json(self, *args, **kwargs):
                self.usage.add(300, 100)
                return {"summaries": []}

        times = iter([10.0, 12.0])
        monkeypatch.setattr("time.monotonic", lambda: next(times))
        assert measure_rate(Slow()) == 200.0                 # 400 tokens in 2 seconds


class TestAGpuThatCannotRunTheModel:
    """Found on the build machine: Ollama saw an RX 5600M through Vulkan and loaded
    the model onto it, then the driver hung on every full prompt batch ("ErrorDeviceLost",
    `amdgpu: ring comp timeout` in the kernel log) and nearly every batch was lost."""

    CRASH = ('http://127.0.0.1:11434/v1 returned 500: {"error":{"message":"model runner has unexpectedly '
             'stopped, this may be due to resource limitations or an internal error: decode() failed: '
             'vk::Queue::submit: ErrorDeviceLost"}}')

    def settings(self, tmp_path, **kwargs):
        settings = load_settings(tmp_path, mode="local", environ={"XDG_CONFIG_HOME": str(tmp_path)})
        for key, value in kwargs.items():
            setattr(settings, key, value)
        return settings

    def test_the_crash_is_recognised_and_other_errors_are_not(self):
        from repo_insight.summarize.local import is_gpu_crash

        assert is_gpu_crash(BackendError(self.CRASH))
        assert is_gpu_crash(BackendError("CUDA error: out of memory"))
        assert not is_gpu_crash(BackendError("returned 404: model not found"))
        assert not is_gpu_crash(BackendError("the response was cut off at max_tokens"))

    def test_with_the_gpu_turned_off_the_plan_is_a_cpu_model(self, tmp_path):
        hardware = Hardware(gpu="AMD GPU", gpu_memory_mb=6128, ram_mb=30_000, cpus=16)
        plan, _ = plan_local(self.settings(tmp_path), hardware=hardware, ollama=FakeOllama())
        assert plan.model == "qwen2.5-coder:7b" and not plan.cpu_only

        plan, _ = plan_local(self.settings(tmp_path, gpu="off"), hardware=hardware, ollama=FakeOllama())
        assert plan.model == "qwen2.5-coder:3b" and plan.cpu_only
        assert "CPU only" in plan.detail and "GPU turned off" in plan.detail

    def test_the_setting_is_read_from_the_config(self, tmp_path):
        from repo_insight.config import set_value, user_config_path

        environ = {"XDG_CONFIG_HOME": str(tmp_path)}
        assert load_settings(tmp_path, mode="local", environ=environ).gpu == "auto"
        path = user_config_path(environ)
        path.parent.mkdir(parents=True, exist_ok=True)
        set_value(path, "summaries.local.gpu", "off")
        assert load_settings(tmp_path, mode="local", environ=environ).gpu == "off"

    def test_a_cpu_only_run_uses_a_copy_of_the_model_that_never_touches_the_gpu(self, tmp_path):
        ollama = FakeOllama(running=True, models=["qwen2.5-coder:3b"])
        plan = LocalPlan("ollama", "qwen2.5-coder:3b", "Ollama", cpu_only=True)
        with local_backend(plan, self.settings(tmp_path), ollama=ollama) as backend:
            assert backend.model == "qwen2.5-coder-3b-cpu"
        created = [payload for path, payload in ollama.calls if path == "/api/create"]
        assert created == [{"model": "qwen2.5-coder-3b-cpu", "from": "qwen2.5-coder:3b",
                            "parameters": {"num_gpu": 0}, "stream": False}]
        loaded = [payload["model"] for path, payload in ollama.calls if path == "/api/generate"]
        assert loaded == ["qwen2.5-coder-3b-cpu", "qwen2.5-coder-3b-cpu"]

    def test_the_speed_probe_is_long_enough_to_fill_a_prompt_batch(self):
        """A one-line probe passed on the GPU that then failed every real batch."""
        sent = {}

        class Recorder:
            usage = None

            def complete_json(self, system, user, schema, max_tokens=0):
                sent["user"] = user
                return {"summaries": []}

        measure_rate(Recorder())
        assert len(sent["user"]) > 2600          # comfortably past 512 tokens


class TestGgufDownload:
    @pytest.fixture
    def hub(self, monkeypatch):
        downloaded = []

        class Api:
            def list_repo_files(self, repo):
                return ["README.md", "model-q8_0.gguf",
                        "qwen-q4_k_m-00002-of-00002.gguf", "qwen-q4_k_m-00001-of-00002.gguf"]

        def hf_hub_download(repo, name):
            downloaded.append(name)
            return f"/cache/{name}"

        monkeypatch.setitem(sys.modules, "huggingface_hub",
                            types.SimpleNamespace(HfApi=Api, hf_hub_download=hf_hub_download))
        return downloaded

    def test_every_shard_is_fetched_and_the_first_returned(self, hub):
        messages = []
        path = download_gguf(TIERS[1], messages.append)
        assert hub == ["qwen-q4_k_m-00001-of-00002.gguf", "qwen-q4_k_m-00002-of-00002.gguf"]
        assert path == Path("/cache/qwen-q4_k_m-00001-of-00002.gguf")
        assert len(messages) == 2 and "1/2" in messages[0]

    def test_a_tier_with_no_gguf_says_to_configure_one(self, hub):
        with pytest.raises(BackendError, match="model_path"):
            download_gguf(TIERS[0], None)


class TestCli:
    @pytest.fixture
    def repo(self, sample_repo, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
        for variable in ("REPO_INSIGHT_SUMMARY_URL", "REPO_INSIGHT_SUMMARY_MODEL", "OLLAMA_HOST"):
            monkeypatch.delenv(variable, raising=False)
        assert main(["index", str(sample_repo), "--no-embed"]) == 0
        return sample_repo

    @pytest.fixture
    def fake_run(self, monkeypatch):
        """A planned local run with a scripted speed, without any model."""
        from tests.test_summary_modes import ScriptedBackend

        state = {"rate": 500.0, "backend": ScriptedBackend()}

        def fake_plan(settings, **kwargs):
            return LocalPlan("ollama", "qwen2.5-coder:3b", "Ollama on CPU only, 30 GB RAM",
                             download_gb=1.9, needs_download=state.get("needs_download", False)), None

        import contextlib

        @contextlib.contextmanager
        def fake_backend(plan, settings, **kwargs):
            yield state["backend"]

        monkeypatch.setattr("repo_insight.summarize.local.plan_local", fake_plan)
        monkeypatch.setattr("repo_insight.summarize.local.local_backend", fake_backend)
        monkeypatch.setattr("repo_insight.summarize.local.measure_rate", lambda backend: state["rate"])
        return state

    def test_without_a_runtime_it_says_what_to_install(self, repo, capsys, monkeypatch):
        # Whatever this machine has installed or running must not decide the answer.
        monkeypatch.setattr("repo_insight.summarize.local._llama_cpp_available", lambda: False)
        monkeypatch.setattr("repo_insight.summarize.local.Ollama.installed", lambda self: False)
        monkeypatch.setattr("repo_insight.summarize.local.Ollama.version", lambda self: None)
        assert main(["summarize", str(repo), "--mode", "local"]) == 1
        assert "no local runtime found" in capsys.readouterr().out

    def test_a_planned_run_reports_the_machine_model_and_measured_time(self, repo, capsys, fake_run):
        assert main(["summarize", str(repo), "--mode", "local", "--levels", "symbols"]) == 0
        out = capsys.readouterr().out
        assert "Ollama on CPU only" in out and "qwen2.5-coder:3b" in out
        assert "about" in out and "minutes" in out and "node summaries" in out
        assert fake_run["backend"].requests

    def test_a_run_measured_too_slow_is_refused(self, repo, capsys, fake_run):
        fake_run["rate"] = 0.5
        assert main(["summarize", str(repo), "--mode", "local"]) == 1
        out = capsys.readouterr().out
        assert "over the 60-minute limit" in out and fake_run["backend"].requests == []
        assert main(["summarize", str(repo), "--mode", "local", "--levels", "symbols", "--yes"]) == 0

    def test_a_gpu_crash_falls_back_to_the_cpu_and_is_remembered(self, repo, capsys, monkeypatch, tmp_path):
        import contextlib

        from repo_insight.config import load_config
        from tests.test_summary_modes import ScriptedBackend

        plans = []

        def fake_plan(settings, **kwargs):
            plans.append(settings.gpu)
            cpu = settings.gpu == "off"
            return LocalPlan("ollama", "qwen2.5-coder:3b" if cpu else "qwen2.5-coder:7b",
                             "Ollama on CPU only" if cpu else "Ollama on AMD GPU, 6 GB VRAM", cpu_only=cpu), None

        @contextlib.contextmanager
        def fake_backend(plan, settings, **kwargs):
            yield ScriptedBackend()

        def fake_rate(backend):
            if plans[-1] != "off":
                raise BackendError(TestAGpuThatCannotRunTheModel.CRASH)
            return 500.0

        monkeypatch.setattr("repo_insight.summarize.local.plan_local", fake_plan)
        monkeypatch.setattr("repo_insight.summarize.local.local_backend", fake_backend)
        monkeypatch.setattr("repo_insight.summarize.local.measure_rate", fake_rate)

        assert main(["summarize", str(repo), "--mode", "local", "--levels", "symbols"]) == 0
        out = capsys.readouterr().out
        assert plans == ["auto", "off"]
        assert "GPU could not run" in out and "summaries.local.gpu" in out and "node summaries" in out
        assert load_config(repo).get("summaries.local.gpu") == "off"      # the next run skips the GPU

    def test_a_gpu_crash_in_the_middle_of_a_run_also_falls_back(self, repo, capsys, monkeypatch):
        """On the build machine the probe passed and the batches after it crashed."""
        import contextlib

        from repo_insight.summarize.local import _StopOnGpuCrash
        from tests.test_summary_modes import ScriptedBackend

        plans, requests = [], {"gpu": 0, "cpu": 0}

        class CrashingGpu(ScriptedBackend):
            def complete_json(self, *args, **kwargs):
                requests["gpu"] += 1
                raise BackendError(TestAGpuThatCannotRunTheModel.CRASH)

        class Cpu(ScriptedBackend):
            def complete_json(self, *args, **kwargs):
                requests["cpu"] += 1
                return super().complete_json(*args, **kwargs)

        def fake_plan(settings, **kwargs):
            plans.append(settings.gpu)
            return LocalPlan("ollama", "m", "Ollama", cpu_only=settings.gpu == "off"), None

        @contextlib.contextmanager
        def fake_backend(plan, settings, **kwargs):
            yield Cpu() if plan.cpu_only else _StopOnGpuCrash(CrashingGpu())

        monkeypatch.setattr("repo_insight.summarize.local.plan_local", fake_plan)
        monkeypatch.setattr("repo_insight.summarize.local.local_backend", fake_backend)
        monkeypatch.setattr("repo_insight.summarize.local.measure_rate", lambda backend: 500.0)

        assert main(["summarize", str(repo), "--mode", "local", "--levels", "symbols"]) == 0
        out = capsys.readouterr().out
        assert plans == ["auto", "off"]
        assert requests["gpu"] == 1                   # stopped at the first crash, not after every batch
        assert requests["cpu"] >= 1 and "GPU could not run" in out and "node summaries" in out

    def test_a_download_needs_consent(self, repo, capsys, fake_run):
        fake_run["needs_download"] = True
        assert main(["summarize", str(repo), "--mode", "local"]) == 1
        assert "1.9 GB to download" in capsys.readouterr().out
        assert fake_run["backend"].requests == []


class TestLlamaCpp:
    """The in-process runtime, against a stand-in for llama-cpp-python."""

    @pytest.fixture
    def llama(self, monkeypatch):
        calls = {}

        class Llama:
            def __init__(self, **kwargs):
                calls["init"] = kwargs

            def create_chat_completion(self, **kwargs):
                calls["request"] = kwargs
                return calls.get("reply", {
                    "choices": [{"message": {"content": '{"summaries": [{"id": "a", "summary": "b"}]}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 8}})

        monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=Llama))
        return calls

    def test_the_schema_is_enforced_by_the_grammar(self, llama):
        from repo_insight.summarize.local import LlamaCppBackend

        backend = LlamaCppBackend("/models/qwen-q4_k_m.gguf")
        schema = {"type": "object", "properties": {}}
        result = backend.complete_json("system", "user", schema, max_tokens=500)
        assert result["summaries"][0]["id"] == "a"
        assert llama["init"]["n_gpu_layers"] == -1 and llama["init"]["model_path"].endswith(".gguf")
        assert llama["request"]["response_format"] == {"type": "json_object", "schema": schema}
        assert llama["request"]["temperature"] == 0
        assert backend.usage.input_tokens == 40 and backend.name.startswith("llamacpp:")

    def test_a_cut_off_reply_fails_the_batch(self, llama):
        from repo_insight.summarize.local import LlamaCppBackend

        backend = LlamaCppBackend("/models/qwen-q4_k_m.gguf")
        llama["reply"] = {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}
        with pytest.raises(BackendError, match="cut off") as caught:
            backend.complete_json("s", "u", {}, max_tokens=10)
        assert not caught.value.fatal

    def test_the_weights_are_released_after_the_run(self, llama, tmp_path):
        from repo_insight.summarize.local import LocalPlan, local_backend

        settings = load_settings(tmp_path, mode="local", environ={"XDG_CONFIG_HOME": str(tmp_path)})
        settings.model_path = "/models/qwen-q4_k_m.gguf"
        plan = LocalPlan("llamacpp", "qwen-q4_k_m.gguf", "llama.cpp")
        with local_backend(plan, settings) as backend:
            assert backend.llama is not None
        assert backend.llama is None


def _local_runtime_available() -> bool:
    import shutil as _shutil

    from repo_insight.summarize.local import Ollama, _llama_cpp_available

    return bool(Ollama().version() or _shutil.which("ollama") or _llama_cpp_available())


@pytest.mark.slow
@pytest.mark.skipif(not _local_runtime_available(), reason="no local model runtime on this machine")
def test_a_real_local_run(sample_repo, tmp_path, monkeypatch, capsys):
    """Downloads a model if needed and summarizes the sample repo for real, through
    the command line, so a GPU that cannot run the model falls back as it would
    for a user."""
    from repo_insight.config import load_config, set_value, user_config_path
    from repo_insight.store import GraphStore

    # The user's other settings stay out of it, but not what this machine has
    # already learned about its GPU: no need to crash the driver on every run.
    known = load_config(None).get("summaries.local.gpu")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "cfg"))          # Windows
    if known:
        path = user_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        set_value(path, "summaries.local.gpu", known)

    assert main(["index", str(sample_repo), "--no-embed"]) == 0
    code = main(["summarize", str(sample_repo), "--mode", "local", "--yes", "--limit", "3",
                 "--levels", "symbols"])
    out = capsys.readouterr().out
    assert code == 0, out
    with GraphStore.open_existing(sample_repo) as store:
        written = store.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE summary_source LIKE 'llm%'").fetchone()[0]
    assert written >= 1, out
