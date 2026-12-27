"""Delegate children must reach ``summary_fallback_models`` through the host compressor."""
import contextlib
import contextvars
import sys
import time
from types import ModuleType

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

MAIN = "main-model"
AUX = "aux-model"


def _host_module(fail: set[str], calls: list[str]) -> ModuleType:
    """A host compressor with the real one's retry, cooldown and pin semantics."""
    pin: contextvars.ContextVar = contextvars.ContextVar("test_pin", default=None)

    @contextlib.contextmanager
    def pin_summary_route(route):
        token = pin.set(route)
        try:
            yield
        finally:
            pin.reset(token)

    class ContextCompressor:
        def __init__(self, **kwargs):
            self.compression_count = 0
            self._summary_failure_cooldown_until = 0.0
            self._summary_model_fallen_back = False
            self._last_summary_error = None

        def _generate_summary(self, turns, focus_topic=None, memory_context="", bypass_cooldown=False):
            if time.monotonic() < self._summary_failure_cooldown_until and not bypass_cooldown:
                return None
            route = pin.get()
            pin.set(None)
            if route:
                model = "/".join(filter(None, (route.get("provider"), route["model"])))
            else:
                model = MAIN if self._summary_model_fallen_back else AUX
            calls.append(model)
            if model not in fail:
                self._summary_failure_cooldown_until = 0.0
                self._summary_model_fallen_back = False
                self._last_summary_error = None
                return f"summary by {model}"
            if model != MAIN and not self._summary_model_fallen_back:
                self._summary_model_fallen_back = True
                return self._generate_summary(turns, focus_topic=focus_topic, memory_context=memory_context)
            self._summary_failure_cooldown_until = time.monotonic() + 60
            self._last_summary_error = "flagged for possible cybersecurity risk"
            return None

    module = ModuleType("agent.context_compressor")
    module.ContextCompressor = ContextCompressor
    module.pin_summary_route = pin_summary_route
    return module


class _Owner:
    def __init__(self, fallbacks):
        self._config = LCMConfig(summary_fallback_models=fallbacks)

    def _bypass_lcm_session_id(self):
        return "child"


@pytest.fixture
def build(tmp_path, monkeypatch):
    engines = []

    def _build(fail, fallbacks=("backup-a", "backup-b"), strip=()):
        calls: list[str] = []
        module = _host_module(set(fail), calls)
        for name in strip:
            delattr(module, name)
        monkeypatch.setitem(sys.modules, "agent", sys.modules.get("agent") or ModuleType("agent"))
        monkeypatch.setitem(sys.modules, "agent.context_compressor", module)
        engine = LCMEngine(
            config=LCMConfig(database_path=str(tmp_path / "lcm.db"), summary_fallback_models=list(fallbacks)),
            hermes_home=str(tmp_path),
        )
        engines.append(engine)
        return engine._get_host_fallback_compressor(), calls

    yield _build
    for engine in engines:
        engine.shutdown()


def test_healthy_summary_never_touches_the_fallback(build):
    compressor, calls = build(fail=[])
    assert compressor._generate_summary([]) == f"summary by {AUX}"
    assert calls == [AUX]


def test_main_model_retry_still_comes_first(build):
    compressor, calls = build(fail=[AUX])
    assert compressor._generate_summary([]) == f"summary by {MAIN}"
    assert calls == [AUX, MAIN]


def test_refused_summary_uses_first_fallback_and_clears_the_failure(build):
    compressor, calls = build(fail=[AUX, MAIN])
    assert compressor._generate_summary([], focus_topic="x", bypass_cooldown=False) == "summary by backup-a"
    assert calls == [AUX, MAIN, "backup-a"]
    assert compressor._last_summary_error is None
    assert compressor._summary_failure_cooldown_until == 0.0
    # The next compaction starts from the normal route again.
    calls.clear()
    compressor._generate_summary([])
    assert calls[0] == AUX


def test_fallbacks_run_in_order_without_repeating_the_main_model(build):
    compressor, calls = build(fail=[AUX, MAIN, "backup-a"])
    assert compressor._generate_summary([]) == "summary by backup-b"
    assert calls == [AUX, MAIN, "backup-a", "backup-b"]


def test_all_routes_failing_keeps_the_host_cooldown(build):
    compressor, calls = build(fail=[AUX, MAIN, "backup-a", "backup-b"])
    assert compressor._generate_summary([]) is None
    assert calls == [AUX, MAIN, "backup-a", "backup-b"]
    calls.clear()
    assert compressor._generate_summary([]) is None
    assert calls == []  # cooling down: no route is called


def test_provider_prefix_becomes_an_explicit_route(build, monkeypatch):
    monkeypatch.setattr("hermes_lcm.model_routing._provider_route_is_resolvable", lambda name: name == "relay")
    compressor, calls = build(fail=[AUX, MAIN], fallbacks=["relay/glm"])
    compressor._generate_summary([])
    assert calls[-1] == "relay/glm"


def test_failed_fallbacks_leave_the_host_failure_state_alone(build, monkeypatch):
    compressor, calls = build(fail=[AUX, MAIN, "backup-a"], fallbacks=["backup-a"])
    host_generate = type(compressor)._generate_summary

    def generate(self, turns, focus_topic=None, memory_context="", bypass_cooldown=False):
        summary = host_generate(self, turns, focus_topic, memory_context, bypass_cooldown)
        if calls[-1] == "backup-a":
            self._last_summary_network_failure = True
            self._last_summary_error = "backup unreachable"
        return summary

    compressor._last_summary_network_failure = False
    monkeypatch.setattr(type(compressor), "_generate_summary", generate)
    del compressor._generate_summary
    LCMEngine._install_summary_fallback_models(_Owner(["backup-a"]), compressor)
    assert compressor._generate_summary([]) is None
    assert calls == [AUX, MAIN, "backup-a"]
    assert compressor._last_summary_network_failure is False
    assert compressor._last_summary_error == "flagged for possible cybersecurity risk"


def test_cancellation_is_not_retried(build, monkeypatch):
    compressor, calls = build(fail=[])

    class Cancelled(BaseException):
        pass

    def cancel(self, turns, bypass_cooldown=False):
        calls.append("cancelled")
        raise Cancelled

    monkeypatch.setattr(type(compressor), "_generate_summary", cancel)
    del compressor._generate_summary
    LCMEngine._install_summary_fallback_models(_Owner(["backup-a"]), compressor)
    with pytest.raises(Cancelled):
        compressor._generate_summary([])
    assert calls == ["cancelled"]


@pytest.mark.parametrize("options", [{"fallbacks": ()}, {"strip": ("pin_summary_route",)}])
def test_without_fallbacks_or_host_support_nothing_is_wrapped(build, options):
    compressor, calls = build(fail=[AUX, MAIN], **options)
    assert "_generate_summary" not in vars(compressor)
    assert compressor._generate_summary([]) is None
    assert calls == [AUX, MAIN]
