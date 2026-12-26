"""Regression: auxiliary caller detection must not starve per-agent clones.

Match the host's order: clone an unconfigured registered prototype, update the
clone from an auxiliary agent frame, then bind with the clone's context length.
Do not mock auxiliary detection or initialize the prototype with the child model.
"""
from pathlib import Path
from typing import Iterator
from unittest.mock import Mock

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


class ChildAgentFrame:
    """The attributes available in AIAgent.__init__ before delegate IDs are set."""

    def __init__(self, prototype: LCMEngine, *, parent_id: str = "parent") -> None:
        self.session_id = "child"
        self._parent_session_id = parent_id
        self.log_prefix = "[subagent-0]"
        self.platform = "subagent"
        self.engine = prototype.clone_for_agent()
        self.update_model(self.engine, 1_000_000)
        self.engine.on_session_start(
            self.session_id,
            platform=self.platform,
            model="claude-sonnet-5-5",
            context_length=self.engine.context_length,
        )

    def update_model(self, engine: LCMEngine, context_length: int) -> None:
        engine.update_model(
            model="claude-sonnet-5-5",
            context_length=context_length,
            provider="anthropic",
            base_url="https://child.example.invalid",
            api_mode="messages",
        )

    def gates(self, tokens: int) -> tuple[bool, bool]:
        self.engine.update_from_response({"prompt_tokens": tokens})
        return (
            self.engine.should_compress(tokens),
            self.engine.should_compress(),
        )

    def preflight(self, messages: list[dict[str, str]]) -> bool:
        return self.engine.should_compress_preflight(messages)

    def compress_if_due(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.engine.should_compress(468_000):
            return self.engine.compress(messages, current_tokens=468_000)
        return messages


@pytest.fixture
def prototype(tmp_path: Path) -> Iterator[LCMEngine]:
    engine = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "lcm.db"),
            context_threshold=0.22,
        ),
        hermes_home=str(tmp_path),
    )
    try:
        yield engine
    finally:
        engine.shutdown()


@pytest.mark.parametrize("primed", [False, True], ids=["empty-prototype", "different-parent-model"])
def test_child_clone_receives_own_runtime_budget(prototype: LCMEngine, primed: bool) -> None:
    if primed:
        prototype.update_model("parent-model", 200_000, provider="parent-provider")
        prototype.on_session_start("parent", platform="cli", context_length=200_000)
    before = (prototype.model, prototype.context_length, prototype.threshold_tokens, prototype._session_id)
    child = ChildAgentFrame(prototype)
    try:
        assert child.engine.model == "claude-sonnet-5-5"
        assert child.engine.provider == "anthropic"
        assert child.engine.base_url == "https://child.example.invalid"
        assert child.engine.context_length == 1_000_000
        assert child.engine.threshold_tokens == 220_000
        assert child.engine._session_id == ""  # Auxiliary classification remains intact.
        assert child.engine._thread_context_has_auxiliary_session("child")
        assert (prototype.model, prototype.context_length, prototype.threshold_tokens, prototype._session_id) == before
    finally:
        child.engine.shutdown()


@pytest.mark.parametrize("tokens, expected", [(219_999, False), (220_000, True), (468_000, True)])
def test_child_compaction_gates_use_resolved_window(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch, tokens: int, expected: bool,
) -> None:
    child = ChildAgentFrame(prototype)
    messages = [{"role": "user", "content": "child work"}]
    try:
        # Isolate tokenization cost, not the threshold, caller-frame, or usage paths.
        monkeypatch.setattr("hermes_lcm.compaction.count_messages_tokens", lambda _messages: tokens)
        assert child.gates(tokens) == (expected, expected)
        assert child.preflight(messages) is expected
        assert child.engine._store.get_session_count("child") == 0
        assert child.engine._store.get_session_count("parent") == 0
    finally:
        child.engine.shutdown()


def test_child_pressure_reaches_host_fallback(prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    child = ChildAgentFrame(prototype)
    messages = [{"role": "user", "content": "old work"}, {"role": "assistant", "content": "results"}]
    compacted = [{"role": "user", "content": "summarized child work"}]
    fallback = Mock(compression_count=0)
    fallback.compress.return_value = compacted
    monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda: fallback)
    try:
        assert child.compress_if_due(messages) == compacted
        fallback.compress.assert_called_once()
        assert fallback.update_model.call_args.kwargs["context_length"] == 1_000_000
        assert child.engine.compression_count == 1
        assert child.engine._store.get_session_count("child") == 0
    finally:
        child.engine.shutdown()


def test_shared_bound_parent_remains_protected(prototype: LCMEngine) -> None:
    prototype.update_model("parent-model", 200_000, provider="parent-provider")
    prototype.on_session_start("parent", platform="cli", context_length=200_000)
    child = ChildAgentFrame(prototype)
    try:
        child.update_model(prototype, 1_000_000)
        assert prototype.model == "parent-model"
        assert prototype.provider == "parent-provider"
        assert prototype.context_length == 200_000
        assert prototype.threshold_tokens == 44_000
        # A later model switch on the child's own unbound auxiliary clone works.
        child.update_model(child.engine, 500_000)
        assert child.engine.context_length == 500_000
        assert child.engine.threshold_tokens == 110_000
    finally:
        child.engine.shutdown()


def test_child_compaction_verification_is_consumed_once(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = ChildAgentFrame(prototype)
    messages = [{"role": "user", "content": "old work"}, {"role": "assistant", "content": "results"}]
    fallback = Mock(compression_count=0)
    fallback.compress.return_value = [{"role": "user", "content": "summarized child work"}]
    monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda: fallback)
    try:
        child.compress_if_due(messages)
        assert child.engine._last_compression_made_progress is True
        # The host arms this after it commits the rewritten transcript.
        child.engine._verify_compaction_cleared_threshold = True
        child.gates(100)
        assert child.engine._verify_compaction_cleared_threshold is False
    finally:
        child.engine.shutdown()


def test_child_usage_keeps_bound_parent_verification_armed(prototype: LCMEngine) -> None:
    prototype.update_model("parent-model", 200_000, provider="parent-provider")
    prototype.on_session_start("parent", platform="cli", context_length=200_000)
    child = ChildAgentFrame(prototype)
    try:
        prototype._verify_compaction_cleared_threshold = True
        child.engine, own = prototype, child.engine
        child.gates(100)
        assert prototype._verify_compaction_cleared_threshold is True
    finally:
        own.shutdown()


def _stub_fallback(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    """Replace only the host compressor class, keeping LCM's own construction path."""
    import sys
    from types import ModuleType

    class FakeContextCompressor:
        pin_task_turn = False

        def __init__(self, *args, **kwargs) -> None:
            self.compression_count = 0

        def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
            calls.append((current_tokens, self.pin_task_turn))
            self.compression_count += 1
            return [{"role": "user", "content": "compacted"}]

    agent_module = sys.modules.get("agent") or ModuleType("agent")
    if not hasattr(agent_module, "__path__"):
        monkeypatch.setattr(agent_module, "__path__", [], raising=False)
    compressor_module = ModuleType("agent.context_compressor")
    compressor_module.ContextCompressor = FakeContextCompressor
    monkeypatch.setitem(sys.modules, "agent", agent_module)
    monkeypatch.setitem(sys.modules, "agent.context_compressor", compressor_module)


class DelegateRunFrame(ChildAgentFrame):
    def compress(self, messages, **kwargs):
        return self.engine.compress(messages, **kwargs)

    def due(self, tokens: int) -> bool:
        return self.engine.should_compress(tokens)

    def usage(self, tokens: int) -> None:
        self.engine.update_from_response({"prompt_tokens": tokens})


def test_delegate_fallback_pins_the_task_brief(prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _stub_fallback(monkeypatch, calls)
    child = DelegateRunFrame(prototype)
    try:
        child.compress([{"role": "user", "content": "brief"}], current_tokens=468_000)
        assert calls == [(468_000, True)]
    finally:
        child.engine.shutdown()


def test_background_review_fallback_does_not_pin(prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _stub_fallback(monkeypatch, calls)
    child = DelegateRunFrame(prototype)
    child.log_prefix = ""
    child._memory_write_origin = "background_review"
    try:
        child.compress([{"role": "user", "content": "review"}], current_tokens=468_000)
        assert calls == [(468_000, False)]
    finally:
        child.engine.shutdown()


def test_unknown_tokens_recounts_an_adopted_longer_transcript(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    _stub_fallback(monkeypatch, calls)
    child = DelegateRunFrame(prototype)
    try:
        child.usage(219_000)  # stale: from before the host adopted more rows
        monkeypatch.setattr("hermes_lcm.compaction.count_messages_tokens", lambda _messages: 221_000)
        child.compress([{"role": "user", "content": "brief"}], current_tokens=0)
        assert calls == [(221_000, True)]
    finally:
        child.engine.shutdown()


def test_unknown_tokens_uses_the_pressure_the_host_just_gated_on(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool schemas and the system prompt count toward the gate, not the message list."""
    calls: list = []
    _stub_fallback(monkeypatch, calls)
    child = DelegateRunFrame(prototype)
    messages = [{"role": "user", "content": "brief"}]
    try:
        child.usage(219_000)
        assert child.due(225_000)
        child.compress(messages, current_tokens=0)
        assert calls == [(225_000, True)]
        # Consumed once: a later unknown-size call must not reuse old pressure.
        assert child.compress(messages, current_tokens=0) == messages
        assert len(calls) == 1
        # A newer below-threshold verdict also discards it.
        assert child.due(225_000)
        assert not child.due(100)
        assert child.compress(messages, current_tokens=0) == messages
        assert len(calls) == 1
    finally:
        child.engine.shutdown()


class _FoldCompressor:
    pin_task_turn = True
    compression_count = 0
    NUDGE = "Continue the delegated task."

    def _find_last_user_message_idx(self, messages, head_end):
        return next((i for i in range(len(messages) - 1, head_end - 1, -1) if messages[i]["role"] == "user"), -1)

    def _task_for_restatement(self, messages, inflight):
        return {"role": "user", "content": self.NUDGE}


_REPLAY_HEADER = "[STILL IN PROGRESS]"


def _steer(text: str) -> str:
    return f"[STEER]\n{text}\n[/STEER]"


@pytest.fixture
def host_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    for name, attrs in {
        "agent": {"__path__": []},
        "agent.prompt_builder": {"STEER_MARKER_OPEN": "[STEER]", "STEER_MARKER_CLOSE": "[/STEER]"},
        "session_rules": {"__path__": []},
        "session_rules.turns": {"_INFLIGHT_TASK_REPLAY_HEADER": _REPLAY_HEADER},
    }.items():
        module = ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)


def test_steer_fold_keeps_steers_once_and_drops_host_nudges(host_markers: None) -> None:
    header = _REPLAY_HEADER
    first, second = _steer("first"), _steer("second")
    messages = [
        {"role": "user", "content": "brief"},
        {"role": "assistant", "content": "summary"},
        {"role": "user", "content": first},
        {"role": "assistant", "content": "work"},
        {"role": "user", "content": f"{header}\n{second}\nassistant text"},
        {"role": "user", "content": f"{header}\n{_FoldCompressor.NUDGE}\nassistant text"},
    ]
    fold = LCMEngine._fold_steers_into_brief

    folded = fold(_FoldCompressor(), messages)

    assert folded == [
        {"role": "user", "content": f"brief\n\n{first}\n\n{second}"},
        {"role": "assistant", "content": "summary"},
        {"role": "assistant", "content": "work"},
    ]
    assert messages[0]["content"] == "brief"
    assert fold(_FoldCompressor(), folded) is None
    assert fold(_FoldCompressor(), [*folded, {"role": "user", "content": f"{header}\n{first}"}]) == folded


def test_delegate_noop_retries_with_the_steer_folded(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch, host_markers: None
) -> None:
    steer = _steer("also note sizes")
    calls: list = []

    class NoopUntilFolded(_FoldCompressor):
        def compress(self, messages, **_kwargs):
            calls.append([m["content"] for m in messages if m["role"] == "user"])
            return messages if len(calls[-1]) > 1 else messages[:1]

    child = DelegateRunFrame(prototype)
    try:
        monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda *_a, **_k: NoopUntilFolded(), raising=False)
        result = child.compress(
            [
                {"role": "user", "content": "brief"},
                {"role": "assistant", "content": "old work " * 50},
                {"role": "user", "content": steer},
            ],
            current_tokens=468_000,
        )
        assert calls == [["brief", steer], [f"brief\n\n{steer}"]]
        assert result == [{"role": "user", "content": f"brief\n\n{steer}"}]
    finally:
        child.engine.shutdown()
