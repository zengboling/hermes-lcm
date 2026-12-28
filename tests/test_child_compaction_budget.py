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
        assert child.engine._session_id == "child"  # The clone owns its own child.
        assert child.engine._owns_delegate_child()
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
        assert child.engine._store.get_session_count("child") == 2
        assert child.engine._store.get_session_count("parent") == 0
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


class BackgroundReviewFrame(DelegateRunFrame):
    log_prefix = property(lambda self: "", lambda self, value: None)
    _memory_write_origin = "background_review"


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
    child = BackgroundReviewFrame(prototype)
    assert not child.engine._owns_delegate_child()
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
        monkeypatch.setattr("hermes_lcm.child_session.count_messages_tokens", lambda _messages: 221_000)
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


def _record_absorbed(survivor: dict, dropped: dict) -> None:
    if dropped.get("uid"):
        survivor.setdefault("absorbed", []).append(dropped["uid"])


@pytest.fixture
def host_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    for name, attrs in {
        "agent": {"__path__": []},
        "agent.prompt_builder": {"STEER_MARKER_OPEN": "[STEER]", "STEER_MARKER_CLOSE": "[/STEER]"},
        "session_rules": {"__path__": []},
        "session_rules.turns": {
            "_INFLIGHT_TASK_REPLAY_HEADER": _REPLAY_HEADER,
            "drop_stale_api_content": lambda msg: msg.pop("api_content", None),
            "record_absorbed_message": _record_absorbed,
        },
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
    assert fold(_FoldCompressor(), [*folded, {"role": "user", "content": f"{header}\n{second}"}]) == folded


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


def _user(content: str, **extra) -> dict:
    return {"role": "user", "content": content, **extra}


def test_steer_fold_drops_the_stale_sidecar_and_records_the_steer(host_markers: None) -> None:
    messages = [_user("brief", api_content="brief + injected", uid="b"), _user(_steer("x"), uid="s")]
    folded = LCMEngine._fold_steers_into_brief(_FoldCompressor(), messages)
    assert folded == [_user(f"brief\n\n{_steer('x')}", uid="b", absorbed=["s"])]
    assert messages[0] == _user("brief", api_content="brief + injected", uid="b")


def test_steer_fold_keeps_the_newest_instruction_last(host_markers: None) -> None:
    fold = LCMEngine._fold_steers_into_brief
    json_steer, yaml_steer = _steer("use JSON"), _steer("use YAML")
    messages = [_user("Read the files. Then stop.")]
    for steer in (json_steer, yaml_steer, json_steer):
        messages = fold(_FoldCompressor(), [*messages, _user(steer)])
    assert messages == [_user(f"Read the files. Then stop.\n\n{json_steer}\n\n{yaml_steer}\n\n{json_steer}")]
    restated = _user(f"{_REPLAY_HEADER}\n{yaml_steer}")
    assert fold(_FoldCompressor(), [*messages, restated])[0]["content"].endswith(f"{json_steer}\n\n{yaml_steer}")
    # A plain follow-up is a new turn even when the brief already contains its text.
    followed = fold(_FoldCompressor(), [_user("Read the files. Then stop."), _user("Read the files.")])
    assert followed == [_user("Read the files. Then stop.\n\nRead the files.")]


def test_steer_fold_keeps_user_turns_the_host_merged_into_its_own_rows(host_markers: None) -> None:
    fold = LCMEngine._fold_steers_into_brief
    nudge, steer = f"{_REPLAY_HEADER}\n{_FoldCompressor.NUDGE}", _steer("skip c.txt")
    for row, kept in (
        (f"{nudge}\n\ndo not touch b.txt", "do not touch b.txt"),
        (f"{nudge}\n\n{steer}", steer),
        (f"{_REPLAY_HEADER}\npart two\n\n{steer}", f"part two\n\n{steer}"),
        (f"{_REPLAY_HEADER}\n{steer}\n\npart two", f"{steer}\n\npart two"),
    ):
        folded = fold(_FoldCompressor(), [_user("brief"), _user(row, _absorbed_message_uids=["u"])])
        assert folded == [_user(f"brief\n\n{kept}")]
    prefixed = _user(f"{nudge}\n\nno uid yet", _merged_turn_prefix=nudge)
    assert fold(_FoldCompressor(), [_user("brief"), prefixed]) == [_user("brief\n\nno uid yet")]
    # Nothing but the host's own wording left: still dropped.
    assert fold(_FoldCompressor(), [_user("brief"), _user(nudge, _absorbed_message_uids=["u"])]) == [_user("brief")]


def test_steer_fold_adds_no_second_copy_of_a_restated_turn_and_keeps_its_input(host_markers: None) -> None:
    fold = LCMEngine._fold_steers_into_brief
    messages = [_user("Read a.txt, then stop.", absorbed=["a"]), _user("stop.", uid="f")]
    assert fold(_FoldCompressor(), messages) == [_user("Read a.txt, then stop.\n\nstop.", absorbed=["a", "f"])]
    assert messages[0]["absorbed"] == ["a"]
    restated = _user(f"{_REPLAY_HEADER}\nstop.")
    assert fold(_FoldCompressor(), [messages[0], restated]) == [messages[0]]


def test_steer_fold_keeps_a_steer_that_quotes_the_replay_header(host_markers: None) -> None:
    steer = _steer(f"why do I see {_REPLAY_HEADER} here?")
    folded = LCMEngine._fold_steers_into_brief(_FoldCompressor(), [_user("brief"), _user(steer)])
    assert folded == [_user(f"brief\n\n{steer}")]


@pytest.mark.parametrize("case", ["aborted", "would_grow", "retry_noop", "retry_grows", "retry_raises", "fold_raises"])
def test_steer_fold_is_not_reported_as_compaction(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch, host_markers: None, case: str
) -> None:
    calls: list = []

    class Compressor(_FoldCompressor):
        _last_compress_aborted = case == "aborted"
        _last_compress_refused_would_grow = case == "would_grow"

        def _find_last_user_message_idx(self, messages, head_end):
            if case == "fold_raises":
                raise TypeError("changed host signature")
            return super()._find_last_user_message_idx(messages, head_end)

        def compress(self, messages, force=False, **_kwargs):
            calls.append(force)
            if len(calls) > 1 and case == "retry_raises":
                raise RuntimeError("summary failed")
            if len(calls) > 1 and case == "retry_grows":
                return [*messages, {"role": "assistant", "content": "longer " * 200}]
            return messages

    child = DelegateRunFrame(prototype)
    messages = [_user("brief"), {"role": "assistant", "content": "summary"}, _user(_steer("x"))]
    try:
        monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda *_a, **_k: Compressor(), raising=False)
        assert child.compress(messages, current_tokens=468_000) == messages
        assert child.engine._last_compression_made_progress is False
        assert calls == [False] * (2 if case.startswith("retry") else 1)
    finally:
        child.engine.shutdown()


def test_unknown_tokens_ignores_pressure_gated_for_another_session(
    prototype: LCMEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    _stub_fallback(monkeypatch, calls)
    child = DelegateRunFrame(prototype)
    messages = [_user("brief")]
    try:
        child.usage(100)
        child.engine._bypass_gated_pressure = ("another-session", 225_000)
        assert child.compress(messages, current_tokens=0) == messages
        assert calls == []
    finally:
        child.engine.shutdown()
