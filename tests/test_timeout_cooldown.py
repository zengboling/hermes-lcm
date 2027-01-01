"""Unit and host-contract tests for LCMEngine timeout/failure cooldown."""

from __future__ import annotations

import contextvars
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
import hermes_lcm.engine as engine_module


class _FakeLegacySessionDB:
    """In-memory stand-in for legacy SessionDB cooldown methods."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[float | None, str | None]] = {}
        self.fail_writes = False
        self.fail_reads = False
        self.write_calls: list[tuple[str, float, str | None]] = []
        self.clear_calls: list[str] = []

    def record_compression_failure_cooldown(
        self, session_id: str, cooldown_until: float, error: str | None = None
    ) -> None:
        self.write_calls.append((session_id, cooldown_until, error))
        if self.fail_writes:
            raise RuntimeError("disk full")
        prev_until, _prev_err = self.rows.get(session_id, (None, None))
        next_until = (
            prev_until
            if prev_until is not None and prev_until > cooldown_until
            else cooldown_until
        )
        self.rows[session_id] = (next_until, error)

    def get_compression_failure_cooldown(self, session_id: str):
        if self.fail_reads:
            raise RuntimeError("db locked")
        row = self.rows.get(session_id)
        if not row or row[0] is None:
            return None
        remaining = float(row[0]) - time.time()
        if remaining <= 0:
            return None
        return {
            "cooldown_until": float(row[0]),
            "remaining_seconds": remaining,
            "error": row[1],
        }

    def get_compression_failure_cooldown_row(self, session_id: str) -> dict:
        if self.fail_reads:
            raise RuntimeError("db locked")
        if session_id not in self.rows:
            return {"session_exists": False, "cooldown_until": None, "error": None}
        until, error = self.rows[session_id]
        return {"session_exists": True, "cooldown_until": until, "error": error}

    def clear_compression_failure_cooldown(self, session_id: str) -> None:
        self.clear_calls.append(session_id)
        if self.fail_writes:
            raise RuntimeError("disk full")
        if session_id in self.rows:
            self.rows[session_id] = (None, None)


class _FakeMessagesRepo:
    """In-memory stand-in for host ``persistence.messages`` cooldown verbs."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[float | None, str | None]] = {}
        self.fail_writes = False
        self.record_calls: list[tuple[str, float, str | None]] = []
        self.clear_calls: list[str] = []

    def record_compression_cooldown(
        self, session_id: str, until: float, error: str | None = None
    ) -> None:
        self.record_calls.append((session_id, until, error))
        if self.fail_writes:
            raise RuntimeError("write refused")
        prev_until, _prev_err = self.rows.get(session_id, (None, None))
        next_until = prev_until if prev_until is not None and prev_until > until else until
        self.rows[session_id] = (next_until, error)

    def clear_compression_cooldown(self, session_id: str) -> None:
        self.clear_calls.append(session_id)
        if session_id in self.rows:
            self.rows[session_id] = (None, None)

    def read_compression_cooldown_snapshot(self, session_id: str):
        if session_id not in self.rows:
            return SimpleNamespace(present=False, until=None, error=None)
        until, error = self.rows[session_id]
        return SimpleNamespace(present=True, until=until, error=error)

    def read_compression_cooldown(self, session_id: str, at: float):
        snap = self.read_compression_cooldown_snapshot(session_id)
        if snap.until is None or float(snap.until) <= at:
            return None
        return SimpleNamespace(until=float(snap.until), error=snap.error)


class _StandInSessionDB:
    """Matches ``hermes_state._SessionDB``: carries NO legacy cooldown methods."""

    read_only = False


def _make_engine(tmp_path, name: str = "lcm.db", **cfg_kwargs) -> LCMEngine:
    cfg = LCMConfig(
        database_path=str(tmp_path / name),
        fresh_tail_count=2,
        leaf_chunk_tokens=50,
        **cfg_kwargs,
    )
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path))
    engine.update_model("test-model", context_length=10_000)
    engine.on_session_start("sess-1", platform="slack")
    return engine


def _install_host_stub(
    monkeypatch,
    *,
    idle: float = 0.0,
    ceiling: float = 600.0,
    attempt_gen: contextvars.ContextVar | None = None,
) -> ModuleType:
    mod = ModuleType("agent.conversation_compression")
    mod.resolve_context_compression_timeouts = lambda: (idle, ceiling)
    if attempt_gen is not None:
        mod._COMPRESSOR_ATTEMPT_GENERATION = attempt_gen

        def _caller_attempt_is_current(compressor):
            gen = attempt_gen.get()
            if not gen:
                return True
            marker = getattr(compressor, "_compression_working_attempt_generation", None)
            if marker is None:
                entry = int(getattr(compressor, "_compression_attempt_generation", 0) or 0)
                return not entry or entry == gen
            return int(marker) == int(gen)

        mod._caller_attempt_is_current = _caller_attempt_is_current
    else:
        mod._caller_attempt_is_current = lambda _compressor: True
    monkeypatch.setitem(sys.modules, "agent.conversation_compression", mod)
    return mod


def test_record_timeout_failure_ladder_floor_and_stamp(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=120.0, ceiling=600.0)
    engine = _make_engine(tmp_path)
    try:
        engine.record_timeout_failure(
            "host compress_context total ceiling exhausted",
            failure_kind="ceiling_exhausted",
        )
        first = engine.get_active_compression_failure_cooldown()
        assert first is not None
        assert 115.0 <= first["remaining_seconds"] <= 121.0
        assert first["error"] == (
            "backoff:ceiling_exhausted:strategy=unknown: "
            "host compress_context total ceiling exhausted"
        )
        assert engine._consecutive_timeout_failures == 1

        engine.record_timeout_failure("second", failure_kind="stalled")
        second = engine.get_active_compression_failure_cooldown()
        assert second is not None
        assert 295.0 <= second["remaining_seconds"] <= 301.0
        assert second["error"].startswith("backoff:stalled:strategy=unknown: second")

        engine.record_timeout_failure("third", failure_kind="timeout")
        third = engine.get_active_compression_failure_cooldown()
        assert third is not None
        assert 895.0 <= third["remaining_seconds"] <= 901.0

        engine.record_timeout_failure("fourth", failure_kind="timeout")
        fourth = engine.get_active_compression_failure_cooldown()
        assert fourth is not None
        assert 895.0 <= fourth["remaining_seconds"] <= 901.0
        assert engine._consecutive_timeout_failures == 4
    finally:
        engine.shutdown()


def test_merge_max_never_shortens_longer_deadline(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    db = _FakeLegacySessionDB()
    engine.bind_session_state(db, "sess-1")
    try:
        engine._record_compression_failure_cooldown(500.0, "first-long")
        engine._record_compression_failure_cooldown(30.0, "second-short")
        active = engine.get_active_compression_failure_cooldown()
        assert active is not None
        assert active["remaining_seconds"] > 450.0
        assert active["error"] == "second-short"
        assert db.rows["sess-1"][1] == "second-short"
        assert db.rows["sess-1"][0] > time.time() + 450.0
    finally:
        engine.shutdown()


def test_automatic_gates_block_during_cooldown_and_prevent_immediate_reentry(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=120.0, ceiling=600.0)
    engine = _make_engine(tmp_path)
    engine.threshold_tokens = 100
    messages = [{"role": "user", "content": "x " * 200}] * 6
    try:
        assert engine.should_compress(500) is True
        assert engine.should_compress_info(500) == (True, None)

        engine.record_timeout_failure(
            "host compress_context total ceiling exhausted",
            failure_kind="ceiling_exhausted",
        )

        # Simulated 33ms re-entry across pre-API, post-tool, preflight, and host gate.
        assert engine.should_compress(500) is False
        assert engine.should_compress(500, ignore_cooldown=True) is True
        allowed, reason = engine.should_compress_info(500)
        assert allowed is False
        assert reason is not None and reason.startswith("cooldown:")
        assert engine.should_compress_info(50) == (False, None)
        assert engine.should_compress_preflight(messages) is False
        assert type(engine)._automatic_compression_blocked(engine) is True
        assert type(engine)._automatic_compression_blocked(engine, ignore_cooldown=True) is False
        assert engine._compression_block_reason().startswith("cooldown:")
        assert engine._compression_block_reason(ignore_cooldown=True) is None

        # Bypassed sessions also respect timeout cooldown.
        engine._session_ignored = True
        assert engine.should_compress(500) is False
        assert engine.should_compress_preflight(messages) is False
    finally:
        engine.shutdown()


def test_cooldown_expiry_and_completed_compaction_clear_rules(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    fake_mono = [1000.0]
    monkeypatch.setattr("hermes_lcm.timeout_cooldown.time.monotonic", lambda: fake_mono[0])
    engine = _make_engine(tmp_path)
    engine.threshold_tokens = 100
    try:
        engine.record_timeout_failure("boom", failure_kind="ceiling_exhausted")
        assert engine.should_compress(500) is False

        # Fallback / feasibility skip arm verification but do NOT clear failure cooldown.
        engine.record_completed_compaction(used_fallback=True)
        assert engine._verify_compaction_cleared_threshold is True
        assert engine.get_active_compression_failure_cooldown() is not None

        engine.record_completed_compaction(feasibility_skip=True)
        assert engine.get_active_compression_failure_cooldown() is not None

        # Healthy completion clears cooldown and timeout streak.
        engine.record_completed_compaction(used_fallback=False, feasibility_skip=False)
        assert engine.get_active_compression_failure_cooldown() is None
        assert engine._consecutive_timeout_failures == 0
        assert engine.should_compress(500) is True

        # Expiry re-opens automatic gates without needing manual clear.
        engine.record_timeout_failure("boom-2", failure_kind="timeout")
        assert engine.should_compress(500) is False
        fake_mono[0] += 61.0
        assert engine.get_active_compression_failure_cooldown() is None
        assert engine.should_compress(500) is True
    finally:
        engine.shutdown()


def test_compress_force_and_llm_level_clear_rules(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    engine.threshold_tokens = 10
    messages = [
        {"role": "user", "content": f"turn {i} " + ("detail " * 30)}
        if i % 2 == 0
        else {"role": "assistant", "content": f"reply {i} " + ("detail " * 30)}
        for i in range(8)
    ]
    try:
        # L3 deterministic fallback must NOT clear timeout cooldown.
        monkeypatch.setattr(
            engine_module,
            "summarize_with_escalation",
            lambda **_kwargs: ("truncated fallback", 3),
        )
        engine.record_timeout_failure("stalled", failure_kind="ceiling_exhausted")
        engine.compress(messages, current_tokens=500, force=False)
        assert engine.get_active_compression_failure_cooldown() is not None

        # Real L1/L2 summary clears cooldown.
        monkeypatch.setattr(
            engine_module,
            "summarize_with_escalation",
            lambda **_kwargs: ("healthy summary", 1),
        )
        engine.compress(messages, current_tokens=500, force=False)
        assert engine.get_active_compression_failure_cooldown() is None
        assert engine._consecutive_timeout_failures == 0

        # Manual /compress (force=True) clears cooldown up front.
        engine.record_timeout_failure("stalled again", failure_kind="ceiling_exhausted")
        engine.compress(messages, current_tokens=500, force=True)
        assert engine.get_active_compression_failure_cooldown() is None
    finally:
        engine.shutdown()


def test_persistence_interface_round_trip_and_bind_before_session_start(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    repo = _FakeMessagesRepo()
    persistence = SimpleNamespace(read_only=False, messages=repo)
    stand_in_db = _StandInSessionDB()

    first = _make_engine(tmp_path, name="first.db")
    try:
        first.bind_session_state(session_db=stand_in_db, session_id="sess-1", persistence=persistence)
        first.record_timeout_failure(
            "host compress_context total ceiling exhausted",
            failure_kind="ceiling_exhausted",
        )
        assert len(repo.record_calls) == 1
        assert repo.rows["sess-1"][1].startswith("backoff:ceiling_exhausted:")
    finally:
        first.shutdown()

    # Fresh engine mirrors agent_init order: bind_session_state BEFORE on_session_start.
    second = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "second.db")),
        hermes_home=str(tmp_path),
    )
    try:
        second.bind_session_state(session_db=stand_in_db, session_id="sess-1", persistence=persistence)
        assert second._session_id == ""
        assert second._consecutive_timeout_failures == 1
        assert second.get_active_compression_failure_cooldown() is not None

        second.on_session_start("sess-1", platform="slack")
        assert second._session_id == "sess-1"
        assert second.get_active_compression_failure_cooldown() is not None
        assert second._consecutive_timeout_failures == 1

        # External clear (e.g. another process) is observed on refresh=True.
        repo.clear_compression_cooldown("sess-1")
        assert second.get_active_compression_failure_cooldown(refresh=True) is None
        assert second._last_cooldown_refresh_was_authoritative is True
    finally:
        second.shutdown()


def test_persist_failure_hygiene_isolation_and_readonly_store(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    db = _FakeLegacySessionDB()
    engine.bind_session_state(db, "sess-1")
    try:
        db.fail_writes = True
        engine.record_timeout_failure("timeout", failure_kind="stalled")
        assert engine._cooldown_persist_failed is True
        # Empty DB row means unknown while persist_failed is True -> keep local block.
        assert engine.get_active_compression_failure_cooldown(refresh=True) is not None

        # Pre-agent hygiene-only marker must NOT block in-agent compaction.
        db.fail_writes = False
        db.rows["sess-1"] = (
            time.time() + 300.0,
            "session hygiene compression timed out after 120s",
        )
        assert engine.get_active_compression_failure_cooldown(refresh=True) is None
        assert engine._summary_failure_cooldown_until == 0.0

        # Read-only persistence must not write.
        ro_repo = _FakeMessagesRepo()
        ro_persistence = SimpleNamespace(read_only=True, messages=ro_repo)
        engine.bind_session_state(session_db=_StandInSessionDB(), session_id="sess-1", persistence=ro_persistence)
        engine.record_timeout_failure("ro-timeout", failure_kind="timeout")
        assert ro_repo.record_calls == []
        assert engine._cooldown_persist_failed is True
    finally:
        engine.shutdown()


def test_session_reset_and_session_switch_isolate_cooldowns(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    db = _FakeLegacySessionDB()
    engine.bind_session_state(db, "sess-1")
    try:
        engine.record_timeout_failure("s1-timeout", failure_kind="ceiling_exhausted")
        assert engine.get_active_compression_failure_cooldown() is not None

        engine.on_session_start("sess-2", platform="slack")
        assert engine.get_active_compression_failure_cooldown() is None
        assert engine._consecutive_timeout_failures == 0

        # Re-entering sess-1 reloads sess-1's persisted cooldown.
        engine.on_session_start("sess-1", platform="slack")
        assert engine.get_active_compression_failure_cooldown() is not None
        assert engine._consecutive_timeout_failures == 1

        engine.on_session_reset()
        assert engine._summary_failure_cooldown_until == 0.0
        assert engine._consecutive_timeout_failures == 0

        engine._reset_profile_runtime_state()
        assert engine._session_db is None
        assert engine._persistence is None
        assert engine._cooldown_session_id == ""
    finally:
        engine.shutdown()


def test_cancelled_and_superseded_attempts_cannot_clear_or_overwrite_newer_cooldown(
    tmp_path, monkeypatch
):
    attempt_gen: contextvars.ContextVar = contextvars.ContextVar("test_attempt_gen", default=None)
    _install_host_stub(monkeypatch, idle=0.0, attempt_gen=attempt_gen)
    engine = _make_engine(tmp_path)
    db = _FakeLegacySessionDB()
    engine.bind_session_state(db, "sess-1")
    try:
        # F4: cancelled fence prevents clearing the host-armed timeout cooldown.
        engine.record_timeout_failure("timeout-1", failure_kind="ceiling_exhausted")
        engine._compression_cancelled_check = lambda: True
        engine._clear_compression_failure_cooldown()
        assert engine.get_active_compression_failure_cooldown() is not None
        assert db.clear_calls == []

        # Superseded worker (gen 1) cannot clear OR overwrite a newer attempt (gen 2),
        # even after gen 2 installs its own uncancelled fence check.
        engine._compression_cancelled_check = lambda: False
        engine._compression_attempt_generation = 2
        engine._compression_working_attempt_generation = 2
        token = attempt_gen.set(1)
        try:
            engine._clear_compression_failure_cooldown()
            engine.record_timeout_failure("stale-timeout", failure_kind="stalled")
            engine._record_compression_failure_cooldown(999.0, "stale-error")
        finally:
            attempt_gen.reset(token)

        active = engine.get_active_compression_failure_cooldown()
        assert active is not None
        assert active["error"].startswith("backoff:ceiling_exhausted:")
        assert active["remaining_seconds"] < 120.0
        assert db.clear_calls == []

        # Current owning attempt (gen 2) CAN clear cleanly.
        token = attempt_gen.set(2)
        try:
            engine._clear_compression_failure_cooldown()
        finally:
            attempt_gen.reset(token)
        assert engine.get_active_compression_failure_cooldown() is None
        assert db.clear_calls == ["sess-1"]

        # Host-thread call (ContextVar None) CAN record timeout failure.
        engine.record_timeout_failure("host-timeout", failure_kind="ceiling_exhausted")
        assert engine.get_active_compression_failure_cooldown() is not None
    finally:
        engine.shutdown()


def test_auxiliary_bind_session_state_does_not_clobber_foreground(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    fg_db = _FakeLegacySessionDB()
    aux_db = _FakeLegacySessionDB()
    engine.bind_session_state(fg_db, "sess-1")
    try:
        monkeypatch.setattr(engine, "_in_process_parent_session_id", lambda _kw: "sess-1")
        engine.bind_session_state(aux_db, "child-99")
        assert engine._session_db is fg_db
        assert engine._cooldown_session_id == "sess-1"
    finally:
        engine.shutdown()


def test_concurrent_timeout_and_clear_operations_are_thread_safe(tmp_path, monkeypatch):
    _install_host_stub(monkeypatch, idle=0.0)
    engine = _make_engine(tmp_path)
    db = _FakeLegacySessionDB()
    engine.bind_session_state(db, "sess-1")
    errors: list[BaseException] = []

    def writer():
        try:
            for i in range(40):
                engine.record_timeout_failure(f"err-{i}", failure_kind="timeout")
                engine.get_active_compression_failure_cooldown()
        except BaseException as exc:
            errors.append(exc)

    def reader_clearer():
        try:
            for _ in range(40):
                engine.should_compress(999_999)
                engine.record_completed_compaction(used_fallback=False)
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=writer), threading.Thread(target=reader_clearer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert not errors
    finally:
        engine.shutdown()
