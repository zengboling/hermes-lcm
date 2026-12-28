"""No row of a delegate child is lost or stored twice when lcm.db fails.

The child keeps shrinking while storage is down, so rows leave its context
before they are stored. They must be written once storage is back.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

import pytest

from hermes_lcm import child_pending
from tests.test_delegate_child_compaction import (  # noqa: F401 - fixtures
    AgentFrame,
    prototype,
    seen,
    transcript,
)


class FaultyConnection:
    """A connection whose statements fail while ``fails()`` says so."""

    def __init__(self, real: Any, fails: Callable[[], bool]) -> None:
        self.__dict__.update(real=real, fails=fails)

    def _call(self, name: str, *args: Any) -> Any:
        if not str(args[0] if args else "").lstrip().upper().startswith("PRAGMA") and self.fails():
            raise sqlite3.OperationalError("database is locked")
        return getattr(self.real, name)(*args)

    def execute(self, *args: Any) -> Any:
        return self._call("execute", *args)

    def executemany(self, *args: Any) -> Any:
        return self._call("executemany", *args)

    def commit(self) -> None:
        self._call("commit")

    def __enter__(self) -> Any:
        return self.real.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        if exc[0] is None and self.fails():
            self.real.rollback()
            raise sqlite3.OperationalError("database is locked")
        return self.real.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.real, name, value)


class Fault:
    """Fails statements ``first`` to ``first + length - 1`` of every wrapped connection."""

    def __init__(self, first: int = 0, length: int = 0) -> None:
        self.first, self.length, self.seen, self.down = first, length, 0, False

    def __call__(self) -> bool:
        self.seen += 1
        return self.down or self.first <= self.seen < self.first + self.length

    def wrap(self, engine: Any) -> None:
        for helper in (engine._store, engine._dag, engine._lifecycle):
            helper._conn = FaultyConnection(helper._conn, self)


@pytest.fixture(autouse=True)
def no_background_retry(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(child_pending, "_RETRY_FIRST_SECONDS", 3600.0)
    child_pending._PARKED.clear()
    yield
    child_pending._PARKED.clear()


def stored(tmp_path: Path) -> list[tuple]:
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        return db.execute(
            "SELECT role, content, tool_call_id, tool_calls FROM messages ORDER BY store_id"
        ).fetchall()


def assert_stored_once(tmp_path: Path, rounds: int, users: tuple[str, ...]) -> None:
    rows = stored(tmp_path)
    ids = [f"child-{n}" for n in range(rounds)]
    assert [row[2] for row in rows if row[0] == "tool"] == ids
    assert [json.loads(row[3])[0]["id"] for row in rows if row[0] == "assistant"] == ids
    assert all(f"KEY-{row[2]} " in row[1] for row in rows if row[0] == "tool")
    assert [row[1] for row in rows if row[0] == "user"] == list(users)
    assert sum(row[0] == "system" for row in rows) == 1


@pytest.mark.parametrize("boundary", ["none", "in_place", "rotate"])
def test_rows_dropped_while_storage_is_down_are_stored_after_recovery(
    prototype, tmp_path, seen, caplog, boundary
) -> None:
    child = AgentFrame(prototype, "child", "parent")
    fault = Fault()
    fault.wrap(child.engine)
    context = transcript("child", rounds=20)
    child.ingest(context)
    fault.down = True
    for step in range(3):  # repeated compactions, all without storage
        context = child.compress([*context, *transcript("child", rounds=20, first=20 * (step + 1))])
        assert child.engine._child_observed_tokens(context, None) < child.engine.threshold_tokens
        if boundary == "in_place":
            child.start("child", boundary_reason="compression", old_session_id="child")
        elif boundary == "rotate":
            child.rotate(f"child-{step + 2}x")
        child.ingest(context)
    assert "queued rows" in caplog.text and "state.db" in caplog.text
    fault.down = False
    context = [*context, *transcript("child", rounds=5, first=80)]
    child.ingest(context)
    child.end(context)
    assert_stored_once(tmp_path, 85, ("BRIEF child",))
    if boundary == "rotate":
        assert child.engine._session_id == "child-4x" and child.engine._owns_delegate_child()


def test_child_that_ends_while_storage_is_down_is_written_later(prototype, tmp_path, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    fault = Fault()
    fault.wrap(child.engine)
    fault.down = True
    context = child.compress(transcript("child", rounds=20))
    context = [*context, *transcript("child", rounds=2, first=20)]
    child.end(context)
    assert child_pending.retry_parked_children() == 1
    assert stored(tmp_path) == []
    fault.down = False
    assert child_pending.retry_parked_children() == 0
    assert_stored_once(tmp_path, 22, ("BRIEF child",))


def test_continued_child_takes_over_the_queue_of_its_earlier_run(prototype, tmp_path, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    fault = Fault()
    fault.wrap(child.engine)
    fault.down = True
    context = [*child.compress(transcript("child", rounds=20)), *transcript("child", rounds=2, first=20)]
    child.end(context)
    resumed = AgentFrame(prototype, "child", "parent")
    context = [*context, {"role": "user", "content": "one more thing"}, *transcript("child", rounds=3, first=22)]
    resumed.ingest(context)
    resumed.end(context)
    assert child_pending.retry_parked_children() == 0
    assert_stored_once(tmp_path, 25, ("BRIEF child", "one more thing"))


def test_closing_storage_with_unwritten_rows_is_logged(prototype, seen, caplog) -> None:
    child = AgentFrame(prototype, "child", "parent")
    fault = Fault()
    fault.wrap(child.engine)
    fault.down = True
    child.compress(transcript("child", rounds=20))
    child.engine.shutdown()
    assert "42 messages unwritten" in caplog.text


def test_failed_commit_does_not_keep_the_write_lock(prototype, tmp_path, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    real = child.engine._store._conn

    class CommitFails(FaultyConnection):
        def __exit__(self, *exc: Any) -> Any:
            raise sqlite3.OperationalError("disk I/O error")  # transaction left open

    child.engine._store._conn = CommitFails(real, lambda: False)
    context = child.compress(transcript("child", rounds=20))
    assert not real.in_transaction
    with sqlite3.connect(tmp_path / "lcm.db", timeout=0.1) as other:
        other.execute("CREATE TABLE probe (x)")
    child.engine._store._conn = real
    child.end(context)
    assert_stored_once(tmp_path, 20, ("BRIEF child",))


def run_child(prototype: Any, fault: Fault, rotate: bool) -> None:
    """Ingest, compact, cross a boundary, continue, compact again, end, resume, end."""
    child = AgentFrame(prototype, "child", "parent")
    fault.wrap(child.engine)
    context = transcript("child", rounds=8)
    child.ingest(context)
    context = [*context, *transcript("child", rounds=12, first=8), {"role": "user", "content": "STEER a"}]
    context = child.compress([*context, *transcript("child", rounds=2, first=20)])
    if rotate:
        child.rotate("child-b")
    else:
        child.start("child", boundary_reason="compression", old_session_id="child")
    context = [*context, *transcript("child", rounds=6, first=22)]
    child.engine.ingest_incremental(context)
    context = child.compress([*context, *transcript("child", rounds=14, first=28)])
    child.start(child.session_id, boundary_reason="compression", old_session_id=child.session_id)
    context = [*context, *transcript("child", rounds=1, first=42)]
    child.end(context)
    resumed = AgentFrame(prototype, child.session_id, "parent")
    fault.wrap(resumed.engine)
    context = [*context, {"role": "user", "content": "CONTINUE b"}, *transcript("child", rounds=2, first=43)]
    resumed.ingest(context)
    fault.down, fault.length = False, 0
    resumed.end(context)
    assert child_pending.retry_parked_children() == 0


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("length", [1, 12, 10_000])
@pytest.mark.parametrize("first", [1, 2, 4, 7, 11, 16, 23, 31, 42, 55, 70, 90, 115, 145, 180])
def test_fault_at_any_statement_keeps_every_row_once(prototype, tmp_path, seen, first, length, rotate) -> None:
    run_child(prototype, Fault(first, length), rotate)
    assert_stored_once(tmp_path, 45, ("BRIEF child", "STEER a", "CONTINUE b"))
