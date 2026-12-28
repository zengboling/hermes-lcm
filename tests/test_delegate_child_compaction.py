"""A delegate_task child is compacted by LCM in its own session.

The parent's rows, summary nodes and lifecycle must not change while children
run, and a child must still shrink when LCM cannot help it.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import Mock

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

WINDOW = 70_000


class AgentFrame:
    """The AIAgent attributes LCM reads from the calling frame."""

    def __init__(self, prototype: LCMEngine, sid: str, parent: str = "", platform: str = "") -> None:
        self.session_id = sid
        self._parent_session_id = parent or None
        self._subagent_id = f"sa-{sid}" if parent else None
        self.log_prefix = "[subagent-0] " if parent else ""
        self.platform = platform or ("subagent" if parent else "cli")
        self.engine = prototype.clone_for_agent()
        self.engine.update_model(model="m", context_length=WINDOW)
        self.start(sid)

    def start(self, sid: str, **kwargs: Any) -> None:
        self.engine.on_session_start(sid, platform=self.platform, context_length=WINDOW, **kwargs)

    def ingest(self, messages: list[dict]) -> None:
        self.engine.ingest(messages)

    def compress(self, messages: list[dict]) -> list[dict]:
        return self.engine.compress(messages, current_tokens=60_000)

    def rotate(self, sid: str) -> None:
        old, self.session_id = self.session_id, sid
        self.start(sid, boundary_reason="compression", old_session_id=old)

    def end(self, messages: list[dict]) -> None:
        self.engine.on_session_end(self.session_id, messages)


def transcript(tag: str, rounds: int = 20, size: int = 2_000, first: int = 0) -> list[dict]:
    rows: list[dict] = []
    if first == 0:
        rows = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"BRIEF {tag}"}]
    for n in range(first, first + rounds):
        call = {"id": f"{tag}-{n}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        rows.append({"role": "assistant", "content": "", "tool_calls": [call]})
        rows.append({"role": "tool", "tool_call_id": f"{tag}-{n}", "content": f"KEY-{tag}-{n} " + "word " * size})
    return rows


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    texts: list[str] = []

    def summarize(*_args: Any, **kwargs: Any) -> tuple[str, int]:
        texts.append(kwargs["text"])
        return "summary of earlier work", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return texts


@pytest.fixture
def prototype(tmp_path: Path) -> Iterator[LCMEngine]:
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), context_threshold=0.85, leaf_chunk_tokens=5_000)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        yield engine
    finally:
        engine.shutdown()


def rows_of(tmp_path: Path, sid: str) -> dict[str, list[tuple]]:
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        dump = {}
        for table in ("messages", "summary_nodes", "lcm_lifecycle_state"):
            rows = db.execute(f"SELECT * FROM {table}").fetchall()
            dump[table] = [row for row in rows if sid in row]
        return dump


def count(tmp_path: Path, table: str, sid: str) -> int:
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        return db.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", (sid,)).fetchone()[0]


def test_child_gets_summary_nodes_and_parent_is_untouched(prototype, tmp_path, seen) -> None:
    parent = AgentFrame(prototype, "parent")
    parent.ingest(transcript("parent", rounds=2))
    before = rows_of(tmp_path, "parent")
    child = AgentFrame(prototype, "child", "parent")
    result = child.compress(transcript("child"))

    assert count(tmp_path, "summary_nodes", "child") > 0
    assert count(tmp_path, "messages", "child") == 42
    assert result[1]["content"] == "BRIEF child"
    text = json.dumps(result) + "".join(seen)
    assert all(f"KEY-child-{n} " in text for n in range(20))
    child.end(result)
    assert rows_of(tmp_path, "parent") == before
    assert prototype._session_id == ""


def test_parallel_and_nested_children_stay_apart(prototype, tmp_path, seen) -> None:
    parent = AgentFrame(prototype, "parent")
    parent.ingest(transcript("parent", rounds=1))
    errors: list[BaseException] = []

    def run(sid: str, owner: str, nested: bool) -> None:
        try:
            child = AgentFrame(prototype, sid, owner)
            result = child.compress(transcript(sid))
            assert child.engine._session_id == sid
            if nested:
                run(f"{sid}-nested", sid, False)
            child.end(result)
        except BaseException as exc:  # surfaced in the main thread
            errors.append(exc)

    before = rows_of(tmp_path, "parent")
    threads = [threading.Thread(target=run, args=(f"child{n}", "parent", n == 0)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors
    for sid in ("child0", "child1", "child2", "child3", "child0-nested"):
        assert count(tmp_path, "messages", sid) == 42
        assert count(tmp_path, "summary_nodes", sid) > 0
    assert rows_of(tmp_path, "parent") == before


def test_second_compaction_after_rotation_keeps_brief_steer_and_every_row(prototype, tmp_path, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    first = transcript("child")
    first.insert(6, {"role": "user", "content": "STEER also note sizes"})
    result = child.compress(first)
    child.rotate("child-2")
    assert child.engine._owns_delegate_child()
    # The host merges the now adjacent brief and steer after compress() returns.
    merged = [result[0], {"role": "user", "content": f"{result[1]['content']}\n\n{result[2]['content']}"}, *result[3:]]
    again = child.compress(merged + transcript("child", first=20))

    text = json.dumps(again)
    assert text.count("BRIEF child") == 1 and text.count("STEER also") == 1
    assert count(tmp_path, "messages", "child") == 43
    assert count(tmp_path, "messages", "child-2") == 40
    everything = text + "".join(seen)
    assert all(f"KEY-child-{n} " in everything for n in range(40))


def test_resumed_child_does_not_store_its_history_twice(prototype, tmp_path, seen) -> None:
    history = transcript("child", rounds=5)
    first = AgentFrame(prototype, "child", "parent")
    first.ingest(history)
    first.end(history)
    resumed = AgentFrame(prototype, "child", "parent")
    resumed.ingest([*history, {"role": "user", "content": "one more thing"}])
    assert count(tmp_path, "messages", "child") == len(history) + 1


def test_interrupted_child_leaves_parent_and_store_usable(prototype, tmp_path, seen) -> None:
    parent = AgentFrame(prototype, "parent")
    parent.ingest(transcript("parent", rounds=1))
    before = rows_of(tmp_path, "parent")
    child = AgentFrame(prototype, "child", "parent")
    child.end(transcript("child", rounds=3))  # no post_llm_call: the turn never finished
    assert count(tmp_path, "messages", "child") == 8
    assert rows_of(tmp_path, "parent") == before


@pytest.mark.parametrize("failure", ["summary_error", "nothing_eligible"])
def test_child_falls_back_to_native_compressor(prototype, monkeypatch, caplog, failure) -> None:
    child = AgentFrame(prototype, "child", "parent")
    if failure == "summary_error":
        monkeypatch.setattr(child.engine, "_compress_impl", Mock(side_effect=RuntimeError("boom")))
        messages = transcript("child")
    else:
        messages = transcript("child", rounds=1, size=60_000)
    native = Mock(compression_count=0)
    native.compress.return_value = [{"role": "user", "content": "native"}]
    monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda: native)
    with caplog.at_level("INFO"):
        result = child.compress(messages)
    # The native result dropped the brief, so it is put back.
    assert [m["content"] for m in result] == ["native", "BRIEF child"]
    assert "compaction path=native" in caplog.text


def test_search_leaves_child_rows_out_unless_scoped(prototype, tmp_path, seen) -> None:
    AgentFrame(prototype, "parent").ingest([{"role": "user", "content": "zebra in the parent"}])
    child = AgentFrame(prototype, "child", "parent")
    child.ingest([{"role": "user", "content": "zebra in the child"}])
    store = child.engine._store
    assert {row["session_id"] for row in store.search("zebra")} == {"parent"}
    assert {row["session_id"] for row in store.search("zebra", session_id="child")} == {"child"}
    assert {row["session_id"] for row in store.search("zebra", source="subagent")} == {"child"}


def test_shared_prototype_never_claims_a_child(prototype) -> None:
    class Shared(AgentFrame):
        def __init__(self) -> None:
            self.session_id, self._parent_session_id = "child", "parent"
            self._subagent_id, self.log_prefix, self.platform = "sa", "[subagent-0] ", "subagent"
            self.engine = prototype
            self.start("child")

    assert not Shared().engine._owns_delegate_child()


def test_tight_pass_summarizes_a_full_tail_and_keeps_its_steer(prototype, tmp_path, seen, caplog) -> None:
    child = AgentFrame(prototype, "child", "parent")
    # Two large rounds: the capped tail alone leaves the child over its threshold.
    messages = transcript("child", rounds=3, size=22_000)
    messages.insert(6, {"role": "user", "content": "STEER also note sizes"})
    with caplog.at_level("INFO"):
        result = child.engine.compress(messages, current_tokens=70_000)
    assert "compaction path=lcm tokens" in caplog.text
    text = json.dumps(result)
    assert "BRIEF child" in text and "STEER also" in text
    everything = text + "".join(seen)
    assert all(f"KEY-child-{n} " in everything for n in range(3))


def test_resumed_child_does_not_store_its_own_summary(prototype, tmp_path, seen) -> None:
    first = AgentFrame(prototype, "child", "parent")
    result = first.compress(transcript("child"))
    first.end(result)
    resumed = AgentFrame(prototype, "child", "parent")
    resumed.ingest([*result, {"role": "user", "content": "one more thing"}])
    assert count(tmp_path, "messages", "child") == 43


def test_cursor_survives_a_row_the_host_puts_back(prototype, tmp_path, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    result = child.compress(transcript("child"))
    child.start("child", boundary_reason="compression", old_session_id="child")
    longer = [*result[:2], {"role": "assistant", "content": "reply put back"}, *result[2:]]
    child.ingest(longer)
    child.ingest(longer + transcript("child", rounds=1, first=20))
    assert count(tmp_path, "messages", "child") == 44


@pytest.mark.parametrize("message", ["one more thing", "BRIEF child"])
def test_short_resume_stores_only_the_new_message(prototype, tmp_path, seen, message) -> None:
    first = AgentFrame(prototype, "child", "parent")
    result = first.compress(transcript("child", rounds=3, size=20_000))
    first.end(result)
    before = count(tmp_path, "messages", "child")
    resumed = AgentFrame(prototype, "child", "parent")
    resumed.ingest([*result, {"role": "user", "content": message}])
    assert count(tmp_path, "messages", "child") == before + 1
