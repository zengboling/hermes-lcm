"""One tool result larger than the window must leave an excerpt, not vanish."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.test_delegate_child_compaction import AgentFrame, prototype, seen, transcript  # noqa: F401


class NoOpCompressor(SimpleNamespace):
    """The native compressor on a list of six messages or fewer."""

    def compress(self, messages: list[dict], **_kwargs: Any) -> list[dict]:
        return messages


@pytest.mark.parametrize("prior", [0, 6])
@pytest.mark.parametrize("archive", [True, False])
def test_oversized_result_keeps_excerpt_and_pointer(prototype, seen, monkeypatch, prior, archive) -> None:
    saved: list[str] = []

    def archive_drops(messages: list[dict], rows: list[dict], _sid: str) -> tuple[list[dict], list[str], int]:
        out = list(rows)
        for i, (old, new) in enumerate(zip(messages, rows)):
            if old is not new:
                saved.append(old["content"])
                out[i] = {**new, "content": new["content"] + " — full result: ~/cache/pruned/a.txt"}
        return out, ["a"], 0

    results = ModuleType("tools.results")
    if archive:
        results.archive_compaction_drops = archive_drops
    package = ModuleType("tools")
    package.results = results
    metadata = ModuleType("agent.message_metadata")
    metadata.mark_unread_excerpt = lambda row: None
    monkeypatch.setitem(sys.modules, "tools", package)
    monkeypatch.setitem(sys.modules, "tools.results", results)
    monkeypatch.setitem(sys.modules, "agent.message_metadata", metadata)

    child = AgentFrame(prototype, "child", "parent")
    native = NoOpCompressor(compression_count=0)
    monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda: native)
    context = [*transcript("child", rounds=prior), *transcript("child", rounds=1, first=prior or 1, size=90_000)]
    if not prior:
        context = [*transcript("child", rounds=0), *context]
    original = context[-1]["content"]
    result = child.engine.compress(context, current_tokens=123_000)

    row = result[-1]
    assert row["role"] == "tool" and result[-2]["tool_calls"][0]["id"] == row["tool_call_id"]
    assert original[:300] in row["content"] and original[-300:] in row["content"]
    assert len(row["content"]) < 3_000
    assert "Context omitted" not in str(result)
    if archive:
        assert saved == [original] and row["content"].endswith("cache/pruned/a.txt")
    else:
        assert "stored in LCM" in row["content"]


def test_trim_notice_does_not_call_a_child_ignored(prototype, seen) -> None:
    child = AgentFrame(prototype, "child", "parent")
    rows = [{"role": "assistant", "content": "word " * 9_000} for _ in range(12)]
    # Trimming starts at the front, so the target leaves room for all but one row.
    trimmed = child.engine._fallback_tail_compaction([*transcript("child", rounds=0), *rows], target_tokens=130_000)
    notice = [m["content"] for m in trimmed if str(m["content"]).startswith("[Context omitted:")]
    assert notice
    assert all("ignored/stateless" not in text and "delegated task" in text for text in notice)
    other = AgentFrame(prototype, "main")
    trimmed = other.engine._fallback_tail_compaction([*transcript("main", rounds=0), *rows], target_tokens=200_000)
    assert any("this session is ignored/stateless for LCM" in str(m["content"]) for m in trimmed)
