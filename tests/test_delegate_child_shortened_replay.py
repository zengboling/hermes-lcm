"""A resumed child must not store the shortened copy of a result it already has."""
from __future__ import annotations

import sqlite3

import pytest

from tests.test_delegate_child_compaction import AgentFrame, prototype, seen, transcript  # noqa: F401

STUBS = {
    "archive": "[read_file] read 10,000 chars — full result: ~/.hermes/cache/pruned/child_1.txt",
    "demoted": "[read_file output demoted at compaction — 10,000 chars preserved in session history.]",
    "excerpt": "[read_file] shortened\n--- begin excerpt ---\nKEY\n--- end of head / start of tail ---\nword\n--- end excerpt ---",
}


@pytest.mark.parametrize("kind", sorted(STUBS))
def test_resumed_child_does_not_store_shortened_results_again(prototype, tmp_path, seen, kind) -> None:
    context = transcript("child", rounds=6)
    AgentFrame(prototype, "child", "parent").end(context)
    replay = [
        {**row, "content": STUBS[kind]} if row["role"] == "tool" and row["tool_call_id"] != "child-5" else row
        for row in context
    ]
    # A new result that only looks like a stub is a new row.
    new = transcript("child", rounds=1, first=6)
    new[1]["content"] = STUBS[kind]
    AgentFrame(prototype, "child", "parent").end([*replay, {"role": "user", "content": "go on"}, *new])
    with sqlite3.connect(tmp_path / "lcm.db") as db:
        rows = db.execute("SELECT tool_call_id, content FROM messages WHERE role = 'tool' ORDER BY store_id").fetchall()
    assert [row[0] for row in rows] == [f"child-{n}" for n in range(7)]
    assert all(text.startswith("KEY-child-") for _call, text in rows[:6])
