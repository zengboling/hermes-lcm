"""Two identical steers are two instructions; native compaction must keep both."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_child_compaction_budget import _FoldCompressor, _steer, _user, host_markers  # noqa: F401
from tests.test_delegate_child_compaction import AgentFrame, prototype, seen, transcript  # noqa: F401
from hermes_lcm.engine import LCMEngine

SAME = "SAME go on"


class KeepsNewestTurn(SimpleNamespace):
    """Like the host: brief, summary, then everything from the newest user turn."""

    def compress(self, messages: list[dict], **_kwargs: Any) -> list[dict]:
        newest = max(i for i, m in enumerate(messages) if m["role"] == "user")
        if newest < 3:
            return messages
        return [*messages[:2], {"role": "assistant", "content": "summary of earlier work"}, *messages[newest:]]


@pytest.mark.parametrize("uids", [True, False])
def test_native_fallback_keeps_two_identical_steers(prototype, seen, monkeypatch, uids) -> None:
    child = AgentFrame(prototype, "child", "parent")
    native = KeepsNewestTurn(compression_count=0)
    monkeypatch.setattr(child.engine, "_get_host_fallback_compressor", lambda: native)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("LCM cannot compact")

    monkeypatch.setattr(child.engine, "_compress_impl", fail)
    context = [
        *transcript("child", rounds=8),
        _user(SAME),
        *transcript("child", rounds=8, first=8),
        _user("other"),
        *transcript("child", rounds=2, first=16),
        _user(SAME),
        *transcript("child", rounds=2, first=18),
    ]
    if uids:
        for n, row in enumerate(context):
            row["message_uid"] = f"u{n}"
    result = child.compress(context)
    expected = ["BRIEF child", SAME, "other", SAME]
    assert [m["content"] for m in result if m["role"] == "user"] == expected
    # A second pass neither drops nor repeats one.
    result = child.compress([*result, *transcript("child", rounds=3, first=20)])
    assert [m["content"] for m in result if m["role"] == "user"] == expected


def test_steer_fold_tells_a_repeat_from_a_restatement_by_uid(host_markers) -> None:
    fold = LCMEngine._fold_steers_into_brief
    steer = _steer("use JSON")
    brief = _user(f"brief\n\n{steer}", message_uid="b", _absorbed_message_uids=["s1"])
    repeated = fold(_FoldCompressor(), [brief, _user(steer, message_uid="s2")])
    assert repeated[0]["content"].count(steer) == 2
    restated = fold(_FoldCompressor(), [brief, _user(f"[STILL IN PROGRESS]\n{steer}", message_uid="s1")])
    assert restated[0]["content"].count(steer) == 1
