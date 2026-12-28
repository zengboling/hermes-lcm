"""Delegate-child content is ordinary memory for every other session.

Rows and summaries of a child, stored before or after children compacted
through LCM, must be indexed and found like those of any main session.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import Mock

import pytest

import hermes_lcm.command as command_module
import hermes_lcm.engine as engine_module
import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine

from .test_delegate_child_compaction import AgentFrame, transcript

CHILDREN = {"old-child", "new-child"}
# Long enough for the chunk corpus, which skips very short messages.
FINDING = "zebra finding of the {} child: " + "the enclosure needs a wider gate before winter. " * 12


class KeywordProvider:
    """Embeds any text about zebras on one axis and everything else on the other."""

    provider_id = "ollama"
    model_id = "model-a"
    dim = 2
    last_usage_tokens = 1

    def __init__(self) -> None:
        self.last_skipped_documents: list[int] = []

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "zebra" in text else [0.0, 1.0]

    def embed_documents(self, texts: Any) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LCMEngine]:
    """A main session, next to one pre-existing child and one compacted child."""
    provider = KeywordProvider()
    monkeypatch.setattr(command_module, "resolve_provider", lambda *_a, **_k: provider)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda *_a, **_k: provider)
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation", lambda *_a, **_k: ("zebra summary of the new child", 1)
    )
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        context_threshold=0.85,
        leaf_chunk_tokens=5_000,
        embeddings_enabled=True,
        embedding_provider="ollama",
        embedding_model="model-a",
    )
    prototype = LCMEngine(config=config, hermes_home=str(tmp_path))
    store_id = prototype._store.append(
        "old-child", {"role": "assistant", "content": FINDING.format("old")}, source="subagent"
    )
    prototype._dag.add_node(
        SummaryNode(
            session_id="old-child",
            depth=0,
            summary="zebra summary of the old child",
            source_ids=[store_id],
            source_type="messages",
            created_at=1.0,
            latest_at=1.0,
        )
    )
    child = AgentFrame(prototype, "new-child", "main")
    messages = transcript("new")
    messages.append({"role": "assistant", "content": FINDING.format("new")})
    child.end(child.compress(messages))
    frame = AgentFrame(prototype, "main")
    frame.ingest([{"role": "user", "content": "hello"}])
    try:
        yield frame.engine
    finally:
        child.engine.shutdown()
        frame.engine.shutdown()
        prototype.shutdown()


def backfill(engine: LCMEngine) -> None:
    from hermes_lcm.vector_store import VectorStore

    store = VectorStore(engine._store.db_path, config=engine._config)
    try:
        store.register_profile("model-a", "ollama", 2)
        store.register_profile("model-a", "ollama", 2, task="chunk")
    finally:
        store.close()
    report = command_module.handle_lcm_command("embed backfill --corpus both --apply", engine)
    assert "refused" not in report, report


def call(tool: Any, engine: LCMEngine, **args: Any) -> dict:
    payload = json.loads(tool({"query": "zebra", "limit": 20, **args}, engine=engine))
    assert "error" not in payload, payload
    return payload


def sessions(payload: dict) -> set[str]:
    return {hit["session_id"] for hit in payload["results" if "results" in payload else "hits"]}


def test_full_text_search_finds_child_rows(main) -> None:
    assert {row["session_id"] for row in main._store.search("zebra")} == CHILDREN
    assert sessions(call(lcm_tools.lcm_grep, main, session_scope="all")) == CHILDREN


def test_like_fallback_finds_child_rows(main) -> None:
    # Too short for the FTS tokenizer's CJK path, so this one scans with LIKE.
    main._store.append("old-child", {"role": "assistant", "content": "\u6591\u9a6c"}, source="subagent")
    assert {row["session_id"] for row in main._store.search("\u6591\u9a6c")} == {"old-child"}


@pytest.mark.parametrize("child", sorted(CHILDREN))
def test_session_scope_and_load_reach_a_child(main, child) -> None:
    assert sessions(call(lcm_tools.lcm_grep, main, session_scope="session", session_id=child)) == {child}
    loaded = json.loads(lcm_tools.lcm_load_session({"session_id": child}, engine=main))
    assert any("zebra finding" in row["content"] for row in loaded["messages"])


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
@pytest.mark.parametrize("scope", [{"session_scope": "all"}, {"session_scope": "session", "session_id": "old-child"}])
def test_other_grep_modes_find_child_rows(main, mode, scope) -> None:
    backfill(main)
    expected = {scope["session_id"]} if "session_id" in scope else CHILDREN
    assert sessions(call(lcm_tools.lcm_grep, main, mode=mode, **scope)) == expected


def test_recall_finds_child_summaries_and_chunks(main) -> None:
    backfill(main)
    summaries = call(lcm_tools.lcm_recall, main, include="summaries")["hits"]
    assert {hit["session_id"] for hit in summaries if hit["kind"] == "summary"} == CHILDREN
    verbatim = call(lcm_tools.lcm_recall, main, include="verbatim")["hits"]
    for arm in ("fts", "chunk"):
        assert {hit["session_id"] for hit in verbatim if arm in hit["arms"]} == CHILDREN
    assert sessions(call(lcm_tools.lcm_recall, main)) == CHILDREN


def test_recall_without_embeddings_finds_child_rows(main) -> None:
    main._config.embeddings_enabled = False
    assert sessions(call(lcm_tools.lcm_recall, main)) == CHILDREN


def test_backfill_embeds_every_child_leaf_and_chunk(main) -> None:
    backfill(main)
    conn = main._store._conn
    leaves = {str(r[0]) for r in conn.execute("SELECT node_id FROM summary_nodes WHERE depth = 0")}
    embedded = {r[0] for r in conn.execute("SELECT embedded_id FROM lcm_embedding_meta")}
    assert leaves and embedded == leaves
    chunked = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT m.session_id FROM lcm_chunk_meta c JOIN messages m ON m.store_id = c.store_id"
        )
    }
    assert chunked >= CHILDREN


def test_child_compaction_runs_the_same_extraction_as_a_main_session(main, monkeypatch) -> None:
    child = AgentFrame(main, "third-child", "main")
    child.engine._config.extraction_enabled = True
    child.engine._config.assertion_extraction_enabled = True
    notes, assertions = Mock(), Mock()
    monkeypatch.setattr(child.engine, "_run_pre_compaction_extraction", notes)
    monkeypatch.setattr(child.engine, "_schedule_pre_compaction_assertions", assertions)
    try:
        child.compress(transcript("third"))
        assert notes.called and assertions.called
    finally:
        child.engine.shutdown()
