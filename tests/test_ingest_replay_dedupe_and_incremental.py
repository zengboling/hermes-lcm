"""Regression tests for ingest gaps.

1. Restart reconciliation that cannot prove where a replay ends falls back to
   re-persisting the whole incoming list ("persisted ambiguous delta"). One
   re-rendered row (a multimodal user turn replayed as flattened text, a
   whitespace drift) used to be enough to duplicate every durable row of the
   session, and the duplicated tail then defeated every later reconciliation.
2. A turn's rows reached the store only after its tool loop completed, so a
   Kanban task killed mid-turn left nothing in LCM.
"""

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


def _engine(db_path, session="dup-session", conversation="dup-conversation"):
    engine = LCMEngine(config=LCMConfig(database_path=str(db_path)))
    engine.on_session_start(session, platform="desktop", conversation_id=conversation, context_length=200_000)
    return engine


def _restart(engine, db_path, session="dup-session", conversation="dup-conversation"):
    engine.shutdown()
    return _engine(db_path, session, conversation)


def _transcript(turns, *, image_turn=None):
    messages = [{"role": "system", "content": "You are concise."}]
    for i in range(turns):
        if image_turn is not None and i == image_turn:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"look at this screenshot {i}"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 64}},
                ],
            })
        else:
            messages.append({"role": "user", "content": f"question {i}"})
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{i}", "type": "function",
                            "function": {"name": "terminal", "arguments": f'{{"command": "echo {i}"}}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"output {i}"})
        messages.append({"role": "assistant", "content": f"answer {i}"})
    return messages


def _rows(engine, session="dup-session"):
    return engine._store.get_session_messages(session, limit=100_000)


def _flatten_image_turn(messages, idx):
    """What the gateway rebuilds from state.db for a multimodal user turn."""
    replay = [dict(m) for m in messages]
    parts = replay[idx]["content"]
    replay[idx]["content"] = parts[0]["text"] + "\n\n[Image attached at: /tmp/shot.png]"
    return replay


class TestAmbiguousReplayDedupe:
    def test_rebind_after_rerendered_image_turn_appends_only_new_rows(self, tmp_path):
        db = tmp_path / "lcm.db"
        original = _transcript(30, image_turn=10)
        engine = _engine(db)
        engine._ingest_messages(original)
        durable = len(_rows(engine))
        assert durable == len(original)

        engine = _restart(engine, db)
        image_idx = 1 + 10 * 4
        replay = _flatten_image_turn(original, image_idx)
        replay += [{"role": "user", "content": "brand new question"}]
        engine.ingest(replay)

        rows = _rows(engine)
        reconciliation = engine._last_ingest_reconciliation
        assert reconciliation["reason"] == "persisted ambiguous delta"  # the precondition being guarded
        # Only rows the store does not hold in any rendering are written: the
        # re-rendered image turn (its flattened text really differs) and the new
        # question. Every other durable row is recognised and skipped.
        assert len(rows) == durable + 2
        assert [r["content"] for r in rows[-2:]] == [replay[image_idx]["content"], "brand new question"]
        assert reconciliation["replay_dedupe_skipped"] == len(original) - 1
        engine.shutdown()

    def test_duplicated_tail_converges_instead_of_compounding(self, tmp_path):
        db = tmp_path / "lcm.db"
        original = _transcript(20, image_turn=5)
        engine = _engine(db)
        engine._ingest_messages(original)
        image_idx = 1 + 5 * 4
        replay = _flatten_image_turn(original, image_idx)
        for turn in range(5):
            engine = _restart(engine, db)
            replay = replay + [{"role": "user", "content": f"follow-up {turn}"},
                               {"role": "assistant", "content": f"follow-up answer {turn}"}]
            engine.ingest(replay)
        # one flattened copy of the image turn, once, plus the ten new rows
        assert len(_rows(engine)) == len(original) + 1 + 10
        engine.shutdown()

    def test_whitespace_drift_is_not_rewritten(self, tmp_path):
        db = tmp_path / "lcm.db"
        original = _transcript(25)
        engine = _engine(db)
        engine._ingest_messages(original)
        engine = _restart(engine, db)
        replay = [dict(m) for m in original]
        replay[7]["content"] = replay[7]["content"] + "   \n"
        replay.append({"role": "user", "content": "next"})
        engine.ingest(replay)
        assert len(_rows(engine)) == len(original) + 1
        engine.shutdown()

    def test_repeated_identical_message_beyond_stored_count_is_kept(self, tmp_path):
        db = tmp_path / "lcm.db"
        original = _transcript(20, image_turn=3) + [{"role": "user", "content": "continue"},
                                                   {"role": "assistant", "content": "ok"}]
        engine = _engine(db)
        engine._ingest_messages(original)
        engine = _restart(engine, db)
        replay = _flatten_image_turn(original, 1 + 3 * 4)
        # "continue" is stored once; the replay now carries it three times.
        replay += [{"role": "user", "content": "continue"}, {"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "continue"}]
        engine.ingest(replay)
        contents = [r["content"] for r in _rows(engine)]
        assert contents.count("continue") == 3
        assert contents.count("ok") == 2
        assert len(contents) == len(original) + 1 + 3  # +1: the flattened image turn
        engine.shutdown()

    def test_new_row_differing_only_by_tool_call_id_is_kept(self, tmp_path):
        db = tmp_path / "lcm.db"
        original = _transcript(20, image_turn=2)
        engine = _engine(db)
        engine._ingest_messages(original)
        engine = _restart(engine, db)
        replay = _flatten_image_turn(original, 1 + 2 * 4)
        replay += [{"role": "tool", "tool_call_id": "call_new", "content": "output 1"}]
        engine.ingest(replay)
        rows = _rows(engine)
        assert len(rows) == len(original) + 1 + 1  # flattened image turn + the new tool row
        assert rows[-1]["tool_call_id"] == "call_new"
        engine.shutdown()

    def test_short_standalone_delta_still_persists(self, tmp_path):
        """A one-message delta after restart is preserved (lossless-first contract)."""
        db = tmp_path / "lcm.db"
        original = _transcript(20)
        engine = _engine(db)
        engine._ingest_messages(original)
        engine = _restart(engine, db)
        engine._ingest_messages([{"role": "user", "content": "legitimate standalone delta"}])
        rows = _rows(engine)
        assert len(rows) == len(original) + 1
        assert rows[-1]["content"] == "legitimate standalone delta"
        engine.shutdown()

    def test_dedupe_store_read_failure_falls_back_to_full_persist(self, tmp_path, monkeypatch):
        db = tmp_path / "lcm.db"
        original = _transcript(20, image_turn=4)
        engine = _engine(db)
        engine._ingest_messages(original)
        engine = _restart(engine, db)

        def boom():
            raise RuntimeError("store unavailable")

        monkeypatch.setattr(engine, "_stored_replay_dedupe_counts", boom)
        replay = _flatten_image_turn(original, 1 + 4 * 4)
        engine.ingest(replay)
        assert len(_rows(engine)) == 2 * len(original)  # nothing is lost when dedupe cannot run
        engine.shutdown()

    def test_dedupe_is_scoped_to_the_session(self, tmp_path):
        db = tmp_path / "lcm.db"
        other = _engine(db, session="other-session", conversation="other-conversation")
        shared = _transcript(20, image_turn=1)
        other._ingest_messages(shared)
        other.shutdown()

        engine = _engine(db)
        engine._ingest_messages([{"role": "system", "content": "different"},
                                 {"role": "user", "content": "unrelated"}])
        engine = _restart(engine, db)
        engine.ingest(shared)
        rows = _rows(engine)
        assert len(rows) == 2 + len(shared)
        engine.shutdown()
