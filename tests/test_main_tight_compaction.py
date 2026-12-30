"""A main session whose size sits in the fresh tail must still shrink.

The fresh tail is counted in messages, so a few very large tool results could
fill the window while the normal pass reported "no eligible raw backlog
outside fresh tail" until the host reset the session.
"""
from __future__ import annotations

import copy
import json

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

SID = "main-session"
WINDOW = 100_000
THRESHOLD = 85_000
OVERHEAD = 10_000  # system prompt and tool schemas, which are not in the list


def body(tag: str, words: int) -> str:
    return f"START-{tag} " + "alpha beta gamma delta " * (words // 4) + f"END-{tag}"


def group(tag: str, *sizes: int, **extra) -> list[dict]:
    ids = [f"call-{tag}-{i}" for i in range(len(sizes))]
    calls = [
        {"id": i, "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": i})}}
        for i in ids
    ]
    return [
        {"role": "assistant", "content": "", "tool_calls": calls, **extra},
        *(
            {"role": "tool", "tool_call_id": i, "content": body(i, size)}
            for i, size in zip(ids, sizes)
        ),
    ]


def user(text: str, uid: str) -> dict:
    return {"role": "user", "content": text, "message_uid": uid}


def big_session(newest: int = 5_000) -> list[dict]:
    return [user("Find the broken disk.", "u1"), *group("a", 30_000), *group("b", 30_000), *group("c", 20_000), *group("new", newest)]


def pressure(messages: list[dict]) -> int:
    return count_messages_tokens(messages) + OVERHEAD


@pytest.fixture
def summaries(monkeypatch) -> list[str]:
    texts: list[str] = []

    def summarize(*_args, **kwargs):
        texts.append(kwargs["text"])
        return f"SUMMARY {len(texts)}", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return texts


@pytest.fixture
def make(tmp_path, summaries):
    made: list[LCMEngine] = []

    def build(name: str = "a", sid: str = SID, **config) -> LCMEngine:
        settings = {"fresh_tail_count": 32, "leaf_chunk_tokens": 20_000, "context_threshold": 0.85, **config}
        engine = LCMEngine(
            config=LCMConfig(database_path=str(tmp_path / f"{name}.db"), **settings),
            hermes_home=str(tmp_path / name),
        )
        engine.on_session_start(sid, platform="slack", context_length=WINDOW)
        made.append(engine)
        return engine

    yield build
    for engine in made:
        engine.shutdown()


@pytest.fixture
def engine(make) -> LCMEngine:
    return make()


def assert_paired(messages: list[dict]) -> None:
    open_ids: set[str] = set()
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in open_ids
            open_ids.discard(message["tool_call_id"])
            continue
        assert not open_ids
        open_ids = {call["id"] for call in message.get("tool_calls") or []}
    assert not open_ids


def assert_alternates(messages: list[dict]) -> None:
    roles = [m["role"] for m in messages if m["role"] != "tool"]
    assert roles[0] in {"user", "system"}
    for before, after in zip(messages, messages[1:]):
        assert (before["role"], after["role"]) not in {("user", "user"), ("assistant", "assistant")}


def stored(engine: LCMEngine, sid: str = SID) -> list[dict]:
    return engine._store.get_session_messages(sid, limit=1_000)


def test_session_inside_the_fresh_tail_shrinks_below_the_threshold(engine, summaries) -> None:
    messages = big_session()
    before = copy.deepcopy(messages)
    result = engine.compress(messages, current_tokens=pressure(messages))

    assert pressure(result) < THRESHOLD
    assert engine._last_compression_status == "compacted"
    assert engine.compression_count == 1
    assert result[-2:] == before[-2:], "the newest tool group stays verbatim"
    assert before[0] in result, "the user row keeps its text and message_uid"
    assert_paired(result)
    assert_alternates(result)
    assert messages == before, "the caller's list is not edited"

    # Every other row went to the summary, and its full text is in the store.
    kept = {m.get("tool_call_id") for m in result}
    rows = {row["tool_call_id"]: row for row in stored(engine) if row["role"] == "tool"}
    for message in before:
        if message["role"] == "tool":
            assert rows[message["tool_call_id"]]["content"] == message["content"]
            assert message["tool_call_id"] in kept or message["tool_call_id"] in summaries[0]
    node, = engine._dag.get_session_nodes(SID)
    assert node.source_ids == [row["store_id"] for row in stored(engine)][:-2]


def test_expand_returns_the_original_of_a_summarized_result(engine) -> None:
    messages = big_session()
    engine.compress(messages, current_tokens=pressure(messages))
    row = next(r for r in stored(engine) if r.get("tool_call_id") == "call-a-0")
    reply = json.loads(engine.handle_tool_call("lcm_expand", {"store_id": row["store_id"], "max_tokens": 500}))
    assert "START-call-a-0" in json.dumps(reply)


def test_preflight_asks_for_a_pass_that_can_help(engine) -> None:
    messages = big_session(newest=20_000)
    assert count_messages_tokens(messages) >= THRESHOLD
    assert engine.should_compress_preflight(messages)
    assert count_messages_tokens(engine.compress(messages)) < THRESHOLD


def test_preflight_stays_quiet_when_only_the_newest_group_is_large(engine, summaries) -> None:
    messages = [user("Read it.", "u1"), *group("only", 90_000)]
    assert not engine.should_compress_preflight(messages)
    assert summaries == []


@pytest.mark.parametrize("trigger", ["pre_api", "post_tool", "turn_start_threshold", "gateway_hygiene"])
def test_every_host_trigger_shrinks(engine, trigger) -> None:
    messages = big_session()
    if trigger in {"turn_start_threshold", "gateway_hygiene"}:
        messages += [{"role": "assistant", "content": "The disk is sdb."}]
    if trigger == "turn_start_threshold":
        messages += [user("Replace it.", "u2")]
    engine._compression_telemetry_seed = {"trigger_source": trigger}
    assert engine.should_compress(pressure(messages))
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert_paired(result)
    assert_alternates(result)
    if trigger == "turn_start_threshold":
        assert result[-1] == messages[-1]
        # The old request may stay with its own tool group, but only ahead of its answer.
        uids = [m.get("message_uid") for m in result]
        assert "u1" not in uids or uids.index("u1") < result.index(messages[-2])


def test_steers_of_the_running_turn_stay_verbatim(engine) -> None:
    messages = [user("First.", "u1"), *group("a", 40_000), user("Also check sdc.", "u2"), *group("b", 40_000), *group("new", 2_000)]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert [m["message_uid"] for m in result if m.get("message_uid")] == ["u1", "u2"]
    assert_paired(result)


def test_parallel_results_stay_together(engine) -> None:
    messages = [user("Go.", "u1"), *group("a", 40_000, 30_000), *group("new", 3_000, 3_000, 3_000)]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert result[-4:] == messages[-4:]
    assert_paired(result)


def test_multimodal_and_reasoning_rows_survive(engine) -> None:
    parts = [{"type": "text", "text": "What is on it?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    messages = [
        {"role": "user", "content": parts, "message_uid": "u1"},
        *group("a", 40_000, reasoning_content="old thought"),
        *group("b", 40_000, reasoning_content="old thought"),
        *group("new", 2_000, reasoning_content="newest thought"),
    ]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert any(m.get("content") == parts and m.get("message_uid") == "u1" for m in result)
    assert result[-2]["reasoning_content"] == "newest thought"


def test_group_larger_than_the_window_leaves_an_excerpt_and_a_pointer(engine) -> None:
    messages = [user("Go.", "u1"), *group("a", 10_000), *group("huge", 120_000, 1_000)]
    original = messages[-2]["content"]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert_paired(result)
    row = result[-2]
    assert "START-call-huge-0" in row["content"] and "END-call-huge-0" in row["content"]
    assert result[-1] == messages[-1], "a small result next to it is not touched"
    saved = next(r for r in stored(engine) if r.get("tool_call_id") == "call-huge-0")
    assert saved["content"] == original
    assert f"lcm_expand(store_id={saved['store_id']})" in row["content"]


def test_group_between_threshold_and_window_stays_verbatim(engine) -> None:
    messages = [user("Go.", "u1"), *group("a", 8_000), *group("large", 78_000)]
    assert THRESHOLD <= pressure(messages[:1] + messages[3:]) < WINDOW
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert result[-1] == messages[-1]
    assert pressure(result) < pressure(messages)


def test_answered_large_group_does_not_block_the_next_turn(engine) -> None:
    messages = [user("Go.", "u1"), *group("huge", 88_000), {"role": "assistant", "content": "Done."}, user("Next.", "u2")]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert result[-1] == messages[-1]


def test_repeated_triggers_do_not_buy_summaries_without_effect(engine, summaries) -> None:
    messages = [user("Go.", "u1"), *group("a", 8_000), *group("large", 78_000)]
    messages = engine.compress(messages, current_tokens=pressure(messages))
    spent = len(summaries)
    for _ in range(4):
        again = engine.compress(messages, current_tokens=pressure(messages))
        assert again == messages
        assert engine._last_compression_status == "noop"
    assert len(summaries) == spent


def test_failed_summary_keeps_the_context_and_a_later_pass_recovers(engine, monkeypatch) -> None:
    working = engine_module.summarize_with_escalation

    def broken(*_args, **_kwargs):
        raise TimeoutError("summary timed out")

    monkeypatch.setattr(engine_module, "summarize_with_escalation", broken)
    messages = big_session()
    assert engine.compress(messages, current_tokens=pressure(messages)) == messages
    assert engine._last_compression_status == "noop"
    assert engine._dag.get_session_nodes(SID) == []

    monkeypatch.setattr(engine_module, "summarize_with_escalation", working)
    messages += group("later", 100)
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    ids = [row["tool_call_id"] for row in stored(engine) if row["role"] == "tool"]
    assert sorted(ids) == sorted(m["tool_call_id"] for m in messages if m["role"] == "tool")


def test_storage_failure_never_drops_rows(engine, summaries, monkeypatch) -> None:
    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(engine._store, "_append_protected_batch", broken)
    messages = big_session()
    before = copy.deepcopy(messages)
    with pytest.raises(OSError):
        engine.compress(messages, current_tokens=pressure(messages))
    assert messages == before and summaries == []


def test_node_write_failure_keeps_the_context(engine, monkeypatch) -> None:
    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(engine._dag, "add_node", broken)
    messages = big_session()
    assert engine.compress(messages, current_tokens=pressure(messages)) == messages


@pytest.mark.parametrize("rotate", [True, False])
def test_long_run_stores_every_row_once_and_nodes_follow_the_session(engine, summaries, rotate) -> None:
    sid, live, sent, passes = SID, [user("Go.", "u1")], ["Go."], 0
    sids = [sid]
    for step in range(12):
        new = group(f"s{step}", 15_000)
        live += new
        sent.append(new[1]["content"])
        engine.ingest(live)
        if not engine.should_compress(pressure(live)):
            continue
        result = engine.compress(copy.deepcopy(live), current_tokens=pressure(live))
        assert result != live
        assert pressure(result) < THRESHOLD
        assert "u1" in {m.get("message_uid") for m in result}
        assert_paired(result)
        assert_alternates(result)
        passes += 1
        old, sid = sid, f"{SID}-{passes}" if rotate else sid
        engine.on_session_end(old, live)
        engine.on_session_start(sid, platform="slack", boundary_reason="compression", old_session_id=old, context_length=WINDOW)
        sids.append(sid)
        live = result
    assert passes >= 2
    assert len(engine._dag.get_session_nodes(sid)) >= passes
    texts = [r["content"] for s in dict.fromkeys(sids) for r in stored(engine, s) if r["role"] != "assistant"]
    assert [t for t in texts if t in sent and t != "Go."] == sent[1:]
    assert not any("[LCM: the next assistant message" in t or "SUMMARY" in t for t in texts)


@pytest.mark.parametrize("edit", ["none", "reply put back", "steer merged"])
def test_rows_after_a_host_edit_are_stored_once(engine, edit) -> None:
    messages = [user("Old.", "u0"), {"role": "assistant", "content": "Old answer."}, *big_session()]
    live = engine.compress(messages, current_tokens=pressure(messages))
    at = next(i for i, m in enumerate(live) if m.get("message_uid") == "u1")
    if edit == "reply put back" and messages[1] not in live:
        live.insert(at, messages[1])
    if edit == "steer merged":
        live[at] = {**live[at], "content": live[at]["content"] + "\n\nextra"}
    engine.on_session_start(SID, platform="slack", boundary_reason="compression", old_session_id=SID, context_length=WINDOW)
    live += group("after", 10)
    engine.ingest(live)
    ids = [row["tool_call_id"] for row in stored(engine) if row["role"] == "tool"]
    assert ids == ["call-a-0", "call-b-0", "call-c-0", "call-new-0", "call-after-0"]


def test_a_user_row_merged_into_the_old_summary_is_kept(engine) -> None:
    first = engine.compress(big_session(), current_tokens=pressure(big_session()))
    summary = next(m for m in first if "SUMMARY" in str(m["content"]))
    merged = {"role": "user", "content": summary["content"] + "\n\nCheck sdd.", "message_uid": "u9"}
    messages = [merged, *group("d", 40_000), *group("e", 40_000), *group("f", 1_000)]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert any(m.get("message_uid") == "u9" and m["content"] == "Check sdd." for m in result)


@pytest.mark.parametrize("sweep", [False, True])
def test_a_session_the_normal_pass_can_shrink_is_unchanged(make, monkeypatch, sweep) -> None:
    messages = [user("Go.", "u1")]
    for i in range(30):
        messages += group(f"g{i}", 3_000)
    messages += [{"role": "assistant", "content": "Done."}, user("Next.", "u2")]
    current = make("new", threshold_full_sweep_enabled=sweep)
    plain = make("plain", threshold_full_sweep_enabled=sweep)
    monkeypatch.setattr(plain, "_compress_main", plain._compress_impl, raising=False)
    monkeypatch.setattr(current, "_run_tight_pass", lambda *a: pytest.fail("tight pass ran"), raising=False)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda *a, **k: ("SAME", 1))
    results = [e.compress(copy.deepcopy(messages), current_tokens=pressure(messages)) for e in (current, plain)]
    assert json.dumps(results[0]) == json.dumps(results[1])
    assert len(results[0]) < len(messages)


def test_below_the_threshold_nothing_happens(engine, summaries) -> None:
    messages = [user("Go.", "u1"), *group("a", 30_000), *group("b", 30_000)]
    assert pressure(messages) < THRESHOLD
    assert engine.compress(messages, current_tokens=pressure(messages)) == messages
    assert summaries == []


@pytest.mark.parametrize("flag", ["_session_ignored", "_session_stateless"])
def test_ignored_and_stateless_sessions_keep_their_own_path(engine, monkeypatch, flag) -> None:
    monkeypatch.setattr(engine, "_run_tight_pass", lambda *a: pytest.fail("tight pass ran"), raising=False)
    setattr(engine, flag, True)
    messages = big_session()
    engine.compress(messages, current_tokens=pressure(messages))
    assert engine._dag.get_session_nodes(SID) == []
    assert stored(engine) == []


def test_ignored_rows_stay_out_of_store_and_summary(make, summaries) -> None:
    engine = make(ignore_message_patterns=["^noise"])
    messages = [user("Go.", "u1"), *group("a", 60_000), user("noise 1", "n1"), *group("b", 25_000), *group("new", 100)]
    result = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(result) < THRESHOLD
    assert_paired(result)
    left = sum("message ignored" in str(m["content"]) for m in result)
    assert sum(engine._load_generated_ignored_placeholder_hash_counts().values()) == left
    assert not any("noise" in str(text) for text in [*summaries, *(row["content"] for row in stored(engine))])


def image_group(tag: str, chars: int) -> list[dict]:
    call, _ = group(tag, 10)
    url = "data:image/png;base64," + "iVBORw0KGgoAAAANSUhEUg" * (chars // 22)
    parts = [{"type": "text", "text": f"image {tag}"}, {"type": "image_url", "image_url": {"url": url}}]
    return [call, {"role": "tool", "tool_call_id": f"call-{tag}-0", "content": parts}]


def test_image_bytes_do_not_make_a_small_session_look_full(engine, summaries) -> None:
    messages = [user("Look.", "u1"), *group("a", 8_000), *image_group("img", 400_000), *group("new", 100)]
    assert count_messages_tokens(messages) > THRESHOLD
    assert not engine.should_compress_preflight(messages)
    assert engine.compress(messages, current_tokens=30_000) == messages
    assert summaries == []


def test_old_text_is_summarized_although_an_image_looks_larger(engine) -> None:
    text = [*group("a", 30_000), *group("b", 30_000), *group("c", 20_000)]
    messages = [user("Look.", "u1"), *image_group("img", 400_000), *text, *group("new", 5_000)]
    real = count_messages_tokens([messages[0], *text, *messages[-2:]]) + OVERHEAD + 1_500
    result = engine.compress(messages, current_tokens=real)
    assert engine._last_compression_status == "compacted"
    assert result[-2:] == messages[-2:]
    assert not any(m.get("tool_call_id") in {"call-a-0", "call-b-0", "call-c-0"} for m in result)


def test_newest_images_are_kept_when_the_request_fits(engine) -> None:
    images = [*image_group("img", 400_000)]
    text = [*group("a", 40_000), *group("b", 40_000)]
    messages = [user("Look.", "u1"), *text, *images]
    result = engine.compress(messages, current_tokens=count_messages_tokens(text) + OVERHEAD + 1_600)
    assert result[-2:] == images
    assert len(result) < len(messages)


def test_image_bytes_do_not_shorten_more_results_than_needed(engine) -> None:
    call, _ = group("mix", 10)
    calls = [{**call["tool_calls"][0], "id": f"call-{n}"} for n in ("big", "small", "img")]
    big = {"role": "tool", "tool_call_id": "call-big", "content": group("big", 150_000)[1]["content"]}
    small = {"role": "tool", "tool_call_id": "call-small", "content": group("small", 5_000)[1]["content"]}
    image = {**image_group("img", 800_000)[1], "tool_call_id": "call-img"}
    messages = [user("Look.", "u1"), {**call, "tool_calls": calls}, big, small, image]
    size = count_messages_tokens(messages[:4]) + OVERHEAD + 1_500
    result = engine.compress(messages, current_tokens=size)
    assert result[-3]["content"] != big["content"] and "lcm_expand(store_id=" in result[-3]["content"]
    assert result[-2:] == [small, image]


# -- a new engine on a tightened session ------------------------------------


def reopen(make, live: list[dict]) -> tuple[LCMEngine, list[dict]]:
    """A gateway restart or agent-cache eviction: new engine, history read back as JSON."""
    return make(), json.loads(json.dumps(live))


def counts(engine: LCMEngine) -> dict:
    rows = stored(engine)
    return {
        "tools": [r["tool_call_id"] for r in rows if r["role"] == "tool"],
        "users": [r["content"] for r in rows if r["role"] == "user"],
        "total": len(rows),
    }


def tighten(engine: LCMEngine, messages: list[dict]) -> list[dict]:
    live = engine.compress(messages, current_tokens=pressure(messages))
    assert pressure(live) < pressure(messages)
    engine.on_session_start(SID, platform="slack", boundary_reason="compression", old_session_id=SID, context_length=WINDOW)
    return live


def test_new_engine_does_not_store_the_kept_rows_again(make) -> None:
    messages = big_session()
    live = tighten(make(), messages)
    engine, live = reopen(make, live)
    live += [{"role": "assistant", "content": "Done."}, user("Next.", "u2")]
    engine.ingest(live)
    assert counts(engine)["total"] == len(messages) + 2
    assert counts(engine)["users"] == ["Find the broken disk.", "Next."]


def test_many_new_engines_store_every_row_once(make) -> None:
    live, sent = [], 0
    for turn in range(8):
        engine, live = reopen(make, live)
        new = [user(f"Task {turn}.", f"u{turn}"), *group(f"t{turn}", 42_000)]
        live += new
        if engine.should_compress(pressure(live)):
            live = tighten(engine, live)
        else:
            engine.ingest(live)
        live.append({"role": "assistant", "content": f"Answer {turn}."})
        engine.ingest(live)
        sent += len(new) + 1
    assert counts(engine)["total"] == sent
    assert counts(engine)["tools"] == [f"call-t{turn}-0" for turn in range(8)]


@pytest.mark.parametrize("text", ["continue", "Find the broken disk."])
def test_a_message_the_user_sends_again_is_stored_again(make, text) -> None:
    messages = [user("continue", "u0"), {"role": "assistant", "content": "Ok."}, *big_session()]
    live = tighten(make(), messages)
    for n in range(3):
        engine, live = reopen(make, live)
        live += [{"role": "assistant", "content": "Ok."}, user(text, f"again{n}")]
        engine.ingest(live)
    assert counts(engine)["total"] == len(messages) + 6
    assert counts(engine)["users"].count(text) == 4


def test_new_engine_knows_parallel_results_and_images(make) -> None:
    parts = [{"type": "text", "text": "See picture."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * 3_000}}]
    newest = group("new", 2_000, 3_000, 1_000)
    newest[-1]["content"] = [{"type": "text", "text": "shot"}, parts[1]]
    messages = [{"role": "user", "content": parts, "message_uid": "u1"}, *group("a", 45_000), *group("b", 45_000), *newest]
    live = tighten(make(), messages)
    engine, live = reopen(make, live)
    live += [{"role": "assistant", "content": "Done."}]
    engine.ingest(live)
    assert counts(engine)["total"] == len(messages) + 1
    assert counts(engine)["tools"] == ["call-a-0", "call-b-0", "call-new-0", "call-new-1", "call-new-2"]


def test_new_engine_knows_a_shortened_result(make) -> None:
    messages = [user("Go.", "u1"), *group("huge", 120_000)]  # shortened, nothing to summarize
    live = tighten(make(), messages)
    engine, live = reopen(make, live)
    engine.ingest([*live, {"role": "assistant", "content": "Done."}])
    assert counts(engine)["total"] == len(messages) + 1
    assert counts(engine)["tools"] == ["call-huge-0"]


def test_a_failed_write_after_reopening_is_made_up_once(make, monkeypatch) -> None:
    messages = big_session()
    live = tighten(make(), messages)
    engine, live = reopen(make, live)
    live += [{"role": "assistant", "content": "Done."}, user("Next.", "u2")]

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(engine._store, "_append_protected_batch", broken)
        try:
            engine.ingest(live)
        except OSError:
            pass
    for _ in range(2):
        engine.ingest(live)
    engine, live = reopen(make, live)
    engine.ingest(live)
    assert counts(engine)["total"] == len(messages) + 2


def test_only_the_new_part_of_a_merged_user_row_is_stored(make) -> None:
    messages = [user("Go.", "u1"), *group("a", 45_000), *group("b", 45_000), {"role": "assistant", "content": "Done."}, user("Two\n\nparts.", "u2")]
    live = tighten(make(), messages)
    engine, live = reopen(make, live)
    live[-1] = {**live[-1], "content": live[-1]["content"] + "\n\nMore.", "_absorbed_message_uids": ["u3"]}
    engine.ingest(live)
    assert counts(engine)["users"] == ["Go.", "Two\n\nparts.", "More."]


def test_new_engine_after_a_session_id_change(make) -> None:
    messages = big_session()
    first = make()
    live = first.compress(messages, current_tokens=pressure(messages))
    first.on_session_start("next-id", platform="slack", boundary_reason="compression", old_session_id=SID, context_length=WINDOW)
    engine = make(sid="next-id")
    engine.ingest([*json.loads(json.dumps(live)), {"role": "assistant", "content": "Done."}])
    assert len(stored(engine)) == len(messages)
    assert [r["content"] for r in stored(engine, "next-id")] == ["Done."]


def test_a_list_without_the_header_keeps_the_short_batch_rule(make) -> None:
    rows = [user("Hi.", "u1"), {"role": "assistant", "content": "Hello."}, user("Bye.", "u2"), {"role": "assistant", "content": "Bye."}]
    make().ingest(rows)
    engine = make()
    engine.ingest(rows[2:])
    assert counts(engine)["total"] == 6


def test_new_engine_on_a_tightened_list_without_a_user_row(make) -> None:
    messages = big_session()[1:]
    live = tighten(make(), messages)
    assert [m["role"] for m in live] == ["user", "assistant", "tool"]
    engine, live = reopen(make, live)
    engine.ingest([*live, {"role": "assistant", "content": "Done."}])
    assert counts(engine)["total"] == len(messages) + 1


@pytest.mark.parametrize("new_engine", [False, True])
def test_the_node_lists_the_original_of_a_shortened_result(make, new_engine) -> None:
    messages = [user("Go.", "u1"), *group("huge", 60_000, 60_000, 500)]
    engine = make()
    live = tighten(engine, messages)
    if new_engine:
        engine, live = reopen(make, live)
    live = tighten(engine, [*live, *group("next", 60_000)])
    rows = {r["tool_call_id"]: r for r in stored(engine) if r["role"] == "tool"}
    [node] = engine._dag.get_session_nodes(SID)
    wanted = [rows[f"call-huge-{i}"] for i in range(3)]
    assert {r["store_id"] for r in wanted} <= set(node.source_ids)
    index = node.source_ids.index(wanted[0]["store_id"])
    reply = json.loads(engine.handle_tool_call("lcm_expand", {"node_id": node.node_id, "source_offset": index, "source_limit": 1}))
    assert "START-call-huge-0" in json.dumps(reply)


# -- requests the user has made and nobody has answered ---------------------


def merge_users(messages: list[dict]) -> list[dict]:
    """What the host does before a call: adjacent user rows become one."""
    merged: list[dict] = []
    for row in messages:
        if merged and row["role"] == merged[-1]["role"] == "user" and merged[-1].get("message_uid") and row.get("message_uid"):
            merged[-1] = {
                **merged[-1],
                "content": merged[-1]["content"] + "\n\n" + row["content"],
                "_merged_turn_prefix": merged[-1]["content"],
                "_absorbed_message_uids": [*merged[-1].get("_absorbed_message_uids", []), row["message_uid"]],
            }
        else:
            merged.append(dict(row))
    return merged


def stopped_turn(note: bool) -> list[dict]:
    notes = [{"role": "assistant", "content": "Operation interrupted: waiting for model response (3s)."}]
    return [user("Fix disk sdb, keep sda.", "u1"), *group("a", 10_000), *group("huge", 80_000), *(notes if note else []), user("continue", "u2")]


@pytest.mark.parametrize("note", [False, True])
def test_the_request_of_a_stopped_turn_stays_verbatim(engine, note) -> None:
    messages = stopped_turn(note)
    live = tighten(engine, messages)
    assert pressure(live) < THRESHOLD
    assert [m["content"] for m in live if m["role"] == "user"][1:] == ["Fix disk sdb, keep sda.", "continue"]
    assert live[-1] == messages[-1]


@pytest.mark.parametrize("merge_at", [0, 1])
@pytest.mark.parametrize("new_engine", [False, True])
def test_kept_requests_are_stored_once_after_the_host_merged_them(make, new_engine, merge_at) -> None:
    messages = stopped_turn(False)
    engine = make()
    live = tighten(engine, messages)
    if new_engine:
        engine, live = reopen(make, live)
    steps = [group("s0", 10), group("s1", 10), [{"role": "assistant", "content": "Done."}]]
    for n, step in enumerate(steps):
        if n == merge_at:
            engine.ingest(live)
            live = merge_users(live)
        live += step
        engine.ingest(live)
    assert counts(engine)["tools"] == ["call-a-0", "call-huge-0", "call-s0-0", "call-s1-0"]
    assert counts(engine)["users"] == ["Fix disk sdb, keep sda.", "continue"]
    assert counts(engine)["total"] == len(messages) + 5


def test_newer_requests_win_when_not_all_fit(engine) -> None:
    messages = [user(body("one", 40_000), "u1"), user(body("two", 5_000), "u2"), user("three", "u3"), *group("huge", 60_000), user("continue", "u4")]
    live = tighten(engine, messages)
    assert pressure(live) < THRESHOLD
    assert [m["message_uid"] for m in live if m.get("message_uid")] == ["u2", "u3", "u4"]
    first = next(r for r in stored(engine) if "START-one" in r["content"])
    [node] = engine._dag.get_session_nodes(SID)
    assert first["store_id"] in node.source_ids


@pytest.mark.parametrize("note", ["continue", "NEW NOTE"])
@pytest.mark.parametrize("mode", ["same", "before", "after", "batch", "lock", "partial", "repeat", "no_uid", "locked_growth"])
@pytest.mark.parametrize("same_text", [False, True])
def test_growing_user_anchor(make, monkeypatch, note, mode, same_text):
    import sqlite3

    engine = make()
    source = stopped_turn(False)
    if same_text:
        source[0]["content"] = "continue"
    live = tighten(engine, source)
    if mode == "before":
        engine, live = reopen(make, live)
    engine.ingest(live)
    if mode == "no_uid":
        for row in live:
            row.pop("message_uid", None)
    expected = [source[0]["content"], "continue"]
    assert len(stored(engine)) == 6
    for i in range(3 if mode == "repeat" else 1):
        live.append(user(note, f"u{i + 3}"))
        expected.append(note)
        if mode == "no_uid":
            prefix = "\n\n".join(expected[:-1])
            live[-3:] = [{"role": "user", "content": prefix + "\n\n" + note, "_merged_turn_prefix": prefix}]
        else:
            live = merge_users(live)
        if mode == "locked_growth":
            engine._store._conn.execute("PRAGMA busy_timeout=20")
            lock = sqlite3.connect(engine._store.db_path)
            try:
                lock.execute("BEGIN IMMEDIATE")
                engine.ingest(live)
                assert "locked" in engine._last_ingest_error
                live = merge_users([*live, user("next", "u4")])
                expected[-1] += "\n\nnext"  # replay has no constituent layout
                engine.ingest(live)
                assert "locked" in engine._last_ingest_error
                assert len(stored(engine)) == 6
            finally:
                lock.close()
        if mode == "after":
            engine, live = reopen(make, live)
        if mode not in {"batch", "lock", "partial"}:
            engine.ingest(live)
            assert counts(engine)["users"] == expected
    live.append({"role": "assistant", "content": "Okay"})
    if mode == "lock":
        engine._store._conn.execute("PRAGMA busy_timeout=20")
        lock = sqlite3.connect(engine._store.db_path)
        try:
            lock.execute("BEGIN IMMEDIATE")
            engine.ingest(live)
            assert "locked" in engine._last_ingest_error
        finally:
            lock.close()
    if mode == "partial":
        append = engine._store._append_protected_batch

        def partial(sid, rows, estimates, **kw):
            append(sid, rows[:1], estimates[:1], **kw)
            raise OSError("after first row")

        with monkeypatch.context() as mp:
            mp.setattr(engine._store, "_append_protected_batch", partial)
            engine.ingest(live)
            assert "after first row" in engine._last_ingest_error
    for step in range(3):
        if step == 2:
            engine, live = reopen(make, live)
        engine.ingest(live)
        rows = stored(engine)
        assert len(rows) == len(expected) + 5
        assert [r["content"] for r in rows if r["role"] == "user" or r["content"] == "Okay"] == [*expected, "Okay"]


def test_answered_duplicate_does_not_consume_a_new_instruction(make):
    source = [user("continue", "old"), {"role": "assistant", "content": "Done."}, *stopped_turn(False)]
    source[2]["content"] = "continue"
    live = tighten(make(), source)
    live = merge_users([*live, user("continue", "u3"), user("line one\n\nline two", "u4")])
    for _ in range(2):
        engine, live = reopen(make, live)
        engine.ingest(live)
        assert counts(engine)["users"] == ["continue"] * 3 + ["continue\n\nline one\n\nline two"]


def test_an_answered_request_is_not_put_back(engine) -> None:
    messages = [user("Old task.", "u1"), *group("huge", 88_000), {"role": "assistant", "content": "Done."}, user("continue", "u2")]
    live = tighten(engine, messages)
    assert [m["message_uid"] for m in live if m.get("message_uid")] == ["u2"]

@pytest.mark.parametrize("seed", range(102))
def test_host_merge_preserves_turn(make, monkeypatch, seed):
    import random
    import sqlite3

    repair = pytest.importorskip("session_rules.turns").repair_message_sequence
    rng = random.Random(20261229 + seed)
    samples = ["continue", "continue", "continue\n\nB", "A\n\nB", "C\n\nD", "first\n\n\n\nlast"]
    uid = rng.choice(["yes", "none", "strip"])
    notes = rng.choices(samples, k=rng.randint(1, 4))
    before, after, lock, partial = rng.choices([True, False], k=4)
    source = stopped_turn(False)
    source[0]["content"] = rng.choice(samples)
    source[-1]["content"] = rng.choice(samples)
    if seed < 6:
        source[0]["content"] = source[-1]["content"] = "continue"
        uid = ["yes", "none", "strip"][seed // 2]
        notes = ["continue\n\nB", "C"] if seed < 2 else (["continue"] * 2 if seed % 2 else samples[3:5])
        before = after = partial = False
        lock = seed == 1
    if uid == "none":
        for row in source:
            row.pop("message_uid", None)
    engine = make()
    live = tighten(engine, source)
    engine.ingest(live)
    if uid == "strip":
        for row in live:
            row.pop("message_uid", None)
    if before:
        engine, live = reopen(make, live)
        engine.ingest(live)
    assert [row["content"] for row in live[-2:]] == [source[0]["content"], source[-1]["content"]]
    baseline = [(r["role"], r["content"]) for r in stored(engine)]
    assert len(baseline) == 6
    assert [text for role, text in baseline if role == "user"] == [source[0]["content"], source[-1]["content"]]
    for i, note in enumerate(notes):
        live.append(user(note, f"u{i+3}") if uid == "yes" else {"role": "user", "content": note})
        repair(None, live)
        if lock and not i:
            engine._store._conn.execute("PRAGMA busy_timeout=10")
            db = sqlite3.connect(engine._store.db_path)
            try:
                db.execute("BEGIN IMMEDIATE")
                engine.ingest(live)
                assert "locked" in engine._last_ingest_error
            finally:
                db.close()
    if after:
        engine, live = reopen(make, live)
    live.append({"role": "assistant", "content": "Okay"})
    if partial:
        append = engine._store._append_protected_batch

        def fail(sid, rows, estimates, **kw):
            append(sid, rows[:1], estimates[:1], **kw)
            raise OSError("partial write")

        with monkeypatch.context() as mp:
            mp.setattr(engine._store, "_append_protected_batch", fail)
            engine.ingest(live)
            assert "partial write" in engine._last_ingest_error
    for step in range(3):
        if step == 2:
            engine, live = reopen(make, live)
        engine.ingest(live)
        actual = [(r["role"], r["content"]) for r in stored(engine)]
        assert actual[:6] == baseline
        if not step:
            first = actual[6:]
            assert first[-1:] == [("assistant", "Okay")]
            remaining = notes[:]
            for role, text in first[:-1]:
                assert role == "user"
                while remaining and text != remaining[0]:
                    assert text.startswith(remaining[0] + "\n\n"), (seed, first, notes)
                    text = text[len(remaining.pop(0)) + 2:]
                assert remaining and text == remaining.pop(0)
            assert not remaining, (seed, first, notes)
        assert actual[6:] == first

def test_merge_followed_by_intentional_resend(make):
    source = stopped_turn(False)
    source[0]["content"] = "continue"
    engine = make()
    live = tighten(engine, source)
    engine.ingest(live)
    live = merge_users([*live, user("continue", "u3")])
    live += [{"role": "assistant", "content": "Okay"}, user("continue", "u4")]
    for _ in range(2):
        engine.ingest(live)
        assert [(r["role"], r["content"]) for r in stored(engine)[6:]] == [
            ("user", "continue"), ("assistant", "Okay"), ("user", "continue")
        ]
        engine, live = reopen(make, live)

@pytest.mark.parametrize("layout", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_cross_turn_replay(make, monkeypatch, layout, partial):
    repair = pytest.importorskip("session_rules.turns").repair_message_sequence
    engine = make()
    source = stopped_turn(False)
    source[0]["content"] = "continue"
    live = tighten(engine, source)
    engine.ingest(live)
    expected = []
    for i, notes in enumerate([["C"], ["continue", "continue"], ["A\n\nB", "C"]]):
        for j, text in enumerate(notes):
            live.append(user(text, f"n{i}-{j}"))
            repair(object() if layout else None, live)
        if not layout:
            live[-1]["_merged_turn_prefix"] = "A"
        live.append({"role": "assistant", "content": "Okay"})
        expected.extend(("user", x) for x in (notes if layout else ["\n\n".join(notes)]))
        expected.append(("assistant", "Okay"))
        if partial:
            append = engine._store._append_protected_batch

            def stop(sid, rows, estimates, **kw):
                append(sid, rows[:1], estimates[:1], **kw)
                raise OSError("interrupt")

            with monkeypatch.context() as mp:
                mp.setattr(engine._store, "_append_protected_batch", stop)
                engine.ingest(live)
                assert "interrupt" in engine._last_ingest_error
        for _ in range(3):
            engine.ingest(live)
            assert [(r["role"], r["content"]) for r in stored(engine)[6:]] == expected
            engine, live = reopen(make, live)
            for row in live:
                row.pop("_merged_turn_spans", None)

@pytest.mark.parametrize("mode", ["late", "conflict", "anonymous", "invalid"])
def test_uncertain_identities_do_not_grow(make, mode):
    repair = pytest.importorskip("session_rules.turns").repair_message_sequence
    engine = make()
    source = stopped_turn(False)
    if mode == "late":
        source[-1].pop("message_uid")
    live = tighten(engine, source)
    engine.ingest(live)
    if mode == "late":
        live[-1]["message_uid"] = "late"
    if mode == "conflict":
        live[-2]["content"] = "edited"
    live.append({"role": "user", "content": "A\n\nB"} if mode == "anonymous" else user("A\n\nB", "u3"))
    repair(object(), live)
    if mode != "anonymous":
        live[-1]["_merged_turn_spans"] = [["u1", 1]] if mode == "invalid" else None
    expected = {"late": "continue\n\nA\n\nB", "conflict": live[-1]["content"]}.get(mode, "A\n\nB")
    live.append({"role": "assistant", "content": "Okay"})
    for _ in range(3):
        engine.ingest(live)
        assert [(r["role"], r["content"]) for r in stored(engine)[6:]] == [("user", expected), ("assistant", "Okay")]
        engine, live = reopen(make, live)
        live[-2].pop("_merged_turn_spans", None)


def test_turn_identity_is_atomic(engine):
    import sqlite3

    store = engine._store
    store._conn.execute("CREATE TEMP TRIGGER fail_uid BEFORE INSERT ON user_turn_ids "
                        "BEGIN SELECT RAISE(ABORT, 'uid error'); END")
    with pytest.raises(sqlite3.IntegrityError, match="uid error"):
        store._append_protected_batch(SID, [user("x", "u")])
    assert not stored(engine)
    store._conn.execute("DROP TRIGGER fail_uid")
    ids = store._append_protected_batch(SID, [{**user("x\n\ny", "z"), "_absorbed_message_uids": ["a"]}])
    assert store.user_turn_ids(ids) == {ids[0]: ["z", "a"]}


@pytest.mark.parametrize("mode", ["late", "first", "second"])
@pytest.mark.parametrize("partial", [False, True])
def test_layout_conflict_survives_reload(make, monkeypatch, mode, partial):
    repair = pytest.importorskip("session_rules.turns").repair_message_sequence
    engine = make()
    source = stopped_turn(False)
    source[0]["content"] = "continue"
    if mode == "late":
        source[-1].pop("message_uid")
    live = tighten(engine, source)
    engine.ingest(live)
    assert len(stored(engine)) == 6
    changed = "continue" if mode == "late" else "continue\n\nX"
    if mode == "late":
        live[-1]["message_uid"] = "late"
    else:
        live[-2 if mode == "first" else -1]["content"] = changed
    live.append(user("continue", "u3"))
    repair(object(), live)
    assert len(live[-1]["_merged_turn_spans"]) == 3
    live.append({"role": "assistant", "content": "Okay"})
    if partial:
        append = engine._store._append_protected_batch

        def stop(sid, rows, estimates, **kw):
            append(sid, rows[:1], estimates[:1], **kw)
            raise OSError("interrupt")

        with monkeypatch.context() as mp:
            mp.setattr(engine._store, "_append_protected_batch", stop)
            engine.ingest(live)
            assert "interrupt" in engine._last_ingest_error
    for i in range(4):
        engine.ingest(live)
        assert [(r["role"], r["content"]) for r in stored(engine)[6:]] == [
            ("user", changed), ("user", "continue"), ("assistant", "Okay")
        ], i
        engine, live = reopen(make, live)
        if i:
            live[-2].pop("_merged_turn_spans", None)

@pytest.mark.parametrize('case', ['a', 'b', 'c', 'd', 'partial', 'lock', 'fill', 'replace', 'swap'])
def test_merge_receipt(make, monkeypatch, case):
    import sqlite3
    repair = pytest.importorskip('session_rules.turns').repair_message_sequence
    e = make()
    source = stopped_turn(False)
    source[0]['content'] = 'continue'
    if case in ('a', 'partial', 'lock', 'replace'):
        source[-1].pop('message_uid')
    if case == 'fill':
        source[0].pop('message_uid')
    live = tighten(e, source)
    e.ingest(live)
    assert len(stored(e)) == 6
    changed = 'continue\n\nX' if case != 'd' else 'continue\n\nY\n\nZ'
    if case == 'b':
        live.insert(-1, user('INSERT', 'new'))
    else:
        live[-2]['content'] = changed
        live.append(user('continue', 'u3'))
    repair(object(), live)
    assert len(live[-1]['_merged_turn_spans']) == 3
    live.append(dict(role='assistant', content='Okay'))
    if case == 'partial':
        app = e._store._append_protected_batch

        def partial(s, rows, est, **kw):
            app(s, rows[:1], est[:1], **kw)
            raise OSError('stop')

        with monkeypatch.context() as mp:
            mp.setattr(e._store, '_append_protected_batch', partial)
            e.ingest(live)
            assert 'stop' in e._last_ingest_error
    if case == 'lock':
        e._store._conn.execute('pragma busy_timeout=5')
        lock = sqlite3.connect(e._store.db_path)
        lock.execute('begin immediate')
        e.ingest(live)
        lock.close()
        assert 'locked' in e._last_ingest_error
    e.ingest(live)
    assert [m['content'] for m in stored(e)[6:]] == (
        ['INSERT', 'Okay'] if case == 'b' else [changed, 'continue', 'Okay'])
    merged = live[-2]
    merged.pop('_merged_turn_spans')
    if case == 'fill':
        merged['message_uid'] = 'filled'
    if case in ('replace', 'swap'):
        merged['message_uid'] = 'replacement'
        if case == 'replace':
            merged.pop('_absorbed_message_uids', None)
        e = make()
        e.ingest(live)
        assert [m['content'] for m in stored(e)[9:]] in ([merged['content']], [merged['content'], 'Okay'])
    if case == 'c':
        merged['content'] = '\n\n'.join(['continue'] * 3)
        e = make()
        e.ingest(live)
        assert len(stored(e)) <= 10
    for phase in range(2):
        before = stored(e)
        for _ in range(12):
            e = make()
            e.ingest(live)
            assert not e._last_ingest_error
            assert stored(e) == before
        if phase == 0:
            live.extend([user('continue', 'again'), user('Next', 'next')])
            repair(object(), live)
            live.append(dict(role='assistant', content='Done'))
            e.ingest(live)
            assert [m['content'] for m in stored(e)[len(before):]] == ['continue', 'Next', 'Done']
            live[-2].pop('_merged_turn_spans')


def test_receipt_atomic_and_invalidated(engine):
    import sqlite3
    store = engine._store
    conn = store._conn
    conn.execute("CREATE TEMP TRIGGER fail_merge BEFORE INSERT ON merge_receipts "
                 "BEGIN SELECT RAISE(ABORT, 'merge error'); END")
    plan = [('test', 4, ['u', None], [-1, -2])]
    rows = [user('x', 'u'), {'role': 'user', 'content': 'y'}]
    with pytest.raises(sqlite3.IntegrityError, match='merge error'):
        store._append_protected_batch(SID, rows, receipts=plan)
    assert not stored(engine)
    conn.execute('DROP TRIGGER fail_merge')
    for sql in ('UPDATE messages SET session_id="other" WHERE store_id=?',
                'DELETE FROM messages WHERE store_id=?'):
        ids = store._append_protected_batch(SID, rows, receipts=plan)
        assert list(store.merge_receipts(ids)) == [('test', 4, ['u', None], ids)]
        conn.execute(sql, [ids[-1]])
        assert not list(store.merge_receipts(ids))


def test_receipt_prefix_append(make):
    repair = pytest.importorskip('session_rules.turns').repair_message_sequence
    e = make()
    source = stopped_turn(False)
    source[-1].pop('message_uid')
    live = tighten(e, source)
    e.ingest(live)
    live[-2]['content'] = 'edited'
    live.append(user('third', 'u3'))
    repair(object(), live)
    e.ingest(live)
    live[-1].pop('_merged_turn_spans')
    live.append(user('more\n\ntext', 'u4'))
    repair(None, live)
    live.append(dict(role='assistant', content='Done'))
    for _ in range(3):
        e = make()
        e.ingest(live)
        assert [m['content'] for m in stored(e)[6:]] == ['edited', 'third', 'more\n\ntext', 'Done']

@pytest.mark.parametrize('turns', [(2,), (3,), (2, 3)])
@pytest.mark.parametrize('swap', ['first', 'last', 'all'])
@pytest.mark.parametrize('fault', ['none', 'partial', 'lock'])
def test_later_replacement(make, monkeypatch, turns, swap, fault):
    import sqlite3
    repair = pytest.importorskip('session_rules.turns').repair_message_sequence
    e = make()
    live = tighten(e, stopped_turn(False))
    e.ingest(live)
    live.append(user('continue', 'u3'))
    repair(object(), live)
    live.append(dict(role='assistant', content='Okay'))
    e.ingest(live)
    assert len(stored(e)) == 8
    live[-2].pop('_merged_turn_spans')
    messages = {}
    for i in range(2, 5):
        live.extend([user('a', f'a{i}'), user('b', f'b{i}')])
        repair(object(), live)
        messages[i] = live[-1]
        live.append(dict(role='assistant', content=f'Next{i}'))
        e.ingest(live)
        messages[i].pop('_merged_turn_spans')
        assert len(stored(e)) == 8 + 3 * (i - 1)
    expected = []
    for i in turns:
        if swap != 'last':
            messages[i]['message_uid'] = f'new{i}'
        if swap != 'first':
            messages[i]['_absorbed_message_uids'] = [] if swap == 'all' else [f'end{i}']
        expected.extend([('user', 'a\n\nb'), ('assistant', f'Next{i}')])
    e = make()
    if fault == 'partial':
        append = e._store._append_protected_batch

        def stop(sid, rows, estimates, **kw):
            append(sid, rows[:1], estimates[:1], **kw)
            raise OSError('interrupt')

        with monkeypatch.context() as mp:
            mp.setattr(e._store, '_append_protected_batch', stop)
            e.ingest(live)
            assert 'interrupt' in e._last_ingest_error
    if fault == 'lock':
        e._store._conn.execute('pragma busy_timeout=5')
        lock = sqlite3.connect(e._store.db_path)
        lock.execute('begin immediate')
        e.ingest(live)
        lock.close()
        assert 'locked' in e._last_ingest_error
    for resend in (False, True):
        if resend:
            live.extend([user('a\n\nb', 'resend'), dict(role='assistant', content='Again')])
            expected.extend([('user', 'a\n\nb'), ('assistant', 'Again')])
        for _ in range(13):
            previous_error = e._last_ingest_error_time
            e.ingest(live)
            assert e._last_ingest_error_time == previous_error
            assert [(m['role'], m['content']) for m in stored(e)[17:]] == expected
            e = make()


def test_opaque_edited_prefix(make):
    repair = pytest.importorskip('session_rules.turns').repair_message_sequence
    e = make()
    src = stopped_turn(False)
    src[0]['content'] = 'continue'
    src[-1].pop('message_uid')
    live = tighten(e, src)
    e.ingest(live)
    live[-2]['content'] = 'continue\n\nX'
    live.append(user('continue', 'u3'))
    repair(None, live)
    live.append(dict(role='assistant', content='Okay'))
    for _ in range(13):
        e.ingest(live)
        assert [m['content'] for m in stored(e)[6:]] == [live[-2]['content'], 'Okay']
        e = make()
