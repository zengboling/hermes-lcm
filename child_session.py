"""LCM compaction for ``delegate_task`` children.

Auxiliary sessions are kept out of LCM because they used to share one engine
with the foreground, so binding one stole the foreground's cursor, lifecycle
row and DAG (#94). A delegate child on a current host has a private clone, so
that clone can own the child's session like any other. Ownership is claimed
only by an unbound clone; every other auxiliary session stays stateless.

A child has one user turn, the task brief, followed by a long tool loop. Its
user rows (brief and mid-run steers) are therefore never summarized: they stay
verbatim, in front of the summary. If LCM cannot bring the child below its
threshold, the native compressor used for bypassed sessions finishes the job.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from .bypass import TRIM_NOTICE_PREFIX
from .message_content import normalize_content_value
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

# A third of the threshold leaves room for the system prompt, tool schemas and
# one full leaf chunk, even in a 70k window.
_CHILD_TAIL_THRESHOLD_DIVISOR = 3

# The second, tighter pass must be able to free at least 1/20 of the threshold.
_CHILD_TIGHT_PASS_MIN_SHARE = 20

_EXCERPT_CHARS = 600
_POINTER_TOKENS = 100  # room for the archive path added to a shortened row

_SUMMARY_ROW_RE = re.compile(r"\s*\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\]")

# Separates the assistant-role summary from the assistant row that opens the
# fresh tail. Without it the host merges the two, and the next compaction would
# drop that row's tool calls together with the replaced summary.
CHILD_CONTINUE_NUDGE = (
    "[LCM: the assistant message above summarizes your earlier work on this task. "
    "Continue the task from the messages below.]"
)


def _is_host_summary_row(message: Dict[str, Any]) -> bool:
    try:
        from session_rules.turns import _is_context_summary_message
    except ImportError:
        content = normalize_content_value(message.get("content")) or ""
        return content.lstrip().startswith("[CONTEXT COMPACTION")
    return bool(_is_context_summary_message(message))


def _row_uids(row: Dict[str, Any]) -> set[str]:
    """The uid of a row and of every turn the host or the steer fold merged into it."""
    absorbed = row.get("_absorbed_message_uids")
    uids = [row.get("message_uid"), *(absorbed if isinstance(absorbed, list) else [])]
    return {uid for uid in uids if isinstance(uid, str) and uid}


def _excerpt(tool_name: str, tool_args: str, row: Dict[str, Any]) -> str:
    """Head and tail of a tool result, in the host's own format when available."""
    content = row["content"]
    try:
        from agent.compaction.stubs import unread_excerpt_stub

        return str(unread_excerpt_stub(tool_name, tool_args, content, row.get("effect_disposition")))
    except Exception:
        logger.debug("LCM uses its own excerpt format", exc_info=True)
    if len(content) <= 2 * _EXCERPT_CHARS:
        return content
    return (
        f"[{tool_name}] output shortened from {len(content):,} chars; its beginning and end follow.\n"
        f"{content[:_EXCERPT_CHARS]}\n--- end of head / start of tail ---\n{content[-_EXCERPT_CHARS:]}"
    )


def _host_replay_header() -> str:
    try:
        from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER
    except ImportError:
        return ""
    return str(_INFLIGHT_TASK_REPLAY_HEADER)


class DelegateChildMixin:
    def _owns_delegate_child(self) -> bool:
        """Whether this clone is bound to the delegate child it was built for."""
        owned = self._owned_delegate_session_id
        return bool(owned and owned == self._session_id)

    def _claim_delegate_child(self, session_id: str, *, platform: str = "") -> bool:
        """Claim *session_id* for this clone if it is this clone's own child."""
        if not session_id or not self._is_agent_clone:
            return False
        if self._session_id and not (self._owns_delegate_child() and self._session_id == session_id):
            return False
        if self._session_id_matches_lcm_bypass_filters(session_id, platform=platform):
            return False
        if not self._owns_delegate_child() and not self._in_process_caller_is_delegate_child(session_id):
            return False
        self._owned_delegate_session_id = session_id
        return True

    def _effective_fresh_tail_max_tokens(self) -> int:
        """Fresh-tail token cap; a delegate child always has one.

        A child is one long tool loop, so the newest 32 rows can fill its whole
        window. LCM would then never find a backlog to summarize.
        """
        if self._child_tight_pass:
            return 1  # the newest message and its tool group
        configured = max(0, int(self._config.fresh_tail_max_tokens or 0))
        if not self._owns_delegate_child() or self.threshold_tokens <= 0:
            return configured
        cap = max(1, self.threshold_tokens // _CHILD_TAIL_THRESHOLD_DIVISOR)
        return min(configured, cap) if configured else cap

    # -- ingest cursor -----------------------------------------------------

    @staticmethod
    def _child_row_key(message: Dict[str, Any]) -> tuple:
        calls = tuple(
            str(call.get("id") or "") for call in message.get("tool_calls") or [] if isinstance(call, dict)
        )
        return (
            message.get("role"),
            str(message.get("tool_call_id") or ""),
            calls,
            "" if calls or message.get("tool_call_id") else normalize_content_value(message.get("content")) or "",
        )

    def _anchor_child_cursor(self, messages: List[Dict[str, Any]]) -> None:
        """Remember the last row covered by the cursor; it moves with every ingest."""
        if self._owns_delegate_child():
            self._child_cursor_anchor = self._child_row_key(messages[-1]) if messages else None

    def _set_child_cursor(self, messages: List[Dict[str, Any]]) -> None:
        self._ingest_cursor = len(messages)
        self._anchor_child_cursor(messages)

    def _realign_child_cursor(self, messages: List[Dict[str, Any]]) -> None:
        """Re-find the last stored row after the host edited the list.

        Once compress() returns, the host may merge adjacent user rows (brief
        and steer) or put a delivered reply back. The list then gets shorter or
        longer, and a cursor kept as a length would skip or repeat a row. The
        anchor stays set, because the host can edit the list more than once.
        """
        anchor = self._child_cursor_anchor
        if anchor is None or not self._owns_delegate_child() or self._ingest_cursor_needs_reconcile:
            return
        expected = self._ingest_cursor - 1
        found = [i for i, message in enumerate(messages) if self._child_row_key(message) == anchor]
        if found:
            self._ingest_cursor = min(found, key=lambda i: abs(i - expected)) + 1

    def _is_child_scaffold_row(self, message: Dict[str, Any]) -> bool:
        """Whether *message* is a summary or nudge this module put in the context.

        A resumed child gets them back from the host transcript. They are not
        conversation, so they must not be stored as rows.
        """
        if not self._owns_delegate_child() or message.get("tool_calls"):
            return False
        content = normalize_content_value(message.get("content")) or ""
        if message.get("role") == "user":
            return content == CHILD_CONTINUE_NUDGE or content.startswith(TRIM_NOTICE_PREFIX)
        return (
            message.get("role") == "assistant"
            and _SUMMARY_ROW_RE.match(content) is not None
            and self._is_replayed_context_scaffold_message(message)
        )

    # -- compaction --------------------------------------------------------

    def _split_child_user_rows(
        self, messages: List[Dict[str, Any]], already_pinned: Optional[List[Dict[str, Any]]] = None
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split *messages* into (rows LCM may compact, user rows to pin)."""
        tail_start = self._fresh_tail_start(messages)
        header = _host_replay_header()
        rest: List[Dict[str, Any]] = []
        pinned: List[Dict[str, Any]] = list(already_pinned or [])
        for index, message in enumerate(messages):
            if message.get("role") != "user":
                rest.append(message)
                continue
            content = normalize_content_value(message.get("content")) or ""
            if content == CHILD_CONTINUE_NUDGE:
                continue
            if index >= tail_start:
                rest.append(message)
                continue
            # The first user row is the brief, whatever text it quotes.
            if pinned and (
                _is_host_summary_row(message) or self._is_replayed_context_scaffold_message(message)
            ):
                rest.append(message)
                continue
            # The native fallback restates the task after its summary.
            if pinned and header and content.lstrip().startswith(header):
                text = content.lstrip().removeprefix(header).strip()
                uid = message.get("message_uid")
                known = {u for row in pinned for u in _row_uids(row)}
                same = not uid or uid in known or not known
                if same and any(text in (normalize_content_value(row.get("content")) or "") for row in pinned):
                    continue
            pinned.append(message)
        return rest, pinned

    def _join_child_user_rows(
        self, compacted: List[Dict[str, Any]], pinned: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Put the pinned rows back in front of the summary, keeping roles alternating."""
        lead = self._leading_anchor_count(compacted)
        body = list(compacted[lead:])
        if pinned and body and self._is_replayed_context_scaffold_message(body[0]):
            body[0] = {**body[0], "role": "assistant"}
            if len(body) < 2 or body[1].get("role") != "user":
                body.insert(1, {"role": "user", "content": CHILD_CONTINUE_NUDGE})
        return [*compacted[:lead], *pinned, *body]

    def _restore_child_user_rows(
        self, messages: List[Dict[str, Any]], pinned: List[Dict[str, Any]], before: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Put back user turns the native compressor summarized; it keeps only the brief.

        *before* is the list it was given. Turns are told apart by message uid.
        Without one, equal texts are counted, so two identical steers stay two.
        """
        pinned_ids = {id(row) for row in pinned}
        turns = [
            row
            for row in before
            if row.get("role") == "user"
            and (
                id(row) in pinned_ids
                or not (
                    _is_host_summary_row(row)
                    or self._is_child_scaffold_row(row)
                    or self._is_replayed_context_scaffold_message(row)
                )
            )
        ]
        if not pinned:
            turns = turns[1:]  # nothing was pinned, so the brief is the host's to keep
        header = _host_replay_header()
        kept: List[tuple[int, str, set[str]]] = []
        for index, row in enumerate(messages):
            if row.get("role") != "user":
                continue
            text = normalize_content_value(row.get("content")) or ""
            if index and _is_host_summary_row(row):
                # Only what the host restates after its summary is the user's.
                text = text.rpartition(header)[2] if header and header in text else ""
            kept.append((index, text, _row_uids(row)))

        # Newest first: the native compressor keeps the newest turns, so an
        # unmatched repeat is the older one.
        found: Dict[int, int] = {}
        used: Dict[int, List[tuple[int, int]]] = {}
        for at in range(len(turns) - 1, -1, -1):
            text = (normalize_content_value(turns[at].get("content")) or "").strip()
            if header and text.startswith(header):
                text = text.removeprefix(header).strip()
            if not text:
                found[at] = -1
                continue
            uid = turns[at].get("message_uid")
            by_uid = [entry for entry in reversed(kept) if uid and uid in entry[2]]
            for index, body, uids in by_uid or [entry for entry in reversed(kept) if not (uid and entry[2])]:
                spans = [
                    match.span(1)
                    for match in re.finditer(rf"(?:\A|\n)\s*({re.escape(text)})(?=\s*(?:\n|\Z))", body)
                    if all(match.end(1) <= s or match.start(1) >= e for s, e in used.get(index, []))
                ]
                if spans:
                    used.setdefault(index, []).append(spans[-1])
                    found[at] = index
                    break
        if len(found) == len(turns):
            return messages

        # Each lost turn goes right behind the turn that preceded it.
        first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
        position = 1 if messages and messages[0].get("role") == "system" else 0
        if first_user is not None:
            position = first_user + 1
        inserts: Dict[int, List[Dict[str, Any]]] = {}
        for at, row in enumerate(turns):
            if at in found:
                position = max(position, found[at] + 1)
            else:
                inserts.setdefault(position, []).append(row)
        result: List[Dict[str, Any]] = []
        for index in range(len(messages) + 1):
            result.extend(inserts.get(index, []))
            result.extend(messages[index : index + 1])
        return result

    def _excerpt_child_tool_results(
        self, messages: List[Dict[str, Any]], target_tokens: Optional[int]
    ) -> List[Dict[str, Any]]:
        """Shorten the largest tool results to a head/tail excerpt until the list fits.

        The native compressor does nothing with six messages or fewer, and after
        an LCM pass a child can be that short while one result fills the window.
        """
        excess = count_messages_tokens(messages) - (target_tokens or 0)
        if target_tokens is None or excess <= 0:
            return messages
        calls = {
            str(call.get("id") or ""): call.get("function") or {}
            for message in messages
            for call in message.get("tool_calls") or []
            if isinstance(call, dict)
        }
        rows = list(messages)
        sizes = {
            index: count_messages_tokens([message])
            for index, message in enumerate(messages)
            if message.get("role") == "tool" and isinstance(message.get("content"), str)
        }
        for index in sorted(sizes, key=lambda i: sizes[i], reverse=True):
            if excess <= 0:
                break
            row = messages[index]
            function = calls.get(str(row.get("tool_call_id") or ""), {})
            text = _excerpt(str(function.get("name") or "tool"), str(function.get("arguments") or ""), row)
            shortened = {**row, "content": text}
            saved = sizes[index] - count_messages_tokens([shortened]) - _POINTER_TOKENS
            if saved <= 0:
                continue
            excess -= saved
            rows[index] = shortened
        return self._point_to_originals(messages, rows)

    def _point_to_originals(
        self, messages: List[Dict[str, Any]], rows: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Archive the full text of every shortened row and name the file in it."""
        changed = [i for i, row in enumerate(rows) if row is not messages[i]]
        if not changed:
            return rows
        archived = rows
        try:
            from agent.message_metadata import mark_unread_excerpt
            from tools.results import archive_compaction_drops

            archived, _written, _kept = archive_compaction_drops(messages, rows, self._session_id)
            for index in changed:
                mark_unread_excerpt(archived[index])
        except Exception:
            logger.warning("LCM could not archive shortened results of child %s", self._session_id, exc_info=True)
        result = list(rows)
        for index in changed:
            row = archived[index]
            if row.get("content") in (messages[index].get("content"), rows[index]["content"]):
                # No archive file: the row must still give way, and LCM has the original.
                note = f" [full result is stored in LCM, tool_call_id {rows[index].get('tool_call_id')}]"
                row = {**rows[index], "content": rows[index]["content"] + note}
            result[index] = row
        logger.info("LCM shortened %d oversized tool results of delegate child %s", len(changed), self._session_id)
        return result

    def _child_observed_tokens(self, messages: List[Dict[str, Any]], current_tokens: Optional[int]) -> int:
        if current_tokens and current_tokens > 0:
            return int(current_tokens)
        gated_session_id, gated_tokens = self._bypass_gated_pressure
        return max(
            count_messages_tokens(messages),
            int(self.last_prompt_tokens or 0),
            int(gated_tokens) if gated_session_id == self._session_id else 0,
        )

    def _compact_stored_child(
        self,
        replay: List[Dict[str, Any]],
        observed: int,
        overhead: int,
        *,
        focus_topic: Optional[str],
        force: bool,
    ) -> tuple[List[Dict[str, Any]], bool, List[Dict[str, Any]]]:
        """Compact stored rows with LCM; return (context, whether it shrank, pinned rows)."""
        # The pinned rows are left out of the list being compacted, so the
        # cursor must match the shorter list.
        rest, pinned = self._split_child_user_rows(replay)
        self._set_child_cursor(rest)
        shortened = self._compress_impl(
            rest, current_tokens=observed, focus_topic=focus_topic, force=force
        )
        compacted = self._last_compression_status == "compacted"
        after = count_messages_tokens([*pinned, *shortened]) + overhead
        if self.threshold_tokens > 0 and observed >= self.threshold_tokens and (
            not compacted or after >= self.threshold_tokens
        ):
            # Too much sits in the tail, or too little outside it. Keep only
            # the newest tool group and let LCM summarize all the rest.
            self._child_tight_pass = True
            try:
                tight, tight_pinned = self._split_child_user_rows(shortened, pinned)
                outside = tight[self._leading_anchor_count(tight):self._fresh_tail_start(tight)]
                if count_messages_tokens(outside) * _CHILD_TIGHT_PASS_MIN_SHARE >= self.threshold_tokens:
                    self._set_child_cursor(tight)
                    shortened = self._compress_impl(
                        tight, current_tokens=after, focus_topic=focus_topic, force=force
                    )
                    pinned = tight_pinned
                    compacted = compacted or self._last_compression_status == "compacted"
            finally:
                self._child_tight_pass = False
        if compacted or shortened != rest:
            return self._join_child_user_rows(shortened, pinned), compacted, pinned
        return replay, compacted, pinned

    def _compress_delegate_child(
        self,
        messages: List[Dict[str, Any]],
        *,
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
    ) -> List[Dict[str, Any]]:
        if not messages:
            return self._compress_impl(messages, current_tokens=current_tokens)
        observed = self._child_observed_tokens(messages, current_tokens)
        self._bypass_gated_pressure = ("", 0)
        # System prompt and tool schemas: in the provider's count, not in the list.
        overhead = max(0, observed - count_messages_tokens(messages))
        count_before = self.compression_count
        # Left by an earlier native pass; the host reads them after this one.
        self._last_compress_aborted = False
        self._last_summary_error = None
        self._last_summary_fallback_used = False

        result = messages
        compacted = False
        try:
            # Store every row first.
            replay = self._ingest_messages(messages)
            self._record_ingest_success()
        except Exception as exc:
            # LCM cannot summarize rows it does not have. Queue them, so that
            # the native compressor may drop them from the context.
            self._record_ingest_failure("delegate child compaction", exc)
            self._queue_child_rows(messages, exc)
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = "LCM storage unavailable"
            replay = None
        _, pinned = self._split_child_user_rows(messages if replay is None else replay)
        if replay is not None:
            try:
                result, compacted, pinned = self._compact_stored_child(
                    replay, observed, overhead, focus_topic=focus_topic, force=force
                )
            except Exception:
                self._rollback_child_storage()
                logger.warning(
                    "LCM compaction failed for delegate child %s; using the native compressor",
                    self._session_id,
                    exc_info=True,
                )
        self._set_child_cursor(result)

        after = count_messages_tokens(result) + overhead
        needs_room = force or (self.threshold_tokens > 0 and observed >= self.threshold_tokens) or (
            self._should_force_overflow_recovery(observed_tokens=observed, messages=messages)
        )
        enough = compacted and (self.threshold_tokens <= 0 or after < self.threshold_tokens)
        if enough or not needs_room:
            if compacted:
                self._end_host_fallback_compressor_for_session(
                    self._session_id, [], current_session_bypasses=True
                )
                logger.info(
                    "LCM delegate child %s compaction path=lcm tokens=%d->%d", self._session_id, observed, after
                )
            return result

        lcm_reason = self._last_compression_noop_reason or self._last_compression_status
        native = self._compress_lcm_bypassed_session(
            result, current_tokens=after, focus_topic=focus_topic, force=force
        )
        native = self._restore_child_user_rows(native, pinned, result)
        self._set_child_cursor(native)
        self.compression_count = count_before + 1
        logger.info(
            "LCM delegate child %s compaction path=%s tokens=%d->%d%s",
            self._session_id,
            "lcm+native" if compacted else "native",
            observed,
            count_messages_tokens(native) + overhead,
            "" if compacted else f" (LCM: {lcm_reason})",
        )
        return native
