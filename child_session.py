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
from typing import Any, Dict, List, Optional

from .message_content import normalize_content_value
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

# A third of the threshold leaves room for the system prompt, tool schemas and
# one full leaf chunk, even in a 70k window.
_CHILD_TAIL_THRESHOLD_DIVISOR = 3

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

    def _set_child_cursor(self, messages: List[Dict[str, Any]]) -> None:
        self._ingest_cursor = len(messages)
        self._child_cursor_anchor = self._child_row_key(messages[-1]) if messages else None

    def _realign_child_cursor(self, messages: List[Dict[str, Any]]) -> None:
        """Re-find the last stored row after the host repaired the list.

        The host merges adjacent user rows (brief and steer) once compress()
        returns. The list gets shorter, and a cursor kept as a length would
        then skip the first new row.
        """
        anchor, self._child_cursor_anchor = self._child_cursor_anchor, None
        if anchor is None or not self._owns_delegate_child() or self._ingest_cursor_needs_reconcile:
            return
        for index in range(min(self._ingest_cursor, len(messages)) - 1, -1, -1):
            if self._child_row_key(messages[index]) == anchor:
                self._ingest_cursor = index + 1
                return

    # -- compaction --------------------------------------------------------

    def _split_child_user_rows(
        self, messages: List[Dict[str, Any]]
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split *messages* into (rows LCM may compact, user rows to pin)."""
        tail_start = self._fresh_tail_start(messages)
        header = _host_replay_header()
        rest: List[Dict[str, Any]] = []
        pinned: List[Dict[str, Any]] = []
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
                if any(text in (normalize_content_value(row.get("content")) or "") for row in pinned):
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

    def _child_observed_tokens(self, messages: List[Dict[str, Any]], current_tokens: Optional[int]) -> int:
        if current_tokens and current_tokens > 0:
            return int(current_tokens)
        gated_session_id, gated_tokens = self._bypass_gated_pressure
        return max(
            count_messages_tokens(messages),
            int(self.last_prompt_tokens or 0),
            int(gated_tokens) if gated_session_id == self._session_id else 0,
        )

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
        stored = False
        try:
            # Store every row first. The pinned rows are then left out of the
            # list being compacted, so the cursor must match the shorter list.
            replay = self._ingest_messages(messages)
            stored = True
            rest, pinned = self._split_child_user_rows(replay)
            self._ingest_cursor = len(rest)
            shortened = self._compress_impl(
                rest, current_tokens=observed, focus_topic=focus_topic, force=force
            )
            compacted = self._last_compression_status == "compacted"
            if compacted or shortened != rest:
                result = self._join_child_user_rows(shortened, pinned)
            elif replay != messages:
                result = replay
        except Exception:
            logger.warning(
                "LCM compaction failed for delegate child %s; using the native compressor",
                self._session_id,
                exc_info=True,
            )
            result = messages
            compacted = False
        if stored:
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
        if stored:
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
