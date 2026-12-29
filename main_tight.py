"""Second, tighter compaction pass for a main session that is still too large.

The fresh tail is counted in messages. A short session with a few very large
tool results can therefore sit entirely inside it: the normal pass finds
nothing to summarize and the host finally resets the session. When the normal
pass leaves the session at or above its threshold, this pass keeps only the
newest tool group and the running turn's user rows and summarizes the rest.

The normal pass always runs first and is not changed, so a session that it can
bring below the threshold gets exactly the same result as before.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .child_session import _is_host_summary_row, _row_uids
from .message_content import normalize_content_value
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

# The pass must be able to free at least 1/20 of the threshold. This also stops
# repeated triggers from paying for a summary that cannot help.
_TIGHT_PASS_MIN_SHARE = 20

# Opens a tightened context. The summary then has the assistant role, so the
# host merges it neither with the user row behind it nor with a reply it puts
# back: a merged row would be dropped with the summary by the next compaction.
MAIN_SUMMARY_HEADER = (
    "[LCM: the next assistant message summarizes the earlier part of this conversation. "
    "It is a record of past work, not a new request.]"
)

_SUMMARY_END = "[Expand for details:"


_IMAGE_PARTS = {"image", "image_url", "input_image"}
_IMAGE_TOKENS = 1500  # used only when the host does not tell its own price


def _image_tokens() -> int:
    try:
        from agent.compaction.context_accounting import current_image_token_cost

        return max(1, int(current_image_token_cost()))
    except Exception:
        return _IMAGE_TOKENS


def _request_tokens(messages: List[Dict[str, Any]]) -> int:
    """Size of *messages* in a request: an image has a flat price.

    The general counter reads the base64 text of an image, which is up to a
    hundred times more than the host and the provider charge for it. This pass
    compares its figures with the host's, so it has to price images alike.
    """
    images = 0
    rows = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = [p for p in content if not (isinstance(p, dict) and p.get("type") in _IMAGE_PARTS)]
            if len(parts) != len(content):
                images += len(content) - len(parts)
                message = {**message, "content": parts}
        rows.append(message)
    return count_messages_tokens(rows) + (images * _image_tokens() if images else 0)


def _is_delivered_reply(message: Dict[str, Any]) -> bool:
    return (
        message.get("role") == "assistant"
        and not message.get("tool_calls")
        and bool((normalize_content_value(message.get("content")) or "").strip())
    )


class MainTightMixin:
    def _is_main_summary_header(self, message: Dict[str, Any]) -> bool:
        return message.get("role") == "user" and message.get("content") == MAIN_SUMMARY_HEADER

    # -- what to keep ------------------------------------------------------

    def _tight_user_row(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The user's own part of *message*, or None if it holds none."""
        if message.get("role") != "user":
            return None
        content = message.get("content")
        if self._is_replayed_context_scaffold_message(message):
            # The host merges a user row into a summary row right before it.
            if not isinstance(content, str) or not _row_uids(message) or _SUMMARY_END not in content:
                return None
            _, closed, own = content[content.rindex(_SUMMARY_END):].partition("]\n\n")
            return {**message, "content": own} if closed and own.strip() else None
        text = normalize_content_value(content) or ""
        if (
            _is_host_summary_row(message)
            or self._is_preserved_todo_context_message(message)
            or self._is_ignored_active_replay_placeholder(message, text)
            or self._matches_ignore_message_patterns(message)
        ):
            return None
        return message

    def _tight_pinned_rows(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """User rows of the turn that *messages* ends in (the request and its steers)."""
        pinned: List[Dict[str, Any]] = []
        for message in reversed(messages):
            if pinned and _is_delivered_reply(message):
                break
            row = self._tight_user_row(message)
            if row is not None:
                pinned.insert(0, row)
        return pinned

    def _tight_tail_counts(self, messages: List[Dict[str, Any]]) -> List[int]:
        """Tail lengths to try: from the newest tool group on, then the newest row only.

        The second one matters once the newest group was already answered: if it
        alone fills the window, the next turn could never start.
        """
        counts: List[int] = []
        for last in (
            next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "tool"), None),
            len(messages) - 1,
        ):
            if last is None or last < 0:
                continue
            start = last
            while start > 0 and messages[start].get("role") == "tool":
                start -= 1
            if len(messages) - start not in counts:
                counts.append(len(messages) - start)
        return counts

    def _tight_plan(self, messages: List[Dict[str, Any]], after: int) -> Optional[int]:
        """Number of tail rows to keep, or None if a tighter pass frees too little."""
        chosen = None
        for count in self._tight_tail_counts(messages):
            outside = [
                message
                for message in messages[self._leading_anchor_count(messages):-count]
                if not self._is_replayed_context_scaffold_message(message)
            ]
            freed = _request_tokens(outside) - _request_tokens(
                self._tight_pinned_rows(messages[:-count])
            )
            if freed * _TIGHT_PASS_MIN_SHARE < self.threshold_tokens:
                continue
            chosen = count
            summary = min(12000, max(2000, freed // 5))  # the leaf summary's own budget
            if after - freed + summary < self.threshold_tokens:
                break
        return chosen

    def _main_tight_pass_would_help(self, messages: List[Dict[str, Any]]) -> bool:
        if self._owns_delegate_child() or self._bypasses_lcm_context_management() or self.threshold_tokens <= 0:
            return False
        tokens = _request_tokens(messages)
        return tokens >= self.threshold_tokens and self._tight_plan(messages, tokens) is not None

    # -- layout ------------------------------------------------------------

    def _tight_layout(
        self, compacted: List[Dict[str, Any]], pinned: List[Dict[str, Any]], tail_count: int
    ) -> List[Dict[str, Any]]:
        """[system] header, summary, user rows of the turn, newest tool group."""
        lead = self._leading_anchor_count(compacted)
        body = [row for row in compacted[lead:] if not self._is_main_summary_header(row)]
        present = {uid for row in body for uid in _row_uids(row)}
        missing = [
            row for row in pinned
            if not any(row is other or row == other for other in body)
            and not (_row_uids(row) and _row_uids(row) <= present)
        ]
        at = max(0, len(body) - tail_count)
        body[at:at] = missing
        if (
            len(body) > 1
            and self._is_replayed_context_scaffold_message(body[0])
            and self._tight_user_row(body[0]) is None
            and body[1].get("role") == "user"
        ):
            body[0] = {**body[0], "role": "assistant"}
            body.insert(0, {"role": "user", "content": MAIN_SUMMARY_HEADER})
        return [*compacted[:lead], *body]

    # -- ingest cursor -----------------------------------------------------

    def _anchor_tight_cursor(self, messages: List[Dict[str, Any]]) -> None:
        self._ingest_cursor = len(messages)
        self._main_cursor_anchor = self._child_row_key(messages[-1]) if messages else None

    def _realign_tight_cursor(self, messages: List[Dict[str, Any]]) -> None:
        """Re-find the last stored row once, after the host edited a tightened list.

        It may merge two user rows or put a reply back. A cursor kept as a
        length would then skip a new row or store an old one again.
        """
        anchor, self._main_cursor_anchor = self._main_cursor_anchor, None
        if anchor is None or self._owns_delegate_child() or self._ingest_cursor_needs_reconcile:
            return
        expected = self._ingest_cursor - 1
        found = [i for i, message in enumerate(messages) if self._child_row_key(message) == anchor]
        if found:
            self._ingest_cursor = min(found, key=lambda i: abs(i - expected)) + 1

    # -- compaction --------------------------------------------------------

    def _compress_main(
        self,
        messages: List[Dict[str, Any]],
        *,
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
    ) -> List[Dict[str, Any]]:
        count_before = self.compression_count
        result = self._compress_impl(
            messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force
        )
        if not messages or not self._session_id or self._bypasses_lcm_context_management():
            return result
        tightened_before = any(self._is_main_summary_header(row) for row in messages)
        if tightened_before and result != messages:
            # The normal pass rebuilds the summary row in its own layout.
            result = self._tight_layout(result, [], 0)
            self._anchor_tight_cursor(result)
            self._drop_session_end_evidence()
            if result == messages:
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = "no eligible raw backlog outside fresh tail"

        before_tokens = _request_tokens(messages)
        observed = current_tokens if current_tokens and current_tokens > 0 else before_tokens
        if self.threshold_tokens <= 0 or observed < self.threshold_tokens:
            return result
        after = observed - before_tokens + _request_tokens(result)
        if after < self.threshold_tokens or self._should_force_overflow_recovery(
            observed_tokens=observed, messages=messages
        ):
            return result  # small enough, or the assembly cap already cut the tail

        outcome = (self._last_compression_status, self._last_compression_noop_reason, self._ingest_cursor)
        tight = result
        try:
            tail_count = self._tight_plan(result, after)
            if tail_count is not None:
                tight = self._run_tight_pass(messages, result, after, tail_count, focus_topic, force)
            tight = self._excerpt_oversized_group(tight, observed - before_tokens)
        except Exception:
            # Every row is stored and *result* is still complete.
            self._rollback_child_storage()
            logger.warning(
                "LCM tight compaction failed for session %s; keeping the normal result",
                self._session_id, exc_info=True,
            )
            tight = result
        except BaseException:
            # A host stop: the host keeps its own list, which is fully stored.
            self._anchor_tight_cursor(messages)
            raise
        # The second pass recorded the placeholders of its own intermediate list.
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(tight)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(tight)
        )
        if tight == result:
            self._last_compression_status, self._last_compression_noop_reason, self._ingest_cursor = outcome
            return result
        self._anchor_tight_cursor(tight)
        self._drop_session_end_evidence()
        if self.compression_count > count_before:
            self.compression_count = count_before + 1
        logger.info(
            "LCM tight compaction for session %s: %d messages -> %d, tokens %d -> %d (threshold %d)",
            self._session_id, len(messages), len(tight), observed,
            observed - before_tokens + _request_tokens(tight), self.threshold_tokens,
        )
        return tight

    def _drop_session_end_evidence(self) -> None:
        # It describes the list the normal pass returned, not this one.
        self._session_end_evidence = None
        self._session_end_compaction_pending = None

    def _run_tight_pass(
        self,
        messages: List[Dict[str, Any]],
        result: List[Dict[str, Any]],
        after: int,
        tail_count: int,
        focus_topic: Optional[str],
        force: bool,
    ) -> List[Dict[str, Any]]:
        # From the input: the normal pass may have dropped a user row that the
        # host had merged into the summary. Its tail is a suffix of the input.
        pinned = self._tight_pinned_rows(messages[:-tail_count])
        if result[-tail_count].get("role") == "user":
            # The turn starts in the tail; an older turn's request would look current.
            pinned = []
        normal_compacted = self._last_compression_status == "compacted"
        suppressed = self._last_condensation_suppressed_reason
        self._ingest_cursor = len(result)
        self._main_tight_tail_count = tail_count
        try:
            # The pinned rows are summarized too, so that the node covers every
            # stored row up to the frontier; the verbatim copy is added back.
            compacted = self._compress_impl(
                result, current_tokens=after, focus_topic=focus_topic, force=force
            )
        finally:
            self._main_tight_tail_count = 0
            if normal_compacted:
                self._last_condensation_suppressed_reason = suppressed
        if self._last_compression_status != "compacted":
            return result
        return self._tight_layout(compacted, pinned, tail_count)

    def _excerpt_oversized_group(
        self, messages: List[Dict[str, Any]], overhead: int
    ) -> List[Dict[str, Any]]:
        """Shorten the newest results only if the request could not be sent at all.

        Between the threshold and the window they stay verbatim: the request
        still fits, and the next pass can summarize them.
        """
        if self.context_length <= 0 or _request_tokens(messages) + overhead < self.context_length:
            return messages
        store_ids = self._get_store_id_map_for_messages(messages)
        # The excerpt step counts image bytes as text; do not let them use up its budget.
        image_bytes = count_messages_tokens(messages) - _request_tokens(messages)
        shortened = self._excerpt_child_tool_results(
            messages, max(1, self.threshold_tokens - overhead + image_bytes)
        )
        rows = list(messages)
        for index, row in enumerate(shortened):
            store_id = store_ids.get(id(messages[index]))
            if row is messages[index] or store_id is None:
                continue  # never shorten a row whose original is not in the store
            rows[index] = {
                **row,
                "content": f"{row['content']}\n[LCM has the full result: lcm_expand(store_id={store_id})]",
            }
        if rows != messages and self._last_compression_status != "compacted":
            self._last_compression_status = "sanitized"
            self._last_compression_noop_reason = ""
        return rows
