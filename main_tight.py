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

import hashlib
import logging
import os
import re
from collections import Counter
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

# Opens the summary row itself when no user row follows it: the row then keeps
# the user role, and the list must still be recognizable as a tightened one.
_USER_SUMMARY_MARK = "[LCM: this message summarizes the earlier part of this conversation.]\n\n"

_SUMMARY_END = "[Expand for details:"

# Ends a result that this pass shortened.
_FULL_RESULT_NOTE = "[LCM has the full result: lcm_expand(store_id={})]"
_FULL_RESULT_RE = re.compile(re.escape(_FULL_RESULT_NOTE).replace(r"\{\}", r"(\d+)") + r"\Z")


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


# What the host writes in place of a reply when a turn was stopped.
_STOPPED_TURN_STARTS = ("Operation interrupted", "[response interrupted]")
_STOPPED_TURN_END = "[This response was interrupted by a user correction.]"


def _is_delivered_reply(message: Dict[str, Any]) -> bool:
    text = (normalize_content_value(message.get("content")) or "").strip()
    return (
        message.get("role") == "assistant"
        and not message.get("tool_calls")
        and bool(text)
        and not text.startswith(_STOPPED_TURN_STARTS)
        and not text.endswith(_STOPPED_TURN_END)
    )


class MainTightMixin:
    def _is_main_summary_header(self, message: Dict[str, Any]) -> bool:
        return message.get("role") == "user" and message.get("content") == MAIN_SUMMARY_HEADER

    def _opens_tightened_context(self, message: Dict[str, Any]) -> bool:
        content = message.get("content")
        return self._is_main_summary_header(message) or (
            message.get("role") == "user" and isinstance(content, str) and content.startswith(_USER_SUMMARY_MARK)
        )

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

    def _tight_pinned_rows(self, messages: List[Dict[str, Any]], tail_count: int) -> List[Dict[str, Any]]:
        """Unanswered user rows in front of the tail: the request and what the user added to it.

        If the tail opens with a user row ("continue" after a stopped turn),
        rows in front of a delivered reply belong to a finished turn. They stay
        in the summary, because they would look like open requests.
        """
        opens_turn = messages[-tail_count].get("role") == "user"
        pinned: List[Dict[str, Any]] = []
        for message in reversed(messages[:-tail_count]):
            if (pinned or opens_turn) and _is_delivered_reply(message):
                break
            row = self._tight_user_row(message)
            if row is not None:
                pinned.insert(0, row)
        return pinned

    def _tight_rows_that_fit(
        self, messages: List[Dict[str, Any]], tail_count: int, room: int
    ) -> List[Dict[str, Any]]:
        """The pinned rows to keep verbatim, newest first until *room* tokens are used.

        The rest is in the summary and in the store. The newest user row of the
        session is kept in any case; it may already be in the tail.
        """
        needed = not any(self._tight_user_row(row) is not None for row in messages[-tail_count:])
        kept: List[Dict[str, Any]] = []
        for row in reversed(self._tight_pinned_rows(messages, tail_count)):
            room -= _request_tokens([row])
            if room < 0 and not needed:
                break
            needed = False
            kept.insert(0, row)
        return kept

    def _tight_room(self, used: int) -> int:
        """Tokens left below the threshold, less the share the next pass must be able to free."""
        return self.threshold_tokens - self.threshold_tokens // _TIGHT_PASS_MIN_SHARE - used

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
        if os.environ.get("LCM_DISABLE_MAIN_TIGHT_COMPACTION", "").strip().lower() in {"1", "true", "yes", "on"}:
            return None
        chosen = None
        for count in self._tight_tail_counts(messages):
            outside = [
                message
                for message in messages[self._leading_anchor_count(messages):-count]
                if not self._is_replayed_context_scaffold_message(message)
            ]
            size = _request_tokens(outside)
            summary = min(12000, max(2000, size // 5))  # the leaf summary's own budget
            freed = size - _request_tokens(
                self._tight_rows_that_fit(messages, count, self._tight_room(after - size + summary))
            )
            if freed * _TIGHT_PASS_MIN_SHARE < self.threshold_tokens:
                continue
            chosen = count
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
            if not any(row is other for other in body)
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
        elif body and self._is_replayed_context_scaffold_message(body[0]) and isinstance(body[0].get("content"), str):
            if body[0].get("role") == "user" and not body[0]["content"].startswith(_USER_SUMMARY_MARK):
                body[0] = {**body[0], "content": _USER_SUMMARY_MARK + body[0]["content"]}
        return [*compacted[:lead], *body]

    # -- ingest cursor -----------------------------------------------------

    def _anchor_tight_cursor(self, messages: List[Dict[str, Any]]) -> None:
        self._ingest_cursor = len(messages)
        self._main_cursor_anchor = self._tight_anchor(messages)

    def _tight_anchor(self, messages: List[Dict[str, Any]]) -> Optional[tuple]:
        return (self._child_row_key(messages[-1]), frozenset(_row_uids(messages[-1]))) if messages else None

    def _move_tight_anchor(self, messages: List[Dict[str, Any]]) -> None:
        """Keep the anchor on the last stored row while the list is a tightened one."""
        if self._main_cursor_anchor is not None:
            self._main_cursor_anchor = self._tight_anchor(messages)

    def _realign_tight_cursor(self, messages: List[Dict[str, Any]]) -> bool:
        """Re-find the last stored row after the host edited a tightened list.

        It may merge two user rows or put a reply back, also after the first
        ingest. A cursor kept as a length would then skip a new row or store an
        old one again. Return True when the boundary is inside a row and
        the store must decide which parts are new, including on retry.
        """
        anchor = self._main_cursor_anchor
        if anchor is None or self._owns_delegate_child() or self._ingest_cursor_needs_reconcile:
            return False
        key, uids = anchor
        if not self._ingest_cursor:
            return self._is_tightened_context(messages)
        expected = self._ingest_cursor - 1
        if key[0] == "user":
            if (expected < len(messages) and self._child_row_key(messages[expected]) == key
                    and uids == _row_uids(messages[expected])):
                return False
            self._ingest_cursor = 0
            return True
        found = [i for i, message in enumerate(messages) if self._child_row_key(message) == key]
        if not found and uids:  # merged into the user row before it
            found = [i for i, message in enumerate(messages) if uids <= _row_uids(message)]
        if found:
            self._ingest_cursor = min(found, key=lambda i: abs(i - expected)) + 1
        return False

    # -- a new engine on a tightened list ----------------------------------

    def _is_tightened_context(self, messages: List[Dict[str, Any]]) -> bool:
        """Whether the tight pass built this list.

        The evidence is in the list itself, which the host keeps in its own
        store: the header row, or a shortened result that names its stored
        original (a list can be shortened without any summary).
        """
        if self._owns_delegate_child():
            return False
        lead = self._leading_anchor_count(messages)
        if len(messages) > lead and self._opens_tightened_context(messages[lead]):
            return True
        return any(self._shortened_result_store_id(message) is not None for message in messages)

    def _shortened_result_store_id(self, message: Dict[str, Any]) -> Optional[int]:
        """Store id of the original that a shortened result names, if it is really its original."""
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, str):
            return None
        note = _FULL_RESULT_RE.search(content)
        if note is None:
            return None
        store_id = int(note.group(1))
        try:
            row = self._store.get_batch([store_id]).get(store_id)
        except Exception:
            logger.warning("LCM could not look up a shortened result", exc_info=True)
            return None
        if row is None or row["tool_call_id"] != message.get("tool_call_id"):
            return None
        same_conversation = bool(row["conversation_id"]) and row["conversation_id"] == self._conversation_id
        return store_id if row["session_id"] == self._session_id or same_conversation else None

    def _map_shortened_results(self, messages: List[Dict[str, Any]], ids_by_message_id: Dict[int, int]) -> None:
        """Map shortened results too: their text no longer equals the stored row.

        Without this the summary node would not list the original as a source.
        """
        for message in messages:
            if id(message) not in ids_by_message_id:
                store_id = self._shortened_result_store_id(message)
                if store_id is not None and store_id > self._last_compacted_store_id:
                    ids_by_message_id[id(message)] = store_id

    def _tight_row_key(self, row: Dict[str, Any]) -> tuple:
        """Identity of a live or stored row. Results go by call id: a kept one may be an excerpt."""
        role, result_id, calls, text = self._child_row_key(row)
        return role, result_id, calls, self._replay_dedupe_text(row.get("content")) if text else ""

    @staticmethod
    def _turn_ids(row):
        absorbed = row.get("_absorbed_message_uids")
        values = [row.get("message_uid"), *(absorbed if isinstance(absorbed, list) else [])]
        return [v for v in values if isinstance(v, str) and v.strip()]

    @classmethod
    def _split_live_user(cls, row):
        """Validate host spans against the protected text and ordered identities.

        A replay can have an opaque span owning several unknown offsets. Never
        split that span using a paragraph count or a stale merge prefix.
        """
        spans, text = row.get("_merged_turn_spans"), row.get("content")
        if not isinstance(spans, list) or not spans or not isinstance(text, str):
            return [row]
        parts, ids, pos = [], [], 0
        for span in spans:
            if not isinstance(span, list) or len(span) != 2:
                return [row]
            uid, size = span
            if type(size) is not int or size <= 0 or (uid is not None and not isinstance(uid, str)):
                return [row]
            if pos and text[pos:pos + 2] != "\n\n":
                return [row]
            pos += 2 if pos else 0
            if uid:
                ids.append(uid)
            parts.append(cls._user_piece(row, text[pos:pos + size], [uid] if uid else []))
            pos += size
        return parts if pos == len(text) and ids == cls._turn_ids(row) and len(set(ids)) == len(ids) else [row]

    @staticmethod
    def _user_piece(row, text, ids):
        piece = dict(row, content=text, message_uid=ids[0] if ids else None, _absorbed_message_uids=ids[1:])
        for key in ("_merged_turn_spans", "_merged_turn_prefix", "api_content"):
            piece.pop(key, None)
        return piece

    @staticmethod
    def _tight_replay_run(live: List[tuple], stored: List[tuple]) -> tuple[int, int, int]:
        """(live end, stored end, length) of the run where *live* repeats the end of *stored*.

        The kept tail is stored without gaps, and rows the store lacks can only
        follow it. Position therefore decides, not text: a short message that
        was summarized long ago and is now sent again is not in the run. Of two
        equally long runs the first one wins, so a doubtful row is stored.
        """

        def length(live_end: int, stored_end: int) -> int:
            size = 0
            while size < min(live_end, stored_end) and live[live_end - 1 - size] == stored[stored_end - 1 - size]:
                size += 1
            return size

        best = (0, 0, 0)
        for live_end in range(1, len(live) + 1):
            size = length(live_end, len(stored))
            if size > best[2]:
                best = (live_end, len(stored), size)
        if best[2]:
            return best
        # The host dropped the last stored rows (undo, retry).
        places: Dict[tuple, List[int]] = {}
        for index, key in enumerate(stored):
            places.setdefault(key, []).append(index + 1)
        for live_end in range(1, len(live) + 1):
            for stored_end in places.get(live[live_end - 1], ()):
                size = length(live_end, stored_end)
                has_call = any(key[1] or key[2] for key in live[live_end - size:live_end])
                if (size > 1 or has_call) and size >= best[2]:
                    if size > best[2] or live_end == best[0]:
                        best = (live_end, stored_end, size)
        return best

    @staticmethod
    def _match_merge(text, slots, layout, receipts, positions, turn):
        """Longest certified prefix. Layout boundaries outrank paragraph breaks."""
        conflict = False
        known = [v for v in slots if v]
        if not known or not isinstance(text, str):
            return None, False
        for digest, size, prior, refs in receipts:
            # Replacements are appended after the original reply. Physical
            # order constrains anonymous gaps, not an ordered UID witness.
            same_turn = turn is None or positions[refs[0]][0] == turn
            if not same_turn and (None in prior or None in slots):
                continue
            exact = size == len(text)
            if conflict and not exact:
                break
            if not exact and not text.startswith("\n\n", size):
                continue
            if hashlib.sha256(text[:size].encode()).hexdigest() != digest:
                continue
            old = [v for v in prior if v]
            if not old:
                continue
            if layout:
                n = len(prior)
                if sum(len(p["content"]) + 2 for p in layout[:n]) - 2 != size:
                    continue
            # Without spans the host omits anonymous slots. Accept additions
            # only where an actual gap was recorded, never a changed UID.
            if not layout and not exact and known[:len(old)] == old:
                return (size, prior, refs), False
            filled = slots[:len(prior)]
            if (len(filled) == len(prior) and all(not a or a == b for a, b in zip(prior, filled))
                    and (not exact or len(slots) == len(prior))):
                return (size, filled, refs), False
            if not layout and exact and known == old:
                return (size, prior, refs), False
            conflict |= exact and (same_turn or not set(known).isdisjoint(old))
        return None, conflict

    def _drop_stored_tight_rows(
        self, rows: List[tuple[int, Dict[str, Any]]], *, original_by_index: List[Dict[str, Any]], plans=None
    ) -> List[tuple[int, Dict[str, Any]]]:
        """Rows of a tightened list that the store lacks, for an engine that did not build the list."""
        lead = self._leading_anchor_count(original_by_index)
        rows = [
            (index, row) for index, row in rows
            if not (index < lead + 2 and self._is_replayed_context_scaffold_message(row))
        ]
        stored: List[tuple] = []
        turns = [[]]
        owners = {}
        versions = {}
        positions, by_position, replies = {}, {}, {}
        pending = []
        after = 0
        try:
            while page := self._store.get_lineage_messages_after(
                self._session_id, self._conversation_id, after_store_id=after
            ):
                mapping = self._store.user_turn_ids([r["store_id"] for r in page if r["role"] == "user"])
                for row in page:
                    stored.append(self._tight_row_key(row))
                    if row.get("role") == "user":
                        location = len(turns) - 1, len(turns[-1])
                        positions[row["store_id"]] = location
                        by_position[location] = row["store_id"]
                        registered = mapping.get(row["store_id"], [])
                        ids = [uid for uid in registered if uid]
                        for uid in ids:
                            owners[uid] = location
                            versions.setdefault(uid, []).append(location)
                        turns[-1].append((stored[-1], row.get("content"), ids, bool(registered)))
                    elif turns[-1] and _is_delivered_reply(row):
                        replies[len(turns)-1] = stored[-1]
                        turns.append([])
                after = page[-1]["store_id"]
            receipts = sorted(self._store.merge_receipts(positions), key=lambda item: -item[1])
        except Exception as exc:  # a row stored twice is better than a lost one
            logger.warning("LCM tight replay check skipped (store read failed): %s", exc)
            return rows
        # Align the first retained request to its turn, then advance only
        # forwards. A delivered reply closes that turn even on partial retry.
        # Each part is either a known row, a fresh user piece, or a non-user
        # still subject to the ordinary tail check.
        parts = []
        logical = turn = offset = certified = None
        fresh_turn = False
        for index, row in rows:
            if row.get("role") != "user":
                key = self._tight_row_key(row)
                accounted = certified is not None and replies.get(certified) == key
                parts.append((key, index, row, True if fresh_turn and _is_delivered_reply(row)
                              else False if accounted else None))
                if _is_delivered_reply(row):
                    certified = None
                    fresh_turn = False
                    if turn is not None:
                        logical = (logical if logical is not None else turn) + 1
                        turn, offset = logical, 0
                continue
            original = original_by_index[index]
            user = dict(row)
            for field in ("message_uid", "_absorbed_message_uids", "_merged_turn_spans"):
                if field in original:
                    user[field] = original[field]
            pieces = layout = self._split_live_user(user)
            has_layout = pieces[0] is not user
            text = original.get("content")
            slots = ([p.get("message_uid") for p in pieces] if has_layout else self._turn_ids(user))
            refs = []
            match, conflict = self._match_merge(text, slots, pieces if has_layout else [], receipts, positions, turn)
            if match:
                size, prefix, previous = match
                refs.extend(previous)
                for ref in refs:
                    t, j = positions[ref]
                    parts.append((turns[t][j][0], index, user, False))
                turn, offset = t, j + 1
                certified = turn
                if size == len(text):
                    # A sliced commit may have certified only the user row.
                    fresh_turn = certified not in replies
                    if prefix == slots and not any(r == refs and u == slots and size == length
                                                   for _, length, u, r in receipts):
                        pending.append((text, slots, refs))
                    continue
                if has_layout:
                    pieces = pieces[len(prefix):]
                else:
                    remaining = slots[sum(bool(v) for v in prefix):]
                    slots = prefix + remaining
                    pieces = [self._user_piece(user, text[size + 2:], remaining)]
            # An earlier version may predate the first receipt (e.g. the
            # original request separated from its continuation by tools).
            # Verify a whole prior layout, never infer a new split from it.
            if not match and not conflict and not has_layout and slots and isinstance(text, str):
                for _, _, prior, previous in receipts:
                    if prior != slots or len(previous) != len(slots):
                        continue
                    t = positions[previous[0]][0]
                    if turn is not None and turn != t:
                        continue
                    originals = [next((j for k, j in versions.get(uid, ()) if k == t), None) for uid in slots]
                    if None in originals:
                        continue
                    rows_at = [turns[t][j] for j in originals]
                    if not all(group == [uid] and isinstance(raw, str)
                               for (_, raw, group, _), uid in zip(rows_at, slots)):
                        continue
                    if "\n\n".join(item[1] for item in rows_at) != text:
                        continue
                    refs = [by_position[t, j] for j in originals]
                    pending.append((text, slots, refs))
                    parts.extend((item[0], index, user, False) for item in rows_at)
                    turn, offset, certified = t, originals[-1] + 1, t
                    break
                if refs:
                    continue
            if conflict:
                fresh_turn = True
                refs.append(-len(parts)-1)
                parts.append((self._tight_row_key(user), index, user, True))
                pending.append((text, slots, refs))
                continue
            if isinstance(text, str) and (has_layout or len(slots) > 1 or match or "\n\n" in text):
                pending.append((text, slots, refs))
            # Collapse only a previously committed group; a subsequent
            # append with a live layout must still split every new turn.
            grouped = []
            pos = 0
            while pos < len(pieces):
                uid = pieces[pos].get("message_uid")
                if isinstance(uid, str) and uid in owners:
                    t, j = owners[uid]
                    _, raw, group, _ = turns[t][j]
                    chunk = pieces[pos:pos + len(group)]
                    if (len(group) > 1 and [p.get("message_uid") for p in chunk] == group
                            and "\n\n".join(p["content"] for p in chunk) == raw):
                        grouped.append(self._user_piece(user, raw, group))
                        pos += len(group)
                        continue
                grouped.append(pieces[pos])
                pos += 1
            # Certify each committed prefix too. If a writer stops mid-batch,
            # already matched anonymous constituents belong to that prefix.
            prefix_count = len(slots) - len(pieces)
            for number, piece in enumerate(grouped):
                if has_layout and number and refs:
                    pending.append(("\n\n".join(p["content"] for p in layout[:prefix_count]),
                                    slots[:prefix_count], refs.copy()))
                prefix_count += max(1, len(self._turn_ids(piece)))
                ids = self._turn_ids(piece)
                start = len(parts)
                text = piece.get("content")
                key = self._tight_row_key(piece)
                if ids and ids[0] in owners and piece.get("message_uid"):
                    turn, offset = owners[ids[0]]
                    for t, j in reversed(versions[ids[0]]):
                        raw = turns[t][j][1]
                        if t == turn and (raw == text or (not has_layout and isinstance(text, str)
                                                          and raw and text.startswith(raw + "\n\n"))):
                            offset = j
                            break
                elif turn is None:
                    turn, offset = len(turns), 0
                    # Anonymous replay: prefer the longest *complete* stored
                    # prefix, not a shorter same-text request in a later turn.
                    best = 0
                    for n in reversed(range(len(turns))):
                        for j, (k, raw, known, registered) in enumerate(turns[n]):
                            if ids and registered and piece.get("message_uid"):
                                continue
                            if not isinstance(text, str):
                                if k == key and not best:
                                    turn, offset, best = n, j, 1
                                continue
                            pos = 0
                            for _, old, _, _ in turns[n][j:]:
                                if not old or not text.startswith(old, pos):
                                    break
                                pos += len(old)
                                if pos != len(text) and not text.startswith("\n\n", pos):
                                    break
                                if pos > best:
                                    turn, offset, best = n, j, pos
                                pos += 2
                candidates = turns[turn] if turn < len(turns) else []
                while offset < len(candidates):
                    old_key, raw, known, registered = candidates[offset]
                    if ids and ids[0] in owners and owners[ids[0]][0] == turn and not known:
                        # A late identity was appended after its anonymous copy.
                        # Skip the copy only when the registered text also fits.
                        target = owners[ids[0]][1]
                        registered_text = candidates[target][1]
                        if target > offset and text == registered_text:
                            offset = target
                            continue
                    if registered and not known and ids and ids[0] not in owners and piece.get("message_uid"):
                        break  # Late identity or a genuine resend: preserve it.
                    if known and ids and ids[:len(known)] != known:
                        break
                    exact = text == raw or (not isinstance(text, str) and key == old_key)
                    # Never peel a stored paragraph off a validated constituent.
                    if not exact and (has_layout or not (
                        isinstance(text, str) and raw and text.startswith(raw + "\n\n")
                    )):
                        break
                    # Unmapped old rows have no recoverable identity. Only
                    # consume their literal prefix, one occurrence at a time.
                    if exact and ids and known and ids != known:
                        break
                    refs.append(by_position[turn, offset])
                    parts.append((old_key, index, piece, False))
                    offset += 1
                    if exact:
                        piece = None
                        break
                    text = text[len(raw) + 2:]
                    # An anonymous constituent before a registered UID does
                    # not consume that UID. Old databases have no mapping.
                    if known or (not registered and ids and ids[0] not in owners and piece.get("message_uid")):
                        ids = ids[len(known) or 1:]
                    piece = self._user_piece(piece, text, ids)
                    key = self._tight_row_key(piece)
                if piece is not None:
                    if has_layout and ids and ids[0] in owners:
                        # An edited constituent still occupies its old slot.
                        offset += 1
                    # A mismatch at an anonymous slot also invalidates the
                    # entire tentative split: the preceding paragraph may
                    # be part of an edited message rather than a boundary.
                    if len(parts) > start and ids and (ids[0] in owners or (
                        offset < len(candidates) and registered and not known
                        and not (raw and (text == raw or text.startswith(raw + "\n\n")))
                    )):
                        # Conflict in the middle of a known prefix: keep the
                        # opaque input intact and bind its identities together.
                        del refs[-(len(parts)-start):]
                        del parts[start:]
                        piece, key = user, self._tight_row_key(user)
                    refs.append(-len(parts)-1)
                    parts.append((key, index, piece, True))
        keys = [key for key, _, _, _ in parts]
        live_end, stored_end, size = self._tight_replay_run(keys, stored)
        earlier = Counter(stored[:stored_end - size])
        kept = []
        batch = {}
        for number, (key, index, row, fresh) in enumerate(parts):
            if fresh is None:
                if number < live_end - size and earlier[key] > 0:
                    earlier[key] -= 1
                    continue
                if live_end - size <= number < live_end:
                    continue
            if fresh is not False:
                kept.append((index, row))
                batch[-number-1] = -len(kept)
        if plans is not None:
            for text, slots, refs in pending:
                plans.append((hashlib.sha256(text.encode()).hexdigest(), len(text), slots,
                              [batch[v] if v < 0 else v for v in refs]))
        self._last_ingest_reconciliation = {
            "action": "matched tightened context",
            "reason": "replayed tightened context" if size else "tightened context without stored tail",
            "cursor": 0,
            "incoming": len(original_by_index),
            "session_count": len(stored),
            "stored_tail_count": size,
            "replay_dedupe_skipped": len(rows) - len(kept),
            "replay_dedupe_kept": len(kept),
        }
        logger.info(
            "LCM tight replay: session=%s skipped %d already-stored rows, kept %d new",
            self._session_id, len(rows) - len(kept), len(kept),
        )
        return kept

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
        tightened_before = any(self._opens_tightened_context(row) for row in messages)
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
        # From the input: the normal pass may have dropped a user row that the
        # host had merged into the summary. Its tail is a suffix of the input.
        room = self._tight_room(after - _request_tokens(result) + _request_tokens(compacted))
        pinned = self._tight_rows_that_fit(messages, tail_count, room)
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
                "content": f"{row['content']}\n{_FULL_RESULT_NOTE.format(store_id)}",
            }
        if rows != messages and self._last_compression_status != "compacted":
            self._last_compression_status = "sanitized"
            self._last_compression_noop_reason = ""
        return rows