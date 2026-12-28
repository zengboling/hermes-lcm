"""Rows and session changes of a delegate child that storage did not accept yet.

A child must keep shrinking while ``lcm.db`` is locked or unwritable, so rows
may have to leave its context before they can be stored. Every failed storage
step is queued here, in order, and replayed before the next ingest. At any time
a row is stored, queued, or in the live list behind the ingest cursor.

The queue lives in memory. If the process exits before storage recovers, the
queued rows are missing from LCM; the host's ``state.db`` still has them.
"""

from __future__ import annotations

import copy
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from .compaction import compress_boundary_fingerprint
from .message_content import normalize_content_value
from .sqlite_util import _sqlite_busy_timeout_ms, _temporary_sqlite_busy_timeout

logger = logging.getLogger(__name__)

# The end of a shortened result, or the frame around an excerpt.
_SHORTENED_RESULT_RE = re.compile(
    r" — full result: [^\r\n]*cache/pruned/[A-Za-z0-9_.-]+(?=\s|\Z)"
    r"| output demoted at compaction — [\d,]+ chars preserved in session history\."
    r"|\n--- end of head / start of tail ---\n"
    r"|\[full result is stored in LCM, tool_call_id [^\]\r\n]*\]\Z"
)

_RETRY_FIRST_SECONDS = 5.0
_RETRY_MAX_SECONDS = 60.0

# Children that ended with a queue. The strong reference keeps the engine and
# its connections alive until the queue is written or a continued child takes it.
_PARKED: dict[tuple[str, str], Any] = {}
_PARKED_LOCK = threading.Lock()
_retry_thread: threading.Thread | None = None


@dataclass
class PendingStep:
    """One storage step to repeat: ``rows``, ``bind``, ``rotate``, ``resume`` or ``finalize``."""

    kind: str
    session_id: str
    conversation_id: str
    rows: List[Dict[str, Any]] = field(default_factory=list)
    reconcile: bool = False
    new_session_id: str = ""
    kwargs: Dict[str, Any] = field(default_factory=dict)


def retry_parked_children() -> int:
    """Try to write the queues of ended children; return how many remain."""
    with _PARKED_LOCK:
        parked = list(_PARKED.items())
    for key, engine in parked:
        with engine._child_lock:
            with _PARKED_LOCK:
                if _PARKED.get(key) is not engine:
                    continue  # continued meanwhile
            try:
                engine._flush_child_pending()
            except Exception as exc:
                logger.debug("LCM delegate child %s is still waiting for storage: %s", key[1], exc)
                continue
            with _PARKED_LOCK:
                if _PARKED.get(key) is engine:
                    del _PARKED[key]
    with _PARKED_LOCK:
        return len(_PARKED)


def _retry_loop() -> None:
    global _retry_thread
    delay = _RETRY_FIRST_SECONDS
    wait = threading.Event()
    while True:
        wait.wait(delay)
        try:
            retry_parked_children()
        except Exception:
            logger.warning("LCM delegate child storage retry failed", exc_info=True)
        delay = min(delay * 2, _RETRY_MAX_SECONDS)
        with _PARKED_LOCK:
            if not _PARKED:
                _retry_thread = None
                return


class ChildPendingMixin:
    def _init_child_pending(self) -> None:
        self._child_pending: List[PendingStep] = []
        self._child_lock = threading.RLock()
        self._child_ingest_active = False
        self._child_ending = False

    def _child_key(self) -> tuple[str, str]:
        return str(getattr(self._store, "db_path", "")), str(self._session_id or "")

    # -- queueing ----------------------------------------------------------

    def _rollback_child_storage(self) -> None:
        """Drop what a failed step left uncommitted.

        After a failed COMMIT the connection keeps its write lock, which would
        block every other session, this child's next run included.
        """
        for helper in (self._store, self._dag, self._lifecycle):
            conn = getattr(helper, "_conn", None)
            try:
                if conn is not None and conn.in_transaction:
                    conn.rollback()
            except Exception:
                logger.debug("LCM rollback failed for delegate child %s", self._session_id, exc_info=True)

    def _queue_child_step(self, step: PendingStep, error: Exception) -> None:
        self._rollback_child_storage()
        self._child_pending.append(step)
        logger.warning(
            "LCM storage failed for delegate child %s (%s: %s); queued %s%s for a later write. "
            "If this process exits first, LCM will miss them and only the host state.db has the originals.",
            step.session_id,
            type(error).__name__,
            error,
            step.kind,
            f" ({len(step.rows)} messages)" if step.rows else "",
        )

    def _queue_child_rows(self, messages: List[Dict[str, Any]], error: Exception) -> None:
        """Queue what the store lacks of *messages* and count the list as handled."""
        self._realign_child_cursor(messages)
        reconcile = self._ingest_cursor_needs_reconcile
        rows = messages if reconcile else messages[max(0, self._ingest_cursor):]
        if rows:
            # Copies: the host edits rows in place when it merges turns.
            self._queue_child_step(
                PendingStep("rows", self._session_id, self._conversation_id, copy.deepcopy(rows), reconcile), error
            )
        self._ingest_cursor_needs_reconcile = False
        self._set_child_cursor(messages)

    # -- writing -----------------------------------------------------------

    def _flush_child_pending(self) -> None:
        """Write the queue in order. Raises, keeping the unwritten part, if storage still fails."""
        with self._child_lock:
            if not self._child_pending:
                return
            live = (self._session_id, self._owned_delegate_session_id, self._conversation_id)
            cursor = (self._ingest_cursor, self._ingest_cursor_needs_reconcile, self._child_cursor_anchor)
            was_active, self._child_ingest_active = self._child_ingest_active, True
            written = 0
            try:
                connections = [getattr(s, "_conn", None) for s in (self._lifecycle, self._dag)]
                with _temporary_sqlite_busy_timeout(connections, _sqlite_busy_timeout_ms(self._store._conn)):
                    while self._child_pending:
                        step = self._child_pending[0]
                        self._session_id = self._owned_delegate_session_id = step.session_id
                        self._conversation_id = step.conversation_id or self._conversation_id or step.session_id
                        self._run_child_step(step)
                        self._child_pending.pop(0)
                        written += len(step.rows)
            except BaseException:
                self._rollback_child_storage()
                self._conversation_id = live[2]
                raise
            finally:
                self._session_id, self._owned_delegate_session_id = live[:2]
                self._ingest_cursor, self._ingest_cursor_needs_reconcile, self._child_cursor_anchor = cursor
                self._child_ingest_active = was_active
                # These describe the replayed batch, not the live list.
                self._last_active_replay_source_identities = []
                self._last_active_replay_messages = []
                self._clear_session_end_evidence()
            logger.info("LCM storage recovered for delegate child %s; %d queued messages written", live[0], written)

    def _run_child_step(self, step: PendingStep) -> None:
        if step.kind == "rows":
            self._ingest_cursor = 0
            self._ingest_cursor_needs_reconcile = step.reconcile
            self._child_cursor_anchor = None
            self._ingest_messages(step.rows)
        elif step.kind == "bind":
            self._bind_lifecycle_state(step.session_id)
        elif step.kind == "rotate":
            self._continue_compression_boundary(step.new_session_id, step.session_id, dict(step.kwargs))
        elif step.kind == "resume":
            self._lifecycle.resume_compression_session(
                self._conversation_id, step.session_id, self._last_compacted_store_id
            )
        elif step.kind == "finalize":
            self._lifecycle.finalize_session(
                self._conversation_id, step.session_id, frontier_store_id=self._last_compacted_store_id
            )

    def _ingest_delegate_child(
        self, messages: List[Dict[str, Any]], on_close_accounted: Callable[..., None] | None
    ) -> List[Dict[str, Any]]:
        """Ingest, queue first; on failure the cursor state is as before the call."""
        with self._child_lock:
            self._unpark_child()
            self._flush_child_pending()
            before = (self._ingest_cursor, self._ingest_cursor_needs_reconcile, self._child_cursor_anchor)
            self._child_ingest_active = True
            try:
                return self._ingest_messages(messages, _on_close_accounted=on_close_accounted)
            except BaseException:
                self._ingest_cursor, self._ingest_cursor_needs_reconcile, self._child_cursor_anchor = before
                raise
            finally:
                self._child_ingest_active = False

    # -- session changes ---------------------------------------------------

    def _child_storage_step(self, step: PendingStep) -> bool:
        """Run one session change after the queue, or queue it; whether it was written."""
        with self._child_lock:
            self._unpark_child()
            try:
                self._flush_child_pending()
                self._run_child_step(step)
                return True
            except Exception as exc:
                self._queue_child_step(step, exc)
                return False

    def _bind_delegate_child(self, session_id: str) -> None:
        """Bind a claimed child, taking over the queue of an ended run of the same child."""
        with _PARKED_LOCK:
            earlier = _PARKED.pop(self._child_key(), None)
        if earlier is not None and earlier is not self:
            with earlier._child_lock:
                self._child_pending = [*earlier._child_pending, *self._child_pending]
                earlier._child_pending = []
        # The lane is the child's own id unless the store knows an earlier one.
        self._conversation_id = session_id
        if not self._child_storage_step(PendingStep("bind", session_id, "")):
            self._conversation_id = session_id
            self._register_active_engine_binding()

    def _rotate_delegate_child(self, session_id: str, old_session_id: str, kwargs: Dict[str, Any]) -> None:
        self._unpark_child()  # filed under the old id
        step = PendingStep("rotate", old_session_id, self._conversation_id, new_session_id=session_id, kwargs=dict(kwargs))
        conversation_id = self._conversation_id
        written = self._child_storage_step(step)
        self._owned_delegate_session_id = session_id
        if not written:
            # Keep serving the child under its new id; the store follows later.
            self._apply_session_start_metadata(session_id, kwargs)
            self._conversation_id = conversation_id
            self._register_active_engine_binding()

    def _resume_delegate_child(self, session_id: str) -> Any:
        """Lifecycle owner for an in-place boundary, or None if the store did not answer."""
        with self._child_lock:
            self._unpark_child()
            try:
                self._flush_child_pending()
                return self._lifecycle.resume_compression_session(
                    self._conversation_id, session_id, self._last_compacted_store_id
                )
            except Exception as exc:
                self._queue_child_step(PendingStep("resume", session_id, self._conversation_id), exc)
                self._session_end_compaction_pending = None
                return None

    def _end_delegate_child(self, session_id: str, messages: List[Dict[str, Any]]) -> Any:
        """Run the normal session end; queue and keep retrying whatever it could not store."""
        marker = self._compress_boundary_marker
        covered = bool(
            marker and messages and compress_boundary_fingerprint(messages) == marker.get("input_fingerprint")
        )
        self._child_ending = True
        error: Exception | None = None
        result = None
        try:
            result = self.on_session_end(session_id, messages)
        except Exception as exc:
            error = exc
        finally:
            self._child_ending = False
            self._rollback_child_storage()
        with self._child_lock:
            reason = error or RuntimeError(getattr(result, "reason", "") or "storage unavailable")
            if messages and not covered:
                self._realign_child_cursor(messages)
                if self._ingest_cursor_needs_reconcile or self._ingest_cursor < len(messages):
                    self._queue_child_rows(messages, reason)
            if self._child_pending:
                self._child_pending.append(PendingStep("finalize", session_id, self._conversation_id))
                self._park_child()
        if error is not None:
            raise error
        return result

    # -- ended children ----------------------------------------------------

    def _park_child(self) -> None:
        global _retry_thread
        with _PARKED_LOCK:
            _PARKED[self._child_key()] = self
            if _retry_thread is None:
                _retry_thread = threading.Thread(target=_retry_loop, name="lcm-child-storage-retry", daemon=True)
                _retry_thread.start()

    def _unpark_child(self) -> None:
        with _PARKED_LOCK:
            if _PARKED.get(self._child_key()) is self:
                del _PARKED[self._child_key()]

    def _abandon_child_pending(self) -> None:
        """Last attempt before the storage connections close."""
        if not self._child_pending:
            return
        self._unpark_child()
        try:
            self._flush_child_pending()
        except Exception as exc:
            logger.error(
                "LCM closed the storage of delegate child %s with %d messages unwritten (%s); "
                "only the host state.db has them",
                self._session_id,
                sum(len(step.rows) for step in self._child_pending),
                exc,
            )
            self._child_pending = []

    # -- replay of a resumed child -----------------------------------------

    def _child_lane_session_ids(self) -> List[str]:
        """This child's ids, oldest first; more than one after an id rotation."""
        found = self._store._conn.execute(
            "SELECT session_id FROM messages WHERE conversation_id = ? OR session_id = ? "
            "GROUP BY session_id ORDER BY MIN(store_id)",
            (self._conversation_id or self._session_id, self._session_id),
        ).fetchall()
        return [row[0] for row in found]

    @staticmethod
    def _child_row_is_shortened(text: str, stored_text: str) -> bool:
        """Whether *text* is what compaction left of the stored result."""
        return (
            text.endswith("…")
            or stored_text.startswith(text)
            # Put in by the sanitizer for a call whose result was dropped.
            or text.startswith("[Result from earlier conversation")
            # An excerpt or archive stub, from this plugin or from the host.
            or (
                text.startswith("[")
                and len(text) < len(stored_text)
                and _SHORTENED_RESULT_RE.search(text) is not None
            )
        )

    def _drop_stored_child_rows(
        self, rows: List[tuple[int, Dict[str, Any]]], originals: List[Dict[str, Any]]
    ) -> List[tuple[int, Dict[str, Any]]]:
        """Keep the rows of a replayed child transcript that the store lacks.

        The transcript is what compaction left: some rows are gone, some tool
        results are shortened, and new rows follow. Tool call ids find the last
        stored row. Text rows before it are matched by count, and text rows
        after it in order, so a new "Done." is not taken for an earlier one.
        """
        stored: List[tuple[tuple, str]] = []
        for session_id in self._child_lane_session_ids():
            after = 0
            while page := self._store.get_session_messages_after(session_id, after_store_id=after):
                for row in page:
                    key = self._replay_dedupe_key(
                        row.get("role"), row.get("content"), row.get("tool_call_id"), row.get("tool_calls")
                    )
                    stored.append((key, normalize_content_value(row.get("content")) or ""))
                after = page[-1]["store_id"]
        if not stored:
            return rows
        by_key: Dict[tuple, List[int]] = {}
        by_call: Dict[tuple, List[int]] = {}
        for at, (key, _text) in enumerate(stored):
            by_key.setdefault(key, []).append(at)
            if key[2] or key[3]:
                by_call.setdefault((key[0], *key[2:]), []).append(at)

        keys: List[tuple] = []
        matched: Dict[int, int] = {}
        for index, (absolute, message) in enumerate(rows):
            row = originals[absolute] if 0 <= absolute < len(originals) else message
            key = self._replay_dedupe_key(
                row.get("role"), row.get("content"), row.get("tool_call_id"), row.get("tool_calls")
            )
            keys.append(key)
            if not (key[2] or key[3]):
                continue
            text = normalize_content_value(row.get("content")) or ""
            same = by_key.get(key) or [
                at for at in by_call.get((key[0], *key[2:]), []) if self._child_row_is_shortened(text, stored[at][1])
            ]
            free = [at for at in same if at not in matched.values()]
            if free:
                matched[index] = free[0]
        last_index = max(matched, default=-1)
        last_stored = max(matched.values(), default=-1)
        if last_index < 0:
            # No tool call to go by. The last user row is the new instruction,
            # even if it repeats an earlier one.
            last_index, last_stored = len(rows) - 1, len(stored) - 1
            if rows[-1][1].get("role") == "user":
                last_index -= 1

        kept: List[tuple[int, Dict[str, Any]]] = []
        used: set[int] = set(matched.values())
        following = last_stored + 1
        for index, row in enumerate(rows):
            if index in matched:
                continue
            key = keys[index]
            if not (key[2] or key[3]):
                first = 0 if index <= last_index else following
                stop = last_stored + 1 if index <= last_index else len(stored)
                at = next((at for at in by_key.get(key, []) if first <= at < stop and at not in used), None)
                if at is not None:
                    used.add(at)
                    if index > last_index:
                        following = at + 1
                    continue
            kept.append(row)
        return kept
