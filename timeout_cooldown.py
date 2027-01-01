"""Host-compatible compression-failure and timeout cooldown support.

Aligns :class:`hermes_lcm.engine.LCMEngine` with Hermes' native
``ContextCompressor`` cooldown contract:

- ``record_timeout_failure(error, failure_kind="timeout")`` escalates on the
  host's ``(60, 300, 900)`` second ladder (floored at the host's resolved idle
  stall window) and stamps ``backoff:<kind>:strategy=<mode>: <error>``.
- ``get_active_compression_failure_cooldown(refresh=False)`` reads in-memory
  monotonic state and round-trips through the bound ``persistence.messages``
  writer handle (or legacy ``session_db`` methods when present), ignoring
  pre-agent hygiene-only markers.
- ``_clear_compression_failure_cooldown()`` obeys both the host's
  cooperative cancellation check (F4) and outer-engine attempt ownership so a
  cancelled or superseded attempt never clears a newer attempt's cooldown.
"""

from __future__ import annotations

import importlib
import logging
import threading
import time
from typing import Any, Optional

from .bypass import _summary_attempt_is_current

logger = logging.getLogger(__name__)

_TIMEOUT_COOLDOWN_LADDER = (60, 300, 900)
_HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS: tuple[str, ...] = (
    "session hygiene compression timed out",
    "hygiene compression deferred: turn-hold budget expired",
)
_TIMEOUT_ERROR_PREFIX = "backoff:"


def _is_hygiene_preagent_only_cooldown(error: object) -> bool:
    """Return True for a cooldown marker owned only by pre-agent hygiene."""
    text = str(error or "").strip().casefold()
    return any(marker in text for marker in _HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS)


def _resolve_host_idle_timeout_seconds() -> float:
    """Return the host's configured compression idle timeout (0.0 if unavailable)."""
    try:
        module = importlib.import_module("agent.conversation_compression")
        resolver = getattr(module, "resolve_context_compression_timeouts", None)
        if not callable(resolver):
            return 0.0
        idle, _ceiling = resolver()
        return max(0.0, float(idle))
    except Exception:
        return 0.0


class TimeoutCooldownMixin:
    """Session-scoped compression failure/timeout cooldown matching ContextCompressor."""

    def _init_timeout_cooldown_state(self) -> None:
        self._cooldown_lock = threading.RLock()
        self._session_db: Any = None
        self._persistence: Any = None
        self._cooldown_session_id: str = ""
        self._summary_failure_cooldown_until: float = 0.0
        self._last_summary_error: Optional[str] = None
        self._cooldown_persist_failed: bool = False
        self._last_cooldown_refresh_was_authoritative: Optional[bool] = None
        self._consecutive_timeout_failures: int = 0

    def _reset_timeout_cooldown_state(self, *, clear_store_binding: bool = False) -> None:
        with self._cooldown_lock:
            self._summary_failure_cooldown_until = 0.0
            self._last_summary_error = None
            self._cooldown_persist_failed = False
            self._last_cooldown_refresh_was_authoritative = None
            self._consecutive_timeout_failures = 0
            if clear_store_binding:
                self._session_db = None
                self._persistence = None
                self._cooldown_session_id = ""

    def _effective_cooldown_session_id(self) -> str:
        return str(self._cooldown_session_id or self._session_id or "")

    def _cooldown_store_interface(self) -> Any:
        """Return the writable host ``persistence`` handle beside ``_session_db``."""
        session_db = getattr(self, "_session_db", None)
        persistence = getattr(self, "_persistence", None)
        if session_db is None or persistence is None:
            return None
        if getattr(persistence, "read_only", False) or getattr(session_db, "read_only", False):
            return None
        if getattr(persistence, "messages", None) is None:
            return None
        return persistence

    def _read_cooldown_row_snapshot(self) -> tuple[str, Optional[dict[str, Any]]]:
        session_id = self._effective_cooldown_session_id()
        if not session_id:
            return "unavailable", None
        store = self._cooldown_store_interface()
        if store is not None:
            reader = getattr(store.messages, "read_compression_cooldown_snapshot", None)
            if not callable(reader):
                return "unavailable", None
            try:
                snapshot = reader(session_id)
                return "ok", {
                    "session_exists": bool(snapshot.present),
                    "cooldown_until": snapshot.until,
                    "error": snapshot.error,
                }
            except Exception as exc:
                logger.debug("LCM compression cooldown snapshot read failed: %s", exc)
                return "error", None
        session_db = getattr(self, "_session_db", None)
        legacy_reader = (
            getattr(session_db, "get_compression_failure_cooldown_row", None)
            if session_db is not None
            else None
        )
        if not callable(legacy_reader):
            return "unavailable", None
        try:
            row = legacy_reader(session_id)
            return "ok", row if isinstance(row, dict) else None
        except Exception as exc:
            logger.debug("LCM legacy compression cooldown snapshot read failed: %s", exc)
            return "error", None

    def _read_active_cooldown_row(self) -> tuple[str, Optional[dict[str, Any]]]:
        session_id = self._effective_cooldown_session_id()
        if not session_id:
            return "unavailable", None
        store = self._cooldown_store_interface()
        if store is not None:
            reader = getattr(store.messages, "read_compression_cooldown", None)
            if not callable(reader):
                return "unavailable", None
            try:
                now = time.time()
                cooldown = reader(session_id, now)
                if cooldown is None:
                    return "ok", None
                until = float(cooldown.until)
                return "ok", {
                    "cooldown_until": until,
                    "remaining_seconds": until - now,
                    "error": cooldown.error,
                }
            except Exception as exc:
                logger.debug("LCM compression cooldown lookup failed: %s", exc)
                return "error", None
        session_db = getattr(self, "_session_db", None)
        getter = (
            getattr(session_db, "get_compression_failure_cooldown", None)
            if session_db is not None
            else None
        )
        if not callable(getter):
            return "unavailable", None
        try:
            state = getter(session_id)
            return "ok", state if isinstance(state, dict) else None
        except Exception as exc:
            logger.debug("LCM legacy compression cooldown lookup failed: %s", exc)
            return "error", None

    def _write_cooldown_row(self, cooldown_until: float, error: Optional[str]) -> bool:
        session_id = self._effective_cooldown_session_id()
        if not session_id:
            return False
        store = self._cooldown_store_interface()
        if store is not None:
            recorder = getattr(store.messages, "record_compression_cooldown", None)
            if not callable(recorder):
                return False
            try:
                recorder(session_id, cooldown_until, error)
                return True
            except Exception as exc:
                logger.info("LCM compression failure cooldown persist failed: %s", exc)
                return False
        session_db = getattr(self, "_session_db", None)
        legacy_recorder = (
            getattr(session_db, "record_compression_failure_cooldown", None)
            if session_db is not None
            else None
        )
        if not callable(legacy_recorder):
            return False
        try:
            legacy_recorder(session_id, cooldown_until, error)
            return True
        except Exception as exc:
            logger.info("LCM legacy compression failure cooldown persist failed: %s", exc)
            return False

    def _clear_cooldown_row(self) -> bool:
        session_id = self._effective_cooldown_session_id()
        if not session_id:
            return False
        store = self._cooldown_store_interface()
        if store is not None:
            clearer = getattr(store.messages, "clear_compression_cooldown", None)
            if not callable(clearer):
                return False
            try:
                clearer(session_id)
                return True
            except Exception as exc:
                logger.info("LCM compression failure cooldown clear failed: %s", exc)
                return False
        session_db = getattr(self, "_session_db", None)
        legacy_clearer = (
            getattr(session_db, "clear_compression_failure_cooldown", None)
            if session_db is not None
            else None
        )
        if not callable(legacy_clearer):
            return False
        try:
            legacy_clearer(session_id)
            return True
        except Exception as exc:
            logger.info("LCM legacy compression failure cooldown clear failed: %s", exc)
            return False

    def _persisted_timeout_streak(self) -> int:
        status, row = self._read_cooldown_row_snapshot()
        if status != "ok" or not isinstance(row, dict):
            return 0
        error = row.get("error")
        return int(isinstance(error, str) and error.startswith(_TIMEOUT_ERROR_PREFIX))

    def bind_session_state(
        self,
        session_db: Any = None,
        session_id: str = "",
        *,
        persistence: Any = None,
    ) -> None:
        """Bind host session persistence for durable cooldown round-trips.

        Stores the cooldown binding separately in ``_cooldown_session_id`` so
        calling this before ``on_session_start()`` does not short-circuit LCM's
        own session initialization or filter reconciliation.
        """
        if self._in_process_parent_session_id({}) and self._session_id and not self._owns_delegate_child():
            logger.debug(
                "LCM bind_session_state ignored for auxiliary child while bound to %s",
                self._session_id,
            )
            return
        with self._cooldown_lock:
            if (
                persistence is None
                and session_db is not None
                and session_db is getattr(self, "_session_db", None)
            ):
                persistence = getattr(self, "_persistence", None)
            self._session_db = session_db
            self._persistence = persistence
            self._cooldown_session_id = str(session_id or "")
            self._summary_failure_cooldown_until = 0.0
            self._cooldown_persist_failed = False
            self._last_summary_error = None
            self._last_cooldown_refresh_was_authoritative = None
            self._consecutive_timeout_failures = self._persisted_timeout_streak()
            self.get_active_compression_failure_cooldown()

    def _sync_cooldown_session_binding(
        self,
        session_id: str,
        kwargs: dict[str, Any],
        *,
        same_binding_in_place_boundary: bool = False,
    ) -> None:
        """Keep cooldown persistence aligned across ``on_session_start()`` calls."""
        if "session_db" in kwargs:
            self.bind_session_state(
                kwargs.get("session_db"),
                session_id,
                persistence=kwargs.get("persistence"),
            )
            return
        if same_binding_in_place_boundary:
            if session_id and not self._cooldown_session_id:
                with self._cooldown_lock:
                    self._cooldown_session_id = str(session_id)
            return
        with self._cooldown_lock:
            if self._cooldown_session_id == str(session_id or ""):
                return
            if self._session_db is not None:
                self.bind_session_state(
                    self._session_db,
                    session_id,
                    persistence=self._persistence,
                )
            else:
                self._cooldown_session_id = str(session_id or "")
                self._summary_failure_cooldown_until = 0.0
                self._cooldown_persist_failed = False
                self._last_summary_error = None
                self._last_cooldown_refresh_was_authoritative = None
                self._consecutive_timeout_failures = 0

    def _compression_cancelled(self) -> bool:
        """Read the host-installed cooperative cancellation callback, if any."""
        cancelled_check = getattr(self, "_compression_cancelled_check", None)
        if not callable(cancelled_check):
            return False
        try:
            return bool(cancelled_check())
        except Exception:
            logger.debug("LCM compression cancellation check failed", exc_info=True)
            return False

    def _compression_failure_cooldown_active(self) -> bool:
        """Return True while a summary-failure or timeout cooldown is active."""
        return self.get_active_compression_failure_cooldown() is not None

    def get_active_compression_failure_cooldown(
        self,
        *,
        refresh: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Return the live compression-failure cooldown for the bound session."""
        with self._cooldown_lock:
            if refresh:
                self._last_cooldown_refresh_was_authoritative = None
            now_mono = time.monotonic()
            local_state: Optional[dict[str, Any]] = None
            local_remaining = self._summary_failure_cooldown_until - now_mono
            if local_remaining > 0:
                local_state = {
                    "cooldown_until": time.time() + local_remaining,
                    "remaining_seconds": local_remaining,
                    "error": self._last_summary_error,
                }
                if not refresh:
                    return local_state
            elif self._summary_failure_cooldown_until > 0:
                self._summary_failure_cooldown_until = 0.0

            status, state = self._read_active_cooldown_row()
            if status == "unavailable":
                return local_state
            if status == "error":
                if refresh:
                    self._last_cooldown_refresh_was_authoritative = False
                return local_state
            if refresh:
                self._last_cooldown_refresh_was_authoritative = True
            remaining_seconds = (
                float(state.get("remaining_seconds") or 0.0) if state else 0.0
            )
            if remaining_seconds <= 0:
                if refresh and local_state is not None and self._cooldown_persist_failed:
                    return local_state
                if refresh:
                    self._summary_failure_cooldown_until = 0.0
                    self._last_summary_error = None
                return None
            error = state.get("error") if state else None
            if _is_hygiene_preagent_only_cooldown(error):
                self._summary_failure_cooldown_until = 0.0
                self._last_summary_error = None
                return None
            self._summary_failure_cooldown_until = now_mono + remaining_seconds
            self._last_summary_error = error
            self._cooldown_persist_failed = False
            return {
                "cooldown_until": float(state.get("cooldown_until") or 0.0),
                "remaining_seconds": remaining_seconds,
                "error": self._last_summary_error,
            }

    def _record_compression_failure_cooldown(
        self,
        cooldown_seconds: float,
        error: Optional[str],
    ) -> None:
        """Record a failure cooldown without shortening a longer active deadline."""
        if not _summary_attempt_is_current(self):
            logger.info(
                "Skipping stale compression cooldown record: attempt no longer owns engine"
            )
            return
        with self._cooldown_lock:
            now_mono = time.monotonic()
            seconds = max(0.0, float(cooldown_seconds))
            self._summary_failure_cooldown_until = max(
                self._summary_failure_cooldown_until,
                now_mono + seconds,
            )
            self._last_summary_error = error
            cooldown_until = time.time() + max(
                0.0,
                self._summary_failure_cooldown_until - now_mono,
            )
            if not self._effective_cooldown_session_id() or (
                self._session_db is None and self._cooldown_store_interface() is None
            ):
                return
            self._cooldown_persist_failed = not self._write_cooldown_row(
                cooldown_until,
                error,
            )

    def record_timeout_failure(
        self,
        error: str,
        failure_kind: str = "timeout",
    ) -> None:
        """Escalate timeout/stall failures on the host's (60, 300, 900)s ladder."""
        if not _summary_attempt_is_current(self):
            logger.info(
                "Skipping stale timeout failure record: attempt no longer owns engine"
            )
            return
        with self._cooldown_lock:
            strategy = getattr(self, "tail_mode", None) or "unknown"
            stamped = f"{_TIMEOUT_ERROR_PREFIX}{failure_kind or 'timeout'}:strategy={strategy}: {error}"
            self._consecutive_timeout_failures = (
                int(getattr(self, "_consecutive_timeout_failures", 0) or 0) + 1
            )
            rung_index = min(
                self._consecutive_timeout_failures,
                len(_TIMEOUT_COOLDOWN_LADDER),
            ) - 1
            seconds = float(_TIMEOUT_COOLDOWN_LADDER[rung_index])
            idle = _resolve_host_idle_timeout_seconds()
            if idle > 0:
                seconds = max(seconds, idle)
            self._record_compression_failure_cooldown(seconds, stamped)

    def _clear_compression_failure_cooldown(self) -> None:
        """Clear cooldown and timeout streak unless cancelled or superseded."""
        if self._compression_cancelled():
            logger.info(
                "Skipping compression cooldown clear: host already cancelled this compression attempt"
            )
            return
        if not _summary_attempt_is_current(self):
            logger.info(
                "Skipping compression cooldown clear: attempt no longer owns engine"
            )
            return
        with self._cooldown_lock:
            self._summary_failure_cooldown_until = 0.0
            self._last_summary_error = None
            self._consecutive_timeout_failures = 0
            self._cooldown_persist_failed = False
            if self._effective_cooldown_session_id() and (
                self._session_db is not None or self._cooldown_store_interface() is not None
            ):
                self._clear_cooldown_row()

    def _automatic_compression_blocked(self, *, ignore_cooldown: bool = False) -> bool:
        """Host gate consulted on ``type(engine)`` before automatic compaction."""
        if ignore_cooldown:
            return False
        with self._cooldown_lock:
            if self._summary_failure_cooldown_until <= time.monotonic():
                return False
            # Re-read durable state before honoring a local block so a clear from
            # another agent/process lifts the gate immediately.
            self.get_active_compression_failure_cooldown(refresh=True)
            return self._summary_failure_cooldown_until > time.monotonic()

    def _compression_block_reason(self, *, ignore_cooldown: bool = False) -> Optional[str]:
        """Return ``cooldown:<s>`` when failure cooldown blocks automatic compaction."""
        if ignore_cooldown:
            return None
        with self._cooldown_lock:
            remaining = self._summary_failure_cooldown_until - time.monotonic()
            if remaining > 0:
                return f"cooldown:{remaining:.0f}"
        return None

    def record_completed_compaction(
        self,
        *,
        used_fallback: bool = False,
        feasibility_skip: bool = False,
    ) -> None:
        """Host post-commit hook: arm verification and clear cooldown on healthy summary."""
        self._verify_compaction_cleared_threshold = True
        if not used_fallback and not feasibility_skip:
            self._clear_compression_failure_cooldown()
