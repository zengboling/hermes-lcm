"""Pick up edited LCM settings without a restart.

Before each compaction decision the engine compares its profile's ``.env``, the
managed ``.env`` and ``config.yaml`` with what it last read. Values come from
those files, never from ``os.environ``: one gateway process serves many profiles.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

from .config import ENV_FIELD_SPECS, LCMConfig, yaml

logger = logging.getLogger(__name__)

# Settings read at compaction time. Everything else (storage, embeddings, session
# filters, ingest protection) is wired into helpers when the engine is built.
HOT_FIELDS = frozenset({
    "fresh_tail_count", "fresh_tail_max_tokens", "leaf_chunk_tokens", "context_threshold",
    "codex_gpt55_autoraise_enabled", "incremental_max_depth", "condensation_fanin",
    "dynamic_leaf_chunk_enabled", "dynamic_leaf_chunk_max",
    "cache_friendly_condensation_enabled", "cache_friendly_min_debt_groups",
    "deferred_maintenance_enabled", "deferred_maintenance_max_passes",
    "critical_budget_pressure_ratio", "threshold_full_sweep_enabled",
    "summary_prefix_target_tokens", "l2_budget_ratio", "l3_truncate_tokens",
    "max_assembly_tokens", "reserve_tokens_floor", "custom_instructions",
    "summary_model", "summary_fallback_models", "summary_timeout_ms",
    "summary_circuit_breaker_failure_threshold", "summary_circuit_breaker_cooldown_seconds",
    "summary_spend_max_calls", "summary_spend_window_seconds", "summary_spend_backoff_seconds",
    "expansion_model", "expansion_context_tokens", "expansion_timeout_ms",
})
_THRESHOLD_FIELDS = frozenset({
    "context_threshold", "codex_gpt55_autoraise_enabled", "max_assembly_tokens", "reserve_tokens_floor",
})
_METADATA_FIELDS = frozenset({"config_sources", "config_source_warnings", "ignored_config_yaml_lcm_keys"})
_BOOL_WORDS = frozenset({"1", "true", "yes", "on", "0", "false", "no", "off"})
_MUST_BE_POSITIVE = frozenset({"context_threshold", "leaf_chunk_tokens", "summary_timeout_ms", "expansion_timeout_ms"})
# A file changed this recently may still be being written; look again next time.
_SETTLE_SECONDS = 1.0
_ENV_LINE = re.compile(r"^[ \t]*(?:export[ \t]+)?['\"]?(LCM_[A-Z0-9_]+)['\"]?[ \t]*=", re.MULTILINE)
# ``LCM_X=valueOPENAI_API_KEY=...``: the line break between two settings is missing.
_JOINED_SETTING = re.compile(r"[A-Z][A-Z0-9]*_[A-Z0-9_]*\s*=")
_MODEL_KEYS = frozenset({"LCM_SUMMARY_MODEL", "LCM_EXPANSION_MODEL", "LCM_SUMMARY_FALLBACK_MODELS"})
_LABELS = {"env": ".env", "managed_env": "managed .env", "config_yaml": "config.yaml"}


class _Files(NamedTuple):
    env: bytes | None
    managed_env: bytes | None
    config_yaml: bytes | None

    def digests(self) -> tuple[bytes | None, ...]:
        """What is remembered between reads: the files hold credentials."""
        return tuple(None if data is None else hashlib.sha256(data).digest() for data in self)


def _paths(home: str) -> tuple[Path, Path | None, Path]:
    from hermes_cli.managed_scope import get_managed_dir

    managed = get_managed_dir()
    return Path(home) / ".env", managed / ".env" if managed else None, Path(home) / "config.yaml"


def _read(path: Path | None) -> bytes | None:
    """The file's bytes, None when absent or blank. Any other failure raises OSError."""
    if path is None:
        return None
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return data if data.strip() else None


def _read_files(home: str) -> tuple[_Files, list[str]]:
    """The files, and which of them exist but cannot be read (given as absent)."""
    found: list[bytes | None] = []
    unreadable: list[str] = []
    for name, path in zip(_Files._fields, _paths(home)):
        try:
            found.append(_read(path))
        except OSError:
            found.append(None)
            unreadable.append(f"{_LABELS[name]} cannot be opened")
    return _Files(*found), unreadable


def _still_settling(home: str) -> bool:
    now = time.time()
    for path in _paths(home):
        try:
            if path is not None and abs(now - path.stat().st_mtime) < _SETTLE_SECONDS:
                return True
        except OSError:
            continue
    return False


def _exec_environ() -> dict[str, str] | None:
    """The environment this process was started with; None where the OS hides it."""
    try:
        raw = Path("/proc/self/environ").read_bytes()
    except OSError:
        return None
    return dict(item.split("=", 1) for item in os.fsdecode(raw).split("\0") if "=" in item)


def _deployment_env() -> dict[str, str]:
    """``LCM_*`` from systemd or docker, without what Hermes itself put into the process.

    Hermes publishes the launch profile's ``.env`` and top-level ``config.yaml``
    values; neither may reach another profile.
    """
    from hermes_cli.env_loader import environ_before_dotenv_all

    started = _exec_environ()
    return {
        k: v for k, v in environ_before_dotenv_all().items()
        if k.startswith("LCM_") and (started is None or started.get(k) == v)
    }


def _usable_yaml(data: bytes | None, problems: list[str]) -> dict[str, Any]:
    """Parsed ``config.yaml`` without the settings ``from_env`` cannot use."""
    if yaml is None:
        problems.append("PyYAML is unavailable")
        return {}
    try:
        cfg = yaml.safe_load(data or b"") or {}
    except Exception as exc:
        problems.append(f"config.yaml cannot be parsed ({type(exc).__name__})")
        return {}
    if not isinstance(cfg, dict):
        problems.append("config.yaml is not a mapping")
        return {}
    for path in (("lcm", "context_threshold"), ("compression", "threshold"), ("auxiliary", "compression", "timeout")):
        block = cfg
        for depth, key in enumerate(path, 1):
            value = block.get(key)
            if value is None:
                break
            if depth < len(path):
                if not isinstance(value, dict):
                    problems.append(f"config.yaml {'.'.join(path[:depth])} is not a mapping")
                    del block[key]
                    break
                block = value
                continue
            try:
                valid = math.isfinite(float(value))
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                problems.append(f"config.yaml {'.'.join(path)} is not a number")
                del block[key]
    return cfg


def _misread_settings(data: bytes | None, values: dict[str, str]) -> dict[str, str]:
    """``LCM_*`` settings of one ``.env`` that the parser skipped or read past their line."""
    from hermes_cli.dotenv_parser import decode_dotenv_bytes, parse_dotenv_bindings_text

    text = decode_dotenv_bytes(data or b"")
    bindings = [b for b in parse_dotenv_bindings_text(text) if b.key and not b.error]
    parsed = Counter(b.key for b in bindings)
    misread = {
        name: "cannot be read; check the quotes in this file"
        for name, lines in Counter(_ENV_LINE.findall(text)).items()
        if lines > parsed[name] or name not in values
    }
    for b in bindings:
        # An unclosed quote swallows the next lines, which can hold credentials.
        if b.key.startswith("LCM_") and len(b.original.string.strip().splitlines()) > 1:
            misread[b.key] = "must be on one line; check its quotes"
    return misread


def _usable_env(home: str, files: _Files, problems: list[str]) -> dict[str, str]:
    from hermes_cli.env_loader import resolve_home_dotenv_layers

    env = _deployment_env()
    for name, values in zip(("env", "managed_env"), resolve_home_dotenv_layers(Path(home))):
        misread = _misread_settings(getattr(files, name), values)
        problems.extend(f"{key} in {_LABELS[name]} {why}" for key, why in sorted(misread.items()))
        env.update((k, v) for k, v in values.items() if k.startswith("LCM_") and k not in misread)
    for name, value in list(env.items()):
        if _JOINED_SETTING.search(value) or (name in _MODEL_KEYS and "=" in value):
            problems.append(f"{name} contains another setting; check the line breaks")
            del env[name]
        elif name in _MODEL_KEYS and any(re.search(r"\s", part.strip()) for part in value.split(",")):
            problems.append(f"{name} contains a space inside a model name")
            del env[name]
    for spec in ENV_FIELD_SPECS:
        raw = env.get(spec.env_key)
        if raw is None or spec.name not in HOT_FIELDS or spec.py_type is str:
            continue
        if not raw.strip():
            del env[spec.env_key]  # blank means unset
            continue
        try:
            valid = raw.strip().lower() in _BOOL_WORDS if spec.py_type is bool else math.isfinite(spec.py_type(raw))
        except (ValueError, OverflowError):
            valid = False
        if not valid:
            problems.append(f"{spec.env_key} is not a valid {spec.py_type.__name__}")
            del env[spec.env_key]
    return env


def _parse(home: str, files: _Files, unreadable: list[str]) -> tuple[LCMConfig, str]:
    """The profile's configuration without its unusable values, and what those are.

    The text goes to logs and to ``lcm_status``: it names settings, never values.
    """
    problems = list(unreadable)
    cfg = _usable_yaml(files.config_yaml, problems)
    config = LCMConfig.from_sources(_usable_env(home, files, problems), cfg)
    defaults = LCMConfig()
    for name in sorted(HOT_FIELDS):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if (
            (value < 0 and name != "incremental_max_depth")
            or (value == 0 and name in _MUST_BE_POSITIVE)
            or (value > 1 and name == "context_threshold")
        ):
            problems.append(f"{name} is out of range")
            setattr(config, name, getattr(defaults, name))
    return config, "; ".join(problems)


class _HomeConfig:
    """Last good configuration of one profile, shared by all its engines.

    Shared so that an agent created while a file is broken runs on the same
    settings as the agents already running.
    """

    def __init__(self, home: str) -> None:
        self.home = home
        self.error = ""
        self.restart_fields: list[str] = []
        self._lock = threading.Lock()
        self._config: LCMConfig | None = None
        self._seen: tuple[bytes | None, ...] | None = None  # last files examined
        self._seen_error = ""
        self._warned: tuple[Any, ...] | None = None  # (error, files) last logged
        self._good: tuple[bytes | None, ...] = (None, None, None)  # files behind _config

    def current(self) -> LCMConfig:
        """The configuration to run on. Same object until an edit is accepted."""
        with self._lock:
            try:
                self._check_files()
            except Exception as exc:
                logger.debug("LCM configuration read failed: %s", type(exc).__name__)
                self._report(f"{type(exc).__name__} while reading it", None)
                if self._config is None:
                    # ImportError: a host without the profile env reader.
                    self._config = (
                        LCMConfig.from_env() if isinstance(exc, ImportError)
                        else LCMConfig.from_sources(_deployment_env(), {})
                    )
            return self._config

    def _check_files(self) -> None:
        files, unreadable = _read_files(self.home)
        digests = files.digests()
        if digests == self._seen and not unreadable:
            self._report(self._seen_error, digests)
            return
        if self._config is not None:
            if _still_settling(self.home):
                return
            gone = unreadable or [
                f"{_LABELS[name]} is missing or empty"
                for name, before, now in zip(files._fields, self._good, digests)
                if before is not None and now is None
            ]
            if gone:
                self._report("; ".join(gone), digests)
                return
        config, error = _parse(self.home, files, unreadable)
        if self._config is not None and _read_files(self.home)[0].digests() != digests:
            return  # edited while being read
        # An unreadable file has no digest: look again next time.
        self._seen, self._seen_error = None if unreadable else digests, error
        if self._config is None or not error:
            self._config, self._good = config, digests
        self._report(error, digests)

    def _report(self, error: str, digests: tuple[bytes | None, ...] | None) -> None:
        """Log an error once per state of the files, so each refused edit is logged."""
        if error and (error, digests) != self._warned:
            logger.warning(
                "LCM configuration of %s has errors; no edit is applied until they are fixed: %s", self.home, error
            )
        self._warned = (error, digests) if error else None
        self.error = error

    def report_restart_fields(self, fields: list[str]) -> None:
        with self._lock:
            if fields and fields != self.restart_fields:
                logger.warning("LCM settings of %s need a restart to take effect: %s", self.home, ", ".join(fields))
            self.restart_fields = fields


_HOMES: dict[str, _HomeConfig] = {}
_HOMES_LOCK = threading.Lock()


def _home_config(home: str) -> _HomeConfig:
    home = os.path.realpath(home)
    with _HOMES_LOCK:
        return _HOMES.setdefault(home, _HomeConfig(home))


def load_home_config(home: str) -> LCMConfig:
    """The configuration of one profile, for building its engine."""
    return copy.deepcopy(_home_config(str(home)).current())


class ConfigReloadMixin:
    """Engine side. Off unless ``enable_config_reload`` ran (plugin ``register``)."""

    def _init_config_reload(self) -> None:
        self._config_reload_enabled = False
        self._config_reload_lock = threading.RLock()
        self._config_reload_loaded: LCMConfig | None = None
        self._config_reload_restart_fields: list[str] = []
        self._config_reload_count = 0
        self._config_in_use = 0

    def enable_config_reload(self) -> None:
        self._config_reload_enabled = True

    def _begin_compaction_config(self) -> None:
        """Hold one configuration for a whole compaction."""
        with self._config_reload_lock:
            self._refresh_config()
            self._config_in_use += 1

    def _end_compaction_config(self) -> None:
        with self._config_reload_lock:
            self._config_in_use -= 1

    def _refresh_config(self) -> None:
        """Adopt edited settings. Never raises; a bad edit keeps the running ones."""
        if not self._config_reload_enabled or not self._hermes_home:
            return
        with self._config_reload_lock:
            if self._config_in_use:
                return
            try:
                shared = _home_config(str(self._hermes_home))
                loaded = shared.current()
                if loaded is not self._config_reload_loaded:
                    self._adopt_config(loaded, shared)
                    self._config_reload_loaded = loaded
            except Exception:
                logger.warning("LCM configuration of %s could not be applied", self._hermes_home, exc_info=True)

    def _adopt_config(self, loaded: LCMConfig, shared: _HomeConfig) -> None:
        old = self._config
        changed = {n for n in HOT_FIELDS if getattr(old, n) != getattr(loaded, n)}
        cold = sorted(
            n for n in vars(loaded)
            if n not in HOT_FIELDS and n not in _METADATA_FIELDS and getattr(old, n) != getattr(loaded, n)
        )
        shared.report_restart_fields(cold)
        self._config_reload_restart_fields = cold

        # A new object: readers holding the old one keep a consistent view.
        config = copy.copy(old)
        for name in HOT_FIELDS:
            setattr(config, name, copy.deepcopy(getattr(loaded, name)))
        config.config_sources = dict(loaded.config_sources)
        config.config_source_warnings = list(loaded.config_source_warnings)
        config.ignored_config_yaml_lcm_keys = list(loaded.ignored_config_yaml_lcm_keys)
        source_changed = (old.config_sources or {}).get("context_threshold") != config.config_sources.get(
            "context_threshold"
        )
        self._config = config
        if changed & _THRESHOLD_FIELDS or source_changed:
            self._rederive_threshold()
        if not changed:
            return
        self._config_reload_count += 1
        self.protect_last_n = config.fresh_tail_count
        self.summary_model = config.summary_model
        breaker, guard = self._summary_circuit_breaker, self._summary_spend_guard
        breaker.failure_threshold = config.summary_circuit_breaker_failure_threshold
        breaker.cooldown_seconds = config.summary_circuit_breaker_cooldown_seconds
        guard.max_calls = int(config.summary_spend_max_calls)
        guard.window_seconds = float(config.summary_spend_window_seconds)
        guard.backoff_seconds = float(config.summary_spend_backoff_seconds)
        self._update_host_fallback_config(changed)
        logger.info(
            "LCM configuration of %s reloaded: %s", shared.home,
            ", ".join(
                f"{name} {getattr(old, name)} -> {getattr(config, name)}"
                if isinstance(getattr(config, name), (int, float)) else name
                for name in sorted(changed)
            ),
        )

    def _rederive_threshold(self) -> None:
        if self.raw_context_length <= 0:
            self.context_threshold, self._context_threshold_source, self._context_threshold_autoraised = (
                self._runtime_context_threshold()
            )
            self.threshold_percent = self.context_threshold
            return
        window = self.raw_context_length
        if self._effective_context_length(window)[0] != self.context_length:
            window = self.context_length  # assigned directly by the host (TUI)
        self._set_context_length(window, source=self._context_length_source)
        # The host lowers the trigger once to what its summary model can read.
        ceiling = getattr(self, "_aux_context_ceiling", None)
        if isinstance(ceiling, int) and 0 < ceiling < self.threshold_tokens:
            self.threshold_tokens = ceiling
            self.threshold_percent = ceiling / self.context_length

    def _update_host_fallback_config(self, changed: set[str]) -> None:
        """Update a child's native compressor in place; rebuilding would drop its state."""
        compressor = self._host_fallback_compressor
        if compressor is None:
            return
        if changed & _THRESHOLD_FIELDS and hasattr(compressor, "_config_threshold_percent"):
            compressor._config_threshold_percent = self.context_threshold
        if "summary_model" in changed:
            compressor.summary_model = self._config.summary_model
            compressor._summary_model_fallen_back = False

    def _config_reload_status(self) -> dict[str, Any]:
        enabled = self._config_reload_enabled and bool(self._hermes_home)
        return {
            "enabled": enabled,
            "reloads": self._config_reload_count,
            "error": _home_config(str(self._hermes_home)).error if enabled else "",
            "restart_required": list(self._config_reload_restart_fields),
            # A compaction, possibly a timed-out one, still holds the configuration.
            "held_by_compaction": self._config_in_use > 0,
        }
