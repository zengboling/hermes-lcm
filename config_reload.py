"""Pick up edited LCM settings without a restart.

Before each compaction decision the engine compares its profile's ``.env``, the
managed ``.env`` and ``config.yaml`` with what it last read. Values come from
those files, never from ``os.environ``: one gateway process serves many profiles.
"""
from __future__ import annotations

import copy
import logging
import math
import threading
import time
from collections import OrderedDict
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
_MUST_BE_POSITIVE = frozenset({"leaf_chunk_tokens", "summary_timeout_ms", "expansion_timeout_ms"})
# A file changed this recently may still be being written; look again next time.
_SETTLE_SECONDS = 1.0


class _Snapshot(NamedTuple):
    home: str
    env: bytes | None
    managed_env: bytes | None
    config_yaml: bytes | None


_CACHE: OrderedDict[_Snapshot, LCMConfig | str] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 64


def _paths(home: str) -> tuple[Path, Path | None, Path]:
    from hermes_cli.managed_scope import get_managed_dir

    managed = get_managed_dir()
    return Path(home) / ".env", managed / ".env" if managed else None, Path(home) / "config.yaml"


def _read(path: Path | None) -> bytes | None:
    """The file's bytes, None when absent. Any other failure raises OSError."""
    if path is None:
        return None
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _snapshot(home: str) -> _Snapshot:
    return _Snapshot(home, *(_read(path) for path in _paths(home)))


def _still_settling(home: str) -> bool:
    now = time.time()
    for path in _paths(home):
        try:
            if path is not None and abs(now - path.stat().st_mtime) < _SETTLE_SECONDS:
                return True
        except OSError:
            continue
    return False


def _profile_env(home: str) -> dict[str, str]:
    from hermes_cli.env_loader import environ_before_dotenv_all, resolve_home_dotenv

    # Deployment-level values (systemd, docker) apply under every profile's files.
    env = {k: v for k, v in environ_before_dotenv_all().items() if k.startswith("LCM_")}
    env.update((k, v) for k, v in resolve_home_dotenv(Path(home)).items() if k.startswith("LCM_"))
    return env


def _problem(env: dict[str, str], config: LCMConfig) -> str:
    """Why this configuration must not replace a working one; empty when it may."""
    for spec in ENV_FIELD_SPECS:
        raw = env.get(spec.env_key)
        if raw is None or spec.name not in HOT_FIELDS or spec.py_type is str:
            continue
        if spec.py_type is bool:
            valid = raw.strip().lower() in _BOOL_WORDS
        else:
            try:
                spec.py_type(raw)
                valid = True
            except ValueError:
                valid = False
        if not valid:
            return f"{spec.env_key}={raw!r} is not a valid {spec.py_type.__name__}"
    if not 0 < config.context_threshold <= 1:
        return f"context_threshold={config.context_threshold!r} is not in (0, 1]"
    for name in sorted(HOT_FIELDS):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value) or (value < 0 and name != "incremental_max_depth"):
            return f"{name}={value!r} is out of range"
        if value == 0 and name in _MUST_BE_POSITIVE:
            return f"{name} must be above 0"
    return ""


def _yaml_problem(cfg: dict[str, Any]) -> str:
    """``from_env`` turns malformed YAML settings into defaults; name them instead."""
    for section, key in (("lcm", "context_threshold"), ("compression", "threshold"),
                         ("auxiliary", "compression")):
        block = cfg.get(section)
        if block is None:
            continue
        if not isinstance(block, dict):
            return f"config.yaml {section} is not a mapping"
        value = block.get(key)
        label = f"{section}.{key}"
        if section == "auxiliary":
            if value is not None and not isinstance(value, dict):
                return f"config.yaml {label} is not a mapping"
            value, label = (value or {}).get("timeout"), f"{label}.timeout"
        if value is None:
            continue
        try:
            float(value)
        except (TypeError, ValueError):
            return f"config.yaml {label}={value!r} is not a number"
    return ""


def _parse(snapshot: _Snapshot) -> LCMConfig | str:
    """The profile's configuration, or why it is unusable."""
    if yaml is None:
        return "PyYAML is unavailable"
    try:
        cfg = yaml.safe_load(snapshot.config_yaml or b"") or {}
    except Exception as exc:
        # The message quotes file content, which can hold credentials.
        return f"config.yaml cannot be parsed ({type(exc).__name__})"
    if not isinstance(cfg, dict):
        return "config.yaml is not a mapping"
    env = _profile_env(snapshot.home)
    config = LCMConfig.from_sources(env, cfg)
    return _yaml_problem(cfg) or _problem(env, config) or config


def load_home_config(home: str) -> LCMConfig:
    """The configuration of one profile, for building its engine.

    Unusable files, and hosts without the profile env reader, give ``from_env``.
    """
    try:
        loaded = _parse(_snapshot(home))
    except Exception as exc:
        logger.debug("LCM profile configuration reader unavailable: %s", exc)
        return LCMConfig.from_env()
    if isinstance(loaded, str):
        logger.warning("LCM configuration of %s: %s; reading the process environment", home, loaded)
        return LCMConfig.from_env()
    return loaded


class ConfigReloadMixin:
    """Engine side. Off unless ``enable_config_reload`` ran (plugin ``register``)."""

    def _init_config_reload(self) -> None:
        self._config_reload_enabled = False
        self._config_reload_lock = threading.RLock()
        self._config_reload_seen: _Snapshot | None = None
        self._config_reload_error = ""
        self._config_reload_restart_fields: list[str] = []
        self._config_reload_count = 0
        self._config_in_use = 0
        self._config_gate_passed = False

    def enable_config_reload(self) -> None:
        self._config_reload_enabled = True

    def _begin_compaction_config(self) -> None:
        """Hold one configuration for a whole compaction.

        A pass the gate just approved keeps the configuration that approved it.
        """
        with self._config_reload_lock:
            if not self._config_gate_passed:
                self._refresh_config()
            self._config_gate_passed = False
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
                self._refresh_config_locked(str(self._hermes_home))
            except Exception as exc:
                self._reject_config(f"{type(exc).__name__} while reading it")
                logger.debug("LCM configuration reload failed", exc_info=True)

    def _refresh_config_locked(self, home: str) -> None:
        seen = self._config_reload_seen
        if seen is not None and seen.home != home:
            seen = None
        snapshot = _snapshot(home)
        if snapshot == seen:
            return
        if seen is not None:
            if _still_settling(home):
                return
            for name in ("env", "config_yaml"):
                if getattr(seen, name) is not None and getattr(snapshot, name) is None:
                    self._reject_config(f"{'.env' if name == 'env' else 'config.yaml'} disappeared")
                    return
        with _CACHE_LOCK:
            loaded = _CACHE.get(snapshot)
        if loaded is None:
            loaded = _parse(snapshot)
            if _snapshot(home) != snapshot:
                return  # edited while being read
            with _CACHE_LOCK:
                _CACHE[snapshot] = loaded
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
        self._config_reload_seen = snapshot
        if isinstance(loaded, str):
            self._reject_config(loaded)
            return
        self._config_reload_error = ""
        self._adopt_config(loaded, home)

    def _reject_config(self, reason: str) -> None:
        if reason != self._config_reload_error:
            logger.warning(
                "LCM configuration of %s not reloaded, keeping the running settings: %s",
                self._hermes_home, reason,
            )
        self._config_reload_error = reason

    def _adopt_config(self, loaded: LCMConfig, home: str) -> None:
        old = self._config
        changed = {n for n in HOT_FIELDS if getattr(old, n) != getattr(loaded, n)}
        cold = sorted(
            n for n in vars(loaded)
            if n not in HOT_FIELDS and n not in _METADATA_FIELDS and getattr(old, n) != getattr(loaded, n)
        )
        if cold and cold != self._config_reload_restart_fields:
            logger.warning("LCM settings of %s need a restart to take effect: %s", home, ", ".join(cold))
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
            "LCM configuration of %s reloaded: %s", home,
            ", ".join(
                name if name == "custom_instructions"
                else f"{name} {getattr(old, name)!r} -> {getattr(config, name)!r}"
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
        self._set_context_length(self.raw_context_length, source=self._context_length_source)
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
        return {
            "enabled": self._config_reload_enabled,
            "reloads": self._config_reload_count,
            "error": self._config_reload_error,
            "restart_required": list(self._config_reload_restart_fields),
        }
